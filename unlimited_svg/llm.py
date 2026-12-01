"""DeepSeek-V2 MHA + MoE language decoder for Baidu Unlimited-SVG on ComfyUI native ops.

Architecture (from baidu/Unlimited-SVG config.json):
  - vocab_size = 129,280, hidden_size = 1280, num_hidden_layers = 12, max_position_embeddings = 32,768
  - use_mla = False -> standard Llama MHA (10 Q heads, 10 KV heads, head_dim = 128, bias = False)
    with split-half RoPE (rope_theta = 10,000.0)
  - Layer 0: dense SwiGLU MLP (intermediate_size = 6848)
  - Layers 1..11: 64 routed experts (top-6 greedy softmax, norm_topk_prob = False,
    moe_intermediate_size = 896) + 2 fused shared experts (intermediate_size = 1792)
  - Per-expert weights are stacked at load time into ComfyUI MoEExperts banks ([E, 2I, H] and
    [E, H, I]), supporting both full-precision and ComfyUI FP8/INT8/NVFP4 quantized checkpoints.
  - Fast zero-sync batched decode path for single-token generation on unquantized expert banks,
    falling back to ComfyUI's moe_experts_forward for prefill and quantized banks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.ops
from comfy.text_encoders.llama import moe_experts_forward


@dataclass
class UnlimitedSVGLLMConfig:
    vocab_size: int = 129280
    hidden_size: int = 1280
    intermediate_size: int = 6848
    moe_intermediate_size: int = 896
    num_hidden_layers: int = 12
    num_attention_heads: int = 10
    num_key_value_heads: int = 10
    first_k_dense_replace: int = 1
    n_routed_experts: int = 64
    n_shared_experts: int = 2
    num_experts_per_tok: int = 6
    routed_scaling_factor: float = 1.0
    norm_topk_prob: bool = False
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    max_position_embeddings: int = 32768


class RMSNorm(nn.Module):
    """DeepSeek-V2 / Llama RMSNorm (fp32 variance, cast back to input dtype)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        w = comfy.ops.cast_to_input(self.weight, hidden_states, copy=False)
        return w * x.to(input_dtype)


class KVCache:
    """Growable pre-allocated KV cache (grows in 4096-token chunks to avoid upfront 2 GB allocation)."""

    CHUNK = 4096

    def __init__(self, max_capacity: int):
        self.max_capacity = max_capacity
        self.k: Optional[torch.Tensor] = None
        self.v: Optional[torch.Tensor] = None
        self.n = 0

    def _ensure_capacity(self, needed: int, k: torch.Tensor) -> None:
        if needed > self.max_capacity:
            raise ValueError(f"Unlimited-SVG: sequence length {needed} exceeds max_position_embeddings ({self.max_capacity})")
        if self.k is None:
            cap = min(self.max_capacity, max(needed, self.CHUNK))
            self.k = k.new_empty(k.shape[0], k.shape[1], cap, k.shape[3])
            self.v = k.new_empty(k.shape[0], k.shape[1], cap, k.shape[3])
        elif needed > self.k.shape[2]:
            new_cap = min(self.max_capacity, max(needed, self.k.shape[2] + self.CHUNK))
            new_k = k.new_empty(k.shape[0], k.shape[1], new_cap, k.shape[3])
            new_v = k.new_empty(k.shape[0], k.shape[1], new_cap, k.shape[3])
            new_k[:, :, : self.n] = self.k[:, :, : self.n]
            new_v[:, :, : self.n] = self.v[:, :, : self.n]
            self.k, self.v = new_k, new_v

    def append(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = k.shape[2]
        self._ensure_capacity(self.n + s, k)
        self.k[:, :, self.n : self.n + s] = k
        self.v[:, :, self.n : self.n + s] = v
        self.n += s
        return self.k[:, :, : self.n], self.v[:, :, : self.n]


class RoPECache:
    """Precomputed split-half Llama RoPE cos/sin tables."""

    def __init__(self, head_dim: int, theta: float, device: torch.device, dtype: torch.dtype, initial_len: int = 4096):
        self.head_dim = head_dim
        self.theta = theta
        self.inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
        self.cos: Optional[torch.Tensor] = None
        self.sin: Optional[torch.Tensor] = None
        self.dtype = dtype
        self._build(initial_len)

    def _build(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos = emb.cos().to(self.dtype)
        self.sin = emb.sin().to(self.dtype)

    def get(self, start: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        end = start + length
        if self.cos is None or end > self.cos.shape[0]:
            new_len = max(end, (self.cos.shape[0] if self.cos is not None else 0) + 4096)
            self._build(new_len)
        return self.cos[start:end].unsqueeze(0).unsqueeze(0), self.sin[start:end].unsqueeze(0).unsqueeze(0)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope_split_half(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, device=None, dtype=None, ops=comfy.ops.manual_cast):
        super().__init__()
        self.gate_proj = ops.Linear(hidden_size, intermediate_size, bias=False, device=device, dtype=dtype)
        self.up_proj = ops.Linear(hidden_size, intermediate_size, bias=False, device=device, dtype=dtype)
        self.down_proj = ops.Linear(intermediate_size, hidden_size, bias=False, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoEGate(nn.Module):
    """DeepSeek-V2 greedy top-k softmax router (always computes logits and softmax in fp32)."""

    def __init__(self, config: UnlimitedSVGLLMConfig, device=None, dtype=None):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.norm_topk_prob = config.norm_topk_prob
        self.weight = nn.Parameter(torch.empty((config.n_routed_experts, config.hidden_size), device=device, dtype=dtype))

    def forward(self, flat_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.weight.to(device=flat_x.device, dtype=torch.float32)
        logits = F.linear(flat_x.float(), w)
        scores = logits.softmax(dim=-1, dtype=torch.float32)
        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)
        if self.top_k > 1 and self.norm_topk_prob:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20) * self.routed_scaling_factor
        elif self.routed_scaling_factor != 1.0:
            topk_weight = topk_weight * self.routed_scaling_factor
        return topk_idx, topk_weight


class DeepseekV2MoE(nn.Module):
    """64 routed experts (stacked ComfyUI MoEExperts bank) + fused shared experts."""

    def __init__(self, config: UnlimitedSVGLLMConfig, device=None, dtype=None, ops=comfy.ops.manual_cast, expert_ops=None):
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.gate = MoEGate(config, device=device, dtype=dtype)
        self.experts = nn.Module()
        self.experts.gate_up_proj = expert_ops.MoEExperts(
            num_experts=config.n_routed_experts,
            in_features=config.hidden_size,
            out_features=2 * config.moe_intermediate_size,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.experts.down_proj = expert_ops.MoEExperts(
            num_experts=config.n_routed_experts,
            in_features=config.moe_intermediate_size,
            out_features=config.hidden_size,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.shared_experts = SwiGLUMLP(
            config.hidden_size,
            config.moe_intermediate_size * config.n_shared_experts,
            device=device,
            dtype=dtype,
            ops=ops,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b, s, h = hidden_states.shape
        flat = hidden_states.reshape(-1, h)
        topk_idx, topk_weight = self.gate(flat)

        # Fast zero-sync decode path for single-token generation on unquantized 3D weight banks.
        if flat.shape[0] == 1:
            with self.experts.gate_up_proj.bank_resident(flat) as gu_bank, self.experts.down_proj.bank_resident(flat) as d_bank:
                gu_w, _ = gu_bank._resident_bank
                d_w, _ = d_bank._resident_bank
                if not isinstance(gu_w, comfy.ops.QuantizedTensor) and not isinstance(d_w, comfy.ops.QuantizedTensor):
                    idx = topk_idx[0]
                    w = topk_weight[0].unsqueeze(-1)
                    x_vec = flat[0].unsqueeze(0).unsqueeze(-1).expand(idx.shape[0], -1, -1)
                    gu = torch.bmm(gu_w[idx], x_vec).squeeze(-1)
                    gate_v, up_v = gu.chunk(2, dim=-1)
                    act = F.silu(gate_v) * up_v
                    out = torch.bmm(d_w[idx], act.unsqueeze(-1)).squeeze(-1)
                    routed = (out.float() * w).sum(dim=0, keepdim=True).to(flat.dtype)
                    return routed.view(b, s, h) + self.shared_experts(hidden_states)

        routed = moe_experts_forward(
            flat,
            topk_idx,
            topk_weight,
            self.num_experts,
            self.experts.gate_up_proj,
            self.experts.down_proj,
            comfy.ops._swiglu_eager,
        )
        return routed.view(b, s, h).to(hidden_states.dtype) + self.shared_experts(hidden_states)


class LlamaMHA(nn.Module):
    """Standard Llama-style multi-head attention (used by Unlimited-SVG with use_mla=False)."""

    def __init__(self, config: UnlimitedSVGLLMConfig, device=None, dtype=None, ops=comfy.ops.manual_cast):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads

        self.q_proj = ops.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False, device=device, dtype=dtype)
        self.k_proj = ops.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False, device=device, dtype=dtype)
        self.v_proj = ops.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False, device=device, dtype=dtype)
        self.o_proj = ops.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False, device=device, dtype=dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: KVCache,
    ) -> torch.Tensor:
        b, s, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope_split_half(q, k, cos, sin)
        k, v = cache.append(k, v)

        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        if s == 1:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        elif k.shape[2] == s:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            n = k.shape[2]
            rows = torch.arange(n - s, n, device=q.device).view(-1, 1)
            mask = torch.arange(n, device=q.device).view(1, -1) <= rows
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        attn_out = attn_out.transpose(1, 2).reshape(b, s, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)


class DeepseekV2DecoderLayer(nn.Module):
    def __init__(
        self,
        config: UnlimitedSVGLLMConfig,
        layer_idx: int,
        device=None,
        dtype=None,
        ops=comfy.ops.manual_cast,
        expert_ops=None,
    ):
        super().__init__()
        self.self_attn = LlamaMHA(config, device=device, dtype=dtype, ops=ops)
        if layer_idx < config.first_k_dense_replace:
            self.mlp = SwiGLUMLP(config.hidden_size, config.intermediate_size, device=device, dtype=dtype, ops=ops)
        else:
            self.mlp = DeepseekV2MoE(config, device=device, dtype=dtype, ops=ops, expert_ops=expert_ops)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache: KVCache) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


EXPERT_KEY_RE = re.compile(r"^((?:.*\.)?mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")


def stack_experts(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Stack released per-expert weights into ComfyUI MoEExperts 3D banks.

    Produces:
      {prefix}.gate_up_proj.weight : [E, 2 * I, H]  (gate rows then up rows, matching _swiglu_eager)
      {prefix}.down_proj.weight    : [E, H, I]

    Idempotent on already-stacked or quantized checkpoints.
    """
    banks: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
    for key in list(state_dict.keys()):
        m = EXPERT_KEY_RE.match(key)
        if m:
            banks.setdefault(m.group(1), {}).setdefault(int(m.group(2)), {})[m.group(3)] = state_dict.pop(key)
    for prefix, experts in banks.items():
        order = sorted(experts)
        state_dict[f"{prefix}.gate_up_proj.weight"] = torch.stack(
            [torch.cat([experts[i]["gate_proj"], experts[i]["up_proj"]], dim=0) for i in order], dim=0
        )
        state_dict[f"{prefix}.down_proj.weight"] = torch.stack([experts[i]["down_proj"] for i in order], dim=0)
    return state_dict
