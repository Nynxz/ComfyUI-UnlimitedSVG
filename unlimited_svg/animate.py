"""Zero-dependency incremental SVG rasterizer and Baidu-style live-drawing timelapse renderer.

Pure Python + NumPy + Pillow (no cairosvg, resvg, rsvg-convert, or browser required).

Supports Unlimited-SVG's full SVG feature set:
  - <path> (M/L/H/V/C/S/Q/T/A/Z, absolute & relative, implicit repeats, compact flags)
  - <rect> (incl. rx/ry), <circle>, <ellipse>, <line>, <polygon>, <polyline>, <text>
  - <g> inherited presentation attributes, <defs>, <use href="#...">, nested 2D transforms
  - <linearGradient> & <radialGradient> (objectBoundingBox & userSpaceOnUse, href inheritance)
  - Exact `nonzero` and `evenodd` compound-path fill rules with 2x2 subpixel anti-aliasing
  - Incremental O(N) canvas painting for fast 60-240 frame timelapse animations
  - 3-panel showcase layout matching Baidu Unlimited-SVG's demo GIF:
      [ Original Image | Progressive SVG + Pointer Cursor | Live Syntax-Highlighted SVG Code ]
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from typing import Optional
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Color parsing
# ---------------------------------------------------------------------------

_NAMED_COLORS: dict[str, tuple[int, int, int, int]] = {
    "black": (0, 0, 0, 255),
    "white": (255, 255, 255, 255),
    "red": (255, 0, 0, 255),
    "green": (0, 128, 0, 255),
    "blue": (0, 0, 255, 255),
    "yellow": (255, 255, 0, 255),
    "cyan": (0, 255, 255, 255),
    "aqua": (0, 255, 255, 255),
    "magenta": (255, 0, 255, 255),
    "fuchsia": (255, 0, 255, 255),
    "gray": (128, 128, 128, 255),
    "grey": (128, 128, 128, 255),
    "silver": (192, 192, 192, 255),
    "darkgray": (169, 169, 169, 255),
    "darkgrey": (169, 169, 169, 255),
    "lightgray": (211, 211, 211, 255),
    "lightgrey": (211, 211, 211, 255),
    "dimgray": (105, 105, 105, 255),
    "orange": (255, 165, 0, 255),
    "pink": (255, 192, 203, 255),
    "purple": (128, 0, 128, 255),
    "brown": (165, 42, 42, 255),
    "navy": (0, 0, 128, 255),
    "teal": (0, 128, 128, 255),
    "olive": (128, 128, 0, 255),
    "maroon": (128, 0, 0, 255),
    "lime": (0, 255, 0, 255),
    "gold": (255, 215, 0, 255),
    "beige": (245, 245, 220, 255),
    "ivory": (255, 255, 240, 255),
    "tan": (210, 180, 140, 255),
    "coral": (255, 127, 80, 255),
    "salmon": (250, 128, 114, 255),
    "crimson": (220, 20, 60, 255),
    "indigo": (75, 0, 130, 255),
    "violet": (238, 130, 238, 255),
    "skyblue": (135, 206, 235, 255),
    "steelblue": (70, 130, 180, 255),
    "transparent": (0, 0, 0, 0),
}

_RGB_RE = re.compile(r"rgba?\(\s*([^)]+)\s*\)", re.IGNORECASE)
_URL_RE = re.compile(r"url\(\s*['\"]?#([^)'\"]+)['\"]?\s*\)", re.IGNORECASE)


def parse_color(val: Optional[str]) -> Optional[tuple[float, float, float, float]]:
    """Return RGBA floats in [0, 1], or None for 'none'/invalid."""
    if not val:
        return None
    s = val.strip().lower()
    if s in ("none", ""):
        return None
    if s in _NAMED_COLORS:
        r, g, b, a = _NAMED_COLORS[s]
        return (r / 255.0, g / 255.0, b / 255.0, a / 255.0)
    if s.startswith("#"):
        h = s[1:]
        try:
            if len(h) == 3:
                return (int(h[0] * 2, 16) / 255.0, int(h[1] * 2, 16) / 255.0, int(h[2] * 2, 16) / 255.0, 1.0)
            if len(h) == 4:
                return (
                    int(h[0] * 2, 16) / 255.0,
                    int(h[1] * 2, 16) / 255.0,
                    int(h[2] * 2, 16) / 255.0,
                    int(h[3] * 2, 16) / 255.0,
                )
            if len(h) == 6:
                return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0, 1.0)
            if len(h) == 8:
                return (
                    int(h[0:2], 16) / 255.0,
                    int(h[2:4], 16) / 255.0,
                    int(h[4:6], 16) / 255.0,
                    int(h[6:8], 16) / 255.0,
                )
        except ValueError:
            return None
    m = _RGB_RE.match(s)
    if m:
        parts = [p.strip() for p in re.split(r"[\s,/]+", m.group(1).strip()) if p.strip()]
        if len(parts) >= 3:
            def _ch(p: str) -> float:
                if p.endswith("%"):
                    return max(0.0, min(1.0, float(p[:-1]) / 100.0))
                return max(0.0, min(1.0, float(p) / 255.0))
            try:
                r, g, b = _ch(parts[0]), _ch(parts[1]), _ch(parts[2])
                a = 1.0
                if len(parts) >= 4:
                    a = float(parts[3][:-1]) / 100.0 if parts[3].endswith("%") else float(parts[3])
                    a = max(0.0, min(1.0, a))
                return (r, g, b, a)
            except ValueError:
                return None
    return None


def _parse_float(val: Optional[str], default: float = 0.0, ref: float = 1.0) -> float:
    if val is None:
        return default
    s = val.strip()
    if not s:
        return default
    try:
        if s.endswith("%"):
            return float(s[:-1]) / 100.0 * ref
        for unit in ("px", "pt", "em", "rem"):
            if s.endswith(unit):
                s = s[: -len(unit)]
                break
        return float(s)
    except ValueError:
        return default


def _parse_style(style_str: Optional[str]) -> dict[str, str]:
    if not style_str:
        return {}
    out: dict[str, str] = {}
    for item in style_str.split(";"):
        if ":" in item:
            k, v = item.split(":", 1)
            k, v = k.strip(), v.strip()
            if k:
                out[k] = v
    return out


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


# ---------------------------------------------------------------------------
# 2D Affine transforms (3x3 float64)
# ---------------------------------------------------------------------------

_TRANSFORM_RE = re.compile(r"([a-zA-Z]+)\s*\(([^)]*)\)")
_NUM_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


def parse_transform(tf_str: Optional[str]) -> np.ndarray:
    m = np.eye(3, dtype=np.float64)
    if not tf_str:
        return m
    for name, arg_str in _TRANSFORM_RE.findall(tf_str):
        args = [float(x) for x in _NUM_RE.findall(arg_str)]
        op = np.eye(3, dtype=np.float64)
        n = name.lower()
        if n == "translate" and len(args) >= 1:
            op[0, 2] = args[0]
            op[1, 2] = args[1] if len(args) >= 2 else 0.0
        elif n == "scale" and len(args) >= 1:
            op[0, 0] = args[0]
            op[1, 1] = args[1] if len(args) >= 2 else args[0]
        elif n == "rotate" and len(args) >= 1:
            rad = math.radians(args[0])
            c, s = math.cos(rad), math.sin(rad)
            if len(args) >= 3:
                cx, cy = args[1], args[2]
                t1 = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=np.float64)
                r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
                t2 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
                op = t1 @ r @ t2
            else:
                op = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
        elif n == "skewx" and len(args) >= 1:
            op[0, 1] = math.tan(math.radians(args[0]))
        elif n == "skewy" and len(args) >= 1:
            op[1, 0] = math.tan(math.radians(args[0]))
        elif n == "matrix" and len(args) >= 6:
            a, b, c, d, e, f = args[:6]
            op = np.array([[a, c, e], [b, d, f], [0, 0, 1]], dtype=np.float64)
        m = m @ op
    return m


def _apply_matrix(pts: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """Apply 3x3 affine matrix to (N, 2) points."""
    return pts @ mat[:2, :2].T + mat[:2, 2]


# ---------------------------------------------------------------------------
# SVG Path (`d="..."`) parser -> list of polylines (subpaths)
# ---------------------------------------------------------------------------

_PATH_TOK_RE = re.compile(r"([MmZzLlHhVvCcSsQqTtAa])|([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)")


def _subdivide_cubic(p0, p1, p2, p3, steps: int = 12) -> list[tuple[float, float]]:
    t = np.linspace(0.0, 1.0, steps + 1, dtype=np.float64)[1:]
    mt = 1.0 - t
    x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
    y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
    return list(zip(x.tolist(), y.tolist()))


def _subdivide_quad(p0, p1, p2, steps: int = 10) -> list[tuple[float, float]]:
    t = np.linspace(0.0, 1.0, steps + 1, dtype=np.float64)[1:]
    mt = 1.0 - t
    x = mt**2 * p0[0] + 2 * mt * t * p1[0] + t**2 * p2[0]
    y = mt**2 * p0[1] + 2 * mt * t * p1[1] + t**2 * p2[1]
    return list(zip(x.tolist(), y.tolist()))


def _subdivide_arc(x1, y1, rx, ry, phi_deg, large_arc, sweep, x2, y2, steps: int = 16) -> list[tuple[float, float]]:
    if (x1 == x2 and y1 == y2) or rx == 0.0 or ry == 0.0:
        return [(x2, y2)]
    rx, ry = abs(rx), abs(ry)
    phi = math.radians(phi_deg % 360.0)
    cos_p, sin_p = math.cos(phi), math.sin(phi)
    dx2, dy2 = (x1 - x2) * 0.5, (y1 - y2) * 0.5
    x1p = cos_p * dx2 + sin_p * dy2
    y1p = -sin_p * dx2 + cos_p * dy2

    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1.0:
        s = math.sqrt(lam)
        rx *= s
        ry *= s

    num = max(0.0, rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p)
    den = rx * rx * y1p * y1p + ry * ry * x1p * x1p
    coef = math.sqrt(num / den) if den > 1e-12 else 0.0
    if large_arc == sweep:
        coef = -coef
    cxp = coef * (rx * y1p / ry)
    cyp = coef * (-ry * x1p / rx)
    cx = cos_p * cxp - sin_p * cyp + (x1 + x2) * 0.5
    cy = sin_p * cxp + cos_p * cyp + (y1 + y2) * 0.5

    def _angle(ux, uy, vx, vy):
        dot = ux * vx + uy * vy
        norm = math.hypot(ux, uy) * math.hypot(vx, vy)
        ang = math.acos(max(-1.0, min(1.0, dot / norm))) if norm > 1e-12 else 0.0
        return -ang if (ux * vy - uy * vx) < 0 else ang

    vx1, vy1 = (x1p - cxp) / rx, (y1p - cyp) / ry
    vx2, vy2 = (-x1p - cxp) / rx, (-y1p - cyp) / ry
    theta1 = _angle(1.0, 0.0, vx1, vy1)
    dtheta = _angle(vx1, vy1, vx2, vy2)
    if not sweep and dtheta > 0:
        dtheta -= 2.0 * math.pi
    elif sweep and dtheta < 0:
        dtheta += 2.0 * math.pi

    angles = np.linspace(theta1, theta1 + dtheta, steps + 1)[1:]
    ex = rx * np.cos(angles)
    ey = ry * np.sin(angles)
    px = cos_p * ex - sin_p * ey + cx
    py = sin_p * ex + cos_p * ey + cy
    return list(zip(px.tolist(), py.tolist()))


def parse_path_d(d: str) -> list[tuple[np.ndarray, bool]]:
    """Parse SVG path `d` into list of `(points [N, 2], closed_bool)` subpaths."""
    # Tokenize while respecting packed arc flags (`a5 5 0 015 5`)
    subpaths: list[tuple[np.ndarray, bool]] = []
    cur_pts: list[tuple[float, float]] = []

    cx = cy = 0.0
    sx = sy = 0.0
    last_ctrl = None
    last_cmd = ""
    cmd = ""
    i = 0
    n = len(d)

    def _skip_ws():
        nonlocal i
        while i < n and d[i] in " \t\r\n,":
            i += 1

    def _read_num() -> Optional[float]:
        nonlocal i
        _skip_ws()
        if i >= n:
            return None
        m = _NUM_RE.match(d, i)
        if not m:
            return None
        i = m.end()
        return float(m.group(0))

    def _read_flag() -> Optional[int]:
        nonlocal i
        _skip_ws()
        if i < n and d[i] in ("0", "1"):
            val = 1 if d[i] == "1" else 0
            i += 1
            return val
        return None

    def _flush(closed: bool):
        nonlocal cur_pts
        if len(cur_pts) >= 2:
            subpaths.append((np.asarray(cur_pts, dtype=np.float64), closed))
        cur_pts = []

    while True:
        _skip_ws()
        if i >= n:
            break
        ch = d[i]
        if ch.isalpha():
            cmd = ch
            i += 1
        elif not cmd:
            break
        else:
            if cmd == "M":
                cmd = "L"
            elif cmd == "m":
                cmd = "l"

        rel = cmd.islower()
        u = cmd.upper()

        if u == "Z":
            if cur_pts:
                if cur_pts[-1] != (sx, sy):
                    cur_pts.append((sx, sy))
                _flush(True)
            cx, cy = sx, sy
            last_ctrl = None
            last_cmd = cmd
            cmd = ""
            continue

        if u == "M":
            x, y = _read_num(), _read_num()
            if x is None or y is None:
                break
            _flush(False)
            cx, cy = (cx + x, cy + y) if rel else (x, y)
            sx, sy = cx, cy
            cur_pts = [(cx, cy)]
            last_ctrl = None
        elif u == "L":
            x, y = _read_num(), _read_num()
            if x is None or y is None:
                break
            cx, cy = (cx + x, cy + y) if rel else (x, y)
            if not cur_pts:
                cur_pts = [(cx, cy)]
            else:
                cur_pts.append((cx, cy))
            last_ctrl = None
        elif u == "H":
            x = _read_num()
            if x is None:
                break
            cx = cx + x if rel else x
            cur_pts.append((cx, cy))
            last_ctrl = None
        elif u == "V":
            y = _read_num()
            if y is None:
                break
            cy = cy + y if rel else y
            cur_pts.append((cx, cy))
            last_ctrl = None
        elif u == "C":
            vals = [_read_num() for _ in range(6)]
            if any(v is None for v in vals):
                break
            x1, y1, x2, y2, x, y = vals  # type: ignore
            if rel:
                x1, y1, x2, y2, x, y = cx + x1, cy + y1, cx + x2, cy + y2, cx + x, cy + y
            cur_pts.extend(_subdivide_cubic((cx, cy), (x1, y1), (x2, y2), (x, y)))
            last_ctrl = (x2, y2)
            cx, cy = x, y
        elif u == "S":
            vals = [_read_num() for _ in range(4)]
            if any(v is None for v in vals):
                break
            x2, y2, x, y = vals  # type: ignore
            if rel:
                x2, y2, x, y = cx + x2, cy + y2, cx + x, cy + y
            if last_cmd.upper() in ("C", "S") and last_ctrl is not None:
                x1, y1 = 2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1]
            else:
                x1, y1 = cx, cy
            cur_pts.extend(_subdivide_cubic((cx, cy), (x1, y1), (x2, y2), (x, y)))
            last_ctrl = (x2, y2)
            cx, cy = x, y
        elif u == "Q":
            vals = [_read_num() for _ in range(4)]
            if any(v is None for v in vals):
                break
            x1, y1, x, y = vals  # type: ignore
            if rel:
                x1, y1, x, y = cx + x1, cy + y1, cx + x, cy + y
            cur_pts.extend(_subdivide_quad((cx, cy), (x1, y1), (x, y)))
            last_ctrl = (x1, y1)
            cx, cy = x, y
        elif u == "T":
            vals = [_read_num() for _ in range(2)]
            if any(v is None for v in vals):
                break
            x, y = vals  # type: ignore
            if rel:
                x, y = cx + x, cy + y
            if last_cmd.upper() in ("Q", "T") and last_ctrl is not None:
                x1, y1 = 2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1]
            else:
                x1, y1 = cx, cy
            cur_pts.extend(_subdivide_quad((cx, cy), (x1, y1), (x, y)))
            last_ctrl = (x1, y1)
            cx, cy = x, y
        elif u == "A":
            rx, ry, rot = _read_num(), _read_num(), _read_num()
            fa, fs = _read_flag(), _read_flag()
            x, y = _read_num(), _read_num()
            if None in (rx, ry, rot, fa, fs, x, y):
                break
            if rel:
                x, y = cx + x, cy + y  # type: ignore
            cur_pts.extend(_subdivide_arc(cx, cy, rx, ry, rot, bool(fa), bool(fs), x, y))  # type: ignore
            cx, cy = x, y  # type: ignore
            last_ctrl = None
        else:
            break
        last_cmd = cmd

    _flush(False)
    return subpaths


# ---------------------------------------------------------------------------
# Gradient definitions & evaluation
# ---------------------------------------------------------------------------


@dataclass
class GradientDef:
    kind: str  # "linear" | "radial"
    units: str  # "objectBoundingBox" | "userSpaceOnUse"
    params: dict[str, float]
    stops: list[tuple[float, tuple[float, float, float, float]]]  # (offset, rgba)
    transform: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))


def _eval_gradient(
    grad: GradientDef,
    xs: np.ndarray,
    ys: np.ndarray,
    obj_bbox: tuple[float, float, float, float],
    inv_view: np.ndarray,
) -> np.ndarray:
    """Evaluate gradient over pixel grid (xs [W], ys [H]) -> RGBA float32 (H, W, 4)."""
    H, W = len(ys), len(xs)
    if not grad.stops:
        return np.zeros((H, W, 4), dtype=np.float32)

    gx, gy = np.meshgrid(xs, ys)
    # Map canvas pixel coords back to SVG user-space coords
    ux = inv_view[0, 0] * gx + inv_view[0, 1] * gy + inv_view[0, 2]
    uy = inv_view[1, 0] * gx + inv_view[1, 1] * gy + inv_view[1, 2]

    # Apply inverse gradientTransform if non-identity
    if not np.allclose(grad.transform, np.eye(3)):
        try:
            inv_gt = np.linalg.inv(grad.transform)
            ux_new = inv_gt[0, 0] * ux + inv_gt[0, 1] * uy + inv_gt[0, 2]
            uy_new = inv_gt[1, 0] * ux + inv_gt[1, 1] * uy + inv_gt[1, 2]
            ux, uy = ux_new, uy_new
        except np.linalg.LinAlgError:
            pass

    bx0, by0, bw, bh = obj_bbox
    if grad.units == "objectBoundingBox":
        ux = (ux - bx0) / max(bw, 1e-6)
        uy = (uy - by0) / max(bh, 1e-6)

    if grad.kind == "linear":
        x1, y1 = grad.params.get("x1", 0.0), grad.params.get("y1", 0.0)
        x2, y2 = grad.params.get("x2", 1.0), grad.params.get("y2", 0.0)
        dx, dy = x2 - x1, y2 - y1
        denom = dx * dx + dy * dy
        if denom < 1e-12:
            t = np.zeros_like(ux)
        else:
            t = ((ux - x1) * dx + (uy - y1) * dy) / denom
    else:
        cx = grad.params.get("cx", 0.5)
        cy = grad.params.get("cy", 0.5)
        r = max(grad.params.get("r", 0.5), 1e-6)
        t = np.hypot(ux - cx, uy - cy) / r

    t = np.clip(t, 0.0, 1.0).astype(np.float32)
    offsets = np.asarray([s[0] for s in grad.stops], dtype=np.float32)
    colors = np.asarray([s[1] for s in grad.stops], dtype=np.float32)  # (S, 4)

    rgba = np.empty((H, W, 4), dtype=np.float32)
    flat_t = t.ravel()
    for c in range(4):
        rgba[..., c] = np.interp(flat_t, offsets, colors[:, c]).reshape(H, W)
    return rgba


# ---------------------------------------------------------------------------
# Fast 2x2 SSAA vectorized scanline rasterizer (nonzero & evenodd)
# ---------------------------------------------------------------------------


def _rasterize_subpaths_aa(
    subpaths: list[np.ndarray],
    canvas_w: int,
    canvas_h: int,
    fill_rule: str = "nonzero",
) -> Optional[tuple[int, int, int, int, np.ndarray]]:
    """Rasterize transformed subpaths with 2x2 subpixel AA on a tight bounding box.

    Returns (x0, y0, x1, y1, coverage_float32[y1-y0, x1-x0]) or None if empty/off-screen.
    """
    edge_x1: list[np.ndarray] = []
    edge_y1: list[np.ndarray] = []
    edge_x2: list[np.ndarray] = []
    edge_y2: list[np.ndarray] = []

    min_x, min_y = float("inf"), float("inf")
    max_x, max_y = float("-inf"), float("-inf")

    for pts in subpaths:
        if len(pts) < 3:
            continue
        # Ensure closed ring
        if pts[0, 0] != pts[-1, 0] or pts[0, 1] != pts[-1, 1]:
            p = np.vstack([pts, pts[0:1]])
        else:
            p = pts
        min_x = min(min_x, float(p[:, 0].min()))
        max_x = max(max_x, float(p[:, 0].max()))
        min_y = min(min_y, float(p[:, 1].min()))
        max_y = max(max_y, float(p[:, 1].max()))
        edge_x1.append(p[:-1, 0])
        edge_y1.append(p[:-1, 1])
        edge_x2.append(p[1:, 0])
        edge_y2.append(p[1:, 1])

    if not edge_x1:
        return None

    x0 = max(0, int(math.floor(min_x)))
    y0 = max(0, int(math.floor(min_y)))
    x1 = min(canvas_w, int(math.ceil(max_x)))
    y1 = min(canvas_h, int(math.ceil(max_y)))
    if x1 <= x0 or y1 <= y0:
        return None

    ex1 = np.concatenate(edge_x1)
    ey1 = np.concatenate(edge_y1)
    ex2 = np.concatenate(edge_x2)
    ey2 = np.concatenate(edge_y2)

    # Drop horizontal edges
    dy = ey2 - ey1
    keep = np.abs(dy) > 1e-9
    if not np.any(keep):
        return None
    ex1, ey1, ex2, ey2, dy = ex1[keep], ey1[keep], ex2[keep], ey2[keep], dy[keep]
    slope = (ex2 - ex1) / dy
    ymin = np.minimum(ey1, ey2)
    ymax = np.maximum(ey1, ey2)
    dirs = np.where(dy > 0, 1, -1).astype(np.int32)

    bw = x1 - x0
    bh = y1 - y0
    ss_w = bw * 2
    ss_h = bh * 2
    # Subpixel y centers: y0 + 0.25, y0 + 0.75, ...
    # Subpixel x centers: x0 + 0.25, x0 + 0.75, ... -> col = ceil((x - x0)*2 - 0.5)
    diff = np.zeros((ss_h, ss_w + 1), dtype=np.int32)

    # Compute row ranges per edge: ymin <= y0 + 0.25 + 0.5*r < ymax
    r_start = np.maximum(0, np.ceil((ymin - y0 - 0.25) * 2.0).astype(np.int32))
    r_end = np.minimum(ss_h, np.ceil((ymax - y0 - 0.25) * 2.0).astype(np.int32))
    valid = r_end > r_start
    if not np.any(valid):
        return None

    r_start = r_start[valid]
    r_end = r_end[valid]
    ex1, ey1, slope, dirs = ex1[valid], ey1[valid], slope[valid], dirs[valid]

    counts = r_end - r_start
    total = int(counts.sum())
    if total == 0:
        return None

    # Vectorized expansion of active (edge, scanline) pairs
    edge_ids = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    # Row offsets within each edge
    starts_rep = np.repeat(r_start, counts)
    offsets = np.arange(total, dtype=np.int32) - np.repeat(np.cumsum(counts) - counts, counts)
    rows = starts_rep + offsets

    ys = y0 + 0.25 + 0.5 * rows
    xs = ex1[edge_ids] + (ys - ey1[edge_ids]) * slope[edge_ids]
    cols = np.clip(np.ceil((xs - x0) * 2.0 - 0.5).astype(np.int32), 0, ss_w)

    if fill_rule == "evenodd":
        np.add.at(diff, (rows, cols), 1)
        inside = (np.cumsum(diff[:, :-1], axis=1) & 1) != 0
    else:
        np.add.at(diff, (rows, cols), dirs[edge_ids])
        inside = np.cumsum(diff[:, :-1], axis=1) != 0

    cov = inside.reshape(bh, 2, bw, 2).mean(axis=(1, 3), dtype=np.float32)
    return x0, y0, x1, y1, cov


def _rasterize_stroke_aa(
    subpaths: list[tuple[np.ndarray, bool]],
    stroke_width_px: float,
    canvas_w: int,
    canvas_h: int,
) -> Optional[tuple[int, int, int, int, np.ndarray]]:
    """Rasterize stroked polylines at 2x supersampling on a tight bounding box."""
    if stroke_width_px <= 0.05 or not subpaths:
        return None
    min_x, min_y = float("inf"), float("inf")
    max_x, max_y = float("-inf"), float("-inf")
    for pts, _ in subpaths:
        if len(pts) < 2:
            continue
        min_x = min(min_x, float(pts[:, 0].min()))
        max_x = max(max_x, float(pts[:, 0].max()))
        min_y = min(min_y, float(pts[:, 1].min()))
        max_y = max(max_y, float(pts[:, 1].max()))
    if not math.isfinite(min_x):
        return None

    pad = int(math.ceil(stroke_width_px * 0.75)) + 2
    x0 = max(0, int(math.floor(min_x)) - pad)
    y0 = max(0, int(math.floor(min_y)) - pad)
    x1 = min(canvas_w, int(math.ceil(max_x)) + pad)
    y1 = min(canvas_h, int(math.ceil(max_y)) + pad)
    if x1 <= x0 or y1 <= y0:
        return None

    bw, bh = x1 - x0, y1 - y0
    mask_im = Image.new("L", (bw * 2, bh * 2), 0)
    draw = ImageDraw.Draw(mask_im)
    w2 = max(1, int(round(stroke_width_px * 2.0)))
    r2 = w2 * 0.5

    for pts, closed in subpaths:
        if len(pts) < 2:
            continue
        xy = [((float(p[0]) - x0) * 2.0, (float(p[1]) - y0) * 2.0) for p in pts]
        if closed and xy[0] != xy[-1]:
            xy.append(xy[0])
        draw.line(xy, fill=255, width=w2, joint="curve")
        if w2 >= 3:
            for px, py in (xy[0], xy[-1]):
                draw.ellipse((px - r2, py - r2, px + r2, py + r2), fill=255)

    arr = np.asarray(mask_im, dtype=np.float32).reshape(bh, 2, bw, 2).mean(axis=(1, 3)) / 255.0
    return x0, y0, x1, y1, arr


def _composite_solid(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, cov: np.ndarray, rgba: tuple[float, float, float, float]) -> None:
    alpha = cov * rgba[3]
    if not np.any(alpha > 1e-4):
        return
    a = alpha[..., None]
    dst = canvas[y0:y1, x0:x1]
    src_rgb = np.asarray(rgba[:3], dtype=np.float32)
    dst[..., :3] = dst[..., :3] * (1.0 - a) + src_rgb * a
    dst[..., 3] = dst[..., 3] * (1.0 - alpha) + alpha


def _composite_rgba(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, cov: np.ndarray, rgba_grid: np.ndarray, opacity: float) -> None:
    alpha = cov * rgba_grid[..., 3] * opacity
    if not np.any(alpha > 1e-4):
        return
    a = alpha[..., None]
    dst = canvas[y0:y1, x0:x1]
    dst[..., :3] = dst[..., :3] * (1.0 - a) + rgba_grid[..., :3] * a
    dst[..., 3] = dst[..., 3] * (1.0 - alpha) + alpha


# ---------------------------------------------------------------------------
# SVG Document Parser -> flat ordered list of DrawCommands
# ---------------------------------------------------------------------------


@dataclass
class DrawCommand:
    kind: str  # "shape" | "text"
    subpaths: list[tuple[np.ndarray, bool]] = field(default_factory=list)
    user_bbox: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    fill: Optional[str] = "black"
    fill_opacity: float = 1.0
    fill_rule: str = "nonzero"
    stroke: Optional[str] = None
    stroke_width: float = 1.0
    stroke_opacity: float = 1.0
    opacity: float = 1.0
    matrix: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    text: str = ""
    text_pos: tuple[float, float] = (0.0, 0.0)
    font_size: float = 16.0
    text_anchor: str = "start"
    source_end: int = 0
    cursor_xy: tuple[float, float] = (0.0, 0.0)


_DRAWABLE_TAGS = {"path", "rect", "circle", "ellipse", "line", "polygon", "polyline", "use", "text"}
_TAG_SPAN_RE = re.compile(
    r"<!--.*?-->|<(/?)\s*(?:[A-Za-z_][\w.-]*:)?([A-Za-z_][\w.-]*)\b[^>]*?(/?)>",
    re.DOTALL,
)


def _find_drawable_source_spans(svg_text: str) -> list[int]:
    """Return end character index in `svg_text` for each drawable element outside <defs>/<clipPath>."""
    spans: list[int] = []
    skip_depth = 0
    for m in _TAG_SPAN_RE.finditer(svg_text):
        closing, name, self_close = m.group(1), m.group(2), m.group(3)
        if name is None:
            continue
        lname = name.lower()
        if lname in ("defs", "clippath", "mask", "symbol"):
            if closing:
                skip_depth = max(0, skip_depth - 1)
            elif not self_close:
                skip_depth += 1
            continue
        if skip_depth == 0 and not closing and lname in _DRAWABLE_TAGS:
            spans.append(m.end())
    return spans


def _shape_to_subpaths(tag: str, attrib: dict[str, str]) -> list[tuple[np.ndarray, bool]]:
    if tag == "path":
        return parse_path_d(attrib.get("d", ""))
    if tag == "rect":
        x = _parse_float(attrib.get("x"), 0.0)
        y = _parse_float(attrib.get("y"), 0.0)
        w = _parse_float(attrib.get("width"), 0.0)
        h = _parse_float(attrib.get("height"), 0.0)
        if w <= 0 or h <= 0:
            return []
        rx = _parse_float(attrib.get("rx"), 0.0)
        ry = _parse_float(attrib.get("ry"), rx)
        rx = min(rx, w * 0.5)
        ry = min(ry, h * 0.5)
        if rx > 0 and ry > 0:
            d = (
                f"M{x + rx} {y} H{x + w - rx} A{rx} {ry} 0 0 1 {x + w} {y + ry} "
                f"V{y + h - ry} A{rx} {ry} 0 0 1 {x + w - rx} {y + h} "
                f"H{x + rx} A{rx} {ry} 0 0 1 {x} {y + h - ry} "
                f"V{y + ry} A{rx} {ry} 0 0 1 {x + rx} {y} Z"
            )
            return parse_path_d(d)
        pts = np.asarray([[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]], dtype=np.float64)
        return [(pts, True)]
    if tag == "circle":
        cx = _parse_float(attrib.get("cx"), 0.0)
        cy = _parse_float(attrib.get("cy"), 0.0)
        r = _parse_float(attrib.get("r"), 0.0)
        if r <= 0:
            return []
        ang = np.linspace(0.0, 2.0 * math.pi, 49)
        pts = np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang)], axis=1)
        return [(pts, True)]
    if tag == "ellipse":
        cx = _parse_float(attrib.get("cx"), 0.0)
        cy = _parse_float(attrib.get("cy"), 0.0)
        rx = _parse_float(attrib.get("rx"), 0.0)
        ry = _parse_float(attrib.get("ry"), 0.0)
        if rx <= 0 or ry <= 0:
            return []
        ang = np.linspace(0.0, 2.0 * math.pi, 49)
        pts = np.stack([cx + rx * np.cos(ang), cy + ry * np.sin(ang)], axis=1)
        return [(pts, True)]
    if tag == "line":
        x1 = _parse_float(attrib.get("x1"), 0.0)
        y1 = _parse_float(attrib.get("y1"), 0.0)
        x2 = _parse_float(attrib.get("x2"), 0.0)
        y2 = _parse_float(attrib.get("y2"), 0.0)
        return [(np.asarray([[x1, y1], [x2, y2]], dtype=np.float64), False)]
    if tag in ("polygon", "polyline"):
        nums = [float(v) for v in _NUM_RE.findall(attrib.get("points", ""))]
        if len(nums) < 4:
            return []
        pts = np.asarray(nums[: (len(nums) // 2) * 2], dtype=np.float64).reshape(-1, 2)
        closed = tag == "polygon"
        if closed:
            pts = np.vstack([pts, pts[0:1]])
        return [(pts, closed)]
    return []


def parse_svg_document(
    svg_text: str,
    canvas_w: int,
    canvas_h: int,
    crop_aspect: Optional[tuple[int, int]] = None,
) -> tuple[list[DrawCommand], dict[str, GradientDef], tuple[float, float, float, float]]:
    """Parse SVG XML into ordered DrawCommands mapped onto `(canvas_w, canvas_h)`."""
    root = ET.fromstring(svg_text)

    # 1. Resolve viewBox
    vb = root.attrib.get("viewBox")
    if vb:
        parts = [float(x) for x in _NUM_RE.findall(vb)]
        vx, vy, vw, vh = parts[:4] if len(parts) >= 4 else (0.0, 0.0, 1024.0, 1024.0)
    else:
        vx, vy = 0.0, 0.0
        vw = _parse_float(root.attrib.get("width"), 1024.0)
        vh = _parse_float(root.attrib.get("height"), 1024.0)

    # Optionally align a square Unlimited-SVG viewBox to the original non-square image aspect ratio
    if crop_aspect is not None and abs(vw - vh) < 1e-3:
        ow, oh = crop_aspect
        if ow > 0 and oh > 0 and ow != oh:
            if ow > oh:
                new_h = vh * (oh / float(ow))
                vy = vy + (vh - new_h) * 0.5
                vh = new_h
            else:
                new_w = vw * (ow / float(oh))
                vx = vx + (vw - new_w) * 0.5
                vw = new_w

    # Fit viewBox cleanly into (canvas_w, canvas_h) preserving aspect ratio
    scale = min(canvas_w / max(vw, 1e-6), canvas_h / max(vh, 1e-6))
    tx = (canvas_w - vw * scale) * 0.5 - vx * scale
    ty = (canvas_h - vh * scale) * 0.5 - vy * scale
    view_mat = np.array([[scale, 0.0, tx], [0.0, scale, ty], [0.0, 0.0, 1.0]], dtype=np.float64)

    # 2. Index elements by id and collect gradients
    id_map: dict[str, ET.Element] = {}
    raw_grads: dict[str, ET.Element] = {}
    for elem in root.iter():
        eid = elem.attrib.get("id")
        if eid:
            id_map[eid] = elem
            if _strip_ns(elem.tag) in ("linearGradient", "radialGradient"):
                raw_grads[eid] = elem

    gradients: dict[str, GradientDef] = {}

    def _build_grad(gid: str, depth: int = 0) -> Optional[GradientDef]:
        if gid in gradients:
            return gradients[gid]
        if gid not in raw_grads or depth > 6:
            return None
        el = raw_grads[gid]
        href = el.attrib.get("href") or el.attrib.get("{http://www.w3.org/1999/xlink}href")
        base = _build_grad(href.lstrip("#"), depth + 1) if href and href.startswith("#") else None
        kind = "linear" if _strip_ns(el.tag) == "linearGradient" else "radial"
        units = el.attrib.get("gradientUnits", base.units if base else "objectBoundingBox")
        params = dict(base.params) if base else {}
        if kind == "linear":
            for k, dft in (("x1", 0.0), ("y1", 0.0), ("x2", 1.0), ("y2", 0.0)):
                if k in el.attrib:
                    ref = 1.0 if units == "objectBoundingBox" else (vw if "x" in k else vh)
                    params[k] = _parse_float(el.attrib[k], dft, ref=ref)
                elif k not in params:
                    params[k] = dft
        else:
            for k, dft in (("cx", 0.5), ("cy", 0.5), ("r", 0.5)):
                if k in el.attrib:
                    ref = 1.0 if units == "objectBoundingBox" else max(vw, vh)
                    params[k] = _parse_float(el.attrib[k], dft, ref=ref)
                elif k not in params:
                    params[k] = dft

        stops: list[tuple[float, tuple[float, float, float, float]]] = []
        for ch in el:
            if _strip_ns(ch.tag) == "stop":
                st = _parse_style(ch.attrib.get("style"))
                off = _parse_float(ch.attrib.get("offset", st.get("offset")), 0.0, ref=1.0)
                col_s = ch.attrib.get("stop-color", st.get("stop-color", "black"))
                sop = _parse_float(ch.attrib.get("stop-opacity", st.get("stop-opacity")), 1.0)
                rgba = parse_color(col_s) or (0.0, 0.0, 0.0, 1.0)
                stops.append((max(0.0, min(1.0, off)), (rgba[0], rgba[1], rgba[2], rgba[3] * sop)))
        if not stops and base:
            stops = list(base.stops)
        stops.sort(key=lambda s: s[0])
        tf = parse_transform(el.attrib.get("gradientTransform")) if "gradientTransform" in el.attrib else (
            base.transform.copy() if base else np.eye(3, dtype=np.float64)
        )
        gdef = GradientDef(kind=kind, units=units, params=params, stops=stops, transform=tf)
        gradients[gid] = gdef
        return gdef

    for gid in raw_grads:
        _build_grad(gid)

    # 3. Traverse DOM in document order, tracking inherited styles & source spans
    spans = _find_drawable_source_spans(svg_text)
    span_idx = 0
    commands: list[DrawCommand] = []

    default_state = {
        "fill": "black",
        "fill-opacity": 1.0,
        "fill-rule": "nonzero",
        "stroke": "none",
        "stroke-width": 1.0,
        "stroke-opacity": 1.0,
        "opacity": 1.0,
        "font-size": 16.0,
        "text-anchor": "start",
    }

    def _merge_state(parent: dict, el: ET.Element) -> dict:
        s = dict(parent)
        st = _parse_style(el.attrib.get("style"))
        merged = {**st, **el.attrib}
        if "fill" in merged:
            s["fill"] = merged["fill"]
        if "fill-opacity" in merged:
            s["fill-opacity"] = _parse_float(merged["fill-opacity"], 1.0)
        if "fill-rule" in merged:
            s["fill-rule"] = merged["fill-rule"].strip().lower()
        if "stroke" in merged:
            s["stroke"] = merged["stroke"]
        if "stroke-width" in merged:
            s["stroke-width"] = _parse_float(merged["stroke-width"], 1.0)
        if "stroke-opacity" in merged:
            s["stroke-opacity"] = _parse_float(merged["stroke-opacity"], 1.0)
        if "opacity" in merged:
            s["opacity"] = s["opacity"] * _parse_float(merged["opacity"], 1.0)
        if "font-size" in merged:
            s["font-size"] = _parse_float(merged["font-size"], s["font-size"])
        if "text-anchor" in merged:
            s["text-anchor"] = merged["text-anchor"].strip().lower()
        return s

    def _emit_element(el: ET.Element, parent_state: dict, parent_mat: np.ndarray, src_end: Optional[int], in_use: bool = False):
        nonlocal span_idx
        tag = _strip_ns(el.tag)
        if tag in ("defs", "clipPath", "mask", "symbol", "metadata", "title", "desc", "style"):
            return

        state = _merge_state(parent_state, el)
        mat = parent_mat @ parse_transform(el.attrib.get("transform"))

        cur_end = src_end
        if not in_use and tag in _DRAWABLE_TAGS:
            cur_end = spans[span_idx] if span_idx < len(spans) else len(svg_text)
            span_idx += 1

        if tag in ("svg", "g", "a"):
            for ch in el:
                _emit_element(ch, state, mat, cur_end, in_use=in_use)
            return

        if tag == "use":
            href = el.attrib.get("href") or el.attrib.get("{http://www.w3.org/1999/xlink}href")
            if href and href.startswith("#") and href[1:] in id_map:
                ux = _parse_float(el.attrib.get("x"), 0.0)
                uy = _parse_float(el.attrib.get("y"), 0.0)
                use_mat = mat @ np.array([[1, 0, ux], [0, 1, uy], [0, 0, 1]], dtype=np.float64)
                _emit_element(id_map[href[1:]], state, use_mat, cur_end, in_use=True)
            return

        if tag == "text":
            txt = "".join(el.itertext()).strip()
            if txt:
                x = _parse_float(el.attrib.get("x"), 0.0)
                y = _parse_float(el.attrib.get("y"), 0.0)
                tp = _apply_matrix(np.asarray([[x, y]], dtype=np.float64), mat)[0]
                sx_scale = math.hypot(mat[0, 0], mat[1, 0])
                commands.append(
                    DrawCommand(
                        kind="text",
                        fill=state["fill"],
                        fill_opacity=state["fill-opacity"],
                        opacity=state["opacity"],
                        matrix=mat,
                        text=txt,
                        text_pos=(float(tp[0]), float(tp[1])),
                        font_size=max(4.0, state["font-size"] * sx_scale),
                        text_anchor=state["text-anchor"],
                        source_end=cur_end or len(svg_text),
                        cursor_xy=(float(tp[0]), float(tp[1])),
                    )
                )
            return

        if tag in _DRAWABLE_TAGS:
            raw_subs = _shape_to_subpaths(tag, el.attrib)
            if not raw_subs:
                return
            all_raw = np.vstack([p for p, _ in raw_subs])
            ux0, uy0 = float(all_raw[:, 0].min()), float(all_raw[:, 1].min())
            uw, uh = float(all_raw[:, 0].max() - ux0), float(all_raw[:, 1].max() - uy0)

            tx_subs = [(_apply_matrix(p, mat), closed) for p, closed in raw_subs]
            all_tx = np.vstack([p for p, _ in tx_subs])
            cx = float(all_tx[:, 0].mean())
            cy = float(all_tx[:, 1].mean())
            scale_factor = math.sqrt(abs(mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0]))
            commands.append(
                DrawCommand(
                    kind="shape",
                    subpaths=tx_subs,
                    user_bbox=(ux0, uy0, uw, uh),
                    fill=state["fill"],
                    fill_opacity=state["fill-opacity"],
                    fill_rule=state["fill-rule"],
                    stroke=state["stroke"],
                    stroke_width=state["stroke-width"] * scale_factor,
                    stroke_opacity=state["stroke-opacity"],
                    opacity=state["opacity"],
                    matrix=mat,
                    source_end=cur_end or len(svg_text),
                    cursor_xy=(cx, cy),
                )
            )

    _emit_element(root, default_state, view_mat, None, in_use=False)
    return commands, gradients, (vx, vy, vw, vh)


def paint_command(
    canvas: np.ndarray,
    cmd: DrawCommand,
    gradients: dict[str, GradientDef],
    font_cache: dict[int, ImageFont.FreeTypeFont],
) -> None:
    """Paint a single DrawCommand incrementally onto float32 RGBA `canvas` (H, W, 4)."""
    H, W = canvas.shape[:2]
    if cmd.opacity <= 1e-4:
        return

    if cmd.kind == "text":
        rgba = parse_color(cmd.fill)
        if rgba is None:
            return
        alpha = rgba[3] * cmd.fill_opacity * cmd.opacity
        if alpha <= 1e-4:
            return
        fsize = max(6, int(round(cmd.font_size)))
        if fsize not in font_cache:
            font_cache[fsize] = _load_font(fsize, mono=False)
        font = font_cache[fsize]
        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        anchor = {"start": "ls", "middle": "ms", "end": "rs"}.get(cmd.text_anchor, "ls")
        col_u8 = (
            int(round(rgba[0] * 255)),
            int(round(rgba[1] * 255)),
            int(round(rgba[2] * 255)),
            int(round(alpha * 255)),
        )
        try:
            draw.text(cmd.text_pos, cmd.text, fill=col_u8, font=font, anchor=anchor)
        except Exception:
            draw.text(cmd.text_pos, cmd.text, fill=col_u8, font=font)
        ov = np.asarray(overlay, dtype=np.float32) / 255.0
        a = ov[..., 3:4]
        canvas[..., :3] = canvas[..., :3] * (1.0 - a) + ov[..., :3] * a
        canvas[..., 3] = canvas[..., 3] * (1.0 - ov[..., 3]) + ov[..., 3]
        return

    # 1. Fill
    fill_str = (cmd.fill or "").strip()
    if fill_str and fill_str.lower() != "none":
        res = _rasterize_subpaths_aa([p for p, _ in cmd.subpaths], W, H, fill_rule=cmd.fill_rule)
        if res is not None:
            x0, y0, x1, y1, cov = res
            url_m = _URL_RE.match(fill_str)
            if url_m and url_m.group(1) in gradients:
                gdef = gradients[url_m.group(1)]
                try:
                    inv_m = np.linalg.inv(cmd.matrix)
                except np.linalg.LinAlgError:
                    inv_m = np.eye(3, dtype=np.float64)
                xs = np.arange(x0, x1, dtype=np.float64) + 0.5
                ys = np.arange(y0, y1, dtype=np.float64) + 0.5
                g_rgba = _eval_gradient(gdef, xs, ys, cmd.user_bbox, inv_m)
                _composite_rgba(canvas, x0, y0, x1, y1, cov, g_rgba, cmd.fill_opacity * cmd.opacity)
            else:
                rgba = parse_color(fill_str)
                if rgba is not None:
                    eff = (rgba[0], rgba[1], rgba[2], rgba[3] * cmd.fill_opacity * cmd.opacity)
                    _composite_solid(canvas, x0, y0, x1, y1, cov, eff)

    # 2. Stroke
    stroke_str = (cmd.stroke or "").strip()
    if stroke_str and stroke_str.lower() != "none" and cmd.stroke_width > 0.05:
        sres = _rasterize_stroke_aa(cmd.subpaths, cmd.stroke_width, W, H)
        if sres is not None:
            x0, y0, x1, y1, cov = sres
            url_m = _URL_RE.match(stroke_str)
            if url_m and url_m.group(1) in gradients:
                gdef = gradients[url_m.group(1)]
                try:
                    inv_m = np.linalg.inv(cmd.matrix)
                except np.linalg.LinAlgError:
                    inv_m = np.eye(3, dtype=np.float64)
                xs = np.arange(x0, x1, dtype=np.float64) + 0.5
                ys = np.arange(y0, y1, dtype=np.float64) + 0.5
                g_rgba = _eval_gradient(gdef, xs, ys, cmd.user_bbox, inv_m)
                _composite_rgba(canvas, x0, y0, x1, y1, cov, g_rgba, cmd.stroke_opacity * cmd.opacity)
            else:
                rgba = parse_color(stroke_str)
                if rgba is not None:
                    eff = (rgba[0], rgba[1], rgba[2], rgba[3] * cmd.stroke_opacity * cmd.opacity)
                    _composite_solid(canvas, x0, y0, x1, y1, cov, eff)


# ---------------------------------------------------------------------------
# Monospace font loading, syntax-highlighted SVG code panel & pointer cursor
# ---------------------------------------------------------------------------

_MONO_FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/noto/NotoSansMono-Regular.ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "C:/Windows/Fonts/consola.ttf",
]

_SANS_FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/arial.ttf",
]


def _load_font(size: int, mono: bool = True) -> ImageFont.FreeTypeFont:
    candidates = _MONO_FONT_PATHS if mono else _SANS_FONT_PATHS
    for p in candidates:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


# XML syntax highlighter token regex: tags, attr names, quoted values, punctuation/other
_XML_HIGHLIGHT_RE = re.compile(
    r"(</?[A-Za-z_][\w:.-]*)|(/?\s*>)|([A-Za-z_][\w:.-]*(?=\s*=))|(\"[^\"]*\"|'[^']*')|(=)",
)

_THEMES = {
    "light": {
        "bg": (255, 255, 255),
        "tag": (106, 76, 147),      # muted purple (matching Baidu GIF)
        "attr": (122, 92, 68),      # warm brown/slate
        "value": (82, 112, 98),     # muted sage/teal
        "punct": (130, 130, 140),
        "text": (80, 84, 92),
        "caret": (55, 65, 81),
    },
    "dark": {
        "bg": (24, 26, 32),
        "tag": (180, 142, 232),
        "attr": (229, 192, 123),
        "value": (152, 195, 121),
        "punct": (140, 150, 165),
        "text": (198, 205, 216),
        "caret": (240, 244, 250),
    },
}


def _wrap_colored_tokens(text: str, max_chars: int, theme: dict) -> list[list[tuple[str, tuple[int, int, int]]]]:
    """Tokenize SVG code into wrapped visual lines of `(piece, rgb_color)`."""
    lines: list[list[tuple[str, tuple[int, int, int]]]] = []
    for raw_line in text.splitlines() or [""]:
        # Expand tabs, keep leading indent modest
        raw_line = raw_line.replace("\t", "  ")
        colored: list[tuple[str, tuple[int, int, int]]] = []
        pos = 0
        for m in _XML_HIGHLIGHT_RE.finditer(raw_line):
            if m.start() > pos:
                colored.append((raw_line[pos : m.start()], theme["text"]))
            if m.group(1):
                colored.append((m.group(1), theme["tag"]))
            elif m.group(2):
                colored.append((m.group(2), theme["tag"]))
            elif m.group(3):
                colored.append((m.group(3), theme["attr"]))
            elif m.group(4):
                colored.append((m.group(4), theme["value"]))
            else:
                colored.append((m.group(0), theme["punct"]))
            pos = m.end()
        if pos < len(raw_line):
            colored.append((raw_line[pos:], theme["text"]))
        if not colored:
            lines.append([])
            continue

        # Soft-wrap colored chunks to max_chars without splitting short tokens mid-word
        cur: list[tuple[str, tuple[int, int, int]]] = []
        cur_len = 0
        for piece, col in colored:
            if cur_len > 0 and len(piece) > (max_chars - cur_len) and len(piece) <= max_chars:
                lines.append(cur)
                cur, cur_len = [], 0
                piece = piece.lstrip(" ")
            while piece:
                room = max_chars - cur_len
                if room <= 0:
                    lines.append(cur)
                    cur, cur_len = [], 0
                    room = max_chars
                if len(piece) <= room:
                    cur.append((piece, col))
                    cur_len += len(piece)
                    break
                # Try breaking on space inside `piece[:room]`
                cut = piece.rfind(" ", 0, room + 1)
                if cut <= 0:
                    cut = room
                else:
                    cut += 1
                cur.append((piece[:cut], col))
                lines.append(cur)
                cur, cur_len = [], 0
                piece = piece[cut:]
        lines.append(cur)
    return lines


def render_code_panel(
    svg_prefix: str,
    width: int,
    height: int,
    font: ImageFont.FreeTypeFont,
    theme_name: str = "light",
    show_caret: bool = True,
) -> np.ndarray:
    """Render scrolling syntax-highlighted SVG XML code panel -> uint8 RGB (H, W, 3)."""
    theme = _THEMES.get(theme_name, _THEMES["light"])
    im = Image.new("RGB", (width, height), theme["bg"])
    draw = ImageDraw.Draw(im)

    pad_x = max(8, width // 28)
    pad_y = max(8, height // 24)
    char_w = max(4.0, draw.textlength("M", font=font))
    bbox = draw.textbbox((0, 0), "Ag", font=font)
    line_h = max(10, int(round((bbox[3] - bbox[1]) * 1.38)))

    max_chars = max(16, int((width - 2 * pad_x) / char_w))
    max_lines = max(4, (height - 2 * pad_y) // line_h)

    # Only tokenize the tail of svg_prefix so long 80KB SVGs stay instant per frame
    tail_chars = max_chars * (max_lines + 8)
    snippet = svg_prefix[-tail_chars:] if len(svg_prefix) > tail_chars else svg_prefix
    if len(svg_prefix) > tail_chars:
        nl = snippet.find("\n")
        if 0 <= nl < max_chars:
            snippet = snippet[nl + 1 :]

    vis_lines = _wrap_colored_tokens(snippet, max_chars, theme)
    vis_lines = vis_lines[-max_lines:]

    y = pad_y
    last_x = float(pad_x)
    last_y = y
    for line in vis_lines:
        x = float(pad_x)
        for piece, col in line:
            draw.text((x, y), piece, fill=col, font=font)
            x += draw.textlength(piece, font=font)
        last_x = x
        last_y = y
        y += line_h

    if show_caret:
        cx = min(width - pad_x - 2, int(round(last_x)) + 1)
        caret_w = max(1, int(round(char_w * 0.16)))
        draw.rectangle([cx, last_y + 1, cx + caret_w, last_y + line_h - 3], fill=theme["caret"])

    return np.asarray(im, dtype=np.uint8)


def draw_pointer_cursor(img_rgb: np.ndarray, x: float, y: float, scale: float = 1.0) -> None:
    """Draw a crisp white-with-dark-outline mouse arrow cursor onto uint8 RGB `img_rgb` in place."""
    H, W = img_rgb.shape[:2]
    if not (0 <= x < W and 0 <= y < H):
        return
    # Classic pointer polygon normalized to ~18px tall at scale=1.0
    poly = [
        (0.0, 0.0),
        (0.0, 16.5),
        (3.8, 12.8),
        (6.6, 18.8),
        (9.0, 17.7),
        (6.2, 11.7),
        (11.4, 11.7),
    ]
    pts = [(x + px * scale, y + py * scale) for px, py in poly]
    im = Image.fromarray(img_rgb, mode="RGB")
    draw = ImageDraw.Draw(im)
    # Soft dark drop-shadow offset
    shadow_pts = [(px + 1.2 * scale, py + 1.2 * scale) for px, py in pts]
    draw.polygon(shadow_pts, fill=(40, 40, 48))
    draw.polygon(pts, fill=(255, 255, 255), outline=(30, 34, 42))
    img_rgb[:] = np.asarray(im, dtype=np.uint8)


# ---------------------------------------------------------------------------
# High-level animation builder -> ComfyUI IMAGE frames (N, H, W, 3) float32
# ---------------------------------------------------------------------------


def _even(n: int, min_val: int = 64) -> int:
    n = max(min_val, int(n))
    return n if n % 2 == 0 else n + 1


def render_svg_timelapse(
    svg_text: str,
    original_image: Optional[np.ndarray] = None,
    layout: str = "triptych",
    num_frames: int = 60,
    hold_frames: int = 12,
    panel_height: int = 384,
    show_cursor: bool = True,
    code_theme: str = "light",
    svg_bg_color: tuple[int, int, int] = (255, 255, 255),
    auto_crop_to_image: bool = True,
    progress_callback=None,
) -> np.ndarray:
    """Render an Unlimited-SVG progressive drawing animation as float32 RGB frames `(N, H, W, 3)`.

    Layouts:
      - `triptych`     : [ Original Image | Progressive SVG | Live SVG Code ] (Baidu demo GIF style)
      - `side_by_side` : [ Original Image | Progressive SVG ]
      - `svg_and_code` : [ Progressive SVG | Live SVG Code ]
      - `svg_only`     : [ Progressive SVG ]
    """
    panel_h = _even(panel_height)

    # Determine panel width from original image (or SVG viewBox)
    crop_aspect: Optional[tuple[int, int]] = None
    orig_panel_rgb: Optional[np.ndarray] = None

    if original_image is not None:
        oh, ow = original_image.shape[:2]
        if auto_crop_to_image:
            crop_aspect = (ow, oh)
        panel_w = _even(max(64, round(panel_h * (ow / float(max(oh, 1))))))
        orig_u8 = (np.clip(original_image[..., :3], 0.0, 1.0) * 255.0).round().astype(np.uint8)
        orig_panel_rgb = np.asarray(
            Image.fromarray(orig_u8, mode="RGB").resize((panel_w, panel_h), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
    else:
        # Derive aspect from SVG viewBox
        try:
            root = ET.fromstring(svg_text)
            vb = root.attrib.get("viewBox")
            if vb:
                parts = [float(x) for x in _NUM_RE.findall(vb)]
                vw, vh = (parts[2], parts[3]) if len(parts) >= 4 else (1024.0, 1024.0)
            else:
                vw = _parse_float(root.attrib.get("width"), 1024.0)
                vh = _parse_float(root.attrib.get("height"), 1024.0)
        except Exception:
            vw, vh = 1024.0, 1024.0
        panel_w = _even(max(64, round(panel_h * (vw / max(vh, 1e-6)))))

    # Effective layout (fall back gracefully if original_image wasn't connected)
    eff_layout = layout
    if orig_panel_rgb is None:
        if eff_layout == "triptych":
            eff_layout = "svg_and_code"
        elif eff_layout == "side_by_side":
            eff_layout = "svg_only"

    commands, gradients, _ = parse_svg_document(svg_text, panel_w, panel_h, crop_aspect=crop_aspect)
    n_cmds = len(commands)
    n_draw = max(1, int(num_frames))
    n_hold = max(0, int(hold_frames))
    total_frames = n_draw + n_hold

    # Panel widths & outer layout geometry
    theme = _THEMES.get(code_theme, _THEMES["light"])
    outer_bg = theme["bg"]
    gap = _even(round(panel_h * 0.04), min_val=8)
    margin_y = _even(round(panel_h * 0.05), min_val=8) if eff_layout != "svg_only" else 0
    margin_x = _even(round(panel_h * 0.04), min_val=8) if eff_layout != "svg_only" else 0
    code_w = _even(min(max(round(panel_h * 1.15), round(panel_w * 0.95)), round(panel_h * 1.85)), min_val=128)

    if eff_layout == "triptych":
        out_w = _even(margin_x + panel_w + gap + panel_w + gap + code_w + margin_x)
    elif eff_layout == "side_by_side":
        out_w = _even(margin_x + panel_w + gap + panel_w + margin_x)
    elif eff_layout == "svg_and_code":
        out_w = _even(margin_x + panel_w + gap + code_w + margin_x)
    else:
        out_w = _even(panel_w)
    out_h = _even(panel_h + 2 * margin_y)

    # Monospace font sized cleanly to panel height (~14-18 visible lines like Baidu's GIF)
    code_font_size = max(10, int(round(panel_h / 26.0)))
    code_font = _load_font(code_font_size, mono=True)
    cursor_scale = max(0.85, panel_h / 240.0)

    # Persistent incremental RGBA canvas initialized to svg_bg_color
    canvas = np.empty((panel_h, panel_w, 4), dtype=np.float32)
    canvas[..., 0] = svg_bg_color[0] / 255.0
    canvas[..., 1] = svg_bg_color[1] / 255.0
    canvas[..., 2] = svg_bg_color[2] / 255.0
    canvas[..., 3] = 1.0

    font_cache: dict[int, ImageFont.FreeTypeFont] = {}
    frames = np.empty((total_frames, out_h, out_w, 3), dtype=np.uint8)

    # Frame schedule: frame 0 shows <defs> typing (0 shapes drawn) if n_draw > 2,
    # then draws all n_cmds smoothly across frames 1..n_draw-1.
    drawn_so_far = 0
    smooth_cx, smooth_cy = panel_w * 0.15, panel_h * 0.25
    first_shape_end = commands[0].source_end if n_cmds > 0 else len(svg_text)

    for f in range(total_frames):
        is_hold = f >= n_draw
        if not is_hold:
            if n_draw == 1:
                target_cmds = n_cmds
                char_pos = len(svg_text)
            elif f == 0 and n_draw >= 4:
                target_cmds = 0
                char_pos = min(len(svg_text), max(1, first_shape_end // 2))
            else:
                frac = f / float(max(1, n_draw - 1))
                target_cmds = min(n_cmds, int(round(frac * n_cmds)))
                if f == n_draw - 1:
                    target_cmds = n_cmds
                    char_pos = len(svg_text)
                elif target_cmds > 0:
                    char_pos = commands[target_cmds - 1].source_end
                else:
                    char_pos = min(len(svg_text), max(1, int(frac * first_shape_end)))

            # Paint newly added commands incrementally!
            while drawn_so_far < target_cmds:
                cmd = commands[drawn_so_far]
                paint_command(canvas, cmd, gradients, font_cache)
                drawn_so_far += 1

            # Update smoothly interpolated cursor target
            if target_cmds > 0:
                tx_c, ty_c = commands[target_cmds - 1].cursor_xy
                tx_c = max(2.0, min(panel_w - 4.0, tx_c))
                ty_c = max(2.0, min(panel_h - 4.0, ty_c))
                if f <= 1:
                    smooth_cx, smooth_cy = tx_c, ty_c
                else:
                    smooth_cx = 0.45 * smooth_cx + 0.55 * tx_c
                    smooth_cy = 0.45 * smooth_cy + 0.55 * ty_c
        else:
            char_pos = len(svg_text)

        svg_rgb = (np.clip(canvas[..., :3], 0.0, 1.0) * 255.0).round().astype(np.uint8)
        if show_cursor and not is_hold:
            draw_pointer_cursor(svg_rgb, smooth_cx, smooth_cy, scale=cursor_scale)

        frame = np.empty((out_h, out_w, 3), dtype=np.uint8)
        frame[:, :] = outer_bg

        if eff_layout == "triptych":
            x = margin_x
            frame[margin_y : margin_y + panel_h, x : x + panel_w] = orig_panel_rgb
            x += panel_w + gap
            frame[margin_y : margin_y + panel_h, x : x + panel_w] = svg_rgb
            x += panel_w + gap
            code_img = render_code_panel(
                svg_text[:char_pos], code_w, panel_h, code_font, theme_name=code_theme, show_caret=not is_hold
            )
            frame[margin_y : margin_y + panel_h, x : x + code_w] = code_img
        elif eff_layout == "side_by_side":
            x = margin_x
            frame[margin_y : margin_y + panel_h, x : x + panel_w] = orig_panel_rgb
            x += panel_w + gap
            frame[margin_y : margin_y + panel_h, x : x + panel_w] = svg_rgb
        elif eff_layout == "svg_and_code":
            x = margin_x
            frame[margin_y : margin_y + panel_h, x : x + panel_w] = svg_rgb
            x += panel_w + gap
            code_img = render_code_panel(
                svg_text[:char_pos], code_w, panel_h, code_font, theme_name=code_theme, show_caret=not is_hold
            )
            frame[margin_y : margin_y + panel_h, x : x + code_w] = code_img
        else:
            frame[:panel_h, :panel_w] = svg_rgb

        frames[f] = frame
        if progress_callback is not None:
            progress_callback(f + 1, total_frames)

    return frames.astype(np.float32) / 255.0
