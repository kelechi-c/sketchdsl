"""Deterministic SVG -> compact Full-DSL compiler & simplifier.

Converts arbitrary SVGs (including dense 10k-token XML outputs from models like
`baidu/Unlimited-SVG`, Inkscape/Illustrator exports, or compiled `dsl.py` SVGs)
into clean, token-efficient Full-DSL (`bg`, `group`, `grad`, `rect`, `ellipse`,
`poly`, `curve`, `stroke`, `wash`) that compiles back via `compile_dsl_to_svg`
with 0 bad lines and 0 repaired lines.

Key guarantees:
- Resolves `<defs>` linear/radial gradients, `<g>` inherited styles, and SVG
  2D affine transforms (`translate`, `scale`, `rotate`, `skewX`, `skewY`, `matrix`).
- Parses full SVG `<path d="...">` syntax (`M/L/H/V/C/S/Q/T/A/Z`, relative and
  absolute, multi-subpath) and simplifies contours with Ramer-Douglas-Peucker
  so every command stays within `MAX_POINTS_PER_CMD` (24 points).
- Enforces `max_primitives` by pruning lowest-importance micro-shapes while
  strictly preserving original back-to-front draw order.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from lxml import etree

from sketchdsl.dsl import (
    MAX_DSL_PRIMITIVES,
    MAX_POINTS_PER_CMD,
    compile_dsl_to_svg,
)

_CANVAS = 512.0

_NAMED_COLORS: dict[str, str] = {
    "black": "#000000",
    "white": "#ffffff",
    "red": "#ff0000",
    "green": "#008000",
    "blue": "#0000ff",
    "yellow": "#ffff00",
    "cyan": "#00ffff",
    "magenta": "#ff00ff",
    "gray": "#808080",
    "grey": "#808080",
    "silver": "#c0c0c0",
    "maroon": "#800000",
    "olive": "#808000",
    "lime": "#00ff00",
    "aqua": "#00ffff",
    "teal": "#008080",
    "navy": "#000080",
    "fuchsia": "#ff00ff",
    "purple": "#800080",
    "orange": "#ffa500",
    "pink": "#ffc0cb",
    "brown": "#a52a2a",
    "beige": "#f5f5dc",
    "ivory": "#fffff0",
    "gold": "#ffd700",
    "indigo": "#4b0082",
    "violet": "#ee82ee",
    "coral": "#ff7f50",
    "crimson": "#dc143c",
    "khaki": "#f0e68c",
    "lavender": "#e6e6fa",
    "salmon": "#fa8072",
    "tan": "#d2b48c",
    "turquoise": "#40e0d0",
    "wheat": "#f5deb3",
    "darkgray": "#a9a9a9",
    "darkgrey": "#a9a9a9",
    "lightgray": "#d3d3d3",
    "lightgrey": "#d3d3d3",
    "darkblue": "#00008b",
    "darkgreen": "#006400",
    "darkred": "#8b0000",
    "lightblue": "#add8e6",
    "lightgreen": "#90ee90",
    "skyblue": "#87ceeb",
    "steelblue": "#4682b4",
    "slategray": "#708090",
    "slategrey": "#708090",
}

_HEX_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")
_RGB_RE = re.compile(
    r"^rgba?\(\s*([0-9.]+%?)\s*,\s*([0-9.]+%?)\s*,\s*([0-9.]+%?)(?:\s*,\s*([0-9.]+))?\s*\)$",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"url\(\s*['\"]?#([^)'\"]+)['\"]?\s*\)", re.IGNORECASE)
_TRANSFORM_RE = re.compile(r"([a-zA-Z]+)\s*\(([^)]*)\)")
_PATH_TOKEN_RE = re.compile(r"[MmZzLlHhVvCcSsQqTtAa]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


@dataclass(frozen=True)
class SVGToDSLConfig:
    """Knobs for SVG -> Full-DSL simplification and budget control."""

    max_primitives: int = 120
    max_points_per_cmd: int = MAX_POINTS_PER_CMD
    rdp_epsilon: float = 1.6
    min_area: float = 12.0  # sq px on 512x512 canvas
    min_stroke_len: float = 3.0
    min_opacity: float = 0.05
    prefer_curve_for_smooth: bool = True
    detect_background: bool = True


@dataclass
class SVGToDSLResult:
    """Outcome of converting an SVG document into compact Full-DSL."""

    ok: bool
    dsl: str
    primitive_count: int
    dropped_primitives: int
    group_count: int
    bad_lines: int
    repaired_lines: int
    error: str | None = None


# --------------------------------------------------------------------------- 2D affine transforms
# Represented as 6-tuple (a, b, c, d, e, f):
#   x' = a*x + c*y + e
#   y' = b*x + d*y + f

Matrix = tuple[float, float, float, float, float, float]
_IDENTITY: Matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _mat_mul(m1: Matrix, m2: Matrix) -> Matrix:
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _apply(m: Matrix, x: float, y: float) -> tuple[float, float]:
    a, b, c, d, e, f = m
    return a * x + c * y + e, b * x + d * y + f


def _mat_scale_factor(m: Matrix) -> float:
    a, b, c, d, _, _ = m
    return math.sqrt(max(1e-9, abs(a * d - b * c)))


def _is_axis_aligned(m: Matrix) -> bool:
    return abs(m[1]) < 1e-4 and abs(m[2]) < 1e-4


def _parse_transform(attr: str | None) -> Matrix:
    if not attr:
        return _IDENTITY
    mat = _IDENTITY
    for name, raw_args in _TRANSFORM_RE.findall(attr):
        nums = [float(x) for x in _NUM_RE.findall(raw_args)]
        op = name.lower()
        cur = _IDENTITY
        if op == "translate" and len(nums) >= 1:
            tx = nums[0]
            ty = nums[1] if len(nums) >= 2 else 0.0
            cur = (1.0, 0.0, 0.0, 1.0, tx, ty)
        elif op == "scale" and len(nums) >= 1:
            sx = nums[0]
            sy = nums[1] if len(nums) >= 2 else sx
            cur = (sx, 0.0, 0.0, sy, 0.0, 0.0)
        elif op == "rotate" and len(nums) >= 1:
            rad = math.radians(nums[0])
            co, si = math.cos(rad), math.sin(rad)
            if len(nums) >= 3:
                cx, cy = nums[1], nums[2]
                cur = _mat_mul(
                    (1.0, 0.0, 0.0, 1.0, cx, cy),
                    _mat_mul((co, si, -si, co, 0.0, 0.0), (1.0, 0.0, 0.0, 1.0, -cx, -cy)),
                )
            else:
                cur = (co, si, -si, co, 0.0, 0.0)
        elif op == "skewx" and len(nums) >= 1:
            cur = (1.0, 0.0, math.tan(math.radians(nums[0])), 1.0, 0.0, 0.0)
        elif op == "skewy" and len(nums) >= 1:
            cur = (1.0, math.tan(math.radians(nums[0])), 0.0, 1.0, 0.0, 0.0)
        elif op == "matrix" and len(nums) >= 6:
            cur = (nums[0], nums[1], nums[2], nums[3], nums[4], nums[5])
        mat = _mat_mul(mat, cur)
    return mat


# --------------------------------------------------------------------------- Color & style parsing


def _clamp(v: float, lo: float = 0.0, hi: float = _CANVAS) -> float:
    return lo if v < lo else hi if v > hi else v


def _parse_color(raw: str | None) -> tuple[str | None, float | None]:
    """Return `(normalized_#rrggbb | None, alpha_override | None)`."""
    if not raw:
        return None, None
    s = raw.strip().lower()
    if s in ("none", "transparent", "inherit", "currentcolor"):
        return None, None
    if s in _NAMED_COLORS:
        return _NAMED_COLORS[s], None
    m = _HEX_RE.match(s)
    if m:
        h = m.group(1)
        if len(h) == 3:
            return f"#{h[0]*2}{h[1]*2}{h[2]*2}", None
        if len(h) == 6:
            return f"#{h}", None
        if len(h) == 8:
            return f"#{h[:6]}", int(h[6:8], 16) / 255.0
    m = _RGB_RE.match(s)
    if m:
        comps: list[int] = []
        for idx in range(1, 4):
            tok = m.group(idx)
            val = float(tok[:-1]) * 2.55 if tok.endswith("%") else float(tok)
            comps.append(int(round(_clamp(val, 0.0, 255.0))))
        alpha = float(m.group(4)) if m.group(4) is not None else None
        return f"#{comps[0]:02x}{comps[1]:02x}{comps[2]:02x}", alpha
    return None, None


def _parse_style_dict(el: etree._Element) -> dict[str, str]:
    out: dict[str, str] = {}
    style_attr = el.get("style")
    if style_attr:
        for decl in style_attr.split(";"):
            if ":" in decl:
                k, v = decl.split(":", 1)
                out[k.strip().lower()] = v.strip()
    for attr in ("fill", "stroke", "stroke-width", "opacity", "fill-opacity", "stroke-opacity", "display", "visibility"):
        val = el.get(attr)
        if val is not None:
            out[attr] = val.strip()
    return out


def _float_attr(val: str | None, default: float = 0.0) -> float:
    if not val:
        return default
    m = _NUM_RE.search(val)
    return float(m.group(0)) if m else default


def _local_tag(el: etree._Element) -> str:
    tag = el.tag
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1].lower()


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    if slug.startswith("g_"):
        slug = slug[2:]
    return slug[:36] or "layer"


# --------------------------------------------------------------------------- Gradients


@dataclass(frozen=True)
class _GradSpec:
    c1: str
    c2: str
    direction: str  # "v", "h", "d"
    opacity: float = 1.0


def _collect_gradients(root: etree._Element) -> dict[str, _GradSpec]:
    grads: dict[str, _GradSpec] = {}
    for el in root.iter():
        tag = _local_tag(el)
        if tag not in ("lineargradient", "radialgradient"):
            continue
        gid = el.get("id")
        if not gid:
            continue
        stops: list[str] = []
        stop_ops: list[float] = []
        for child in el:
            if _local_tag(child) == "stop":
                st = _parse_style_dict(child)
                c, ca = _parse_color(st.get("stop-color") or child.get("stop-color"))
                if c:
                    stops.append(c)
                    so = _float_attr(st.get("stop-opacity") or child.get("stop-opacity"), 1.0)
                    if ca is not None:
                        so *= ca
                    stop_ops.append(_clamp(so, 0.0, 1.0))
        if not stops:
            continue
        c1, c2 = stops[0], stops[-1]
        grad_op = sum(stop_ops) / len(stop_ops) if stop_ops else 1.0
        direction = "v"
        if tag == "lineargradient":
            x1 = _float_attr(el.get("x1"), 0.0)
            y1 = _float_attr(el.get("y1"), 0.0)
            x2 = _float_attr(el.get("x2"), 1.0)
            y2 = _float_attr(el.get("y2"), 0.0)
            dx, dy = abs(x2 - x1), abs(y2 - y1)
            if dx > 0.1 and dy > 0.1 and 0.4 <= (dx / max(dy, 1e-6)) <= 2.5:
                direction = "d"
            elif dx >= dy:
                direction = "h"
            else:
                direction = "v"
        grads[gid] = _GradSpec(c1=c1, c2=c2, direction=direction, opacity=grad_op)
    return grads


# --------------------------------------------------------------------------- Path flattening & RDP


def _cubic_pts(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 10,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(1, steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
        y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def _quad_pts(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    steps: int = 8,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(1, steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = mt**2 * p0[0] + 2 * mt * t * p1[0] + t**2 * p2[0]
        y = mt**2 * p0[1] + 2 * mt * t * p1[1] + t**2 * p2[1]
        pts.append((x, y))
    return pts


def _arc_pts(
    p0: tuple[float, float],
    rx: float,
    ry: float,
    phi_deg: float,
    large_arc: int,
    sweep: int,
    p1: tuple[float, float],
    steps: int = 12,
) -> list[tuple[float, float]]:
    """SVG elliptical arc -> polyline (W3C F.6.5 parameterization)."""
    x1, y1 = p0
    x2, y2 = p1
    if (abs(x1 - x2) < 1e-6 and abs(y1 - y2) < 1e-6) or rx == 0 or ry == 0:
        return [p1]
    rx, ry = abs(rx), abs(ry)
    phi = math.radians(phi_deg % 360.0)
    cos_p, sin_p = math.cos(phi), math.sin(phi)
    dx2, dy2 = (x1 - x2) / 2.0, (y1 - y2) / 2.0
    x1p = cos_p * dx2 + sin_p * dy2
    y1p = -sin_p * dx2 + cos_p * dy2
    lam = (x1p**2) / (rx**2) + (y1p**2) / (ry**2)
    if lam > 1.0:
        s = math.sqrt(lam)
        rx *= s
        ry *= s
    num = max(0.0, rx**2 * ry**2 - rx**2 * y1p**2 - ry**2 * x1p**2)
    den = max(1e-12, rx**2 * y1p**2 + ry**2 * x1p**2)
    coef = math.sqrt(num / den) * (-1.0 if large_arc == sweep else 1.0)
    cxp = coef * (rx * y1p / ry)
    cyp = coef * (-ry * x1p / rx)
    cx = cos_p * cxp - sin_p * cyp + (x1 + x2) / 2.0
    cy = sin_p * cxp + cos_p * cyp + (y1 + y2) / 2.0

    def _ang(ux: float, uy: float, vx: float, vy: float) -> float:
        dot = ux * vx + uy * vy
        mag = max(1e-12, math.hypot(ux, uy) * math.hypot(vx, vy))
        ang = math.acos(max(-1.0, min(1.0, dot / mag)))
        return -ang if (ux * vy - uy * vx) < 0 else ang

    theta1 = _ang(1.0, 0.0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    dtheta = _ang((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry)
    if not sweep and dtheta > 0:
        dtheta -= 2.0 * math.pi
    elif sweep and dtheta < 0:
        dtheta += 2.0 * math.pi

    pts: list[tuple[float, float]] = []
    for i in range(1, steps + 1):
        t = theta1 + dtheta * (i / steps)
        ct, st = math.cos(t), math.sin(t)
        x = cos_p * rx * ct - sin_p * ry * st + cx
        y = sin_p * rx * ct + cos_p * ry * st + cy
        pts.append((x, y))
    return pts


def _parse_path_subpaths(d: str) -> list[tuple[list[tuple[float, float]], bool, bool]]:
    """Parse `<path d=...>` into `[(points, is_closed, has_curves), ...]`."""
    tokens = _PATH_TOKEN_RE.findall(d or "")
    subpaths: list[tuple[list[tuple[float, float]], bool, bool]] = []
    pts: list[tuple[float, float]] = []
    has_curves = False
    cur = (0.0, 0.0)
    start = (0.0, 0.0)
    last_ctrl: tuple[float, float] | None = None
    last_cmd = ""
    i = 0
    cmd = ""

    def _is_cmd(tok: str) -> bool:
        return len(tok) == 1 and tok.isalpha()

    def _flush(closed: bool) -> None:
        nonlocal pts, has_curves
        if len(pts) >= 2:
            subpaths.append((pts, closed, has_curves))
        pts = []
        has_curves = False

    def _read(n: int) -> list[float] | None:
        nonlocal i
        if i + n > len(tokens):
            return None
        vals: list[float] = []
        for k in range(n):
            if _is_cmd(tokens[i + k]):
                return None
            vals.append(float(tokens[i + k]))
        i += n
        return vals

    while i < len(tokens):
        if _is_cmd(tokens[i]):
            cmd = tokens[i]
            i += 1
        elif not cmd:
            break

        rel = cmd.islower()
        op = cmd.upper()

        if op == "Z":
            _flush(closed=True)
            cur = start
            last_ctrl = None
            last_cmd = "Z"
            cmd = ""
            continue

        if op == "M":
            vals = _read(2)
            if vals is None:
                break
            _flush(closed=False)
            nx = cur[0] + vals[0] if rel else vals[0]
            ny = cur[1] + vals[1] if rel else vals[1]
            cur = start = (nx, ny)
            pts = [cur]
            last_ctrl = None
            last_cmd = "M"
            cmd = "l" if rel else "L"
        elif op == "L":
            vals = _read(2)
            if vals is None:
                break
            nx = cur[0] + vals[0] if rel else vals[0]
            ny = cur[1] + vals[1] if rel else vals[1]
            cur = (nx, ny)
            if not pts:
                pts = [cur]
            else:
                pts.append(cur)
            last_ctrl = None
            last_cmd = "L"
        elif op == "H":
            vals = _read(1)
            if vals is None:
                break
            nx = cur[0] + vals[0] if rel else vals[0]
            cur = (nx, cur[1])
            pts.append(cur)
            last_ctrl = None
            last_cmd = "H"
        elif op == "V":
            vals = _read(1)
            if vals is None:
                break
            ny = cur[1] + vals[0] if rel else vals[0]
            cur = (cur[0], ny)
            pts.append(cur)
            last_ctrl = None
            last_cmd = "V"
        elif op == "C":
            vals = _read(6)
            if vals is None:
                break
            ox, oy = cur if rel else (0.0, 0.0)
            p1 = (ox + vals[0], oy + vals[1])
            p2 = (ox + vals[2], oy + vals[3])
            p3 = (ox + vals[4], oy + vals[5])
            pts.extend(_cubic_pts(cur, p1, p2, p3))
            last_ctrl = p2
            cur = p3
            has_curves = True
            last_cmd = "C"
        elif op == "S":
            vals = _read(4)
            if vals is None:
                break
            ox, oy = cur if rel else (0.0, 0.0)
            if last_cmd in ("C", "S") and last_ctrl is not None:
                p1 = (2 * cur[0] - last_ctrl[0], 2 * cur[1] - last_ctrl[1])
            else:
                p1 = cur
            p2 = (ox + vals[0], oy + vals[1])
            p3 = (ox + vals[2], oy + vals[3])
            pts.extend(_cubic_pts(cur, p1, p2, p3))
            last_ctrl = p2
            cur = p3
            has_curves = True
            last_cmd = "S"
        elif op == "Q":
            vals = _read(4)
            if vals is None:
                break
            ox, oy = cur if rel else (0.0, 0.0)
            p1 = (ox + vals[0], oy + vals[1])
            p2 = (ox + vals[2], oy + vals[3])
            pts.extend(_quad_pts(cur, p1, p2))
            last_ctrl = p1
            cur = p2
            has_curves = True
            last_cmd = "Q"
        elif op == "T":
            vals = _read(2)
            if vals is None:
                break
            ox, oy = cur if rel else (0.0, 0.0)
            if last_cmd in ("Q", "T") and last_ctrl is not None:
                p1 = (2 * cur[0] - last_ctrl[0], 2 * cur[1] - last_ctrl[1])
            else:
                p1 = cur
            p2 = (ox + vals[0], oy + vals[1])
            pts.extend(_quad_pts(cur, p1, p2))
            last_ctrl = p1
            cur = p2
            has_curves = True
            last_cmd = "T"
        elif op == "A":
            vals = _read(7)
            if vals is None:
                break
            ox, oy = cur if rel else (0.0, 0.0)
            p1 = (ox + vals[5], oy + vals[6])
            pts.extend(_arc_pts(cur, vals[0], vals[1], vals[2], int(vals[3] != 0), int(vals[4] != 0), p1))
            cur = p1
            last_ctrl = None
            has_curves = True
            last_cmd = "A"
        else:
            break

    _flush(closed=False)
    return subpaths


def _point_line_dist(pt: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    denom = math.hypot(dx, dy)
    if denom < 1e-9:
        return math.hypot(pt[0] - a[0], pt[1] - a[1])
    return abs(dy * pt[0] - dx * pt[1] + b[0] * a[1] - b[1] * a[0]) / denom


def _rdp(points: list[tuple[float, float]], eps: float) -> list[tuple[float, float]]:
    if len(points) <= 2:
        return points
    dmax, idx = 0.0, 0
    for i in range(1, len(points) - 1):
        d = _point_line_dist(points[i], points[0], points[-1])
        if d > dmax:
            dmax, idx = d, i
    if dmax > eps:
        left = _rdp(points[: idx + 1], eps)
        right = _rdp(points[idx:], eps)
        return left[:-1] + right
    return [points[0], points[-1]]


def _simplify_points(
    points: list[tuple[float, float]],
    closed: bool,
    eps: float,
    max_pts: int,
) -> list[tuple[float, float]]:
    """Deduplicate, RDP-simplify, and guarantee `len(pts) <= max_pts`."""
    dedup: list[tuple[float, float]] = []
    for p in points:
        if not dedup or math.hypot(p[0] - dedup[-1][0], p[1] - dedup[-1][1]) >= 0.4:
            dedup.append(p)
    if closed and len(dedup) >= 2 and math.hypot(dedup[0][0] - dedup[-1][0], dedup[0][1] - dedup[-1][1]) < 0.8:
        dedup.pop()
    min_req = 3 if closed else 2
    if len(dedup) <= min_req:
        return dedup

    cur_eps = eps
    out = dedup
    for _ in range(12):
        if closed:
            ring = out + [out[0]]
            simp = _rdp(ring, cur_eps)
            if len(simp) > 1 and simp[-1] == simp[0]:
                simp = simp[:-1]
        else:
            simp = _rdp(out, cur_eps)
        if len(simp) <= max_pts:
            out = simp if len(simp) >= min_req else out
            break
        cur_eps *= 1.5
    if len(out) > max_pts:
        # Uniform index subsample as hard safety cap
        idxs = [int(round(k * (len(out) - 1) / (max_pts - 1))) for k in range(max_pts)]
        out = [out[j] for j in idxs]
    return out


def _poly_area(pts: list[tuple[float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    s = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def _path_len(pts: list[tuple[float, float]]) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


def _fmt_coord(v: float) -> str:
    v = _clamp(v)
    r = round(v)
    return str(int(r))


def _fmt_op(op: float) -> str:
    op = _clamp(op, 0.05, 1.0)
    if op >= 0.99:
        return ""
    return f" op={op:.2f}".rstrip("0").rstrip(".")


# --------------------------------------------------------------------------- Intermediate candidate


@dataclass
class _Prim:
    order: int
    group: str
    importance: float
    lines: list[str]  # optional `grad ...` + 1 drawing command
    is_bg: bool = False


def _resolve_paint(
    raw: str | None,
    grads: dict[str, _GradSpec],
) -> tuple[str | None, _GradSpec | None, float | None]:
    if not raw:
        return None, None, None
    m = _URL_RE.search(raw)
    if m and m.group(1) in grads:
        return "grad", grads[m.group(1)], None
    col, alpha = _parse_color(raw)
    return col, None, alpha


def svg_to_dsl(svg_text: str, config: SVGToDSLConfig | None = None) -> SVGToDSLResult:
    """Convert raw SVG XML into a clean, compact Full-DSL program."""
    cfg = config or SVGToDSLConfig()
    max_prims = max(1, min(cfg.max_primitives, MAX_DSL_PRIMITIVES))
    max_pts = max(4, min(cfg.max_points_per_cmd, MAX_POINTS_PER_CMD))

    try:
        parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False, recover=True)
        root = etree.fromstring(svg_text.encode("utf-8"), parser=parser)
    except Exception as exc:
        return SVGToDSLResult(False, "", 0, 0, 0, 0, 0, f"XML parse error: {exc}")

    if root is None or _local_tag(root) != "svg":
        return SVGToDSLResult(False, "", 0, 0, 0, 0, 0, "Root element is not <svg>")

    # ViewBox -> 512x512 normalization matrix
    vb = root.get("viewBox") or root.get("viewbox")
    if vb:
        nums = [float(x) for x in _NUM_RE.findall(vb)]
        if len(nums) == 4 and nums[2] > 0 and nums[3] > 0:
            vx, vy, vw, vh = nums
        else:
            vx, vy, vw, vh = 0.0, 0.0, _CANVAS, _CANVAS
    else:
        vw = _float_attr(root.get("width"), _CANVAS) or _CANVAS
        vh = _float_attr(root.get("height"), _CANVAS) or _CANVAS
        vx, vy = 0.0, 0.0
    root_mat: Matrix = (_CANVAS / vw, 0.0, 0.0, _CANVAS / vh, -vx * (_CANVAS / vw), -vy * (_CANVAS / vh))

    grads = _collect_gradients(root)
    prims: list[_Prim] = []
    bg_line: str | None = None

    def _emit_filled_poly(
        pts: list[tuple[float, float]],
        fill_tok: str,
        grad: _GradSpec | None,
        op: float,
        group: str,
        has_curves: bool,
    ) -> None:
        if op < cfg.min_opacity:
            return
        simp = _simplify_points(pts, closed=True, eps=cfg.rdp_epsilon, max_pts=max_pts)
        if len(simp) < 3:
            return
        area = _poly_area(simp)
        if area < cfg.min_area:
            return
        # Guard against 4-number poly slip -> never happens here since >=3 points = >=6 numbers
        cmd = "curve" if (cfg.prefer_curve_for_smooth and has_curves and len(simp) >= 4) else "poly"
        coords = " ".join(f"{_fmt_coord(x)} {_fmt_coord(y)}" for x, y in simp)
        lines: list[str] = []
        if grad is not None:
            lines.append(f"grad {grad.c1} {grad.c2} {grad.direction}")
        lines.append(f"{cmd} {fill_tok} {coords}{_fmt_op(op)}")
        prims.append(_Prim(order=len(prims), group=group, importance=area * (0.4 + 0.6 * op), lines=lines))

    def _emit_stroke_path(
        pts: list[tuple[float, float]],
        stroke_col: str,
        width: float,
        op: float,
        group: str,
    ) -> None:
        if op < cfg.min_opacity:
            return
        simp = _simplify_points(pts, closed=False, eps=cfg.rdp_epsilon, max_pts=max_pts)
        if len(simp) < 2:
            return
        length = _path_len(simp)
        if length < cfg.min_stroke_len:
            return
        w = _clamp(width, 0.5, 40.0)
        w_str = f"{w:.1f}".rstrip("0").rstrip(".")
        coords = " ".join(f"{_fmt_coord(x)} {_fmt_coord(y)}" for x, y in simp)
        line = f"stroke {stroke_col} {w_str} {coords}{_fmt_op(op)}"
        prims.append(
            _Prim(
                order=len(prims),
                group=group,
                importance=length * max(w, 1.5) * 2.0 * (0.4 + 0.6 * op),
                lines=[line],
            )
        )

    def _walk(el: etree._Element, mat: Matrix, inherited: dict[str, str], group: str) -> None:
        nonlocal bg_line
        tag = _local_tag(el)
        if tag in ("defs", "style", "script", "title", "desc", "metadata", "clippath", "mask", "filter"):
            return

        local_style = _parse_style_dict(el)
        if local_style.get("display", "").lower() == "none" or local_style.get("visibility", "").lower() == "hidden":
            return

        style = dict(inherited)
        # Multiply nested opacity
        parent_op = _float_attr(inherited.get("opacity"), 1.0)
        local_op = _float_attr(local_style.get("opacity"), 1.0) if "opacity" in local_style else 1.0
        for k, v in local_style.items():
            if k != "opacity":
                style[k] = v
        style["opacity"] = str(parent_op * local_op)

        cur_mat = _mat_mul(mat, _parse_transform(el.get("transform")))

        if tag in ("svg", "g"):
            next_group = group
            if tag == "g":
                role = (el.get("data-role") or "").lower()
                raw_name = el.get("data-object-id") or el.get("id") or ""
                if role == "background" or _slugify(raw_name) in ("bg", "background"):
                    next_group = "__bg__"
                elif raw_name:
                    next_group = _slugify(raw_name)
            for child in el:
                _walk(child, cur_mat, style, next_group)
            return

        base_op = _float_attr(style.get("opacity"), 1.0)
        fill_raw = style.get("fill", "#000000")
        fill_tok, fill_grad, fill_alpha = _resolve_paint(fill_raw, grads)
        fill_op = (
            base_op
            * _float_attr(style.get("fill-opacity"), 1.0)
            * (fill_alpha if fill_alpha is not None else 1.0)
            * (fill_grad.opacity if fill_grad is not None else 1.0)
        )

        stroke_raw = style.get("stroke")
        stroke_col, _, stroke_alpha = _resolve_paint(stroke_raw, grads)
        if stroke_col == "grad":
            stroke_col = None
        stroke_op = base_op * _float_attr(style.get("stroke-opacity"), 1.0) * (
            stroke_alpha if stroke_alpha is not None else 1.0
        )
        stroke_w = _float_attr(style.get("stroke-width"), 1.5) * _mat_scale_factor(cur_mat)

        if tag == "rect":
            x = _float_attr(el.get("x"), 0.0)
            y = _float_attr(el.get("y"), 0.0)
            w = _float_attr(el.get("width"), 0.0)
            h = _float_attr(el.get("height"), 0.0)
            if w <= 0 or h <= 0:
                return
            if _is_axis_aligned(cur_mat):
                x0, y0 = _apply(cur_mat, x, y)
                x1, y1 = _apply(cur_mat, x + w, y + h)
                rx0, rx1 = _clamp(min(x0, x1)), _clamp(max(x0, x1))
                ry0, ry1 = _clamp(min(y0, y1)), _clamp(max(y0, y1))
                rw, rh = rx1 - rx0, ry1 - ry0
                if rw < 0.5 or rh < 0.5:
                    return
                area = rw * rh
                # Detect full-canvas background rect
                if (
                    cfg.detect_background
                    and bg_line is None
                    and not prims
                    and fill_tok is not None
                    and area >= 0.92 * (_CANVAS * _CANVAS)
                    and fill_op >= 0.85
                ):
                    if fill_grad is not None:
                        bg_line = f"bg {fill_grad.direction} {fill_grad.c1} {fill_grad.c2}"
                    else:
                        bg_line = f"bg solid {fill_tok}"
                    return
                if fill_tok is not None and fill_op >= cfg.min_opacity and area >= cfg.min_area:
                    lines: list[str] = []
                    if fill_grad is not None:
                        lines.append(f"grad {fill_grad.c1} {fill_grad.c2} {fill_grad.direction}")
                    lines.append(
                        f"rect {fill_tok} {_fmt_coord(rx0)} {_fmt_coord(ry0)} {_fmt_coord(rw)} {_fmt_coord(rh)}{_fmt_op(fill_op)}"
                    )
                    prims.append(
                        _Prim(
                            order=len(prims),
                            group="scene" if group == "__bg__" else group,
                            importance=area * (0.4 + 0.6 * fill_op),
                            lines=lines,
                        )
                    )
                if stroke_col and stroke_op >= cfg.min_opacity:
                    corners = [(rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1), (rx0, ry0)]
                    g_name = "scene" if group == "__bg__" else group
                    for a, b in zip(corners, corners[1:]):
                        _emit_stroke_path([a, b], stroke_col, stroke_w, stroke_op, g_name)
            else:
                corners = [
                    _apply(cur_mat, x, y),
                    _apply(cur_mat, x + w, y),
                    _apply(cur_mat, x + w, y + h),
                    _apply(cur_mat, x, y + h),
                ]
                g_name = "scene" if group == "__bg__" else group
                if fill_tok is not None:
                    _emit_filled_poly(corners, fill_tok, fill_grad, fill_op, g_name, False)
                if stroke_col:
                    ring = corners + [corners[0]]
                    for a, b in zip(ring, ring[1:]):
                        _emit_stroke_path([a, b], stroke_col, stroke_w, stroke_op, g_name)

        elif tag in ("circle", "ellipse"):
            cx = _float_attr(el.get("cx"), 0.0)
            cy = _float_attr(el.get("cy"), 0.0)
            if tag == "circle":
                rx = ry = _float_attr(el.get("r"), 0.0)
            else:
                rx = _float_attr(el.get("rx"), 0.0)
                ry = _float_attr(el.get("ry"), 0.0)
            if rx <= 0 or ry <= 0:
                return
            g_name = "scene" if group == "__bg__" else group
            if _is_axis_aligned(cur_mat):
                tcx, tcy = _apply(cur_mat, cx, cy)
                trx = abs(rx * cur_mat[0])
                try_ = abs(ry * cur_mat[3])
                area = math.pi * trx * try_
                if fill_tok is not None and fill_op >= cfg.min_opacity and area >= cfg.min_area and trx >= 0.5 and try_ >= 0.5:
                    lines = []
                    if fill_grad is not None:
                        lines.append(f"grad {fill_grad.c1} {fill_grad.c2} {fill_grad.direction}")
                    lines.append(
                        f"ellipse {fill_tok} {_fmt_coord(tcx)} {_fmt_coord(tcy)} {_fmt_coord(trx)} {_fmt_coord(try_)}{_fmt_op(fill_op)}"
                    )
                    prims.append(_Prim(order=len(prims), group=g_name, importance=area * (0.4 + 0.6 * fill_op), lines=lines))
                if stroke_col and stroke_op >= cfg.min_opacity:
                    ring = [
                        (tcx + trx * math.cos(2 * math.pi * k / 16), tcy + try_ * math.sin(2 * math.pi * k / 16))
                        for k in range(17)
                    ]
                    _emit_stroke_path(ring, stroke_col, stroke_w, stroke_op, g_name)
            else:
                ring = [
                    _apply(cur_mat, cx + rx * math.cos(2 * math.pi * k / 16), cy + ry * math.sin(2 * math.pi * k / 16))
                    for k in range(16)
                ]
                if fill_tok is not None:
                    _emit_filled_poly(ring, fill_tok, fill_grad, fill_op, g_name, True)
                if stroke_col:
                    _emit_stroke_path(ring + [ring[0]], stroke_col, stroke_w, stroke_op, g_name)

        elif tag == "line":
            if not stroke_col:
                return
            p0 = _apply(cur_mat, _float_attr(el.get("x1")), _float_attr(el.get("y1")))
            p1 = _apply(cur_mat, _float_attr(el.get("x2")), _float_attr(el.get("y2")))
            _emit_stroke_path([p0, p1], stroke_col, stroke_w, stroke_op, "scene" if group == "__bg__" else group)

        elif tag in ("polygon", "polyline"):
            nums = [float(x) for x in _NUM_RE.findall(el.get("points") or "")]
            raw_pts = [_apply(cur_mat, nums[k], nums[k + 1]) for k in range(0, len(nums) - 1, 2)]
            g_name = "scene" if group == "__bg__" else group
            if tag == "polygon" and fill_tok is not None:
                _emit_filled_poly(raw_pts, fill_tok, fill_grad, fill_op, g_name, False)
            if stroke_col:
                sp = raw_pts + [raw_pts[0]] if (tag == "polygon" and len(raw_pts) >= 2) else raw_pts
                _emit_stroke_path(sp, stroke_col, stroke_w, stroke_op, g_name)

        elif tag == "path":
            g_name = "scene" if group == "__bg__" else group
            for raw_pts, is_closed, has_curves in _parse_path_subpaths(el.get("d") or ""):
                tpts = [_apply(cur_mat, x, y) for x, y in raw_pts]
                if fill_tok is not None and (is_closed or (not stroke_col and len(tpts) >= 3)):
                    if (
                        cfg.detect_background
                        and bg_line is None
                        and not prims
                        and fill_op >= 0.85
                        and _poly_area(tpts) >= 0.92 * (_CANVAS * _CANVAS)
                    ):
                        bg_line = (
                            f"bg {fill_grad.direction} {fill_grad.c1} {fill_grad.c2}"
                            if fill_grad is not None
                            else f"bg solid {fill_tok}"
                        )
                    else:
                        _emit_filled_poly(tpts, fill_tok, fill_grad, fill_op, g_name, has_curves)
                if stroke_col:
                    sp = tpts + [tpts[0]] if (is_closed and len(tpts) >= 2) else tpts
                    _emit_stroke_path(sp, stroke_col, stroke_w, stroke_op, g_name)

    _walk(root, root_mat, {"fill": "#000000", "opacity": "1.0"}, "scene")

    # Enforce primitive budget while preserving back-to-front draw order
    budget_for_prims = max_prims - (1 if bg_line else 0)
    dropped = 0
    if len(prims) > budget_for_prims:
        dropped = len(prims) - budget_for_prims
        keep_ids = {p.order for p in sorted(prims, key=lambda x: x.importance, reverse=True)[:budget_for_prims]}
        prims = [p for p in prims if p.order in keep_ids]

    # Emit clean Full-DSL lines
    out_lines: list[str] = []
    if bg_line:
        out_lines.append(bg_line)
    else:
        out_lines.append("bg solid #ffffff")

    cur_group: str | None = None
    last_shape_line: str | None = None
    for p in prims:
        if p.group != cur_group:
            out_lines.append(f"group {p.group}")
            cur_group = p.group
        shape_line = p.lines[-1]
        if shape_line == last_shape_line:
            continue
        out_lines.extend(p.lines)
        last_shape_line = shape_line

    dsl_text = "\n".join(out_lines)
    compiled = compile_dsl_to_svg(dsl_text, max_primitives=MAX_DSL_PRIMITIVES)
    return SVGToDSLResult(
        ok=compiled.ok and compiled.bad_lines == 0,
        dsl=dsl_text,
        primitive_count=compiled.primitive_count,
        dropped_primitives=dropped,
        group_count=compiled.group_count,
        bad_lines=compiled.bad_lines,
        repaired_lines=compiled.repaired_lines,
        error=compiled.error,
    )
