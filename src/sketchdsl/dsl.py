"""Compact line-oriented Sketch DSL -> deterministic semantic `<svg>` compiler.

One command per line, coordinates in 0..512, colours `#rrggbb` / `#rgb`:

    bg <v|h|d> <hex1> <hex2> [hex3]        (or `bg solid <hex>`)
    group <name>
    grad <hex1> <hex2> [v|h|d]             (fills the NEXT filled shape only)
    wash <hex|grad> <op> <x1> <y1> ...     (soft translucent colour wash)
    pencil <hex> <w> <op> <x1> <y1> ...    (flowing contour / gesture stroke)
    hatch <hex> <deg> <sp> <op> <x1> <y1> ... (1-line hand-drawn shadow hatching)
    rect / ellipse / poly / curve / stroke (legacy aliases still supported)

Minor slips are repaired (and counted); unreadable lines are skipped (and counted).
A 4-number `poly` is read as `rect x y w h`, and a primitive line identical to the
one just drawn is dropped, so a repetition loop does not inflate the count.
Every value written into the SVG is a parsed number, a normalized hex colour or
a sanitized slug, so model text can never inject markup.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from sketchdsl.svg_parser import extract_think_and_svg

MAX_DSL_PRIMITIVES = 220
MAX_UNREADABLE_LINES = 3
MAX_POINTS_PER_CMD = 24

_CANVAS = 512.0
_OPACITY_RANGE = (0.05, 1.0)
_STROKE_WIDTH_RANGE = (0.5, 40.0)
_FALLBACK_FILL = "#808080"
_GRAD_VECTORS = {"v": (0, 1), "h": (1, 0), "d": (1, 1)}
_BACKGROUND_SLUGS = {"bg", "background"}
_ALIASES = {
    "background": "bg",
    "polygon": "poly",
    "line": "stroke",
    "circle": "ellipse",
}

_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_SKETCH_OPEN_RE = re.compile(r"<sketch\b[^>]*>", re.IGNORECASE)
_SKETCH_LINE_OPEN_RE = re.compile(r"^[ \t]*<sketch\b[^>]*>", re.IGNORECASE | re.MULTILINE)
_SKETCH_CLOSE_RE = re.compile(r"</sketch\s*>", re.IGNORECASE)
_SKETCH_FENCE_RE = re.compile(r"```(?:sketch|dsl)\b[^\n]*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_HEX_RE = re.compile(r"#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{3})")
_BARE_HEX6_RE = re.compile(r"[0-9a-fA-F]{6}")


@dataclass
class DSLCompileResult:
    """Outcome of compiling one DSL sketch."""

    ok: bool
    svg: str | None
    primitive_count: int
    group_count: int
    stroked_count: int
    repaired_lines: int
    bad_lines: int
    error: str | None = None
    duplicate_lines: int = 0
    closed_tag: bool = False  # `</sketch>` present; only `extract_blueprint` sees the raw text


@dataclass
class Blueprint:
    """The drawable part of a model completion, whether it used the DSL or raw SVG."""

    think: str | None
    svg: str | None
    error: str | None = None
    dsl: DSLCompileResult | None = None


# --------------------------------------------------------------------------- extraction


def _find_sketch(text: str) -> str | None:
    """Return the body of the first non-empty `<sketch>` block (or ```sketch fence)."""
    for opened in _SKETCH_OPEN_RE.finditer(text):
        close = _SKETCH_CLOSE_RE.search(text, opened.end())
        if close is None:
            # Cut off mid-sketch: keep complete lines, drop a possibly partial last one
            body = text[opened.end() :]
            if not body.endswith("\n"):
                body = body.rpartition("\n")[0]
            return body.strip() or None
        body = text[opened.end() : close.start()].strip()
        if body:
            return body
    for fence in _SKETCH_FENCE_RE.finditer(text):
        if fence.group(1).strip():
            return fence.group(1).strip()
    return None


def _sketch_is_closed(raw_text: str) -> bool:
    """True when the drawing (outside `<think>`) ends with `</sketch>`."""
    think_end = _THINK_CLOSE_RE.search(raw_text)
    start = think_end.end() if think_end else 0
    opened = _SKETCH_OPEN_RE.search(raw_text, start)
    if opened is None:
        # Either a fenced block after </think>, or the sketch precedes a stray </think>
        opened, start = _SKETCH_OPEN_RE.search(raw_text), 0
    return _SKETCH_CLOSE_RE.search(raw_text, opened.end() if opened else start) is not None


def extract_think_and_sketch(raw_text: str) -> tuple[str | None, str | None]:
    """Split raw LLM output into `(think_text, sketch_dsl)`.

    A `</think>` with no opener means the chat template opened the block in the
    prompt. The think text is excluded from the sketch search.
    """
    if not isinstance(raw_text, str):
        return None, None
    close = _THINK_CLOSE_RE.search(raw_text)
    if close is not None:
        opened = _THINK_OPEN_RE.search(raw_text, 0, close.start())
        think_start = opened.end() if opened else 0
        before = raw_text[: opened.start()] if opened else ""
        sketch = _find_sketch(before + raw_text[close.end() :])
        if sketch is None and opened is None:
            # Stray closing tag after the sketch, not a template-opened think block
            return None, _find_sketch(raw_text)
        return raw_text[think_start : close.start()].strip(), sketch

    opened = _THINK_OPEN_RE.search(raw_text)
    if opened is None:
        return None, _find_sketch(raw_text)
    block = _SKETCH_LINE_OPEN_RE.search(raw_text, opened.end())
    if block is None:
        return raw_text[opened.end() :].strip(), None
    return raw_text[opened.end() : block.start()].strip(), _find_sketch(raw_text[block.start() :])


# --------------------------------------------------------------------------- compiling


class _BadLine(ValueError):
    """A line that cannot be turned into anything drawable."""


def _fmt(value: float) -> str:
    text = f"{value:.1f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "_", name.lower()).strip("_-")
    if slug.startswith("g-"):
        slug = slug[2:]
    return slug[:40].strip("_-") or "object"


class _Compiler:
    def __init__(self) -> None:
        self.defs: list[str] = []
        self.background: list[str] = []
        self.groups: list[tuple[str, list[str]]] = []
        self.current = self.background
        self.pending_grad: tuple[str, str, str] | None = None
        self.primitives = 0
        self.stroked = 0
        self.repaired_lines = 0
        self.bad_lines = 0
        self.duplicate_lines = 0
        self._last_primitive: tuple[str, ...] | None = None
        self._bg_grads = 0
        self._grads = 0
        self._repaired = False  # set by any helper while handling the current line

    # -- token helpers ---------------------------------------------------------

    def _color(self, token: str) -> str | None:
        if _HEX_RE.fullmatch(token):
            digits = token[1:].lower()
            if len(digits) == 3:
                self._repaired = True
                digits = "".join(c * 2 for c in digits)
            elif len(digits) == 8:
                self._repaired = True
                digits = digits[:6]
            return f"#{digits}"
        if _BARE_HEX6_RE.fullmatch(token):
            self._repaired = True
            return f"#{token.lower()}"
        return None

    def _require_color(self, token: str) -> str:
        color = self._color(token)
        if color is None:
            raise _BadLine(f"bad colour {token!r}")
        return color

    def _number(self, token: str) -> float:
        scale = 1.0
        if token.endswith("px"):
            token, self._repaired = token[:-2], True
        elif token.endswith("%"):
            token, scale, self._repaired = token[:-1], 0.01, True
        try:
            value = float(token) * scale
        except ValueError:
            raise _BadLine(f"bad number {token!r}") from None
        if not math.isfinite(value):
            raise _BadLine(f"non-finite number {token!r}")
        return value

    def _is_number(self, token: str) -> bool:
        try:
            self._number(token)
        except _BadLine:
            return False
        return True

    def _clamp(self, value: float, lo: float = 0.0, hi: float = _CANVAS) -> float:
        if value < lo or value > hi:
            self._repaired = True
            return min(max(value, lo), hi)
        return value

    def _split_opacity(self, args: list[str]) -> tuple[list[str], float | None]:
        """Pull `op=<v>` style tokens out of an argument list."""
        rest: list[str] = []
        opacity: float | None = None
        for token in args:
            key, sep, value = token.partition("=")
            if not sep:
                rest.append(token)
                continue
            if key.lower() in {"op", "opacity"}:
                opacity = self._clamp(self._number(value), *_OPACITY_RANGE)
                if key.lower() != "op":
                    self._repaired = True
            else:
                self._repaired = True
        return rest, opacity

    def _points(
        self, tokens: list[str], minimum: int, opacity: float | None
    ) -> tuple[list[tuple[float, float]], float | None]:
        values = [self._number(t) for t in tokens]
        if len(values) % 2:
            self._repaired = True
            last = values.pop()
            if opacity is None and 0.0 < last < 1.0:  # a bare trailing opacity
                opacity = self._clamp(last, *_OPACITY_RANGE)
        coords = [self._clamp(v) for v in values]
        points = list(zip(coords[::2], coords[1::2]))
        if len(points) < minimum:
            raise _BadLine(f"needs at least {minimum} points")
        if len(points) > MAX_POINTS_PER_CMD:
            raise _BadLine(f"too many points ({len(points)} > {MAX_POINTS_PER_CMD})")
        return points, opacity

    def _gradient_def(self, gid: str, direction: str, colors: list[str]) -> None:
        x2, y2 = _GRAD_VECTORS[direction]
        stops = "".join(
            f'<stop offset="{round(100 * i / (len(colors) - 1))}%" stop-color="{c}"/>'
            for i, c in enumerate(colors)
        )
        self.defs.append(
            f'<linearGradient id="{gid}" x1="0" y1="0" x2="{x2}" y2="{y2}">{stops}</linearGradient>'
        )

    def _fill(self, token: str) -> tuple[str, tuple[str, str, str] | None]:
        """Resolve a fill slot. The pending gradient is only consumed on emit."""
        if self.pending_grad is not None:
            return "", self.pending_grad
        if token.lower() == "grad":
            self._repaired = True
            return _FALLBACK_FILL, None
        return self._require_color(token), None

    def _emit_filled(
        self,
        tag: str,
        geometry: str,
        fill: str,
        grad: tuple[str, str, str] | None,
        opacity: float | None,
    ) -> None:
        if grad is not None:
            self._grads += 1
            gid = f"grad-{self._grads}"
            self._gradient_def(gid, grad[2], [grad[0], grad[1]])
            fill = f"url(#{gid})"
            self.pending_grad = None
        alpha = "" if opacity is None else f' opacity="{opacity:g}"'
        self.current.append(f'<{tag} {geometry} fill="{fill}"{alpha}/>')
        self.primitives += 1

    # -- commands --------------------------------------------------------------

    def cmd_bg(self, args: list[str]) -> None:
        if not args:
            raise _BadLine("bg needs colours")
        head = args[0].lower()
        if head in _GRAD_VECTORS or head == "solid":
            direction, color_tokens = head, args[1:]
        else:
            direction, color_tokens, self._repaired = "v", args, True
        colors = [self._require_color(t) for t in color_tokens]
        if not colors:
            raise _BadLine("bg needs colours")
        limit = 1 if direction == "solid" else 3
        if len(colors) > limit:
            self._repaired = True
            colors = colors[:limit]
        if direction == "solid" or len(colors) == 1:
            if direction != "solid":
                self._repaired = True
            fill = colors[0]
        else:
            self._bg_grads += 1
            gid = "bg-grad" if self._bg_grads == 1 else f"bg-grad-{self._bg_grads}"
            self._gradient_def(gid, direction, colors)
            fill = f"url(#{gid})"
        self.background.append(f'<rect x="0" y="0" width="512" height="512" fill="{fill}"/>')
        self.primitives += 1

    def cmd_group(self, args: list[str]) -> None:
        name = "_".join(args)
        slug = _slugify(name)
        if slug != name:
            self._repaired = True
        if slug in _BACKGROUND_SLUGS:
            self.current = self.background
            return
        self.current = []
        self.groups.append((slug, self.current))

    def cmd_grad(self, args: list[str]) -> None:
        directions = [a.lower() for a in args if a.lower() in _GRAD_VECTORS]
        colors = [self._require_color(a) for a in args if a.lower() not in _GRAD_VECTORS]
        if len(colors) < 2:
            raise _BadLine("grad needs two colours")
        if len(colors) > 2 or len(directions) > 1 or (directions and args[-1].lower() not in _GRAD_VECTORS):
            self._repaired = True
        self.pending_grad = (colors[0], colors[1], directions[0] if directions else "v")

    def cmd_rect(self, args: list[str]) -> None:
        args, opacity = self._split_opacity(args)
        if len(args) < 5:
            raise _BadLine("rect needs fill x y w h")
        fill, grad = self._fill(args[0])
        x, y, w, h = (self._number(a) for a in args[1:5])
        opacity = self._trailing_opacity(args[5:], opacity)
        x0, y0 = self._clamp(x), self._clamp(y)
        # Clamp the far corner too, so an off-canvas origin keeps the visible extent
        x1, y1 = self._clamp(x + w), self._clamp(y + h)
        if w <= 0 or h <= 0 or x1 - x0 < 0.05 or y1 - y0 < 0.05:
            raise _BadLine("rect has no area")
        geometry = f'x="{_fmt(x0)}" y="{_fmt(y0)}" width="{_fmt(x1 - x0)}" height="{_fmt(y1 - y0)}"'
        self._emit_filled("rect", geometry, fill, grad, opacity)

    def cmd_ellipse(self, args: list[str], circle: bool = False) -> None:
        args, opacity = self._split_opacity(args)
        need = 4 if circle else 5
        if len(args) < need:
            raise _BadLine("ellipse needs fill cx cy rx ry")
        fill, grad = self._fill(args[0])
        nums = [self._clamp(self._number(a)) for a in args[1:need]]
        if circle:
            nums.append(nums[2])
        cx, cy, rx, ry = nums
        opacity = self._trailing_opacity(args[need:], opacity)
        if rx < 0.05 or ry < 0.05:
            raise _BadLine("ellipse has no area")
        geometry = f'cx="{_fmt(cx)}" cy="{_fmt(cy)}" rx="{_fmt(rx)}" ry="{_fmt(ry)}"'
        self._emit_filled("ellipse", geometry, fill, grad, opacity)

    def _trailing_opacity(self, extra: list[str], opacity: float | None) -> float | None:
        if not extra:
            return opacity
        if len(extra) > 1 or opacity is not None:
            self._repaired = True
        return opacity if opacity is not None else self._clamp(self._number(extra[0]), *_OPACITY_RANGE)

    def _closed_shape(self, args: list[str]) -> tuple[str, list[tuple[float, float]], tuple | None, float | None]:
        args, opacity = self._split_opacity(args)
        if not args:
            raise _BadLine("shape needs a fill")
        fill, grad = self._fill(args[0])
        points, opacity = self._points(args[1:], 3, opacity)
        xs, ys = zip(*points)
        if max(xs) - min(xs) < 0.05 or max(ys) - min(ys) < 0.05:
            raise _BadLine("shape has no area")
        return fill, points, grad, opacity

    def cmd_poly(self, args: list[str]) -> None:
        plain, _ = self._split_opacity(args)
        if len(plain) == 5 and all(self._is_number(t) for t in plain[1:]):
            # `poly x y w h` is a common slip for `rect`
            self._repaired = True
            self.cmd_rect(args)
            return
        fill, points, grad, opacity = self._closed_shape(args)
        d = "M" + "L".join(f"{_fmt(x)} {_fmt(y)}" for x, y in points) + "Z"
        self._emit_filled("path", f'd="{d}"', fill, grad, opacity)

    def cmd_curve(self, args: list[str]) -> None:
        fill, points, grad, opacity = self._closed_shape(args)
        mids = [
            ((ax + bx) / 2, (ay + by) / 2)
            for (ax, ay), (bx, by) in zip(points, points[1:] + points[:1])
        ]
        start = mids[-1]
        d = f"M{_fmt(start[0])} {_fmt(start[1])}" + "".join(
            f"Q{_fmt(px)} {_fmt(py)} {_fmt(mx)} {_fmt(my)}" for (px, py), (mx, my) in zip(points, mids)
        )
        self._emit_filled("path", f'd="{d}Z"', fill, grad, opacity)

    def cmd_stroke(self, args: list[str]) -> None:
        args, opacity = self._split_opacity(args)
        if len(args) < 2:
            raise _BadLine("stroke needs colour width points")
        color = self._color(args[0])
        if color is None:
            if args[0].lower() != "grad":
                raise _BadLine(f"bad colour {args[0]!r}")
            color, self._repaired = _FALLBACK_FILL, True
        width = self._clamp(self._number(args[1]), *_STROKE_WIDTH_RANGE)
        points, opacity = self._points(args[2:], 2, opacity)
        if len(set(points)) < 2:
            raise _BadLine("stroke has no length")

        def pt(p: tuple[float, float]) -> str:
            return f"{_fmt(p[0])} {_fmt(p[1])}"

        def mid(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
            return (a[0] + b[0]) / 2, (a[1] + b[1]) / 2

        if len(points) == 2:
            d = f"M{pt(points[0])}L{pt(points[1])}"
        else:
            d = f"M{pt(points[0])}L{pt(mid(points[0], points[1]))}"
            d += "".join(f"Q{pt(p)} {pt(mid(p, q))}" for p, q in zip(points[1:-1], points[2:]))
            d += f"L{pt(points[-1])}"
        alpha = "" if opacity is None else f' opacity="{opacity:g}"'
        self.current.append(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{_fmt(width)}" '
            f'stroke-linecap="round" stroke-linejoin="round"{alpha}/>'
        )
        self.primitives += 1
        self.stroked += 1

    # -- 4-tool Sketchbook commands (wash, pencil, hatch) ---------------------

    def cmd_wash(self, args: list[str]) -> None:
        """Soft translucent colour wash: `wash <hex|grad> <opacity> <x1 y1 x2 y2 ...>`."""
        args, kw_op = self._split_opacity(args)
        if len(args) < 7:
            raise _BadLine("wash needs colour opacity and 3+ points")
        fill, grad = self._fill(args[0])
        second = self._number(args[1])
        if kw_op is None and 0.0 < second <= 1.0 and (len(args) - 2) >= 6:
            opacity = self._clamp(second, 0.08, 0.92)
            coord_args = args[2:]
        else:
            # Omitted opacity -> default translucent wash
            opacity = self._clamp(kw_op if kw_op is not None else 0.45, 0.08, 0.92)
            coord_args = args[1:]
            if kw_op is None:
                self._repaired = True
        points, opacity = self._points(coord_args, 3, opacity)
        xs, ys = zip(*points)
        if max(xs) - min(xs) < 0.05 or max(ys) - min(ys) < 0.05:
            raise _BadLine("wash has no area")
        mids = [
            ((ax + bx) / 2, (ay + by) / 2)
            for (ax, ay), (bx, by) in zip(points, points[1:] + points[:1])
        ]
        start = mids[-1]
        d = f"M{_fmt(start[0])} {_fmt(start[1])}" + "".join(
            f"Q{_fmt(px)} {_fmt(py)} {_fmt(mx)} {_fmt(my)}" for (px, py), (mx, my) in zip(points, mids)
        )
        self._emit_filled("path", f'd="{d}Z"', fill, grad, opacity)

    def cmd_pencil(self, args: list[str]) -> None:
        """Organic pencil/ink contour stroke: `pencil <hex> <width> <opacity> <x1 y1 x2 y2 ...>`."""
        args, kw_op = self._split_opacity(args)
        if len(args) < 6:
            raise _BadLine("pencil needs colour width opacity and 2+ points")
        color = self._color(args[0])
        if color is None:
            raise _BadLine(f"bad pencil colour {args[0]!r}")
        width = self._clamp(self._number(args[1]), 0.6, 14.0)
        third = self._number(args[2])
        if kw_op is None and 0.0 < third <= 1.0 and (len(args) - 3) >= 4:
            opacity = self._clamp(third, 0.12, 1.0)
            coord_args = args[3:]
        else:
            opacity = self._clamp(kw_op if kw_op is not None else 0.85, 0.12, 1.0)
            coord_args = args[2:]
            if kw_op is None:
                self._repaired = True
        points, opacity = self._points(coord_args, 2, opacity)
        if len(set(points)) < 2:
            raise _BadLine("pencil stroke has no length")

        def pt(p: tuple[float, float]) -> str:
            return f"{_fmt(p[0])} {_fmt(p[1])}"

        def mid(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
            return (a[0] + b[0]) / 2, (a[1] + b[1]) / 2

        if len(points) == 2:
            mx, my = mid(points[0], points[1])
            d = f"M{pt(points[0])}Q{_fmt(mx)} {_fmt(my)} {pt(points[1])}"
        else:
            d = f"M{pt(points[0])}L{pt(mid(points[0], points[1]))}"
            d += "".join(f"Q{pt(p)} {pt(mid(p, q))}" for p, q in zip(points[1:-1], points[2:]))
            d += f"L{pt(points[-1])}"
        self.current.append(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{_fmt(width)}" '
            f'stroke-linecap="round" stroke-linejoin="round" opacity="{opacity:g}"/>'
        )
        self.primitives += 1
        self.stroked += 1

    def cmd_hatch(self, args: list[str]) -> None:
        """1-line parallel pencil hatching clipped inside a polygon:
        `hatch <hex> <angle_deg> <spacing> <opacity> <x1 y1 x2 y2 x3 y3 ...>`.
        """
        args, kw_op = self._split_opacity(args)
        if len(args) < 9:
            raise _BadLine("hatch needs colour angle spacing opacity and 3+ points")
        color = self._color(args[0])
        if color is None:
            raise _BadLine(f"bad hatch colour {args[0]!r}")
        angle_deg = self._clamp(self._number(args[1]), -180.0, 180.0)
        spacing = self._clamp(self._number(args[2]), 4.0, 28.0)
        fourth = self._number(args[3])
        if kw_op is None and 0.0 < fourth <= 1.0 and (len(args) - 4) >= 6:
            opacity = self._clamp(fourth, 0.12, 1.0)
            coord_args = args[4:]
        else:
            opacity = self._clamp(kw_op if kw_op is not None else 0.55, 0.12, 1.0)
            coord_args = args[3:]
            if kw_op is None:
                self._repaired = True
        points, opacity = self._points(coord_args, 3, opacity)
        xs, ys = zip(*points)
        if max(xs) - min(xs) < 1.0 or max(ys) - min(ys) < 1.0:
            raise _BadLine("hatch region has no area")

        # Rotate polygon into hatch-aligned space (horizontal scanlines), clip, rotate back.
        rad = math.radians(angle_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        cx, cy = 256.0, 256.0

        def rot(px: float, py: float, s: float) -> tuple[float, float]:
            dx, dy = px - cx, py - cy
            return cx + dx * cos_a - dy * (s * sin_a), cy + dx * (s * sin_a) + dy * cos_a

        rpts = [rot(x, y, -1.0) for x, y in points]
        min_y = min(p[1] for p in rpts)
        max_y = max(p[1] for p in rpts)
        span = max_y - min_y
        if span < 2.0:
            raise _BadLine("hatch span too thin")
        # Cap at 55 scanlines so huge zones stay compact.
        eff_spacing = max(spacing, span / 55.0)
        segments: list[str] = []
        n = len(rpts)
        y = min_y + eff_spacing * 0.5
        line_idx = 0
        while y < max_y and line_idx < 55:
            hits: list[float] = []
            for i in range(n):
                x1, y1 = rpts[i]
                x2, y2 = rpts[(i + 1) % n]
                if (y1 <= y < y2) or (y2 <= y < y1):
                    t = (y - y1) / (y2 - y1)
                    hits.append(x1 + t * (x2 - x1))
            hits.sort()
            for j in range(0, len(hits) - 1, 2):
                xa, xb = hits[j], hits[j + 1]
                if xb - xa < 2.0:
                    continue
                # Subtle deterministic hand-drawn bow (+/- 1.0 px) at the midpoint
                bow = 1.0 if (line_idx % 2 == 0) else -1.0
                p0 = rot(xa, y, 1.0)
                pm = rot((xa + xb) * 0.5, y + bow, 1.0)
                p1 = rot(xb, y, 1.0)
                x0 = min(max(p0[0], 0.0), _CANVAS)
                y0 = min(max(p0[1], 0.0), _CANVAS)
                xm = min(max(pm[0], 0.0), _CANVAS)
                ym = min(max(pm[1], 0.0), _CANVAS)
                xe = min(max(p1[0], 0.0), _CANVAS)
                ye = min(max(p1[1], 0.0), _CANVAS)
                segments.append(f"M{_fmt(x0)} {_fmt(y0)}Q{_fmt(xm)} {_fmt(ym)} {_fmt(xe)} {_fmt(ye)}")
            y += eff_spacing
            line_idx += 1

        if not segments:
            raise _BadLine("hatch produced no lines")
        d = "".join(segments)
        self.current.append(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.35" '
            f'stroke-linecap="round" opacity="{opacity:g}"/>'
        )
        self.primitives += 1
        self.stroked += 1

    # -- driver ----------------------------------------------------------------

    def feed(self, line: str) -> None:
        line = line.strip()
        if not line or line.startswith(("#", "```")):
            return
        if _SKETCH_OPEN_RE.fullmatch(line) or _SKETCH_CLOSE_RE.fullmatch(line):
            return
        self._repaired = False
        tokens = line.split()
        # A '#' token that is not a colour starts an inline comment
        for i, token in enumerate(tokens):
            if token.startswith("#") and not _HEX_RE.fullmatch(token.rstrip(",")):
                tokens = tokens[:i]
                break
        if any("," in token for token in tokens):
            tokens, self._repaired = " ".join(tokens).replace(",", " ").split(), True
        if not tokens:
            return

        name = tokens[0].lower()
        circle = name == "circle"
        if name in _ALIASES:
            name, self._repaired = _ALIASES[name], True
        handler = getattr(self, f"cmd_{name}", None)
        key = (name, *(t.lower() for t in tokens[1:]))
        if key == self._last_primitive:
            self.duplicate_lines += 1
            return
        before = self.primitives
        try:
            if handler is None:
                raise _BadLine(f"unknown command {tokens[0]!r}")
            if circle:
                handler(tokens[1:], circle=True)
            else:
                handler(tokens[1:])
        except _BadLine:
            self.bad_lines += 1
            self._last_primitive = None
            return
        # Only lines that drew something can be "repeated"
        self._last_primitive = key if self.primitives > before else None
        if self._repaired:
            self.repaired_lines += 1

    def object_groups(self) -> list[tuple[str, list[str]]]:
        """Non-empty groups in draw order, with repeated names suffixed `-2`, `-3`, ..."""
        used: set[str] = set()
        out: list[tuple[str, list[str]]] = []
        for slug, shapes in self.groups:
            if not shapes:
                continue
            unique, n = slug, 1
            while unique in used:
                n += 1
                unique = f"{slug}-{n}"
            used.add(unique)
            out.append((unique, shapes))
        return out

    def to_svg(self) -> str:
        parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">']
        if self.defs:
            parts.append(f"<defs>{''.join(self.defs)}</defs>")
        if self.background:
            parts.append(f'<g id="g-bg" data-role="background">{"".join(self.background)}</g>')
        parts.extend(
            f'<g id="g-{slug}" data-role="object" data-object-id="{slug}">{"".join(shapes)}</g>'
            for slug, shapes in self.object_groups()
        )
        parts.append("</svg>")
        return "".join(parts)


def compile_dsl_to_svg(dsl_text: str, max_primitives: int = MAX_DSL_PRIMITIVES) -> DSLCompileResult:
    """Compile a Sketch DSL program into a normalized 512x512 semantic SVG.

    Rejected when more than `MAX_UNREADABLE_LINES` lines are unreadable, or the
    sketch draws nothing, or it draws more than `max_primitives` shapes.
    """
    compiler = _Compiler()
    for line in (dsl_text or "").splitlines():
        compiler.feed(line)
        if compiler.primitives > max_primitives:
            break

    error: str | None = None
    if compiler.primitives > max_primitives:
        error = f"Primitive count exceeds max_primitives={max_primitives}"
    elif compiler.bad_lines > MAX_UNREADABLE_LINES:
        error = f"{compiler.bad_lines} unreadable lines (max {MAX_UNREADABLE_LINES})"
    elif compiler.primitives == 0:
        error = "Sketch contains 0 primitives"

    return DSLCompileResult(
        ok=error is None,
        svg=None if error else compiler.to_svg(),
        primitive_count=compiler.primitives,
        group_count=len(compiler.object_groups()),
        stroked_count=compiler.stroked,
        repaired_lines=compiler.repaired_lines,
        bad_lines=compiler.bad_lines,
        error=error,
        duplicate_lines=compiler.duplicate_lines,
    )


def extract_blueprint(
    raw_text: str,
    max_primitives: int = MAX_DSL_PRIMITIVES,
    max_chars: int | None = None,
) -> Blueprint:
    """Turn a completion into an SVG: compile `<sketch>` if present, else take raw `<svg>`.

    `max_chars` limits what the model wrote (DSL or SVG), not the compiled SVG.
    """
    think, sketch = extract_think_and_sketch(raw_text)
    if sketch is None:
        think, payload = extract_think_and_svg(raw_text)
        if payload is None:
            return Blueprint(think, None, "No <sketch>...</sketch> or <svg>...</svg> block found")
    else:
        payload = sketch
    if max_chars is not None and len(payload) > max_chars:
        return Blueprint(think, None, f"exceeds_max_chars({len(payload)}>{max_chars})")
    if sketch is None:
        return Blueprint(think, payload)
    result = compile_dsl_to_svg(sketch, max_primitives=max_primitives)
    result.closed_tag = _sketch_is_closed(raw_text)
    return Blueprint(think, result.svg, result.error, result)
