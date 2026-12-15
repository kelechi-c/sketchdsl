# sketchdsl

Compact, deterministic bidirectional **`DSL ↔ SVG`** compiler, validator, and simplifier for VLMs, LLMs, and RL-for-drawing.

`sketchdsl` compiles a line-oriented 512×512 drawing language into clean, semantic, injection-safe `<svg>` documents—and decompiles arbitrary SVG XML (including dense multi-thousand-token exports) back into compact Sketch DSL with **1.6×–4× token/character compression** and zero markup injection.

<p align="center">
  <img src="assets/example_sailboat.png" alt="Sailboat at dusk rendered from Sketch DSL" width="320" />
</p>

```text
bg v #2b2d6e #e8785a #ffd08a
group sun_glow
wash #fff1b8 0.75 330 236 355 196 408 196 418 242 390 278 340 274
group sea
grad #c4625a #1b2a52 v
wash grad 0.88 0 292 512 292 512 512 0 512
hatch #141c38 8 10 0.45 0 360 512 360 512 512 0 512
pencil #ffd9a0 2.5 0.8 318 312 366 316 428 311
group sailboat
wash #f6efe4 0.85 214 112 214 300 112 300
wash #3a1f2b 0.88 96 316 160 352 268 350 330 312 240 322
hatch #24101a -40 7 0.55 226 150 306 300 226 300
pencil #2b141e 3.0 0.9 220 104 220 318
pencil #2b141e 2.0 0.85 96 316 160 352 268 350 330 312
```

---

## Why `sketchdsl`?

- **Token & character efficiency (1.6×–4× smaller than XML):** Eliminates verbose `<path d="...">` attribute noise, repeated namespaces, and XML closing tags so VLM/LLM completions fit rich multi-object scenes inside tight context budgets.
- **Zero markup injection:** Every compiled output value is a parsed float, normalized `#rrggbb` hex color, or sanitized slug—model completions can never inject `<script>`, event handlers, external URLs, or malformed XML.
- **Semantic object grouping:** Every `group <name>` compiles to `<g id="g-<name>" data-role="object" data-object-id="<name>">`, while `parse_and_validate_svg` extracts isolated per-object SVGs ready for reward masks or editing.
- **Deterministic auto-repair & loop protection:** Automatically repairs minor LLM formatting slips (`#f00` → `#ff0000`, bare hex `00ff00`, commas, `4`-arg `poly` → `rect`, out-of-range coordinates/opacities), drops consecutive identical lines to prevent repetition loops, and enforces strict budgets (`MAX_DSL_PRIMITIVES = 220`, `MAX_POINTS_PER_CMD = 24`, `MAX_UNREADABLE_LINES = 3`).
- **Full SVG → DSL decompilation:** Resolves `<defs>` linear/radial gradients, inherited `<g>` styles, 2D affine transforms (`translate`, `scale`, `rotate`, `skewX`, `skewY`, `matrix`), and full `<path d="...">` commands (`M/L/H/V/C/S/Q/T/A/Z`), simplifying contours via Ramer-Douglas-Peucker and pruning lowest-importance micro-shapes in back-to-front draw order.

---

## Installation

Core compiler, SVG validator/sanitizer, and SVG → DSL simplifier (requires only `lxml`):

```bash
pip install sketchdsl
```

With optional in-memory `resvg-py` rasterization (`render_svg_single`, `ResvgPool`, `sketchdsl render`):

```bash
pip install "sketchdsl[render]"
```

From source with `uv`:

```bash
uv sync --extra render --extra dev
```

---

## Complete DSL Syntax

One command per line on a normalized `0..512` canvas (`x` right, `y` down). Colours use `#rrggbb` (3-digit `#rgb`, 8-digit `#rrggbbaa`, and bare `rrggbb` are auto-repaired). `# ...` starts line or inline comments.

### Canvas, Groups & Gradients

| Command | Syntax | Description |
| :--- | :--- | :--- |
| `bg` | `bg <v\|h\|d> <hex1> <hex2> [hex3]` | Vertical (`v`), horizontal (`h`), or diagonal (`d`) backdrop gradient (2–3 stops). Alias: `background`. |
| `bg solid` | `bg solid <hex>` | Solid 512×512 canvas backdrop fill. |
| `group` | `group <name>` | Start a named semantic object `<g id="g-<name>">`. Names `bg`/`background` route into `<g id="g-bg">`. |
| `grad` | `grad <hex1> <hex2> [v\|h\|d]` | Define a 2-stop linear gradient consumed by the **next** filled shape only (pass `grad` as its color). |

### Precision Geometry

| Command | Syntax | Description |
| :--- | :--- | :--- |
| `rect` | `rect <hex\|grad> <x> <y> <w> <h> [op=0.8]` | Crisp axis-aligned rectangle (clamped to `0..512`). |
| `ellipse` | `ellipse <hex\|grad> <cx> <cy> <rx> <ry> [op=0.8]` | Filled ellipse. Alias `circle <hex\|grad> <cx> <cy> <r> [op=0.8]`. |
| `poly` | `poly <hex\|grad> <x1> <y1> ... <xn> <yn> [op=0.8]` | Sharp closed polygon (`3..24` points; 4 numbers auto-repair to `rect`). Alias: `polygon`. |
| `curve` | `curve <hex\|grad> <x1> <y1> ... <xn> <yn> [op=0.8]` | Smooth closed quadratic Bezier loop (`3..24` control points). |
| `stroke` | `stroke <hex> <w> <x1> <y1> ... <xn> <yn> [op=0.8]` | Open rounded ink contour (`2` points = straight segment; `3..24` = smooth curve; width `0.5..40`). Alias: `line`. |

### Organic Sketchbook Tools

| Command | Syntax | Description |
| :--- | :--- | :--- |
| `wash` | `wash <hex\|grad> <opacity> <x1> <y1> ... <xn> <yn>` | Soft translucent watercolor wash rendered as a smooth closed quadratic Bezier (`3..24` pts, opacity `0.08..0.92`). |
| `pencil` | `pencil <hex> <width> <opacity> <x1> <y1> ... <xn> <yn>` | Flowing pencil/ink contour or gesture stroke (`2..24` pts, width `0.6..14`, opacity `0.12..1.0`). |
| `hatch` | `hatch <hex> <deg> <spacing> <opacity> <x1> <y1> ...` | Parallel clipped shadow hatching inside a polygon (`-180..180°`, spacing `4..28`, `3..24` pts) with subtle deterministic hand-drawn bow. |

---

## Python API Quickstart

```python
from sketchdsl import (
    SVGToDSLConfig,
    compile_dsl_to_svg,
    extract_blueprint,
    parse_and_validate_svg,
    svg_to_dsl,
)

dsl = """
bg v #1a2a5c #f2a65a #ffd9a0
group sun
ellipse #fff1b8 380 120 60 60 0.95
group hill
curve #3d3566 0 340 160 250 360 280 512 310 512 512 0 512
"""

# 1. Compile DSL -> normalized 512x512 semantic SVG
compiled = compile_dsl_to_svg(dsl)
assert compiled.ok and compiled.svg is not None

# 2. Parse, validate, and extract isolated per-object SVGs
parsed = parse_and_validate_svg(compiled.svg)
print(parsed.primitive_count, [g["object_id"] for g in parsed.object_groups])
# -> 3 ['sun', 'hill']

# 3. Decompile & simplify any SVG -> compact DSL
decompiled = svg_to_dsl(compiled.svg, SVGToDSLConfig(max_primitives=120, rdp_epsilon=1.6))
print(decompiled.dsl)

# 4. Extract <think> + <sketch> (or fallback <svg>) from raw LLM/VLM completions
bp = extract_blueprint("<think>Sun over hill.</think>\n<sketch>\n" + dsl + "\n</sketch>")
assert bp.svg is not None and bp.dsl is not None and bp.dsl.closed_tag
```

### Optional In-Memory Rasterization (`sketchdsl[render]`)

```python
from sketchdsl import ResvgPool, render_svg_single

res = render_svg_single(compiled.svg, size=512, return_alpha=True)
# res.rgb_512 (512, 512, 3), res.rgb_128, res.rgb_64, res.rgb_32, res.alpha_64

with ResvgPool() as pool:
    batch = pool.render_batch([compiled.svg] * 8, size=64)
```

---

## CLI Quickstart

```bash
# Compile DSL to normalized 512x512 SVG (supports '-' for stdin)
sketchdsl compile scene.dsl -o scene.svg
cat scene.dsl | sketchdsl compile - > scene.svg

# Decompile & simplify any SVG back into compact DSL
sketchdsl decompile scene.svg -o simplified.dsl --max-primitives 120 --rdp-epsilon 1.6

# Render either .dsl or .svg directly to PNG (requires sketchdsl[render])
sketchdsl render scene.dsl -o scene.png --size 512

# Inspect XML vs DSL size, compression ratio, and line repair stats
sketchdsl stats scene.svg
```

---

## License

MIT © 2026 Kelechi
