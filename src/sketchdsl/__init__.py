"""Compact, deterministic bidirectional DSL <-> SVG compiler, validator, and simplifier."""

from __future__ import annotations

from sketchdsl.dsl import (
    MAX_DSL_PRIMITIVES,
    MAX_POINTS_PER_CMD,
    MAX_UNREADABLE_LINES,
    Blueprint,
    DSLCompileResult,
    compile_dsl_to_svg,
    extract_blueprint,
    extract_think_and_sketch,
)
from sketchdsl.svg_parser import (
    ALLOWED_TAGS,
    FORBIDDEN_TAGS,
    MAX_PRIMITIVES,
    PRIMITIVE_TAGS,
    ParsedSVG,
    extract_svg,
    extract_think_and_svg,
    parse_and_validate_svg,
)
from sketchdsl.svg_to_dsl import (
    SVGToDSLConfig,
    SVGToDSLResult,
    svg_to_dsl,
)

try:
    from sketchdsl.render import (
        RenderResult,
        ResvgPool,
        render_group_masks,
        render_svg_single,
        render_svg_to_png,
    )
except ImportError:  # optional `[render]` extra not installed
    RenderResult = None  # type: ignore[assignment,misc]
    ResvgPool = None  # type: ignore[assignment,misc]
    render_group_masks = None  # type: ignore[assignment]
    render_svg_single = None  # type: ignore[assignment]
    render_svg_to_png = None  # type: ignore[assignment]

__version__ = "0.1.0"

__all__ = [
    "ALLOWED_TAGS",
    "Blueprint",
    "DSLCompileResult",
    "FORBIDDEN_TAGS",
    "MAX_DSL_PRIMITIVES",
    "MAX_POINTS_PER_CMD",
    "MAX_PRIMITIVES",
    "MAX_UNREADABLE_LINES",
    "PRIMITIVE_TAGS",
    "ParsedSVG",
    "RenderResult",
    "ResvgPool",
    "SVGToDSLConfig",
    "SVGToDSLResult",
    "__version__",
    "compile_dsl_to_svg",
    "extract_blueprint",
    "extract_svg",
    "extract_think_and_sketch",
    "extract_think_and_svg",
    "parse_and_validate_svg",
    "render_group_masks",
    "render_svg_single",
    "render_svg_to_png",
    "svg_to_dsl",
]
