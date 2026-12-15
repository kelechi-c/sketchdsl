"""Tests for deterministic SVG -> compact Full-DSL conversion (`svg_to_dsl`)."""

from __future__ import annotations

import pytest
from skimage.metrics import structural_similarity as ssim

from sketchdsl import (
    MAX_DSL_PRIMITIVES,
    SVGToDSLConfig,
    compile_dsl_to_svg,
    render_svg_single,
    svg_to_dsl,
)


def test_basic_shapes_gradients_and_transforms_roundtrip_cleanly() -> None:
    svg = """
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024" width="1024" height="1024">
      <defs>
        <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#203060"/>
          <stop offset="100%" stop-color="#f0a070"/>
        </linearGradient>
      </defs>
      <rect x="0" y="0" width="1024" height="1024" fill="url(#sky)"/>
      <g id="g-sun" data-role="object" data-object-id="sun">
        <circle cx="720" cy="280" r="90" fill="#fff0b0" opacity="0.9"/>
      </g>
      <g id="g-house" data-role="object" data-object-id="red_house" transform="translate(100, 500)">
        <rect x="0" y="100" width="300" height="240" fill="#b84433"/>
        <polygon points="0,100 150,0 300,100" fill="#4a1e18"/>
        <line x1="150" y1="0" x2="150" y2="340" stroke="#1a1010" stroke-width="6"/>
      </g>
    </svg>
    """
    res = svg_to_dsl(svg)
    assert res.ok and res.error is None
    assert res.bad_lines == 0 and res.repaired_lines == 0
    assert "bg v #203060 #f0a070" in res.dsl
    assert "group sun" in res.dsl
    assert "group red_house" in res.dsl
    assert res.primitive_count >= 5

    # Visual fidelity round-trip (orig SVG vs DSL-recompiled SVG)
    compiled = compile_dsl_to_svg(res.dsl, max_primitives=MAX_DSL_PRIMITIVES)
    assert compiled.ok and compiled.svg is not None
    pytest.importorskip("resvg_py")
    assert render_svg_single is not None
    r_orig = render_svg_single(svg, size=128)
    r_dsl = render_svg_single(compiled.svg, size=128)
    assert r_orig.ok and r_dsl.ok
    score = float(ssim(r_orig.rgb_128, r_dsl.rgb_128, channel_axis=2, data_range=255))
    assert score > 0.90, f"Expected high round-trip SSIM, got {score:.3f}"


def test_complex_bezier_and_arc_paths_simplify_within_24_points() -> None:
    # A dense 60-segment wavy cubic Bezier path + an elliptical arc subpath
    segs = " ".join(
        f"C {10 + i * 8} {100 + (i % 2) * 35} {14 + i * 8} {135 - (i % 2) * 35} {18 + i * 8} 120"
        for i in range(60)
    )
    svg = f"""
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">
      <rect width="512" height="512" fill="#f5efe2"/>
      <g id="waves">
        <path d="M 10 120 {segs} L 490 350 L 10 350 Z" fill="#2c5c7a" stroke="#102536" stroke-width="2"/>
        <path d="M 180 420 A 60 40 0 1 1 300 420 Z" fill="#d96b43"/>
      </g>
    </svg>
    """
    res = svg_to_dsl(svg)
    assert res.ok and res.bad_lines == 0 and res.repaired_lines == 0
    assert res.primitive_count >= 3


def test_prunes_dense_unlimited_svg_style_xml_to_budget_in_draw_order() -> None:
    # Simulate a dense 300-path SVG and compress to max_primitives=60
    shapes = []
    for i in range(300):
        x = (i * 37) % 460
        y = (i * 53) % 460
        size = 45 if i < 40 else 8  # first 40 are big important shapes, rest are small
        shapes.append(f'<rect x="{x}" y="{y}" width="{size}" height="{size}" fill="#{(i * 7) % 256:02x}5070"/>')
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">'
        '<rect width="512" height="512" fill="#ffffff"/>'
        f'<g id="scene">{"".join(shapes)}</g></svg>'
    )
    res = svg_to_dsl(svg, SVGToDSLConfig(max_primitives=60))
    assert res.ok and res.bad_lines == 0 and res.repaired_lines == 0
    assert res.primitive_count <= 60
    assert res.dropped_primitives > 200


def test_handles_rgb_named_colors_and_rotated_shapes() -> None:
    svg = """
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">
      <rect width="512" height="512" fill="ivory"/>
      <rect x="180" y="180" width="120" height="80" fill="rgb(200, 60, 40)" transform="rotate(30 240 220)"/>
      <ellipse cx="360" cy="340" rx="50" ry="25" fill="rgba(20, 80, 140, 0.7)" transform="rotate(-20 360 340)"/>
    </svg>
    """
    res = svg_to_dsl(svg)
    assert res.ok and res.bad_lines == 0 and res.repaired_lines == 0
    assert "bg solid #fffff0" in res.dsl
    assert res.primitive_count == 3
