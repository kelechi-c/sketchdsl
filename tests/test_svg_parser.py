"""Comprehensive unit tests for `sketchdsl.svg_parser` and optional `sketchdsl.render`."""

from __future__ import annotations

import time

import pytest

from sketchdsl import (
    ALLOWED_TAGS,
    FORBIDDEN_TAGS,
    MAX_PRIMITIVES,
    PRIMITIVE_TAGS,
    ParsedSVG,
    RenderResult,
    ResvgPool,
    extract_svg,
    extract_think_and_svg,
    parse_and_validate_svg,
    render_group_masks,
    render_svg_single,
)

VALID_SEMANTIC_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">
  <defs>
    <linearGradient id="skyGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#1d3557"/>
      <stop offset="100%" stop-color="#457b9d"/>
    </linearGradient>
    <radialGradient id="sunGlow" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#ffb703"/>
      <stop offset="100%" stop-color="#fb8500"/>
    </radialGradient>
  </defs>
  <g id="g-bg" data-role="background">
    <rect x="0" y="0" width="512" height="512" fill="url(#skyGrad)"/>
  </g>
  <g id="g-sun" data-role="object" data-object-id="sun">
    <circle cx="120" cy="120" r="60" fill="url(#sunGlow)"/>
  </g>
  <g id="g-house" data-role="object" data-object-id="house">
    <rect x="280" y="260" width="160" height="140" fill="#e76f51"/>
    <polygon points="270,260 360,180 450,260" fill="#264653"/>
    <path d="M 340 400 L 340 330 L 380 330 L 380 400 Z" fill="#2a9d8f"/>
  </g>
  <g id="g-bird">
    <polyline points="180,90 195,80 210,90" fill="none" stroke="#ffffff" stroke-width="4"/>
  </g>
</svg>"""


def test_exports_and_constants() -> None:
    assert MAX_PRIMITIVES == 220
    assert PRIMITIVE_TAGS == {"path", "rect", "circle", "ellipse", "polygon", "polyline", "line"}
    assert {"svg", "g", "defs", "linearGradient", "radialGradient", "stop"} <= ALLOWED_TAGS
    assert {"script", "image", "foreignObject", "filter", "use", "style"} <= FORBIDDEN_TAGS


def test_parse_valid_semantic_svg() -> None:
    parsed = parse_and_validate_svg(VALID_SEMANTIC_SVG)
    assert isinstance(parsed, ParsedSVG)
    assert parsed.is_valid is True
    assert parsed.error is None
    assert parsed.sanitized_svg is not None
    assert parsed.sanitized_svg.startswith(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">'
    )
    assert parsed.primitive_count == 6
    assert parsed.gradient_count == 2
    assert parsed.has_background_group is True
    assert parsed.zero_area_primitives == 0

    # Background group excluded; 2 data-role="object" + 1 named top-level <g id="g-bird">
    assert len(parsed.object_groups) == 3
    ids = [g["id"] for g in parsed.object_groups]
    assert ids == ["g-sun", "g-house", "g-bird"]
    assert parsed.object_groups[0]["object_id"] == "sun"
    assert parsed.object_groups[0]["role"] == "object"
    assert parsed.object_groups[0]["primitive_count"] == 1
    assert parsed.object_groups[1]["primitive_count"] == 3
    assert parsed.object_groups[2]["object_id"] == "g-bird"

    for grp in parsed.object_groups:
        iso = grp["isolated_svg"]
        assert 'viewBox="0 0 512 512"' in iso
        assert 'width="512"' in iso and 'height="512"' in iso
        assert "<defs>" in iso
        assert "skyGrad" in iso
        assert grp["id"] in iso
        assert "g-bg" not in iso


@pytest.mark.parametrize(
    "fence",
    [
        f"Here is the blueprint:\n```svg\n{VALID_SEMANTIC_SVG}\n```\nHope that helps!",
        f"Output:\n```xml\n{VALID_SEMANTIC_SVG}\n```\nDone.",
        f"```\n{VALID_SEMANTIC_SVG}\n```",
        f"Prose before <svg> mention.\n\n{VALID_SEMANTIC_SVG}\n\nProse after.",
    ],
)
def test_extract_svg_markdown_and_prose(fence: str) -> None:
    extracted = extract_svg(fence)
    assert extracted is not None
    assert extracted.startswith("<svg")
    assert extracted.endswith("</svg>")
    parsed = parse_and_validate_svg(fence)
    assert parsed.is_valid is True
    assert parsed.primitive_count == 6


def test_extract_svg_missing_or_incomplete() -> None:
    assert extract_svg("") is None
    assert extract_svg("No svg here") is None
    assert extract_svg("<svg viewBox='0 0 512 512'><rect width='10' height='10'/>") is None


def test_invalid_xml_rejected() -> None:
    bad_xml = '<svg xmlns="http://www.w3.org/2000/svg"><rect width="10" height="10"></svg>'
    parsed = parse_and_validate_svg(bad_xml)
    assert parsed.is_valid is False
    assert parsed.error is not None and "Invalid XML" in parsed.error


def test_xxe_entities_not_resolved() -> None:
    xxe = (
        '<!DOCTYPE svg [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">'
        '<rect width="100" height="100" fill="red"/>'
        "</svg>"
    )
    parsed = parse_and_validate_svg(xxe)
    if parsed.is_valid:
        assert "root:" not in (parsed.sanitized_svg or "")


@pytest.mark.parametrize(
    "forbidden_snippet",
    [
        '<script>alert(1)</script>',
        '<image href="foo.png" width="10" height="10"/>',
        '<foreignObject width="10" height="10"></foreignObject>',
        '<filter id="f"><feGaussianBlur stdDeviation="5"/></filter>',
        '<use href="#a"/>',
        '<style>rect { fill: red; }</style>',
        '<iframe src="x"/>',
    ],
)
def test_forbidden_tags_rejected(forbidden_snippet: str) -> None:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">'
        f'<rect width="100" height="100" fill="red"/>{forbidden_snippet}</svg>'
    )
    parsed = parse_and_validate_svg(svg)
    assert parsed.is_valid is False
    assert parsed.error is not None


@pytest.mark.parametrize(
    "unsafe_attr",
    [
        'href="https://example.com/x.svg"',
        'href="http://example.com/x.svg"',
        'href="data:image/png;base64,AAAA"',
        'href="javascript:alert(1)"',
        'style="fill: url(https://evil.com/g)"',
        'onload="alert(1)"',
    ],
)
def test_external_and_unsafe_urls_rejected(unsafe_attr: str) -> None:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">'
        f'<rect width="100" height="100" fill="red" {unsafe_attr}/></svg>'
    )
    parsed = parse_and_validate_svg(svg)
    assert parsed.is_valid is False
    assert parsed.error is not None


def test_primitive_count_limits() -> None:
    zero_prim = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><g id="empty"/></svg>'
    res_zero = parse_and_validate_svg(zero_prim)
    assert res_zero.is_valid is False
    assert res_zero.primitive_count == 0

    rect = '<rect x="1" y="1" width="10" height="10" fill="red"/>'
    head = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">'
    res_220 = parse_and_validate_svg(f"{head}{rect * 220}</svg>")
    assert res_220.is_valid is True
    assert res_220.primitive_count == 220

    res_221 = parse_and_validate_svg(f"{head}{rect * 221}</svg>")
    assert res_221.is_valid is False
    assert res_221.primitive_count == 221


def test_zero_area_primitive_detection() -> None:
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">
      <rect x="0" y="0" width="100" height="100" fill="#123456"/>
      <rect x="0" y="0" width="50" height="50" fill="none" stroke="#000"/>
      <path d="" fill="red"/>
      <rect x="0" y="0" width="0" height="20" fill="red"/>
      <rect x="0" y="0" width="20" height="-1" fill="red"/>
      <circle cx="50" cy="50" r="0" fill="red"/>
      <ellipse cx="50" cy="50" rx="0" ry="20" fill="red"/>
      <ellipse cx="50" cy="50" rx="20" ry="0" fill="red"/>
      <circle cx="100" cy="100" r="40" fill="red" opacity="0.01"/>
      <rect x="10" y="10" width="40" height="40" fill="none"/>
      <line x1="0" y1="0" x2="100" y2="100"/>
      <line x1="0" y1="0" x2="100" y2="100" stroke="#000" stroke-width="2"/>
    </svg>"""
    parsed = parse_and_validate_svg(svg)
    assert parsed.is_valid is True
    assert parsed.primitive_count == 12
    assert parsed.zero_area_primitives == 9


def test_viewbox_normalization() -> None:
    svg_256 = (
        '<svg viewBox="0 0 256 256" width="256" height="256">'
        '<rect x="0" y="0" width="256" height="256" fill="#00ff00"/>'
        "</svg>"
    )
    parsed = parse_and_validate_svg(svg_256)
    assert parsed.is_valid is True
    assert parsed.sanitized_svg is not None

    pytest.importorskip("resvg_py")
    assert render_svg_single is not None
    res = render_svg_single(parsed.sanitized_svg, size=64)
    assert res.ok is True
    assert res.rgb_64 is not None
    assert res.rgb_64[60, 60, 1] > 240
    assert res.rgb_64[60, 60, 0] < 15


def test_render_svg_single_sizes_and_alpha() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("resvg_py")
    assert render_svg_single is not None and RenderResult is not None

    parsed = parse_and_validate_svg(VALID_SEMANTIC_SVG)
    assert parsed.sanitized_svg is not None

    res_512 = render_svg_single(parsed.sanitized_svg, size=512, return_alpha=True)
    assert isinstance(res_512, RenderResult)
    assert res_512.ok is True
    assert res_512.error is None
    assert res_512.rgb_512 is not None and res_512.rgb_512.shape == (512, 512, 3)
    assert res_512.rgb_512.dtype == np.uint8
    assert res_512.rgb_64 is not None and res_512.rgb_64.shape == (64, 64, 3)
    assert res_512.rgb_32 is not None and res_512.rgb_32.shape == (32, 32, 3)
    assert res_512.alpha_64 is not None and res_512.alpha_64.shape == (64, 64)
    assert res_512.alpha_64.dtype == np.float32
    assert 0.0 <= float(res_512.alpha_64.min()) <= float(res_512.alpha_64.max()) <= 1.0
    assert res_512.render_ms > 0.0

    res_64 = render_svg_single(parsed.sanitized_svg, size=64, return_alpha=False)
    assert res_64.ok is True
    assert res_64.rgb_512 is None
    assert res_64.rgb_64 is not None and res_64.rgb_64.shape == (64, 64, 3)
    assert res_64.rgb_32 is not None and res_64.rgb_32.shape == (32, 32, 3)
    assert res_64.alpha_64 is None

    bad = render_svg_single("not an svg", size=64)
    assert bad.ok is False
    assert bad.error is not None


def test_isolated_group_masks() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("resvg_py")
    assert render_group_masks is not None

    parsed = parse_and_validate_svg(VALID_SEMANTIC_SVG)
    iso_svgs = [g["isolated_svg"] for g in parsed.object_groups]
    masks = render_group_masks(iso_svgs, size=64)
    assert len(masks) == 3
    for m in masks:
        assert m.shape == (64, 64)
        assert m.dtype == np.bool_
        assert m.any()

    sun_mask, house_mask, bird_mask = masks
    assert sun_mask[15, 15]
    assert not sun_mask[45, 45]
    assert house_mask[40, 45]
    assert not house_mask[15, 15]
    assert not np.any(sun_mask & house_mask)
    assert bird_mask.sum() > 0


def test_resvg_pool_batch_and_8_svg_latency_benchmark() -> None:
    pytest.importorskip("resvg_py")
    assert ResvgPool is not None

    parsed = parse_and_validate_svg(VALID_SEMANTIC_SVG)
    assert parsed.sanitized_svg is not None

    svgs: list[str] = []
    for k in range(8):
        shapes = "".join(
            f'<circle cx="{40 + (i * 19 + k * 7) % 430}" cy="{50 + (i * 29 + k * 11) % 410}" '
            f'r="{12 + (i % 20)}" fill="#{(k * 31 + i * 17) % 256:02x}6090" opacity="0.85"/>'
            for i in range(25)
        )
        svgs.append(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">'
            f'<g id="g-bg" data-role="background"><rect width="512" height="512" fill="#f8f9fa"/></g>'
            f'<g id="g-objs" data-role="object" data-object-id="objs">{shapes}</g>'
            f"</svg>"
        )

    groups_list = [[g["isolated_svg"] for g in parse_and_validate_svg(s).object_groups] for s in svgs]

    with ResvgPool() as pool:
        _ = pool.render_batch(svgs, size=64)

        timings_ms: list[float] = []
        results: list[RenderResult] = []
        for _ in range(5):
            t0 = time.perf_counter()
            results = pool.render_batch(svgs, size=64)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)

        mean_ms = sum(timings_ms) / len(timings_ms)
        assert len(results) == 8
        assert all(r.ok and r.rgb_64 is not None and r.rgb_32 is not None for r in results)
        assert mean_ms < 100.0, f"8-SVG render took {mean_ms:.2f} ms (expected < 100 ms)"

        mask_batches = pool.render_group_masks_batch(groups_list, size=64)
        assert len(mask_batches) == 8
        assert all(len(m_list) == 1 and m_list[0].shape == (64, 64) for m_list in mask_batches)


@pytest.mark.parametrize(
    "raw, think",
    [
        (VALID_SEMANTIC_SVG, None),
        (f"```svg\n{VALID_SEMANTIC_SVG}\n```", None),
        (f"<think>\n  plan  \n</think>\n{VALID_SEMANTIC_SVG}", "plan"),
        (f"<THINK>plan</Think>\n```svg\n{VALID_SEMANTIC_SVG}\n```", "plan"),
        (f"<think>first</think><think>second</think>{VALID_SEMANTIC_SVG}", "first"),
        (f"plan\n</think>\n{VALID_SEMANTIC_SVG}", "plan"),
        (f'<think><svg><rect width="1" height="1"/></svg></think>{VALID_SEMANTIC_SVG}', '<svg><rect width="1" height="1"/></svg>'),
        (f"{VALID_SEMANTIC_SVG}\n</think>", None),
    ],
)
def test_extract_think_and_svg(raw: str, think: str | None) -> None:
    got_think, got_svg = extract_think_and_svg(raw)
    assert got_think == think
    assert got_svg == VALID_SEMANTIC_SVG
    assert parse_and_validate_svg(raw).primitive_count == 6


def test_extract_think_and_svg_without_svg() -> None:
    assert extract_think_and_svg("<think>only a plan</think>") == ("only a plan", None)
    assert extract_think_and_svg("") == (None, None)


def test_stroked_primitive_count() -> None:
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">
      <path d="M0 0 L10 10" fill="none" stroke="#000"/>
      <rect width="10" height="10" stroke="red" stroke-width="2"/>
      <g stroke="blue"><circle cx="5" cy="5" r="3"/></g>
      <rect width="10" height="10"/>
      <rect width="10" height="10" stroke="none"/>
      <rect width="10" height="10" stroke="transparent"/>
      <rect width="10" height="10" stroke="red" stroke-width="0"/>
      <path d="" stroke="red"/>
    </svg>"""
    assert parse_and_validate_svg(svg).stroked_primitive_count == 3


def test_render_128_and_512_views() -> None:
    pytest.importorskip("resvg_py")
    assert render_svg_single is not None

    res_128 = render_svg_single(VALID_SEMANTIC_SVG, size=128)
    assert res_128.ok and res_128.rgb_512 is None
    assert res_128.rgb_128 is not None and res_128.rgb_128.shape == (128, 128, 3)
    assert res_128.rgb_64 is not None and res_128.rgb_64.shape == (64, 64, 3)
    assert res_128.rgb_32 is not None and res_128.rgb_32.shape == (32, 32, 3)

    res_512 = render_svg_single(VALID_SEMANTIC_SVG, size=512)
    assert res_512.rgb_128 is not None and res_512.rgb_128.shape == (128, 128, 3)
    assert render_svg_single(VALID_SEMANTIC_SVG, size=64).rgb_128 is None


def test_8_svg_128px_batch_latency() -> None:
    pytest.importorskip("resvg_py")
    assert ResvgPool is not None

    svgs = [VALID_SEMANTIC_SVG.replace('r="60"', f'r="{40 + k}"') for k in range(8)]
    with ResvgPool() as pool:
        pool.render_batch(svgs, size=128)
        timings_ms: list[float] = []
        for _ in range(5):
            t0 = time.perf_counter()
            results = pool.render_batch(svgs, size=128)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = sum(timings_ms) / len(timings_ms)
    assert all(r.ok and r.rgb_128 is not None for r in results)
    assert mean_ms < 120.0, f"8-SVG 128px render took {mean_ms:.2f} ms (expected < 120 ms)"
