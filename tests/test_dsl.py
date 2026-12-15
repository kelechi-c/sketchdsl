"""Unit tests for the Sketch DSL compiler."""

from __future__ import annotations

import pathlib as pl
import re

import pytest
from lxml import etree

from sketchdsl import (
    MAX_DSL_PRIMITIVES,
    MAX_POINTS_PER_CMD,
    MAX_UNREADABLE_LINES,
    compile_dsl_to_svg,
    extract_blueprint,
    extract_think_and_sketch,
    parse_and_validate_svg,
    render_group_masks,
    render_svg_single,
)

SVG = "{http://www.w3.org/2000/svg}"

SCENE = """
# a harbour at dusk
bg v #1a2a5c #f2a65a #ffd9a0
group sun
ellipse #fff1b8 380 120 60 60 0.95
group horizon_hills
curve #3d3566 0 320 90 250 200 300 330 240 512 300 512 340 0 340
group sea
grad #c4625a #1b2a52 v
rect grad 0 330 512 182
stroke #ffd9a0 4 320 350 380 356 460 348 op=0.8
group sailboat
poly #f6efe4 214 140 214 330 110 330
grad #e9c9b0 #b98a70 h
poly grad 226 180 310 330 226 330
curve #3a1f2b 96 346 160 384 268 382 330 342 240 352
stroke #3a1f2b 5 220 130 220 350
"""

SAILBOAT_EXAMPLE = """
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
""".strip()


def _rich_scene(n_shapes: int) -> str:
    """A named 6-group sketch with mixed commands and `n_shapes` shapes."""
    names = ["horse_head", "palm_trees", "horizon_hills", "vodka_bottle", "reclining_figure", "far_shore"]
    lines = ["bg v #2b2d6e #e8785a #ffd08a"]
    for i in range(n_shapes - 1):
        if i % ((n_shapes - 1) // len(names) + 1) == 0:
            lines.append(f"group {names[i // ((n_shapes - 1) // len(names) + 1)]}")
        x, y = 12 + (i * 37) % 440, 24 + (i * 53) % 430
        kind = i % 6
        if kind == 0:
            lines.append(f"ellipse #c44536 {x} {y} 22 14")
        elif kind == 1:
            lines.append(f"rect #2d3a4b {x} {y} 40 28 0.8")
        elif kind == 2:
            lines.append(f"poly #772e25 {x} {y} {x + 40} {y + 6} {x + 22} {y + 44}")
        elif kind == 3:
            lines.append(f"curve #1f5c3a {x} {y} {x + 30} {y - 12} {x + 52} {y + 18} {x + 26} {y + 40} {x} {y + 28}")
        else:
            lines.append(f"stroke #3a1f2b 3 {x} {y} {x + 18} {y + 12} {x + 34} {y + 8} {x + 50} {y + 26}")
    return "\n".join(lines)


def test_compiles_clean_semantic_svg() -> None:
    res = compile_dsl_to_svg(SCENE)
    assert res.ok and res.svg and res.error is None
    assert (res.primitive_count, res.group_count, res.stroked_count) == (9, 4, 2)
    assert (res.repaired_lines, res.bad_lines) == (0, 0)

    parsed = parse_and_validate_svg(res.svg, max_primitives=MAX_DSL_PRIMITIVES)
    assert parsed.is_valid and parsed.error is None
    assert parsed.primitive_count == 9
    assert parsed.zero_area_primitives == 0
    assert parsed.stroked_primitive_count == 2
    assert parsed.has_background_group
    assert parsed.gradient_count == 3
    assert [g["object_id"] for g in parsed.object_groups] == ["sun", "horizon_hills", "sea", "sailboat"]

    root = etree.fromstring(res.svg)
    assert root.get("viewBox") == "0 0 512 512"
    ids = [g.get("id") for g in root.findall(f"{SVG}g")]
    assert ids == ["g-bg", "g-sun", "g-horizon_hills", "g-sea", "g-sailboat"]
    assert [e.get("id") for e in root.find(f"{SVG}defs")] == ["bg-grad", "grad-1", "grad-2"]


def test_compiled_svg_renders() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("resvg_py")
    assert render_svg_single is not None and render_group_masks is not None

    res = compile_dsl_to_svg(SCENE)
    render = render_svg_single(res.svg, size=512)
    assert render.ok
    img = render.rgb_512.astype(int)
    assert np.abs(img[120, 380] - (255, 241, 184)).max() < 30  # sun
    assert img[20, 20, 2] > img[20, 20, 0]  # blue sky at the top
    masks = render_group_masks(
        [g["isolated_svg"] for g in parse_and_validate_svg(res.svg).object_groups], size=64
    )
    assert all(m.sum() > 16 for m in masks)


def test_grad_applies_to_next_filled_shape_only() -> None:
    res = compile_dsl_to_svg(
        "grad #ff0000 #0000ff h\n"
        "stroke #111111 2 0 0 50 50\n"  # strokes do not consume it
        "rect #00ff00 0 0 100 100\n"  # gradient wins over the hex
        "rect #00ff00 200 0 100 100\n"
    )
    assert res.ok and res.repaired_lines == 0
    root = etree.fromstring(res.svg)
    assert [r.get("fill") for r in root.iter(f"{SVG}rect")] == ["url(#grad-1)", "#00ff00"]
    grad = root.find(f"{SVG}defs/{SVG}linearGradient")
    assert (grad.get("x2"), grad.get("y2")) == ("1", "0")


def test_background_routing_and_repeated_groups() -> None:
    res = compile_dsl_to_svg(
        "rect #101010 0 0 512 512\n"
        "group sky\n"
        "ellipse #ffffff 100 100 20 20\n"
        "group background\n"
        "rect #202020 0 400 512 112\n"
        "group sky\n"
        "ellipse #eeeeee 300 100 20 20\n"
        "group empty_one\n"
    )
    assert res.ok and res.group_count == 2
    root = etree.fromstring(res.svg)
    groups = root.findall(f"{SVG}g")
    assert [g.get("id") for g in groups] == ["g-bg", "g-sky", "g-sky-2"]
    assert len(groups[0]) == 2


def test_solid_background_and_comments() -> None:
    res = compile_dsl_to_svg(
        "# full-line comment\n\nbg solid #123456 # inline comment, with a comma\nrect #abcdef 10 10 50 50 #trailing\n"
    )
    assert res.ok and (res.primitive_count, res.repaired_lines, res.bad_lines) == (2, 0, 0)
    assert 'fill="#123456"' in res.svg and 'fill="#abcdef"' in res.svg


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("rect #f00 10 10 50 50", 'fill="#ff0000"'),
        ("rect 00ff00 10 10 50 50", 'fill="#00ff00"'),
        ("rect #00ff00ff 10 10 50 50", 'fill="#00ff00"'),
        ("rect #000000 -20 10 100 50", 'x="0" y="10" width="80"'),
        ("rect #000000 500 10 100 50", 'x="500" y="10" width="12"'),
        ("ellipse #000000 900 10 20 20", 'cx="512"'),
        ("rect #000000 10 10 50 50 3", 'opacity="1"'),
        ("rect #000000 10 10 50 50 op=0", 'opacity="0.05"'),
        ("stroke #000000 99 0 0 100 100", 'stroke-width="40"'),
        ("stroke #000000 0 0 0 100 100", 'stroke-width="0.5"'),
        ("poly #000000 10,10 90,10 50,90", "M10 10L90 10L50 90Z"),
        ("poly #000000 10 10 90 10 50 90 0.5", 'opacity="0.5"'),
        ("poly #000000 10 10 90 10 50 90 70", "M10 10L90 10L50 90Z"),
        ("polygon #000000 10 10 90 10 50 90", "M10 10L90 10L50 90Z"),
        ("circle #000000 50 50 20", 'rx="20" ry="20"'),
        ("rect grad 10 10 50 50", 'fill="#808080"'),
        ("group Palm Trees\nrect #000000 1 1 9 9", 'id="g-palm_trees"'),
    ],
)
def test_auto_repair(line: str, expected: str) -> None:
    res = compile_dsl_to_svg(line)
    assert res.ok, res.error
    assert expected in res.svg
    assert res.repaired_lines == 1 and res.bad_lines == 0
    assert parse_and_validate_svg(res.svg).zero_area_primitives == 0


@pytest.mark.parametrize(
    "line",
    [
        "triangle #000000 1 2 3",
        "rect red 10 10 50 50",
        "rect #000000 10 10 0 50",
        "rect #000000 10 10 50",
        "rect #000000 nan 10 50 50",
        "ellipse #000000 10 10 0 5",
        "poly #000000 10 10 90",
        "poly #000000 10 10 10 10 10 10",
        "stroke #000000 2 10 10 10 10",
        '<rect x="0" y="0" width="10" height="10"/>',
    ],
)
def test_unreadable_lines_are_skipped_and_limited(line: str) -> None:
    good = "rect #000000 0 0 40 40\n"
    res = compile_dsl_to_svg(good + "\n".join([line] * MAX_UNREADABLE_LINES))
    assert res.ok and res.primitive_count == 1 and res.bad_lines == MAX_UNREADABLE_LINES

    res = compile_dsl_to_svg(good + "\n".join([line] * (MAX_UNREADABLE_LINES + 1)))
    assert not res.ok and res.svg is None
    assert "unreadable" in res.error


def test_rejects_empty_and_primitive_spam() -> None:
    for text in ("", "group sun\n# nothing", "grad #000000 #ffffff"):
        res = compile_dsl_to_svg(text)
        assert not res.ok and res.primitive_count == 0

    spam = "\n".join(f"rect #000000 {i} 1 9 9" for i in range(MAX_DSL_PRIMITIVES))
    assert compile_dsl_to_svg(spam).ok
    over = compile_dsl_to_svg(spam + "\nrect #000000 1 100 9 9")
    assert not over.ok and over.primitive_count == MAX_DSL_PRIMITIVES + 1
    three = "rect #000 1 1 9 9\nrect #000 2 1 9 9\nrect #000 3 1 9 9"
    assert not compile_dsl_to_svg(three, max_primitives=2).ok


def test_four_number_poly_is_read_as_rect() -> None:
    for line in ("poly #000000 10 20 30 40", "poly #000000 10,20,30,40 op=0.5"):
        res = compile_dsl_to_svg(line)
        assert res.ok and res.repaired_lines == 1 and res.bad_lines == 0
        assert '<rect x="10" y="20" width="30" height="40"' in res.svg


def test_consecutive_identical_primitives_are_dropped() -> None:
    line = "rect #000000 1 1 9 9\n"
    res = compile_dsl_to_svg(line + "\n# note\n" + line * 300)
    assert res.ok and res.primitive_count == 1
    assert (res.duplicate_lines, res.bad_lines) == (300, 0)
    # Only consecutive repeats: a new group or another shape in between keeps both
    res = compile_dsl_to_svg(f"group a\n{line}group b\n{line}rect #000000 2 2 9 9\n{line}")
    assert res.primitive_count == 4 and res.duplicate_lines == 0


def test_closed_tag_tracks_the_drawing_not_the_plan() -> None:
    body = "rect #000000 1 1 9 9\n"
    closed = (
        f"<think>p</think><sketch>\n{body}</sketch>",
        f"p</think>\n<sketch>\n{body}</sketch>",
        f"<sketch>\n{body}</sketch>",
    )
    cut = (
        f"<think>p</think><sketch>\n{body}rect #0000",
        f"<think>ends with </sketch></think><sketch>\n{body}",
        f"p</think>\n```sketch\n{body}```",
    )
    for raw in closed:
        assert extract_blueprint(raw).dsl.closed_tag, raw
    for raw in cut:
        assert not extract_blueprint(raw).dsl.closed_tag, raw


def test_model_text_cannot_inject_markup() -> None:
    res = compile_dsl_to_svg(
        'group "><script>alert(1)</script>\n'
        "rect #000000 1 1 9 9\n"
        'rect #000000" 1 1 9 9\n'
        "rect url(http://x.test/a) 1 1 9 9\n"
    )
    assert res.ok and res.bad_lines == 2
    assert "<script" not in res.svg and "http://x.test" not in res.svg
    assert parse_and_validate_svg(res.svg).is_valid


def test_extract_think_and_sketch_variants() -> None:
    body = "rect #000000 1 1 9 9"
    for raw in (
        f"<think>plan</think>\n<sketch>\n{body}\n</sketch>",
        f"plan</think>\n<sketch>{body}</sketch>",  # template opened the think block
        f"<think>plan</think>\n```sketch\n{body}\n```",
        f"<think>plan\n<sketch>\n{body}\n</sketch>",  # think never closed
        f"<think>plan</think><sketch>\n```\n{body}\n```\n</sketch>",
    ):
        think, sketch = extract_think_and_sketch(raw)
        assert think == "plan", raw
        assert compile_dsl_to_svg(sketch).primitive_count == 1, raw

    assert extract_think_and_sketch(f"<sketch>{body}</sketch>") == (None, body)
    assert extract_think_and_sketch(f"<sketch>{body}</sketch></think>") == (None, body)
    assert extract_think_and_sketch("<think>mentions <sketch> tags</think> no block") == (
        "mentions <sketch> tags",
        None,
    )
    assert extract_think_and_sketch("no tags here") == (None, None)
    assert extract_think_and_sketch(None) == (None, None)


def test_truncated_sketch_drops_the_partial_line() -> None:
    _, sketch = extract_think_and_sketch("<sketch>\nrect #000000 1 1 9 9\nrect #000000 1 1 40 4")
    assert sketch == "rect #000000 1 1 9 9"
    assert extract_think_and_sketch("<sketch>\nrect #0000")[1] is None


def test_extract_blueprint_prefers_dsl_and_keeps_raw_svg() -> None:
    dsl = extract_blueprint("<think>p</think><sketch>rect #000000 1 1 9 9</sketch>")
    assert dsl.think == "p" and dsl.svg and dsl.dsl.ok

    raw = '<svg xmlns="http://www.w3.org/2000/svg"><rect width="9" height="9"/></svg>'
    svg = extract_blueprint(f"<think>p</think>{raw}")
    assert svg.svg == raw and svg.dsl is None

    assert extract_blueprint("nothing").svg is None
    limited = extract_blueprint("<sketch>rect #000000 1 1 9 9</sketch>", max_chars=5)
    assert limited.svg is None and limited.error.startswith("exceeds_max_chars")


def test_sailboat_example_compiles_without_repairs() -> None:
    assert 10 <= len(SAILBOAT_EXAMPLE.splitlines()) <= 16
    res = compile_dsl_to_svg(SAILBOAT_EXAMPLE)
    assert res.ok, res.error
    assert (res.repaired_lines, res.bad_lines) == (0, 0)
    assert res.group_count == 3
    used = {line.split()[0] for line in SAILBOAT_EXAMPLE.splitlines()}
    assert used == {"bg", "group", "grad", "wash", "pencil", "hatch"}
    assert not re.search(r"g-obj|obj-\d", SAILBOAT_EXAMPLE)


def _token_counter():
    """Qwen3.5 tokenizer from the local HF cache, or None (tests never download)."""
    try:
        from huggingface_hub import try_to_load_from_cache
        from tokenizers import Tokenizer
    except ImportError:
        return None

    path = try_to_load_from_cache("Qwen/Qwen3.5-4B", "tokenizer.json")
    if not isinstance(path, str) or not pl.Path(path).is_file():
        return None
    tok = Tokenizer.from_file(path)
    return lambda text: len(tok.encode(text).ids)


@pytest.mark.parametrize("n_shapes", [80, 130, 180])
def test_dsl_is_more_compact_than_xml(n_shapes: int) -> None:
    dsl = _rich_scene(n_shapes)
    res = compile_dsl_to_svg(dsl)
    assert res.ok and res.primitive_count == n_shapes and res.bad_lines == 0
    xml = res.svg.replace("><", ">\n<")  # the line-per-element layout a model writes

    assert len(xml) > 2.5 * len(dsl)  # bytes, no tokenizer needed
    count = _token_counter()
    if count is None:
        return
    dsl_tokens, xml_tokens = count(dsl), count(xml)
    assert xml_tokens > 1.8 * dsl_tokens
    assert dsl_tokens < 40 * n_shapes


def test_sketchbook_4tool_commands_compile_and_render() -> None:
    dsl = """
    bg v #1b2d38 #283f4d
    group teapot
    wash #d98c5f 0.82 180 220 260 190 340 225 330 320 250 345 175 315
    hatch #4a2012 -45 6 0.60 255 210 335 225 328 318 260 336
    hatch #2b1008 45 8 0.40 270 230 330 245 320 315 270 325
    pencil #1a0c08 2.4 0.90 180 220 260 190 340 225 330 320 250 345 175 315
    pencil #f5d2b5 1.8 0.70 200 230 235 212 265 216
    """
    res = compile_dsl_to_svg(dsl)
    assert res.ok and res.svg and res.error is None
    assert res.primitive_count == 6
    assert res.stroked_count == 4  # 2 hatches + 2 pencils
    assert res.bad_lines == 0 and res.repaired_lines == 0

    parsed = parse_and_validate_svg(res.svg, max_primitives=MAX_DSL_PRIMITIVES)
    assert parsed.is_valid and parsed.stroked_primitive_count == 4

    np = pytest.importorskip("numpy")
    pytest.importorskip("resvg_py")
    assert render_svg_single is not None
    ren = render_svg_single(res.svg, size=128)
    assert ren.ok and ren.rgb_128 is not None
    assert float(np.std(ren.rgb_128.astype(np.float32))) > 5.0


def test_sketchbook_commands_auto_repair_omitted_opacity() -> None:
    dsl = """
    bg solid #f5efe2
    group vase
    wash #4c7a96 180 180 260 170 270 320 175 315
    pencil #1a2430 2.5 180 180 260 170 270 320
    hatch #1a2430 30 7 210 190 265 190 265 310 215 310
    """
    res = compile_dsl_to_svg(dsl)
    assert res.ok and res.bad_lines == 0
    assert res.primitive_count == 4
    assert res.repaired_lines == 3


def test_runaway_point_list_is_rejected_as_bad_line() -> None:
    ok_coords = " ".join(f"{10 + i * 10} {20 + i * 5}" for i in range(MAX_POINTS_PER_CMD))
    bad_coords = " ".join(f"{10 + i * 5} {20 + i * 3}" for i in range(MAX_POINTS_PER_CMD + 1))
    dsl = f"""
    bg solid #f5efe2
    group subject
    pencil #1a2430 2.0 0.8 {ok_coords}
    pencil #1a2430 2.0 0.8 {bad_coords}
    """
    res = compile_dsl_to_svg(dsl)
    assert res.ok
    assert res.primitive_count == 2  # bg + valid pencil; runaway line skipped
    assert res.bad_lines == 1

    # > MAX_UNREADABLE_LINES runaway lines fail the whole sketch
    spam = "\n".join(
        f"wash #cc3311 0.5 {bad_coords}" for _ in range(4)
    )
    res_fail = compile_dsl_to_svg(f"bg solid #ffffff\n{spam}")
    assert not res_fail.ok
    assert res_fail.bad_lines == 4
