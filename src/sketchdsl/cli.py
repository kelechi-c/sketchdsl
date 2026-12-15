"""Command-line interface for `sketchdsl`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from sketchdsl import (
    SVGToDSLConfig,
    __version__,
    compile_dsl_to_svg,
    extract_svg,
    extract_think_and_sketch,
    render_svg_to_png,
    svg_to_dsl,
)


def _read_input(path_arg: str) -> str:
    if path_arg == "-":
        return sys.stdin.read()
    path = Path(path_arg)
    return path.read_text(encoding="utf-8")


def _write_output(text: str, out_arg: str | None) -> None:
    if out_arg is None or out_arg == "-":
        sys.stdout.write(text)
        if not text.endswith("\n"):
            sys.stdout.write("\n")
        return
    out = Path(out_arg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text if text.endswith("\n") else f"{text}\n", encoding="utf-8")


def _cmd_compile(args: argparse.Namespace) -> int:
    raw = _read_input(args.input)
    _, extracted = extract_think_and_sketch(raw)
    dsl_text = extracted if extracted is not None else raw
    res = compile_dsl_to_svg(dsl_text)
    if not res.ok or res.svg is None:
        print(f"error: {res.error or 'DSL compilation failed'}", file=sys.stderr)
        return 1
    _write_output(res.svg, args.output)
    return 0


def _cmd_decompile(args: argparse.Namespace) -> int:
    raw = _read_input(args.input)
    svg_text = extract_svg(raw) or raw
    cfg = SVGToDSLConfig(
        max_primitives=args.max_primitives,
        rdp_epsilon=args.rdp_epsilon,
    )
    res = svg_to_dsl(svg_text, cfg)
    if not res.ok:
        print(f"error: {res.error or 'SVG decompilation failed'}", file=sys.stderr)
        return 1
    _write_output(res.dsl, args.output)
    return 0


def _resolve_svg_for_render(input_arg: str, raw: str) -> tuple[str | None, str | None]:
    """Return `(svg_str, error)` from either an SVG file/string or a DSL file/string."""
    if input_arg != "-" and input_arg.lower().endswith(".svg"):
        return extract_svg(raw) or raw, None

    _, sketch_body = extract_think_and_sketch(raw)
    if sketch_body is not None:
        compiled = compile_dsl_to_svg(sketch_body)
        return compiled.svg, compiled.error

    svg_candidate = extract_svg(raw)
    if svg_candidate is not None and raw.lstrip().startswith("<"):
        return svg_candidate, None

    compiled = compile_dsl_to_svg(raw)
    return compiled.svg, compiled.error


def _cmd_render(args: argparse.Namespace) -> int:
    if render_svg_to_png is None:
        print(
            "error: rendering requires optional dependencies: pip install 'sketchdsl[render]'",
            file=sys.stderr,
        )
        return 1
    raw = _read_input(args.input)
    svg_str, err = _resolve_svg_for_render(args.input, raw)
    if svg_str is None:
        print(f"error: {err or 'failed to prepare SVG for rendering'}", file=sys.stderr)
        return 1
    try:
        render_svg_to_png(svg_str, args.output, size=args.size)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    raw = _read_input(args.input)
    svg_text = extract_svg(raw) or raw
    res = svg_to_dsl(svg_text)
    if not res.ok:
        print(f"error: {res.error or 'SVG analysis failed'}", file=sys.stderr)
        return 1
    xml_chars = len(svg_text)
    dsl_chars = len(res.dsl)
    ratio = (xml_chars / dsl_chars) if dsl_chars > 0 else 0.0
    print(f"XML chars:         {xml_chars}")
    print(f"DSL chars:         {dsl_chars}")
    print(f"Compression ratio: {ratio:.2f}x")
    print(f"Primitives:        {res.primitive_count}")
    print(f"Groups:            {res.group_count}")
    print(f"Dropped:           {res.dropped_primitives}")
    print(f"Bad lines:         {res.bad_lines}")
    print(f"Repaired lines:    {res.repaired_lines}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sketchdsl",
        description="Compact, deterministic bidirectional DSL <-> SVG compiler & simplifier.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_compile = sub.add_parser("compile", help="Compile Sketch DSL to normalized 512x512 SVG.")
    p_compile.add_argument("input", metavar="in.dsl|-", help="Input DSL file path or '-' for stdin.")
    p_compile.add_argument("-o", "--output", metavar="out.svg", help="Output SVG file path (default: stdout).")
    p_compile.set_defaults(func=_cmd_compile)

    p_decompile = sub.add_parser("decompile", help="Simplify & decompile SVG XML into compact Sketch DSL.")
    p_decompile.add_argument("input", metavar="in.svg|-", help="Input SVG file path or '-' for stdin.")
    p_decompile.add_argument("-o", "--output", metavar="out.dsl", help="Output DSL file path (default: stdout).")
    p_decompile.add_argument(
        "--max-primitives",
        type=int,
        default=120,
        help="Maximum primitives to keep (default: 120).",
    )
    p_decompile.add_argument(
        "--rdp-epsilon",
        type=float,
        default=1.6,
        help="Ramer-Douglas-Peucker simplification tolerance (default: 1.6).",
    )
    p_decompile.set_defaults(func=_cmd_decompile)

    p_render = sub.add_parser("render", help="Render a .dsl or .svg file to PNG using resvg.")
    p_render.add_argument("input", metavar="in.dsl|in.svg", help="Input DSL/SVG file path or '-' for stdin.")
    p_render.add_argument("-o", "--output", required=True, metavar="out.png", help="Output PNG file path.")
    p_render.add_argument("--size", type=int, default=512, help="Square output size in pixels (default: 512).")
    p_render.set_defaults(func=_cmd_render)

    p_stats = sub.add_parser("stats", help="Print XML vs DSL compression and primitive statistics for an SVG.")
    p_stats.add_argument("input", metavar="in.svg", help="Input SVG file path or '-' for stdin.")
    p_stats.set_defaults(func=_cmd_stats)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except FileNotFoundError as exc:
        print(f"error: file not found: {exc.filename}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
