"""Tests for the `sketchdsl` CLI (`compile`, `decompile`, `render`, `stats`)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

from sketchdsl.cli import main

SAMPLE_DSL = """\
bg v #2b2d6e #e8785a #ffd08a
group sun_glow
wash #fff1b8 0.75 330 236 355 196 408 196 418 242 390 278 340 274
group sailboat
wash #f6efe4 0.85 214 112 214 300 112 300
pencil #2b141e 3.0 0.9 220 104 220 318
"""


def test_cli_compile_file_and_stdin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    dsl_path = tmp_path / "scene.dsl"
    svg_path = tmp_path / "scene.svg"
    dsl_path.write_text(SAMPLE_DSL, encoding="utf-8")

    rc = main(["compile", str(dsl_path), "-o", str(svg_path)])
    assert rc == 0
    svg_text = svg_path.read_text(encoding="utf-8")
    assert svg_text.startswith('<svg xmlns="http://www.w3.org/2000/svg"')
    assert "g-sailboat" in svg_text

    # Compile from stdin to stdout
    monkeypatch.setattr(sys, "stdin", io.StringIO(SAMPLE_DSL))
    rc_stdin = main(["compile", "-"])
    assert rc_stdin == 0
    captured = capsys.readouterr()
    assert '<svg xmlns="http://www.w3.org/2000/svg"' in captured.out


def test_cli_decompile_and_stats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    dsl_path = tmp_path / "scene.dsl"
    svg_path = tmp_path / "scene.svg"
    out_dsl_path = tmp_path / "out.dsl"
    dsl_path.write_text(SAMPLE_DSL, encoding="utf-8")

    assert main(["compile", str(dsl_path), "-o", str(svg_path)]) == 0
    rc = main(["decompile", str(svg_path), "-o", str(out_dsl_path), "--max-primitives", "60", "--rdp-epsilon", "1.6"])
    assert rc == 0
    decompiled = out_dsl_path.read_text(encoding="utf-8")
    assert "bg " in decompiled
    assert "group sailboat" in decompiled

    # Decompile from stdin
    monkeypatch.setattr(sys, "stdin", io.StringIO(svg_path.read_text(encoding="utf-8")))
    assert main(["decompile", "-"]) == 0
    out_stdout = capsys.readouterr().out
    assert "group sailboat" in out_stdout

    # Stats subcommand
    rc_stats = main(["stats", str(svg_path)])
    assert rc_stats == 0
    stats_out = capsys.readouterr().out
    assert "XML chars:" in stats_out
    assert "DSL chars:" in stats_out
    assert "Compression ratio:" in stats_out
    assert "Primitives:" in stats_out
    assert "Bad lines:" in stats_out
    assert "Repaired lines:" in stats_out


def test_cli_render_dsl_and_svg(tmp_path: Path) -> None:
    pytest.importorskip("resvg_py")
    from PIL import Image

    dsl_path = tmp_path / "scene.dsl"
    svg_path = tmp_path / "scene.svg"
    png_from_dsl = tmp_path / "from_dsl.png"
    png_from_svg = tmp_path / "from_svg.png"

    dsl_path.write_text(SAMPLE_DSL, encoding="utf-8")
    assert main(["compile", str(dsl_path), "-o", str(svg_path)]) == 0

    assert main(["render", str(dsl_path), "-o", str(png_from_dsl), "--size", "256"]) == 0
    assert png_from_dsl.is_file()
    with Image.open(png_from_dsl) as im:
        assert im.size == (256, 256)

    assert main(["render", str(svg_path), "-o", str(png_from_svg), "--size", "128"]) == 0
    assert png_from_svg.is_file()
    with Image.open(png_from_svg) as im:
        assert im.size == (128, 128)


def test_cli_error_handling(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad_dsl = tmp_path / "bad.dsl"
    bad_dsl.write_text("not_a_cmd #000 1 2 3\n", encoding="utf-8")
    assert main(["compile", str(bad_dsl)]) == 1
    assert "error:" in capsys.readouterr().err

    assert main(["compile", str(tmp_path / "missing.dsl")]) == 1
    assert "error:" in capsys.readouterr().err
