"""In-memory resvg rasterizer and multiprocessing pool for fast SVG rendering."""

from __future__ import annotations

import io
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import resvg_py
from PIL import Image


@dataclass
class RenderResult:
    """Output of rasterizing an SVG blueprint in memory."""

    ok: bool
    error: str | None = None
    rgb_512: np.ndarray | None = None
    rgb_64: np.ndarray | None = None
    rgb_32: np.ndarray | None = None
    alpha_64: np.ndarray | None = None
    render_ms: float = 0.0
    rgb_128: np.ndarray | None = None
    rgb_224: np.ndarray | None = None  # only for size == 224 (SigLIP2 input)


def render_svg_single(
    svg_str: str,
    size: int = 512,
    return_alpha: bool = False,
) -> RenderResult:
    """Rasterize a single SVG string in memory via `resvg_py`.

    - When `size == 512`: renders at 512x512, composites over white, and downsamples
      to `rgb_128` (128x128), `rgb_64` (64x64) and `rgb_32` (32x32).
    - When `size == 128`: renders directly at 128x128 (`rgb_512=None`) and downsamples
      to `rgb_64` and `rgb_32` for edge-aware RL reward evaluation.
    - When `size == 64`: renders directly at 64x64 (`rgb_512=None`) and downsamples
      to `rgb_32` (32x32) for fast RL reward evaluation.
    """
    t0 = time.perf_counter()
    if not isinstance(svg_str, str) or not svg_str.strip():
        return RenderResult(
            ok=False,
            error="Empty SVG string",
            render_ms=(time.perf_counter() - t0) * 1000.0,
        )
    if size <= 0:
        return RenderResult(
            ok=False,
            error=f"Invalid render size: {size}",
            render_ms=(time.perf_counter() - t0) * 1000.0,
        )

    try:
        if return_alpha:
            png_bytes = resvg_py.svg_to_bytes(
                svg_string=svg_str,
                width=size,
                height=size,
                skip_system_fonts=True,
            )
            im_rgba = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
            white_bg = Image.new("RGBA", im_rgba.size, (255, 255, 255, 255))
            im_rgb = Image.alpha_composite(white_bg, im_rgba).convert("RGB")
            im_alpha = im_rgba.getchannel("A")
            if size != 64:
                resample_a = (
                    Image.Resampling.BOX if size > 64 else Image.Resampling.BILINEAR
                )
                im_alpha = im_alpha.resize((64, 64), resample_a)
            alpha_64 = np.asarray(im_alpha, dtype=np.float32) / 255.0
        else:
            png_bytes = resvg_py.svg_to_bytes(
                svg_string=svg_str,
                width=size,
                height=size,
                background="#ffffff",
                skip_system_fonts=True,
            )
            im_rgb = Image.open(io.BytesIO(png_bytes)).convert("RGB")
            alpha_64 = None

        rgb_128 = None
        if size in (128, 512):
            im_128 = (
                im_rgb if size == 128 else im_rgb.resize((128, 128), Image.Resampling.BOX)
            )
            rgb_128 = np.asarray(im_128, dtype=np.uint8)

        rgb_224 = np.asarray(im_rgb, dtype=np.uint8) if size == 224 else None

        if size == 512:
            rgb_512 = np.asarray(im_rgb, dtype=np.uint8)
            im_64 = im_rgb.resize((64, 64), Image.Resampling.BOX)
            rgb_64 = np.asarray(im_64, dtype=np.uint8)
            rgb_32 = np.asarray(
                im_64.resize((32, 32), Image.Resampling.BOX),
                dtype=np.uint8,
            )
        elif size == 64:
            rgb_512 = None
            rgb_64 = np.asarray(im_rgb, dtype=np.uint8)
            rgb_32 = np.asarray(
                im_rgb.resize((32, 32), Image.Resampling.BOX),
                dtype=np.uint8,
            )
        elif size == 32:
            rgb_512 = None
            rgb_64 = None
            rgb_32 = np.asarray(im_rgb, dtype=np.uint8)
        else:
            rgb_512 = None
            resample = Image.Resampling.BOX if size > 64 else Image.Resampling.BILINEAR
            im_64 = im_rgb.resize((64, 64), resample)
            rgb_64 = np.asarray(im_64, dtype=np.uint8)
            rgb_32 = np.asarray(
                im_64.resize((32, 32), Image.Resampling.BOX),
                dtype=np.uint8,
            )

        return RenderResult(
            ok=True,
            error=None,
            rgb_512=rgb_512,
            rgb_64=rgb_64,
            rgb_32=rgb_32,
            rgb_128=rgb_128,
            rgb_224=rgb_224,
            alpha_64=alpha_64,
            render_ms=(time.perf_counter() - t0) * 1000.0,
        )
    except Exception as exc:
        return RenderResult(
            ok=False,
            error=str(exc),
            render_ms=(time.perf_counter() - t0) * 1000.0,
        )


def _render_single_mask(svg_str: str, size: int = 64) -> np.ndarray:
    """Render an isolated SVG to a `(size, size)` boolean foreground mask (alpha > 0.1)."""
    if not isinstance(svg_str, str) or not svg_str.strip() or size <= 0:
        return np.zeros((max(size, 1), max(size, 1)), dtype=np.bool_)
    try:
        png_bytes = resvg_py.svg_to_bytes(
            svg_string=svg_str,
            width=size,
            height=size,
            skip_system_fonts=True,
        )
        im_alpha = Image.open(io.BytesIO(png_bytes)).convert("RGBA").getchannel("A")
        alpha = np.asarray(im_alpha, dtype=np.float32) / 255.0
        return alpha > 0.1
    except Exception:
        return np.zeros((size, size), dtype=np.bool_)


def render_group_masks(isolated_svgs: list[str], size: int = 64) -> list[np.ndarray]:
    """Render a list of isolated object-group SVGs into `(size, size)` bool masks."""
    return [_render_single_mask(svg_str, size=size) for svg_str in isolated_svgs]


def render_svg_to_png(
    svg_str: str,
    output_path: str | os.PathLike[str],
    size: int = 512,
) -> Path:
    """Rasterize an SVG string over a white background and save it as a PNG file."""
    if not isinstance(svg_str, str) or not svg_str.strip():
        raise ValueError("Empty SVG string")
    if size <= 0:
        raise ValueError(f"Invalid render size: {size}")
    png_bytes = resvg_py.svg_to_bytes(
        svg_string=svg_str,
        width=size,
        height=size,
        background="#ffffff",
        skip_system_fonts=True,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    im.save(out, format="PNG")
    return out


def _render_single_task(args: tuple[str, int, bool]) -> RenderResult:
    svg_str, size, return_alpha = args
    return render_svg_single(svg_str, size=size, return_alpha=return_alpha)


def _render_mask_task(args: tuple[str, int]) -> np.ndarray:
    svg_str, size = args
    return _render_single_mask(svg_str, size=size)


def _worker_warmup(_: int) -> bool:
    return True


class ResvgPool:
    """Multiprocessing `resvg_py` pool for parallel batch rasterization.

    Uses `ProcessPoolExecutor` because `resvg_py==0.5.0` holds the Python GIL during
    rendering (~3-4x faster than `ThreadPoolExecutor` on 8-SVG GRPO batches).
    """

    def __init__(self, max_workers: int | None = None) -> None:
        cpu_count = os.cpu_count() or 4
        self.max_workers = max_workers if max_workers is not None else min(8, cpu_count)
        self._executor: ProcessPoolExecutor | None = None

    def _ensure_executor(self) -> ProcessPoolExecutor:
        if self._executor is None:
            methods = mp.get_all_start_methods()
            if "forkserver" in methods:
                ctx = mp.get_context("forkserver")
            elif "spawn" in methods:
                ctx = mp.get_context("spawn")
            else:
                ctx = None
            self._executor = ProcessPoolExecutor(
                max_workers=self.max_workers,
                mp_context=ctx,
            )
            # Pre-warm worker processes so first render_batch does not pay startup cost
            list(self._executor.map(_worker_warmup, range(self.max_workers)))
        return self._executor

    def __enter__(self) -> ResvgPool:
        self._ensure_executor()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def render_batch(
        self,
        svgs: list[str],
        size: int = 64,
        return_alpha: bool = False,
    ) -> list[RenderResult]:
        """Rasterize a batch of SVGs in parallel."""
        if not svgs:
            return []
        if len(svgs) == 1 or self.max_workers <= 1:
            return [
                render_svg_single(s, size=size, return_alpha=return_alpha)
                for s in svgs
            ]
        executor = self._ensure_executor()
        tasks = [(s, size, return_alpha) for s in svgs]
        return list(executor.map(_render_single_task, tasks))

    def render_group_masks_batch(
        self,
        groups_list: list[list[str]],
        size: int = 64,
    ) -> list[list[np.ndarray]]:
        """Rasterize isolated group SVGs across multiple rollouts in one parallel wave."""
        if not groups_list:
            return []

        flat_svgs: list[str] = []
        lengths: list[int] = []
        for group_svgs in groups_list:
            lengths.append(len(group_svgs))
            flat_svgs.extend(group_svgs)

        if not flat_svgs:
            return [[] for _ in groups_list]

        if len(flat_svgs) == 1 or self.max_workers <= 1:
            flat_masks = [_render_single_mask(s, size=size) for s in flat_svgs]
        else:
            executor = self._ensure_executor()
            tasks = [(s, size) for s in flat_svgs]
            flat_masks = list(executor.map(_render_mask_task, tasks))

        out: list[list[np.ndarray]] = []
        offset = 0
        for length in lengths:
            out.append(flat_masks[offset : offset + length])
            offset += length
        return out
