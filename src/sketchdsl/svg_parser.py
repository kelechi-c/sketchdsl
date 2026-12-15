"""Strict XML/SVG parser, validator, sanitizer, and object-group extractor."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any

from lxml import etree

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
XML_NS = "http://www.w3.org/XML/1998/namespace"
ALLOWED_NAMESPACES = {None, SVG_NS, XLINK_NS, XML_NS}

MAX_PRIMITIVES = 220
PRIMITIVE_TAGS = {"path", "rect", "circle", "ellipse", "polygon", "polyline", "line"}
ALLOWED_TAGS = {
    "svg",
    "g",
    "defs",
    "path",
    "rect",
    "circle",
    "ellipse",
    "polygon",
    "polyline",
    "line",
    "linearGradient",
    "radialGradient",
    "stop",
}
FORBIDDEN_TAGS = {
    "script",
    "image",
    "foreignObject",
    "filter",
    "feGaussianBlur",
    "use",
    "iframe",
    "object",
    "embed",
    "style",
}
_FORBIDDEN_TAGS_LOWER = {t.lower() for t in FORBIDDEN_TAGS}

_FENCE_RE = re.compile(
    r"```(?:svg|xml)?\s*(.*?)```",
    re.IGNORECASE | re.DOTALL,
)
_SVG_OPEN_RE = re.compile(r"<svg\b[^>]*>", re.IGNORECASE)
_SVG_TAG_TOKEN_RE = re.compile(r"<(/?)svg\b[^>]*>", re.IGNORECASE)
_UNSAFE_URL_RE = re.compile(
    r"(?:https?://|data:|javascript:|vbscript:|file://)",
    re.IGNORECASE,
)
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_NUMBER_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

_BACKGROUND_NAMES = {"bg", "g-bg", "background", "g-background"}


@dataclass
class ParsedSVG:
    """Result of parsing, validating, and sanitizing an SVG blueprint."""

    is_valid: bool
    error: str | None = None
    sanitized_svg: str | None = None
    primitive_count: int = 0
    gradient_count: int = 0
    object_groups: list[dict[str, Any]] = field(default_factory=list)
    has_background_group: bool = False
    zero_area_primitives: int = 0
    stroked_primitive_count: int = 0


def _extract_balanced_svg(text: str) -> str | None:
    """Extract the first balanced <svg ...>...</svg> substring from text."""
    for open_match in _SVG_OPEN_RE.finditer(text):
        start = open_match.start()
        # Self-closing <svg .../> has no body, treat as invalid/empty unless balanced
        if open_match.group(0).rstrip().endswith("/>"):
            continue
        depth = 0
        for tok in _SVG_TAG_TOKEN_RE.finditer(text, start):
            is_close = tok.group(1) == "/"
            is_self_close = not is_close and tok.group(0).rstrip().endswith("/>")
            if is_close:
                depth -= 1
                if depth == 0:
                    return text[start : tok.end()].strip()
            elif not is_self_close:
                depth += 1
    return None


def extract_svg(text: str) -> str | None:
    """Extract `<svg ...>...</svg>` from raw LLM output or markdown fences."""
    if not isinstance(text, str) or not text.strip():
        return None

    # Prefer markdown code fences (```svg / ```xml / ```) first so prose mentions don't interfere
    for fence_match in _FENCE_RE.finditer(text):
        candidate = _extract_balanced_svg(fence_match.group(1))
        if candidate is not None:
            return candidate

    return _extract_balanced_svg(text)


def extract_think_and_svg(raw_text: str) -> tuple[str | None, str | None]:
    """Split raw LLM output into `(think_text, svg_str)`.

    The first `<think>...</think>` block is returned stripped and is excluded from
    the SVG search. A `</think>` with no opener means the chat template opened the
    block in the prompt, so everything before it is the think text.
    """
    if not isinstance(raw_text, str):
        return None, None
    close = _THINK_CLOSE_RE.search(raw_text)
    if close is None:
        return None, extract_svg(raw_text)

    opened = _THINK_OPEN_RE.search(raw_text, 0, close.start())
    think_start = opened.end() if opened else 0
    before = raw_text[: opened.start()] if opened else ""
    svg_str = extract_svg(before + raw_text[close.end() :])
    if svg_str is None and opened is None:
        # Stray closing tag after the SVG, not a template-opened think block
        return None, extract_svg(raw_text)
    return raw_text[think_start : close.start()].strip(), svg_str


def _local_name(tag: str) -> str:
    if tag.startswith("{"):
        return tag.split("}", 1)[1]
    return tag


def _parse_style_attr(style_val: str | None) -> dict[str, str]:
    if not style_val:
        return {}
    out: dict[str, str] = {}
    for decl in style_val.split(";"):
        if ":" not in decl:
            continue
        k, v = decl.split(":", 1)
        k_clean = k.strip().lower()
        v_clean = v.strip()
        if k_clean:
            out[k_clean] = v_clean
    return out


def _parse_number(val: str | None) -> float | None:
    if val is None:
        return None
    s = val.strip()
    if not s:
        return None
    if s.endswith("px"):
        s = s[:-2].strip()
    elif s.endswith("%"):
        # Percentage on width/height/r/opacity: numeric prefix determines <=0
        s = s[:-1].strip()
    try:
        return float(s)
    except ValueError:
        return None


def _parse_numbers(val: str | None) -> list[float]:
    if not val:
        return []
    return [float(m.group(0)) for m in _NUMBER_RE.finditer(val)]


def _contains_unsafe_url(value: str) -> bool:
    # Strip ASCII control characters / whitespace that can obfuscate schemes like "java\nscript:"
    compact = re.sub(r"[\x00-\x20]+", "", value)
    return bool(_UNSAFE_URL_RE.search(compact))


def _effective_style(el: etree._Element, parent_style: dict[str, str]) -> dict[str, str]:
    style = dict(parent_style)
    for k, v in el.attrib.items():
        lk = _local_name(k).lower()
        if lk in {"fill", "stroke", "stroke-width", "opacity", "fill-opacity", "stroke-opacity", "display", "visibility"}:
            style[lk] = v.strip()
    inline = _parse_style_attr(el.get("style"))
    for k, v in inline.items():
        if k in {"fill", "stroke", "stroke-width", "opacity", "fill-opacity", "stroke-opacity", "display", "visibility"}:
            style[k] = v.strip()
    return style


def _has_visible_stroke(eff_style: dict[str, str]) -> bool:
    stroke_val = eff_style.get("stroke", "none").strip().lower()
    stroke_width = _parse_number(eff_style.get("stroke-width"))
    stroke_opacity = _parse_number(eff_style.get("stroke-opacity"))
    return (
        stroke_val not in {"", "none", "transparent"}
        and (stroke_width is None or stroke_width > 0)
        and (stroke_opacity is None or stroke_opacity > 0.01)
    )


def _is_zero_area_primitive(el: etree._Element, tag: str, eff_style: dict[str, str]) -> bool:
    # Visibility / opacity checks
    if eff_style.get("display", "").lower() == "none":
        return True
    if eff_style.get("visibility", "").lower() in {"hidden", "collapse"}:
        return True
    opacity = _parse_number(eff_style.get("opacity"))
    if opacity is not None and opacity <= 0.01:
        return True

    # Geometry checks
    if tag == "path":
        d = (el.get("d") or "").strip()
        if not d:
            return True
    elif tag == "rect":
        w = _parse_number(el.get("width"))
        h = _parse_number(el.get("height"))
        if w is None or w <= 0 or h is None or h <= 0:
            return True
    elif tag == "circle":
        r = _parse_number(el.get("r"))
        if r is None or r <= 0:
            return True
    elif tag == "ellipse":
        rx = _parse_number(el.get("rx"))
        ry = _parse_number(el.get("ry"))
        if rx is None or rx <= 0 or ry is None or ry <= 0:
            return True
    elif tag in {"polygon", "polyline"}:
        nums = _parse_numbers(el.get("points"))
        min_coords = 6 if tag == "polygon" else 4
        if len(nums) < min_coords:
            return True
    elif tag == "line":
        x1 = _parse_number(el.get("x1")) or 0.0
        y1 = _parse_number(el.get("y1")) or 0.0
        x2 = _parse_number(el.get("x2")) or 0.0
        y2 = _parse_number(el.get("y2")) or 0.0
        if x1 == x2 and y1 == y2:
            return True

    # Paint visibility checks
    fill_val = eff_style.get("fill", "black").strip().lower()
    fill_opacity = _parse_number(eff_style.get("fill-opacity"))
    fill_invisible = fill_val in {"none", "transparent"} or (
        fill_opacity is not None and fill_opacity <= 0.01
    )

    stroke_visible = _has_visible_stroke(eff_style)

    # Lines and polylines with only default fill have no enclosed area if stroke is invisible
    if tag == "line" and not stroke_visible:
        return True
    if fill_invisible and not stroke_visible:
        return True

    return False


def _clone_in_svg_ns(el: etree._Element) -> etree._Element:
    """Deep-copy an element tree ensuring all tags are in the SVG namespace."""
    local = _local_name(el.tag)
    ns_tag = f"{{{SVG_NS}}}{local}"
    cloned = etree.Element(ns_tag)
    for k, v in el.attrib.items():
        # Preserve xlink:href or local attribute names cleanly
        if k.startswith(f"{{{XLINK_NS}}}"):
            cloned.set(k, v)
        elif k.startswith("{"):
            cloned.set(_local_name(k), v)
        else:
            cloned.set(k, v)
    cloned.text = el.text
    cloned.tail = el.tail
    for child in el:
        if isinstance(child.tag, str):
            cloned.append(_clone_in_svg_ns(child))
    return cloned


def _compute_viewbox_transform(root: etree._Element) -> str | None:
    """Return an SVG transform string mapping original viewBox/size to 512x512, or None if already 512x512."""
    vb_raw = root.get("viewBox")
    if vb_raw:
        nums = _parse_numbers(vb_raw)
        if len(nums) == 4:
            min_x, min_y, vb_w, vb_h = nums
            if vb_w > 0 and vb_h > 0:
                if min_x == 0 and min_y == 0 and vb_w == 512 and vb_h == 512:
                    return None
                sx = 512.0 / vb_w
                sy = 512.0 / vb_h
                if min_x == 0 and min_y == 0:
                    return f"scale({sx:g}, {sy:g})"
                return f"scale({sx:g}, {sy:g}) translate({-min_x:g}, {-min_y:g})"
        return None

    w = _parse_number(root.get("width"))
    h = _parse_number(root.get("height"))
    if w is not None and h is not None and w > 0 and h > 0 and (w != 512 or h != 512):
        return f"scale({512.0 / w:g}, {512.0 / h:g})"
    return None


def _build_normalized_root(src_root: etree._Element) -> etree._Element:
    """Create a normalized `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">`."""
    nsmap = {None: SVG_NS}
    if XLINK_NS in src_root.nsmap.values():
        nsmap["xlink"] = XLINK_NS
    root = etree.Element(f"{{{SVG_NS}}}svg", nsmap=nsmap)
    root.set("viewBox", "0 0 512 512")
    root.set("width", "512")
    root.set("height", "512")
    # Preserve root presentation defaults if explicitly specified
    for attr in ("fill", "stroke", "stroke-width", "opacity"):
        if attr in src_root.attrib:
            root.set(attr, src_root.attrib[attr])
    return root


def _is_background_group(g_el: etree._Element) -> bool:
    role = (g_el.get("data-role") or "").strip().lower()
    if role == "background":
        return True
    gid = (g_el.get("id") or "").strip().lower()
    obj_id = (g_el.get("data-object-id") or "").strip().lower()
    return gid in _BACKGROUND_NAMES or obj_id in _BACKGROUND_NAMES


def parse_and_validate_svg(text: str, max_primitives: int = MAX_PRIMITIVES) -> ParsedSVG:
    """Extract, parse, validate, and sanitize an SVG blueprint."""
    _, svg_str = extract_think_and_svg(text)
    if svg_str is None:
        return ParsedSVG(is_valid=False, error="No <svg>...</svg> block found")

    parser = etree.XMLParser(
        resolve_entities=False,
        no_network=True,
        huge_tree=False,
        remove_comments=True,
        remove_pis=True,
    )
    try:
        root = etree.fromstring(svg_str.encode("utf-8"), parser=parser)
    except etree.XMLSyntaxError as exc:
        return ParsedSVG(is_valid=False, error=f"Invalid XML: {exc}")

    if not isinstance(root.tag, str) or _local_name(root.tag) != "svg":
        return ParsedSVG(is_valid=False, error="Root element is not <svg>")

    # Validate namespaces, tags, attributes, and count primitives/gradients
    primitive_count = 0
    gradient_count = 0
    zero_area_primitives = 0
    stroked_primitive_count = 0

    def _walk(el: etree._Element, parent_style: dict[str, str]) -> str | None:
        nonlocal primitive_count, gradient_count, zero_area_primitives, stroked_primitive_count

        if not isinstance(el.tag, str):
            return None

        # Check namespace URIs declared on this element
        for uri in el.nsmap.values():
            if uri not in ALLOWED_NAMESPACES:
                return f"Disallowed XML namespace: {uri}"

        tag = _local_name(el.tag)
        if tag in FORBIDDEN_TAGS or tag.lower() in _FORBIDDEN_TAGS_LOWER:
            return f"Forbidden tag: <{tag}>"
        if tag not in ALLOWED_TAGS:
            return f"Disallowed tag: <{tag}>"

        # Check attributes for event handlers or unsafe URLs
        for attr_name, attr_val in el.attrib.items():
            local_attr = _local_name(attr_name).lower()
            if local_attr.startswith("on"):
                return f"Forbidden event handler attribute: {local_attr}"
            if _contains_unsafe_url(attr_val):
                return f"Forbidden external or unsafe URL in attribute '{local_attr}'"

        if el.text and _contains_unsafe_url(el.text):
            return "Forbidden external or unsafe URL in element text"

        eff_style = _effective_style(el, parent_style)

        if tag in PRIMITIVE_TAGS:
            primitive_count += 1
            if _is_zero_area_primitive(el, tag, eff_style):
                zero_area_primitives += 1
            elif _has_visible_stroke(eff_style):
                stroked_primitive_count += 1
        elif tag in {"linearGradient", "radialGradient"}:
            gradient_count += 1

        for child in el:
            err = _walk(child, eff_style)
            if err is not None:
                return err
        return None

    walk_err = _walk(root, {})
    if walk_err is not None:
        return ParsedSVG(is_valid=False, error=walk_err)

    if primitive_count == 0:
        return ParsedSVG(
            is_valid=False,
            error="SVG contains 0 geometric primitives",
            primitive_count=0,
            gradient_count=gradient_count,
        )
    if primitive_count > max_primitives:
        return ParsedSVG(
            is_valid=False,
            error=f"Primitive count {primitive_count} exceeds max_primitives={max_primitives}",
            primitive_count=primitive_count,
            gradient_count=gradient_count,
            zero_area_primitives=zero_area_primitives,
            stroked_primitive_count=stroked_primitive_count,
        )

    # Normalize root and build sanitized_svg + isolated object_groups
    vb_transform = _compute_viewbox_transform(root)
    norm_root = _build_normalized_root(root)

    defs_clones: list[etree._Element] = []
    visual_clones: list[etree._Element] = []
    for child in root:
        if not isinstance(child.tag, str):
            continue
        cloned = _clone_in_svg_ns(child)
        if _local_name(child.tag) == "defs":
            defs_clones.append(cloned)
        else:
            visual_clones.append(cloned)

    for d_el in defs_clones:
        norm_root.append(d_el)

    if vb_transform is not None:
        wrapper = etree.SubElement(norm_root, f"{{{SVG_NS}}}g")
        wrapper.set("transform", vb_transform)
        for v_el in visual_clones:
            wrapper.append(v_el)
    else:
        for v_el in visual_clones:
            norm_root.append(v_el)

    sanitized_svg = etree.tostring(norm_root, encoding="unicode")

    # Extract top-level semantic groups
    has_background_group = False
    object_groups: list[dict[str, Any]] = []
    group_idx = 0

    for child in root:
        if not isinstance(child.tag, str) or _local_name(child.tag) != "g":
            continue
        if _is_background_group(child):
            has_background_group = True
            continue

        gid = (child.get("id") or "").strip()
        obj_id = (child.get("data-object-id") or "").strip()
        role = (child.get("data-role") or "").strip()

        is_object_role = role.lower() == "object"
        is_named_group = bool(gid or obj_id)
        if not is_object_role and not is_named_group:
            continue

        group_idx += 1
        resolved_id = gid or obj_id or f"group-{group_idx}"
        resolved_obj_id = obj_id or gid or resolved_id
        resolved_role = role or "object"

        grp_prim_count = sum(
            1
            for desc in child.iter()
            if isinstance(desc.tag, str) and _local_name(desc.tag) in PRIMITIVE_TAGS
        )

        iso_root = _build_normalized_root(root)
        for d_el in defs_clones:
            iso_root.append(copy.deepcopy(d_el))
        grp_clone = _clone_in_svg_ns(child)
        if vb_transform is not None:
            wrapper = etree.SubElement(iso_root, f"{{{SVG_NS}}}g")
            wrapper.set("transform", vb_transform)
            wrapper.append(grp_clone)
        else:
            iso_root.append(grp_clone)

        object_groups.append(
            {
                "id": resolved_id,
                "object_id": resolved_obj_id,
                "role": resolved_role,
                "primitive_count": grp_prim_count,
                "isolated_svg": etree.tostring(iso_root, encoding="unicode"),
            }
        )

    return ParsedSVG(
        is_valid=True,
        error=None,
        sanitized_svg=sanitized_svg,
        primitive_count=primitive_count,
        gradient_count=gradient_count,
        object_groups=object_groups,
        has_background_group=has_background_group,
        zero_area_primitives=zero_area_primitives,
        stroked_primitive_count=stroked_primitive_count,
    )
