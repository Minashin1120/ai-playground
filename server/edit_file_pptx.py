# ============================================================================
# PowerPoint (.pptx) layout extraction & in-place editing helpers for edit_file
# ============================================================================

import copy as _pptx_copy
import posixpath as _pptx_posixpath

_PPTX_P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
_PPTX_A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
_PPTX_R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PPTX_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_PPTX_P = f"{{{_PPTX_P_NS}}}"
_PPTX_A = f"{{{_PPTX_A_NS}}}"
_PPTX_R = f"{{{_PPTX_R_NS}}}"
_PPTX_REL = f"{{{_PPTX_REL_NS}}}"
_PPTX_EMU_PER_PT = 12700

_PPTX_TEXT_ALIGN_MAP = {
    "left": "l",
    "l": "l",
    "center": "ctr",
    "ctr": "ctr",
    "right": "r",
    "r": "r",
    "justify": "just",
    "just": "just",
}

_PPTX_VERTICAL_ALIGN_MAP = {
    "top": "t",
    "t": "t",
    "middle": "ctr",
    "center": "ctr",
    "ctr": "ctr",
    "bottom": "b",
    "b": "b",
}

_PPTX_SHAPE_TAGS = (
    f"{_PPTX_P}sp",
    f"{_PPTX_P}cxnSp",
    f"{_PPTX_P}pic",
    f"{_PPTX_P}graphicFrame",
    f"{_PPTX_P}grpSp",
)

_PPTX_FILL_TAGS = (
    f"{_PPTX_A}noFill",
    f"{_PPTX_A}solidFill",
    f"{_PPTX_A}gradFill",
    f"{_PPTX_A}blipFill",
    f"{_PPTX_A}pattFill",
    f"{_PPTX_A}grpFill",
)


def _pptx_xml_parser():
    return _LXML.XMLParser(resolve_entities=False, no_network=True)


def _pptx_safe_read_entry(zf, info_or_name, max_bytes=8 * 1024 * 1024):
    """Safely read a ZIP entry with basic zip-bomb size/ratio guards."""
    info = info_or_name if isinstance(info_or_name, zipfile.ZipInfo) else zf.getinfo(info_or_name)
    if info.file_size > max_bytes:
        return None
    if info.compress_size > 0 and info.file_size / info.compress_size > 100:
        return None
    return zf.read(info)


def _pptx_ordered_slide_paths(zf):
    r"""Return ordered list of slide XML paths inside a .pptx archive.

    Prefers ``ppt/presentation.xml`` + ``ppt/_rels/presentation.xml.rels`` order
    and falls back to numeric ``ppt/slides/slide(\d+).xml`` ordering.
    """
    all_names = set(zf.namelist())
    ordered = []
    if "ppt/presentation.xml" in all_names and "ppt/_rels/presentation.xml.rels" in all_names:
        try:
            pres_bytes = _pptx_safe_read_entry(zf, "ppt/presentation.xml")
            rels_bytes = _pptx_safe_read_entry(zf, "ppt/_rels/presentation.xml.rels")
            if pres_bytes and rels_bytes:
                parser = _pptx_xml_parser()
                pres_tree = _LXML.fromstring(pres_bytes, parser=parser)
                rels_tree = _LXML.fromstring(rels_bytes, parser=parser)
                rel_map = {}
                for rel in rels_tree.findall(f".//{_PPTX_REL}Relationship"):
                    rid = rel.get("Id")
                    target = rel.get("Target")
                    if rid and target:
                        if target.startswith("/"):
                            norm = _pptx_posixpath.normpath(target.lstrip("/"))
                        else:
                            norm = _pptx_posixpath.normpath(_pptx_posixpath.join("ppt", target))
                        rel_map[rid] = norm
                for sld_id in pres_tree.findall(f".//{_PPTX_P}sldIdLst/{_PPTX_P}sldId"):
                    rid = sld_id.get(f"{_PPTX_R}id")
                    target_path = rel_map.get(rid)
                    if target_path and target_path in all_names and target_path not in ordered:
                        ordered.append(target_path)
        except Exception:
            ordered = []
    if ordered:
        return ordered
    slide_re = re.compile(r"^ppt/slides/slide(\d+)\.xml$")
    fallback = []
    for info in zf.infolist():
        m = slide_re.match(info.filename)
        if m:
            fallback.append((int(m.group(1)), info.filename))
    fallback.sort(key=lambda item: item[0])
    return [name for _, name in fallback]


def _pptx_read_slide_size_pt(zf):
    """Return ``(width_pt, height_pt)`` from ``ppt/presentation.xml``, or ``(None, None)``."""
    if "ppt/presentation.xml" not in set(zf.namelist()):
        return None, None
    try:
        pres_bytes = _pptx_safe_read_entry(zf, "ppt/presentation.xml")
        if not pres_bytes:
            return None, None
        pres_tree = _LXML.fromstring(pres_bytes, parser=_pptx_xml_parser())
        sld_sz = pres_tree.find(f".//{_PPTX_P}sldSz")
        if sld_sz is None:
            return None, None
        cx = int(sld_sz.get("cx") or 0)
        cy = int(sld_sz.get("cy") or 0)
        if cx > 0 and cy > 0:
            return round(cx / _PPTX_EMU_PER_PT, 1), round(cy / _PPTX_EMU_PER_PT, 1)
    except Exception:
        pass
    return None, None


def _pptx_emu_to_pt(val):
    try:
        return round(int(val) / _PPTX_EMU_PER_PT, 1)
    except (TypeError, ValueError):
        return None


def _pptx_pt_to_emu(val):
    return int(round(float(val) * _PPTX_EMU_PER_PT))


def _pptx_shape_nv_pr(elem):
    """Return the ``p:cNvPr`` element directly belonging to a shape element."""
    tag = elem.tag
    if tag == f"{_PPTX_P}sp":
        return elem.find(f"./{_PPTX_P}nvSpPr/{_PPTX_P}cNvPr")
    if tag == f"{_PPTX_P}cxnSp":
        return elem.find(f"./{_PPTX_P}nvCxnSpPr/{_PPTX_P}cNvPr")
    if tag == f"{_PPTX_P}pic":
        return elem.find(f"./{_PPTX_P}nvPicPr/{_PPTX_P}cNvPr")
    if tag == f"{_PPTX_P}graphicFrame":
        return elem.find(f"./{_PPTX_P}nvGraphicFramePr/{_PPTX_P}cNvPr")
    if tag == f"{_PPTX_P}grpSp":
        return elem.find(f"./{_PPTX_P}nvGrpSpPr/{_PPTX_P}cNvPr")
    return None


def _pptx_shape_xfrm(elem):
    """Return the ``a:xfrm`` or ``p:xfrm`` element directly belonging to a shape."""
    tag = elem.tag
    if tag in (f"{_PPTX_P}sp", f"{_PPTX_P}cxnSp", f"{_PPTX_P}pic"):
        return elem.find(f"./{_PPTX_P}spPr/{_PPTX_A}xfrm")
    if tag == f"{_PPTX_P}grpSp":
        return elem.find(f"./{_PPTX_P}grpSpPr/{_PPTX_A}xfrm")
    if tag == f"{_PPTX_P}graphicFrame":
        return elem.find(f"./{_PPTX_P}xfrm")
    return None


def _pptx_ensure_xfrm(elem):
    """Ensure ``xfrm`` + ``a:off`` + ``a:ext`` exist on a shape and return ``(xfrm, off, ext)``."""
    tag = elem.tag
    if tag in (f"{_PPTX_P}sp", f"{_PPTX_P}cxnSp", f"{_PPTX_P}pic"):
        sp_pr = elem.find(f"./{_PPTX_P}spPr")
        if sp_pr is None:
            sp_pr = _LXML.SubElement(elem, f"{_PPTX_P}spPr")
        xfrm = sp_pr.find(f"./{_PPTX_A}xfrm")
        if xfrm is None:
            xfrm = _LXML.Element(f"{_PPTX_A}xfrm")
            sp_pr.insert(0, xfrm)
    elif tag == f"{_PPTX_P}grpSp":
        grp_pr = elem.find(f"./{_PPTX_P}grpSpPr")
        if grp_pr is None:
            grp_pr = _LXML.SubElement(elem, f"{_PPTX_P}grpSpPr")
        xfrm = grp_pr.find(f"./{_PPTX_A}xfrm")
        if xfrm is None:
            xfrm = _LXML.Element(f"{_PPTX_A}xfrm")
            grp_pr.insert(0, xfrm)
    elif tag == f"{_PPTX_P}graphicFrame":
        xfrm = elem.find(f"./{_PPTX_P}xfrm")
        if xfrm is None:
            xfrm = _LXML.SubElement(elem, f"{_PPTX_P}xfrm")
    else:
        return None, None, None

    off = xfrm.find(f"./{_PPTX_A}off")
    if off is None:
        off = _LXML.Element(f"{_PPTX_A}off")
        off.set("x", "0")
        off.set("y", "0")
        xfrm.insert(0, off)
    ext = xfrm.find(f"./{_PPTX_A}ext")
    if ext is None:
        ext = _LXML.Element(f"{_PPTX_A}ext")
        ext.set("cx", "0")
        ext.set("cy", "0")
        xfrm.insert(1, ext)
    return xfrm, off, ext


def _pptx_format_shape_line(elem, indent=""):
    """Format a single PPTX shape element into a compact layout+text line."""
    nv = _pptx_shape_nv_pr(elem)
    shape_id = nv.get("id") if nv is not None else "?"
    tag = elem.tag
    if tag == f"{_PPTX_P}sp":
        prst_el = elem.find(f"./{_PPTX_P}spPr/{_PPTX_A}prstGeom")
        prst = prst_el.get("prst") if prst_el is not None else None
        kind = f"shape({prst})" if prst else "shape"
    elif tag == f"{_PPTX_P}cxnSp":
        prst_el = elem.find(f"./{_PPTX_P}spPr/{_PPTX_A}prstGeom")
        prst = prst_el.get("prst") if prst_el is not None else None
        kind = f"connector({prst})" if prst else "connector"
    elif tag == f"{_PPTX_P}pic":
        kind = "picture"
    elif tag == f"{_PPTX_P}graphicFrame":
        kind = "table" if elem.find(f".//{_PPTX_A}tbl") is not None else "graphic"
    elif tag == f"{_PPTX_P}grpSp":
        kind = "group"
    else:
        kind = "object"

    tokens = [f"{indent}- [id={shape_id}] {kind}"]

    xfrm = _pptx_shape_xfrm(elem)
    if xfrm is not None:
        off = xfrm.find(f"./{_PPTX_A}off")
        ext = xfrm.find(f"./{_PPTX_A}ext")
        if off is not None:
            lx = _pptx_emu_to_pt(off.get("x"))
            ty = _pptx_emu_to_pt(off.get("y"))
            if lx is not None and ty is not None:
                tokens.append(f"pos=({lx}, {ty})")
        if ext is not None:
            w = _pptx_emu_to_pt(ext.get("cx"))
            h = _pptx_emu_to_pt(ext.get("cy"))
            if w is not None and h is not None:
                tokens.append(f"size=({w}, {h}) pt")
        rot = xfrm.get("rot")
        if rot:
            try:
                deg = round(int(rot) / 60000.0, 1)
                if deg != 0.0:
                    tokens.append(f"rot={deg}")
            except ValueError:
                pass
        if xfrm.get("flipH") in ("1", "true"):
            tokens.append("flipH=true")
        if xfrm.get("flipV") in ("1", "true"):
            tokens.append("flipV=true")

    if tag == f"{_PPTX_P}cxnSp":
        c_cxn = elem.find(f"./{_PPTX_P}nvCxnSpPr/{_PPTX_P}cNvCxnSpPr")
        if c_cxn is not None:
            st = c_cxn.find(f"./{_PPTX_A}stCxn")
            if st is not None and st.get("id"):
                tokens.append(f"stCxn={st.get('id')}:{st.get('idx', '0')}")
            en = c_cxn.find(f"./{_PPTX_A}endCxn")
            if en is not None and en.get("id"):
                tokens.append(f"endCxn={en.get('id')}:{en.get('idx', '0')}")
        ln = elem.find(f"./{_PPTX_P}spPr/{_PPTX_A}ln")
        if ln is not None:
            he = ln.find(f"./{_PPTX_A}headEnd")
            if he is not None and he.get("type") and he.get("type") != "none":
                tokens.append(f"headEnd={he.get('type')}")
            te = ln.find(f"./{_PPTX_A}tailEnd")
            if te is not None and te.get("type") and te.get("type") != "none":
                tokens.append(f"tailEnd={te.get('type')}")

    text_parts = []
    if tag == f"{_PPTX_P}sp":
        tx_body = elem.find(f"./{_PPTX_P}txBody")
        if tx_body is not None:
            body_pr = tx_body.find(f"./{_PPTX_A}bodyPr")
            if body_pr is not None and body_pr.get("anchor"):
                tokens.append(f"anchor={body_pr.get('anchor')}")
            algns = []
            for p in tx_body.findall(f"./{_PPTX_A}p"):
                ppr = p.find(f"./{_PPTX_A}pPr")
                if ppr is not None and ppr.get("algn"):
                    algns.append(ppr.get("algn"))
                p_txt = "".join(t.text for t in p.findall(f".//{_PPTX_A}t") if t.text).strip()
                if p_txt:
                    text_parts.append(p_txt)
            if algns:
                unique_algns = list(dict.fromkeys(algns))
                tokens.append(f"algn={','.join(unique_algns)}")
    elif tag == f"{_PPTX_P}graphicFrame":
        for row in elem.findall(f".//{_PPTX_A}tr"):
            cells = []
            for tc in row.findall(f"./{_PPTX_A}tc"):
                cell_txt = " ".join(
                    "".join(t.text for t in p.findall(f".//{_PPTX_A}t") if t.text).strip()
                    for p in tc.findall(f".//{_PPTX_A}p")
                ).strip()
                cells.append(cell_txt)
            if any(cells):
                text_parts.append(" | ".join(cells))

    line = " ".join(tokens)
    if text_parts:
        joined = " / ".join(text_parts)
        line = f"{line} | {joined}"
    return line


def _pptx_collect_shape_lines(container, lines, indent=""):
    for child in container:
        if child.tag not in _PPTX_SHAPE_TAGS:
            continue
        lines.append(_pptx_format_shape_line(child, indent=indent))
        if child.tag == f"{_PPTX_P}grpSp":
            _pptx_collect_shape_lines(child, lines, indent=indent + "  ")


def _extract_pptx_with_layout(data, max_slides=500, max_chars=2_000_000):
    """Extract PPTX slides with shape IDs, coordinates (pt), alignments, and text.

    Designed so chat models can inspect layout issues and address shapes via
    ``edit_file``'s ``slide_edits``.  Returns ``None`` on parse failure.
    """
    if not data or len(data) > 100 * 1024 * 1024:
        return None
    try:
        with zipfile.ZipFile(BytesIO(data)) as zf:
            slide_paths = _pptx_ordered_slide_paths(zf)
            if not slide_paths:
                return None
            w_pt, h_pt = _pptx_read_slide_size_pt(zf)
            parts = []
            total_chars = 0
            if w_pt is not None and h_pt is not None:
                header = f"Slide size: {w_pt} x {h_pt} pt"
                parts.append(header)
                total_chars += len(header)
            parser = _pptx_xml_parser()
            for idx, slide_path in enumerate(slide_paths[:max_slides], 1):
                xml_bytes = _pptx_safe_read_entry(zf, slide_path)
                if not xml_bytes:
                    continue
                tree = _LXML.fromstring(xml_bytes, parser=parser)
                sp_tree = tree.find(f".//{_PPTX_P}cSld/{_PPTX_P}spTree")
                slide_lines = []
                if sp_tree is not None:
                    _pptx_collect_shape_lines(sp_tree, slide_lines)
                if slide_lines:
                    block = f"[Slide {idx}]\n" + "\n".join(slide_lines)
                else:
                    block = f"[Slide {idx}]\n(no shapes)"
                remaining = max_chars - total_chars
                if remaining <= 0:
                    break
                parts.append(block[:remaining])
                total_chars += len(parts[-1])
                if total_chars >= max_chars:
                    break
            return "\n\n".join(parts)
    except Exception:
        return None


def _pptx_find_shape_by_id(container, target_id_str):
    """Recursively find a shape element with matching ``cNvPr/@id``."""
    for child in container:
        if child.tag not in _PPTX_SHAPE_TAGS:
            continue
        nv = _pptx_shape_nv_pr(child)
        if nv is not None and str(nv.get("id") or "") == target_id_str:
            return child
        if child.tag == f"{_PPTX_P}grpSp":
            found = _pptx_find_shape_by_id(child, target_id_str)
            if found is not None:
                return found
    return None


def _pptx_normalize_hex_rgb(color):
    """Normalize ``#RRGGBB`` / ``RRGGBB`` / 3-digit shorthand to 6-char uppercase RGB."""
    if color is None:
        return None
    text = str(color).strip()
    if text.startswith("#"):
        text = text[1:].strip()
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) == 8:
        text = text[2:]
    if len(text) != 6 or not re.fullmatch(r"[0-9A-Fa-f]{6}", text):
        return None
    return text.upper()


def _pptx_ensure_tx_body(shape):
    """Ensure ``p:txBody`` + ``a:bodyPr`` + ``a:lstStyle`` exist on a ``p:sp``."""
    tx_body = shape.find(f"./{_PPTX_P}txBody")
    if tx_body is None:
        tx_body = _LXML.SubElement(shape, f"{_PPTX_P}txBody")
    body_pr = tx_body.find(f"./{_PPTX_A}bodyPr")
    if body_pr is None:
        body_pr = _LXML.Element(f"{_PPTX_A}bodyPr")
        tx_body.insert(0, body_pr)
    lst_style = tx_body.find(f"./{_PPTX_A}lstStyle")
    if lst_style is None:
        lst_style = _LXML.Element(f"{_PPTX_A}lstStyle")
        tx_body.insert(1, lst_style)
    return tx_body, body_pr


def _pptx_set_shape_text(shape, text):
    """Replace text paragraphs in ``p:txBody`` while preserving first paragraph/run formatting."""
    tx_body, _body_pr = _pptx_ensure_tx_body(shape)
    existing_ps = tx_body.findall(f"./{_PPTX_A}p")
    template_ppr = None
    template_rpr = None
    if existing_ps:
        first_ppr = existing_ps[0].find(f"./{_PPTX_A}pPr")
        if first_ppr is not None:
            template_ppr = _pptx_copy.deepcopy(first_ppr)
        for p in existing_ps:
            first_rpr = p.find(f"./{_PPTX_A}r/{_PPTX_A}rPr")
            if first_rpr is not None:
                template_rpr = _pptx_copy.deepcopy(first_rpr)
                break
        for p in existing_ps:
            tx_body.remove(p)

    lines = str(text).split("\n")
    for line in lines:
        p_el = _LXML.SubElement(tx_body, f"{_PPTX_A}p")
        if template_ppr is not None:
            p_el.append(_pptx_copy.deepcopy(template_ppr))
        if line:
            r_el = _LXML.SubElement(p_el, f"{_PPTX_A}r")
            if template_rpr is not None:
                r_el.append(_pptx_copy.deepcopy(template_rpr))
            t_el = _LXML.SubElement(r_el, f"{_PPTX_A}t")
            t_el.text = line


def _pptx_set_text_align(shape, align_val):
    tx_body, _body_pr = _pptx_ensure_tx_body(shape)
    ps = tx_body.findall(f"./{_PPTX_A}p")
    if not ps:
        ps = [_LXML.SubElement(tx_body, f"{_PPTX_A}p")]
    for p in ps:
        ppr = p.find(f"./{_PPTX_A}pPr")
        if ppr is None:
            ppr = _LXML.Element(f"{_PPTX_A}pPr")
            p.insert(0, ppr)
        ppr.set("algn", align_val)


def _pptx_set_rpr_solid_fill(rpr, rgb):
    for child in list(rpr):
        if child.tag in _PPTX_FILL_TAGS:
            rpr.remove(child)
    sf = _LXML.Element(f"{_PPTX_A}solidFill")
    clr = _LXML.SubElement(sf, f"{_PPTX_A}srgbClr")
    clr.set("val", rgb)
    rpr.insert(0, sf)


def _pptx_set_rpr_font_name(rpr, name):
    for tag_name in ("latin", "ea", "cs"):
        el = rpr.find(f"./{_PPTX_A}{tag_name}")
        if el is None:
            el = _LXML.SubElement(rpr, f"{_PPTX_A}{tag_name}")
        el.set("typeface", name)


def _pptx_set_sp_pr_fill(sp_pr, fill_dict, label, errors):
    fill_type = str(fill_dict.get("fillType") or "").strip().lower()
    color_raw = fill_dict.get("color")
    for child in list(sp_pr):
        if child.tag in _PPTX_FILL_TAGS:
            sp_pr.remove(child)
    # Insert fill after xfrm / prstGeom / custGeom and before ln / effectLst
    insert_idx = 0
    for idx, child in enumerate(sp_pr):
        if child.tag in (f"{_PPTX_A}xfrm", f"{_PPTX_A}prstGeom", f"{_PPTX_A}custGeom"):
            insert_idx = idx + 1
    if fill_type == "none":
        sp_pr.insert(insert_idx, _LXML.Element(f"{_PPTX_A}noFill"))
    elif color_raw is not None:
        rgb = _pptx_normalize_hex_rgb(color_raw)
        if rgb is None:
            errors.append(f"{label}: 塗りつぶし色が不正です: {color_raw}")
            return
        sf = _LXML.Element(f"{_PPTX_A}solidFill")
        clr = _LXML.SubElement(sf, f"{_PPTX_A}srgbClr")
        clr.set("val", rgb)
        sp_pr.insert(insert_idx, sf)
    elif fill_type == "solid":
        errors.append(f"{label}: 塗りつぶし色 (fill.color) を指定してください。")


def _pptx_set_sp_pr_line(sp_pr, line_dict, label, errors):
    ln = sp_pr.find(f"./{_PPTX_A}ln")
    if ln is None:
        ln = _LXML.SubElement(sp_pr, f"{_PPTX_A}ln")
    if line_dict.get("none") is True:
        for child in list(ln):
            if child.tag in _PPTX_FILL_TAGS:
                ln.remove(child)
        ln.insert(0, _LXML.Element(f"{_PPTX_A}noFill"))
        return
    if line_dict.get("width") is not None:
        try:
            w_pt = float(line_dict["width"])
            if w_pt < 0:
                raise ValueError("negative")
            ln.set("w", str(_pptx_pt_to_emu(w_pt)))
        except (TypeError, ValueError):
            errors.append(f"{label}: 線の太さが不正です: {line_dict['width']}")
    if line_dict.get("color") is not None:
        rgb = _pptx_normalize_hex_rgb(line_dict["color"])
        if rgb is None:
            errors.append(f"{label}: 線の色が不正です: {line_dict['color']}")
        else:
            for child in list(ln):
                if child.tag in _PPTX_FILL_TAGS:
                    ln.remove(child)
            sf = _LXML.Element(f"{_PPTX_A}solidFill")
            clr = _LXML.SubElement(sf, f"{_PPTX_A}srgbClr")
            clr.set("val", rgb)
            ln.insert(0, sf)


def _pptx_apply_shape_style(shape, style, label, errors):
    if not isinstance(style, dict):
        errors.append(f"{label}: style はオブジェクトで指定してください。")
        return

    font = style.get("font")
    if font is not None:
        if not isinstance(font, dict):
            errors.append(f"{label}: font はオブジェクトで指定してください。")
        elif shape.tag == f"{_PPTX_P}sp":
            tx_body, _ = _pptx_ensure_tx_body(shape)
            runs = tx_body.findall(f".//{_PPTX_A}r")
            for r in runs:
                rpr = r.find(f"./{_PPTX_A}rPr")
                if rpr is None:
                    rpr = _LXML.Element(f"{_PPTX_A}rPr")
                    r.insert(0, rpr)
                if font.get("bold") is not None:
                    rpr.set("b", "1" if font["bold"] else "0")
                if font.get("italic") is not None:
                    rpr.set("i", "1" if font["italic"] else "0")
                if font.get("strikethrough") is not None:
                    rpr.set("strike", "sngStrike" if font["strikethrough"] else "noStrike")
                if font.get("underline") is not None:
                    u_val = str(font["underline"]).strip().lower()
                    u_map = {"none": "none", "single": "sng", "double": "dbl"}
                    if u_val in u_map:
                        rpr.set("u", u_map[u_val])
                    else:
                        errors.append(f"{label}: 下線の指定が不正です: {font['underline']}")
                if font.get("size") is not None:
                    try:
                        sz = float(font["size"])
                        if sz <= 0:
                            raise ValueError("non-positive")
                        rpr.set("sz", str(int(round(sz * 100))))
                    except (TypeError, ValueError):
                        errors.append(f"{label}: フォントサイズが不正です: {font['size']}")
                if font.get("color") is not None:
                    rgb = _pptx_normalize_hex_rgb(font["color"])
                    if rgb is None:
                        errors.append(f"{label}: 文字色が不正です: {font['color']}")
                    else:
                        _pptx_set_rpr_solid_fill(rpr, rgb)
                if font.get("name") is not None and str(font["name"]).strip():
                    _pptx_set_rpr_font_name(rpr, str(font["name"]).strip())

    fill = style.get("fill")
    if fill is not None:
        if not isinstance(fill, dict):
            errors.append(f"{label}: fill はオブジェクトで指定してください。")
        elif shape.tag in (f"{_PPTX_P}sp", f"{_PPTX_P}cxnSp", f"{_PPTX_P}pic"):
            sp_pr = shape.find(f"./{_PPTX_P}spPr")
            if sp_pr is None:
                sp_pr = _LXML.SubElement(shape, f"{_PPTX_P}spPr")
            _pptx_set_sp_pr_fill(sp_pr, fill, label, errors)

    line = style.get("line")
    if line is not None:
        if not isinstance(line, dict):
            errors.append(f"{label}: line はオブジェクトで指定してください。")
        elif shape.tag in (f"{_PPTX_P}sp", f"{_PPTX_P}cxnSp", f"{_PPTX_P}pic"):
            sp_pr = shape.find(f"./{_PPTX_P}spPr")
            if sp_pr is None:
                sp_pr = _LXML.SubElement(shape, f"{_PPTX_P}spPr")
            _pptx_set_sp_pr_line(sp_pr, line, label, errors)

    margins = style.get("margins")
    if margins is not None:
        if not isinstance(margins, dict):
            errors.append(f"{label}: margins はオブジェクトで指定してください。")
        elif shape.tag == f"{_PPTX_P}sp":
            _tx, body_pr = _pptx_ensure_tx_body(shape)
            for key, attr in (("left", "lIns"), ("right", "rIns"), ("top", "tIns"), ("bottom", "bIns")):
                if margins.get(key) is not None:
                    try:
                        body_pr.set(attr, str(_pptx_pt_to_emu(float(margins[key]))))
                    except (TypeError, ValueError):
                        errors.append(f"{label}: 余白 {key} が不正です: {margins[key]}")


def _pptx_apply_connector_edits(shape, edit, label, errors):
    """Apply connector attachment/detachment updates on a ``p:cxnSp``."""
    if shape.tag != f"{_PPTX_P}cxnSp":
        return
    nv = shape.find(f"./{_PPTX_P}nvCxnSpPr")
    if nv is None:
        return
    c_cxn = nv.find(f"./{_PPTX_P}cNvCxnSpPr")
    if c_cxn is None:
        c_cxn = _LXML.SubElement(nv, f"{_PPTX_P}cNvCxnSpPr")

    if edit.get("disconnect"):
        for tag in (f"{_PPTX_A}stCxn", f"{_PPTX_A}endCxn"):
            el = c_cxn.find(f"./{tag}")
            if el is not None:
                c_cxn.remove(el)
        return

    if edit.get("disconnect_start"):
        el = c_cxn.find(f"./{_PPTX_A}stCxn")
        if el is not None:
            c_cxn.remove(el)
    elif edit.get("start_shape_id") is not None:
        el = c_cxn.find(f"./{_PPTX_A}stCxn")
        if el is None:
            el = _LXML.SubElement(c_cxn, f"{_PPTX_A}stCxn")
        el.set("id", str(edit["start_shape_id"]).strip())
        if edit.get("start_site_idx") is not None:
            try:
                el.set("idx", str(int(edit["start_site_idx"])))
            except (TypeError, ValueError):
                errors.append(f"{label}: start_site_idx が不正です: {edit['start_site_idx']}")
        elif not el.get("idx"):
            el.set("idx", "0")

    if edit.get("disconnect_end"):
        el = c_cxn.find(f"./{_PPTX_A}endCxn")
        if el is not None:
            c_cxn.remove(el)
    elif edit.get("end_shape_id") is not None:
        el = c_cxn.find(f"./{_PPTX_A}endCxn")
        if el is None:
            el = _LXML.SubElement(c_cxn, f"{_PPTX_A}endCxn")
        el.set("id", str(edit["end_shape_id"]).strip())
        if edit.get("end_site_idx") is not None:
            try:
                el.set("idx", str(int(edit["end_site_idx"])))
            except (TypeError, ValueError):
                errors.append(f"{label}: end_site_idx が不正です: {edit['end_site_idx']}")
        elif not el.get("idx"):
            el.set("idx", "0")


def _apply_pptx_slide_edits(data, slide_edits):
    """Apply targeted slide/shape edits to a ``.pptx`` in place.

    Preserves themes, layouts, masters, media, relationships, and untouched
    slides/shapes verbatim.  Returns ``(new_bytes, errors)``.
    """
    if not isinstance(slide_edits, list) or not slide_edits:
        return None, ["slide_edits は空でないリストで指定してください。"]
    try:
        with zipfile.ZipFile(BytesIO(data)) as zf:
            slide_paths = _pptx_ordered_slide_paths(zf)
            entries = [(item.filename, zf.read(item.filename)) for item in zf.infolist()]
    except Exception as exc:
        raise ValueError(f"PowerPointファイルを開けませんでした: {str(exc)[:120]}")

    if not slide_paths:
        raise ValueError("スライドが見つかりませんでした。")

    entry_map = dict(entries)
    parser = _pptx_xml_parser()
    parsed_slides = {}
    errors = []

    for i, edit in enumerate(slide_edits):
        label = f"編集 {i + 1}"
        if not isinstance(edit, dict):
            errors.append(f"{label}: 形式が不正です。")
            continue
        slide_raw = edit.get("slide")
        try:
            slide_num = int(slide_raw)
        except (TypeError, ValueError):
            errors.append(f"{label}: slide は1以上の整数で指定してください: {slide_raw}")
            continue
        if slide_num < 1 or slide_num > len(slide_paths):
            errors.append(f"{label}: スライド {slide_num} は存在しません（全 {len(slide_paths)} 枚）。")
            continue

        slide_path = slide_paths[slide_num - 1]
        if slide_path not in parsed_slides:
            raw_xml = entry_map.get(slide_path)
            if not raw_xml:
                errors.append(f"{label}: スライド {slide_num} のXMLを読み込めませんでした。")
                continue
            try:
                parsed_slides[slide_path] = _LXML.fromstring(raw_xml, parser=parser)
            except Exception as exc:
                errors.append(f"{label}: スライド {slide_num} の解析に失敗しました: {str(exc)[:80]}")
                continue

        tree = parsed_slides[slide_path]
        sp_tree = tree.find(f".//{_PPTX_P}cSld/{_PPTX_P}spTree")
        if sp_tree is None:
            errors.append(f"{label}: スライド {slide_num} の図形ツリーが見つかりません。")
            continue

        shape_id_raw = edit.get("shape_id")
        if shape_id_raw is None or str(shape_id_raw).strip() == "":
            errors.append(f"{label}: shape_id を指定してください。")
            continue
        shape_id_str = str(shape_id_raw).strip()
        shape = _pptx_find_shape_by_id(sp_tree, shape_id_str)
        if shape is None:
            errors.append(f"{label}: スライド {slide_num} に id={shape_id_str} の図形が見つかりません。")
            continue

        action = str(edit.get("action") or "update").strip().lower()
        if action == "delete":
            parent = shape.getparent()
            if parent is not None:
                parent.remove(shape)
            continue

        # Geometry updates (pt -> EMU)
        geom_keys = ("left", "top", "width", "height", "dx", "dy", "rotation", "flip_h", "flip_v")
        if any(edit.get(k) is not None for k in geom_keys):
            xfrm, off, ext = _pptx_ensure_xfrm(shape)
            if xfrm is not None:
                if edit.get("left") is not None:
                    try:
                        off.set("x", str(_pptx_pt_to_emu(float(edit["left"]))))
                    except (TypeError, ValueError):
                        errors.append(f"{label}: left が不正です: {edit['left']}")
                if edit.get("top") is not None:
                    try:
                        off.set("y", str(_pptx_pt_to_emu(float(edit["top"]))))
                    except (TypeError, ValueError):
                        errors.append(f"{label}: top が不正です: {edit['top']}")
                if edit.get("dx") is not None:
                    try:
                        cur_x = int(off.get("x") or 0)
                        off.set("x", str(cur_x + _pptx_pt_to_emu(float(edit["dx"]))))
                    except (TypeError, ValueError):
                        errors.append(f"{label}: dx が不正です: {edit['dx']}")
                if edit.get("dy") is not None:
                    try:
                        cur_y = int(off.get("y") or 0)
                        off.set("y", str(cur_y + _pptx_pt_to_emu(float(edit["dy"]))))
                    except (TypeError, ValueError):
                        errors.append(f"{label}: dy が不正です: {edit['dy']}")
                if edit.get("width") is not None:
                    try:
                        w_val = float(edit["width"])
                        if w_val < 0:
                            raise ValueError("negative")
                        ext.set("cx", str(_pptx_pt_to_emu(w_val)))
                    except (TypeError, ValueError):
                        errors.append(f"{label}: width が不正です: {edit['width']}")
                if edit.get("height") is not None:
                    try:
                        h_val = float(edit["height"])
                        if h_val < 0:
                            raise ValueError("negative")
                        ext.set("cy", str(_pptx_pt_to_emu(h_val)))
                    except (TypeError, ValueError):
                        errors.append(f"{label}: height が不正です: {edit['height']}")
                if edit.get("rotation") is not None:
                    try:
                        rot_emu = int(round(float(edit["rotation"]) * 60000))
                        if rot_emu == 0:
                            xfrm.attrib.pop("rot", None)
                        else:
                            xfrm.set("rot", str(rot_emu))
                    except (TypeError, ValueError):
                        errors.append(f"{label}: rotation が不正です: {edit['rotation']}")
                if edit.get("flip_h") is not None:
                    if edit["flip_h"]:
                        xfrm.set("flipH", "1")
                    else:
                        xfrm.attrib.pop("flipH", None)
                if edit.get("flip_v") is not None:
                    if edit["flip_v"]:
                        xfrm.set("flipV", "1")
                    else:
                        xfrm.attrib.pop("flipV", None)

        # Connector updates
        _pptx_apply_connector_edits(shape, edit, label, errors)

        # Text & alignment updates
        if "text" in edit and edit["text"] is not None:
            if shape.tag == f"{_PPTX_P}sp":
                _pptx_set_shape_text(shape, edit["text"])
            else:
                errors.append(f"{label}: id={shape_id_str} はテキスト図形ではないため text を設定できません。")

        if edit.get("text_align") is not None:
            align_key = str(edit["text_align"]).strip().lower()
            align_val = _PPTX_TEXT_ALIGN_MAP.get(align_key)
            if not align_val:
                errors.append(f"{label}: text_align が不正です: {edit['text_align']}")
            elif shape.tag == f"{_PPTX_P}sp":
                _pptx_set_text_align(shape, align_val)
            else:
                errors.append(f"{label}: id={shape_id_str} はテキスト図形ではありません。")

        if edit.get("vertical_align") is not None:
            valign_key = str(edit["vertical_align"]).strip().lower()
            valign_val = _PPTX_VERTICAL_ALIGN_MAP.get(valign_key)
            if not valign_val:
                errors.append(f"{label}: vertical_align が不正です: {edit['vertical_align']}")
            elif shape.tag == f"{_PPTX_P}sp":
                _tx, body_pr = _pptx_ensure_tx_body(shape)
                body_pr.set("anchor", valign_val)
            else:
                errors.append(f"{label}: id={shape_id_str} はテキスト図形ではありません。")

        if edit.get("style") is not None:
            _pptx_apply_shape_style(shape, edit["style"], label, errors)

    # Re-serialize only modified slides; preserve every other ZIP entry byte-for-byte
    updated_xml = {}
    for slide_path, tree in parsed_slides.items():
        try:
            updated_xml[slide_path] = _LXML.tostring(
                tree, encoding="UTF-8", xml_declaration=True, standalone=True
            )
        except Exception as exc:
            raise ValueError(f"PowerPointファイルの保存に失敗しました: {str(exc)[:120]}")

    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries:
            zf.writestr(name, updated_xml.get(name, content))
    return buf.getvalue(), errors


_PPTX_SLIDE_EDITS_SCHEMA_PROP = {
    "type": "array",
    "description": (
        "PowerPoint(pptx)ファイル用。スライド内の図形・コネクタ（矢印）・テキストを直接編集するリスト。"
        "元のテーマ・背景・書式を維持したまま、指定した項目だけを更新します。座標・サイズの単位は pt（添付時に表示される Slide size / pos / size と同じ単位）です。"
    ),
    "items": {
        "type": "object",
        "properties": {
            "slide": {
                "type": "integer",
                "description": "編集対象のスライド番号（1始まり。[Slide N] の N）。",
            },
            "shape_id": {
                "type": "string",
                "description": "編集対象の図形ID（添付時に表示される [id=54] の 54）。",
            },
            "action": {
                "type": "string",
                "enum": ["update", "delete"],
                "description": "操作。既定は 'update'。'delete' で図形を削除。",
            },
            "left": {"type": "number", "description": "左端の位置（pt）。"},
            "top": {"type": "number", "description": "上端の位置（pt）。"},
            "width": {"type": "number", "description": "幅（pt、0以上）。"},
            "height": {"type": "number", "description": "高さ（pt、0以上）。"},
            "dx": {"type": "number", "description": "現在の左端からの相対移動量（pt）。"},
            "dy": {"type": "number", "description": "現在の上端からの相対移動量（pt）。"},
            "rotation": {"type": "number", "description": "回転角度（度）。"},
            "flip_h": {"type": "boolean", "description": "水平反転。"},
            "flip_v": {"type": "boolean", "description": "垂直反転。"},
            "text": {"type": "string", "description": "図形内の新しいテキスト（改行で段落を分割。既存の文字書式を維持）。"},
            "text_align": {
                "type": "string",
                "enum": ["left", "center", "right", "justify"],
                "description": "テキストの水平配置。",
            },
            "vertical_align": {
                "type": "string",
                "enum": ["top", "middle", "center", "bottom"],
                "description": "図形内テキストの垂直配置（'middle'/'center' で上下中央揃え）。",
            },
            "start_shape_id": {"type": "string", "description": "コネクタ（矢印）の始点を接続する図形ID。"},
            "start_site_idx": {"type": "integer", "description": "コネクタ始点の接続ポイント番号（0=上, 1=左, 2=下, 3=右 が一般的）。"},
            "end_shape_id": {"type": "string", "description": "コネクタ（矢印）の終点を接続する図形ID。"},
            "end_site_idx": {"type": "integer", "description": "コネクタ終点の接続ポイント番号。"},
            "disconnect": {"type": "boolean", "description": "true でコネクタの始点・終点の図形接続を解除し、自由座標にする。"},
            "disconnect_start": {"type": "boolean", "description": "true でコネクタの始点接続のみ解除。"},
            "disconnect_end": {"type": "boolean", "description": "true でコネクタの終点接続のみ解除。"},
            "style": {
                "type": "object",
                "description": (
                    "図形・テキストの書式（指定した項目のみ上書き）。"
                    "font: { bold, italic, strikethrough, underline: 'none'/'single'/'double', color: '#RRGGBB', size: pt, name }, "
                    "fill: { color: '#RRGGBB', fillType: 'solid'/'none' }, "
                    "line: { color: '#RRGGBB', width: pt, none: true/false }, "
                    "margins: { left, right, top, bottom } (pt)。"
                ),
                "properties": {
                    "font": {
                        "type": "object",
                        "properties": {
                            "bold": {"type": "boolean"},
                            "italic": {"type": "boolean"},
                            "strikethrough": {"type": "boolean"},
                            "underline": {"type": "string", "enum": ["none", "single", "double"]},
                            "color": {"type": "string"},
                            "size": {"type": "number"},
                            "name": {"type": "string"},
                        },
                    },
                    "fill": {
                        "type": "object",
                        "properties": {
                            "color": {"type": "string"},
                            "fillType": {"type": "string", "enum": ["solid", "none"]},
                        },
                    },
                    "line": {
                        "type": "object",
                        "properties": {
                            "color": {"type": "string"},
                            "width": {"type": "number"},
                            "none": {"type": "boolean"},
                        },
                    },
                    "margins": {
                        "type": "object",
                        "properties": {
                            "left": {"type": "number"},
                            "right": {"type": "number"},
                            "top": {"type": "number"},
                            "bottom": {"type": "number"},
                        },
                    },
                },
                "additionalProperties": False,
            },
        },
        "required": ["slide", "shape_id"],
    },
}

