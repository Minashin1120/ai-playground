"""MHTML (.mhtml / .mht) text extraction helper.

Parses RFC 2557 single-file web archives with the standard library email
parser and BeautifulSoup (html.parser backend).  Embedded images, stylesheets,
scripts, and other binary MIME parts are skipped so chat models receive only
readable page metadata and text.

Loaded into the shared ``app`` namespace by ``_SERVER_PARTS`` immediately
after ``storage.py``.
"""

from base64 import b64encode as _b64encode
from email import policy as _email_policy
from email.parser import BytesParser as _EmailBytesParser
import html as _html_mod
import re as _re
from urllib.parse import unquote as _url_unquote, urljoin as _url_join, urlsplit as _url_split


_MHTML_MAX_INPUT_BYTES = 100 * 1024 * 1024
_MHTML_METADATA_HEADERS = (
    ("Subject", "Title"),
    ("Snapshot-Content-Location", "URL"),
    ("Content-Location", "URL"),
    ("Date", "Date"),
)
_MHTML_STRIP_TAGS = ("script", "style", "noscript", "template", "svg")
_MHTML_PREVIEW_STRIP_TAGS = (
    "script", "iframe", "frame", "frameset", "object", "embed", "applet", "base", "noscript",
)
_MHTML_PREVIEW_RESOURCE_PREFIXES = ("image/", "font/", "audio/", "video/")
_MHTML_PREVIEW_RESOURCE_TYPES = {
    "text/css",
    "application/font-woff",
    "application/font-woff2",
    "application/x-font-woff",
    "application/x-font-ttf",
    "application/x-font-otf",
    "application/vnd.ms-fontobject",
    "application/octet-stream",
}
_MHTML_CSS_URL_RE = _re.compile(r"url\(\s*(['\"]?)([^'\"()]+?)\1\s*\)", _re.IGNORECASE)
_MHTML_CSS_IMPORT_RE = _re.compile(
    r"@import\s+(?:url\(\s*(['\"]?)([^'\"()]+?)\1\s*\)|(['\"])([^'\"]+?)\3)[^;]*;",
    _re.IGNORECASE,
)


def _decode_mhtml_part_bytes(raw_bytes, charset):
    if not raw_bytes:
        return ""
    if charset:
        try:
            return raw_bytes.decode(charset, errors="replace")
        except LookupError:
            pass
        except Exception:
            pass
    decoded = _decode_text_bytes_for_prompt(raw_bytes)
    if decoded is not None:
        return decoded
    return raw_bytes.decode("utf-8", errors="replace")


def _extract_visible_text_from_html(html_text):
    from bs4 import BeautifulSoup, Comment

    soup = BeautifulSoup(html_text, "html.parser")
    page_title = ""
    title_tag = soup.find("title")
    if title_tag is not None:
        page_title = " ".join(title_tag.get_text(" ", strip=True).split())
    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()
    for tag_name in _MHTML_STRIP_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()
    body = soup.body if soup.body is not None else soup
    raw_text = body.get_text("\n")
    cleaned_lines = []
    prev_blank = False
    for line in raw_text.splitlines():
        stripped = " ".join(line.split())
        if not stripped:
            if cleaned_lines and not prev_blank:
                cleaned_lines.append("")
                prev_blank = True
            continue
        cleaned_lines.append(stripped)
        prev_blank = False
    while cleaned_lines and not cleaned_lines[-1]:
        cleaned_lines.pop()
    return page_title, "\n".join(cleaned_lines)


def _normalize_mhtml_plain_text(text):
    cleaned_lines = []
    prev_blank = False
    for line in (text or "").splitlines():
        stripped = line.rstrip()
        if not stripped.strip():
            if cleaned_lines and not prev_blank:
                cleaned_lines.append("")
                prev_blank = True
            continue
        cleaned_lines.append(stripped)
        prev_blank = False
    while cleaned_lines and not cleaned_lines[-1]:
        cleaned_lines.pop()
    return "\n".join(cleaned_lines)


def _extract_text_from_mhtml(data, max_parts=500, max_chars=2_000_000):
    """Extract metadata and readable page text from a .mhtml / .mht archive.

    Returns ``None`` when the bytes are empty, oversized, or cannot be parsed
    safely.
    """
    if not data or len(data) > _MHTML_MAX_INPUT_BYTES:
        return None
    if max_chars <= 0:
        return ""
    try:
        msg = _EmailBytesParser(policy=_email_policy.default).parsebytes(data)
        metadata_lines = []
        seen_url = False
        has_title_header = False
        for header_name, label in _MHTML_METADATA_HEADERS:
            raw_val = msg.get(header_name)
            if not raw_val:
                continue
            val = " ".join(str(raw_val).split())
            if not val:
                continue
            if label == "URL":
                if seen_url:
                    continue
                seen_url = True
            if label == "Title":
                has_title_header = True
            metadata_lines.append(f"{label}: {val}")

        html_sections = []
        plain_sections = []
        html_titles = []
        part_count = 0

        parts = msg.walk() if msg.is_multipart() else [msg]
        for part in parts:
            part_count += 1
            if part_count > max_parts:
                break
            if part.is_multipart():
                continue
            content_type = (part.get_content_type() or "").lower()
            if content_type not in ("text/html", "text/plain"):
                continue
            payload = part.get_payload(decode=True)
            if payload is None:
                raw_payload = part.get_payload()
                if isinstance(raw_payload, str):
                    payload = raw_payload.encode("utf-8", errors="replace")
            if not payload:
                continue
            charset = part.get_content_charset()
            decoded = _decode_mhtml_part_bytes(payload, charset)
            if not decoded:
                continue
            if content_type == "text/html":
                title_text, body_text = _extract_visible_text_from_html(decoded)
                if title_text and title_text not in html_titles:
                    html_titles.append(title_text)
                if body_text:
                    html_sections.append(body_text)
            else:
                plain_text = _normalize_mhtml_plain_text(decoded)
                if plain_text:
                    plain_sections.append(plain_text)

        if not has_title_header and html_titles:
            metadata_lines.insert(0, f"Title: {html_titles[0]}")

        sections = html_sections if html_sections else plain_sections
        output_parts = []
        if metadata_lines:
            output_parts.append("\n".join(metadata_lines))
        if sections:
            output_parts.append("\n\n".join(sections))
        combined = "\n\n".join(output_parts).strip()
        if not combined:
            return ""
        return combined[:max_chars]
    except Exception as exc:
        try:
            log_force(f"MHTML extract failed: {type(exc).__name__}: {str(exc)[:120]}")
        except Exception:
            pass
        return None


def _mhtml_normalize_ref(value):
    raw = str(value or "").strip()
    if not raw:
        return ""
    if raw.lower().startswith("cid:"):
        cid = raw[4:].strip().strip("<>").lower()
        return f"cid:{cid}" if cid else ""
    parts = _url_split(raw)
    cleaned = f"{parts.scheme.lower()}://{parts.netloc.lower()}{parts.path}" if parts.scheme else parts.path
    if parts.query:
        cleaned = f"{cleaned}?{parts.query}"
    return cleaned


def _mhtml_is_dangerous_url(value):
    raw = "".join(str(value or "").split()).lower()
    if not raw:
        return False
    if raw.startswith(("javascript:", "vbscript:", "livescript:", "mocha:")):
        return True
    if raw.startswith("data:") and not raw.startswith(("data:image/", "data:font/", "data:audio/", "data:video/")):
        return True
    return False


def _mhtml_lookup_resource(ref, base_url, resources_by_key):
    raw = str(ref or "").strip()
    if not raw or raw.startswith("#") or raw.lower().startswith("data:"):
        return None
    candidates = []
    if raw.lower().startswith("cid:"):
        cid_key = _mhtml_normalize_ref(raw)
        if cid_key:
            candidates.append(cid_key)
    else:
        candidates.append(raw)
        norm = _mhtml_normalize_ref(raw)
        if norm:
            candidates.append(norm)
        if base_url:
            try:
                joined = _url_join(base_url, raw)
                candidates.append(joined)
                joined_norm = _mhtml_normalize_ref(joined)
                if joined_norm:
                    candidates.append(joined_norm)
            except Exception:
                pass
        no_query = raw.split("#", 1)[0].split("?", 1)[0]
        if no_query:
            candidates.append(no_query)
            candidates.append(_url_unquote(no_query))
    for key in candidates:
        entry = resources_by_key.get(key)
        if entry is not None:
            return entry
    return None


def _mhtml_build_data_uri(mime, payload):
    safe_mime = str(mime or "application/octet-stream").split(";", 1)[0].strip().lower() or "application/octet-stream"
    return f"data:{safe_mime};base64,{_b64encode(payload).decode('ascii')}"


def _mhtml_rewrite_css_urls(css_text, base_url, resources_by_key):
    if not css_text:
        return ""

    def _replace_import(match):
        ref = match.group(2) or match.group(4) or ""
        entry = _mhtml_lookup_resource(ref, base_url, resources_by_key)
        if entry and entry[0] == "text/css":
            nested = _decode_mhtml_part_bytes(entry[1], entry[2])
            return _mhtml_rewrite_css_urls(nested, entry[3] or base_url, resources_by_key)
        return ""

    text = _MHTML_CSS_IMPORT_RE.sub(_replace_import, css_text)

    def _replace_url(match):
        ref = (match.group(2) or "").strip()
        if not ref or ref.startswith("#"):
            return match.group(0)
        if ref.lower().startswith("data:"):
            return "url('')" if _mhtml_is_dangerous_url(ref) else match.group(0)
        if _mhtml_is_dangerous_url(ref):
            return "url('')"
        entry = _mhtml_lookup_resource(ref, base_url, resources_by_key)
        if entry is None:
            return "url('')"
        mime, payload, _charset, _loc = entry
        if mime == "text/css":
            return "url('')"
        return f"url('{_mhtml_build_data_uri(mime, payload)}')"

    return _MHTML_CSS_URL_RE.sub(_replace_url, text)


def _mhtml_rewrite_srcset(srcset_value, base_url, resources_by_key):
    out = []
    for item in str(srcset_value or "").split(","):
        part = item.strip()
        if not part:
            continue
        pieces = part.split(None, 1)
        url_ref = pieces[0]
        descriptor = f" {pieces[1]}" if len(pieces) > 1 else ""
        entry = _mhtml_lookup_resource(url_ref, base_url, resources_by_key)
        if entry is not None and entry[0] != "text/css":
            out.append(f"{_mhtml_build_data_uri(entry[0], entry[1])}{descriptor}")
        elif url_ref.lower().startswith("data:") and not _mhtml_is_dangerous_url(url_ref):
            out.append(f"{url_ref}{descriptor}")
    return ", ".join(out)


def _mhtml_guess_resource_mime(part, location):
    ctype = (part.get_content_type() or "").lower()
    if ctype and ctype != "application/octet-stream":
        return ctype
    lower_loc = str(location or "").split("?", 1)[0].split("#", 1)[0].lower()
    for ext, mime in (
        (".png", "image/png"),
        (".jpg", "image/jpeg"),
        (".jpeg", "image/jpeg"),
        (".gif", "image/gif"),
        (".webp", "image/webp"),
        (".svg", "image/svg+xml"),
        (".ico", "image/x-icon"),
        (".bmp", "image/bmp"),
        (".css", "text/css"),
        (".woff2", "font/woff2"),
        (".woff", "font/woff"),
        (".ttf", "font/ttf"),
        (".otf", "font/otf"),
    ):
        if lower_loc.endswith(ext):
            return mime
    return ctype or "application/octet-stream"


def _render_mhtml_preview_html(
    data,
    max_parts=500,
    max_resource_bytes=8 * 1024 * 1024,
    max_total_resource_bytes=20 * 1024 * 1024,
    max_html_chars=5_000_000,
):
    """Render a sanitized self-contained HTML preview document from .mhtml/.mht bytes.

    Scripts, frames, event handlers, and external resource references are stripped;
    embedded CSS/images/fonts are inlined as data URIs when within size limits.
    Returns ``None`` when the input is empty, oversized, or cannot be parsed.
    """
    if not data or len(data) > _MHTML_MAX_INPUT_BYTES:
        return None
    try:
        from bs4 import BeautifulSoup

        msg = _EmailBytesParser(policy=_email_policy.default).parsebytes(data)
        top_url = str(msg.get("Snapshot-Content-Location") or msg.get("Content-Location") or "").strip()
        top_title = " ".join(str(msg.get("Subject") or "").split()).strip()

        main_html = None
        main_html_base = top_url
        plain_fallback = None
        resources_by_key = {}
        total_resource_bytes = 0
        part_count = 0

        parts = msg.walk() if msg.is_multipart() else [msg]
        for part in parts:
            part_count += 1
            if part_count > max_parts:
                break
            if part.is_multipart():
                continue
            payload = part.get_payload(decode=True)
            if payload is None:
                raw_payload = part.get_payload()
                if isinstance(raw_payload, str):
                    payload = raw_payload.encode("utf-8", errors="replace")
            if not payload:
                continue

            location = str(part.get("Content-Location") or "").strip()
            content_id = str(part.get("Content-ID") or "").strip().strip("<>")
            charset = part.get_content_charset()
            ctype = _mhtml_guess_resource_mime(part, location)

            if ctype == "text/html" and main_html is None:
                decoded = _decode_mhtml_part_bytes(payload, charset)
                if decoded:
                    main_html = decoded[:max_html_chars]
                    main_html_base = location or top_url
                continue
            if ctype == "text/plain" and plain_fallback is None:
                decoded = _decode_mhtml_part_bytes(payload, charset)
                if decoded:
                    plain_fallback = decoded[:max_html_chars]
                continue

            is_resource = (
                ctype.startswith(_MHTML_PREVIEW_RESOURCE_PREFIXES)
                or ctype in _MHTML_PREVIEW_RESOURCE_TYPES
            )
            if not is_resource:
                continue
            if len(payload) > max_resource_bytes or (total_resource_bytes + len(payload)) > max_total_resource_bytes:
                continue
            total_resource_bytes += len(payload)
            entry = (ctype, payload, charset, location or top_url)
            if content_id:
                resources_by_key[f"cid:{content_id.lower()}"] = entry
            if location:
                resources_by_key[location] = entry
                norm_loc = _mhtml_normalize_ref(location)
                if norm_loc:
                    resources_by_key[norm_loc] = entry
                no_query = location.split("#", 1)[0].split("?", 1)[0]
                if no_query:
                    resources_by_key.setdefault(no_query, entry)
                    resources_by_key.setdefault(_url_unquote(no_query), entry)

        if main_html is None:
            if plain_fallback is None:
                return (
                    "<!doctype html><html><head><meta charset=\"utf-8\">"
                    "<meta name=\"referrer\" content=\"no-referrer\">"
                    "<style>body{font-family:system-ui,sans-serif;padding:24px;color:#334155;background:#f8fafc}</style>"
                    "</head><body><p>プレビュー可能な本文が見つかりませんでした。</p></body></html>"
                )
            title_html = _html_mod.escape(top_title or "MHTML Preview")
            body_html = _html_mod.escape(plain_fallback)
            return (
                f"<!doctype html><html><head><meta charset=\"utf-8\">"
                f"<meta name=\"referrer\" content=\"no-referrer\">"
                f"<title>{title_html}</title>"
                f"<style>body{{margin:0;padding:16px;font:13px/1.6 ui-monospace,monospace;background:#fff;color:#0f172a}}"
                f"pre{{white-space:pre-wrap;word-break:break-word;margin:0}}</style>"
                f"</head><body><pre>{body_html}</pre></body></html>"
            )

        soup = BeautifulSoup(main_html, "html.parser")
        for tag_name in _MHTML_PREVIEW_STRIP_TAGS:
            for tag in soup.find_all(tag_name):
                tag.decompose()

        for meta in soup.find_all("meta"):
            http_equiv = str(meta.get("http-equiv") or "").strip().lower()
            if http_equiv in ("refresh", "content-security-policy", "set-cookie", "x-ua-compatible"):
                meta.decompose()

        for style_tag in soup.find_all("style"):
            css_content = style_tag.string or style_tag.get_text() or ""
            style_tag.string = _mhtml_rewrite_css_urls(css_content, main_html_base, resources_by_key)

        for link_tag in list(soup.find_all("link")):
            rel_vals = [str(r).lower() for r in (link_tag.get("rel") or [])]
            href = str(link_tag.get("href") or "").strip()
            if "stylesheet" in rel_vals:
                entry = _mhtml_lookup_resource(href, main_html_base, resources_by_key)
                if entry and entry[0] == "text/css":
                    css_text = _decode_mhtml_part_bytes(entry[1], entry[2])
                    rewritten = _mhtml_rewrite_css_urls(css_text, entry[3] or main_html_base, resources_by_key)
                    new_style = soup.new_tag("style")
                    new_style.string = rewritten
                    link_tag.replace_with(new_style)
                else:
                    link_tag.decompose()
            else:
                link_tag.decompose()

        for tag in soup.find_all(True):
            for attr_name in list(tag.attrs.keys()):
                lower_attr = attr_name.lower()
                if lower_attr.startswith("on") or lower_attr in ("srcdoc", "formaction"):
                    del tag.attrs[attr_name]
                    continue
                val = tag.get(attr_name)
                if isinstance(val, list):
                    continue
                str_val = str(val or "")
                if lower_attr == "style":
                    tag.attrs[attr_name] = _mhtml_rewrite_css_urls(str_val, main_html_base, resources_by_key)
                elif lower_attr in ("src", "poster", "background", "data"):
                    if _mhtml_is_dangerous_url(str_val):
                        del tag.attrs[attr_name]
                    elif not str_val.lower().startswith("data:"):
                        entry = _mhtml_lookup_resource(str_val, main_html_base, resources_by_key)
                        if entry is not None and entry[0] != "text/css":
                            tag.attrs[attr_name] = _mhtml_build_data_uri(entry[0], entry[1])
                        elif tag.name in ("img", "source", "audio", "video"):
                            del tag.attrs[attr_name]
                elif lower_attr == "srcset":
                    rewritten_srcset = _mhtml_rewrite_srcset(str_val, main_html_base, resources_by_key)
                    if rewritten_srcset:
                        tag.attrs[attr_name] = rewritten_srcset
                    else:
                        del tag.attrs[attr_name]
                elif lower_attr in ("href", "xlink:href", "action"):
                    if _mhtml_is_dangerous_url(str_val):
                        tag.attrs[attr_name] = "#"
                    elif lower_attr in ("href", "xlink:href") and tag.name in ("image", "use"):
                        entry = _mhtml_lookup_resource(str_val, main_html_base, resources_by_key)
                        if entry is not None and entry[0] != "text/css":
                            tag.attrs[attr_name] = _mhtml_build_data_uri(entry[0], entry[1])

        if soup.head is not None:
            referrer_meta = soup.new_tag("meta", attrs={"name": "referrer", "content": "no-referrer"})
            charset_meta = soup.new_tag("meta", attrs={"charset": "utf-8"})
            soup.head.insert(0, referrer_meta)
            soup.head.insert(0, charset_meta)
            if top_title and not soup.head.find("title"):
                title_tag = soup.new_tag("title")
                title_tag.string = top_title
                soup.head.append(title_tag)
            return str(soup)

        title_html = _html_mod.escape(top_title or "MHTML Preview")
        return (
            f"<!doctype html><html><head><meta charset=\"utf-8\">"
            f"<meta name=\"referrer\" content=\"no-referrer\">"
            f"<title>{title_html}</title></head><body>{str(soup)}</body></html>"
        )
    except Exception as exc:
        try:
            log_force(f"MHTML preview render failed: {type(exc).__name__}: {str(exc)[:120]}")
        except Exception:
            pass
        return None
