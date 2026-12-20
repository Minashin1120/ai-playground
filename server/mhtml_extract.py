"""MHTML (.mhtml / .mht) text extraction helper.

Parses RFC 2557 single-file web archives with the standard library email
parser and BeautifulSoup (html.parser backend).  Embedded images, stylesheets,
scripts, and other binary MIME parts are skipped so chat models receive only
readable page metadata and text.

Loaded into the shared ``app`` namespace by ``_SERVER_PARTS`` immediately
after ``storage.py``.
"""

from email import policy as _email_policy
from email.parser import BytesParser as _EmailBytesParser


_MHTML_MAX_INPUT_BYTES = 100 * 1024 * 1024
_MHTML_METADATA_HEADERS = (
    ("Subject", "Title"),
    ("Snapshot-Content-Location", "URL"),
    ("Content-Location", "URL"),
    ("Date", "Date"),
)
_MHTML_STRIP_TAGS = ("script", "style", "noscript", "template", "svg")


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
