"""Regression tests for OpenAI inline file_data data-URL formatting."""
from pathlib import Path
import ast
import base64
import unittest


APP_ROOT = Path(__file__).resolve().parents[1]
OPENAI_STREAM = APP_ROOT / "server" / "background_stream_openai.py"
OPENAI_SEARCH_STREAM = APP_ROOT / "server" / "background_stream_openai_search.py"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def _load_inline_file_helper():
    source = OPENAI_STREAM.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(OPENAI_STREAM))
    func_node = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_openai_inline_file_data_url"
    )
    mod = ast.Module(body=[func_node], type_ignores=[])
    scope = {"base64": base64}
    exec(compile(mod, str(OPENAI_STREAM), "exec"), scope)
    return scope["_openai_inline_file_data_url"]


class OpenAIInlineFileDataRegressionTests(unittest.TestCase):
    def test_docx_pdf_and_text_use_data_url_prefix(self):
        helper = _load_inline_file_helper()
        raw = b"PK\x03\x04dummy-docx-bytes"
        expected_b64 = base64.b64encode(raw).decode("ascii")

        url, mime = helper({"is_docx": True, "mime": DOCX_MIME}, raw)
        self.assertEqual(mime, DOCX_MIME)
        self.assertEqual(url, f"data:{DOCX_MIME};base64,{expected_b64}")

        url_fallback, mime_fallback = helper({"is_docx": True}, raw)
        self.assertEqual(mime_fallback, DOCX_MIME)
        self.assertEqual(url_fallback, f"data:{DOCX_MIME};base64,{expected_b64}")

        pdf_raw = b"%PDF-1.4\n"
        pdf_url, pdf_mime = helper({"is_pdf": True}, pdf_raw)
        self.assertEqual(pdf_mime, "application/pdf")
        self.assertEqual(pdf_url, "data:application/pdf;base64," + base64.b64encode(pdf_raw).decode("ascii"))

        txt_raw = b"hello"
        txt_url, txt_mime = helper({"is_text": True, "mime": "text/plain; charset=utf-8"}, txt_raw)
        self.assertEqual(txt_mime, "text/plain")
        self.assertEqual(txt_url, "data:text/plain;base64," + base64.b64encode(txt_raw).decode("ascii"))

    def test_openai_branches_use_data_url_helper_for_inline_file_data(self):
        for path in (OPENAI_STREAM, OPENAI_SEARCH_STREAM):
            src = path.read_text(encoding="utf-8")
            self.assertIn("_openai_inline_file_data_url(fi, f_bytes)", src)
            self.assertIn('"file_data": file_data_url', src)
            self.assertNotIn('"file_data": b64', src)


if __name__ == "__main__":
    unittest.main()
