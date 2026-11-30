"""Regression tests for Gemini manual function-calling model part sanitization.

When Gemini built-in code execution and custom function tools (e.g.
``create_file``) run together on Gemini 3, the first round can return
``inline_data`` (Blob) or ``file_data`` (FileData) parts with ``display_name``
populated.  Echoing those parts verbatim into the next round's ``contents``
causes ``google-genai``'s Gemini Developer API converter to raise
``ValueError('display_name parameter is not supported in Gemini API.')``.
"""
import pathlib
import unittest

from google.genai import models as gmodels
from google.genai import types

import app as app_module

APP_ROOT = pathlib.Path(__file__).resolve().parents[1]


class GeminiManualFunctionModelPartSanitizeTests(unittest.TestCase):
    def test_inline_data_display_name_is_stripped_and_serializes_for_gemini_api(self):
        orig = types.Part(
            inline_data=types.Blob(
                data=b"\x89PNG\r\n",
                mime_type="image/png",
                display_name="enhanced.png",
            ),
            thought_signature=b"sig-1",
        )
        # Confirm the SDK rejects the unsanitized part on Gemini Developer API.
        with self.assertRaisesRegex(ValueError, "display_name parameter is not supported"):
            gmodels._Content_to_mldev(
                types.Content(role="model", parts=[orig]).model_dump(exclude_none=True)
            )

        sanitized = app_module._sanitize_gemini_model_part_for_request(orig)
        self.assertIsNot(sanitized, orig)
        self.assertIsNone(sanitized.inline_data.display_name)
        self.assertEqual(sanitized.inline_data.mime_type, "image/png")
        self.assertEqual(sanitized.inline_data.data, b"\x89PNG\r\n")
        self.assertEqual(sanitized.thought_signature, b"sig-1")
        # Original part remains intact for downstream stream consumers.
        self.assertEqual(orig.inline_data.display_name, "enhanced.png")

        # Sanitized content now passes Gemini Developer API conversion cleanly.
        converted = gmodels._Content_to_mldev(
            types.Content(role="model", parts=[sanitized]).model_dump(exclude_none=True)
        )
        self.assertEqual(converted["role"], "model")

    def test_file_data_display_name_is_stripped_and_serializes_for_gemini_api(self):
        orig = types.Part(
            file_data=types.FileData(
                file_uri="https://generativelanguage.googleapis.com/v1beta/files/abc",
                mime_type="application/pdf",
                display_name="report.pdf",
            )
        )
        with self.assertRaisesRegex(ValueError, "display_name parameter is not supported"):
            gmodels._Content_to_mldev(
                types.Content(role="model", parts=[orig]).model_dump(exclude_none=True)
            )

        sanitized = app_module._sanitize_gemini_model_part_for_request(orig)
        self.assertIsNone(sanitized.file_data.display_name)
        self.assertEqual(orig.file_data.display_name, "report.pdf")
        converted = gmodels._Content_to_mldev(
            types.Content(role="model", parts=[sanitized]).model_dump(exclude_none=True)
        )
        self.assertEqual(converted["role"], "model")

    def test_dict_part_strips_snake_and_camel_display_name_without_mutating(self):
        orig = {
            "inlineData": {
                "mimeType": "image/png",
                "data": "AQID",
                "displayName": "chart.png",
            },
            "file_data": {
                "file_uri": "https://example.com/x",
                "display_name": "x.pdf",
            },
        }
        sanitized = app_module._sanitize_gemini_model_part_for_request(orig)
        self.assertIsNot(sanitized, orig)
        self.assertNotIn("displayName", sanitized["inlineData"])
        self.assertNotIn("display_name", sanitized["file_data"])
        self.assertEqual(orig["inlineData"]["displayName"], "chart.png")
        self.assertEqual(orig["file_data"]["display_name"], "x.pdf")

    def test_part_without_display_name_is_returned_unchanged(self):
        orig = types.Part(text="hello")
        self.assertIs(app_module._sanitize_gemini_model_part_for_request(orig), orig)

    def test_manual_function_stream_uses_sanitizer(self):
        src = (APP_ROOT / "server" / "background_stream_gemini_chat.py").read_text(encoding="utf-8")
        self.assertIn(
            "sanitized_part = _sanitize_gemini_model_part_for_request(part)",
            src,
        )
        self.assertIn("model_parts.append(sanitized_part)", src)


if __name__ == "__main__":
    unittest.main()
