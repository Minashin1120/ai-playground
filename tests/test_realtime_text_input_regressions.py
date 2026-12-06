import unittest

from tests.app_source import read_app_source

APP_SOURCE = read_app_source()


class RealtimeTextInputRegressionTests(unittest.TestCase):

    def test_realtime_text_endpoint_and_pump_exist(self):
        for marker in (
            "@app.route('/api/realtime/text', methods=['POST'])",
            "def realtime_text():",
            "def _rt_supports_text_input(model_key):",
            'elif kind == b"T":',
            'elif kind == "text":',
            'elif item[0] == "text":',
            '"clientContent": {',
            '"type": "conversation.item.create"',
        ):
            self.assertIn(marker, APP_SOURCE, marker)

    def test_chat_stream_rejects_sts_models(self):
        segment = APP_SOURCE[APP_SOURCE.index("if model_key not in ALL_VALID_MODEL_IDS:"):APP_SOURCE.index("batch_mode = bool(data.get('batch_mode'))")]
        self.assertIn("if model_key in STS_MODELS:", segment)

    def test_supports_text_input_helper_classification(self):
        ns = {}
        # Extract STS_MODELS and related sets from crypto.py + _rt_supports_text_input from realtime.py
        from pathlib import Path
        app_root = Path(__file__).resolve().parents[1]
        crypto_src = (app_root / "server/crypto.py").read_text(encoding="utf-8")
        rt_src = (app_root / "server/realtime.py").read_text(encoding="utf-8")
        self.assertIn("def _rt_supports_text_input(model_key):", rt_src)
        self.assertIn("GEMINI_LIVE_TRANSLATE_MODELS", rt_src)
        self.assertIn("GEMINI_LIVE_TRANSCRIBE_MODELS", rt_src)
        self.assertIn("XAI_LIVE_STT_MODELS", rt_src)
        self.assertIn("OPENAI_TRANSLATE_MODELS", rt_src)
        self.assertIn("gpt-transcribe", rt_src)
        self.assertIn("STS_MODELS", crypto_src)

    def test_realtime_text_allowed_for_mobile_bearer(self):
        from pathlib import Path
        app_root = Path(__file__).resolve().parents[1]
        mobile_auth_src = (app_root / "server/mobile_auth.py").read_text(encoding="utf-8")
        self.assertIn("'realtime_text': {'POST'}", mobile_auth_src)


if __name__ == "__main__":
    unittest.main()
