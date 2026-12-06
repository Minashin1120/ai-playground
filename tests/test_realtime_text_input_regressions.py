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
        self.assertIn("'gemini_session': {'POST'}", mobile_auth_src)
        self.assertIn("'save_sts_direct': {'POST'}", mobile_auth_src)

    def test_all_gemini_live_models_use_direct_on_web(self):
        from pathlib import Path
        app_root = Path(__file__).resolve().parents[1]
        models_js = (app_root / "static/js/chat_core_parts/chat_core.part09_models.js").read_text(encoding="utf-8")
        start = models_js.index("const isGeminiLiveModel = () => {")
        end = models_js.index("};", start)
        block = models_js[start:end]
        for model_id in (
            "gemini-2.5-flash-native-audio-preview-12-2025",
            "gemini-3.1-flash-live-preview",
            "gemini-3.8-live",
            "gemini-3.8-live-extended-thinking",
            "gemini-3.5-live-translate-preview",
            "gemini-3.5-transcribe-live",
        ):
            self.assertIn(model_id, block)

    def test_direct_gemini_save_and_web_interim_interrupted_handling(self):
        from pathlib import Path
        app_root = Path(__file__).resolve().parents[1]
        routes_src = (app_root / "server/routes_realtime.py").read_text(encoding="utf-8")
        self.assertIn("return jsonify({'status': 'ok', 'thread_id': t.public_id})", routes_src)
        rt_js = (app_root / "static/js/chat_core_parts/chat_core.part17_realtimevoicesession.js").read_text(encoding="utf-8")
        self.assertIn("sc.interimInputTranscription", rt_js)
        self.assertIn("sc.interrupted", rt_js)


if __name__ == "__main__":
    unittest.main()
