import json
from pathlib import Path
import unittest

from tests.app_source import compact, read_app_source
from tests.chat_template import read_chat_markup

APP_ROOT = Path(__file__).resolve().parents[1]
APP_SOURCE = read_app_source()
COMPACT_SOURCE = compact(APP_SOURCE)
CHAT_JS_ASSETS = list((APP_ROOT / "static/js").glob("chat_core.v4.8.*.js"))
assert len(CHAT_JS_ASSETS) == 1, "Only the latest versioned chat core asset should remain"
CHAT_JS = CHAT_JS_ASSETS[0].read_text(encoding="utf-8")
CHAT_HTML = read_chat_markup()
SETUP_HTML = (APP_ROOT / "templates/setup.html").read_text(encoding="utf-8")
PRICING = json.loads((APP_ROOT / "static/model_pricing.json").read_text(encoding="utf-8"))


class NanoBanana3RegressionTests(unittest.TestCase):
    MODEL_ID = "gemini-nano-banana-3"

    def test_model_is_registered_across_web_server_and_pricing(self):
        for source in (APP_SOURCE, CHAT_JS, SETUP_HTML):
            self.assertIn(self.MODEL_ID, source)
        self.assertIn(f'id: "{self.MODEL_ID}"', CHAT_JS)
        entry = PRICING["models"].get(self.MODEL_ID)
        self.assertIsNotNone(entry)
        self.assertEqual(entry["provider"], "google")
        self.assertEqual(entry["input"], 1.5)
        self.assertEqual(entry["output"], 7.5)
        self.assertEqual(entry["image_output"], 30.0)
        self.assertEqual(entry["batch_multiplier"], 0.5)
        self.assertEqual(entry["image_per_image"]["1k"], 0.0336)
        self.assertEqual(entry["image_per_image"]["2k"], 0.0504)
        self.assertEqual(entry["image_per_image"]["4k"], 0.113)
        self.assertEqual(entry["image_per_image"]["8k"], 0.3402)

    def test_ui_exposes_nb3_8k_background_format_and_task_controls(self):
        for elem_id in (
            'id="gemini-image-task"',
            'id="gemini-image-background"',
            'id="gemini-image-format"',
            'id="gemini-image-custom-size"',
            'id="gemini-image-search"',
            'id="modal-gemini-image-task"',
            'id="modal-gemini-image-background"',
            'id="modal-gemini-image-format"',
            'id="modal-gemini-image-custom-size"',
            'id="modal-gemini-image-search"',
        ):
            self.assertIn(elem_id, CHAT_HTML)
        self.assertIn('<option value="8K" data-nb3-only="1">8K</option>', CHAT_HTML)
        self.assertIn('<option value="custom" data-nb3-only="1">Custom (WxH)</option>', CHAT_HTML)
        self.assertIn('<option value="transparent">Transparent (PNG)</option>', CHAT_HTML)
        self.assertIn('<option value="upscale">Upscale (2K/4K/8K)</option>', CHAT_HTML)
        self.assertIn('<option value="svg_layering">Layered SVG</option>', CHAT_HTML)

    def test_server_supports_nb3_features_and_keeps_multi_image_outputs(self):
        self.assertIn('if mk_lower == "gemini-nano-banana-3":', APP_SOURCE)
        self.assertIn('size_allowed = {"1K", "2K", "4K", "8K"} if is_nb3 else {"1K", "2K", "4K"}', APP_SOURCE)
        self.assertIn('"image/svg+xml": "svg"', APP_SOURCE)
        self.assertIn('"referenceType": "BASE_IMAGE"', APP_SOURCE)
        self.assertIn('"referenceType": "MASK"', APP_SOURCE)
        self.assertIn('nb3_task == "UPSCALE"', APP_SOURCE)
        self.assertIn('nb3_task == "SVG_LAYERING"', APP_SOURCE)
        self.assertIn('gemini_image_custom_size', APP_SOURCE)
        self.assertIn('re.fullmatch(r"(\\d{2,5})\\s*[xX×]\\s*(\\d{2,5})", custom_raw)', APP_SOURCE)
        self.assertIn('types.SearchTypes(', APP_SOURCE)
        self.assertIn('types.ImageSearch()', APP_SOURCE)
        self.assertIn('8KへのDirect Upsamplingには2K以上の入力画像が必要です', APP_SOURCE)
        self.assertIn("resolution=(img_res if img_res in ('1k', '2k', '4k', '8k') else '1k')", APP_SOURCE)
        # Nano Banana 3 must NOT collapse multi-layer / multi-object / SVG+PNG outputs.
        self.assertIn(
            'keep_only_last_image=(img_model in ("gemini-nano-banana-2.1", "gemini-3.1-flash-image", '
            '"gemini-3.1-flash-image-preview", "gemini-3.1-flash-lite-image"))',
            APP_SOURCE,
        )

    def test_model_usage_allows_8k_resolution(self):
        self.assertIn("'1k', '2k', '4k', '8k'", APP_SOURCE)

    def test_android_direct_and_options_have_nb3_parity(self):
        direct = (APP_ROOT / "android/app/src/main/java/com/minashin1120/aiplayground/data/direct/GeminiDirect.kt").read_text(encoding="utf-8")
        gen_opts = (APP_ROOT / "android/app/src/main/java/com/minashin1120/aiplayground/data/GenerationOptions.kt").read_text(encoding="utf-8")
        rules = (APP_ROOT / "android/app/src/main/java/com/minashin1120/aiplayground/data/ComposerRules.kt").read_text(encoding="utf-8")
        for token in ('NANO_BANANA_3 = "gemini-nano-banana-3"', '"8K"', '"BASE_IMAGE"', '"MASK"', '"UPSCALE"', '"SVG_LAYERING"', '"image/svg+xml" -> "svg"',
                      'gemini_image_custom_size', 'nb3CustomSize', '"searchTypes"', '"imageSearch"'):
            self.assertIn(token, direct)
        for token in ('"gemini_image_task"', '"gemini_image_background"', '"gemini_image_format"', '"8K"', 'Nano Banana 3 入力目安',
                      'gemini_image_custom_size', 'gemini_image_search', 'Custom (WxH)'):
            self.assertIn(token, gen_opts)
        compression = (APP_ROOT / "android/app/src/main/java/com/minashin1120/aiplayground/ui/CompressionDialog.kt").read_text(encoding="utf-8")
        for token in ('gemini_image_custom_size', 'gemini_image_search', 'Custom (WxH)', 'Image search grounding'):
            self.assertIn(token, compression)
        self.assertIn('val isNb3 = ml == "gemini-nano-banana-3"', rules)


if __name__ == "__main__":
    unittest.main()
