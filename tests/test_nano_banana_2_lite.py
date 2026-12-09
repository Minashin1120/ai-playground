from pathlib import Path
import unittest

from tests.chat_template import read_chat_markup

from tests.app_source import compact, read_app_source
APP_ROOT = Path(__file__).resolve().parents[1]
APP_SOURCE = read_app_source()
COMPACT_SOURCE = compact(APP_SOURCE)
CHAT_JS_ASSETS = list((APP_ROOT / "static/js").glob("chat_core.v4.8.*.js"))
assert len(CHAT_JS_ASSETS) == 1, "Only the latest versioned chat core asset should remain"
CHAT_JS = CHAT_JS_ASSETS[0].read_text(encoding="utf-8")
CHAT_HTML = read_chat_markup()
SETUP_HTML = (APP_ROOT / "templates/setup.html").read_text(encoding="utf-8")


class NanoBanana2LiteRegressionTests(unittest.TestCase):
    MODEL_ID = "gemini-3.1-flash-lite-image"

    def test_model_is_registered_across_ui_and_backend(self):
        for source in (APP_SOURCE, CHAT_JS, SETUP_HTML):
            self.assertIn(self.MODEL_ID, source)
        # Welcome quick-start is dynamic (MODELS.implementedAt); model stays in JS definitions.
        self.assertIn('id="welcome-quick-start"', CHAT_HTML)
        self.assertIn(f'id: "{self.MODEL_ID}"', CHAT_JS)
        self.assertIn("implementedAt:", CHAT_JS[CHAT_JS.index(f'id: "{self.MODEL_ID}"'): CHAT_JS.index(f'id: "{self.MODEL_ID}"') + 120])

    def test_lite_routes_to_the_stable_model_id(self):
        route = APP_SOURCE[APP_SOURCE.index(
            'if "gemini-3.1-flash-lite-image" in mk_lower'
        ):]
        self.assertIn('img_model = "gemini-3.1-flash-lite-image"', route[:300])

    def test_lite_supports_only_official_thinking_levels(self):
        self.assertIn(
            'img_model in ("gemini-nano-banana-3", "gemini-nano-banana-2.1", "gemini-3.1-flash-image", '
            '"gemini-3.1-flash-image-preview", "gemini-3.1-flash-lite-image")',
            APP_SOURCE,
        )
        self.assertIn(
            compact('else "minimal" if img_model == "gemini-3.1-flash-lite-image"\n'
                    '                                else "high"'),
            COMPACT_SOURCE,
        )
        self.assertIn("isNanoBanana2Lite", CHAT_JS)
        self.assertIn("['minimal', 'high'].includes(opt.value)", CHAT_JS)

    def test_lite_forces_1k_and_does_not_enable_search(self):
        self.assertIn(
            compact('if img_model == "gemini-3.1-flash-lite-image":\n'
                    '                            # Nano Banana 2 Lite supports 1K output only.\n'
                    '                            image_cfg_kwargs["image_size"] = "1K"'),
            COMPACT_SOURCE,
        )
        self.assertIn(
            'if img_model != "gemini-3.1-flash-lite-image" and '
            "options.get('enable_search') and nb3_task not in (\"UPSCALE\", \"SVG_LAYERING\")",
            APP_SOURCE,
        )
        self.assertIn("searchChk.disabled = true", CHAT_JS)
        self.assertIn(
            "!model.includes('tts') && !isOcr && !isNanoBanana2Lite",
            CHAT_JS,
        )

    def test_thought_parts_are_not_published_as_final_images(self):
        self.assertIn(
            compact('if bool(getattr(_part, "thought", False)):\n'
                    "                                        continue"),
            COMPACT_SOURCE,
        )

    def test_all_fourteen_aspect_ratios_are_available(self):
        for ratio in (
            "1:1", "1:4", "1:8", "2:3", "3:2", "3:4", "4:1",
            "4:3", "4:5", "5:4", "8:1", "9:16", "16:9", "21:9",
        ):
            self.assertIn(f'<option value="{ratio}">', CHAT_HTML)


if __name__ == "__main__":
    unittest.main()
