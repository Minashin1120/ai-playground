from pathlib import Path
import unittest

from tests.chat_template import read_chat_markup

from tests.app_source import read_app_source
APP_ROOT = Path(__file__).resolve().parents[1]
APP_SOURCE = read_app_source()
CHAT_JS_ASSETS = list((APP_ROOT / "static/js").glob("chat_core.v4.8.*.js"))
assert len(CHAT_JS_ASSETS) == 1, "Only the latest versioned chat core asset should remain"
CHAT_JS = CHAT_JS_ASSETS[0].read_text(encoding="utf-8")
CHAT_HTML = read_chat_markup()
SETUP_HTML = (APP_ROOT / "templates/setup.html").read_text(encoding="utf-8")


class GeminiLatestModelsRegressionTests(unittest.TestCase):
    def test_latest_gemini_models_are_registered_across_ui_and_backend(self):
        self.assertIn('id="welcome-quick-start"', CHAT_HTML)
        for model_id in (
            "gemini-4-neon",
            "gemini-4-hydrogen",
            "gemini-4-carbon",
            "gemini-4-argon",
            "gemini-3.8-flash",
            "gemini-3.7-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
        ):
            self.assertIn(model_id, APP_SOURCE)
            self.assertIn(model_id, CHAT_JS)
            self.assertIn(model_id, SETUP_HTML)
            self.assertIn(f'implementedAt:', CHAT_JS[CHAT_JS.index(f'id: "{model_id}"'): CHAT_JS.index(f'id: "{model_id}"') + 120])

    def test_gemini_4_argon_is_treated_as_gemini_3_or_later(self):
        self.assertIn('or "gemini-4" in model_key', APP_SOURCE)
        self.assertIn("model.includes('gemini-4')", CHAT_JS)
        self.assertIn('elif "gemini-4-argon" in model_key', APP_SOURCE)

    def test_gemini_4_neon_routes_to_its_own_model_id(self):
        self.assertIn('elif "gemini-4-neon" in model_key', APP_SOURCE)
        self.assertIn('rm = "gemini-4-neon"', APP_SOURCE)
        self.assertIn(
            'rm == "gemini-4-neon" and lvl not in ("low", "medium", "high", "xhigh")',
            APP_SOURCE,
        )

    def test_gemini_4_hydrogen_and_carbon_route_to_their_own_model_ids(self):
        for model_id in ("gemini-4-hydrogen", "gemini-4-carbon"):
            self.assertIn(f'elif "{model_id}" in model_key', APP_SOURCE)
            self.assertIn(f'rm = "{model_id}"', APP_SOURCE)

    def test_latest_gemini_routing_precedes_flash_substring_match(self):
        self.assertIn('if "gemini-3.8-flash" in model_key', APP_SOURCE)
        route = APP_SOURCE[APP_SOURCE.index('if "gemini-3.8-flash" in model_key'):]
        self.assertLess(
            route.index('if "gemini-3.8-flash" in model_key'),
            route.index('elif "gemini-3.7-flash" in model_key'),
        )
        self.assertLess(
            route.index('elif "gemini-3.7-flash" in model_key'),
            route.index('elif "gemini-3.5-flash-lite" in model_key'),
        )
        self.assertLess(
            route.index('elif "gemini-3.5-flash-lite" in model_key'),
            route.index('elif "gemini-3.5-flash" in model_key'),
        )

    def test_latest_models_omit_deprecated_sampling_parameters(self):
        self.assertIn(
            'conf = {} if is_latest_flash else {\'temperature\': 0.7}',
            APP_SOURCE,
        )
        self.assertIn(
            'rm in ("gemini-4-neon", "gemini-4-helium", "gemini-4-hydrogen", "gemini-4-carbon", "gemini-4-argon", "gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite")',
            APP_SOURCE,
        )

    def test_thinking_levels_follow_official_model_constraints(self):
        self.assertIn(
            'rm == "gemini-4-hydrogen" and lvl not in ("low", "medium", "high", "xhigh")',
            APP_SOURCE,
        )
        self.assertIn(
            'rm in ("gemini-4-carbon", "gemini-4-argon") and lvl not in ("low", "medium", "high")',
            APP_SOURCE,
        )
        self.assertIn("model === 'gemini-4-argon'", CHAT_JS)
        self.assertIn("model === 'gemini-4-carbon'", CHAT_JS)
        self.assertIn("model === 'gemini-4-hydrogen'", CHAT_JS)
        self.assertIn("model === 'gemini-4-neon'", CHAT_JS)
        self.assertIn("'xhigh'", CHAT_JS)
        self.assertIn(
            'rm == "gemini-3.8-flash" and lvl not in ("low", "medium", "high")',
            APP_SOURCE,
        )
        self.assertIn(
            'rm == "gemini-3.7-flash" and lvl not in ("low", "medium", "high")',
            APP_SOURCE,
        )
        self.assertIn(
            'rm == "gemini-3.6-flash" and lvl not in ("medium", "high")',
            APP_SOURCE,
        )
        self.assertIn(
            'rm == "gemini-3.5-flash-lite" and lvl not in '
            '("minimal", "medium", "high")',
            APP_SOURCE,
        )
        self.assertIn("model === 'gemini-3.6-flash'", CHAT_JS)
        self.assertIn("model === 'gemini-3.8-flash'", CHAT_JS)
        self.assertIn("model === 'gemini-3.5-flash-lite'", CHAT_JS)

    def test_stable_flash_lite_is_active_and_preview_is_kept_but_hidden(self):
        stable_at = CHAT_JS.index('{ id: "gemini-3.1-flash-lite"')
        self.assertIn('name: "Gemini 3.1 Flash-Lite"', CHAT_JS[stable_at:stable_at + 220])
        self.assertNotIn(
            "deprecated: true",
            CHAT_JS[stable_at:stable_at + 400],
        )
        definition_at = CHAT_JS.index('{ id: "gemini-3.1-flash-lite-preview"')
        self.assertIn(
            'name: "Gemini 3.1 Flash-Lite Preview"',
            CHAT_JS[definition_at:definition_at + 220],
        )
        self.assertIn(
            "deprecated: true",
            CHAT_JS[definition_at:definition_at + 400],
        )
        self.assertIn("gemini-3.1-flash-lite-preview", APP_SOURCE)
        self.assertNotIn("gemini-3.1-flash-lite-preview", SETUP_HTML)
        self.assertIn(
            "UPDATE user SET default_model='gemini-3.1-flash-lite'",
            APP_SOURCE,
        )
        self.assertIn(
            "UPDATE user SET last_model='gemini-3.1-flash-lite'",
            APP_SOURCE,
        )

    def test_stable_flash_lite_routes_before_retired_preview(self):
        route = APP_SOURCE[APP_SOURCE.index(
            'elif model_key == "gemini-3.1-flash-lite"'
        ):]
        self.assertLess(
            route.index('elif model_key == "gemini-3.1-flash-lite"'),
            route.index('elif "gemini-3.1-flash-lite-preview" in model_key'),
        )

    def test_verified_models_show_agentic_view_badge(self):
        for model_id in (
            "gemini-4-neon",
            "gemini-4-hydrogen",
            "gemini-4-carbon",
            "gemini-4-argon",
            "gemini-3.8-flash",
            "gemini-3.7-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
        ):
            definition_at = CHAT_JS.index(f'{{ id: "{model_id}"')
            self.assertIn(
                "agenticView: true",
                CHAT_JS[definition_at:definition_at + 500],
                model_id,
            )

        unsupported_at = CHAT_JS.index('{ id: "gemini-2.5-flash-lite"')
        self.assertNotIn(
            "agenticView: true",
            CHAT_JS[unsupported_at:unsupported_at + 500],
        )
        self.assertIn("const agenticViewHtml = m.agenticView", CHAT_JS)
        self.assertIn(">Agentic View</span>", CHAT_JS)
        self.assertIn("m.agenticView ? 'agentic view' : ''", CHAT_JS)
