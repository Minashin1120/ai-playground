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
CSS_ASSETS = [p for p in (APP_ROOT / "static/css").glob("chat.custom.v4.8.*.css") if ".min." not in p.name]
assert len(CSS_ASSETS) == 1, "Only the latest versioned custom CSS should remain"
CHAT_CSS = CSS_ASSETS[0].read_text(encoding="utf-8")


class AudioChatUnifiedUiRegressionTests(unittest.TestCase):

    def test_voice_studio_setting_backend_backwards_compat(self):
        # Keep DB column, settings API, AI settings and account transfer fields for deployed Android compatibility.
        self.assertIn("voice_studio_ui = db.Column", APP_SOURCE)
        self.assertIn("ensure_user_voice_studio_ui_column", APP_SOURCE)
        self.assertIn("'voice_studio_ui': current_user.voice_studio_ui", APP_SOURCE)
        self.assertIn("if 'voice_studio_ui' in d: current_user.voice_studio_ui = bool(d['voice_studio_ui'])", APP_SOURCE)

    def test_legacy_separate_modals_and_dock_removed(self):
        for removed in (
            'id="voice-studio-modal"',
            'id="lyria-studio-modal"',
            'id="sts-panel"',
            'id="lyria-realtime-studio-bar"',
            'id="set-voice-studio-ui"',
        ):
            self.assertNotIn(removed, CHAT_HTML, removed)

    def test_unified_audio_composer_bar_and_morph_popover_exist(self):
        for elem in (
            'id="audio-composer-wrap"',
            'id="audio-composer-bar"',
            'id="audio-settings-trigger"',
            'id="audio-settings-summary"',
            'id="audio-settings-popover"',
            'id="audio-settings-popover-close"',
            'id="audio-settings-section-sts"',
            'id="audio-settings-section-tts"',
            'id="audio-settings-section-asr"',
            'id="audio-settings-section-lyria"',
            'id="audio-settings-section-lyria-realtime"',
            'id="audio-live-status-bar"',
            'id="lyria-inline-controls"',
            'id="voice-only-bar"',
            'id="sts-mic-btn"',
        ):
            self.assertIn(elem, CHAT_HTML, elem)

    def test_morph_animation_css_present(self):
        for token in (
            ".audio-settings-popover",
            "clip-path: inset(calc(100% - 32px) calc(100% - 32px) 0px 0px round 9999px)",
            "clip-path: inset(0px 0px 0px 0px round 16px)",
            "#input-row.composer-mode-voice-only",
            "#input-row.composer-mode-live-hybrid",
            "#input-row.composer-mode-tts",
            ".live-chat-turn",
        ):
            self.assertIn(token, CHAT_CSS, token)

    def test_unified_js_controllers_and_modality_routing_exist(self):
        for symbol in (
            "const supportsLiveTextInput",
            "const getAudioUiMode",
            "const LiveChatTranscript",
            "window.LiveChatTranscript",
            "const AudioSettingsPopover",
            "window.AudioSettingsPopover",
            "sendTextOrStart",
            "enableMicCapture",
            "sendPromptFromChat",
            "window.sendLyriaRealtimePrompt",
        ):
            self.assertIn(symbol, CHAT_JS, symbol)

    def test_update_sts_ui_keeps_input_row_visible(self):
        segment = CHAT_JS[CHAT_JS.index("function updateStsUi"):CHAT_JS.index("function updateStsOptions")]
        self.assertIn("getAudioUiMode", segment)
        self.assertIn("composer-mode-", segment)
        self.assertNotIn("inputRow.classList.add('hidden')", segment)

    def test_mic_handler_logs_to_chat_transcript(self):
        segment = CHAT_JS[CHAT_JS.index("get('mic-btn').onclick"):]
        self.assertIn("window.VoiceStudio.log('user'", segment)
        self.assertIn("window.VoiceStudio.log('assistant'", segment)
        self.assertIn("enableMicCapture", segment)


if __name__ == "__main__":
    unittest.main()
