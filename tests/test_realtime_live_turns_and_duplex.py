import asyncio
import base64
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import app as target


class _FakeWs:
    def __init__(self, incoming=None):
        self.sent = []
        self._incoming = list(incoming or [])

    async def send(self, payload):
        self.sent.append(payload)

    async def recv(self):
        if not self._incoming:
            raise target.websockets.exceptions.ConnectionClosedOK(None, None)
        item = self._incoming.pop(0)
        return json.dumps(item) if isinstance(item, dict) else item


def _make_session(provider, model_key, params=None):
    norm = target._normalize_rt_params(provider, model_key, params or {})
    return target.RtSession("rt_test_duplex", 1, model_key, "test-key", norm)


class GptLiveFullDuplexAndTurnsTests(unittest.TestCase):
    def test_gpt_live_overlapping_speech_uses_timeline_gaps(self):
        session = _make_session("openai", "gpt-live-1")
        ws = _FakeWs([
            # User speaks sentence 1 across two deltas while assistant backchannels "Sure"
            {"type": "session.input_transcript.delta", "delta": "I'd like", "start_ms": 1000, "end_ms": 1300},
            {"type": "session.output_transcript.delta", "delta": "Sure", "start_ms": 1200, "end_ms": 1400},
            {"type": "session.input_transcript.delta", "delta": " to change my booking", "start_ms": 1300, "end_ms": 1800},
            # After a >1.5s pause, user starts a second distinct turn and assistant replies
            {"type": "session.input_transcript.delta", "delta": "Make it Friday.", "start_ms": 4000, "end_ms": 4600},
            {"type": "session.output_transcript.delta", "delta": "Updated to Friday.", "start_ms": 4700, "end_ms": 5300},
            {"type": "session.usage.updated", "usage": {"seconds": 6}},
            {"type": "session.closed", "reason": "close_requested", "usage": {"seconds": 7}},
        ])
        asyncio.run(target._rt_openai_live_receive_loop(session, ws))
        turns = [(t["role"], t["text"]) for t in session.dialogue_turns]
        self.assertEqual(
            turns,
            [
                ("user", "I'd like to change my booking"),
                ("assistant", "Sure"),
                ("user", "Make it Friday."),
                ("assistant", "Updated to Friday."),
            ],
        )
        self.assertEqual(session.live_usage_seconds, 7.0)
        transcript_events = [e for e in session.pending if e.get("type") == "transcript"]
        self.assertTrue(all(e.get("turn_id") for e in transcript_events))

    def test_gpt_live_send_loop_alignment_mute_and_commentary_text(self):
        session = _make_session("openai", "gpt-live-1")
        # Odd-length PCM16 chunks must carry trailing byte to keep even 16-bit samples.
        session.audio_in.put(("audio", b"\x01\x02\x03"))
        session.audio_in.put(("audio", b"\x04\x05\x06"))
        session.audio_in.put(("mute", True))
        session.audio_in.put(("mute", False))
        session.audio_in.put(("text", "hello live"))
        session.audio_in.put(("commit",))
        ws = _FakeWs()

        async def run():
            task = asyncio.ensure_future(target._rt_openai_live_send_loop(session, ws))
            await asyncio.sleep(0.15)
            session.stop_event.set()
            await task

        asyncio.run(run())
        parsed = [json.loads(m) for m in ws.sent]
        self.assertEqual(
            [m["type"] for m in parsed],
            [
                "session.input_audio.append",
                "session.input_audio.append",
                "session.input_audio.mute",
                "session.input_audio.unmute",
                "session.commentary.append",
                "session.close",
            ],
        )
        first_pcm = base64.b64decode(parsed[0]["audio"])
        second_pcm = base64.b64decode(parsed[1]["audio"])
        self.assertEqual(first_pcm, b"\x01\x02")
        self.assertEqual(second_pcm, b"\x03\x04\x05\x06")
        self.assertIsNone(parsed[4]["delegation_id"])
        self.assertEqual(parsed[4]["content"], "hello live")

    def test_collect_saveable_turns_splits_conversational_and_keeps_stt_single(self):
        conv = _make_session("openai", "gpt-live-1")
        u1 = target._rt_new_turn(conv, "user", source="voice")
        u1["text"] = "こんにちは"
        a1 = target._rt_new_turn(conv, "assistant")
        a1["text"] = "こんにちは！"
        u2 = target._rt_new_turn(conv, "user", source="voice")
        u2["text"] = "元気？"
        a2 = target._rt_new_turn(conv, "assistant")
        a2["text"] = "元気ですよ。"
        saved = target._rt_collect_saveable_turns(conv)
        self.assertEqual([(t["role"], t["text"]) for t in saved], [
            ("user", "こんにちは"),
            ("assistant", "こんにちは！"),
            ("user", "元気？"),
            ("assistant", "元気ですよ。"),
        ])

        stt = _make_session("xai", "grok-voice-transcribe-2.0")
        self.assertEqual(target._rt_collect_saveable_turns(stt), [])

    def test_full_duplex_classification_and_mute_route_registered(self):
        self.assertTrue(target._rt_is_full_duplex_model("gpt-live-1"))
        self.assertFalse(target._rt_is_full_duplex_model("gpt-realtime-2"))
        routes_src = (APP_ROOT / "server" / "routes_realtime.py").read_text(encoding="utf-8")
        mobile_src = (APP_ROOT / "server" / "mobile_auth.py").read_text(encoding="utf-8")
        self.assertIn("@app.route('/api/realtime/mute', methods=['POST'])", routes_src)
        self.assertIn("'full_duplex': _rt_is_full_duplex_model(model_key)", routes_src)
        self.assertIn("'realtime_mute': {'POST'}", mobile_src)

    def test_web_per_turn_bubbles_duplex_aec_and_inline_audio_present(self):
        p17 = (APP_ROOT / "static" / "js" / "chat_core_parts" / "chat_core.part17_realtimevoicesession.js").read_text(encoding="utf-8")
        p18 = (APP_ROOT / "static" / "js" / "chat_core_parts" / "chat_core.part18_stopsilencemonitorrest.js").read_text(encoding="utf-8")
        p19 = (APP_ROOT / "static" / "js" / "chat_core_parts" / "chat_core.part19_handlestreammessage.js").read_text(encoding="utf-8")
        p24 = (APP_ROOT / "static" / "js" / "chat_core_parts" / "chat_core.part24_updatesearchbox.js").read_text(encoding="utf-8")
        self.assertIn("flush()", p17)
        self.assertIn("toggleMicMute()", p18)
        self.assertIn("/api/realtime/mute", p18)
        self.assertIn("upsertTurn", p19)
        self.assertIn("audio.echoCancellation = true", p19)
        self.assertIn("inlineAudioExts", p24)

    def test_gpt_live_simultaneous_translation_config_and_auto_notice(self):
        self.assertIn("gpt_live_translate", target.AUTO_SYSTEM_PROMPT_NOTICE_KEYS)
        self.assertIn("gpt_live_translate", target.AUTO_SYSTEM_PROMPT_NOTICE_DEFAULTS)
        self.assertIn("{{target_language}}", target.AUTO_SYSTEM_PROMPT_NOTICE_GPT_LIVE_TRANSLATE)

        rendered = target._render_gpt_live_translate_notice(
            target.AUTO_SYSTEM_PROMPT_NOTICE_GPT_LIVE_TRANSLATE, "en"
        )
        self.assertIn("English ONLY.", rendered)
        self.assertIn("<|SpawnThinking|>", rendered)
        self.assertNotIn("{{target_language}}", rendered)

        rendered_zh = target._render_gpt_live_translate_notice(
            target.AUTO_SYSTEM_PROMPT_NOTICE_GPT_LIVE_TRANSLATE, "zh-CN"
        )
        self.assertIn("Simplified Chinese ONLY.", rendered_zh)

        params = target._normalize_rt_params("openai", "gpt-live-1", {
            "voice": "harema",
            "live_mode": "translate",
            "target_lang": "en",
        })
        self.assertEqual(params["live_mode"], "translate")
        self.assertEqual(params["target_lang"], "en")

        with patch.object(
            target,
            "get_user_auto_system_prompt_notices_config",
            return_value={"gpt_live_translate": {"enabled": True, "text": target.AUTO_SYSTEM_PROMPT_NOTICE_GPT_LIVE_TRANSLATE}},
        ):
            enabled_instructions = target._rt_resolve_openai_live_instructions(object(), {}, params)
        self.assertIn("English ONLY.", enabled_instructions)

        with patch.object(
            target,
            "get_user_auto_system_prompt_notices_config",
            return_value={"gpt_live_translate": {"enabled": False, "text": target.AUTO_SYSTEM_PROMPT_NOTICE_GPT_LIVE_TRANSLATE}},
        ):
            disabled_instructions = target._rt_resolve_openai_live_instructions(object(), {}, params)
        self.assertEqual(disabled_instructions, "")

        params["instructions"] = enabled_instructions
        tr_session = target.RtSession("rt_test_tr", 1, "gpt-live-1", "test-key", params)
        tr_cfg = target._rt_openai_live_session_config(tr_session)
        self.assertEqual(tr_cfg["delegation"], {"type": "client"})
        self.assertEqual(tr_cfg["audio"]["output"]["voice"], "harema")
        self.assertIn("English ONLY.", tr_cfg["instructions"])

        conv_session = _make_session("openai", "gpt-live-1", {"live_mode": "bogus"})
        self.assertEqual(conv_session.params["live_mode"], "conversation")
        conv_cfg = target._rt_openai_live_session_config(conv_session)
        self.assertEqual(conv_cfg["delegation"]["type"], "responses")
        self.assertNotIn("instructions", conv_cfg)

    def test_gpt_live_audio_before_transcript_reuses_assistant_turn(self):
        session = _make_session("openai", "gpt-live-1")
        ws = _FakeWs([
            {"type": "session.input_transcript.delta", "delta": "こんにちは", "start_ms": 0, "end_ms": 500},
            {"type": "session.output_audio.delta", "delta": base64.b64encode(b"\x01\x02" * 600).decode("ascii")},
            {"type": "session.output_transcript.delta", "delta": "Hello", "start_ms": 400, "end_ms": 900},
            {"type": "session.closed", "reason": "close_requested"},
        ])
        asyncio.run(target._rt_openai_live_receive_loop(session, ws))
        self.assertEqual([(t["role"], t["text"]) for t in session.dialogue_turns], [
            ("user", "こんにちは"),
            ("assistant", "Hello"),
        ])
        self.assertGreater(len(session.dialogue_turns[1]["audio"]), 0)

    def test_web_and_android_expose_gpt_live_translate_controls_and_notice(self):
        panels = (APP_ROOT / "templates" / "chat" / "composer_panels.html").read_text(encoding="utf-8")
        p10 = (APP_ROOT / "static" / "js" / "chat_core_parts" / "chat_core.part10_updatestsoptions.js").read_text(encoding="utf-8")
        p13 = (APP_ROOT / "static" / "js" / "chat_core_parts" / "chat_core.part13_importfileselection.js").read_text(encoding="utf-8")
        p17 = (APP_ROOT / "static" / "js" / "chat_core_parts" / "chat_core.part17_realtimevoicesession.js").read_text(encoding="utf-8")
        models_kt = (APP_ROOT / "android" / "app" / "src" / "main" / "java" / "com" / "minashin1120" / "aiplayground" / "data" / "Models.kt").read_text(encoding="utf-8")
        studio_kt = (APP_ROOT / "android" / "app" / "src" / "main" / "java" / "com" / "minashin1120" / "aiplayground" / "ui" / "RealtimeStudio.kt").read_text(encoding="utf-8")
        self.assertIn('id="sts-live-mode"', panels)
        self.assertIn("sts-live-mode", p10)
        self.assertIn("'gpt_live_translate'", p13)
        self.assertIn("live_mode:", p17)
        self.assertIn('"gpt_live_translate"', models_kt)
        self.assertIn("isOpenAiLiveTranslate", studio_kt)


if __name__ == "__main__":
    unittest.main()
