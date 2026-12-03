"""Unit tests for Sarashina (SB Intuitions) models, helpers, and API clients."""

import io
import json
import struct
import zlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import app as app_module


def _make_minimal_png(width, height):
    """Build a valid PNG byte sequence of given dimensions without Pillow."""
    def _chunk(ctype, data):
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\x00\x00\x00" * width for _ in range(height))
    idat = zlib.compress(raw, level=1)
    return sig + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


ALL_SARASHINA_MODELS = [
    "sarashina3.2-mini-thinking",
    "sarashina3.2v-nano-thinking",
    "sarashina3-nano",
    "sarashina3-guard",
    "sarashina3-embedding",
    "sarashina3-rerank",
    "sarashina3.2-translate",
    "sarashina3.2-tts",
    "sarashina3.2-asr",
]


def test_all_sarashina_models_registered_and_classified():
    for model_id in ALL_SARASHINA_MODELS:
        assert model_id in app_module.ALL_VALID_MODEL_IDS
        assert app_module.is_sarashina_model_key(model_id)
        assert app_module.get_model_api_provider(model_id) == "sarashina"

    assert app_module.is_sarashina_thinking_model_key("sarashina3.2-mini-thinking")
    assert app_module.is_sarashina_thinking_model_key("sarashina3.2v-nano-thinking")
    assert not app_module.is_sarashina_thinking_model_key("sarashina3-nano")

    assert app_module.is_sarashina_vision_model_key("sarashina3.2v-nano-thinking")
    assert not app_module.is_sarashina_vision_model_key("sarashina3.2-mini-thinking")

    assert app_module.is_sarashina_tool_model_key("sarashina3.2-mini-thinking")
    assert app_module.is_sarashina_tool_model_key("sarashina3.2v-nano-thinking")
    assert app_module.is_sarashina_tool_model_key("sarashina3-nano")
    assert not app_module.is_sarashina_tool_model_key("sarashina3-guard")

    assert app_module.is_sarashina_guard_model_key("sarashina3-guard")
    assert app_module.is_sarashina_embedding_model_key("sarashina3-embedding")
    assert app_module.is_sarashina_rerank_model_key("sarashina3-rerank")
    assert app_module.is_sarashina_translate_model_key("sarashina3.2-translate")
    assert app_module.is_sarashina_tts_model_key("sarashina3.2-tts")
    assert app_module.is_sarashina_asr_model_key("sarashina3.2-asr")

    assert "sarashina3.2-asr" in app_module.VALID_STT_MODELS
    assert app_module._mobile_model_mode("sarashina3-embedding") == "embedding"
    assert app_module._mobile_model_mode("sarashina3.2-tts") == "tts"
    assert app_module._mobile_model_mode("sarashina3.2-asr") == "transcription"
    assert app_module._mobile_model_mode("sarashina3.2-mini-thinking") == "chat"


def test_sarashina_guard_category_formatting():
    assert app_module._sarashina_format_guard_output("安全") == ""
    out = app_module._sarashina_format_guard_output("有害\nT8, T9")
    assert "T8" in out and "違法行為の幇助" in out
    assert "T9" in out and "危険行為の幇助" in out


def test_sarashina_translate_lang_detection_and_request():
    assert app_module._sarashina_detect_translate_langs("こんにちは世界") == ("ja", "en")
    assert app_module._sarashina_detect_translate_langs("Hello world") == ("en", "ja")
    assert app_module._sarashina_detect_translate_langs("Hello", "en", "en") == ("en", "ja")

    fake_resp = MagicMock(status_code=200)
    fake_resp.json.return_value = {"translated_text": "結果は来週発表される。"}
    with patch.object(app_module.requests, "post", return_value=fake_resp) as mock_post:
        res = app_module._sarashina_translate_request(
            "test-key", "The results will be published next week.", source_lang="en", target_lang="ja", style="plain"
        )
        assert res["translated_text"] == "結果は来週発表される。"
        sent_json = mock_post.call_args.kwargs["json"]
        assert sent_json["source_lang"] == "en"
        assert sent_json["target_lang"] == "ja"
        assert sent_json["style"] == "plain"

    with pytest.raises(ValueError):
        app_module._sarashina_translate_request("test-key", "a" * 5001)


def test_sarashina_rerank_parsing_and_customize_validation():
    q, docs = app_module._sarashina_parse_rerank_input(
        "Sarashinaとは？\n---\n文書A\n---\n文書B", {}, []
    )
    assert q == "Sarashinaとは？"
    assert docs == ["文書A", "文書B"]

    with pytest.raises(ValueError):
        app_module._sarashina_rerank_request(
            "test-key", "query", ["doc1"], task_type="CUSTOMIZE", query_instruction=""
        )

    fake_resp = MagicMock(status_code=200)
    fake_resp.json.return_value = {
        "data": [{"result": [{"document_id": 1, "score": 0.99}, {"document_id": 0, "score": 0.50}]}],
        "usage": {"prompt_tokens": 42},
    }
    with patch.object(app_module.requests, "post", return_value=fake_resp) as mock_post:
        res = app_module._sarashina_rerank_request(
            "test-key", "q", ["d0", "d1"], task_type="CUSTOMIZE", query_instruction="学術優先"
        )
        assert res["data"][0]["result"][0]["document_id"] == 1
        sent = mock_post.call_args.kwargs["json"]
        assert sent["query_instruction"] == "学術優先"


def test_sarashina_embeddings_and_tts_validation():
    fake_resp = MagicMock(status_code=200)
    fake_resp.json.return_value = {"data": [{"embedding": [0.1, 0.2]}], "usage": {"prompt_tokens": 5}}
    with patch.object(app_module.requests, "post", return_value=fake_resp) as mock_post:
        res = app_module._sarashina_embeddings_request("k", "テスト", task_type="RETRIEVAL_DOCUMENT")
        assert len(res["data"][0]["embedding"]) == 2
        assert mock_post.call_args.kwargs["json"]["task_type"] == "RETRIEVAL_DOCUMENT"

    with pytest.raises(ValueError):
        app_module._sarashina_tts_request("k", "あ")
    with pytest.raises(ValueError):
        app_module._sarashina_tts_request("k", "あ" * 701)

    fake_tts = MagicMock(status_code=200)
    fake_tts.iter_content.return_value = [b"RIFF....WAVE"]
    with patch.object(app_module.requests, "post", return_value=fake_tts) as mock_post:
        raw, fmt = app_module._sarashina_tts_request(
            "k", "こんにちは", voice="ja_m_1", response_format="mp3", speed=1.25, seed=42
        )
        assert raw == b"RIFF....WAVE"
        assert fmt == "mp3"
        sent = mock_post.call_args.kwargs["json"]
        assert sent["voice"] == "ja_m_1"
        assert sent["speed"] == 1.25
        assert sent["seed"] == 42


def test_sarashina_asr_request_and_reasoning_signature_roundtrip():
    fake_asr = MagicMock(status_code=200, headers={"X-ASR-Model-Fingerprint": "fp-123"})
    fake_asr.json.return_value = {"text": "音声認識テスト", "language": "ja", "duration": 2.5}
    with patch.object(app_module.requests, "post", return_value=fake_asr) as mock_post:
        res = app_module._sarashina_asr_request(
            "k", b"RIFFWAV", filename="clip.wav", response_format="verbose_json",
            keywords="Sarashina,音声認識", biasing_threshold=0.3
        )
        assert res["text"] == "音声認識テスト"
        assert res["fingerprint"] == "fp-123"
        assert mock_post.call_args.kwargs["data"]["keywords"] == "Sarashina,音声認識"
        assert mock_post.call_args.kwargs["data"]["biasing_threshold"] == "0.3"

    enc = app_module._sarashina_encode_reasoning_signature("Y2lwaGVydGV4dA==")
    assert app_module._sarashina_extract_reasoning_signature(enc) == "Y2lwaGVydGV4dA=="
    assert app_module._sarashina_extract_reasoning_signature(json.dumps([enc])) == "Y2lwaGVydGV4dA=="


def test_sarashina_vision_image_constraints():
    # Too small (10x10 = 100 px < 50,176)
    small_png = _make_minimal_png(10, 10)
    with pytest.raises(ValueError):
        app_module._sarashina_prepare_vision_image(small_png, "image/png")

    # Valid (256x256 = 65,536 px)
    ok_png = _make_minimal_png(256, 256)
    data_url = app_module._sarashina_prepare_vision_image(ok_png, "image/png")
    assert data_url.startswith("data:image/png;base64,")
