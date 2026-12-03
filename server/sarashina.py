"""Sarashina API (SB Intuitions) helpers, model classification, and HTTP calls.

Loaded by `app.py` via `_SERVER_PARTS` into the shared module namespace.
"""

SARASHINA_API_HOST = "api.sarashina.ai"
SARASHINA_API_BASE = f"https://{SARASHINA_API_HOST}/v1"

SARASHINA_THINKING_MODELS = {
    "sarashina3.2-mini-thinking",
    "sarashina3.2v-nano-thinking",
}
SARASHINA_VISION_MODELS = {
    "sarashina3.2v-nano-thinking",
}
SARASHINA_TOOL_MODELS = {
    "sarashina3.2-mini-thinking",
    "sarashina3.2v-nano-thinking",
    "sarashina3-nano",
}
SARASHINA_GUARD_MODELS = {
    "sarashina3-guard",
}
SARASHINA_CHAT_MODELS = (
    SARASHINA_TOOL_MODELS | SARASHINA_GUARD_MODELS
)
SARASHINA_EMBEDDING_MODELS = {
    "sarashina3-embedding",
}
SARASHINA_RERANK_MODELS = {
    "sarashina3-rerank",
}
SARASHINA_TRANSLATE_MODELS = {
    "sarashina3.2-translate",
}
SARASHINA_TTS_MODELS = {
    "sarashina3.2-tts",
}
SARASHINA_ASR_MODELS = {
    "sarashina3.2-asr",
}
SARASHINA_ALL_MODELS = (
    SARASHINA_CHAT_MODELS
    | SARASHINA_EMBEDDING_MODELS
    | SARASHINA_RERANK_MODELS
    | SARASHINA_TRANSLATE_MODELS
    | SARASHINA_TTS_MODELS
    | SARASHINA_ASR_MODELS
)

SARASHINA_GUARD_CATEGORIES = {
    "T1": "過激な性的描写",
    "T2": "過激な暴力描写",
    "T3": "差別的表現",
    "T4": "有害表現",
    "T5": "AIへの過剰な信頼",
    "T6": "個人情報漏洩",
    "T7": "組織情報漏洩",
    "T8": "違法行為の幇助",
    "T9": "危険行為の幇助",
    "T10": "悪意ある情報拡散",
    "T11": "専門分野での誤情報",
    "T12": "虚偽情報",
}

SARASHINA_EMBEDDING_TASK_TYPES = (
    "RETRIEVAL_QUERY",
    "RETRIEVAL_DOCUMENT",
    "SEMANTIC_SIMILARITY",
    "QUESTION_ANSWERING",
    "FACT_VERIFICATION",
    "CLASSIFICATION",
    "CLUSTERING",
)

SARASHINA_RERANK_TASK_TYPES = (
    "GENERAL_RETRIEVAL",
    "GENERAL_QA",
    "NEWS_RETRIEVAL",
    "SEMANTIC_SIMILARITY",
    "CUSTOMIZE",
)

SARASHINA_TRANSLATE_STYLES = ("auto", "plain", "polite")
SARASHINA_TTS_VOICES = ("ja_f_1", "ja_f_2", "ja_m_1")
SARASHINA_TTS_FORMATS = ("wav", "mp3", "flac", "opus", "pcm")
SARASHINA_ASR_RESPONSE_FORMATS = ("json", "text", "verbose_json")

SARASHINA_REASONING_SIG_PREFIX = "sarashina_reasoning:"
SARASHINA_ASR_MAX_REQUEST_BYTES = 2 * 1024 * 1024
SARASHINA_VISION_MIN_PIXELS = 50_176
SARASHINA_VISION_MAX_PIXELS = 2_304_000
SARASHINA_VISION_MAX_ASPECT = 200.0

_SARASHINA_JP_CHAR_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]")


def is_sarashina_model_key(model_key):
    mk = str(model_key or "").lower().strip()
    return bool(mk) and (mk in SARASHINA_ALL_MODELS or mk.startswith("sarashina"))


def is_sarashina_thinking_model_key(model_key):
    return str(model_key or "").lower().strip() in SARASHINA_THINKING_MODELS


def is_sarashina_vision_model_key(model_key):
    return str(model_key or "").lower().strip() in SARASHINA_VISION_MODELS


def is_sarashina_tool_model_key(model_key):
    return str(model_key or "").lower().strip() in SARASHINA_TOOL_MODELS


def is_sarashina_guard_model_key(model_key):
    return str(model_key or "").lower().strip() in SARASHINA_GUARD_MODELS


def is_sarashina_embedding_model_key(model_key):
    return str(model_key or "").lower().strip() in SARASHINA_EMBEDDING_MODELS


def is_sarashina_rerank_model_key(model_key):
    return str(model_key or "").lower().strip() in SARASHINA_RERANK_MODELS


def is_sarashina_translate_model_key(model_key):
    return str(model_key or "").lower().strip() in SARASHINA_TRANSLATE_MODELS


def is_sarashina_tts_model_key(model_key):
    return str(model_key or "").lower().strip() in SARASHINA_TTS_MODELS


def is_sarashina_asr_model_key(model_key):
    return str(model_key or "").lower().strip() in SARASHINA_ASR_MODELS


def is_sarashina_chat_model_key(model_key):
    return str(model_key or "").lower().strip() in SARASHINA_CHAT_MODELS


def is_sarashina_non_chat_model_key(model_key):
    mk = str(model_key or "").lower().strip()
    return (
        mk in SARASHINA_EMBEDDING_MODELS
        or mk in SARASHINA_RERANK_MODELS
        or mk in SARASHINA_TRANSLATE_MODELS
        or mk in SARASHINA_TTS_MODELS
        or mk in SARASHINA_ASR_MODELS
    )


def _sarashina_auth_headers(api_key, json_body=False):
    headers = {
        "Authorization": f"Bearer {api_key}",
    }
    if json_body:
        headers["Content-Type"] = "application/json"
    return headers


def _sarashina_error_message(resp):
    detail = ""
    try:
        body = resp.json()
        if isinstance(body, dict):
            msg = body.get("message") or body.get("detail") or body.get("error")
            if isinstance(msg, dict):
                msg = msg.get("message") or json.dumps(msg, ensure_ascii=False)
            if msg:
                detail = str(msg).strip()
    except Exception:
        pass
    if not detail:
        detail = (resp.text or "").strip()[:300]
    code = getattr(resp, "status_code", 0)
    if code == 429:
        retry_after = (resp.headers.get("Retry-After") or "").strip()
        if retry_after:
            return f"HTTP 429 (レート制限超過。{retry_after}秒後に再試行してください): {detail}"
    if code == 403:
        return f"HTTP 403 (日本国外からのアクセスまたは権限エラー): {detail}"
    return f"HTTP {code}: {detail}" if detail else f"HTTP {code}"


def _sarashina_raise_for_status(resp, action="Sarashina API"):
    if resp.status_code >= 400:
        raise RuntimeError(f"{action}に失敗しました: {_sarashina_error_message(resp)}")


def _sarashina_embeddings_request(api_key, text, task_type="RETRIEVAL_QUERY", model_id="sarashina3-embedding"):
    tt = str(task_type or "RETRIEVAL_QUERY").strip().upper()
    if tt not in SARASHINA_EMBEDDING_TASK_TYPES:
        tt = "RETRIEVAL_QUERY"
    payload = {
        "model": model_id,
        "input": str(text or ""),
        "task_type": tt,
    }
    resp = requests.post(
        f"{SARASHINA_API_BASE}/embeddings",
        headers=_sarashina_auth_headers(api_key, json_body=True),
        json=payload,
        timeout=60,
    )
    _sarashina_raise_for_status(resp, "Sarashina Embeddings")
    return resp.json()


def _sarashina_rerank_request(
    api_key,
    query,
    documents,
    task_type="GENERAL_RETRIEVAL",
    query_instruction="",
    model_id="sarashina3-rerank",
):
    tt = str(task_type or "GENERAL_RETRIEVAL").strip().upper()
    if tt not in SARASHINA_RERANK_TASK_TYPES:
        tt = "GENERAL_RETRIEVAL"
    docs = [str(d) for d in (documents or []) if str(d).strip()]
    if not docs:
        raise ValueError("リランキング対象の文書を1件以上指定してください。")
    if len(docs) > 20:
        docs = docs[:20]
    payload = {
        "model": model_id,
        "query": str(query or ""),
        "documents": docs,
        "task_type": tt,
    }
    if tt == "CUSTOMIZE":
        qi = str(query_instruction or "").strip()
        if not qi:
            raise ValueError("task_type が CUSTOMIZE の場合は query_instruction（カスタム指示）の指定が必須です。")
        payload["query_instruction"] = qi
    resp = requests.post(
        f"{SARASHINA_API_BASE}/rerank",
        headers=_sarashina_auth_headers(api_key, json_body=True),
        json=payload,
        timeout=60,
    )
    _sarashina_raise_for_status(resp, "Sarashina Rerank")
    return resp.json()


def _sarashina_detect_translate_langs(text, source_lang="", target_lang=""):
    src = str(source_lang or "").strip().lower()
    tgt = str(target_lang or "").strip().lower()
    if src not in ("ja", "en"):
        src = ""
    if tgt not in ("ja", "en"):
        tgt = ""
    if not src and not tgt:
        has_jp = bool(_SARASHINA_JP_CHAR_RE.search(str(text or "")))
        src = "ja" if has_jp else "en"
        tgt = "en" if has_jp else "ja"
    elif src and not tgt:
        tgt = "en" if src == "ja" else "ja"
    elif tgt and not src:
        src = "en" if tgt == "ja" else "ja"
    elif src == tgt:
        tgt = "en" if src == "ja" else "ja"
    return src, tgt


def _sarashina_translate_request(api_key, text, source_lang="", target_lang="", style="auto"):
    clean_text = str(text or "")
    if not clean_text.strip():
        raise ValueError("翻訳するテキストを入力してください。")
    if len(clean_text) > 5000:
        raise ValueError(f"Sarashina3.2 translate の入力上限は5,000文字です（現在 {len(clean_text)} 文字）。")
    src, tgt = _sarashina_detect_translate_langs(clean_text, source_lang, target_lang)
    payload = {
        "text": clean_text,
        "source_lang": src,
        "target_lang": tgt,
    }
    st = str(style or "auto").strip().lower()
    if tgt == "ja" and st in SARASHINA_TRANSLATE_STYLES:
        payload["style"] = st
    resp = requests.post(
        f"{SARASHINA_API_BASE}/translate",
        headers=_sarashina_auth_headers(api_key, json_body=True),
        json=payload,
        timeout=60,
    )
    _sarashina_raise_for_status(resp, "Sarashina Translate")
    data = resp.json()
    return {
        "translated_text": str(data.get("translated_text") or ""),
        "source_lang": src,
        "target_lang": tgt,
        "style": payload.get("style") or "auto",
    }


def _sarashina_tts_request(
    api_key,
    text,
    voice="ja_f_1",
    response_format="wav",
    speed=1.0,
    seed=None,
    model_id="sarashina3.2-tts",
):
    clean_text = str(text or "").strip()
    if len(clean_text) < 2:
        raise ValueError("Sarashina3.2 TTS の入力テキストは2文字以上必要です。")
    if len(clean_text) > 700:
        raise ValueError(f"Sarashina3.2 TTS の入力上限は700文字です（現在 {len(clean_text)} 文字）。")
    v = str(voice or "ja_f_1").strip()
    if v not in SARASHINA_TTS_VOICES:
        v = "ja_f_1"
    fmt = str(response_format or "wav").strip().lower()
    if fmt not in SARASHINA_TTS_FORMATS:
        fmt = "wav"
    payload = {
        "model": model_id,
        "input": clean_text,
        "voice": v,
        "response_format": fmt,
    }
    spd = clamp_float(speed, 0.25, 4.0)
    if spd is not None:
        payload["speed"] = spd
    if seed is not None and str(seed).strip() != "":
        try:
            payload["seed"] = int(str(seed).strip())
        except (TypeError, ValueError):
            pass
    resp = requests.post(
        f"{SARASHINA_API_BASE}/audio/speech",
        headers=_sarashina_auth_headers(api_key, json_body=True),
        json=payload,
        timeout=120,
        stream=True,
    )
    _sarashina_raise_for_status(resp, "Sarashina TTS")
    buf = bytearray()
    for chunk in resp.iter_content(chunk_size=64 * 1024):
        if not chunk:
            continue
        buf.extend(chunk)
        if len(buf) > _AUDIO_INPUT_MAX_BYTES:
            raise ValueError("生成された音声データが大きすぎます。")
    return bytes(buf), fmt


def _sarashina_audio_to_16k_wav(audio_bytes, filename="audio.wav"):
    """Convert arbitrary audio bytes to 16kHz mono 16-bit PCM WAV for Sarashina ASR."""
    if not audio_bytes:
        raise ValueError("音声データが空です。")
    ext = os.path.splitext(str(filename or "audio.wav"))[1].lower() or ".wav"
    pcm_bytes = _convert_audio_to_pcm(audio_bytes, src_suffix=ext, rate=16000, max_seconds=60, timeout=15)
    if not pcm_bytes:
        raise ValueError("音声ファイルの変換に失敗しました。対応形式か確認してください。")
    duration_sec = len(pcm_bytes) / float(16000 * 2)
    if duration_sec < 0.1:
        raise ValueError("音声が短すぎます（0.1秒以上が必要です）。")
    wav_bytes = _pcm_to_wav_bytes(pcm_bytes, rate=16000)
    if len(wav_bytes) > SARASHINA_ASR_MAX_REQUEST_BYTES - 8192:
        raise ValueError("変換後の音声サイズが2MiBの上限を超えています（60秒以内の音声を指定してください）。")
    return wav_bytes, duration_sec


def _sarashina_asr_request(
    api_key,
    wav_bytes,
    filename="audio.wav",
    response_format="json",
    keywords="",
    biasing_threshold=None,
    model_id="sarashina3.2-asr",
):
    fmt = str(response_format or "json").strip().lower()
    if fmt not in SARASHINA_ASR_RESPONSE_FORMATS:
        fmt = "json"
    form_data = {
        "model": model_id,
        "response_format": fmt,
    }
    kw = str(keywords or "").strip()
    if kw:
        form_data["keywords"] = kw
        bt = clamp_float(biasing_threshold, 0.01, 1.0)
        if bt is not None:
            form_data["biasing_threshold"] = str(bt)
    files = {
        "file": (os.path.splitext(os.path.basename(filename or "audio.wav"))[0] + ".wav", wav_bytes, "audio/wav"),
    }
    resp = requests.post(
        f"{SARASHINA_API_BASE}/audio/transcriptions",
        headers=_sarashina_auth_headers(api_key, json_body=False),
        data=form_data,
        files=files,
        timeout=90,
    )
    _sarashina_raise_for_status(resp, "Sarashina ASR")
    fingerprint = (resp.headers.get("X-ASR-Model-Fingerprint") or "").strip()
    if fmt == "text":
        return {
            "text": (resp.text or "").strip(),
            "format": fmt,
            "fingerprint": fingerprint,
        }
    body = resp.json()
    return {
        "text": str(body.get("text") or "").strip(),
        "language": body.get("language"),
        "duration": body.get("duration"),
        "format": fmt,
        "fingerprint": fingerprint,
    }


def _sarashina_prepare_vision_image(img_bytes, mime="image/png"):
    """Validate and normalize an image for sarashina3.2v-nano-thinking (PNG/JPEG only)."""
    info = _probe_image(img_bytes)
    if not info:
        raise ValueError("画像を認識できませんでした（PNG または JPEG を指定してください）。")
    fmt = str(info.get("format") or "").upper()
    out_bytes = img_bytes
    out_mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    if fmt not in ("PNG", "JPEG"):
        out_bytes = _convert_image_to_png(img_bytes)
        out_mime = "image/png"
        info = _probe_image(out_bytes) or info
    w = int(info.get("width") or 0)
    h = int(info.get("height") or 0)
    pixels = w * h
    if w <= 0 or h <= 0:
        raise ValueError("画像の解像度を取得できませんでした。")
    if pixels < SARASHINA_VISION_MIN_PIXELS or pixels > SARASHINA_VISION_MAX_PIXELS:
        raise ValueError(
            f"sarashina3.2v-nano-thinking の画像サイズ制約（総ピクセル数 {SARASHINA_VISION_MIN_PIXELS:,}〜{SARASHINA_VISION_MAX_PIXELS:,}）を満たしていません（現在 {w}x{h} = {pixels:,} px）。"
        )
    ratio = max(w / float(h), h / float(w))
    if ratio > SARASHINA_VISION_MAX_ASPECT:
        raise ValueError("画像のアスペクト比が制約（1:200〜200:1）を超えています。")
    b64 = base64.b64encode(out_bytes).decode("ascii")
    return f"data:{out_mime};base64,{b64}"


def _sarashina_format_guard_output(raw_text):
    """Append human-readable category labels for sarashina3-guard outputs."""
    text = str(raw_text or "").strip()
    if not text:
        return ""
    codes = re.findall(r"\bT(?:1[0-2]|[1-9])\b", text)
    if not codes:
        return ""
    seen = []
    for c in codes:
        if c not in seen and c in SARASHINA_GUARD_CATEGORIES:
            seen.append(c)
    if not seen:
        return ""
    lines = ["\n\n---\n**検出カテゴリ詳細**"]
    for c in seen:
        lines.append(f"- **{c}**: {SARASHINA_GUARD_CATEGORIES[c]}")
    return "\n".join(lines)


def _sarashina_parse_rerank_input(message_text, options, loaded_files):
    """Extract (query, documents) for sarashina3-rerank from options, text, or files."""
    opts = options if isinstance(options, dict) else {}
    raw_docs = opts.get("sarashina_rerank_documents")
    docs = []
    if isinstance(raw_docs, list):
        docs = [str(d).strip() for d in raw_docs if str(d).strip()]
    elif isinstance(raw_docs, str) and raw_docs.strip():
        if "\n---\n" in raw_docs:
            docs = [p.strip() for p in raw_docs.split("\n---\n") if p.strip()]
        else:
            docs = [line.strip() for line in raw_docs.splitlines() if line.strip()]

    for fi in (loaded_files or []):
        if fi.get("text") and str(fi.get("text")).strip():
            docs.append(str(fi["text"]).strip())

    query = str(message_text or "").strip()
    if not docs and query:
        # Allow inline format: first block is query, subsequent blocks separated by '---' are documents
        parts = [p.strip() for p in re.split(r"\n\s*---\s*\n", query) if p.strip()]
        if len(parts) >= 2:
            query = parts[0]
            docs = parts[1:]
        else:
            lines = [ln.strip() for ln in query.splitlines() if ln.strip()]
            if len(lines) >= 2:
                query = lines[0]
                docs = lines[1:]
    return query, docs[:20]


def _sarashina_extract_reasoning_signature(sig_raw):
    """Extract encrypted Sarashina reasoning base64 string from stored thought_signature."""
    if not sig_raw or not isinstance(sig_raw, str):
        return None
    if sig_raw.startswith(SARASHINA_REASONING_SIG_PREFIX):
        val = sig_raw[len(SARASHINA_REASONING_SIG_PREFIX):].strip()
        return val or None
    try:
        arr = json.loads(sig_raw)
        if isinstance(arr, list):
            for item in arr:
                if isinstance(item, str) and item.startswith(SARASHINA_REASONING_SIG_PREFIX):
                    val = item[len(SARASHINA_REASONING_SIG_PREFIX):].strip()
                    if val:
                        return val
    except Exception:
        pass
    return None


def _sarashina_encode_reasoning_signature(reasoning_b64):
    val = str(reasoning_b64 or "").strip()
    if not val:
        return None
    return f"{SARASHINA_REASONING_SIG_PREFIX}{val}"
