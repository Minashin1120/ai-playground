# =============================================================================
# True real-time STS sessions (OpenAI Realtime / Grok Voice / Gemini Live)
# -----------------------------------------------------------------------------
# Server-held WebSocket sessions.  The browser streams microphone PCM over HTTP,
# the server relays it to the provider WebSocket in real time, and the provider's
# audio + transcripts stream back to the browser over SSE.  Provider-side VAD
# (or Gemini's natural turn handling) drives automatic turn-taking, so the user
# can talk continuously and hear the model reply while speaking.
#
# gunicorn runs several worker processes, so the HTTP requests of one session
# (start / audio / stream / commit / save) can land on different workers.  The
# worker that handled /start owns the provider WebSocket; every other request
# talks to it through Redis:
#   rt:meta:<sid>  hash  user_id / status        (any worker: ownership check)
#   rt:in:<sid>    list  A<pcm> audio, C commit, X cancel, F<json> save
#   rt:ev:<sid>    list  JSON events for the SSE stream
#   rt:res:<sid>   list  JSON result of the save request
# =============================================================================
RT_SESSIONS = {}                 # sessions owned by this worker process
RT_SESSIONS_LOCK = threading.Lock()
RT_MAX_SESSION_SECONDS = 15 * 60
RT_SESSION_TTL_SECONDS = 30 * 60
RT_BRIDGE_TTL_SECONDS = RT_MAX_SESSION_SECONDS + RT_SESSION_TTL_SECONDS
RT_AUDIO_POST_MAX = 1 << 20
RT_PCM_CAP = 512 * 1024 * 1024
RT_SAVE_WAIT_SECONDS = 45
# Trailing silence appended on stop so provider server VAD closes the last turn
# (input_audio_buffer.commit is rejected while server VAD is enabled on xAI).
RT_STOP_SILENCE_SECONDS = 1.5

# OpenAI Realtime GA: user speech is transcribed only when input transcription
# is configured on the session.
OPENAI_RT_INPUT_TRANSCRIPTION_MODEL = "gpt-4o-mini-transcribe"
OPENAI_TRANSLATE_MODELS = {"gpt-realtime-translate"}
OPENAI_TRANSLATE_TRANSCRIPTION_MODEL = "gpt-realtime-whisper"
# Reasoning Realtime models accept session.reasoning.effort.
OPENAI_RT_REASONING_MODELS = {"gpt-realtime-2", "gpt-realtime-2.1", "gpt-realtime-2.1-mini"}
OPENAI_RT_REASONING_EFFORTS = ("minimal", "low", "medium", "high", "xhigh")
# GPT-Live: full-duplex voice on /v1/live/sessions with Responses delegation.
OPENAI_LIVE_MODELS = {"gpt-live-1", "gpt-live-1.1", "gpt-live-1.2"}
OPENAI_LIVE_SPEECH_EAGERNESS_MODELS = {"gpt-live-1.1", "gpt-live-1.2"}
OPENAI_LIVE_SPEECH_EAGERNESS_VALUES = ("low", "medium", "high")
OPENAI_LIVE_DELEGATION_MODEL = "gpt-5.6-luna"
OPENAI_LIVE_MODES = ("conversation", "translate")

GEMINI_LIVE_TRANSLATE_MODELS = {"gemini-3.5-live-translate-preview"}
GEMINI_LIVE_TRANSCRIBE_MODELS = {"gemini-3.5-transcribe-live"}
# Vertex AI exposes the native-audio Live model under its GA id.
GEMINI_VERTEX_LIVE_MODEL_ALIASES = {
    "gemini-2.5-flash-native-audio-preview-12-2025": "gemini-live-2.5-flash-native-audio",
}
GEMINI_VERTEX_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]
# Live Translate documents these canonical BCP-47 codes; the panel and the
# Android picker use the shorter zh-CN / zh-TW / pt labels.
GEMINI_LIVE_TARGET_LANG_ALIASES = {
    "zh": "zh-Hans",
    "zh-cn": "zh-Hans",
    "zh-hans": "zh-Hans",
    "zh-tw": "zh-Hant",
    "zh-hant": "zh-Hant",
    "pt": "pt-BR",
    "pt-br": "pt-BR",
    "pt-pt": "pt-PT",
}


def _normalize_gemini_target_lang(value):
    raw = str(value or "ja").strip()
    key = raw.lower()
    if key in GEMINI_LIVE_TARGET_LANG_ALIASES:
        return GEMINI_LIVE_TARGET_LANG_ALIASES[key]
    base = key.split("-")[0].split("_")[0]
    return base[:16] or "ja"


def _rt_gemini_vertex_access_token(runtime):
    """OAuth token for the regional Vertex AI Live endpoint (ADC or service account)."""
    import google.auth
    from google.auth.transport.requests import Request as GoogleAuthRequest
    credentials_json = (runtime or {}).get("vertex_credentials_json")
    if credentials_json and str(credentials_json).strip():
        info = json.loads(credentials_json)
        credentials = service_account.Credentials.from_service_account_info(
            info, scopes=GEMINI_VERTEX_SCOPES
        )
    else:
        credentials, _project = google.auth.default(scopes=GEMINI_VERTEX_SCOPES)
    credentials.refresh(GoogleAuthRequest())
    if not credentials.token:
        raise RuntimeError("Vertex AIの認証トークンを取得できませんでした")
    return credentials.token


def _rt_gemini_vertex_target(runtime, model_key):
    """(WebSocket URL, model resource name, auth headers) for Vertex AI Live."""
    project = str((runtime or {}).get("vertex_project") or "").strip()
    location = str((runtime or {}).get("vertex_location") or "global").strip() or "global"
    if not project:
        raise RuntimeError("Vertex AIのプロジェクトIDが設定されていません")
    vertex_model = GEMINI_VERTEX_LIVE_MODEL_ALIASES.get(model_key, model_key)
    model_resource = (
        f"projects/{project}/locations/{location}/publishers/google/models/{vertex_model}"
    )
    host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
    url = f"wss://{host}/ws/google.cloud.aiplatform.v1beta1.LlmBidiService/BidiGenerateContent"
    headers = {"Authorization": f"Bearer {_rt_gemini_vertex_access_token(runtime)}"}
    return url, model_resource, headers
# Gemini Live models that reject thinkingConfig.thinkingLevel (2.5 uses a
# thinking budget, 3.8 Live has fixed latency, translate/transcribe do not think).
GEMINI_LIVE_NO_THINKING_LEVEL_MODELS = {
    "gemini-2.5-flash-native-audio-preview-12-2025",
    "gemini-3.8-live",
} | GEMINI_LIVE_TRANSLATE_MODELS | GEMINI_LIVE_TRANSCRIBE_MODELS


def _rt_is_conversation_model(model_key):
    """True for STS models that support a persistent streaming conversation."""
    model_key = XAI_STS_MODEL_ALIASES.get(model_key, model_key)
    if not is_sts_model(model_key):
        return False
    # Gemini Live used to be browser-direct only.  It now also uses this
    # server-held session so native clients can use the same authenticated
    # provider connection without receiving an API key.
    if model_key in (
        "gemini-3.1-flash-live-preview",
        "gemini-3.8-live",
        "gemini-3.8-live-extended-thinking",
        "gemini-3.5-live-translate-preview",
        "gemini-3.5-transcribe-live",
    ):
        return True
    if model_key in XAI_LIVE_STT_MODELS:
        return True
    meta = STS_MODELS.get(model_key, {})
    if meta.get("mode") == "transcription":
        return False
    # One-shot transcription session models remain excluded.
    if model_key == "gpt-realtime-whisper":
        return False
    return True


# Streaming STT models served by xAI's wss://api.x.ai/v1/stt endpoint.
XAI_LIVE_STT_MODELS = {"grok-voice-transcribe-2.0"}
XAI_LIVE_STT_MAX_KEYTERMS = 100
XAI_LIVE_STT_KEYTERM_MAX_CHARS = 50


def _rt_is_live_transcription_session(session):
    return session.model_key in XAI_LIVE_STT_MODELS


def _rt_is_transcription_session(session):
    """Speech-to-text sessions: the transcript is saved as the assistant reply."""
    return _rt_is_live_transcription_session(session) or session.model_key in GEMINI_LIVE_TRANSCRIBE_MODELS


def _rt_drains_on_stop(session):
    """Sessions that flush buffered audio after the input ends and then close."""
    return (
        _rt_is_live_transcription_session(session)
        or session.model_key in GEMINI_LIVE_TRANSCRIBE_MODELS
        or session.model_key in OPENAI_TRANSLATE_MODELS
        or session.model_key in OPENAI_LIVE_MODELS
    )


def _rt_max_session_seconds(session):
    """Provider-side session ceiling used by the run loop."""
    if session.model_key in GEMINI_LIVE_TRANSCRIBE_MODELS:
        return 10 * 60  # Gemini 3.5 Transcribe Live is limited to 10 minutes.
    return RT_MAX_SESSION_SECONDS


def _rt_key(kind, session_id):
    return f"rt:{kind}:{session_id}"


def _rt_push_event(session, event):
    if getattr(session, "bridged", False):
        try:
            key = _rt_key("ev", session.session_id)
            pipe = redis_conn.pipeline()
            pipe.rpush(key, json.dumps(event, ensure_ascii=False))
            pipe.expire(key, RT_BRIDGE_TTL_SECONDS)
            pipe.execute()
        except Exception as exc:
            logger.error(f"Realtime STS event publish failed: {exc}")
        return
    with session.pending_cond:
        session.pending.append(event)
        session.pending_cond.notify_all()


def _rt_set_meta_status(session, status):
    if status != getattr(session, 'status', None):
        _record_server_diagnostic(getattr(session, 'user_id', None), 'realtime.state', realtime_state=status)
    session.status = status
    if not getattr(session, "bridged", False):
        return
    try:
        key = _rt_key("meta", session.session_id)
        pipe = redis_conn.pipeline()
        pipe.hset(key, "status", status)
        pipe.expire(key, RT_BRIDGE_TTL_SECONDS)
        pipe.execute()
    except Exception as exc:
        logger.error(f"Realtime STS status publish failed: {exc}")


def _rt_error_message(error, default="Provider error"):
    """Readable text from a provider error payload (dict, string or None)."""
    if isinstance(error, dict):
        message = error.get("message") or error.get("code") or error.get("type")
        return str(message or default)
    if error:
        return str(error)
    return default


def _rt_is_full_duplex_model(model_key):
    """Return True for full-duplex models where user and model speak simultaneously."""
    return str(model_key or "").strip() in OPENAI_LIVE_MODELS


def _rt_new_turn(session, role, turn_id=None, source="voice"):
    """Append and activate a chronological dialogue turn for live UI & DB save."""
    session._turn_seq += 1
    prefix = "u" if role == "user" else "a"
    tid = str(turn_id or f"{prefix}{session._turn_seq}")
    if tid in session.dialogue_turn_map:
        return session.dialogue_turn_map[tid]
    turn = {
        "id": tid,
        "role": role,
        "text": "",
        "thought": "",
        "audio": bytearray(),
        "source": source,
    }
    if role == "user" and source == "voice":
        with session.user_lock:
            if session._user_pre_roll:
                turn["audio"] += session._user_pre_roll
                session._user_pre_roll.clear()
        session.active_user_turn_id = tid
    elif role == "assistant":
        session.active_assistant_turn_id = tid
    session.dialogue_turns.append(turn)
    session.dialogue_turn_map[tid] = turn
    return turn


def _rt_get_or_create_turn(session, role, turn_id=None, source="voice"):
    if turn_id is not None:
        tid = str(turn_id)
        existing = session.dialogue_turn_map.get(tid)
        if existing is not None:
            return existing
        return _rt_new_turn(session, role, turn_id=tid, source=source)
    if role == "user" and session.active_user_turn_id:
        existing = session.dialogue_turn_map.get(session.active_user_turn_id)
        if existing is not None:
            return existing
    if role == "assistant" and session.active_assistant_turn_id:
        existing = session.dialogue_turn_map.get(session.active_assistant_turn_id)
        if existing is not None:
            return existing
    return _rt_new_turn(session, role, source=source)


def _rt_append_user_audio_pcm(session, data):
    """Buffer total user PCM and attach speech slices to the active user turn."""
    if not data:
        return
    with session.user_lock:
        if len(session.user_audio) + len(data) <= RT_PCM_CAP:
            session.user_audio += data
        if _rt_is_transcription_session(session):
            return
        pre_roll_cap = max(4096, int(session.rate_in * 2 * 1.5))
        turn = session.dialogue_turn_map.get(session.active_user_turn_id) if session.active_user_turn_id else None
        if (
            turn is not None
            and turn.get("source") == "voice"
            and (session.speech_active or time.time() <= session._user_audio_tail_until)
        ):
            if len(turn["audio"]) + len(data) <= RT_PCM_CAP:
                turn["audio"] += data
        else:
            session._user_pre_roll += data
            overflow = len(session._user_pre_roll) - pre_roll_cap
            if overflow > 0:
                del session._user_pre_roll[:overflow]


def _rt_refresh_user_transcript(session, turn_id=None, turn_text=None):
    """Recompute the whole user transcript and send it with optional turn metadata."""
    parts = [t.strip() for t in session.user_turns + list(session.user_live.values()) if t and t.strip()]
    text = "\n".join(parts)
    session.user_transcript = text
    shown = _rt_join_transcript(text, session.user_interim) if session.user_interim else text
    ev = {"type": "transcript", "role": "user", "delta": shown, "cumulative": True}
    if turn_id is not None:
        ev["turn_id"] = str(turn_id)
        ev["turn_text"] = str(turn_text if turn_text is not None else shown)
    _rt_push_event(session, ev)


def _rt_append_assistant_text(session, text):
    if not text:
        return
    raw_text = str(text)
    if session.assistant_turn_break or not session.active_assistant_turn_id:
        turn = _rt_new_turn(session, "assistant")
    else:
        turn = _rt_get_or_create_turn(session, "assistant")
    need_break = session.assistant_turn_break or session._assistant_legacy_break
    legacy_delta = raw_text
    if need_break and session.assistant_transcript and not session.assistant_transcript.endswith("\n"):
        legacy_delta = "\n" + raw_text
    session.assistant_turn_break = False
    session._assistant_legacy_break = False
    session.assistant_transcript += legacy_delta
    turn["text"] += raw_text
    _rt_push_event(session, {
        "type": "transcript",
        "role": "assistant",
        "delta": legacy_delta,
        "turn_id": turn["id"],
        "turn_text": turn["text"],
    })


def _rt_append_assistant_thought(session, text):
    if not text:
        return
    raw_text = str(text)
    if session.assistant_turn_break or not session.active_assistant_turn_id:
        turn = _rt_new_turn(session, "assistant")
        session._assistant_legacy_break = True
        session.assistant_turn_break = False
    else:
        turn = _rt_get_or_create_turn(session, "assistant")
    session.assistant_thought += raw_text
    turn["thought"] += raw_text
    _rt_push_event(session, {
        "type": "transcript",
        "role": "thought",
        "delta": raw_text,
        "turn_id": turn["id"],
        "turn_thought": turn["thought"],
    })


def _rt_append_assistant_audio(session, audio_b64):
    if not audio_b64:
        return
    try:
        binary = base64.b64decode(audio_b64)
    except Exception:
        binary = b""
    if not binary:
        return
    raw_len = len(binary)
    with session.assistant_lock:
        pending = getattr(session, "_assistant_audio_pending_byte", b"")
        if pending:
            binary = pending + binary
        if len(binary) % 2:
            session._assistant_audio_pending_byte = binary[-1:]
            binary = binary[:-1]
        else:
            session._assistant_audio_pending_byte = b""
        if not binary:
            return
        if len(session.assistant_audio) + len(binary) <= RT_PCM_CAP:
            session.assistant_audio += binary
        if session.assistant_turn_break and not _rt_is_full_duplex_model(session.model_key):
            turn = _rt_new_turn(session, "assistant")
            session._assistant_legacy_break = True
            session.assistant_turn_break = False
        else:
            turn = _rt_get_or_create_turn(session, "assistant")
        if len(turn["audio"]) + len(binary) <= RT_PCM_CAP:
            turn["audio"] += binary
    session.last_output_audio_at = time.time()
    aligned_b64 = base64.b64encode(binary).decode("ascii") if pending or len(binary) != raw_len else audio_b64
    _rt_push_event(session, {
        "type": "audio",
        "data": aligned_b64,
        "gen": session._audio_gen,
        "turn_id": turn["id"],
    })


def _rt_purge_old_sessions():
    now = time.time()
    with RT_SESSIONS_LOCK:
        stale = [
            sid for sid, sess in list(RT_SESSIONS.items())
            if (now - sess.started_at) > RT_BRIDGE_TTL_SECONDS
        ]
        for sid in stale:
            sess = RT_SESSIONS.pop(sid, None)
            if sess:
                sess.cancelled = True
                sess.stop_event.set()


def _rt_get_session(session_id):
    """Bridge metadata of a session owned by the current user (any worker)."""
    session_id = str(session_id or "")
    if not session_id.startswith("rt_"):
        return None
    try:
        raw = redis_conn.hgetall(_rt_key("meta", session_id)) or {}
    except Exception as exc:
        logger.error(f"Realtime STS session lookup failed: {exc}")
        return None
    meta = {
        (k.decode() if isinstance(k, bytes) else str(k)): (v.decode() if isinstance(v, bytes) else str(v))
        for k, v in raw.items()
    }
    if not meta or meta.get("user_id") != str(current_user.id):
        return None
    meta["session_id"] = session_id
    return meta


RT_TEXT_POST_MAX = 16000


def _rt_supports_text_input(model_key):
    """Return True if a realtime STS model accepts text turns alongside audio."""
    key = str(model_key or "").strip()
    if not key or key not in STS_MODELS:
        return False
    if key in GEMINI_LIVE_TRANSLATE_MODELS or key in GEMINI_LIVE_TRANSCRIBE_MODELS:
        return False
    if key in XAI_LIVE_STT_MODELS or key in OPENAI_TRANSLATE_MODELS:
        return False
    if key in ("gpt-transcribe", "gpt-live-transcribe", "gpt-realtime-whisper", "grok-voice-transcribe-2.0-file"):
        return False
    return True


def _rt_send_command(session_id, payload):
    key = _rt_key("in", session_id)
    pipe = redis_conn.pipeline()
    pipe.rpush(key, payload)
    pipe.expire(key, RT_BRIDGE_TTL_SECONDS)
    pipe.execute()


class RtSession:
    """One persistent real-time speech-to-speech session for a single user."""

    def __init__(self, session_id, user_id, model_key, api_key, params):
        self.session_id = session_id
        self.user_id = user_id
        self.model_key = model_key
        self.provider = get_sts_provider(model_key)
        self.api_key = api_key
        self.params = params
        meta = STS_MODELS.get(model_key, {})
        self.rate_in = int(params.get("rate_in") or meta.get("rate_in", 24000))
        self.rate_out = int(params.get("rate_out") or meta.get("rate_out", 24000))
        self.loop = None                # asyncio event loop of the worker thread
        self.ws = None                  # provider WebSocket (owned by worker thread)
        self.audio_in = _queue.Queue()  # ("audio", bytes) / ("commit",)
        self.pending = []               # output events (unbridged sessions / tests)
        self.pending_cond = threading.Condition()
        self.cmd_queue = _queue.Queue()  # reserved for future steering commands
        self.stop_event = threading.Event()
        self.status = "connecting"       # connecting|ready|speaking|stopped|error|closed
        self.error = None
        self.started_at = time.time()
        self.thread = None
        self.pump_thread = None
        self.bridged = False             # True: events/commands go through Redis
        self.e2ee = False
        self.cancelled = False
        self.assistant_audio = bytearray()   # accumulated output PCM (for saving)
        self.assistant_lock = threading.Lock()
        self.user_audio = bytearray()        # accumulated input PCM (for saving)
        self.user_lock = threading.Lock()
        self.user_transcript = ""
        self.user_turns = []                 # finalized user utterances
        self.user_live = {}                  # item/turn id -> in-progress text
        self.user_interim = ""               # Gemini speculative partial
        self.user_turn_index = 0
        self.assistant_transcript = ""
        self.assistant_turn_break = False
        self._assistant_legacy_break = False
        self.live_last_speaker = None        # GPT-Live: "user" / "assistant"
        self.assistant_thought = ""
        self.speech_active = False
        self.input_closed = False
        self.turn_count = 0
        self.saved = False
        self.usage_calls = []
        self.gemini_usage_call = None
        self.text_input_turns = 0
        self.dialogue_turns = []             # chronological per-turn records
        self.dialogue_turn_map = {}          # turn_id -> record
        self.active_user_turn_id = None
        self.active_assistant_turn_id = None
        self._turn_seq = 0
        self._user_pre_roll = bytearray()
        self._user_audio_tail_until = 0.0
        self._audio_gen = 0
        self.last_output_audio_at = 0.0
        self._live_user_end_ms = None
        self._live_assistant_end_ms = None
        self.live_usage_seconds = None


def _normalize_rt_params(provider, model_key, data):
    """Validate / normalize real-time session parameters (always returns a dict)."""
    data = data or {}
    meta = STS_MODELS.get(model_key, {})
    params = {
        "rate_in": int(meta.get("rate_in", 24000)),
        "rate_out": int(meta.get("rate_out", 24000)),
    }
    if provider == "openai":
        # OpenAI Realtime accepts 24 kHz PCM only.
        params["rate_in"] = params["rate_out"] = 24000
        if model_key in OPENAI_LIVE_MODELS:
            # Voice is fixed at startup; GPT-Live has no speed setting.
            v = str(data.get("voice") or "marin").lower()
            params["voice"] = v if v in OPENAI_LIVE_VOICES else "marin"
            raw_mode = str(data.get("live_mode") or "conversation").strip().lower()
            params["live_mode"] = "translate" if raw_mode in ("translate", "translation", "interpreter") else "conversation"
            raw_lang = str(data.get("target_lang") or "ja").strip().replace("_", "-")
            clean_lang = "".join(ch for ch in raw_lang if ch.isalnum() or ch == "-")[:16]
            params["target_lang"] = clean_lang or "ja"
            if model_key in OPENAI_LIVE_SPEECH_EAGERNESS_MODELS:
                eagerness = str(data.get("speech_eagerness") or "").strip().lower()
                if eagerness in OPENAI_LIVE_SPEECH_EAGERNESS_VALUES:
                    params["speech_eagerness"] = eagerness
        else:
            v = str(data.get("voice") or "alloy").lower()
            params["voice"] = v if v in OPENAI_STS_VOICES else "alloy"
            speed = clamp_float(data.get("speed"), 0.25, 1.5)
            if speed is not None:
                params["speed"] = speed
        if model_key in OPENAI_RT_REASONING_MODELS:
            effort = str(data.get("reasoning_effort") or "").strip().lower()
            if effort in OPENAI_RT_REASONING_EFFORTS:
                params["reasoning_effort"] = effort
        if model_key in OPENAI_TRANSLATE_MODELS:
            lang = str(data.get("target_lang") or "ja").strip().lower()
            # Translation output takes a base language code (zh-CN -> zh).
            lang = lang.split("-")[0].split("_")[0][:8]
            params["target_lang"] = lang if lang.isalpha() else "ja"
    elif provider == "xai":
        # xAI voice IDs are lowercase (case-insensitive on the API).
        v = str(data.get("voice") or "ara").strip().lower()
        params["voice"] = v if v in XAI_STS_VOICES else "ara"
        for field in ("rate_in", "rate_out"):
            try:
                rate = int(data.get(field) or 0)
            except (TypeError, ValueError):
                rate = 0
            if rate in XAI_PCM_RATES:
                params[field] = rate
    elif provider == "google":
        v = str(data.get("voice") or "Kore")
        params["voice"] = v if v in GEMINI_STS_VOICES else "Kore"
        thinking = str(data.get("thinking_level") or "").strip().lower()
        if model_key in GEMINI_LIVE_NO_THINKING_LEVEL_MODELS:
            params["thinking_level"] = None
        elif model_key == "gemini-3.8-live-extended-thinking":
            params["thinking_level"] = thinking if thinking in {"low", "medium", "high"} else "medium"
        else:
            params["thinking_level"] = thinking if thinking in {"minimal", "low", "medium", "high"} else None
        params["include_thoughts"] = bool(data.get("include_thoughts")) and params["thinking_level"] is not None
        params["target_lang"] = _normalize_gemini_target_lang(data.get("target_lang"))
        mode = str(data.get("transcription_mode") or "VERBATIM").strip().upper()
        params["transcription_mode"] = mode if mode in {"SMART", "VERBATIM"} else "VERBATIM"
        vocabulary = data.get("custom_vocabulary")
        if isinstance(vocabulary, list):
            params["custom_vocabulary"] = [str(item).strip()[:120] for item in vocabulary if str(item).strip()][:1000]
        else:
            params["custom_vocabulary"] = []
    if model_key in XAI_LIVE_STT_MODELS:
        # 16 kHz PCM is the model's native rate; keyterms bias recognition.
        params["rate_in"] = params["rate_out"] = 16000
        vocabulary = data.get("custom_vocabulary")
        terms = []
        if isinstance(vocabulary, list):
            for item in vocabulary:
                term = str(item or "").strip()[:XAI_LIVE_STT_KEYTERM_MAX_CHARS]
                if term and term not in terms:
                    terms.append(term)
        params["keyterms"] = terms[:XAI_LIVE_STT_MAX_KEYTERMS]
    return params


def _rt_silence(session, seconds=RT_STOP_SILENCE_SECONDS):
    return b"\x00\x00" * int(session.rate_in * seconds)


async def _rt_next_input(session):
    """Next queued input item, or None once the session stops."""
    while not session.stop_event.is_set():
        try:
            return session.audio_in.get_nowait()
        except _queue.Empty:
            await asyncio.sleep(0.02)
    return None




def _rt_worker(session):
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    session.loop = loop
    try:
        if session.provider == "google":
            loop.run_until_complete(_rt_gemini_session_async(session))
        elif _rt_is_live_transcription_session(session):
            loop.run_until_complete(_rt_xai_stt_session_async(session))
        elif session.model_key in OPENAI_LIVE_MODELS:
            loop.run_until_complete(_rt_openai_live_session_async(session))
        else:
            loop.run_until_complete(_rt_openai_xai_session_async(session))
    except asyncio.CancelledError:
        pass
    except Exception as exc:
        session.error = str(exc)
        session.status = "error"
        _rt_push_event(session, {"type": "error", "message": str(exc)})
        logger.exception("Realtime STS session error")
    finally:
        if session.status not in ("error", "stopped", "paused"):
            session.status = "closed"
        session.stop_event.set()
        _rt_set_meta_status(session, session.status)
        # Tell the SSE stream the provider session is over (clients then save).
        _rt_push_event(session, {"type": "final", "status": session.status})
        with session.pending_cond:
            session.pending_cond.notify_all()
        try:
            loop.run_until_complete(loop.shutdown_asyncgens())
        except Exception:
            pass
        loop.close()


def _rt_record_ws_usage(session, usage, cumulative=False):
    if not isinstance(usage, dict):
        return
    if cumulative:
        call = session.gemini_usage_call
        if call is None:
            call = ModelUsageCall(session.model_key, session.provider)
            session.gemini_usage_call = call
        call.update_usage(usage)
        call.finished = True
        return
    call = ModelUsageCall(session.model_key, session.provider)
    call.update_usage(usage)
    call.finished = True
    session.usage_calls.append(call.snapshot())


def _rt_build_pricing_calls(session, user_pcm, assistant_pcm):
    in_ms = _pcm_duration_ms(user_pcm, rate=session.rate_in)
    out_ms = _pcm_duration_ms(assistant_pcm, rate=session.rate_out)
    elapsed_ms = max(0, int(round((time.time() - session.started_at) * 1000.0)))
    calls = list(session.usage_calls)
    if session.gemini_usage_call is not None:
        snap = session.gemini_usage_call.snapshot()
        snap.setdefault('audio_in_ms', in_ms)
        snap.setdefault('audio_out_ms', out_ms)
        calls.append(snap)
    if calls:
        # Ensure live transcription/STS also carries audio durations for duration-priced models
        last = calls[-1]
        if last.get('audio_in_ms') is None:
            last['audio_in_ms'] = in_ms
        if last.get('audio_out_ms') is None:
            last['audio_out_ms'] = out_ms
        if last.get('duration_ms') is None:
            last['duration_ms'] = max(in_ms, elapsed_ms) if _rt_is_transcription_session(session) else max(in_ms + out_ms, elapsed_ms)
        return calls
    if session.model_key in OPENAI_LIVE_MODELS and session.live_usage_seconds is not None:
        active_ms = max(0, int(round(float(session.live_usage_seconds) * 1000.0)))
    else:
        active_ms = in_ms if _rt_is_transcription_session(session) else max(1000, in_ms + out_ms)
    row = {
        'model': session.model_key,
        'audio_in_ms': in_ms,
        'audio_out_ms': out_ms,
        'duration_ms': active_ms if session.model_key in OPENAI_LIVE_MODELS else max(active_ms, elapsed_ms),
        'complete': True,
        'created_at': datetime.utcnow().isoformat() + 'Z',
    }
    if session.model_key in OPENAI_LIVE_MODELS:
        row['standby_ms'] = max(0, elapsed_ms - active_ms)
    if session.text_input_turns:
        row['text_turns'] = session.text_input_turns
    return [row]


def _rt_collect_saveable_turns(session):
    """Return chronological non-empty turns for conversational realtime sessions."""
    if _rt_is_transcription_session(session):
        return []
    turns = []
    with session.user_lock:
        with session.assistant_lock:
            for item in session.dialogue_turns:
                role = item.get("role")
                text = str(item.get("text") or "").strip()
                thought = str(item.get("thought") or "").strip()
                audio = bytes(item.get("audio") or b"")
                source = item.get("source") or "voice"
                if role == "user":
                    if not text and len(audio) < 1024:
                        continue
                    turns.append({"role": "user", "text": text, "thought": "", "audio": audio, "source": source})
                elif role == "assistant":
                    if not text and not thought and len(audio) < 1024:
                        continue
                    turns.append({"role": "assistant", "text": text, "thought": thought, "audio": audio, "source": source})
    return turns


def _rt_save_session(session, thread_id):
    """Persist the finished session as per-turn messages (or 1 pair for STT/fallback).

    Runs in the owning worker (it holds the audio) inside an app context.
    Returns (payload, http_status).
    """
    with session.assistant_lock:
        assistant_pcm = bytes(session.assistant_audio)
    with session.user_lock:
        user_pcm = bytes(session.user_audio)
    live_transcript = None
    if _rt_is_transcription_session(session):
        live_transcript = (session.user_transcript or "").strip()
        if not live_transcript:
            user_pcm = b""  # nothing recognized: do not keep the recording

    raw_user_text = (session.user_transcript or "").strip()
    user_text = raw_user_text or "音声メッセージ"
    assistant_text = (session.assistant_transcript or "").strip()
    assistant_thought = (session.assistant_thought or "").strip()
    if live_transcript is not None:
        # Live transcription: the transcript is the assistant output; the user
        # message keeps the recorded audio (same layout as Gemini Live transcribe).
        assistant_text = live_transcript
        user_text = "音声文字起こし" if live_transcript else ""

    saveable_turns = _rt_collect_saveable_turns(session)

    # Nothing was captured — drop the empty session without saving a message.
    if (not saveable_turns and len(assistant_pcm) < 1024 and len(user_pcm) < 1024
            and not raw_user_text and not assistant_text.strip()):
        return {'status': 'empty'}, 200

    t = resolve_thread_for_user(thread_id, session.user_id) if thread_id else None
    if not t:
        t = Thread(
            user_id=session.user_id,
            public_id=generate_thread_public_id(),
            is_temporary=True,
        )
        db.session.add(t)
        safe_db_commit()
    thread_db_id = t.id

    if saveable_turns:
        pricing_calls = _rt_build_pricing_calls(session, user_pcm, assistant_pcm)
        assistant_thought_data = _encode_usage_thought_data(pricing_calls, session.e2ee)
        last_assistant_idx = max(
            (idx for idx, item in enumerate(saveable_turns) if item["role"] == "assistant"),
            default=-1,
        )
        last_audio_url = None
        saved_count = 0
        try:
            parent_id = None
            last_msg = Message.query.filter_by(thread_id=thread_db_id).order_by(Message.id.desc()).first()
            if last_msg:
                parent_id = last_msg.id
            for idx, item in enumerate(saveable_turns):
                role = item["role"]
                t_text = item["text"]
                t_thought = item["thought"]
                t_audio = item["audio"]
                if role == "user":
                    in_fname = None
                    if item.get("source") == "voice" and len(t_audio) >= 1024:
                        try:
                            u_wav = _pcm_to_wav_bytes(t_audio, rate=session.rate_in)
                            in_fname, _ = _save_user_audio(session.user_id, u_wav, ".wav", session.e2ee)
                        except Exception:
                            logger.exception("Realtime STS per-turn user audio save error")
                    display_user = t_text or "音声メッセージ"
                    u_content = encrypt_val(display_user) if session.e2ee else display_user
                    u_tokens = count_tokens_for_display(display_user, session.model_key)
                    msg = Message(
                        thread_id=thread_db_id,
                        role='user',
                        content=u_content,
                        image_url=json.dumps([f"{session.user_id}/{in_fname}"]) if in_fname else None,
                        is_encrypted=session.e2ee,
                        parent_id=parent_id,
                        model=session.model_key,
                        tokens_in=u_tokens,
                        tokens=sum_token_counts(u_tokens, None),
                    )
                else:
                    turn_audio_url = None
                    if len(t_audio) >= 1024:
                        try:
                            wav_bytes = _pcm_to_wav_bytes(t_audio, rate=session.rate_out)
                            out_fname, _ = _save_user_audio(session.user_id, wav_bytes, ".wav", session.e2ee)
                            turn_audio_url = f"/files/{session.user_id}/{out_fname}"
                            last_audio_url = turn_audio_url
                        except Exception:
                            logger.exception("Realtime STS per-turn assistant audio save error")
                    thought_tag = f"<thought>\n{t_thought}\n</thought>\n" if t_thought else ""
                    audio_tag = f'\n<audio controls src="{turn_audio_url}" class="w-full mt-2"></audio>\n' if turn_audio_url else ""
                    a_raw = thought_tag + (t_text + "\n" if t_text else "") + audio_tag
                    a_content = encrypt_val(a_raw) if session.e2ee else a_raw
                    a_tokens = count_tokens_for_display(t_text, session.model_key)
                    if t_thought:
                        a_tokens += count_tokens_for_display(t_thought, session.model_key)
                    msg = Message(
                        thread_id=thread_db_id,
                        role='assistant',
                        content=a_content,
                        model=session.model_key,
                        is_encrypted=session.e2ee,
                        parent_id=parent_id,
                        thought_data=assistant_thought_data if idx == last_assistant_idx else None,
                        tokens_out=a_tokens,
                        tokens=sum_token_counts(None, a_tokens),
                    )
                db.session.add(msg)
                safe_db_commit()
                parent_id = msg.id
                saved_count += 1
            logger.info(
                f"Realtime STS saved per-turn sid={session.session_id} model={session.model_key} turns={saved_count}"
            )
            return {
                'status': 'ok',
                'audio_url': last_audio_url,
                'thread_id': str(thread_db_id),
                'saved_turns': saved_count,
            }, 200
        except Exception as exc:
            logger.exception("Realtime STS per-turn message save error")
            try:
                db.session.rollback()
            except Exception:
                pass
            return {'error': f'メッセージ保存に失敗しました: {exc}', 'audio_url': last_audio_url}, 500

    audio_url = None
    in_fname = None
    try:
        if len(assistant_pcm) >= 1024:
            wav_bytes = _pcm_to_wav_bytes(assistant_pcm, rate=session.rate_out)
            out_fname, _ = _save_user_audio(session.user_id, wav_bytes, ".wav", session.e2ee)
            audio_url = f"/files/{session.user_id}/{out_fname}"
        if len(user_pcm) >= 1024:
            u_wav = _pcm_to_wav_bytes(user_pcm, rate=session.rate_in)
            in_fname, _ = _save_user_audio(session.user_id, u_wav, ".wav", session.e2ee)
    except Exception:
        logger.exception("Realtime STS audio save error")

    thought_tag = f"<thought>\n{assistant_thought}\n</thought>\n" if assistant_thought else ""
    audio_tag = f'\n<audio controls src="{audio_url}" class="w-full mt-2"></audio>\n' if audio_url else ""
    assistant_content = thought_tag + (assistant_text + "\n" if assistant_text else "") + audio_tag

    try:
        u_content = encrypt_val(user_text) if session.e2ee else user_text
        a_content = encrypt_val(assistant_content) if session.e2ee else assistant_content
        user_tokens_in = count_tokens_for_display(user_text, session.model_key)
        assistant_tokens_out = count_tokens_for_display(assistant_text, session.model_key)
        if assistant_thought:
            assistant_tokens_out += count_tokens_for_display(assistant_thought, session.model_key)

        parent_id = None
        last_msg = Message.query.filter_by(thread_id=thread_db_id).order_by(Message.id.desc()).first()
        if last_msg:
            parent_id = last_msg.id

        user_msg = Message(
            thread_id=thread_db_id,
            role='user',
            content=u_content,
            image_url=json.dumps([f"{session.user_id}/{in_fname}"]) if in_fname else None,
            is_encrypted=session.e2ee,
            parent_id=parent_id,
            model=session.model_key,
            tokens_in=user_tokens_in,
            tokens=sum_token_counts(user_tokens_in, None),
        )
        db.session.add(user_msg)
        safe_db_commit()

        pricing_calls = _rt_build_pricing_calls(session, user_pcm, assistant_pcm)
        assistant_thought_data = _encode_usage_thought_data(pricing_calls, session.e2ee)
        assistant_msg = Message(
            thread_id=thread_db_id,
            role='assistant',
            content=a_content,
            model=session.model_key,
            is_encrypted=session.e2ee,
            parent_id=user_msg.id,
            thought_data=assistant_thought_data,
            tokens_out=assistant_tokens_out,
            tokens=sum_token_counts(None, assistant_tokens_out),
        )
        db.session.add(assistant_msg)
        safe_db_commit()
    except Exception as exc:
        logger.exception("Realtime STS message save error")
        try:
            db.session.rollback()
        except Exception:
            pass
        return {'error': f'メッセージ保存に失敗しました: {exc}', 'audio_url': audio_url}, 500
    return {'status': 'ok', 'audio_url': audio_url, 'thread_id': str(thread_db_id)}, 200


def _rt_finish_and_save(session, thread_id):
    if _rt_drains_on_stop(session) and not session.stop_event.is_set():
        # Flush trailing audio and wait briefly for the final transcript /
        # translation (transcript.done or session.closed).
        session.audio_in.put(("commit",))
        session.stop_event.wait(timeout=8)
    session.stop_event.set()
    if session.thread:
        session.thread.join(timeout=6)
    with app.app_context():
        try:
            return _rt_save_session(session, thread_id)
        finally:
            try:
                db.session.remove()
            except Exception:
                pass


def _rt_cleanup_bridge(session_id, keep_result=False):
    keys = [_rt_key("meta", session_id), _rt_key("in", session_id), _rt_key("ev", session_id)]
    if not keep_result:
        keys.append(_rt_key("res", session_id))
    try:
        redis_conn.delete(*keys)
    except Exception as exc:
        logger.error(f"Realtime STS bridge cleanup failed: {exc}")


def _rt_input_pump(session):
    """Owner-side loop: moves Redis commands into the provider session."""
    in_key = _rt_key("in", session.session_id)
    idle_deadline = None
    try:
        while True:
            now = time.time()
            if session.stop_event.is_set():
                # Provider session ended on its own: keep the audio for a
                # while so the client can still save it.
                if idle_deadline is None:
                    idle_deadline = now + RT_SESSION_TTL_SECONDS
                elif now > idle_deadline:
                    break
            if now - session.started_at > RT_BRIDGE_TTL_SECONDS or session.cancelled:
                break
            try:
                item = redis_conn.blpop([in_key], timeout=1)
            except Exception as exc:
                logger.error(f"Realtime STS input pump error: {exc}")
                time.sleep(1)
                continue
            if not item:
                continue
            payload = item[1] or b""
            kind = payload[:1]
            if kind == b"A":
                data = payload[1:]
                if not data or session.stop_event.is_set():
                    continue
                _rt_append_user_audio_pcm(session, data)
                session.audio_in.put(("audio", data))
            elif kind == b"T":
                text = payload[1:].decode("utf-8", "replace").strip()
                if not text or session.stop_event.is_set():
                    continue
                if not _rt_supports_text_input(session.model_key):
                    logger.warning(f"Realtime STS text rejected for audio-only model={session.model_key}")
                    continue
                session.text_input_turns += 1
                turn = _rt_new_turn(session, "user", source="text")
                turn["text"] = text
                session.active_user_turn_id = None
                session.live_last_speaker = "user"
                session.user_turns.append(text)
                _rt_refresh_user_transcript(session, turn_id=turn["id"], turn_text=turn["text"])
                session.audio_in.put(("text", text))
                logger.info(
                    f"Realtime STS text queued sid={session.session_id} model={session.model_key} chars={len(text)}"
                )
            elif kind == b"M":
                muted = payload[1:2] == b"1"
                if not session.stop_event.is_set():
                    session.audio_in.put(("mute", muted))
            elif kind == b"C":
                session.audio_in.put(("commit",))
            elif kind == b"X":
                session.cancelled = True
                session.stop_event.set()
                break
            elif kind == b"F":
                try:
                    request_data = json.loads(payload[1:].decode("utf-8") or "{}")
                except Exception:
                    request_data = {}
                try:
                    result, status = _rt_finish_and_save(session, request_data.get("thread_id"))
                except Exception as exc:
                    logger.exception("Realtime STS save failed")
                    result, status = {'error': f'保存に失敗しました: {exc}'}, 500
                result["_status"] = status
                session.saved = True
                res_key = _rt_key("res", session.session_id)
                pipe = redis_conn.pipeline()
                pipe.rpush(res_key, json.dumps(result, ensure_ascii=False))
                pipe.expire(res_key, 120)
                pipe.execute()
                break
    finally:
        session.stop_event.set()
        if session.thread and session.thread is not threading.current_thread():
            session.thread.join(timeout=6)
        with RT_SESSIONS_LOCK:
            RT_SESSIONS.pop(session.session_id, None)
        _rt_cleanup_bridge(session.session_id, keep_result=session.saved)


def _rt_start_bridged_session(session, e2ee):
    """Register the session in Redis and start the provider + input threads."""
    session.bridged = True
    session.e2ee = bool(e2ee)
    meta_key = _rt_key("meta", session.session_id)
    pipe = redis_conn.pipeline()
    pipe.hset(meta_key, mapping={
        "user_id": str(session.user_id),
        "status": session.status,
        "model": session.model_key,
        "owner": str(os.getpid()),
    })
    pipe.expire(meta_key, RT_BRIDGE_TTL_SECONDS)
    pipe.execute()
    with RT_SESSIONS_LOCK:
        RT_SESSIONS[session.session_id] = session
    session.thread = threading.Thread(target=_rt_worker, args=(session,), daemon=True, name=f"rt-{session.session_id}")
    session.pump_thread = threading.Thread(target=_rt_input_pump, args=(session,), daemon=True, name=f"rt-in-{session.session_id}")
    session.thread.start()
    session.pump_thread.start()


def _rt_resolve_api_key(current_user_obj, model_key, provider):
    model_specific_key = _get_model_specific_api_key(current_user_obj, model_key)
    if provider == "google":
        runtime = _resolve_gemini_runtime(current_user_obj)
        return (model_specific_key or runtime.get("api_key")), runtime
    if provider == "openai":
        key = model_specific_key or decrypt_val(current_user_obj.openai_api_key)
        if not key and _admin_env_fallback_enabled(current_user_obj):
            key = os.getenv("OPENAI_API_KEY")
        return key, None
    if provider == "xai":
        key = model_specific_key or decrypt_val(current_user_obj.xai_api_key)
        if not key and _admin_env_fallback_enabled(current_user_obj):
            key = os.getenv("XAI_API_KEY")
        return key, None
    return None, None

async def _google_sts_live(
    pcm_bytes,
    model_key,
    gemini_api_key=None,
    gemini_backend="gemini_api",
    gemini_vertex_project=None,
    gemini_vertex_location=None,
    gemini_vertex_credentials_json=None,
    rate=16000,
    voice="Kore",
    thinking_level=None,
    include_thoughts=False,
):
    client = _get_gemini_client(
        api_key=gemini_api_key,
        backend=gemini_backend,
        vertex_project=gemini_vertex_project,
        vertex_location=gemini_vertex_location,
        vertex_credentials_json=gemini_vertex_credentials_json,
    )
    if not client:
        raise ValueError("Gemini client not configured")

    live_conf = {"response_modalities": ["AUDIO"]}
    if voice and voice in GEMINI_STS_VOICES:
        live_conf["speech_config"] = {
            "voice_config": {
                "prebuilt_voice_config": {"voice_name": voice}
            }
        }
    if thinking_level:
        live_conf["thinking_config"] = {
            "thinking_level": thinking_level,
            "include_thoughts": include_thoughts
        }

    async with client.aio.live.connect(
        model=model_key,
        config=live_conf,
    ) as session:
        # Send audio in small chunks to the Live API
        for chunk in _chunk_bytes(pcm_bytes, 4096):
            await session.send_realtime_input(
                audio=types.Blob(data=chunk, mime_type=f"audio/pcm;rate={rate}")
            )
        await session.send_realtime_input(audio_stream_end=True)
        
        total_audio_len = 0
        async for msg in session.receive():
            if total_audio_len > 10 * 1024 * 1024:
                break

            chunk_audio = bytearray()
            chunk_transcript = ""
            chunk_thought = ""
            chunk_input_transcript = ""
            turn_complete = False

            sc = getattr(msg, "server_content", None)
            if sc:
                model_turn = getattr(sc, "model_turn", None)
                if model_turn:
                    for part in model_turn.parts:
                        if part.inline_data and part.inline_data.data:
                            chunk_audio.extend(part.inline_data.data)
                        if part.text:
                            if getattr(part, "thought", False):
                                chunk_thought += part.text
                            else:
                                chunk_transcript += part.text

                if getattr(sc, "output_transcription", None) and sc.output_transcription.text:
                    chunk_transcript += sc.output_transcription.text
                if getattr(sc, "input_transcription", None) and sc.input_transcription.text:
                    chunk_input_transcript = sc.input_transcription.text
                
                if sc.turn_complete:
                    turn_complete = True
            elif msg.data:
                chunk_audio.extend(msg.data)

            if chunk_audio:
                total_audio_len += len(chunk_audio)
            
            if chunk_audio or chunk_transcript or chunk_thought or chunk_input_transcript or turn_complete:
                yield bytes(chunk_audio), chunk_transcript, chunk_input_transcript, chunk_thought, turn_complete
                if turn_complete:
                    break
