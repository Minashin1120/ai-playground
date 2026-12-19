"""OpenAI Realtime / xAI Voice / GPT-Live のセッションループ。

`server/realtime.py` から抽出（2026-11-12）。セッションの状態（`RtSession`）・
キュー・Redis ブリッジは `realtime.py`、Gemini Live は `realtime_gemini.py`、
xAI のストリーミング文字起こしは `realtime_xai_stt.py`。すべて `app.py` の
`_SERVER_PARTS` で1つの名前空間へ exec されるため、呼び出しは名前で解決する。
"""

async def _rt_openai_xai_send_loop(session, ws):
    while not session.stop_event.is_set():
        item = await _rt_next_input(session)
        if item is None:
            return
        kind = item[0]
        try:
            if kind == "audio":
                data = item[1]
                if not data or session.input_closed:
                    continue
                await ws.send(json.dumps({
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(data).decode("ascii"),
                }))
            elif kind == "text":
                text = item[1]
                if not text or session.input_closed:
                    continue
                await ws.send(json.dumps({
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": text}],
                    },
                }))
                await ws.send(json.dumps({"type": "response.create"}))
            elif kind == "commit":
                # Server VAD owns turn-taking: an explicit commit is rejected by
                # xAI and fails on an empty buffer at OpenAI.  Trailing silence
                # lets the VAD close a turn the user was still speaking.
                if session.speech_active and not session.input_closed:
                    silence = _rt_silence(session)
                    step = max(2, session.rate_in // 5) * 2
                    for offset in range(0, len(silence), step):
                        await ws.send(json.dumps({
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(silence[offset:offset + step]).decode("ascii"),
                        }))
                session.input_closed = True
                session.status = "speaking"
        except Exception as exc:
            logger.error(f"Realtime STS send error: {exc}")


async def _rt_openai_xai_receive_loop(session, ws):
    try:
        while True:
            raw = await ws.recv()
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", "replace")
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.updated":
                if session.status == "connecting":
                    session.status = "ready"
                    _rt_push_event(session, {"type": "status", "status": "ready"})
            elif mtype == "input_audio_buffer.speech_started":
                session.speech_active = True
                session._audio_gen += 1
                session.active_user_turn_id = None
                _rt_push_event(session, {"type": "speech_started", "gen": session._audio_gen})
            elif mtype == "input_audio_buffer.speech_stopped":
                session.speech_active = False
                session._user_audio_tail_until = time.time() + 0.5
                _rt_push_event(session, {"type": "speech_stopped"})
            elif mtype == "input_audio_buffer.committed":
                _rt_push_event(session, {"type": "committed"})
            elif mtype == "response.created":
                session.active_assistant_turn_id = None
                session.assistant_turn_break = True
                _rt_push_event(session, {"type": "response_start"})
            elif mtype in ("response.output_audio.delta", "response.audio.delta"):
                _rt_append_assistant_audio(session, msg.get("delta"))
            elif mtype in ("response.output_audio_transcript.delta", "response.audio_transcript.delta"):
                _rt_append_assistant_text(session, msg.get("delta") or "")
            elif mtype == "conversation.item.input_audio_transcription.delta":
                # OpenAI: incremental text for one committed item.
                delta = msg.get("delta")
                if delta:
                    item_id = str(msg.get("item_id") or "current")
                    session.user_live[item_id] = session.user_live.get(item_id, "") + delta
                    turn = _rt_get_or_create_turn(session, "user", turn_id=f"u_{item_id}", source="voice")
                    turn["text"] = session.user_live[item_id]
                    session._user_audio_tail_until = time.time() + 1.0
                    _rt_refresh_user_transcript(session, turn_id=turn["id"], turn_text=turn["text"])
            elif mtype == "conversation.item.input_audio_transcription.updated":
                # xAI emits the cumulative transcript of the item here.
                text = str(msg.get("transcript") or "")
                if text:
                    item_id = str(msg.get("item_id") or "current")
                    session.user_live[item_id] = text
                    turn = _rt_get_or_create_turn(session, "user", turn_id=f"u_{item_id}", source="voice")
                    turn["text"] = text
                    session._user_audio_tail_until = time.time() + 1.0
                    _rt_refresh_user_transcript(session, turn_id=turn["id"], turn_text=turn["text"])
            elif mtype == "conversation.item.input_audio_transcription.completed":
                item_id = str(msg.get("item_id") or "current")
                text = str(msg.get("transcript") or "").strip()
                session.user_live.pop(item_id, None)
                turn_id = None
                turn_text = None
                if text:
                    session.user_turns.append(text)
                    turn = _rt_get_or_create_turn(session, "user", turn_id=f"u_{item_id}", source="voice")
                    turn["text"] = text
                    turn_id = turn["id"]
                    turn_text = text
                if session.active_user_turn_id == f"u_{item_id}":
                    session.active_user_turn_id = None
                _rt_refresh_user_transcript(session, turn_id=turn_id, turn_text=turn_text)
            elif mtype == "conversation.item.input_audio_transcription.failed":
                logger.warning(f"Realtime STS input transcription failed: {_rt_error_message(msg.get('error'))}")
            elif mtype == "response.done":
                session.turn_count += 1
                session.assistant_turn_break = True
                session.active_assistant_turn_id = None
                response = msg.get("response") or {}
                if isinstance(response.get("usage"), dict):
                    _rt_record_ws_usage(session, response["usage"])
                if response.get("status") == "failed":
                    details = (response.get("status_details") or {}).get("error")
                    _rt_push_event(session, {"type": "notice", "message": _rt_error_message(details, "応答の生成に失敗しました")})
                _rt_push_event(session, {"type": "response_done"})
            elif mtype == "error":
                # Most provider errors are recoverable and the session stays
                # open; fatal ones close the socket and end this loop.
                message = _rt_error_message(msg.get("error"))
                logger.warning(f"Realtime STS provider error ({session.model_key}): {message}")
                _rt_push_event(session, {"type": "notice", "message": message})
    except asyncio.CancelledError:
        raise
    except websockets.exceptions.ConnectionClosedOK:
        session.stop_event.set()
    except Exception as exc:
        session.error = str(exc)
        session.status = "error"
        session.stop_event.set()
        _rt_push_event(session, {"type": "error", "message": str(exc)})
        with session.pending_cond:
            session.pending_cond.notify_all()


async def _rt_openai_translate_send_loop(session, ws):
    while not session.stop_event.is_set():
        item = await _rt_next_input(session)
        if item is None:
            return
        try:
            if item[0] == "audio":
                if item[1] and not session.input_closed:
                    await ws.send(json.dumps({
                        "type": "session.input_audio_buffer.append",
                        "audio": base64.b64encode(item[1]).decode("ascii"),
                    }))
            elif item[0] == "commit" and not session.input_closed:
                # Flush buffered audio; the server replies with session.closed.
                session.input_closed = True
                session.status = "speaking"
                await ws.send(json.dumps({"type": "session.close"}))
        except Exception as exc:
            logger.error(f"Realtime translation send error: {exc}")


async def _rt_openai_translate_receive_loop(session, ws):
    try:
        while True:
            raw = await ws.recv()
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", "replace")
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.output_audio.delta":
                _rt_append_assistant_audio(session, msg.get("delta"))
            elif mtype == "session.output_transcript.delta":
                _rt_append_assistant_text(session, msg.get("delta") or "")
            elif mtype == "session.input_transcript.delta":
                delta = msg.get("delta")
                if delta:
                    session.user_live["source"] = session.user_live.get("source", "") + delta
                    _rt_refresh_user_transcript(session)
            elif mtype == "session.closed":
                session.turn_count += 1
                _rt_push_event(session, {"type": "response_done"})
                session.stop_event.set()
                return
            elif mtype == "error":
                message = _rt_error_message(msg.get("error"))
                logger.warning(f"Realtime translation provider error: {message}")
                _rt_push_event(session, {"type": "notice", "message": message})
    except asyncio.CancelledError:
        raise
    except websockets.exceptions.ConnectionClosedOK:
        session.stop_event.set()
    except Exception as exc:
        session.error = str(exc)
        session.status = "error"
        session.stop_event.set()
        _rt_push_event(session, {"type": "error", "message": str(exc)})


def _rt_openai_xai_session_config(session, model_key):
    """session.update payload for OpenAI Realtime GA / xAI / OpenAI translation."""
    if session.provider == "xai":
        # xAI is OpenAI-Realtime compatible but uses a top-level turn_detection.
        return {
            "voice": session.params.get("voice") or "ara",
            "turn_detection": {"type": "server_vad"},
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": session.rate_in},
                    # Required for conversation.item.input_audio_transcription.* events.
                    "transcription": {"model": "grok-transcribe"},
                },
                "output": {"format": {"type": "audio/pcm", "rate": session.rate_out}},
            },
        }
    if model_key in OPENAI_TRANSLATE_MODELS:
        # Translation sessions accept only language / transcription / noise settings.
        return {
            "audio": {
                "input": {"transcription": {"model": OPENAI_TRANSLATE_TRANSCRIPTION_MODEL}},
                "output": {"language": session.params.get("target_lang") or "ja"},
            },
        }
    output = {
        "format": {"type": "audio/pcm", "rate": 24000},
        "voice": session.params.get("voice") or "alloy",
    }
    speed = session.params.get("speed")
    if speed is not None:
        output["speed"] = speed
    config = {
        "type": "realtime",
        "model": model_key,
        "output_modalities": ["audio"],
        "audio": {
            "input": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "transcription": {"model": OPENAI_RT_INPUT_TRANSCRIPTION_MODEL},
                "turn_detection": {"type": "server_vad"},
            },
            "output": output,
        },
    }
    effort = session.params.get("reasoning_effort")
    if effort and model_key in OPENAI_RT_REASONING_MODELS:
        config["reasoning"] = {"effort": effort}
    return config


_GPT_LIVE_MAX_INSTRUCTIONS_CHARS = 16000


def _rt_resolve_openai_live_instructions(user_obj, data, params):
    """Build startup instructions for GPT-Live (conversation or simultaneous translation)."""
    live_mode = str((params or {}).get("live_mode") or "conversation").strip().lower()
    thread_id = (data or {}).get("thread_id")
    th = None
    if thread_id and user_obj is not None:
        try:
            th = resolve_thread_for_user(thread_id, user_obj.id)
        except Exception as exc:
            logger.warning(f"GPT-Live thread lookup failed: {exc}")

    parts = []
    if live_mode == "translate":
        notices = get_user_auto_system_prompt_notices_config(user_obj) if user_obj is not None else _build_default_auto_system_prompt_notices_config()
        item = notices.get("gpt_live_translate") if isinstance(notices, dict) else None
        if isinstance(item, dict) and item.get("enabled", True):
            rendered = _render_gpt_live_translate_notice(item.get("text"), (params or {}).get("target_lang"))
            if rendered:
                parts.append(rendered)
        # In translation mode, omit general chat global/user prompts that could instruct
        # the model to converse instead of interpreting, while still honoring thread-local notes.
        if th is not None and th.custom_instruction and str(th.custom_instruction).strip():
            parts.append(str(th.custom_instruction).strip())
    else:
        include_global = th.include_global_instruction if th is not None and th.include_global_instruction is not None else True
        if include_global and user_obj is not None:
            if getattr(user_obj, "system_prompt", None) and (getattr(user_obj, "system_prompt_enabled", None) is None or user_obj.system_prompt_enabled):
                sp = user_obj.system_prompt
                if getattr(user_obj, "enable_e2ee", False):
                    try:
                        sp = decrypt_val(sp)
                    except Exception:
                        sp = ""
                if sp and str(sp).strip():
                    parts.append(str(sp).strip())
        if th is not None and user_obj is not None:
            try:
                _proj, project_prompt = resolve_project_prompt_for_thread(th, user_obj.id)
                if project_prompt and str(project_prompt).strip():
                    parts.append(str(project_prompt).strip())
            except Exception as exc:
                logger.warning(f"GPT-Live project prompt lookup failed: {exc}")
            if th.custom_instruction and str(th.custom_instruction).strip():
                parts.append(str(th.custom_instruction).strip())

    combined = "\n\n".join(p for p in parts if p).strip()
    if len(combined) > _GPT_LIVE_MAX_INSTRUCTIONS_CHARS:
        combined = combined[:_GPT_LIVE_MAX_INSTRUCTIONS_CHARS]
    return combined


def _rt_openai_live_session_config(session):
    """session.start payload for GPT-Live (all fields are fixed at startup)."""
    live_mode = str(session.params.get("live_mode") or "conversation").strip().lower()
    instructions = str(session.params.get("instructions") or "").strip()
    config = {
        "model": session.model_key,
        "audio": {
            "format": {"type": "audio/pcm", "rate": 24000},
            "output": {"voice": session.params.get("voice") or "marin"},
        },
    }
    if instructions:
        config["instructions"] = instructions
    eagerness = str(session.params.get("speech_eagerness") or "").strip().lower()
    if eagerness in OPENAI_LIVE_SPEECH_EAGERNESS_VALUES and session.model_key in OPENAI_LIVE_SPEECH_EAGERNESS_MODELS:
        config["speech_eagerness"] = eagerness
    if live_mode == "translate":
        # Simultaneous interpretation runs natively in GPT-Live without backend Responses delegation.
        config["delegation"] = {"type": "client"}
    else:
        # Reasoning and tool use are delegated to a Responses model.
        config["delegation"] = {
            "type": "responses",
            "responses": {"model": OPENAI_LIVE_DELEGATION_MODEL},
        }
    return config


async def _rt_openai_live_send_loop(session, ws):
    pending_byte = b""
    while not session.stop_event.is_set():
        item = await _rt_next_input(session)
        if item is None:
            return
        try:
            if item[0] == "audio":
                if item[1] and not session.input_closed:
                    chunk = pending_byte + item[1]
                    complete = len(chunk) - (len(chunk) % 2)
                    pending_byte = chunk[complete:]
                    if complete:
                        await ws.send(json.dumps({
                            "type": "session.input_audio.append",
                            "audio": base64.b64encode(chunk[:complete]).decode("ascii"),
                        }))
            elif item[0] == "mute":
                if not session.input_closed:
                    ev_type = "session.input_audio.mute" if item[1] else "session.input_audio.unmute"
                    await ws.send(json.dumps({"type": ev_type}))
            elif item[0] == "text":
                text = (item[1] or "").strip()
                if text and not session.input_closed:
                    # GPT-Live limits commentary.append to ~500 tokens per event and does not expose
                    # conversation.item.create; split long inputs and tag each event so acks/errors
                    # can be traced in server logs.
                    chunk_size = 400
                    for offset in range(0, len(text), chunk_size):
                        chunk = text[offset:offset + chunk_size]
                        event_id = f"txt_{secrets.token_hex(6)}"
                        await ws.send(json.dumps({
                            "type": "session.commentary.append",
                            "event_id": event_id,
                            "delegation_id": None,
                            "content": chunk,
                        }))
                        logger.info(
                            f"GPT-Live text sent sid={session.session_id} model={session.model_key} "
                            f"event_id={event_id} chars={len(chunk)}"
                        )
            elif item[0] == "commit" and not session.input_closed:
                # Graceful close: pending speech drains, then session.closed.
                session.input_closed = True
                session.status = "speaking"
                await ws.send(json.dumps({"type": "session.close"}))
        except Exception as exc:
            logger.error(f"GPT-Live send error: {exc}")


_LIVE_TURN_GAP_MS = 1500


def _rt_live_ms(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _rt_live_input_delta(session, delta, start_ms=None, end_ms=None):
    """Full-duplex input transcript: group by user timeline gaps, keeping assistant speech independent."""
    if not delta:
        return
    start_val = _rt_live_ms(start_ms)
    end_val = _rt_live_ms(end_ms)
    if start_val is not None and session._live_user_end_ms is not None:
        new_turn = (not session.active_user_turn_id) or ((start_val - session._live_user_end_ms) > _LIVE_TURN_GAP_MS)
    else:
        new_turn = (not session.active_user_turn_id) or (session.live_last_speaker == "assistant")
    if new_turn:
        text = session.user_live.pop("source", "").strip()
        if text:
            session.user_turns.append(text)
        turn = _rt_new_turn(session, "user", source="voice")
    else:
        turn = _rt_get_or_create_turn(session, "user", source="voice")
    if end_val is not None:
        session._live_user_end_ms = end_val
    elif start_val is not None:
        session._live_user_end_ms = start_val
    session.live_last_speaker = "user"
    session._user_audio_tail_until = time.time() + 1.2
    session.user_live["source"] = session.user_live.get("source", "") + delta
    turn["text"] += delta
    _rt_refresh_user_transcript(session, turn_id=turn["id"], turn_text=turn["text"])


def _rt_live_output_delta(session, delta, start_ms=None, end_ms=None):
    """Full-duplex output transcript: group by assistant timeline gaps independently of user overlap."""
    if not delta:
        return
    start_val = _rt_live_ms(start_ms)
    end_val = _rt_live_ms(end_ms)
    active_turn = session.dialogue_turn_map.get(session.active_assistant_turn_id) if session.active_assistant_turn_id else None
    waiting_for_first_text = active_turn is not None and not active_turn.get("text")
    if waiting_for_first_text:
        new_turn = False
    elif start_val is not None and session._live_assistant_end_ms is not None:
        new_turn = (not session.active_assistant_turn_id) or ((start_val - session._live_assistant_end_ms) > _LIVE_TURN_GAP_MS)
    else:
        new_turn = (not session.active_assistant_turn_id) or (session.live_last_speaker == "user")
    if new_turn:
        session.assistant_turn_break = True
        session.active_assistant_turn_id = None
        session.turn_count += 1
        _rt_push_event(session, {"type": "response_start"})
    if end_val is not None:
        session._live_assistant_end_ms = end_val
    elif start_val is not None:
        session._live_assistant_end_ms = start_val
    session.live_last_speaker = "assistant"
    _rt_append_assistant_text(session, delta)


def _rt_record_live_usage(session, usage):
    if not isinstance(usage, dict):
        return
    sec = _rt_live_ms(usage.get("seconds"))
    if sec is not None and sec >= 0:
        session.live_usage_seconds = sec


async def _rt_openai_live_receive_loop(session, ws):
    try:
        while True:
            raw = await ws.recv()
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", "replace")
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.output_audio.delta":
                _rt_append_assistant_audio(session, msg.get("delta"))
            elif mtype == "session.output_transcript.delta":
                _rt_live_output_delta(
                    session,
                    msg.get("delta") or "",
                    start_ms=msg.get("start_ms"),
                    end_ms=msg.get("end_ms"),
                )
            elif mtype == "session.input_transcript.delta":
                _rt_live_input_delta(
                    session,
                    msg.get("delta") or "",
                    start_ms=msg.get("start_ms"),
                    end_ms=msg.get("end_ms"),
                )
            elif mtype in ("session.commentary.appended", "session.thinking.appended", "session.instructions.appended"):
                logger.info(
                    f"GPT-Live context acknowledged sid={session.session_id} model={session.model_key} "
                    f"type={mtype} event_id={msg.get('event_id') or ''}"
                )
            elif mtype == "session.input_audio.muted":
                _rt_push_event(session, {"type": "status", "status": "muted"})
            elif mtype == "session.input_audio.unmuted":
                _rt_push_event(session, {"type": "status", "status": "ready"})
            elif mtype == "session.paused":
                session.status = "paused"
                _rt_push_event(session, {"type": "status", "status": "paused"})
            elif mtype == "session.resumed":
                session.status = "ready"
                _rt_push_event(session, {"type": "status", "status": "ready"})
            elif mtype == "session.usage.updated":
                _rt_record_live_usage(session, msg.get("usage"))
            elif mtype == "session.closed":
                _rt_record_live_usage(session, msg.get("usage"))
                reason = str(msg.get("reason") or "")
                if reason in ("expired", "content", "connection_lost"):
                    _rt_push_event(session, {"type": "notice", "message": f"GPT-Live session closed: {reason}"})
                _rt_push_event(session, {"type": "response_done"})
                session.stop_event.set()
                return
            elif mtype == "error":
                message = _rt_error_message(msg.get("error"))
                logger.warning(f"GPT-Live provider error: {message}")
                _rt_push_event(session, {"type": "notice", "message": message})
    except asyncio.CancelledError:
        raise
    except websockets.exceptions.ConnectionClosedOK:
        session.stop_event.set()
    except Exception as exc:
        session.error = str(exc)
        session.status = "error"
        session.stop_event.set()
        _rt_push_event(session, {"type": "error", "message": str(exc)})


async def _rt_openai_live_session_async(session):
    headers = {"Authorization": f"Bearer {session.api_key}"}
    async with websockets.connect("wss://api.openai.com/v1/live/sessions",
                                  additional_headers=headers, max_size=None) as ws:
        session.ws = ws
        await ws.send(json.dumps({"type": "session.start", "session": _rt_openai_live_session_config(session)}))
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=30)
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", "replace")
            msg = json.loads(raw)
            if msg.get("type") == "session.started":
                session.status = "ready"
                logger.info(
                    f"GPT-Live session started sid={session.session_id} model={session.model_key} "
                    f"live_mode={session.params.get('live_mode', 'conversation')} "
                    f"has_instructions={bool(session.params.get('instructions'))}"
                )
                _rt_push_event(session, {"type": "status", "status": "ready"})
                break
            if msg.get("type") == "error":
                raise RuntimeError(_rt_error_message(msg.get("error"), "Session setup failed"))
            if msg.get("type") == "session.closed":
                raise RuntimeError(f"GPT-Live session closed: {msg.get('reason') or 'unknown'}")
        recv_task = asyncio.ensure_future(_rt_openai_live_receive_loop(session, ws))
        send_task = asyncio.ensure_future(_rt_openai_live_send_loop(session, ws))
        await _rt_run_until_stopped(session, recv_task, send_task)


async def _rt_openai_xai_session_async(session):
    model_key = session.model_key
    is_translate = session.provider == "openai" and model_key in OPENAI_TRANSLATE_MODELS
    if session.provider == "xai":
        model_key = XAI_STS_MODEL_ALIASES.get(model_key, model_key)
        url = f"wss://{_XAI_API_HOST}/v1/realtime?model={model_key}"
    elif is_translate:
        url = f"wss://api.openai.com/v1/realtime/translations?model={model_key}"
    else:
        url = f"wss://api.openai.com/v1/realtime?model={model_key}"
    # GA Realtime: no OpenAI-Beta header (it switches the socket to the beta
    # protocol, which rejects the GA session shape).
    headers = {"Authorization": f"Bearer {session.api_key}"}

    async with websockets.connect(url, additional_headers=headers, max_size=None) as ws:
        session.ws = ws
        await ws.send(json.dumps({
            "type": "session.update",
            "session": _rt_openai_xai_session_config(session, model_key),
        }))

        # Wait for the session to be ready before streaming audio.
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=30)
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", "replace")
            msg = json.loads(raw)
            if msg.get("type") == "session.updated":
                session.status = "ready"
                _rt_push_event(session, {"type": "status", "status": "ready"})
                break
            if msg.get("type") == "error":
                raise RuntimeError(_rt_error_message(msg.get("error"), "Session setup failed"))

        if is_translate:
            recv_task = asyncio.ensure_future(_rt_openai_translate_receive_loop(session, ws))
            send_task = asyncio.ensure_future(_rt_openai_translate_send_loop(session, ws))
        else:
            recv_task = asyncio.ensure_future(_rt_openai_xai_receive_loop(session, ws))
            send_task = asyncio.ensure_future(_rt_openai_xai_send_loop(session, ws))
        await _rt_run_until_stopped(session, recv_task, send_task)


async def _rt_run_until_stopped(session, recv_task, send_task):
    while not session.stop_event.is_set():
        if time.time() - session.started_at > _rt_max_session_seconds(session):
            session.error = "最大セッション時間に達したため自動停止しました。"
            session.status = "stopped"
            session.stop_event.set()
            break
        if recv_task.done():
            break
        await asyncio.sleep(0.05)
    recv_task.cancel()
    send_task.cancel()
    for task in (recv_task, send_task):
        try:
            await task
        except BaseException:
            pass
