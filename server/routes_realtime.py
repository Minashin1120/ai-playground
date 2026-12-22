def _persist_voice_exchange_messages(
    *,
    thread_id,
    model_key,
    user_text,
    assistant_text_clean,
    assistant_thought_clean,
    audio_url,
    in_fname,
    thought_data_builder,
    parent_id=None,
    resolve_latest_parent=True,
):
    """Persist a user+assistant voice exchange pair and return (user_msg, assistant_msg)."""
    thought_tag = f"<thought>\n{assistant_thought_clean}\n</thought>\n" if assistant_thought_clean else ""
    audio_tag = f'\n<audio controls src="{audio_url}" class="w-full mt-2"></audio>\n' if audio_url else ""
    assistant_content = thought_tag + (assistant_text_clean + "\n" if assistant_text_clean else "") + audio_tag

    u_content = encrypt_val(user_text) if current_user.enable_e2ee else user_text
    a_content = encrypt_val(assistant_content) if current_user.enable_e2ee else assistant_content
    user_tokens_in = count_tokens_for_display(user_text, model_key)
    assistant_tokens_out = count_tokens_for_display(assistant_text_clean, model_key)
    if assistant_thought_clean:
        assistant_tokens_out += count_tokens_for_display(assistant_thought_clean, model_key)

    if resolve_latest_parent and parent_id is None:
        last_msg = Message.query.filter_by(thread_id=thread_id).order_by(Message.id.desc()).first()
        if last_msg:
            parent_id = last_msg.id

    user_msg = Message(
        thread_id=thread_id,
        role='user',
        content=u_content,
        image_url=json.dumps([f"{current_user.id}/{in_fname}"]) if in_fname else None,
        is_encrypted=current_user.enable_e2ee,
        parent_id=parent_id,
        model=model_key,
        tokens_in=user_tokens_in,
        tokens=sum_token_counts(user_tokens_in, None),
    )
    db.session.add(user_msg)
    safe_db_commit()

    thought_data = thought_data_builder(user_tokens_in, assistant_tokens_out)
    assistant_msg = Message(
        thread_id=thread_id,
        role='assistant',
        content=a_content,
        model=model_key,
        is_encrypted=current_user.enable_e2ee,
        parent_id=user_msg.id,
        thought_data=thought_data,
        tokens_out=assistant_tokens_out,
        tokens=sum_token_counts(None, assistant_tokens_out),
    )
    db.session.add(assistant_msg)
    safe_db_commit()
    return user_msg, assistant_msg


# -----------------------------------------------------------------------------
# Lyria RealTime studio API
# -----------------------------------------------------------------------------
@app.route('/api/gemini/music/start', methods=['POST'])
@login_required
def gemini_music_start():
    _lyria_purge_old_sessions()
    data = request.get_json(silent=True) or {}
    gemini_runtime = _resolve_gemini_runtime(current_user)
    if gemini_runtime.get("backend") == "vertex_ai":
        return jsonify({'error': 'Lyria RealTimeはVertex AIでは利用できません。Gemini APIキーを使用してください。'}), 400
    model_specific_key = _get_model_specific_api_key(current_user, LYRIA_REALTIME_MODEL)
    key = model_specific_key or gemini_runtime.get("api_key")
    if not key:
        return jsonify({'error': 'Gemini API Key not configured'}), 400

    prompts = _normalize_lyria_prompts(data.get("weighted_prompts"))
    if not prompts:
        return jsonify({'error': 'プロンプトを入力してください'}), 400
    config = _normalize_lyria_config(data.get("config"))

    session_id = f"lyria_{int(time.time())}_{secrets.token_hex(8)}"
    session = LyriaSession(session_id, current_user.id, key, prompts, config)
    try:
        # Later requests may reach another gunicorn worker; they talk to this
        # worker's session through Redis.
        _lyria_start_bridged_session(session, current_user.enable_e2ee)
    except Exception as exc:
        logger.error(f"Lyria RealTime session start failed: {exc}")
        with LYRIA_SESSIONS_LOCK:
            LYRIA_SESSIONS.pop(session_id, None)
        return jsonify({'error': 'Lyria RealTimeのセッションを開始できませんでした'}), 503
    return jsonify({'session_id': session_id})


@app.route('/api/gemini/music/stream')
@login_required
def gemini_music_stream():
    meta = _lyria_get_session(request.args.get('session_id'))
    if not meta:
        return jsonify({'error': 'Session not found'}), 404
    session_id = meta['session_id']
    ev_key = _lyria_key("ev", session_id)
    meta_key = _lyria_key("meta", session_id)

    def generate():
        try:
            # Status only: the server keeps the recording for saving, so a
            # reconnecting client just resumes the live deltas.
            yield f"data: {json.dumps({'snapshot': True, 'status': meta.get('status') or 'connecting'})}\n\n"
            deadline = time.time() + LYRIA_BRIDGE_TTL_SECONDS
            last_sent = time.time()
            while time.time() < deadline:
                item = redis_conn.blpop([ev_key], timeout=1)
                if not item:
                    if not redis_conn.exists(meta_key):
                        yield f"data: {json.dumps({'final': True, 'status': 'closed'})}\n\n"
                        break
                    if time.time() - last_sent > 15:
                        last_sent = time.time()
                        yield ": keep-alive\n\n"
                    continue
                raw = item[1]
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", "replace")
                yield f"data: {raw}\n\n"
                last_sent = time.time()
                try:
                    ev = json.loads(raw)
                except Exception:
                    ev = {}
                if ev.get("final") or ev.get("error"):
                    break
        except GeneratorExit:
            pass
        except Exception:
            logger.exception("Lyria RealTime stream error")

    return Response(
        stream_with_context(generate()),
        mimetype='text/event-stream',
        headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
    )


@app.route('/api/gemini/music/command', methods=['POST'])
@login_required
def gemini_music_command():
    data = request.get_json(silent=True) or {}
    meta = _lyria_get_session(data.get('session_id'))
    if not meta:
        return jsonify({'error': 'Session not found'}), 404
    if meta.get('status') in ("closed", "error"):
        return jsonify({'error': 'セッションは終了しています'}), 400
    ctype = str(data.get('type') or '')
    if ctype not in ("prompts", "config", "control"):
        return jsonify({'error': 'Invalid command type'}), 400
    command = {'type': ctype}
    for field in ('weighted_prompts', 'config', 'reset_context', 'action'):
        if field in data:
            command[field] = data.get(field)
    _lyria_send_command(meta['session_id'], command)
    return jsonify({'status': 'ok'})


@app.route('/api/gemini/music/cancel', methods=['POST'])
@login_required
def gemini_music_cancel():
    data = request.get_json(silent=True) or {}
    meta = _lyria_get_session(data.get('session_id'))
    if not meta:
        return jsonify({'error': 'Session not found'}), 404
    _lyria_send_command(meta['session_id'], {'type': 'cancel'})
    return jsonify({'status': 'ok'})


@app.route('/api/gemini/music/save', methods=['POST'])
@login_required
def gemini_music_save():
    data = request.get_json(silent=True) or {}
    meta = _lyria_get_session(data.get('session_id'))
    if not meta:
        return jsonify({'error': 'Session not found'}), 404
    session_id = meta['session_id']
    thread_id = data.get('thread_id')
    # The owning worker holds the audio: it stops the stream, stores the
    # recording and messages, and hands the result back through Redis.
    _lyria_send_command(session_id, {'type': 'save', 'thread_id': str(thread_id) if thread_id else None})
    item = redis_conn.blpop([_lyria_key("res", session_id)], timeout=LYRIA_SAVE_WAIT_SECONDS)
    if not item:
        return jsonify({'error': '保存がタイムアウトしました。しばらくしてからもう一度お試しください。'}), 504
    try:
        result = json.loads(item[1])
    except Exception:
        return jsonify({'error': '保存結果を読み取れませんでした'}), 500
    status = int(result.pop('_status', 200) or 200)
    redis_conn.delete(_lyria_key("res", session_id))
    return jsonify(result), status


# -----------------------------------------------------------------------------
# True real-time STS session API (OpenAI Realtime / Grok Voice / Gemini native-audio)
# -----------------------------------------------------------------------------
@app.route('/api/realtime/start', methods=['POST'])
@login_required
def realtime_start():
    _rt_purge_old_sessions()
    data = request.get_json(silent=True) or {}
    model_key = (data.get('model') or "").strip()
    if not _rt_is_conversation_model(model_key):
        return jsonify({'error': 'このモデルはリアルタイム会話セッションに対応していません'}), 400
    model_key = XAI_STS_MODEL_ALIASES.get(model_key, model_key)
    provider = get_sts_provider(model_key)

    key, gemini_runtime = _rt_resolve_api_key(current_user, model_key, provider)
    use_vertex = provider == "google" and (gemini_runtime or {}).get("backend") == "vertex_ai"
    if not key and use_vertex:
        # Vertex AI authenticates with ADC / the stored service account instead
        # of a Gemini API key. Keep the placeholder out of any client response.
        key = "__vertex_ai__"
    if not key:
        labels = {"google": "Gemini", "openai": "OpenAI", "xai": "xAI"}
        return jsonify({'error': f'{labels.get(provider, "API")} API Key not configured'}), 400

    params = _normalize_rt_params(provider, model_key, data)
    if model_key in OPENAI_LIVE_MODELS:
        live_instructions = _rt_resolve_openai_live_instructions(current_user, data, params)
        if live_instructions:
            params["instructions"] = live_instructions
    if use_vertex:
        # The account's backend selection wins even when an API key also exists.
        params["gemini_runtime"] = gemini_runtime
    session_id = f"rt_{int(time.time())}_{secrets.token_hex(8)}"
    session = RtSession(session_id, current_user.id, model_key, key, params)
    try:
        # The other requests of this session may be served by another gunicorn
        # worker; they reach this worker's provider session through Redis.
        _rt_start_bridged_session(session, current_user.enable_e2ee)
    except Exception as exc:
        logger.error(f"Realtime STS session start failed: {exc}")
        with RT_SESSIONS_LOCK:
            RT_SESSIONS.pop(session_id, None)
        return jsonify({'error': 'リアルタイムセッションを開始できませんでした'}), 503
    if model_key in OPENAI_LIVE_MODELS:
        logger.info(
            f"Realtime GPT-Live start sid={session_id} model={model_key} user={current_user.id} "
            f"live_mode={params.get('live_mode', 'conversation')} target_lang={params.get('target_lang', '')} "
            f"speech_eagerness={params.get('speech_eagerness', '')} "
            f"has_instructions={bool(params.get('instructions'))}"
        )
    return jsonify({
        'session_id': session_id,
        'rate_in': session.rate_in,
        'rate_out': session.rate_out,
        'provider': provider,
        'full_duplex': _rt_is_full_duplex_model(model_key),
        'live_mode': params.get('live_mode', 'conversation'),
    })


@app.route('/api/realtime/stream')
@login_required
def realtime_stream():
    meta = _rt_get_session(request.args.get('session_id'))
    if not meta:
        return jsonify({'error': 'Session not found'}), 404
    session_id = meta['session_id']
    ev_key = _rt_key("ev", session_id)
    meta_key = _rt_key("meta", session_id)

    def generate():
        try:
            yield f"data: {json.dumps({'type': 'status', 'status': meta.get('status') or 'connecting'}, ensure_ascii=False)}\n\n"
            deadline = time.time() + RT_BRIDGE_TTL_SECONDS
            last_sent = time.time()
            while time.time() < deadline:
                item = redis_conn.blpop([ev_key], timeout=1)
                if not item:
                    if not redis_conn.exists(meta_key):
                        # Session saved / cancelled / expired elsewhere.
                        yield f"data: {json.dumps({'type': 'final', 'status': 'closed'}, ensure_ascii=False)}\n\n"
                        break
                    if time.time() - last_sent > 15:
                        last_sent = time.time()
                        yield ": keep-alive\n\n"
                    continue
                raw = item[1]
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", "replace")
                yield f"data: {raw}\n\n"
                last_sent = time.time()
                try:
                    ev_type = json.loads(raw).get("type")
                except Exception:
                    ev_type = None
                if ev_type == "final":
                    break
        except GeneratorExit:
            pass
        except Exception:
            logger.exception("Realtime STS stream error")

    return Response(
        stream_with_context(generate()),
        mimetype='text/event-stream',
        headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
    )


@app.route('/api/realtime/audio', methods=['POST'])
@login_required
def realtime_audio():
    meta = _rt_get_session(request.args.get('session_id'))
    if not meta:
        return jsonify({'error': 'Session not found'}), 404
    if meta.get('status') in ("closed", "error", "stopped"):
        return jsonify({'error': 'セッションは終了しています'}), 400
    data = request.get_data(cache=False)
    if not data or len(data) > RT_AUDIO_POST_MAX:
        return jsonify({'error': 'Invalid audio payload'}), 400
    _rt_send_command(meta['session_id'], b"A" + data)
    return jsonify({'status': 'ok'})


@app.route('/api/realtime/text', methods=['POST'])
@login_required
def realtime_text():
    data = request.get_json(silent=True) or {}
    meta = _rt_get_session(data.get('session_id'))
    if not meta:
        return jsonify({'error': 'Session not found'}), 404
    if meta.get('status') in ("closed", "error", "stopped"):
        return jsonify({'error': 'セッションは終了しています'}), 400
    model_key = meta.get('model') or ''
    if not _rt_supports_text_input(model_key):
        logger.warning(f"Realtime text denied for audio-only model={model_key} user={current_user.id}")
        return jsonify({'error': 'このモデルは音声入力専用です'}), 400
    text = str(data.get('text') or '').strip()
    if not text or len(text) > RT_TEXT_POST_MAX:
        return jsonify({'error': 'Invalid text payload'}), 400
    _rt_send_command(meta['session_id'], b"T" + text.encode("utf-8"))
    logger.info(
        f"Realtime text accepted sid={meta['session_id']} model={model_key} user={current_user.id} chars={len(text)}"
    )
    return jsonify({'status': 'ok'})


@app.route('/api/realtime/mute', methods=['POST'])
@login_required
def realtime_mute():
    data = request.get_json(silent=True) or {}
    meta = _rt_get_session(data.get('session_id'))
    if not meta:
        return jsonify({'error': 'Session not found'}), 404
    if meta.get('status') in ("closed", "error", "stopped"):
        return jsonify({'error': 'セッションは終了しています'}), 400
    muted = bool(data.get('muted'))
    _rt_send_command(meta['session_id'], b"M1" if muted else b"M0")
    return jsonify({'status': 'ok', 'muted': muted})


@app.route('/api/realtime/commit', methods=['POST'])
@login_required
def realtime_commit():
    data = request.get_json(silent=True) or {}
    meta = _rt_get_session(data.get('session_id'))
    if not meta:
        return jsonify({'error': 'Session not found'}), 404
    if meta.get('status') in ("closed", "error", "stopped"):
        return jsonify({'error': 'セッションは終了しています'}), 400
    _rt_send_command(meta['session_id'], b"C")
    return jsonify({'status': 'ok'})


@app.route('/api/realtime/cancel', methods=['POST'])
@login_required
def realtime_cancel():
    data = request.get_json(silent=True) or {}
    meta = _rt_get_session(data.get('session_id'))
    if not meta:
        return jsonify({'error': 'Session not found'}), 404
    _rt_send_command(meta['session_id'], b"X")
    return jsonify({'status': 'ok'})


@app.route('/api/realtime/save', methods=['POST'])
@login_required
def realtime_save():
    data = request.get_json(silent=True) or {}
    meta = _rt_get_session(data.get('session_id'))
    if not meta:
        return jsonify({'error': 'Session not found'}), 404
    session_id = meta['session_id']
    thread_id = data.get('thread_id')
    request_payload = json.dumps({'thread_id': str(thread_id) if thread_id else None})
    # The owning worker holds the audio: it finishes the provider session,
    # stores the messages and hands the result back through Redis.
    _rt_send_command(session_id, b"F" + request_payload.encode("utf-8"))
    item = redis_conn.blpop([_rt_key("res", session_id)], timeout=RT_SAVE_WAIT_SECONDS)
    if not item:
        return jsonify({'error': '保存がタイムアウトしました。しばらくしてからもう一度お試しください。'}), 504
    try:
        result = json.loads(item[1])
    except Exception:
        return jsonify({'error': '保存結果を読み取れませんでした'}), 500
    status = int(result.pop('_status', 200) or 200)
    redis_conn.delete(_rt_key("res", session_id))
    return jsonify(result), status


GEMINI_LIVE_CONSTRAINED_URL = (
    'wss://generativelanguage.googleapis.com/ws/'
    'google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContentConstrained'
)
GEMINI_LIVE_TOKEN_TTL_MINUTES = 30


@app.route('/api/gemini/session', methods=['POST'])
@login_required
def gemini_session():
    """Issue a one-use ephemeral token for a browser-direct Gemini Live session.

    Official Gemini API docs ("Ephemeral tokens"): create a short-lived token
    with v1beta auth_tokens, then connect with
    BidiGenerateContentConstrained?access_token=...  Audio then travels
    directly between the browser and Gemini instead of through this server.
    Vertex AI does not support ephemeral tokens, so it keeps using the
    server-held /api/realtime session.
    """
    data = request.get_json(silent=True) or {}
    model_key = (data.get('model') or "").strip()
    if model_key not in STS_MODELS or get_sts_provider(model_key) != 'google':
        return jsonify({'error': 'Invalid Gemini Live model'}), 400

    gemini_runtime = _resolve_gemini_runtime(current_user)
    if gemini_runtime.get("backend") == "vertex_ai":
        logger.info("Gemini Live: Vertex AI backend, using server session (model=%s)", model_key)
        return jsonify({'direct': False, 'reason': 'vertex_ai'})

    key = _get_model_specific_api_key(current_user, model_key) or gemini_runtime.get("api_key")
    if not key:
        return jsonify({'error': 'Gemini API Key not configured'}), 400

    # No live_connect_constraints: the browser sends the full setup message
    # (voice / thinking / translation / transcription) chosen in the panel.
    client = _get_gemini_client(api_key=key, api_version='v1beta')
    if not client:
        return jsonify({'error': 'Gemini client not configured'}), 400

    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(minutes=GEMINI_LIVE_TOKEN_TTL_MINUTES)
    try:
        token = client.auth_tokens.create(config={
            'uses': 1,
            'expire_time': expires_at,
            'new_session_expire_time': now + timedelta(minutes=1),
        })
    except Exception as exc:
        logger.error("Gemini Live ephemeral token creation failed (model=%s): %s", model_key, exc)
        return jsonify({'direct': False, 'reason': 'token_error'}), 502

    meta = STS_MODELS.get(model_key, {})
    logger.info("Gemini Live ephemeral token issued (model=%s)", model_key)
    return jsonify({
        'direct': True,
        'token': token.name,
        'url': GEMINI_LIVE_CONSTRAINED_URL,
        'expires_at': expires_at.isoformat(),
        'rate_in': int(meta.get('rate_in') or 16000),
        'rate_out': int(meta.get('rate_out') or 24000),
    })

@app.route('/api/gemini/save_sts', methods=['POST'])
@login_required
def save_sts_direct():
    data = request.get_json(silent=True) or {}
    thread_id = data.get('thread_id')
    model_key = data.get('model')
    user_text = data.get('user_text')
    assistant_text = data.get('assistant_text')
    assistant_thought = data.get('assistant_thought')
    audio_base64 = data.get('audio_base64') # Assistant audio
    user_audio_base64 = data.get('user_audio_base64') # User audio recorded by client
    
    t = resolve_thread_for_user(thread_id, current_user.id)
    if not t:
        return jsonify({'error': 'Invalid thread'}), 403
    if model_key not in STS_MODELS or get_sts_provider(model_key) != 'google':
        return jsonify({'error': 'Invalid Gemini Live model'}), 400
    thread_db_id = t.id
    for text_value in (user_text, assistant_text, assistant_thought):
        if text_value is not None and len(str(text_value)) > 500_000:
            return jsonify({'error': 'Transcript is too large'}), 413

    raw_turns = data.get('turns')
    if (
        isinstance(raw_turns, list)
        and raw_turns
        and model_key not in GEMINI_LIVE_TRANSCRIBE_MODELS
    ):
        if len(raw_turns) > 200:
            return jsonify({'error': 'Too many turns'}), 400
        total_chars = 0
        normalized_turns = []
        for item in raw_turns:
            if not isinstance(item, dict):
                continue
            role = str(item.get('role') or '').strip().lower()
            if role not in ('user', 'assistant'):
                continue
            t_text = str(item.get('text') or '').strip()
            t_thought = str(item.get('thought') or '').strip() if role == 'assistant' else ''
            t_audio_b64 = str(item.get('audio_base64') or '').strip() if role == 'assistant' else ''
            t_user_audio_b64 = str(item.get('user_audio_base64') or '').strip() if role == 'user' else ''
            total_chars += len(t_text) + len(t_thought)
            if total_chars > 500_000:
                return jsonify({'error': 'Transcript is too large'}), 413
            if role == 'user' and not t_text and not t_user_audio_b64:
                continue
            if role == 'assistant' and not t_text and not t_thought and not t_audio_b64:
                continue
            normalized_turns.append({
                'role': role,
                'text': t_text,
                'thought': t_thought,
                'audio_base64': t_audio_b64,
                'user_audio_base64': t_user_audio_b64,
            })

        if normalized_turns:
            total_audio_in_ms = _usage_value(data, 'audio_in_ms') or 0
            total_audio_out_ms = 0
            total_decoded_bytes = 0
            last_assistant_idx = max(
                (idx for idx, item in enumerate(normalized_turns) if item['role'] == 'assistant'),
                default=-1,
            )
            direct_call = ModelUsageCall(model_key, 'google')
            client_usage = data.get('usage_metadata') or data.get('usage')
            if isinstance(client_usage, dict):
                direct_call.update_usage(client_usage)
            try:
                parent_id = None
                last_msg = Message.query.filter_by(thread_id=thread_db_id).order_by(Message.id.desc()).first()
                if last_msg:
                    parent_id = last_msg.id
                saved_turns = 0
                for idx, item in enumerate(normalized_turns):
                    if item['role'] == 'user':
                        turn_in_fname = None
                        if item['user_audio_base64']:
                            try:
                                u_bytes = _decode_base64_limited(item['user_audio_base64'], _AUDIO_INPUT_MAX_BYTES - total_decoded_bytes)
                                total_decoded_bytes += len(u_bytes)
                                if not total_audio_in_ms:
                                    total_audio_in_ms += _probe_duration_ms(u_bytes, "webm") or 0
                                turn_in_fname, _ = _save_user_audio(current_user.id, u_bytes, ".webm", current_user.enable_e2ee)
                            except Exception as e:
                                logger.error(f"Failed to save per-turn direct user audio: {e}")
                        u_display = item['text'] or "Voice message"
                        u_content = encrypt_val(u_display) if current_user.enable_e2ee else u_display
                        u_tokens = count_tokens_for_display(u_display, model_key)
                        msg = Message(
                            thread_id=thread_db_id,
                            role='user',
                            content=u_content,
                            image_url=json.dumps([f"{current_user.id}/{turn_in_fname}"]) if turn_in_fname else None,
                            is_encrypted=current_user.enable_e2ee,
                            parent_id=parent_id,
                            model=model_key,
                            tokens_in=u_tokens,
                            tokens=sum_token_counts(u_tokens, None),
                        )
                    else:
                        turn_audio_url = None
                        if item['audio_base64']:
                            try:
                                a_bytes = _decode_base64_limited(item['audio_base64'], _AUDIO_INPUT_MAX_BYTES - total_decoded_bytes)
                                total_decoded_bytes += len(a_bytes)
                                total_audio_out_ms += _pcm_duration_ms(a_bytes, rate=24000)
                                wav_bytes = _pcm_to_wav_bytes(a_bytes, rate=24000)
                                out_fname, _ = _save_user_audio(current_user.id, wav_bytes, ".wav", current_user.enable_e2ee)
                                turn_audio_url = f"/files/{current_user.id}/{out_fname}"
                            except Exception as e:
                                logger.error(f"Failed to save per-turn direct assistant audio: {e}")
                        thought_tag = f"<thought>\n{item['thought']}\n</thought>\n" if item['thought'] else ""
                        audio_tag = f'\n<audio controls src="{turn_audio_url}" class="w-full mt-2"></audio>\n' if turn_audio_url else ""
                        a_raw = thought_tag + (item['text'] + "\n" if item['text'] else "") + audio_tag
                        a_content = encrypt_val(a_raw) if current_user.enable_e2ee else a_raw
                        a_tokens = count_tokens_for_display(item['text'], model_key)
                        if item['thought']:
                            a_tokens += count_tokens_for_display(item['thought'], model_key)
                        sts_thought_data = None
                        if idx == last_assistant_idx:
                            direct_dur_ms = _usage_value(data, 'duration_ms') or max(total_audio_in_ms + total_audio_out_ms, total_audio_out_ms)
                            if total_audio_in_ms:
                                direct_call.record['audio_in_ms'] = total_audio_in_ms
                            if total_audio_out_ms:
                                direct_call.record['audio_out_ms'] = total_audio_out_ms
                            if direct_dur_ms:
                                direct_call.record['duration_ms'] = direct_dur_ms
                            direct_call.finished = True
                            sts_thought_data = _encode_usage_thought_data([direct_call.snapshot()], current_user.enable_e2ee)
                        msg = Message(
                            thread_id=thread_db_id,
                            role='assistant',
                            content=a_content,
                            model=model_key,
                            is_encrypted=current_user.enable_e2ee,
                            parent_id=parent_id,
                            thought_data=sts_thought_data,
                            tokens_out=a_tokens,
                            tokens=sum_token_counts(None, a_tokens),
                        )
                    db.session.add(msg)
                    safe_db_commit()
                    parent_id = msg.id
                    saved_turns += 1
                logger.info(f"Direct Gemini STS saved per-turn model={model_key} turns={saved_turns}")
                return jsonify({'status': 'ok', 'thread_id': t.public_id, 'saved_turns': saved_turns})
            except Exception as e:
                logger.error(f"Failed to save per-turn STS messages: {e}")
                try:
                    db.session.rollback()
                except Exception:
                    pass
                return jsonify({'error': str(e)}), 500

    # Save Assistant Audio (Gemini returns PCM 24kHz)
    audio_url = None
    audio_out_ms = 0
    if audio_base64:
        try:
            audio_data = _decode_base64_limited(audio_base64, _AUDIO_INPUT_MAX_BYTES)
            audio_out_ms = _pcm_duration_ms(audio_data, rate=24000)
            wav_bytes = _pcm_to_wav_bytes(audio_data, rate=24000)
            out_fname, _ = _save_user_audio(current_user.id, wav_bytes, ".wav", current_user.enable_e2ee)
            audio_url = f"/files/{current_user.id}/{out_fname}"
        except Exception as e:
            logger.error(f"Failed to save assistant audio: {e}")

    # Save User Audio (Client sends WebM/Opus)
    in_fname = None
    audio_in_ms = _usage_value(data, 'audio_in_ms') or 0
    if user_audio_base64:
        try:
            user_audio_data = _decode_base64_limited(user_audio_base64, _AUDIO_INPUT_MAX_BYTES)
            if not audio_in_ms:
                audio_in_ms = _probe_duration_ms(user_audio_data, "webm") or 0
            in_fname, _ = _save_user_audio(current_user.id, user_audio_data, ".webm", current_user.enable_e2ee)
        except Exception as e:
            logger.error(f"Failed to save user audio: {e}")

    user_text = (user_text or "Voice message").strip()
    assistant_text_clean = (assistant_text or "").strip()
    assistant_thought_clean = (assistant_thought or "").strip()

    try:
        def _build_direct_thought(_user_tokens_in, _assistant_tokens_out):
            direct_call = ModelUsageCall(model_key, 'google')
            client_usage = data.get('usage_metadata') or data.get('usage')
            if isinstance(client_usage, dict):
                direct_call.update_usage(client_usage)
            direct_dur_ms = _usage_value(data, 'duration_ms') or max(audio_in_ms + audio_out_ms, audio_out_ms)
            if audio_in_ms:
                direct_call.record['audio_in_ms'] = audio_in_ms
            if audio_out_ms:
                direct_call.record['audio_out_ms'] = audio_out_ms
            if direct_dur_ms:
                direct_call.record['duration_ms'] = direct_dur_ms
            direct_call.finished = True
            return _encode_usage_thought_data([direct_call.snapshot()], current_user.enable_e2ee)

        _persist_voice_exchange_messages(
            thread_id=thread_db_id,
            model_key=model_key,
            user_text=user_text,
            assistant_text_clean=assistant_text_clean,
            assistant_thought_clean=assistant_thought_clean,
            audio_url=audio_url,
            in_fname=in_fname,
            thought_data_builder=_build_direct_thought,
        )
        return jsonify({'status': 'ok', 'thread_id': t.public_id})
    except Exception as e:
        logger.error(f"Failed to save STS message: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/robots.txt')
def robots_txt():
    # Allow landing and auth pages, but disallow private/API paths
    lines = [
        "User-agent: *",
        "Disallow: /files/",
        "Disallow: /api/",
        "Disallow: /thread/",
        "Disallow: /chat/",
        "Allow: /login",
        "Allow: /signup",
        "Allow: /landing",
        "Allow: /help",
        "Allow: /changelog",
        "Allow: /"
    ]
    return Response("\n".join(lines), mimetype="text/plain")

def _add_file_privacy_headers(resp):
    resp.headers["X-Robots-Tag"] = "noindex, nofollow"
    resp.headers["Cache-Control"] = "private, no-cache, no-store, must-revalidate"
    resp.headers["Vary"] = "Cookie"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    return resp

# File extensions whose contents can contain active scripts (HTML / SVG) when
# rendered inline.  They are now uploadable (the create_file tool can produce
# them), but serving them as their native MIME would let a browser execute any
# embedded script, so /files/ forces them to download instead of rendering.
# XML is included because browsers run XHTML-namespaced <script> in XML documents.
_FILE_FORCE_DOWNLOAD_EXTS = {
    '.html', '.htm', '.xhtml', '.xht', '.shtml', '.svg', '.svgz',
    '.xml', '.xsl', '.xslt', '.mht', '.mhtml',
}

def _add_thumb_cache_headers(resp, etag=None):
    resp.headers["X-Robots-Tag"] = "noindex, nofollow"
    resp.headers["Cache-Control"] = "private, max-age=86400, stale-while-revalidate=604800"
    resp.headers["Vary"] = "Cookie"
    if etag:
        resp.headers["ETag"] = f'"{etag}"'
    return resp

def _unreadable_file_http_response(filename, is_thumb):
    """Distinguish a file whose encryption key is unavailable (exists but cannot
    be decrypted) from a genuinely-missing file.  409 + JSON lets the frontend
    show a clear warning instead of a broken thumbnail."""
    resp = jsonify({
        "error": "encryption_key_mismatch",
        "message": "このファイルは暗号キーが一致しないため閲覧できません",
        "unreadable": True,
        "filename": filename,
        "thumbnail": bool(is_thumb),
    })
    resp.status_code = 409
    resp.headers["Cache-Control"] = "no-store"
    return resp
