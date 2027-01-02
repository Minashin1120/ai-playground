# -----------------------------------------------------------
# Math steps API
# 数学ステップ解説の進捗保存と「もっとやさしく」の再生成。
# 本文・プロンプト・回答はログに出さない。
# -----------------------------------------------------------

def _math_steps_int(value, low, high, default=0):
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(low, min(high, number))


def _math_steps_part_depth(value, default=1):
    try:
        depth = int(value)
    except (TypeError, ValueError):
        depth = default
    return max(1, min(MATH_STEPS_MAX_SIMPLIFY_DEPTH, depth))


def _math_steps_part_mode(value):
    return "why" if str(value or "").strip().lower() == "why" else None


def _clean_math_steps_parts(value, fallback_title="", depth=None, mode=None):
    """Normalize one stored/returned replacement list (title + Markdown body + depth [+ mode])."""
    if not isinstance(value, list):
        return []
    fallback = str(fallback_title or "").strip()[:MATH_STEPS_MAX_EXPANDED_TITLE]
    explicit_mode = _math_steps_part_mode(mode) if mode is not None else None
    parts = []
    for item in value[:MATH_STEPS_MAX_EXPANDED_PER_STEP]:
        if not isinstance(item, dict):
            continue
        body = str(item.get("body") or "").strip()[:MATH_STEPS_MAX_SIMPLIFIED_PER_STEP]
        if not body:
            continue
        title = str(item.get("title") or "").strip()[:MATH_STEPS_MAX_EXPANDED_TITLE]
        part_depth = (
            _math_steps_part_depth(depth)
            if depth is not None
            else _math_steps_part_depth(item.get("depth"), default=1)
        )
        part_mode = explicit_mode if mode is not None else _math_steps_part_mode(item.get("mode"))
        entry = {"title": title or fallback, "body": body, "depth": part_depth}
        if part_mode:
            entry["mode"] = part_mode
        parts.append(entry)
    return parts


def _load_math_steps_state(raw):
    """Parse a stored state JSON into the clamped canonical shape."""
    data = raw
    if isinstance(raw, str):
        try:
            data = json.loads(raw) if raw.strip() else None
        except (TypeError, ValueError):
            data = None
    if not isinstance(data, dict):
        data = {}
    current = _math_steps_int(data.get("current"), 0, MATH_STEPS_MAX_CURRENT, 0)
    max_reached = _math_steps_int(data.get("max_reached"), 0, MATH_STEPS_MAX_CURRENT, current)
    max_reached = max(max_reached, current)
    simplified = {}
    total_chars = 0
    raw_simplified = data.get("simplified")
    if isinstance(raw_simplified, dict):
        for key, value in raw_simplified.items():
            key_text = str(key)
            if not key_text.isdigit() or len(key_text) > 4:
                continue
            value_text = str(value or "")
            if not value_text:
                continue
            remaining = MATH_STEPS_MAX_SIMPLIFIED_TOTAL - total_chars
            if remaining <= 0:
                break
            limit = min(MATH_STEPS_MAX_SIMPLIFIED_PER_STEP, remaining)
            simplified[key_text] = value_text[:limit]
            total_chars += len(simplified[key_text])
    # 「もっとやさしく」 replaces a step with smaller easier steps. The list is
    # keyed by the original step index, exactly like a saved simplified variant.
    expanded = {}
    raw_expanded = data.get("expanded")
    if isinstance(raw_expanded, dict):
        for key, value in raw_expanded.items():
            key_text = str(key)
            if not key_text.isdigit() or len(key_text) > 4:
                continue
            parts = []
            for part in _clean_math_steps_parts(value):
                remaining = MATH_STEPS_MAX_SIMPLIFIED_TOTAL - total_chars
                if remaining <= 0:
                    break
                body = part["body"][:min(MATH_STEPS_MAX_SIMPLIFIED_PER_STEP, remaining)]
                entry = {"title": part["title"], "body": body, "depth": part["depth"]}
                if part.get("mode") == "why":
                    entry["mode"] = "why"
                parts.append(entry)
                total_chars += len(body)
            if parts:
                expanded[key_text] = parts
    result = {
        "current": current,
        "max_reached": max_reached,
        "simplified": simplified,
        "expanded": expanded,
    }
    raw_source_id = data.get("simplify_source_id")
    if raw_source_id is not None and not isinstance(raw_source_id, bool):
        try:
            source_id = int(raw_source_id)
        except (TypeError, ValueError):
            source_id = 0
        if source_id > 0:
            result["simplify_source_id"] = source_id
    return result


def _dump_math_steps_state(state):
    return json.dumps(_load_math_steps_state(state), ensure_ascii=False, separators=(",", ":"))


def _read_math_steps_state(message):
    """Read the state, decrypting it when the message is end-to-end encrypted."""
    raw = getattr(message, 'math_steps_state', None)
    if raw and getattr(message, 'is_encrypted', False):
        try:
            raw = decrypt_val(raw)
        except Exception:
            raw = None
    return _load_math_steps_state(raw)


def _write_math_steps_state(message, state):
    """Store the state, encrypting it when the message is end-to-end encrypted."""
    text = _dump_math_steps_state(state)
    if getattr(message, 'is_encrypted', False):
        text = encrypt_val(text)
    message.math_steps_state = text


def _resolve_math_steps_message(data):
    """Return (message, error) for a message_id or job_id owned by the current user."""
    message_id = data.get("message_id")
    job_id = str(data.get("job_id") or "").strip()
    query = Message.query.join(Thread, Thread.id == Message.thread_id).filter(
        Thread.user_id == current_user.id
    )
    if message_id is not None and str(message_id).strip():
        try:
            message_pk = int(message_id)
        except (TypeError, ValueError):
            return None, "invalid_message"
        found = query.filter(Message.id == message_pk).first()
        if found is not None:
            return found, None
        if job_id and len(job_id) <= 128:
            fallback = query.filter(Message.job_id == job_id, Message.role == "assistant").first()
            if fallback is not None:
                logger.info(
                    "math_steps resolved by job_id fallback user=%s message_id=%s fallback_id=%s",
                    current_user.id, message_pk, fallback.id,
                )
                return fallback, None
        return None, None
    if job_id:
        if len(job_id) > 128:
            return None, "invalid_job"
        return query.filter(Message.job_id == job_id, Message.role == "assistant").first(), None
    return None, "invalid_message"


def _math_steps_message_content(message):
    content = message.content or ""
    if message.is_encrypted and content:
        content = decrypt_val(content) or ""
    return strip_math_steps_python_artifacts(str(content))


_MATH_STEPS_SIMPLIFY_QUESTION_LIMIT = 2_000
_MATH_STEPS_SIMPLIFY_THREAD_LIMIT = 3_000
_MATH_STEPS_SIMPLIFY_HISTORY_LIMIT = 8_000
_MATH_STEPS_SIMPLIFY_AUTH_TLS = threading.local()


def _build_math_steps_simplify_context(
    message, steps, state, step_index, part_index, use_existing_variants=True
):
    """Collect bounded preceding context (thread history + question + earlier steps) for simplify."""
    sections = []
    ctx_steps = 0
    ancestors = []
    seen_ids = {getattr(message, "id", None)}
    cursor_parent_id = getattr(message, "parent_id", None)
    while cursor_parent_id and len(ancestors) < 6:
        if cursor_parent_id in seen_ids:
            break
        seen_ids.add(cursor_parent_id)
        ancestor = Message.query.filter_by(
            id=cursor_parent_id, thread_id=message.thread_id
        ).first()
        if ancestor is None:
            break
        ancestors.append(ancestor)
        cursor_parent_id = getattr(ancestor, "parent_id", None)

    immediate_parent = ancestors[0] if ancestors and ancestors[0].role == "user" else None
    earlier_turns = list(reversed(ancestors[1:] if immediate_parent is not None else ancestors))
    if earlier_turns:
        turn_chunks = []
        used_turns = 0
        for turn in earlier_turns:
            text = _math_steps_message_content(turn).strip()
            if not text:
                continue
            label = "学習者" if turn.role == "user" else "前の回答"
            entry_text = f"{label}:\n{text}"
            remaining = _MATH_STEPS_SIMPLIFY_THREAD_LIMIT - used_turns
            if remaining <= 0:
                break
            if len(entry_text) > remaining:
                entry_text = entry_text[:remaining].rstrip()
            if not entry_text:
                break
            turn_chunks.append(entry_text)
            used_turns += len(entry_text) + 2
        if turn_chunks:
            sections.append("それまでの会話（参考・書き直さない）:\n" + "\n\n".join(turn_chunks))

    if immediate_parent is not None:
        question_text = _math_steps_message_content(immediate_parent).strip()
        if question_text:
            sections.append(
                "元の質問（参考・書き直さない）:\n"
                + question_text[:_MATH_STEPS_SIMPLIFY_QUESTION_LIMIT]
            )
        elif getattr(immediate_parent, "image_url", None):
            sections.append(
                "元の質問（参考・書き直さない）:\n"
                "（問題文や学習者のノートは画像で送られておりテキストはありません。元のステップにある式・条件・ノートの修正指示（合っている箇所・消す箇所・書き直す式）をそのまま前提にし、元の式を推測で別の方程式に書き換えたり、ノート修正の指示を削ったりしないでください）"
            )

    if steps:
        outline_lines = []
        for idx, step in enumerate(steps):
            title = str(step.get("title") or "").strip() or f"ステップ {idx + 1}"
            marker = " ← 今回の対象" if idx == step_index else ""
            outline_lines.append(f"{idx + 1}. {title}{marker}")
        sections.append(
            "この回答の全体見出し一覧（参考・先のステップは先取りしない）:\n"
            + "\n".join(outline_lines)
        )

    expanded_map = (state.get("expanded") if isinstance(state, dict) else {}) if use_existing_variants else {}
    simplified_map = (state.get("simplified") if isinstance(state, dict) else {}) if use_existing_variants else {}
    prior_entries = []
    for idx in range(step_index):
        key = str(idx)
        exp_parts = expanded_map.get(key) if isinstance(expanded_map, dict) else None
        if isinstance(exp_parts, list) and exp_parts:
            for part in exp_parts:
                title = str(part.get("title") or steps[idx].get("title") or "").strip()
                body = str(part.get("body") or "").strip()
                if body:
                    prior_entries.append((title, body))
        else:
            title = str(steps[idx].get("title") or "").strip()
            saved_body = (
                str(simplified_map.get(key) or "").strip()
                if isinstance(simplified_map, dict)
                else ""
            )
            body = saved_body or str(steps[idx].get("body") or "").strip()
            if body:
                prior_entries.append((title, body))
    if use_existing_variants and part_index is not None and part_index > 0:
        cur_parts = expanded_map.get(str(step_index)) if isinstance(expanded_map, dict) else None
        if isinstance(cur_parts, list):
            for part in cur_parts[:part_index]:
                title = str(part.get("title") or steps[step_index].get("title") or "").strip()
                body = str(part.get("body") or "").strip()
                if body:
                    prior_entries.append((title, body))
    if prior_entries:
        chunks = []
        used = 0
        # Keep the most recent preceding steps when the history budget is exceeded,
        # so the immediately prior explanation is never dropped from anti-duplication context.
        for title, body in reversed(prior_entries):
            heading = f"### 説明済み: {title}".strip() if title else "### 説明済み"
            entry_text = f"{heading}\n{body}"
            remaining = _MATH_STEPS_SIMPLIFY_HISTORY_LIMIT - used
            if remaining <= 0:
                break
            if len(entry_text) > remaining:
                entry_text = entry_text[:remaining].rstrip()
            if not entry_text:
                break
            chunks.append(entry_text)
            used += len(entry_text) + 2
            ctx_steps += 1
        if chunks:
            chunks.reverse()
            sections.append(
                "それまでのステップ（参考・書き直さない）:\n"
                "※以下は学習者がすでに読み終えた説明です。ここにある定義・導出・理由・結論をもう一度説明し直さないでください。\n\n"
                + "\n\n".join(chunks)
            )
    return "\n\n".join(sections), ctx_steps


def _math_steps_prompt_options(message):
    for candidate in (message,):
        try:
            value = json.loads(candidate.prompt_options) if candidate.prompt_options else None
        except (TypeError, ValueError):
            value = None
        if isinstance(value, dict) and value:
            return value
    parent_id = getattr(message, "parent_id", None)
    if parent_id:
        parent = Message.query.filter_by(id=parent_id, thread_id=message.thread_id).first()
        if parent is not None and getattr(parent, "prompt_options", None):
            try:
                value = json.loads(parent.prompt_options)
            except (TypeError, ValueError):
                value = None
            if isinstance(value, dict):
                return value
    return {}


def _math_steps_usage_observe(call, usage):
    if call is None or usage is None:
        return
    try:
        call.update_usage(usage)
    except Exception:
        pass


def _append_math_steps_usage(message, call):
    """Best-effort content-free usage record on the assistant message."""
    if call is None:
        return
    try:
        call.finished = True
        snapshot = call.snapshot()
        raw = message.thought_data
        payload = decrypt_val(raw) if (message.is_encrypted and raw) else raw
        metadata = json.loads(payload) if payload else {}
        if not isinstance(metadata, dict):
            metadata = {}
        calls = metadata.get("pricing_calls")
        if not isinstance(calls, list):
            calls = []
        metadata["pricing_calls"] = calls + [snapshot]
        text = json.dumps(metadata, ensure_ascii=False)
        message.thought_data = encrypt_val(text) if message.is_encrypted else text
    except Exception as exc:
        logger.warning("math_steps usage record skipped: %s", exc)


def _iter_math_steps_simplify_model(user, model_key, prompt, gemini_free_tier=False, usage_box=None):
    """Stream text deltas from the message's model; stores usage_call in usage_box['call']."""
    resolved = getattr(_MATH_STEPS_SIMPLIFY_AUTH_TLS, "resolved", None)
    if resolved is None:
        resolved = _resolve_chat_model_auth(user, model_key, gemini_free_tier=gemini_free_tier)
    if resolved.get("error_code"):
        raise RuntimeError(resolved.get("error") or "モデルの認証情報がありません")
    provider = resolved.get("provider")
    api_key = resolved.get("api_key")
    call = ModelUsageCall(model_key, provider)
    _math_key_meta = _pricing_key_metadata_from_auth(resolved)
    if _math_key_meta:
        call.record.update(_math_key_meta)
    if isinstance(usage_box, dict):
        usage_box["call"] = call
    try:
        if provider == "gemini":
            runtime = resolved.get("gemini_runtime") or _resolve_gemini_runtime(
                user, use_free_tier=gemini_free_tier
            )
            client = _get_gemini_client(
                api_key=api_key,
                backend=runtime.get("backend"),
                vertex_project=runtime.get("vertex_project"),
                vertex_location=runtime.get("vertex_location"),
                vertex_credentials_json=runtime.get("vertex_credentials_json"),
            )
            gen_conf = {}
            _apply_gemini4_cache_opt_out(
                gen_conf, str(model_key or "").lower(), {"enable_prompt_caching": False}, log_fn=log_force
            )
            stream_kwargs = {"model": model_key, "contents": prompt}
            if gen_conf:
                stream_kwargs["config"] = types.GenerateContentConfig(**gen_conf)
            stream = client.models.generate_content_stream(**stream_kwargs)
            for chunk in stream:
                _math_steps_usage_observe(call, getattr(chunk, "usage_metadata", None))
                piece = str(getattr(chunk, "text", None) or "")
                if piece:
                    yield piece
            return
        if provider == "anthropic":
            if not ANTHROPIC_AVAILABLE:
                raise RuntimeError("Anthropic SDK is not installed")
            client = Anthropic(api_key=api_key)
            with client.messages.stream(
                model=model_key,
                max_tokens=8192,
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                for piece in stream.text_stream:
                    if piece:
                        yield str(piece)
                try:
                    final_msg = stream.get_final_message()
                    _math_steps_usage_observe(call, getattr(final_msg, "usage", None))
                except Exception:
                    pass
            return
        base_url = _openai_compat_provider_base_url(provider)
        client = _get_openai_client(api_key, base_url=base_url)
        if provider in {"deepseek", "kimi", "xai", "zai"}:
            model_id = _deepseek_api_model_id(model_key) if provider == "deepseek" else model_key
            try:
                stream = client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=8192,
                    stream=True,
                    stream_options={"include_usage": True},
                )
            except Exception:
                stream = client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=8192,
                    stream=True,
                )
            for chunk in stream:
                _math_steps_usage_observe(call, getattr(chunk, "usage", None))
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                piece = str(getattr(delta, "content", None) or "")
                if piece:
                    yield piece
            return
        req_kwargs = {
            "model": model_key,
            "input": prompt,
            "max_output_tokens": 12000,
            "store": False,
            "stream": True,
        }
        _pc_desc = _apply_openai_prompt_cache_kwargs(
            req_kwargs, str(model_key or "").lower(), {"enable_prompt_caching": False}, is_grok=False
        )
        if _pc_desc:
            log_force(f"Math Steps Prompt Caching: {_pc_desc}")
        stream = client.responses.create(**req_kwargs)
        for event in stream:
            ev_type = event.get("type") if isinstance(event, dict) else getattr(event, "type", None)
            if ev_type == "response.output_text.delta":
                raw_piece = event.get("delta") if isinstance(event, dict) else getattr(event, "delta", None)
                piece = str(raw_piece or "")
                if piece:
                    yield piece
            elif ev_type == "response.completed":
                resp_obj = event.get("response") if isinstance(event, dict) else getattr(event, "response", None)
                _math_steps_usage_observe(call, getattr(resp_obj, "usage", None))
    finally:
        call.finished = True


def _stream_math_steps_simplify_model(user, model_key, prompt, gemini_free_tier=False, on_delta=None):
    """Stream one simplify call, invoking on_delta per text chunk, returning (text, usage_call)."""
    usage_box = {}
    chunks = []
    for piece in _iter_math_steps_simplify_model(
        user, model_key, prompt, gemini_free_tier=gemini_free_tier, usage_box=usage_box
    ):
        chunks.append(piece)
        if on_delta is not None:
            on_delta(piece)
    return "".join(chunks), usage_box.get("call")


def _math_steps_ndjson_response(generator):
    resp = Response(stream_with_context(generator), mimetype='application/x-ndjson')
    resp.headers['Cache-Control'] = 'no-cache, no-transform'
    resp.headers['X-Accel-Buffering'] = 'no'
    return resp


def _math_steps_ndjson_line(payload):
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"


def _call_math_steps_simplify_model(user, model_key, prompt, gemini_free_tier=False):
    """Call the message's model once and return (text, usage_call)."""
    resolved = getattr(_MATH_STEPS_SIMPLIFY_AUTH_TLS, "resolved", None)
    if resolved is None:
        resolved = _resolve_chat_model_auth(user, model_key, gemini_free_tier=gemini_free_tier)
    if resolved.get("error_code"):
        raise RuntimeError(resolved.get("error") or "モデルの認証情報がありません")
    provider = resolved.get("provider")
    api_key = resolved.get("api_key")
    call = ModelUsageCall(model_key, provider)
    _math_key_meta = _pricing_key_metadata_from_auth(resolved)
    if _math_key_meta:
        call.record.update(_math_key_meta)
    try:
        if provider == "gemini":
            runtime = resolved.get("gemini_runtime") or _resolve_gemini_runtime(
                user, use_free_tier=gemini_free_tier
            )
            client = _get_gemini_client(
                api_key=api_key,
                backend=runtime.get("backend"),
                vertex_project=runtime.get("vertex_project"),
                vertex_location=runtime.get("vertex_location"),
                vertex_credentials_json=runtime.get("vertex_credentials_json"),
            )
            gen_conf = {}
            _apply_gemini4_cache_opt_out(
                gen_conf, str(model_key or "").lower(), {"enable_prompt_caching": False}, log_fn=log_force
            )
            gen_kwargs = {"model": model_key, "contents": prompt}
            if gen_conf:
                gen_kwargs["config"] = types.GenerateContentConfig(**gen_conf)
            response = client.models.generate_content(**gen_kwargs)
            _math_steps_usage_observe(call, getattr(response, "usage_metadata", None))
            return str(getattr(response, "text", None) or ""), call
        if provider == "anthropic":
            if not ANTHROPIC_AVAILABLE:
                raise RuntimeError("Anthropic SDK is not installed")
            client = Anthropic(api_key=api_key)
            response = client.messages.create(
                model=model_key,
                max_tokens=8192,
                messages=[{"role": "user", "content": prompt}],
            )
            _math_steps_usage_observe(call, getattr(response, "usage", None))
            return "".join(
                str(getattr(block, "text", "") or "")
                for block in (getattr(response, "content", None) or [])
                if getattr(block, "type", None) == "text"
            ), call
        base_url = _openai_compat_provider_base_url(provider)
        client = _get_openai_client(api_key, base_url=base_url)
        if provider in {"deepseek", "kimi", "xai", "zai"}:
            response = client.chat.completions.create(
                model=_deepseek_api_model_id(model_key) if provider == "deepseek" else model_key,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=8192,
            )
            _math_steps_usage_observe(call, getattr(response, "usage", None))
            return str(getattr(response.choices[0].message, "content", None) or ""), call
        req_kwargs = {
            "model": model_key,
            "input": prompt,
            "max_output_tokens": 12000,
            "store": False,
        }
        _pc_desc = _apply_openai_prompt_cache_kwargs(
            req_kwargs, str(model_key or "").lower(), {"enable_prompt_caching": False}, is_grok=False
        )
        if _pc_desc:
            log_force(f"Math Steps Prompt Caching: {_pc_desc}")
        response = client.responses.create(**req_kwargs)
        _math_steps_usage_observe(call, getattr(response, "usage", None))
        return _extract_openai_response_text(response), call
    finally:
        call.finished = True


def _is_math_steps_text_model(model_key):
    lowered = str(model_key or "").lower()
    if not lowered:
        return False
    return not any(
        marker in lowered
        for marker in (
            "image", "video", "tts", "audio", "native-audio", "embedding",
            "transcribe", "realtime", "ocr", "music", "voice",
        )
    )


@app.route('/api/math_steps/progress', methods=['POST'])
@login_required
def math_steps_progress():
    if not rate_limit(f"rl:math_steps_progress:user:{current_user.id}", 120, 60):
        return jsonify({'error': 'rate_limit'}), 429
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({'error': 'invalid_request'}), 400
    message, error = _resolve_math_steps_message(data)
    if error:
        return jsonify({'error': error}), 400
    if not message:
        return jsonify({'error': 'message_not_found'}), 404
    state = _read_math_steps_state(message)
    if 'current' in data:
        state['current'] = _math_steps_int(data.get('current'), 0, MATH_STEPS_MAX_CURRENT, state['current'])
    if 'max_reached' in data:
        given_max = _math_steps_int(
            data.get('max_reached'), 0, MATH_STEPS_MAX_CURRENT, state['max_reached']
        )
        state['max_reached'] = max(state['max_reached'], given_max, state['current'])
    else:
        state['max_reached'] = max(state['max_reached'], state['current'])
    # 「元の説明に戻す」: remove the saved simplified variants for the given steps.
    removals = data.get('remove_simplified')
    if isinstance(removals, list):
        for item in removals[:MATH_STEPS_MAX_CURRENT + 1]:
            try:
                state['simplified'].pop(str(int(item)), None)
            except (TypeError, ValueError):
                continue
    # The same button collapses an expanded step back to its original text.
    expanded_removals = data.get('remove_expanded')
    if isinstance(expanded_removals, list):
        for item in expanded_removals[:MATH_STEPS_MAX_CURRENT + 1]:
            try:
                state['expanded'].pop(str(int(item)), None)
            except (TypeError, ValueError):
                continue
    _write_math_steps_state(message, state)
    safe_db_commit()
    logger.info(
        "math_steps progress user=%s message=%s current=%s max=%s",
        current_user.id, message.id, state['current'], state['max_reached'],
    )
    return jsonify({'status': 'ok', 'math_steps_state': _read_math_steps_state(message)})
