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


def _clean_math_steps_parts(value, fallback_title="", depth=None):
    """Normalize one stored/returned replacement list (title + Markdown body + depth)."""
    if not isinstance(value, list):
        return []
    fallback = str(fallback_title or "").strip()[:MATH_STEPS_MAX_EXPANDED_TITLE]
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
        parts.append({"title": title or fallback, "body": body, "depth": part_depth})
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
                parts.append({"title": part["title"], "body": body, "depth": part["depth"]})
                total_chars += len(body)
            if parts:
                expanded[key_text] = parts
    return {
        "current": current,
        "max_reached": max_reached,
        "simplified": simplified,
        "expanded": expanded,
    }


def _dump_math_steps_state(state):
    return json.dumps(_load_math_steps_state(state), ensure_ascii=False, separators=(",", ":"))


def _parse_math_steps_state_json(raw):
    """Payload helper: the stored state as an object (or None when absent)."""
    if not raw:
        return None
    return _load_math_steps_state(raw)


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
            response = client.models.generate_content(model=model_key, contents=prompt)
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
        base_url = None
        if provider == "deepseek":
            base_url = "https://api.deepseek.com"
        elif provider == "zai":
            base_url = "https://api.z.ai/api/paas/v4"
        elif provider == "kimi":
            base_url = "https://api.moonshot.ai/v1"
        elif provider == "xai":
            base_url = f"https://{_XAI_API_HOST}/v1"
        client = _get_openai_client(api_key, base_url=base_url)
        if provider in {"deepseek", "kimi", "xai", "zai"}:
            response = client.chat.completions.create(
                model=_deepseek_api_model_id(model_key) if provider == "deepseek" else model_key,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=8192,
            )
            _math_steps_usage_observe(call, getattr(response, "usage", None))
            return str(getattr(response.choices[0].message, "content", None) or ""), call
        response = client.responses.create(model=model_key, input=prompt, max_output_tokens=12000, store=False)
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


def _dedupe_math_steps_parts(parts):
    """Drop exact duplicate step bodies returned in a single simplify response."""
    seen = set()
    unique = []
    for part in parts:
        norm = re.sub(r"\s+", " ", str(part.get("body") or "")).strip()
        if not norm or norm in seen:
            continue
        seen.add(norm)
        unique.append(part)
    return unique


def _normalize_math_step_compare_text(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _is_unchanged_math_steps_simplify(parts, original_body):
    if not parts or len(parts) != 1:
        return False
    orig_norm = _normalize_math_step_compare_text(original_body)
    if not orig_norm:
        return False
    part_norm = _normalize_math_step_compare_text(parts[0].get("body"))
    return part_norm == orig_norm


def _parse_math_steps_simplify_parts(raw_text, fallback_title, depth=1):
    text = str(raw_text or "").strip()
    if not text:
        return []
    parts = _dedupe_math_steps_parts(
        _clean_math_steps_parts(extract_math_steps(text), fallback_title, depth=depth)
    )
    if parts:
        return parts
    # A model may ignore the heading rule. Keep the reader moving by treating
    # the whole answer as a single easier replacement for this step.
    fallback = re.sub(
        r"^\s{0,3}#{1,6}\s*(?:ステップ|Step)\s*\d+[^\n]*\n?",
        "",
        text,
        count=1,
        flags=re.IGNORECASE,
    ).strip()
    if not fallback:
        return []
    return _clean_math_steps_parts(
        [{"title": fallback_title, "body": fallback}], fallback_title, depth=depth
    )


def _math_steps_display_total(steps_count, expanded_map):
    total = steps_count
    for other_key, items in expanded_map.items():
        if not other_key.isdigit() or int(other_key) >= steps_count:
            continue
        total += max(0, len(items) - 1)
    return total


@app.route('/api/math_steps/simplify', methods=['POST'])
@login_required
def math_steps_simplify():
    if not rate_limit(f"rl:math_steps_simplify:user:{current_user.id}", 20, 60):
        return jsonify({'error': 'rate_limit'}), 429
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({'error': 'invalid_request'}), 400
    message, error = _resolve_math_steps_message(data)
    if error:
        return jsonify({'error': error}), 400
    if not message or message.role != 'assistant':
        logger.warning(
            "math_steps simplify message_not_found user=%s message_id=%s has_job_id=%s found=%s role=%s",
            current_user.id,
            data.get('message_id'),
            bool(str(data.get('job_id') or '').strip()),
            message is not None,
            getattr(message, 'role', None) if message is not None else None,
        )
        return jsonify({'error': 'message_not_found'}), 404
    all_steps = data.get('all_steps') is True
    step_index = None
    part_index = None
    if not all_steps:
        try:
            step_index = int(data.get('step_index'))
        except (TypeError, ValueError):
            return jsonify({'error': 'invalid_step_index'}), 400
        if data.get('part_index') is not None:
            try:
                part_index = int(data.get('part_index'))
            except (TypeError, ValueError):
                return jsonify({'error': 'invalid_part_index'}), 400
            if part_index < 0:
                return jsonify({'error': 'invalid_part_index'}), 400
    content = _math_steps_message_content(message)
    if not content.strip():
        return jsonify({'error': 'message_has_no_content'}), 409
    steps = extract_math_steps(content)
    if not steps:
        return jsonify({'error': 'invalid_step_index'}), 400
    model_key = str(message.model or '').strip()
    if not _is_math_steps_text_model(model_key):
        return jsonify({'error': 'unsupported_model'}), 400
    options = _math_steps_prompt_options(message)
    config = normalize_math_steps_config(getattr(current_user, 'math_steps_config', None))
    state = _read_math_steps_state(message)

    if all_steps:
        if len(content) > 100_000:
            return jsonify({'error': 'step_too_large'}), 413
        use_free_tier = options.get('gemini_free_tier') is True
        existing = {}
        step_jobs = []
        for idx, step in enumerate(steps):
            key = str(idx)
            saved_parts = state['expanded'].get(key)
            if isinstance(saved_parts, list) and saved_parts:
                existing[key] = list(saved_parts)
                continue
            step_title = step.get('title', '')
            step_body = step.get('body', '')
            step_text = (str(step_title) + "\n" + str(step_body)).strip()
            if not step_text:
                continue
            ctx_text, _ = _build_math_steps_simplify_context(
                message, steps, state, idx, None, use_existing_variants=True
            )
            step_prompt = build_math_steps_simplify_prompt(
                config, context=ctx_text, simplify_depth=1
            ) + step_text
            step_jobs.append((idx, step_title, step_body, step_prompt))
        if not step_jobs:
            if existing:
                logger.info(
                    "math_steps simplify_all skipped_already_expanded user=%s message=%s expanded_steps=%s",
                    current_user.id, message.id, len(existing),
                )
                return jsonify({
                    'status': 'ok',
                    'all_steps': True,
                    'already_expanded': True,
                    'math_steps_state': _read_math_steps_state(message),
                })
            return jsonify({'error': 'empty_step'}), 400
        logger.info(
            "math_steps simplify_all start user=%s message=%s steps=%s preserved=%s model=%s",
            current_user.id, message.id, len(step_jobs), len(existing), model_key,
        )
        prefetched_auth = _resolve_chat_model_auth(
            current_user, model_key, gemini_free_tier=use_free_tier
        )
        user_obj = (
            current_user._get_current_object()
            if hasattr(current_user, '_get_current_object')
            else current_user
        )
        from concurrent.futures import ThreadPoolExecutor

        def _run_one_step(job):
            idx, step_title, step_body, step_prompt = job
            _MATH_STEPS_SIMPLIFY_AUTH_TLS.resolved = prefetched_auth
            try:
                raw_text, call_usage = _call_math_steps_simplify_model(
                    user_obj, model_key, step_prompt, gemini_free_tier=use_free_tier
                )
                return idx, step_title, step_body, raw_text, call_usage, None
            except Exception as exc:
                return idx, step_title, step_body, None, None, exc
            finally:
                _MATH_STEPS_SIMPLIFY_AUTH_TLS.resolved = None

        max_workers = min(4, len(step_jobs))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(_run_one_step, step_jobs))

        usage_calls = []
        failed_steps = 0
        unchanged_steps = 0
        newly_expanded = 0
        for idx, step_title, step_body, raw_text, call_usage, exc in results:
            if call_usage is not None:
                usage_calls.append(call_usage)
            if exc is not None:
                failed_steps += 1
                logger.warning(
                    "math_steps simplify_all step failed user=%s message=%s step=%s error=%s",
                    current_user.id, message.id, idx, type(exc).__name__,
                )
                continue
            parts = _parse_math_steps_simplify_parts(raw_text, step_title, depth=1)
            if _is_unchanged_math_steps_simplify(parts, step_body):
                unchanged_steps += 1
                logger.warning(
                    "math_steps simplify_all step unchanged user=%s message=%s step=%s",
                    current_user.id, message.id, idx,
                )
                continue
            if parts:
                existing[str(idx)] = parts
                newly_expanded += 1
        if newly_expanded == 0:
            if failed_steps:
                return jsonify({'error': 'simplify_failed'}), 502
            return jsonify({'error': 'empty_result'}), 502
        if _math_steps_display_total(len(steps), existing) > MATH_STEPS_MAX_DISPLAY_STEPS:
            return jsonify({'error': 'too_many_steps'}), 409
        new_total = sum(
            len(part['body']) for items in existing.values() for part in items
        )
        if new_total > MATH_STEPS_MAX_SIMPLIFIED_TOTAL:
            return jsonify({'error': 'simplified_limit_reached'}), 409
        state['expanded'] = existing
        for expanded_key in existing:
            state['simplified'].pop(expanded_key, None)
        _write_math_steps_state(message, state)
        for call_usage in usage_calls:
            _append_math_steps_usage(message, call_usage)
        safe_db_commit()
        logger.info(
            "math_steps simplify_all done user=%s message=%s expanded_steps=%s preserved_steps=%s newly_expanded=%s failed_steps=%s total_parts=%s chars=%s",
            current_user.id, message.id, len(existing), len(existing) - newly_expanded,
            newly_expanded, failed_steps,
            sum(len(items) for items in existing.values()), new_total,
        )
        return jsonify({
            'status': 'ok',
            'all_steps': True,
            'math_steps_state': _read_math_steps_state(message),
        })

    if step_index < 0 or step_index >= len(steps):
        return jsonify({'error': 'invalid_step_index'}), 400
    step = steps[step_index]
    key = str(step_index)
    entry = state['expanded'].get(key)
    if part_index is not None:
        # A sub-step created by an earlier split: make that part even easier too.
        if not entry or part_index >= len(entry):
            return jsonify({'error': 'invalid_part_index'}), 400
        part = entry[part_index]
        step_title = part.get('title') or step.get('title', '')
        step_body = part.get('body', '')
        cur_depth = _math_steps_part_depth(part.get('depth'), default=1)
        next_depth = min(cur_depth + 1, MATH_STEPS_MAX_SIMPLIFY_DEPTH)
    else:
        step_title = step.get('title', '')
        step_body = step.get('body', '')
        next_depth = 1
    step_text = (str(step_title) + "\n" + str(step_body)).strip()
    if not step_text:
        return jsonify({'error': 'empty_step'}), 400
    if len(step_text) > 100_000:
        return jsonify({'error': 'step_too_large'}), 413
    is_substep = part_index is not None
    context_text, ctx_steps = _build_math_steps_simplify_context(
        message, steps, state, step_index, part_index
    )
    prompt = build_math_steps_simplify_prompt(
        config, context=context_text, is_substep=is_substep, simplify_depth=next_depth
    ) + step_text
    logger.info(
        "math_steps simplify start user=%s message=%s step=%s part=%s substep=%s depth=%s model=%s ctx_steps=%s ctx_chars=%s",
        current_user.id, message.id, step_index, part_index, is_substep, next_depth, model_key,
        ctx_steps, len(context_text),
    )
    try:
        simplified, usage_call = _call_math_steps_simplify_model(
            current_user,
            model_key,
            prompt,
            gemini_free_tier=options.get('gemini_free_tier') is True,
        )
    except Exception as exc:
        logger.warning(
            "math_steps simplify failed user=%s message=%s step=%s depth=%s error=%s",
            current_user.id, message.id, step_index, next_depth, type(exc).__name__,
        )
        return jsonify({'error': 'simplify_failed'}), 502
    parts = _parse_math_steps_simplify_parts(simplified, step_title, depth=next_depth)
    if not parts:
        return jsonify({'error': 'empty_result'}), 502
    if _is_unchanged_math_steps_simplify(parts, step_body):
        logger.warning(
            "math_steps simplify unchanged user=%s message=%s step=%s part=%s depth=%s",
            current_user.id, message.id, step_index, part_index, next_depth,
        )
        return jsonify({'error': 'empty_result'}), 502
    existing = dict(state['expanded'])
    if part_index is None:
        existing[key] = parts
    else:
        merged = list(entry[:part_index]) + parts + list(entry[part_index + 1:])
        if len(merged) > MATH_STEPS_MAX_EXPANDED_PER_STEP:
            return jsonify({'error': 'too_many_steps'}), 409
        existing[key] = merged
    if _math_steps_display_total(len(steps), existing) > MATH_STEPS_MAX_DISPLAY_STEPS:
        return jsonify({'error': 'too_many_steps'}), 409
    others_total = sum(
        len(value) for other_key, value in state['simplified'].items() if other_key != key
    )
    others_total += sum(
        len(part['body'])
        for other_key, items in existing.items() if other_key != key
        for part in items
    )
    new_total = sum(len(part['body']) for part in existing[key])
    if others_total + new_total > MATH_STEPS_MAX_SIMPLIFIED_TOTAL:
        return jsonify({'error': 'simplified_limit_reached'}), 409
    state['expanded'] = existing
    # The expanded list replaces any older single-body simplification.
    state['simplified'].pop(key, None)
    _write_math_steps_state(message, state)
    _append_math_steps_usage(message, usage_call)
    safe_db_commit()
    logger.info(
        "math_steps simplify done user=%s message=%s step=%s part=%s depth=%s parts=%s chars=%s",
        current_user.id, message.id, step_index, part_index, next_depth, len(existing[key]),
        new_total,
    )
    return jsonify({
        'status': 'ok',
        'text': "\n\n".join(part['body'] for part in existing[key]),
        'steps': existing[key],
        'step_index': step_index,
        'depth': next_depth,
        'math_steps_state': _read_math_steps_state(message),
    })
