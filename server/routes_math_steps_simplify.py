"""Math Steps simplify route (`/api/math_steps/simplify`).

Extracted from `server/routes_math_steps.py`; loaded right after it into the
shared `app` module namespace via `_SERVER_PARTS`, so it reuses the message,
state, model-call, streaming, and usage helpers defined there.
"""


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


def _parse_math_steps_simplify_parts(raw_text, fallback_title, depth=1, mode=None):
    text = str(raw_text or "").strip()
    if not text:
        return []
    parts = _dedupe_math_steps_parts(
        _clean_math_steps_parts(extract_math_steps(text), fallback_title, depth=depth, mode=mode)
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
        [{"title": fallback_title, "body": fallback}], fallback_title, depth=depth, mode=mode
    )


def _math_steps_display_total(steps_count, expanded_map):
    total = steps_count
    for other_key, items in expanded_map.items():
        if not other_key.isdigit() or int(other_key) >= steps_count:
            continue
        total += max(0, len(items) - 1)
    return total


def _math_steps_display_index_for(steps_count, expanded_map, target_step_index, target_part_index=0):
    """Return the 0-based display step index for (target_step_index, target_part_index)."""
    target_step = max(0, min(int(target_step_index or 0), max(0, steps_count - 1)))
    offset = 0
    for idx in range(target_step):
        items = expanded_map.get(str(idx))
        offset += len(items) if isinstance(items, list) and items else 1
    target_items = expanded_map.get(str(target_step))
    if isinstance(target_items, list) and target_items:
        part_off = max(0, min(int(target_part_index or 0), len(target_items) - 1))
        offset += part_off
    return min(offset, MATH_STEPS_MAX_CURRENT)


def _serialize_math_steps_branch_message(branch_msg, user_id):
    """Serialize a newly created simplify branch message matching GET /api/threads/<tid>."""
    cnt = decrypt_val(branch_msg.content) if (branch_msg.is_encrypted and branch_msg.content) else branch_msg.content
    tht = decrypt_val(branch_msg.thought_data) if (branch_msg.is_encrypted and branch_msg.thought_data) else branch_msg.thought_data
    try:
        prompt_options = json.loads(branch_msg.prompt_options) if branch_msg.prompt_options else None
    except (TypeError, ValueError):
        prompt_options = None
    token_in = branch_msg.tokens_in if branch_msg.tokens_in and branch_msg.tokens_in > 0 else None
    token_out = branch_msg.tokens_out if branch_msg.tokens_out and branch_msg.tokens_out > 0 else None
    token_total = sum_token_counts(token_in, token_out) if (token_in or token_out) else (branch_msg.tokens if branch_msg.tokens and branch_msg.tokens > 0 else None)
    tokens_thought = branch_msg.tokens_thought if branch_msg.tokens_thought and branch_msg.tokens_thought > 0 else None
    tokens_content = max(0, token_out - (tokens_thought or 0)) if token_out is not None else None
    return {
        'missing_files': _missing_message_files(branch_msg, user_id),
        'id': branch_msg.id,
        'client_uuid': None,
        'role': branch_msg.role,
        'content': cnt,
        'image_url': branch_msg.image_url,
        'model': branch_msg.model,
        'prompt_options': prompt_options if isinstance(prompt_options, dict) else None,
        'math_steps_state': _read_math_steps_state(branch_msg),
        'thought_data': tht,
        'tokens': token_total,
        'tokens_in': token_in,
        'tokens_out': token_out,
        'tokens_content': tokens_content,
        'tokens_thought': tokens_thought,
        'is_encrypted': bool(branch_msg.is_encrypted),
        'quote_text': branch_msg.quote_text,
        'parent_id': branch_msg.parent_id,
        'skill_uuid': branch_msg.skill_uuid,
        'skill_name': branch_msg.skill_name,
        'gem_uuid': branch_msg.skill_uuid,
        'gem_name': branch_msg.skill_name,
        'created_at': branch_msg.timestamp.isoformat() + 'Z' if branch_msg.timestamp else None,
        'processing_time': None,
        'batch_job': None,
    }


def _create_math_steps_simplify_branch(source_msg, next_state, usage_calls, display_index):
    """Clone [source_msg] into a sibling branch Message with updated math_steps_state."""
    now = datetime.utcnow()
    source_ts = getattr(source_msg, 'timestamp', None)
    branch_ts = max(now, source_ts) if source_ts is not None else now
    branch_state = dict(next_state)
    branch_state['current'] = _math_steps_int(display_index, 0, MATH_STEPS_MAX_CURRENT, 0)
    branch_state['max_reached'] = max(
        _math_steps_int(branch_state.get('max_reached'), 0, MATH_STEPS_MAX_CURRENT, 0),
        branch_state['current'],
    )
    branch_state['simplify_source_id'] = source_msg.id
    branch_msg = Message(
        thread_id=source_msg.thread_id,
        role='assistant',
        content=source_msg.content,
        model=source_msg.model,
        image_url=source_msg.image_url,
        timestamp=branch_ts,
        tokens=source_msg.tokens,
        tokens_in=source_msg.tokens_in,
        tokens_out=source_msg.tokens_out,
        tokens_thought=source_msg.tokens_thought,
        thought_data=source_msg.thought_data,
        quote_text=source_msg.quote_text,
        is_encrypted=bool(source_msg.is_encrypted),
        thought_signature=source_msg.thought_signature,
        skill_uuid=source_msg.skill_uuid,
        skill_name=source_msg.skill_name,
        prompt_options=source_msg.prompt_options,
        job_id=None,
        parent_id=source_msg.parent_id,
    )
    _write_math_steps_state(branch_msg, branch_state)
    for call_usage in (usage_calls or ()):
        _append_math_steps_usage(branch_msg, call_usage)
    db.session.add(branch_msg)
    safe_db_commit()
    return branch_msg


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
    raw_mode = data.get('mode')
    mode = str(raw_mode if raw_mode is not None else 'simplify').strip().lower() or 'simplify'
    if mode not in ('simplify', 'why'):
        return jsonify({'error': 'invalid_mode'}), 400
    prompt_builder = build_math_steps_why_prompt if mode == 'why' else build_math_steps_simplify_prompt
    want_stream = (
        data.get('stream') is True
        or 'application/x-ndjson' in str(request.headers.get('Accept') or '').lower()
    )
    focus_step_index = None
    if data.get('focus_step_index') is not None:
        try:
            focus_step_index = int(data.get('focus_step_index'))
        except (TypeError, ValueError):
            focus_step_index = None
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
                if mode == 'simplify':
                    existing[key] = list(saved_parts)
                    continue
                for p_idx, part in enumerate(saved_parts):
                    part_title = part.get('title') or step.get('title', '')
                    part_body = part.get('body', '')
                    part_text = (str(part_title) + "\n" + str(part_body)).strip()
                    if not part_text:
                        continue
                    cur_depth = _math_steps_part_depth(part.get('depth'), default=1)
                    job_depth = min(cur_depth + 1, MATH_STEPS_MAX_SIMPLIFY_DEPTH)
                    ctx_text, _ = _build_math_steps_simplify_context(
                        message, steps, state, idx, p_idx, use_existing_variants=True
                    )
                    part_prompt = prompt_builder(
                        config, context=ctx_text, is_substep=True, simplify_depth=job_depth
                    ) + part_text
                    step_jobs.append((idx, p_idx, part_title, part_body, part_prompt, job_depth))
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
            step_prompt = prompt_builder(
                config, context=ctx_text, simplify_depth=1
            ) + step_text
            step_jobs.append((idx, None, step_title, step_body, step_prompt, 1))
        if not step_jobs:
            if existing:
                logger.info(
                    "math_steps simplify_all skipped_already_expanded user=%s message=%s mode=%s expanded_steps=%s",
                    current_user.id, message.id, mode, len(existing),
                )
                done_payload = {
                    'status': 'ok',
                    'mode': mode,
                    'all_steps': True,
                    'already_expanded': True,
                    'branch_message_id': message.id,
                    'source_message_id': message.id,
                    'math_steps_state': _read_math_steps_state(message),
                }
                if want_stream:
                    def _gen_already_expanded():
                        yield _math_steps_ndjson_line({'type': 'start', 'mode': mode, 'all_steps': True, 'total_steps': 0})
                        yield _math_steps_ndjson_line(dict(type='done', **done_payload))
                    return _math_steps_ndjson_response(_gen_already_expanded())
                return jsonify(done_payload)
            return jsonify({'error': 'empty_step'}), 400
        logger.info(
            "math_steps simplify_all start user=%s message=%s mode=%s steps=%s preserved=%s model=%s stream=%s",
            current_user.id, message.id, mode, len(step_jobs), len(existing), model_key, want_stream,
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

        def _merge_all_results(results):
            results.sort(key=lambda row: (row[0], -1 if row[1] is None else row[1]))
            usage_calls = []
            failed_steps = 0
            newly_expanded = 0
            part_updates = {}
            for idx, p_idx, step_title, step_body, job_depth, raw_text, call_usage, exc in results:
                if call_usage is not None:
                    usage_calls.append(call_usage)
                if exc is not None:
                    failed_steps += 1
                    logger.warning(
                        "math_steps simplify_all step failed user=%s message=%s mode=%s step=%s part=%s error=%s",
                        current_user.id, message.id, mode, idx, p_idx, type(exc).__name__,
                    )
                    continue
                parts = _parse_math_steps_simplify_parts(raw_text, step_title, depth=job_depth, mode=mode)
                if _is_unchanged_math_steps_simplify(parts, step_body):
                    logger.warning(
                        "math_steps simplify_all step unchanged user=%s message=%s mode=%s step=%s part=%s",
                        current_user.id, message.id, mode, idx, p_idx,
                    )
                    continue
                if parts:
                    if p_idx is None:
                        existing[str(idx)] = parts
                    else:
                        part_updates.setdefault(str(idx), {})[p_idx] = parts
                    newly_expanded += 1
            for key, updates_by_part in part_updates.items():
                orig_list = existing.get(key) or []
                rebuilt = []
                for p_i, orig_part in enumerate(orig_list):
                    if p_i in updates_by_part:
                        rebuilt.extend(updates_by_part[p_i])
                    else:
                        rebuilt.append(orig_part)
                if rebuilt:
                    existing[key] = rebuilt[:MATH_STEPS_MAX_EXPANDED_PER_STEP]
            return usage_calls, failed_steps, newly_expanded

        if want_stream:
            import queue as _queue

            target_message_id = message.id
            target_user_id = current_user.id
            focus_job_idx = next((i for i, j in enumerate(step_jobs) if j[0] == focus_step_index), 0)
            stream_focus = step_jobs[focus_job_idx][0]
            event_queue = _queue.Queue()

            def _run_one_stream_step(job_num_and_job):
                job_num, job = job_num_and_job
                idx, p_idx, step_title, step_body, step_prompt, job_depth = job
                _MATH_STEPS_SIMPLIFY_AUTH_TLS.resolved = prefetched_auth
                try:
                    if job_num == focus_job_idx:
                        raw_text, call_usage = _stream_math_steps_simplify_model(
                            user_obj, model_key, step_prompt,
                            gemini_free_tier=use_free_tier,
                            on_delta=lambda piece: event_queue.put(('delta', idx, piece)),
                        )
                    else:
                        raw_text, call_usage = _call_math_steps_simplify_model(
                            user_obj, model_key, step_prompt, gemini_free_tier=use_free_tier
                        )
                    event_queue.put(('step_result', idx, p_idx, step_title, step_body, job_depth, raw_text, call_usage, None))
                except Exception as exc:
                    event_queue.put(('step_result', idx, p_idx, step_title, step_body, job_depth, None, None, exc))
                finally:
                    _MATH_STEPS_SIMPLIFY_AUTH_TLS.resolved = None

            def _gen_all_stream():
                yield _math_steps_ndjson_line({
                    'type': 'start',
                    'mode': mode,
                    'all_steps': True,
                    'total_steps': len(step_jobs),
                    'focus_step_index': stream_focus,
                })
                max_workers = min(4, len(step_jobs))
                results = []
                completed = 0
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futures = [pool.submit(_run_one_stream_step, pair) for pair in enumerate(step_jobs)]
                    try:
                        while completed < len(step_jobs):
                            ev = event_queue.get()
                            if ev[0] == 'delta':
                                yield _math_steps_ndjson_line({
                                    'type': 'delta',
                                    'step_index': ev[1],
                                    'content': ev[2],
                                })
                            elif ev[0] == 'step_result':
                                completed += 1
                                results.append(ev[1:])
                                yield _math_steps_ndjson_line({
                                    'type': 'step_done',
                                    'step_index': ev[1],
                                    'completed': completed,
                                    'total': len(step_jobs),
                                })
                    finally:
                        for fut in futures:
                            fut.cancel()
                usage_calls, failed_steps, newly_expanded = _merge_all_results(results)
                if newly_expanded == 0:
                    err_code = 'simplify_failed' if failed_steps else 'empty_result'
                    yield _math_steps_ndjson_line({'type': 'error', 'error': err_code, 'status': 502})
                    return
                if _math_steps_display_total(len(steps), existing) > MATH_STEPS_MAX_DISPLAY_STEPS:
                    yield _math_steps_ndjson_line({'type': 'error', 'error': 'too_many_steps', 'status': 409})
                    return
                new_total = sum(len(part['body']) for items in existing.values() for part in items)
                if new_total > MATH_STEPS_MAX_SIMPLIFIED_TOTAL:
                    yield _math_steps_ndjson_line({'type': 'error', 'error': 'simplified_limit_reached', 'status': 409})
                    return
                target_msg = db.session.get(Message, target_message_id)
                if target_msg is None:
                    yield _math_steps_ndjson_line({'type': 'error', 'error': 'message_not_found', 'status': 404})
                    return
                fresh_state = _read_math_steps_state(target_msg)
                fresh_state['expanded'] = existing
                for expanded_key in existing:
                    fresh_state['simplified'].pop(expanded_key, None)
                display_idx = _math_steps_display_index_for(
                    len(steps), existing,
                    focus_step_index if focus_step_index is not None else 0,
                    0,
                )
                branch_msg = _create_math_steps_simplify_branch(
                    target_msg, fresh_state, usage_calls, display_idx
                )
                logger.info(
                    "math_steps simplify_all done user=%s message=%s branch=%s mode=%s expanded_steps=%s preserved_steps=%s newly_expanded=%s failed_steps=%s total_parts=%s chars=%s stream=True",
                    target_user_id, target_msg.id, branch_msg.id, mode, len(existing), len(existing) - newly_expanded,
                    newly_expanded, failed_steps,
                    sum(len(items) for items in existing.values()), new_total,
                )
                yield _math_steps_ndjson_line({
                    'type': 'done',
                    'status': 'ok',
                    'mode': mode,
                    'all_steps': True,
                    'branch_message_id': branch_msg.id,
                    'source_message_id': target_msg.id,
                    'message': _serialize_math_steps_branch_message(branch_msg, target_user_id),
                    'math_steps_state': _read_math_steps_state(branch_msg),
                })

            return _math_steps_ndjson_response(_gen_all_stream())

        def _run_one_step(job):
            idx, p_idx, step_title, step_body, step_prompt, job_depth = job
            _MATH_STEPS_SIMPLIFY_AUTH_TLS.resolved = prefetched_auth
            try:
                raw_text, call_usage = _call_math_steps_simplify_model(
                    user_obj, model_key, step_prompt, gemini_free_tier=use_free_tier
                )
                return idx, p_idx, step_title, step_body, job_depth, raw_text, call_usage, None
            except Exception as exc:
                return idx, p_idx, step_title, step_body, job_depth, None, None, exc
            finally:
                _MATH_STEPS_SIMPLIFY_AUTH_TLS.resolved = None

        max_workers = min(4, len(step_jobs))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(_run_one_step, step_jobs))

        usage_calls, failed_steps, newly_expanded = _merge_all_results(results)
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
        display_idx = _math_steps_display_index_for(
            len(steps), existing,
            focus_step_index if focus_step_index is not None else 0,
            0,
        )
        branch_msg = _create_math_steps_simplify_branch(
            message, state, usage_calls, display_idx
        )
        logger.info(
            "math_steps simplify_all done user=%s message=%s branch=%s mode=%s expanded_steps=%s preserved_steps=%s newly_expanded=%s failed_steps=%s total_parts=%s chars=%s",
            current_user.id, message.id, branch_msg.id, mode, len(existing), len(existing) - newly_expanded,
            newly_expanded, failed_steps,
            sum(len(items) for items in existing.values()), new_total,
        )
        return jsonify({
            'status': 'ok',
            'mode': mode,
            'all_steps': True,
            'branch_message_id': branch_msg.id,
            'source_message_id': message.id,
            'message': _serialize_math_steps_branch_message(branch_msg, current_user.id),
            'math_steps_state': _read_math_steps_state(branch_msg),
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
    prompt = prompt_builder(
        config, context=context_text, is_substep=is_substep, simplify_depth=next_depth
    ) + step_text
    logger.info(
        "math_steps simplify start user=%s message=%s mode=%s step=%s part=%s substep=%s depth=%s model=%s ctx_steps=%s ctx_chars=%s stream=%s",
        current_user.id, message.id, mode, step_index, part_index, is_substep, next_depth, model_key,
        ctx_steps, len(context_text), want_stream,
    )
    if want_stream:
        use_free_tier = options.get('gemini_free_tier') is True
        target_message_id = message.id
        target_user_id = current_user.id

        def _gen_single_stream():
            yield _math_steps_ndjson_line({
                'type': 'start',
                'mode': mode,
                'step_index': step_index,
                'part_index': part_index,
                'depth': next_depth,
            })
            usage_box = {}
            chunks = []
            try:
                for piece in _iter_math_steps_simplify_model(
                    current_user,
                    model_key,
                    prompt,
                    gemini_free_tier=use_free_tier,
                    usage_box=usage_box,
                ):
                    chunks.append(piece)
                    yield _math_steps_ndjson_line({
                        'type': 'delta',
                        'step_index': step_index,
                        'content': piece,
                    })
            except Exception as exc:
                logger.warning(
                    "math_steps simplify failed user=%s message=%s mode=%s step=%s depth=%s error=%s stream=True",
                    current_user.id, message.id, mode, step_index, next_depth, type(exc).__name__,
                )
                yield _math_steps_ndjson_line({'type': 'error', 'error': 'simplify_failed', 'status': 502})
                return
            simplified_text = "".join(chunks)
            usage_call = usage_box.get("call")
            parts = _parse_math_steps_simplify_parts(simplified_text, step_title, depth=next_depth, mode=mode)
            if not parts:
                yield _math_steps_ndjson_line({'type': 'error', 'error': 'empty_result', 'status': 502})
                return
            if _is_unchanged_math_steps_simplify(parts, step_body):
                logger.warning(
                    "math_steps simplify unchanged user=%s message=%s mode=%s step=%s part=%s depth=%s stream=True",
                    current_user.id, message.id, mode, step_index, part_index, next_depth,
                )
                yield _math_steps_ndjson_line({'type': 'error', 'error': 'empty_result', 'status': 502})
                return
            existing = dict(state['expanded'])
            if part_index is None:
                existing[key] = parts
            else:
                merged = list(entry[:part_index]) + parts + list(entry[part_index + 1:])
                if len(merged) > MATH_STEPS_MAX_EXPANDED_PER_STEP:
                    yield _math_steps_ndjson_line({'type': 'error', 'error': 'too_many_steps', 'status': 409})
                    return
                existing[key] = merged
            if _math_steps_display_total(len(steps), existing) > MATH_STEPS_MAX_DISPLAY_STEPS:
                yield _math_steps_ndjson_line({'type': 'error', 'error': 'too_many_steps', 'status': 409})
                return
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
                yield _math_steps_ndjson_line({'type': 'error', 'error': 'simplified_limit_reached', 'status': 409})
                return
            target_msg = db.session.get(Message, target_message_id)
            if target_msg is None:
                yield _math_steps_ndjson_line({'type': 'error', 'error': 'message_not_found', 'status': 404})
                return
            fresh_state = _read_math_steps_state(target_msg)
            fresh_state['expanded'] = existing
            fresh_state['simplified'].pop(key, None)
            display_idx = _math_steps_display_index_for(
                len(steps), existing, step_index, part_index if part_index is not None else 0
            )
            branch_msg = _create_math_steps_simplify_branch(
                target_msg, fresh_state, [usage_call] if usage_call is not None else [], display_idx
            )
            logger.info(
                "math_steps simplify done user=%s message=%s branch=%s mode=%s step=%s part=%s depth=%s parts=%s chars=%s stream=True",
                target_user_id, target_msg.id, branch_msg.id, mode, step_index, part_index, next_depth, len(existing[key]),
                new_total,
            )
            yield _math_steps_ndjson_line({
                'type': 'done',
                'status': 'ok',
                'mode': mode,
                'text': "\n\n".join(part['body'] for part in existing[key]),
                'steps': existing[key],
                'step_index': step_index,
                'depth': next_depth,
                'branch_message_id': branch_msg.id,
                'source_message_id': target_msg.id,
                'message': _serialize_math_steps_branch_message(branch_msg, target_user_id),
                'math_steps_state': _read_math_steps_state(branch_msg),
            })

        return _math_steps_ndjson_response(_gen_single_stream())

    try:
        simplified, usage_call = _call_math_steps_simplify_model(
            current_user,
            model_key,
            prompt,
            gemini_free_tier=options.get('gemini_free_tier') is True,
        )
    except Exception as exc:
        logger.warning(
            "math_steps simplify failed user=%s message=%s mode=%s step=%s depth=%s error=%s",
            current_user.id, message.id, mode, step_index, next_depth, type(exc).__name__,
        )
        return jsonify({'error': 'simplify_failed'}), 502
    parts = _parse_math_steps_simplify_parts(simplified, step_title, depth=next_depth, mode=mode)
    if not parts:
        return jsonify({'error': 'empty_result'}), 502
    if _is_unchanged_math_steps_simplify(parts, step_body):
        logger.warning(
            "math_steps simplify unchanged user=%s message=%s mode=%s step=%s part=%s depth=%s",
            current_user.id, message.id, mode, step_index, part_index, next_depth,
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
    display_idx = _math_steps_display_index_for(
        len(steps), existing, step_index, part_index if part_index is not None else 0
    )
    branch_msg = _create_math_steps_simplify_branch(
        message, state, [usage_call] if usage_call is not None else [], display_idx
    )
    logger.info(
        "math_steps simplify done user=%s message=%s branch=%s mode=%s step=%s part=%s depth=%s parts=%s chars=%s",
        current_user.id, message.id, branch_msg.id, mode, step_index, part_index, next_depth, len(existing[key]),
        new_total,
    )
    return jsonify({
        'status': 'ok',
        'mode': mode,
        'text': "\n\n".join(part['body'] for part in existing[key]),
        'steps': existing[key],
        'step_index': step_index,
        'depth': next_depth,
        'branch_message_id': branch_msg.id,
        'source_message_id': message.id,
        'message': _serialize_math_steps_branch_message(branch_msg, current_user.id),
        'math_steps_state': _read_math_steps_state(branch_msg),
    })
