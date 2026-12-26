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
                done_payload = {
                    'status': 'ok',
                    'all_steps': True,
                    'already_expanded': True,
                    'math_steps_state': _read_math_steps_state(message),
                }
                if want_stream:
                    def _gen_already_expanded():
                        yield _math_steps_ndjson_line({'type': 'start', 'all_steps': True, 'total_steps': 0})
                        yield _math_steps_ndjson_line(dict(type='done', **done_payload))
                    return _math_steps_ndjson_response(_gen_already_expanded())
                return jsonify(done_payload)
            return jsonify({'error': 'empty_step'}), 400
        logger.info(
            "math_steps simplify_all start user=%s message=%s steps=%s preserved=%s model=%s stream=%s",
            current_user.id, message.id, len(step_jobs), len(existing), model_key, want_stream,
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

        if want_stream:
            import queue as _queue

            target_message_id = message.id
            target_user_id = current_user.id
            stream_focus = focus_step_index if any(j[0] == focus_step_index for j in step_jobs) else step_jobs[0][0]
            event_queue = _queue.Queue()

            def _run_one_stream_step(job):
                idx, step_title, step_body, step_prompt = job
                _MATH_STEPS_SIMPLIFY_AUTH_TLS.resolved = prefetched_auth
                try:
                    if idx == stream_focus:
                        raw_text, call_usage = _stream_math_steps_simplify_model(
                            user_obj, model_key, step_prompt,
                            gemini_free_tier=use_free_tier,
                            on_delta=lambda piece: event_queue.put(('delta', idx, piece)),
                        )
                    else:
                        raw_text, call_usage = _call_math_steps_simplify_model(
                            user_obj, model_key, step_prompt, gemini_free_tier=use_free_tier
                        )
                    event_queue.put(('step_result', idx, step_title, step_body, raw_text, call_usage, None))
                except Exception as exc:
                    event_queue.put(('step_result', idx, step_title, step_body, None, None, exc))
                finally:
                    _MATH_STEPS_SIMPLIFY_AUTH_TLS.resolved = None

            def _gen_all_stream():
                yield _math_steps_ndjson_line({
                    'type': 'start',
                    'all_steps': True,
                    'total_steps': len(step_jobs),
                    'focus_step_index': stream_focus,
                })
                max_workers = min(4, len(step_jobs))
                results = []
                completed = 0
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futures = [pool.submit(_run_one_stream_step, job) for job in step_jobs]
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
                results.sort(key=lambda row: row[0])
                usage_calls = []
                failed_steps = 0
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
                        logger.warning(
                            "math_steps simplify_all step unchanged user=%s message=%s step=%s",
                            current_user.id, message.id, idx,
                        )
                        continue
                    if parts:
                        existing[str(idx)] = parts
                        newly_expanded += 1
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
                _write_math_steps_state(target_msg, fresh_state)
                for call_usage in usage_calls:
                    _append_math_steps_usage(target_msg, call_usage)
                safe_db_commit()
                logger.info(
                    "math_steps simplify_all done user=%s message=%s expanded_steps=%s preserved_steps=%s newly_expanded=%s failed_steps=%s total_parts=%s chars=%s stream=True",
                    target_user_id, target_msg.id, len(existing), len(existing) - newly_expanded,
                    newly_expanded, failed_steps,
                    sum(len(items) for items in existing.values()), new_total,
                )
                yield _math_steps_ndjson_line({
                    'type': 'done',
                    'status': 'ok',
                    'all_steps': True,
                    'math_steps_state': _read_math_steps_state(target_msg),
                })

            return _math_steps_ndjson_response(_gen_all_stream())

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
        "math_steps simplify start user=%s message=%s step=%s part=%s substep=%s depth=%s model=%s ctx_steps=%s ctx_chars=%s stream=%s",
        current_user.id, message.id, step_index, part_index, is_substep, next_depth, model_key,
        ctx_steps, len(context_text), want_stream,
    )
    if want_stream:
        use_free_tier = options.get('gemini_free_tier') is True
        target_message_id = message.id
        target_user_id = current_user.id

        def _gen_single_stream():
            yield _math_steps_ndjson_line({
                'type': 'start',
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
                    "math_steps simplify failed user=%s message=%s step=%s depth=%s error=%s stream=True",
                    current_user.id, message.id, step_index, next_depth, type(exc).__name__,
                )
                yield _math_steps_ndjson_line({'type': 'error', 'error': 'simplify_failed', 'status': 502})
                return
            simplified_text = "".join(chunks)
            usage_call = usage_box.get("call")
            parts = _parse_math_steps_simplify_parts(simplified_text, step_title, depth=next_depth)
            if not parts:
                yield _math_steps_ndjson_line({'type': 'error', 'error': 'empty_result', 'status': 502})
                return
            if _is_unchanged_math_steps_simplify(parts, step_body):
                logger.warning(
                    "math_steps simplify unchanged user=%s message=%s step=%s part=%s depth=%s stream=True",
                    current_user.id, message.id, step_index, part_index, next_depth,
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
            _write_math_steps_state(target_msg, fresh_state)
            _append_math_steps_usage(target_msg, usage_call)
            safe_db_commit()
            logger.info(
                "math_steps simplify done user=%s message=%s step=%s part=%s depth=%s parts=%s chars=%s stream=True",
                target_user_id, target_msg.id, step_index, part_index, next_depth, len(existing[key]),
                new_total,
            )
            yield _math_steps_ndjson_line({
                'type': 'done',
                'status': 'ok',
                'text': "\n\n".join(part['body'] for part in existing[key]),
                'steps': existing[key],
                'step_index': step_index,
                'depth': next_depth,
                'math_steps_state': _read_math_steps_state(target_msg),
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
