"""Math Steps single-diagram repair route (`/api/math_steps/repair_diagram`).

Extracted from `server/routes_math_steps.py`; loaded right after it into the
shared `app` module namespace via `_SERVER_PARTS`, so it reuses the message,
state, model-call, and usage helpers defined there.
"""


@app.route('/api/math_steps/repair_diagram', methods=['POST'])
@login_required
def math_steps_repair_diagram():
    if not rate_limit(f"rl:math_steps_repair_diagram:user:{current_user.id}", 20, 60):
        return jsonify({'error': 'rate_limit'}), 429
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({'error': 'invalid_request'}), 400
    message, error = _resolve_math_steps_message(data)
    if error:
        return jsonify({'error': error}), 400
    if not message or message.role != 'assistant':
        return jsonify({'error': 'message_not_found'}), 404
    try:
        step_index = int(data.get('step_index'))
    except (TypeError, ValueError):
        return jsonify({'error': 'invalid_step_index'}), 400
    try:
        diagram_index = int(data.get('diagram_index', 0))
    except (TypeError, ValueError):
        return jsonify({'error': 'invalid_diagram_index'}), 400
    if diagram_index < 0:
        return jsonify({'error': 'invalid_diagram_index'}), 400
    part_index = None
    if data.get('part_index') is not None:
        try:
            part_index = int(data.get('part_index'))
        except (TypeError, ValueError):
            return jsonify({'error': 'invalid_part_index'}), 400
        if part_index < 0:
            return jsonify({'error': 'invalid_part_index'}), 400
    reason = str(data.get('reason') or '').strip()[:MATH_STEPS_REPAIR_REASON_LIMIT]

    raw_content = message.content or ""
    if message.is_encrypted and raw_content:
        raw_content = decrypt_val(raw_content) or ""
    content = strip_math_steps_python_artifacts(str(raw_content))
    if not content.strip():
        return jsonify({'error': 'message_has_no_content'}), 409
    steps = extract_math_steps(content)
    if not steps or step_index < 0 or step_index >= len(steps):
        return jsonify({'error': 'invalid_step_index'}), 400
    model_key = str(message.model or '').strip()
    if not _is_math_steps_text_model(model_key):
        return jsonify({'error': 'unsupported_model'}), 400
    options = _math_steps_prompt_options(message)
    state = _read_math_steps_state(message)
    step = steps[step_index]
    key = str(step_index)

    target_kind = 'content'
    target_title = step.get('title') or ''
    target_body = step.get('body') or ''
    if part_index is not None:
        entry = state['expanded'].get(key)
        if not entry or part_index >= len(entry):
            return jsonify({'error': 'invalid_part_index'}), 400
        part = entry[part_index]
        target_kind = 'expanded'
        target_title = part.get('title') or target_title
        target_body = part.get('body') or ''
    elif state['simplified'].get(key):
        target_kind = 'simplified'
        target_body = state['simplified'][key]

    fences = find_math_svg_fences(target_body)
    if diagram_index >= len(fences):
        return jsonify({'error': 'diagram_not_found'}), 404
    original_fence = fences[diagram_index]
    current_svg = original_fence['svg']
    if not current_svg:
        return jsonify({'error': 'diagram_not_found'}), 404

    context_text, _ = _build_math_steps_simplify_context(
        message, steps, state, step_index, part_index
    )
    prompt = build_math_steps_repair_diagram_prompt(
        current_svg=current_svg,
        step_body=target_body,
        step_title=target_title,
        context=context_text,
        reason=reason,
    )
    logger.info(
        "math_steps repair_diagram start user=%s message=%s step=%s part=%s diagram=%s target=%s chars_before=%s model=%s",
        current_user.id, message.id, step_index, part_index, diagram_index, target_kind, len(current_svg), model_key,
    )
    try:
        raw_reply, usage_call = _call_math_steps_simplify_model(
            current_user,
            model_key,
            prompt,
            gemini_free_tier=options.get('gemini_free_tier') is True,
        )
    except Exception as exc:
        logger.warning(
            "math_steps repair_diagram failed user=%s message=%s step=%s diagram=%s error=%s",
            current_user.id, message.id, step_index, diagram_index, type(exc).__name__,
        )
        return jsonify({'error': 'repair_failed'}), 502

    repaired_svg = sanitize_repaired_math_svg(raw_reply)
    if not repaired_svg:
        logger.warning(
            "math_steps repair_diagram invalid_svg user=%s message=%s step=%s diagram=%s reply_chars=%s",
            current_user.id, message.id, step_index, diagram_index, len(str(raw_reply or '')),
        )
        return jsonify({'error': 'invalid_svg_result'}), 502

    updated_body = replace_math_svg_fence(target_body, diagram_index, repaired_svg)
    if updated_body is None:
        return jsonify({'error': 'diagram_not_found'}), 404

    if target_kind == 'expanded':
        entry = list(state['expanded'][key])
        entry[part_index] = dict(entry[part_index], body=updated_body)
        state['expanded'][key] = entry
        _write_math_steps_state(message, state)
    elif target_kind == 'simplified':
        state['simplified'][key] = updated_body
        _write_math_steps_state(message, state)
    else:
        # Locate the exact matching mathsvg fence inside the raw message content
        # so every single other character in the entire message stays untouched.
        raw_str = str(raw_content)
        replaced_content = None
        raw_fences = find_math_svg_fences(raw_str)
        # Count mathsvg fences in steps before step_index to map to raw_content cleanly.
        global_offset = sum(len(find_math_svg_fences(s.get('body') or '')) for s in steps[:step_index])
        target_global_idx = global_offset + diagram_index
        if target_global_idx < len(raw_fences):
            replaced_content = replace_math_svg_fence(raw_str, target_global_idx, repaired_svg)
        if replaced_content is None:
            return jsonify({'error': 'diagram_not_found'}), 404
        message.content = encrypt_val(replaced_content) if message.is_encrypted else replaced_content

    _append_math_steps_usage(message, usage_call)
    safe_db_commit()
    logger.info(
        "math_steps repair_diagram done user=%s message=%s step=%s part=%s diagram=%s target=%s chars_before=%s chars_after=%s",
        current_user.id, message.id, step_index, part_index, diagram_index, target_kind, len(current_svg), len(repaired_svg),
    )
    return jsonify({
        'status': 'ok',
        'step_index': step_index,
        'part_index': part_index,
        'diagram_index': diagram_index,
        'target': target_kind,
        'svg_markup': repaired_svg,
        'updated_body': updated_body,
        'math_steps_state': _read_math_steps_state(message),
    })
