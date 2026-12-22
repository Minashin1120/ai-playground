_THREAD_SEARCH_LOCK_KEY = 'ai_chat:thread_content_search'
_THREAD_SEARCH_LOCK_TTL_SECONDS = 60
_THREAD_SEARCH_WAIT_SECONDS = 10.0
_THREAD_SEARCH_POLL_INITIAL_SECONDS = 0.05
_THREAD_SEARCH_POLL_MAX_SECONDS = 0.2
_THREAD_SEARCH_FALLBACK_LOCK = threading.Lock()


def _acquire_thread_search_slot(wait_seconds=None):
    """Serialize content searches, waiting briefly instead of failing immediately.

    Redis provides a server-wide slot; a process-local lock keeps searches
    serialized within one worker when Redis is unavailable.
    """
    wait = _THREAD_SEARCH_WAIT_SECONDS if wait_seconds is None else max(0.0, float(wait_seconds))
    deadline = time.monotonic() + wait
    token = secrets.token_urlsafe(24)
    delay = _THREAD_SEARCH_POLL_INITIAL_SECONDS
    while True:
        try:
            if redis_conn.set(_THREAD_SEARCH_LOCK_KEY, token, nx=True, ex=_THREAD_SEARCH_LOCK_TTL_SECONDS):
                return ('redis', token)
        except Exception as exc:
            log_force(f"DEBUG: thread_search redis lock unavailable: {type(exc).__name__}")
            remaining = max(0.0, deadline - time.monotonic())
            if _THREAD_SEARCH_FALLBACK_LOCK.acquire(timeout=remaining):
                return ('local', None)
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(delay, remaining))
        delay = min(_THREAD_SEARCH_POLL_MAX_SECONDS, delay * 2)


def _release_thread_search_slot(slot):
    if not slot:
        return
    kind, token = slot
    if kind == 'local':
        try:
            _THREAD_SEARCH_FALLBACK_LOCK.release()
        except Exception:
            pass
        return
    try:
        current = redis_conn.get(_THREAD_SEARCH_LOCK_KEY)
        if current in (token, token.encode('utf-8')):
            redis_conn.delete(_THREAD_SEARCH_LOCK_KEY)
    except Exception:
        pass


def _search_thread_ids_in_content(user_id, query):
    """Return thread ids whose message text contains ``query``.

    Encrypted messages are decrypted in memory only; found text is not
    persisted or returned to the client. Unreadable payloads are skipped.
    """
    needle = (query or '').strip().casefold()
    if not needle:
        return set()
    matched = set()
    scanned = 0
    started = time.perf_counter()
    try:
        rows = (
            db.session.query(Message.thread_id, Message.content, Message.is_encrypted)
            .join(Thread, Thread.id == Message.thread_id)
            .filter(Thread.user_id == user_id, ~Thread.title.startswith('[LIBRARY]'))
            .yield_per(500)
        )
        for thread_id, content, is_encrypted in rows:
            scanned += 1
            if not content:
                continue
            try:
                text = decrypt_val(content) if is_encrypted else content
            except Exception:
                continue
            if isinstance(text, str) and needle in text.casefold():
                matched.add(thread_id)
    finally:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        log_force(f"DEBUG: thread_search content scanned={scanned} matched={len(matched)} ms={elapsed_ms}")
    return matched


@app.route('/files/thumb/<path:filename>')
@login_required
def serve_file_thumb(filename):
    actual_rel_path = _resolve_user_upload_rel_path(filename, current_user.id)
    if not actual_rel_path:
        abort(403)
    info = _get_file_disk_info(actual_rel_path)
    if not info or not info.get("exists"):
        abort(404)

    ext = os.path.splitext(actual_rel_path)[1].lower()
    if ext not in _IMAGE_THUMB_EXTS:
        return redirect(url_for('serve_file', filename=filename))

    cache_key = (
        actual_rel_path,
        info.get("mtime"),
        info.get("size"),
        1 if info.get("is_encrypted") else 0,
        _THUMBNAIL_SIZE,
        _THUMBNAIL_QUALITY
    )
    etag = hashlib.sha256(repr(cache_key).encode()).hexdigest()
    request_etag = request.headers.get("If-None-Match") or ""
    if request_etag:
        req_tokens = [tok.strip().strip('"') for tok in request_etag.split(",") if tok.strip()]
        if "*" in req_tokens or etag in req_tokens:
            resp = Response(status=304)
            return _add_thumb_cache_headers(resp, etag=etag)

    thumb_bytes = _thumbnail_bytes_cache_get(cache_key)
    if thumb_bytes is None:
        generation_token = _acquire_thumbnail_generation_slot()
        if generation_token is False:
            return Response(
                status=503,
                headers={"Retry-After": "2", "Cache-Control": "no-store"},
            )
        try:
            # Another request may have generated this exact thumbnail while we
            # waited for the slot, so always check the cache again first.
            thumb_bytes = _thumbnail_bytes_cache_get(cache_key)
            if thumb_bytes is None:
                data = _load_user_file_bytes(actual_rel_path, info)
                if data is None:
                    # A file present on disk that the current key cannot decrypt is a
                    # key-mismatch (unrecoverable) case, not a missing file.
                    if info and info.get("exists"):
                        return _unreadable_file_http_response(filename, is_thumb=True)
                    abort(404)
                thumb_bytes = _make_thumbnail_webp(data, _THUMBNAIL_SIZE, _THUMBNAIL_QUALITY)
                if not thumb_bytes:
                    log_force(f"Thumbnail generation failed for {actual_rel_path}")
                    return redirect(url_for('serve_file', filename=filename))
                _thumbnail_bytes_cache_put(cache_key, thumb_bytes)
        finally:
            _release_thumbnail_generation_slot(generation_token)

    resp = send_file(BytesIO(thumb_bytes), mimetype="image/webp")
    return _add_thumb_cache_headers(resp, etag=etag)

@app.route('/files/preview/<path:filename>')
@login_required
def serve_file_preview(filename):
    actual_rel_path = _resolve_user_upload_rel_path(filename, current_user.id)
    if not actual_rel_path:
        abort(403)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], actual_rel_path)
    if not _path_is_within(app.config['UPLOAD_FOLDER'], file_path):
        abort(403)

    file_ext = os.path.splitext(file_path)[1].lower()
    if file_ext not in ('.mhtml', '.mht'):
        abort(415)

    enc_path = file_path + '.enc'
    if not os.path.exists(file_path) and not os.path.exists(enc_path):
        abort(404)

    info = _get_file_disk_info(actual_rel_path)
    data = _load_user_file_bytes(actual_rel_path, info)
    if data is None:
        if info and info.get("exists"):
            return _unreadable_file_http_response(filename, is_thumb=False)
        abort(404)

    log_force(f"MHTML preview render start: user_id={current_user.id} ext={file_ext} bytes={len(data)}")
    rendered_html = _render_mhtml_preview_html(data)
    if rendered_html is None:
        log_force(f"MHTML preview render error: user_id={current_user.id} ext={file_ext}")
        abort(422)

    resp = Response(rendered_html, mimetype="text/html; charset=utf-8")
    resp.headers["Content-Security-Policy"] = (
        "default-src 'none'; "
        "img-src data:; "
        "style-src 'unsafe-inline' data:; "
        "font-src data:; "
        "media-src data:; "
        "base-uri 'none'; "
        "form-action 'none'; "
        "frame-ancestors 'self';"
    )
    return _add_file_privacy_headers(resp)

@app.route('/files/<path:filename>')
@login_required
def serve_file(filename):
    actual_rel_path = _resolve_user_upload_rel_path(filename, current_user.id)
    if not actual_rel_path:
        abort(403)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], actual_rel_path)
    if not _path_is_within(app.config['UPLOAD_FOLDER'], file_path):
        abort(403)
    
    enc_path = file_path + '.enc'
    mtype = mimetypes.guess_type(file_path)[0] or 'application/octet-stream'
    file_ext = os.path.splitext(file_path)[1].lower()
    force_download = file_ext in _FILE_FORCE_DOWNLOAD_EXTS
    if force_download:
        mtype = 'application/octet-stream'

    if os.path.exists(file_path):
        resp = send_file(file_path, mimetype=mtype, conditional=True, as_attachment=force_download, download_name=os.path.basename(actual_rel_path))
        resp.headers.setdefault("Accept-Ranges", "bytes")
        return _add_file_privacy_headers(resp)
    elif os.path.exists(enc_path):
        info = _get_file_disk_info(actual_rel_path)
        data = _load_user_file_bytes(actual_rel_path, info)
        if data is None:
            if info and info.get("exists"):
                return _unreadable_file_http_response(filename, is_thumb=False)
            abort(404)
        range_header = request.headers.get('Range')
        if range_header:
            m = re.match(r"bytes=(\d*)-(\d*)", range_header)
            if m and (m.group(1) or m.group(2)):
                size = len(data)
                if m.group(1):
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else size - 1
                else:
                    # Suffix range ("bytes=-N"): the last N bytes.
                    start = max(0, size - int(m.group(2)))
                    end = size - 1
                end = min(end, size - 1)
                if start > end or start >= size:
                    return Response(status=416, headers={"Content-Range": f"bytes */{size}"})
                chunk = data[start:end + 1]
                resp = Response(chunk, status=206, mimetype=mtype, direct_passthrough=True)
                resp.headers["Content-Range"] = f"bytes {start}-{end}/{size}"
                resp.headers["Accept-Ranges"] = "bytes"
                resp.headers["Content-Length"] = str(end - start + 1)
                return _add_file_privacy_headers(resp)
        resp = send_file(BytesIO(data), download_name=os.path.basename(actual_rel_path), as_attachment=force_download, mimetype=mtype)
        return _add_file_privacy_headers(resp)
    else:
        abort(404)

@app.route('/api/threads', methods=['GET', 'POST'])
@login_required
def handle_threads():
    log_force(f"DEBUG: handle_threads started, method={request.method}")
    if request.method == 'GET':
        q = request.args.get('q', '').strip()
        page = request.args.get('page', 1, type=int)
        project_scope = (request.args.get('project_scope') or '').strip().lower()
        project_filter_ref = (request.args.get('project_id') or '').strip()
        exclude_project_ref = (request.args.get('exclude_project_id') or '').strip()
        sort_mode = (request.args.get('sort') or '').strip().lower()
        per_page = 20
        log_force(f"DEBUG: handle_threads query q_len={len(q)}, page={page}, exclude_project={exclude_project_ref}, sort={sort_mode}")
        search_slot = None
        search_wait_started = time.perf_counter() if q else None
        if q:
            search_slot = _acquire_thread_search_slot()
            if not search_slot:
                log_force("DEBUG: handle_threads search_busy")
                busy = jsonify({'error': 'search_busy', 'retry_after': 2})
                busy.status_code = 429
                busy.headers['Retry-After'] = '2'
                busy.headers['Cache-Control'] = 'no-store'
                return busy
            waited_ms = int((time.perf_counter() - search_wait_started) * 1000)
            if waited_ms >= 50:
                log_force(f"DEBUG: handle_threads search_waited ms={waited_ms}")
        try:
            query = Thread.query.filter_by(user_id=current_user.id).filter(~Thread.title.startswith("[LIBRARY]"))
            if project_filter_ref:
                if project_filter_ref.lower() in ('none', 'unassigned'):
                    query = query.filter(Thread.project_id.is_(None))
                else:
                    proj = resolve_project_for_user(project_filter_ref, current_user.id)
                    if not proj:
                        return jsonify({'threads': [], 'has_next': False, 'next_page': None})
                    query = query.filter(Thread.project_id == proj.id)
            elif project_scope == 'unassigned' and not q:
                query = query.filter(Thread.project_id.is_(None))
            if exclude_project_ref:
                excl_proj = resolve_project_for_user(exclude_project_ref, current_user.id)
                if excl_proj:
                    query = query.filter(or_(Thread.project_id.is_(None), Thread.project_id != excl_proj.id))
            if q:
                if current_user.enable_e2ee:
                    matched_ids = _search_thread_ids_in_content(current_user.id, q)
                    if matched_ids:
                        query = query.filter(or_(Thread.title.contains(q), Thread.id.in_(matched_ids)))
                    else:
                        query = query.filter(Thread.title.contains(q))
                else:
                    query = query.join(Message).filter(or_(Thread.title.contains(q), Message.content.contains(q))).distinct()
            
            if sort_mode in ('updated', 'updated_desc'):
                order_cols = (Thread.updated_at.desc(), Thread.id.desc())
            else:
                order_cols = (Thread.is_bookmarked.desc(), Thread.bookmarked_at.desc(), Thread.updated_at.desc())
            pagination = query.order_by(*order_cols).paginate(page=page, per_page=per_page, error_out=False)
            proj_ids = sorted({t.project_id for t in pagination.items if getattr(t, 'project_id', None)})
            proj_map = {}
            if proj_ids:
                for p in Project.query.filter(Project.user_id == current_user.id, Project.id.in_(proj_ids)).all():
                    proj_map[p.id] = p
            threads = []
            for t in pagination.items:
                p_obj = proj_map.get(getattr(t, 'project_id', None))
                threads.append({
                    'id': t.public_id or t.id,
                    'title': t.title,
                    'is_bookmarked': bool(t.is_bookmarked),
                    'last_model': t.last_model,
                    'is_temporary': bool(getattr(t, "is_temporary", False)),
                    'project_id': p_obj.uuid if p_obj else None,
                    'project_name': p_obj.name if p_obj else None,
                    'updated_at': t.updated_at.isoformat() + 'Z' if getattr(t, 'updated_at', None) else None,
                })
            log_force(f"DEBUG: handle_threads returning {len(threads)} threads")
            return jsonify({
                'threads': threads,
                'has_next': pagination.has_next,
                'next_page': pagination.next_num
            })
        except Exception as e:
            log_force(f"DEBUG: handle_threads GET failed: {e}")
            raise e
        finally:
            _release_thread_search_slot(search_slot)
    
    # POST logic
    try:
        payload = request.get_json(silent=True) or {}
        requested_temp = _coerce_bool_or_none(payload.get('is_temporary'))
        requested_project_ref = payload.get('project_id')
        resolved_project = None
        if requested_project_ref:
            resolved_project = resolve_project_for_user(requested_project_ref, current_user.id)
            if not resolved_project:
                return jsonify({'error': 'invalid_project'}), 404
        log_force(f"DEBUG: handle_threads creating new thread, is_temporary={requested_temp}")
        t = Thread(
            user_id=current_user.id,
            public_id=generate_thread_public_id(),
            is_temporary=bool(requested_temp),
            project_id=resolved_project.id if resolved_project else None,
            include_project_instruction=True,
        )
        db.session.add(t)
        safe_db_commit()
        log_force(f"DEBUG: handle_threads thread created, public_id={t.public_id}")
        if bool(t.is_temporary):
            _mark_temp_chat_presence(
                t,
                current_user.id,
                timeout_seconds=_get_user_temp_chat_timeout_seconds(current_user)
            )
        return jsonify({
            'id': t.public_id,
            'title': t.title,
            'is_temporary': bool(t.is_temporary),
            'project_id': resolved_project.uuid if resolved_project else None,
            'project_name': resolved_project.name if resolved_project else None,
            'include_project_instruction': True,
            **_get_temp_chat_runtime_meta(t, user=current_user)
        })
    except Exception as e:
        log_force(f"DEBUG: handle_threads POST failed: {e}")
        raise e

@app.route('/api/threads/<thread_id>', methods=['GET', 'DELETE'])
@login_required
def handle_thread_item(thread_id):
    if request.method == 'DELETE':
        _lock_chat_files(current_user.id)
    t = resolve_thread_for_user(thread_id, current_user.id)
    if not t: return jsonify({'error': '403'}), 403
    if request.method == 'GET':
        limit = request.args.get('limit', type=int)
        before_id = request.args.get('before_id', type=int)
        include_meta_raw = str(request.args.get('include_meta', '1')).strip().lower()
        include_meta = include_meta_raw not in ('0', 'false', 'no', 'off')
        if limit is not None:
            limit = max(1, min(limit, 200))
        has_older_messages = False
        total_messages = None
        oldest_loaded_id = None

        q = Message.query.filter_by(thread_id=t.id)
        if before_id:
            q = q.filter(Message.id < before_id)

        if limit:
            # Page by message ID (cursor=before_id) and then restore stable presentation order.
            rows_desc = q.order_by(Message.id.desc()).limit(limit + 1).all()
            if len(rows_desc) > limit:
                has_older_messages = True
                rows_desc = rows_desc[:limit]
            ms = sorted(rows_desc, key=lambda m: ((m.timestamp or datetime.min), m.id))
            if ms:
                oldest_loaded_id = ms[0].id
            if before_id is None:
                total_messages = None
        else:
            # Ensure stable ordering even when timestamps collide (e.g., rapid edit/regenerate).
            ms = Message.query.filter_by(thread_id=t.id).order_by(Message.timestamp, Message.id).all()
            if ms:
                oldest_loaded_id = ms[0].id
        batch_by_assistant = {}
        try:
            batch_query = GeminiBatchJob.query.filter_by(thread_id=t.id)
            if limit:
                batch_query = batch_query.filter(
                    GeminiBatchJob.assistant_message_id.in_([m.id for m in ms])
                )
            batch_rows = batch_query.all() if ms else []
            batch_by_assistant = {row.assistant_message_id: row for row in batch_rows}
        except Exception:
            # The startup schema migration may still be completing on a fresh install.
            batch_by_assistant = {}
        sync_uuids = {
            ref.message_id: ref.client_uuid
            for ref in SyncMessageRef.query.filter(
                SyncMessageRef.user_id == current_user.id,
                SyncMessageRef.thread_id == t.id,
                SyncMessageRef.message_id.in_([m.id for m in ms]),
            ).all()
        } if ms else {}
        trace_by_job = {}
        try:
            job_ids = sorted({str(m.job_id) for m in ms if getattr(m, 'job_id', None)})
            if job_ids:
                trace_by_job = {
                    row.job_id: row
                    for row in ChatLatencyTrace.query.filter(
                        ChatLatencyTrace.user_id == current_user.id,
                        ChatLatencyTrace.job_id.in_(job_ids),
                    ).all()
                }
        except Exception:
            trace_by_job = {}
        parent_timestamps = {m.id: m.timestamp for m in ms}
        missing_parent_ids = sorted({
            m.parent_id for m in ms
            if m.role == 'assistant' and m.parent_id and m.parent_id not in parent_timestamps
        })
        if missing_parent_ids:
            try:
                parent_timestamps.update({
                    row.id: row.timestamp
                    for row in Message.query.filter(Message.id.in_(missing_parent_ids)).with_entities(
                        Message.id, Message.timestamp
                    ).all()
                })
            except Exception:
                pass
        res = []
        for m in ms:
            cnt = decrypt_val(m.content) if m.is_encrypted else m.content
            try:
                prompt_options = json.loads(m.prompt_options) if m.prompt_options else None
            except (TypeError, ValueError):
                prompt_options = None
            try:
                raw_math_steps_state = m.math_steps_state
                if raw_math_steps_state and m.is_encrypted:
                    raw_math_steps_state = decrypt_val(raw_math_steps_state)
                math_steps_state = json.loads(raw_math_steps_state) if raw_math_steps_state else None
            except (TypeError, ValueError):
                math_steps_state = None
            tht = decrypt_val(m.thought_data) if (m.is_encrypted and m.thought_data) else m.thought_data
            thought_text = extract_reasoning_text(tht)
            token_in = None
            token_out = None
            token_total = None
            tokens_content = None
            tokens_thought = None
            legacy_token_total = None
            legacy_token_in = None
            legacy_token_out = None
            if (m.tokens_in and m.tokens_in > 0) or (m.tokens_out and m.tokens_out > 0):
                token_in = m.tokens_in if m.tokens_in and m.tokens_in > 0 else None
                token_out = m.tokens_out if m.tokens_out and m.tokens_out > 0 else None
                token_total = sum_token_counts(token_in, token_out)
                stored_tokens_thought = getattr(m, 'tokens_thought', None)
                if stored_tokens_thought is not None and stored_tokens_thought > 0:
                    tokens_thought = stored_tokens_thought
            elif m.tokens is not None and m.tokens > 0 and (should_count_tokens_for_display(m.model) or not m.model):
                if m.role == 'user':
                    legacy_token_in = m.tokens
                else:
                    legacy_token_out = m.tokens
                legacy_token_total = m.tokens
            if token_total is None and should_count_tokens_for_display(m.model):
                details = build_message_token_details(m.role, cnt, thought_text, m.model, token_in, token_out)
                token_in = details["tokens_in"] if details["tokens_in"] is not None else token_in
                token_out = details["tokens_out"] if details["tokens_out"] is not None else token_out
                token_total = details["tokens_total"] if details["tokens_total"] is not None else token_total
                tokens_content = details["tokens_content"]
                tokens_thought = details["tokens_thought"]
            if token_total is None and legacy_token_total is not None:
                token_in = token_in if token_in is not None else legacy_token_in
                token_out = token_out if token_out is not None else legacy_token_out
                token_total = legacy_token_total
            batch_row = batch_by_assistant.get(m.id)
            if token_out is not None:
                tokens_content = max(0, token_out - (tokens_thought or 0))
            processing_time = None
            if m.role == 'assistant' and not batch_row:
                fallback_ms = None
                parent_ts = parent_timestamps.get(m.parent_id) if m.parent_id else None
                if parent_ts and m.timestamp:
                    try:
                        fallback_ms = max(0, int((m.timestamp - parent_ts).total_seconds() * 1000))
                    except Exception:
                        fallback_ms = None
                try:
                    processing_time = build_message_processing_time(
                        trace_by_job.get(str(m.job_id)) if getattr(m, 'job_id', None) else None,
                        fallback_total_ms=fallback_ms,
                    )
                except Exception:
                    processing_time = None
            res.append({
                'missing_files': _missing_message_files(m, current_user.id),
                'id': m.id,
                'client_uuid': sync_uuids.get(m.id),
                'role': m.role, 
                'content': cnt, 
                'image_url': m.image_url, 
                'model': m.model, 
                'prompt_options': prompt_options if isinstance(prompt_options, dict) else None,
                'math_steps_state': math_steps_state if isinstance(math_steps_state, dict) else None,
                'thought_data': tht,
                'tokens': token_total,
                'tokens_in': token_in,
                'tokens_out': token_out,
                'tokens_content': tokens_content,
                'tokens_thought': tokens_thought,
                'is_encrypted': bool(m.is_encrypted),
                'quote_text': m.quote_text,
                'parent_id': m.parent_id,
                'skill_uuid': m.skill_uuid,
                'skill_name': m.skill_name,
                # Legacy aliases for older clients.
                'gem_uuid': m.skill_uuid,
                'gem_name': m.skill_name,
                'created_at': m.timestamp.isoformat() + 'Z' if m.timestamp else None,
                'processing_time': processing_time,
                'batch_job': ({
                    'job_id': batch_row.job_id,
                    'state': batch_row.state,
                    'status_text': batch_row.status_text,
                    'error': batch_row.error,
                    'model': batch_row.model,
                    'provider': batch_row.provider,
                } if batch_row else None)
            })
        # Answers that cite a file an earlier turn's code execution saved.
        _apply_thread_sandbox_image_refs(t.id, res)
        payload = {
            'messages': res,
            'has_older_messages': bool(has_older_messages),
            'oldest_loaded_id': oldest_loaded_id,
            'loaded_count': len(res),
            'total_messages': total_messages
        }
        if include_meta:
            pending_job = None
            try:
                pending_raw = redis_conn.get(f"pending_job:{current_user.id}:{t.id}")
                if pending_raw:
                    try:
                        pending_job = json.loads(pending_raw)
                    except Exception:
                        pending_job = {"job_id": pending_raw.decode("utf-8", "ignore")}
            except Exception:
                pending_job = None
            thread_project = (
                Project.query.filter_by(id=t.project_id, user_id=current_user.id).first()
                if getattr(t, 'project_id', None) else None
            )
            payload.update({
                'title': t.title,
                'custom_instruction': t.custom_instruction,
                'include_global_instruction': t.include_global_instruction if t.include_global_instruction is not None else True,
                'project_id': thread_project.uuid if thread_project else None,
                'project_name': thread_project.name if thread_project else None,
                'include_project_instruction': t.include_project_instruction if getattr(t, 'include_project_instruction', None) is not None else True,
                'last_model': t.last_model,
                'last_skill_uuid': t.last_skill_uuid,
                'last_gem_uuid': t.last_skill_uuid,
                'enable_prompt_caching': bool(getattr(t, "enable_prompt_caching", False)),
                'prompt_cache_provider': getattr(t, "prompt_cache_provider", None),
                'is_temporary': bool(getattr(t, "is_temporary", False)),
                'branch_origin': _branch_origin(t),
                'pending_job': pending_job
            })
            payload.update(_get_temp_chat_runtime_meta(t, user=current_user))
        return jsonify(payload)

    temp_member = _temp_chat_member(t)
    refs = set()
    for m in t.messages:
        refs.update(_message_file_refs(m, current_user.id))
    _delete_unreferenced_upload_refs(current_user.id, refs, exclude_threads=[t.id])

    db.session.delete(t)
    safe_db_commit()
    _clear_temp_chat_tracking(temp_member)
    try:
        redis_conn.delete(f"pending_job:{current_user.id}:{t.id}")
    except Exception:
        pass
    return jsonify({'status': 'deleted'})


_ANIME_DENOISE_MODEL_FILENAME = "esrgan.onnx"
_ANIME_DENOISE_MODEL_SHA256 = "80b3a3b92d69ab457220925f5deb5b9c8b113cb41b075603139a4234c912344d"


def _anime_denoise_model_path():
    return os.path.join(app.root_path, "instance", "models", _ANIME_DENOISE_MODEL_FILENAME)


@app.route('/models/anime-denoise/esrgan.onnx', methods=['GET', 'HEAD'])
def serve_anime_denoise_model():
    """Serve the locally provisioned Real-ESRGAN anime 6B ONNX model same-origin.

    The model binary is not committed to git; provision it once on the host via
    `python3 scripts/fetch_denoise_model.py`.
    """
    model_path = _anime_denoise_model_path()
    if not os.path.isfile(model_path):
        return jsonify({
            'error': 'denoise_model_not_installed',
            'message': 'ノイズ除去モデルがサーバーに配置されていません（scripts/fetch_denoise_model.py で取得してください）。',
        }), 404

    etag = _ANIME_DENOISE_MODEL_SHA256
    req_etag = (request.headers.get('If-None-Match') or '').strip()
    if req_etag:
        tokens = [t.strip().strip('"') for t in req_etag.split(',') if t.strip()]
        if '*' in tokens or etag in tokens:
            resp = Response(status=304)
            resp.headers['ETag'] = f'"{etag}"'
            resp.headers['Cache-Control'] = 'public, max-age=31536000, immutable'
            return resp

    resp = send_file(
        model_path,
        mimetype='application/octet-stream',
        as_attachment=False,
        conditional=True,
        etag=False,
    )
    resp.headers['ETag'] = f'"{etag}"'
    resp.headers['Cache-Control'] = 'public, max-age=31536000, immutable'
    resp.headers['X-Content-Type-Options'] = 'nosniff'
    return resp
