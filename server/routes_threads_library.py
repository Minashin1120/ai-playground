import heapq
import re


_LIBRARY_SCAN_REDIS_KEY = 'ai_chat:library_scan'
_LIBRARY_SCAN_REDIS_TTL = 60
_LIBRARY_SCAN_FALLBACK_LOCK = threading.Lock()


def _acquire_library_scan_lock():
    token = secrets.token_urlsafe(24)
    try:
        if redis_conn.set(_LIBRARY_SCAN_REDIS_KEY, token, nx=True, ex=_LIBRARY_SCAN_REDIS_TTL):
            return ('redis', token)
        return None
    except Exception:
        # Keep the endpoint available if Redis is temporarily unavailable, but
        # still serialize scans within this worker process.
        if _LIBRARY_SCAN_FALLBACK_LOCK.acquire(blocking=False):
            return ('local', None)
        return None


def _release_library_scan_lock(lock):
    if not lock:
        return
    kind, token = lock
    try:
        if kind == 'redis' and token:
            current = redis_conn.get(_LIBRARY_SCAN_REDIS_KEY)
            if current in (token, token.encode('utf-8')):
                redis_conn.delete(_LIBRARY_SCAN_REDIS_KEY)
    except Exception:
        pass
    finally:
        if kind == 'local':
            _LIBRARY_SCAN_FALLBACK_LOCK.release()


def _library_scan_guard(view):
    def guarded(*args, **kwargs):
        lock = _acquire_library_scan_lock()
        if not lock:
            response = jsonify({'error': 'library_busy', 'retry_after': 2})
            response.status_code = 429
            response.headers['Retry-After'] = '2'
            response.headers['Cache-Control'] = 'no-store'
            return response
        try:
            return view(*args, **kwargs)
        finally:
            _release_library_scan_lock(lock)
    guarded.__name__ = view.__name__
    return guarded


@app.route('/api/encryption_scan', methods=['GET'])
@login_required
def encryption_scan():
    thread_id = request.args.get('thread_id')
    q = Message.query.join(Thread, Message.thread_id == Thread.id).filter(Thread.user_id == current_user.id)
    target_thread = None
    if thread_id:
        target_thread = resolve_thread_for_user(thread_id, current_user.id)
        if not target_thread:
            return jsonify({'error': 'Invalid thread'}), 403
        q = q.filter(Message.thread_id == target_thread.id)
    try:
        total = q.count()
        encrypted = q.filter(Message.is_encrypted.is_(True)).count()
        unencrypted = q.filter((Message.is_encrypted.is_(False)) | (Message.is_encrypted.is_(None))).order_by(Message.timestamp.desc()).limit(100).all()
        unenc_list = []
        for m in unencrypted:
            unenc_list.append({
                "id": m.id,
                "thread_id": m.thread.public_id if m.thread else None,
                "role": m.role,
                "timestamp": m.timestamp.isoformat() if m.timestamp else None
            })
        return jsonify({
            "thread_id": target_thread.public_id if target_thread else None,
            "total": total,
            "encrypted": encrypted,
            "unencrypted": total - encrypted,
            "samples": unenc_list
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/admin/threads', methods=['GET'])
@login_required
def admin_threads_list():
    """List the current admin account's own threads with encryption status.

    Username selection was removed: only the logged-in admin's chats are in scope.
    """
    if not getattr(current_user, "is_admin", False):
        return jsonify({'error': '403'}), 403
    q = (request.args.get('q') or '').strip()
    query = Thread.query.filter_by(user_id=current_user.id)
    if q:
        query = query.filter(Thread.title.contains(q))
    threads = query.order_by(Thread.updated_at.desc()).limit(500).all()
    # Aggregate counts in SQL without transferring message bodies or an N+1 query.
    counts = {}
    if threads:
        from sqlalchemy import func
        rows = db.session.query(
            Message.thread_id, Message.is_encrypted, func.count(Message.id)
        ).filter(Message.thread_id.in_([t.id for t in threads])).group_by(
            Message.thread_id, Message.is_encrypted
        ).all()
        for thread_id, is_encrypted, count in rows:
            total, encrypted = counts.get(thread_id, (0, 0))
            counts[thread_id] = (total + count, encrypted + (count if is_encrypted else 0))
    res = []
    for t in threads:
        total, enc = counts.get(t.id, (0, 0))
        res.append({
            'thread_id': t.public_id or t.id,
            'title': t.title,
            'updated_at': t.updated_at.isoformat() if t.updated_at else None,
            'message_count': total,
            'encrypted_count': enc,
            'encrypted': enc > 0,
        })
    return jsonify({
        'user': {
            'username': current_user.username,
            'enable_e2ee': bool(getattr(current_user, 'enable_e2ee', False)),
        },
        'threads': res
    })

@app.route('/api/admin/threads/<thread_id>/encryption', methods=['POST'])
@login_required
def admin_toggle_thread_encryption(thread_id):
    """Decrypt or re-encrypt a single thread owned by the current admin account."""
    if not getattr(current_user, "is_admin", False):
        return jsonify({'error': '403'}), 403
    data = request.get_json(silent=True) or {}
    enable = bool(data.get('enable'))
    # Scope to the admin's own threads only (other users' chats are never targeted).
    t = resolve_thread_for_user(thread_id, current_user.id)
    if not t:
        return jsonify({'error': 'thread_not_found'}), 404
    changed = 0
    for m in t.messages:
        if enable and not m.is_encrypted:
            if m.content:
                m.content = encrypt_val(m.content)
            if m.thought_data:
                m.thought_data = encrypt_val(m.thought_data)
            m.is_encrypted = True
            changed += 1
        elif not enable and m.is_encrypted:
            if m.content:
                m.content = decrypt_val(m.content)
            if m.thought_data:
                m.thought_data = decrypt_val(m.thought_data)
            m.is_encrypted = False
            changed += 1
    safe_db_commit()
    return jsonify({
        'status': 'ok',
        'thread_id': t.public_id or t.id,
        'enable': enable,
        'changed': changed,
        'total': len(t.messages)
    })

@app.route('/api/threads/<thread_id>/settings', methods=['GET', 'PUT'])
@login_required
def update_thread_settings(thread_id):
    log_force(f"DEBUG: update_thread_settings started for {thread_id}, method={request.method}")
    t = resolve_thread_for_user(thread_id, current_user.id)
    if not t:
        log_force(f"DEBUG: thread not found for {thread_id}")
        return jsonify({'error': '403'}), 403
    if request.method == 'GET':
        log_force(f"DEBUG: update_thread_settings GET returning data for {thread_id}")
        proj = (
            Project.query.filter_by(id=t.project_id, user_id=current_user.id).first()
            if getattr(t, 'project_id', None) else None
        )
        proj_file_count = (
            ProjectFile.query.filter_by(project_id=proj.id, user_id=current_user.id).count()
            if proj else 0
        )
        return jsonify({
            'custom_instruction': t.custom_instruction,
            'include_global_instruction': t.include_global_instruction if t.include_global_instruction is not None else True,
            'project_id': proj.uuid if proj else None,
            'project_name': proj.name if proj else None,
            'project_instruction': (proj.instruction or '') if proj else '',
            'project_file_count': proj_file_count,
            'project_use_vision_for_images': bool(getattr(proj, 'use_vision_for_images', False)) if proj else False,
            'project_vision_model': (getattr(proj, 'vision_model', None) or '') if proj else '',
            'include_project_instruction': t.include_project_instruction if getattr(t, 'include_project_instruction', None) is not None else True,
            'is_temporary': bool(getattr(t, "is_temporary", False)),
            **_get_temp_chat_runtime_meta(t, user=current_user)
        })
    d = request.json or {}
    log_force(f"DEBUG: update_thread_settings received keys: {sorted(d.keys())}")
    if 'custom_instruction' in d:
        custom_instruction = str(d.get('custom_instruction') or '')
        if len(custom_instruction) > 100_000:
            return jsonify({'error': 'payload_too_large'}), 413
        t.custom_instruction = custom_instruction
    if 'include_global_instruction' in d:
        t.include_global_instruction = bool(d['include_global_instruction'])
    if 'include_project_instruction' in d:
        t.include_project_instruction = bool(d['include_project_instruction'])
    if 'project_id' in d:
        raw_pid = d.get('project_id')
        if raw_pid is None or str(raw_pid).strip() == '':
            t.project_id = None
        else:
            target_proj = resolve_project_for_user(raw_pid, current_user.id)
            if not target_proj:
                return jsonify({'error': 'invalid_project'}), 404
            t.project_id = target_proj.id
    if 'is_temporary' in d:
        requested_temp = _coerce_bool_or_none(d.get('is_temporary'))
        t.is_temporary = bool(requested_temp)
    if 'enable_prompt_caching' in d:
        if bool(d.get('enable_prompt_caching')):
            t.enable_prompt_caching = True
        else:
            _delete_thread_gemini_explicit_cache(t, current_user)
            _forget_prompt_cache(t)

    t.updated_at = datetime.utcnow()
    db.session.add(t)
    log_force(f"DEBUG: calling safe_db_commit")
    safe_db_commit()
    log_force(f"DEBUG: safe_db_commit finished")
    if bool(getattr(t, "is_temporary", False)):
        _mark_temp_chat_presence(
            t,
            current_user.id,
            timeout_seconds=_get_user_temp_chat_timeout_seconds(current_user)
        )
    else:
        _clear_temp_chat_tracking_for_thread(t)
    log_force(f"DEBUG: update_thread_settings returning ok")
    temp_meta = _get_temp_chat_runtime_meta(t, user=current_user)
    saved_proj = (
        Project.query.filter_by(id=t.project_id, user_id=current_user.id).first()
        if getattr(t, 'project_id', None) else None
    )
    return jsonify({
        'status': 'ok',
        'is_temporary': bool(getattr(t, "is_temporary", False)),
        'enable_prompt_caching': bool(getattr(t, "enable_prompt_caching", False)),
        'project_id': saved_proj.uuid if saved_proj else None,
        'project_name': saved_proj.name if saved_proj else None,
        'include_project_instruction': t.include_project_instruction if getattr(t, 'include_project_instruction', None) is not None else True,
        'timeout_seconds': temp_meta.get('timeout_seconds'),
        'temp_chat_expires_at': temp_meta.get('temp_chat_expires_at'),
        'temp_chat_remaining_seconds': temp_meta.get('temp_chat_remaining_seconds')
    })

@app.route('/api/threads/<thread_id>/title', methods=['PUT'])
@login_required
def update_title(thread_id):
    t = resolve_thread_for_user(thread_id, current_user.id)
    if not t: return jsonify({'error': '403'}), 403
    data = request.get_json(silent=True) or {}
    t.title = _normalize_thread_title(data.get('title', 'Untitled'))
    safe_db_commit()
    return jsonify({'status': 'ok', 'title': t.title})

@app.route('/api/threads/<thread_id>/bookmark', methods=['POST'])
@login_required
def toggle_bookmark(thread_id):
    t = resolve_thread_for_user(thread_id, current_user.id)
    if not t: return jsonify({'error': '403'}), 403
    t.is_bookmarked = not bool(t.is_bookmarked)
    t.bookmarked_at = datetime.utcnow() if t.is_bookmarked else None
    safe_db_commit()
    return jsonify({'status': 'ok', 'is_bookmarked': t.is_bookmarked})

@app.route('/api/messages/<int:mid>', methods=['DELETE'])
@login_required
def delete_message(mid):
    _lock_chat_files(current_user.id)
    msg = Message.query.get_or_404(mid)
    if msg.thread.user_id != current_user.id: return jsonify({'error': '403'}), 403
    thread_id = msg.thread_id
    scope = (request.args.get('scope') or 'following').strip().lower()
    deleted_ids = None
    if scope == 'single':
        _delete_single_message(msg, current_user.id)
    elif scope == 'branch':
        deleted_ids = _delete_message_branch(msg, current_user.id)
    else:
        _delete_message_and_following(msg, current_user.id)
    safe_db_commit()
    app.logger.info('message_deleted user_id=%s thread_id=%s message_id=%s scope=%s',
                    current_user.id, thread_id, mid, scope)
    payload = {'status': 'ok', 'scope': scope}
    if deleted_ids is not None:
        payload['deleted_ids'] = deleted_ids
    return jsonify(payload)


def _delete_message_branch(msg, user_id):
    """Deletes [msg] and only its descendant subtree via parent_id, leaving sibling branches intact."""
    thread_id = msg.thread_id
    target_id = msg.id
    rows = db.session.query(Message.id, Message.parent_id).filter(Message.thread_id == thread_id).all()
    children_by_parent = {}
    for row_id, row_parent_id in rows:
        children_by_parent.setdefault(row_parent_id, []).append(row_id)
    deleted_ids = []
    seen = set()
    queue = [target_id]
    while queue:
        cur = queue.pop(0)
        if cur in seen:
            continue
        seen.add(cur)
        deleted_ids.append(cur)
        for child_id in children_by_parent.get(cur, ()):
            if child_id not in seen:
                queue.append(child_id)
    msgs_to_delete = Message.query.filter(
        Message.thread_id == thread_id, Message.id.in_(deleted_ids)
    ).all()
    refs = set()
    for item in msgs_to_delete:
        refs.update(_message_file_refs(item, user_id))
    _delete_unreferenced_upload_refs(user_id, refs, exclude_messages=deleted_ids)
    # Unlink self-FKs before deleting for MySQL per-row FK safety.
    Message.query.filter(
        Message.thread_id == thread_id, Message.parent_id.in_(deleted_ids)
    ).update({Message.parent_id: None}, synchronize_session=False)
    Message.query.filter(
        Message.thread_id == thread_id, Message.id.in_(deleted_ids)
    ).delete(synchronize_session=False)
    SyncMessageRef.query.filter(SyncMessageRef.message_id.in_(deleted_ids)).delete(synchronize_session=False)
    _sync_touch_threads(db.session.connection(), [thread_id])
    return deleted_ids


def _delete_single_message(msg, user_id):
    """Deletes only [msg] and re-parents its direct children to [msg.parent_id] to preserve the rest of the thread."""
    thread_id = msg.thread_id
    target_id = msg.id
    parent_id = msg.parent_id
    refs = set(_message_file_refs(msg, user_id))
    _delete_unreferenced_upload_refs(user_id, refs, exclude_messages=[target_id])
    # Re-parent direct children before deleting so MySQL self-FK checks pass and subsequent history stays intact.
    Message.query.filter(Message.thread_id == thread_id, Message.parent_id == target_id).update(
        {Message.parent_id: parent_id}, synchronize_session=False)
    Message.query.filter(Message.thread_id == thread_id, Message.id == target_id).delete(synchronize_session=False)
    SyncMessageRef.query.filter(SyncMessageRef.message_id == target_id).delete(synchronize_session=False)
    _sync_touch_threads(db.session.connection(), [thread_id])


_TASK_LINE_RE = re.compile(r'^(\s*(?:[-*+]|\d+[.)])\s+\[)([ xX])(\])')
_FENCE_LINE_RE = re.compile(r'^\s*(`{3,}|~{3,})')


def _toggle_markdown_task_item(content, task_index, checked):
    """Toggles the [task_index]-th GFM task list checkbox outside fenced code blocks."""
    if not isinstance(content, str) or task_index < 0:
        return None
    lines = content.splitlines(keepends=True)
    current_idx = 0
    fence_char = None
    fence_len = 0
    for i, line in enumerate(lines):
        stripped = line.rstrip('\r\n')
        fence_match = _FENCE_LINE_RE.match(stripped)
        if fence_match:
            marker = fence_match.group(1)
            if fence_char is None:
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                fence_char = None
                fence_len = 0
            continue
        if fence_char is not None:
            continue
        m = _TASK_LINE_RE.match(line)
        if m:
            if current_idx == task_index:
                mark = 'x' if checked else ' '
                lines[i] = f'{m.group(1)}{mark}{m.group(3)}{line[m.end():]}'
                return ''.join(lines)
            current_idx += 1
    return None


@app.route('/api/messages/<int:mid>/task-check', methods=['POST'])
@login_required
def toggle_message_task_check(mid):
    msg = Message.query.get_or_404(mid)
    if msg.thread.user_id != current_user.id:
        return jsonify({'error': '403'}), 403
    data = request.get_json(silent=True) or {}
    task_index = data.get('task_index')
    checked = data.get('checked')
    if not isinstance(task_index, int) or isinstance(task_index, bool) or task_index < 0:
        return jsonify({'error': 'Invalid task_index'}), 400
    if not isinstance(checked, bool):
        return jsonify({'error': 'Invalid checked'}), 400

    updated_content = None
    if msg.is_encrypted:
        encrypted_content = data.get('encrypted_content')
        if not isinstance(encrypted_content, str) or not encrypted_content:
            return jsonify({'error': 'encrypted_content required'}), 400
        msg.content = encrypted_content
    else:
        raw_content = decrypt_val(msg.content) or ''
        updated_content = _toggle_markdown_task_item(raw_content, task_index, checked)
        if updated_content is None:
            return jsonify({'error': 'Task item not found'}), 404
        msg.content = encrypt_val(updated_content)

    _sync_touch_threads(db.session.connection(), [msg.thread_id])
    safe_db_commit()
    app.logger.info(
        'message_task_check_updated user_id=%s thread_id=%s message_id=%s task_index=%s checked=%s',
        current_user.id, msg.thread_id, mid, task_index, checked,
    )
    res = {'status': 'ok', 'task_index': task_index, 'checked': checked}
    if updated_content is not None:
        res['content'] = updated_content
    return jsonify(res)


def _delete_message_and_following(msg, user_id):
    """Deletes [msg] and every message created at or after it in the same chat (all branches)."""
    thread_id, timestamp = msg.thread_id, msg.timestamp
    msgs_to_delete = Message.query.filter(Message.thread_id == thread_id, Message.timestamp >= timestamp).all()
    deleted_ids = [m.id for m in msgs_to_delete]
    refs = set()
    for m in msgs_to_delete:
        refs.update(_message_file_refs(m, user_id))
    _delete_unreferenced_upload_refs(user_id, refs, exclude_messages=deleted_ids)
    # MySQL checks self-referencing foreign keys per row, including references
    # between rows in the same DELETE. Unlink children before deleting parents.
    if deleted_ids:
        Message.query.filter(Message.thread_id == thread_id, Message.parent_id.in_(deleted_ids)).update(
            {Message.parent_id: None}, synchronize_session=False)
    Message.query.filter(Message.thread_id == thread_id, Message.timestamp >= timestamp).delete(synchronize_session=False)
    # The bulk delete skips ORM events, so the Android sync bookkeeping is updated here.
    if deleted_ids:
        SyncMessageRef.query.filter(SyncMessageRef.message_id.in_(deleted_ids)).delete(synchronize_session=False)
    _sync_touch_threads(db.session.connection(), [thread_id])

class _LibraryHeapEntry:
    """Keep the worst selected item at the heap root."""

    __slots__ = ('key', 'item', 'reverse')

    def __init__(self, key, item, reverse):
        self.key = key
        self.item = item
        self.reverse = reverse

    def __lt__(self, other):
        if self.reverse:
            return self.key < other.key
        return self.key > other.key


def _library_sort_spec(sort_order, item):
    filename = str(item.get('filename') or '').casefold()
    filepath = str(item.get('filepath') or '')
    timestamp = int(item.get('ts') or 0)
    if sort_order == 'oldest':
        return (timestamp, filename, filepath), False
    if sort_order == 'name_asc':
        return (filename, -timestamp, filepath), False
    if sort_order == 'name_desc':
        return (filename, -timestamp, filepath), True
    return (timestamp, filename, filepath), True


def _library_item_is_better(candidate, current, reverse):
    return candidate > current if reverse else candidate < current


@app.route('/api/files', methods=['GET'])
@login_required
@_library_scan_guard
def get_files_lib():
    """Return a bounded page without loading the account's messages."""
    try:
        limit = max(1, min(request.args.get('limit', 40, type=int) or 40, 40))
        offset = max(0, min(request.args.get('offset', 0, type=int) or 0, 10_000))
        sort_order = (request.args.get('sort') or 'newest').strip().lower()
        if sort_order not in {'newest', 'oldest', 'name_asc', 'name_desc'}:
            sort_order = 'newest'
        search = (request.args.get('q') or '').strip().casefold()
        favorites_only = str(request.args.get('favorites_only', '')).lower() in {'1', 'true', 'yes', 'on'}

        label_map = _get_user_file_label_map(current_user.id)
        favorite_paths = set()
        favorite_query = FileCache.query.with_entities(FileCache.rel_path).filter_by(
            user_id=current_user.id, provider='favorite'
        ).yield_per(500)
        for (rel_path,) in favorite_query:
            if rel_path:
                favorite_paths.add(rel_path)

        # Keep only the requested page window in memory while scandir streams
        # directory entries.  This bounds both ORM and Python allocations.
        page_window = offset + limit
        selected = []
        total = 0
        image_exts = {'png', 'jpg', 'jpeg', 'webp', 'gif', 'bmp', 'svg', 'heic'}
        upload_root = app.config['UPLOAD_FOLDER']
        user_dir = os.path.join(upload_root, str(current_user.id))
        if os.path.isdir(user_dir) and _path_is_within(upload_root, user_dir):
            with os.scandir(user_dir) as entries:
                for entry in entries:
                    try:
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        name = entry.name
                        if not name or name.startswith('.'):
                            continue
                        if name.endswith('.enc'):
                            base_name = name[:-4]
                            if not base_name or os.path.exists(os.path.join(user_dir, base_name)):
                                continue
                        else:
                            base_name = name
                        rel_path = f'{current_user.id}/{base_name}'
                        display_name = label_map.get(rel_path) or base_name
                        if search and search not in display_name.casefold():
                            continue
                        is_favorite = rel_path in favorite_paths
                        if favorites_only and not is_favorite:
                            continue
                        try:
                            timestamp = int(entry.stat(follow_symlinks=False).st_mtime)
                        except Exception:
                            timestamp = 0
                        ext = os.path.splitext(base_name)[1].lower().lstrip('.')
                        item = {
                            'filename': display_name,
                            'original_filename': base_name,
                            'filepath': rel_path,
                            'url': url_for('serve_file', filename=rel_path),
                            'thumbnail_url': url_for('serve_file_thumb', filename=rel_path) if ext in image_exts else None,
                            'type': 'image' if ext in image_exts else 'file',
                            'ext': ext,
                            'is_favorite': is_favorite,
                            'ts': timestamp,
                        }
                        total += 1
                        key, reverse = _library_sort_spec(sort_order, item)
                        heap_entry = _LibraryHeapEntry(key, item, reverse)
                        if len(selected) < page_window:
                            heapq.heappush(selected, heap_entry)
                        elif _library_item_is_better(key, selected[0].key, reverse):
                            heapq.heapreplace(selected, heap_entry)
                    except (OSError, ValueError):
                        continue

        selected.sort(key=lambda entry: entry.key, reverse=selected[0].reverse if selected else False)
        page_items = [entry.item for entry in selected[offset:offset + limit]]
        return jsonify({
            'files': page_items,
            'total': total,
            'offset': offset,
            'limit': limit,
            'has_more': total > offset + len(page_items),
        })
    except Exception as exc:
        log_force(f'get_files_lib failed: {exc}')
        return jsonify({'error': 'library_load_failed', 'files': [], 'total': 0, 'has_more': False}), 500


@app.route('/api/files/usage', methods=['GET'])
@login_required
def get_file_usage_chats():
    """List chats that reference one library file without loading message bodies."""
    try:
        rel_path = _normalize_upload_ref(request.args.get('filepath') or request.args.get('path'))
        if not rel_path:
            return jsonify({'error': 'invalid filepath'}), 400
        if not rel_path.startswith(f'{current_user.id}/'):
            return jsonify({'error': 'forbidden'}), 403
        info = _get_file_disk_info(rel_path)
        if not info or not info.get('exists'):
            return jsonify({'error': 'file not found'}), 404

        matched_thread_ids = []
        seen_thread_ids = set()
        # image_url is the attachment reference column and is not encrypted.
        # Select only the two small columns and stop after the bounded result
        # set; large message body columns are intentionally never selected.
        message_query = db.session.query(Message.thread_id, Message.image_url).join(
            Thread, Message.thread_id == Thread.id
        ).filter(
            Thread.user_id == current_user.id,
            Message.image_url.contains(rel_path),
        ).order_by(Message.id.desc()).yield_per(500)
        has_more = False
        for thread_id, raw_refs in message_query:
            if thread_id in seen_thread_ids:
                continue
            refs = _iter_message_attachment_refs(raw_refs)
            if not any(_normalize_upload_ref(ref) == rel_path for ref in refs):
                continue
            seen_thread_ids.add(thread_id)
            matched_thread_ids.append(thread_id)
            if len(matched_thread_ids) >= 101:
                break

        has_more = len(matched_thread_ids) > 100
        matched_thread_ids = matched_thread_ids[:100]
        threads = []
        if matched_thread_ids:
            thread_query = Thread.query.with_entities(
                Thread.id, Thread.public_id, Thread.title, Thread.updated_at
            ).filter(
                Thread.user_id == current_user.id,
                Thread.id.in_(matched_thread_ids),
            ).order_by(Thread.updated_at.desc(), Thread.id.desc())
            for thread_id, public_id, title, updated_at in thread_query:
                threads.append({
                    'id': public_id or thread_id,
                    'title': title or '新しいチャット',
                    'updated_at': updated_at.isoformat() if updated_at else None,
                })
        project_usages = []
        try:
            proj_rows = (
                db.session.query(Project.uuid, Project.name)
                .join(ProjectFile, ProjectFile.project_id == Project.id)
                .filter(
                    Project.user_id == current_user.id,
                    ProjectFile.user_id == current_user.id,
                    ProjectFile.rel_path == rel_path,
                )
                .order_by(Project.updated_at.desc(), Project.id.desc())
                .limit(50)
                .all()
            )
            project_usages = [{'uuid': u, 'name': n} for u, n in proj_rows]
        except Exception:
            project_usages = []
        return jsonify({
            'filepath': rel_path,
            'chats': threads,
            'projects': project_usages,
            'has_more': has_more,
        })
    except Exception as exc:
        log_force(f'get_file_usage_chats failed: {exc}')
        return jsonify({'error': 'file_usage_lookup_failed'}), 500


@app.route('/api/files/favorite', methods=['POST'])
@login_required
def toggle_file_favorite():
    data = request.get_json(silent=True) or {}
    rel_path = _normalize_upload_ref(data.get('filepath') or data.get('path'))
    if not rel_path:
        return jsonify({'error': 'invalid filepath'}), 400
    if rel_path.startswith('..') or os.path.isabs(rel_path) or not rel_path.startswith(f'{current_user.id}/'):
        return jsonify({'error': 'forbidden'}), 403
    info = _get_file_disk_info(rel_path)
    if not info or not info.get('exists'):
        return jsonify({'error': 'file not found'}), 404
    try:
        favorite = FileCache.query.filter_by(
            user_id=current_user.id, rel_path=rel_path, provider='favorite'
        ).order_by(FileCache.id.desc()).first()
        if favorite:
            db.session.delete(favorite)
            is_favorite = False
        else:
            _upsert_file_cache(
                current_user.id,
                rel_path,
                'favorite',
                state='ready',
                last_error=None,
            )
            is_favorite = True
        safe_db_commit()
        return jsonify({'status': 'ok', 'filepath': rel_path, 'is_favorite': is_favorite})
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'favorite update failed'}), 500


@app.route('/api/files/delete', methods=['POST'])
@login_required
def delete_files_batch():
    for f in request.json.get('filenames', []):
        norm = _normalize_upload_ref(f)
        if not norm:
            continue
        if norm.startswith("..") or os.path.isabs(norm): continue
        if norm.startswith(f"{current_user.id}/"):
            fp = os.path.join(app.config['UPLOAD_FOLDER'], norm)
            if not _path_is_within(app.config['UPLOAD_FOLDER'], fp): continue
            secure_delete(fp)
            secure_delete(fp + '.enc')
            _delete_file_cache_for_path(current_user.id, norm)
            ProjectFile.query.filter_by(user_id=current_user.id, rel_path=norm).delete(synchronize_session=False)
    safe_db_commit()
    return jsonify({'status': 'ok'})

@app.route('/api/files/rename', methods=['POST'])
@login_required
def rename_library_file():
    data = request.json or {}
    rel_path = _normalize_upload_ref(data.get('filepath') or data.get('path'))
    if not rel_path:
        return jsonify({'error': 'invalid filepath'}), 400
    if rel_path.startswith("..") or os.path.isabs(rel_path) or not rel_path.startswith(f"{current_user.id}/"):
        return jsonify({'error': 'forbidden'}), 403
    info = _get_file_disk_info(rel_path)
    if not info or not info.get("exists"):
        return jsonify({'error': 'file not found'}), 404
    base_name = os.path.basename(rel_path)
    display_name = _normalize_display_name_for_path(rel_path, data.get('filename') or data.get('name'))
    if not display_name:
        return jsonify({'error': 'invalid filename'}), 400
    try:
        if display_name == base_name:
            FileCache.query.filter_by(user_id=current_user.id, rel_path=rel_path, provider="label").delete()
        else:
            _upsert_file_cache(
                current_user.id,
                rel_path,
                "label",
                file_uri=display_name,
                state="ready",
                last_error=None
            )
        safe_db_commit()
        return jsonify({'status': 'ok', 'filepath': rel_path, 'filename': display_name, 'original_filename': base_name})
    except Exception:
        return jsonify({'error': 'rename failed'}), 500
