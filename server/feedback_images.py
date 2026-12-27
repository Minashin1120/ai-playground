# --- Images attached to a feedback or to a reply ---
# The client sends the feedback first (``POST /api/feedback``), then its images to
# ``POST /api/feedback/<id>/images`` (the same two steps as the device files of a chat copy). They are kept
# in ``feedback/<public_id>/images/`` next to ``feedback.json``; deleting the feedback removes the directory.
# A reply's images follow the reply the same way (``POST /api/feedback/<id>/replies/<reply id>/images``)
# and are kept in ``feedback/<public_id>/images/reply-<reply id>/``.
# The type is decided from the file header, never from the name or the declared type, and nothing is decoded.
_FEEDBACK_IMAGES_DIR = 'images'
_FEEDBACK_IMAGES_MAX_COUNT = 4
_FEEDBACK_IMAGE_MAX_BYTES = 5 * 1024 * 1024
_FEEDBACK_CHUNK_SIZE_BYTES = 10 * 1024 * 1024
_FEEDBACK_CHUNK_ID_RE = re.compile(r'fbu_[0-9]+_[0-9a-f]{16}')
_FEEDBACK_IMAGES_WINDOW = 3600
_FEEDBACK_IMAGE_NAME_RE = re.compile(r'\d{2}\.(?:png|jpg|webp|gif)')
_FEEDBACK_FILE_NAME_RE = re.compile(r'\d{2}\.[a-z0-9]{1,16}')
_FEEDBACK_IMAGE_MIMES = {
    'png': 'image/png',
    'jpg': 'image/jpeg',
    'webp': 'image/webp',
    'gif': 'image/gif',
}


def _feedback_safe_extension(filename):
    """Extracts a sanitized lowercase alphanumeric extension (or 'bin' when absent/unsafe)."""
    base = os.path.basename(str(filename or '')).strip()
    if '.' not in base:
        return 'bin'
    ext = base.rsplit('.', 1)[-1].lower()
    ext = re.sub(r'[^a-z0-9]', '', ext)[:16]
    if not ext or ext in _FEEDBACK_IMAGE_MIMES or ext == 'jpeg':
        return 'bin'
    return ext


def _serve_feedback_image(directory, name):
    """Serves a single validated feedback/reply attachment with safe headers."""
    name = str(name or '')
    if not _FEEDBACK_FILE_NAME_RE.fullmatch(name):
        return jsonify({'error': 'not_found'}), 404
    path = os.path.join(directory, name)
    if not os.path.isfile(path):
        return jsonify({'error': 'not_found'}), 404
    ext = name.rsplit('.', 1)[-1].lower()
    is_inline_image = False
    if ext in _FEEDBACK_IMAGE_MIMES:
        try:
            with open(path, 'rb') as handle:
                head = handle.read(16)
            is_inline_image = _feedback_image_kind(head) == ext
        except OSError:
            return jsonify({'error': 'not_found'}), 404
    if is_inline_image:
        mime = _FEEDBACK_IMAGE_MIMES[ext]
        resp = send_file(path, mimetype=mime, max_age=0)
    else:
        resp = send_file(path, mimetype='application/octet-stream', as_attachment=True, download_name=name, max_age=0)
    resp.headers['X-Content-Type-Options'] = 'nosniff'
    resp.headers['Cache-Control'] = 'private, no-store'
    return resp


def _feedback_image_kind(head):
    if head.startswith(b'\x89PNG\r\n\x1a\n'):
        return 'png'
    if head.startswith(b'\xff\xd8\xff'):
        return 'jpg'
    if head[:4] == b'RIFF' and head[8:12] == b'WEBP':
        return 'webp'
    if head[:6] in (b'GIF87a', b'GIF89a'):
        return 'gif'
    return None


def _feedback_images_path(public_id):
    return os.path.join(_feedback_dir(public_id), _FEEDBACK_IMAGES_DIR)


def _feedback_reply_images_path(public_id, reply_id):
    return os.path.join(_feedback_images_path(public_id), f'reply-{int(reply_id)}')


def _feedback_image_names_in(directory):
    try:
        return sorted(name for name in os.listdir(directory) if _FEEDBACK_FILE_NAME_RE.fullmatch(name))
    except OSError:
        return []


def _feedback_image_names(public_id):
    return _feedback_image_names_in(_feedback_images_path(public_id))


def _save_feedback_images(directory, allow_any_file=False):
    """Saves the request's ``images`` into ``directory`` (four at most there); returns (response, status)."""
    uploads = [u for u in request.files.getlist('images') if u and u.filename is not None]
    if not uploads:
        return {'error': 'images_required'}, 400
    existing = _feedback_image_names_in(directory)
    if len(existing) + len(uploads) > _FEEDBACK_IMAGES_MAX_COUNT:
        return {'error': 'too_many_images'}, 400
    accepted = []
    non_image_count = 0
    for upload in uploads:
        if allow_any_file:
            data = upload.stream.read()
        else:
            data = upload.stream.read(_FEEDBACK_IMAGE_MAX_BYTES + 1)
            if len(data) > _FEEDBACK_IMAGE_MAX_BYTES:
                return {'error': 'image_too_large'}, 413
        kind = _feedback_image_kind(data[:16])
        if kind is None:
            if not allow_any_file:
                return {'error': 'unsupported_image'}, 415
            kind = _feedback_safe_extension(upload.filename)
            non_image_count += 1
        accepted.append((kind, data))
    os.makedirs(os.path.dirname(directory), mode=0o700, exist_ok=True)
    os.makedirs(directory, mode=0o700, exist_ok=True)
    number = max([int(name[:2]) for name in existing] + [0])
    for kind, data in accepted:
        number += 1
        fd = os.open(os.path.join(directory, f'{number:02d}.{kind}'), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'wb') as handle:
            handle.write(data)
    if non_image_count:
        log_force(f"FEEDBACK-ADMIN-FILES: saved={len(accepted)} non_image={non_image_count}")
    return {'saved': len(accepted), 'images': len(_feedback_image_names_in(directory))}, 200


@app.route('/api/feedback/<fid>/images', methods=['POST'])
@login_required
def feedback_images(fid):
    """Images (or any files for administrators) added to the user's own feedback ``fid`` right after it was sent."""
    fb = _feedback_by_ref(fid)
    if not fb or fb.user_id != current_user.id or not fb.public_id:
        return jsonify({'error': 'not_found'}), 404
    if not os.path.isdir(_feedback_dir(fb.public_id)):
        return jsonify({'error': 'not_found'}), 404
    if fb.created_at and (datetime.utcnow() - fb.created_at).total_seconds() > _FEEDBACK_IMAGES_WINDOW:
        return jsonify({'error': 'expired'}), 409
    if not rate_limit(f"rl:feedback_images:user:{current_user.id}", 20, 3600):
        return jsonify({'error': 'rate_limit'}), 429
    directory = _feedback_images_path(fb.public_id)
    is_admin = bool(getattr(current_user, 'is_admin', False))
    result, status = _save_feedback_images(directory, allow_any_file=is_admin)
    if status != 200:
        return jsonify(result), status
    try:
        _write_feedback_info(fb, images=[
            {'file': name, 'bytes': os.path.getsize(os.path.join(directory, name))} for name in _feedback_image_names(fb.public_id)])
    except Exception as e:
        log_force(f"FEEDBACK-INFO-ERROR: feedback={fb.public_id} err={e}")
    return jsonify(result)


@app.route('/api/feedback/<fid>/replies/<int:reply_id>/images', methods=['POST'])
@login_required
def feedback_reply_images(fid, reply_id):
    """Images (or any files for administrators) added to the user's own reply ``reply_id`` right after it was sent."""
    fb = _feedback_by_ref(fid)
    reply = db.session.get(FeedbackReply, reply_id)
    if not fb or not fb.public_id or not reply or reply.feedback_id != fb.id or reply.user_id != current_user.id:
        return jsonify({'error': 'not_found'}), 404
    if not os.path.isdir(_feedback_dir(fb.public_id)):
        return jsonify({'error': 'not_found'}), 404
    if reply.created_at and (datetime.utcnow() - reply.created_at).total_seconds() > _FEEDBACK_IMAGES_WINDOW:
        return jsonify({'error': 'expired'}), 409
    if not rate_limit(f"rl:feedback_images:user:{current_user.id}", 20, 3600):
        return jsonify({'error': 'rate_limit'}), 429
    is_admin = bool(getattr(current_user, 'is_admin', False))
    result, status = _save_feedback_images(_feedback_reply_images_path(fb.public_id, reply.id), allow_any_file=is_admin)
    if status != 200:
        return jsonify(result), status
    try:
        _write_feedback_info(fb)
    except Exception as e:
        log_force(f"FEEDBACK-INFO-ERROR: feedback={fb.public_id} err={e}")
    return jsonify(result)


@app.route('/api/feedback/<fid>/images/<name>', methods=['GET'])
@login_required
def feedback_image_get(fid, name):
    """Downloads an image attached to feedback ``fid`` (sender or administrator only)."""
    fb = _feedback_by_ref(fid)
    is_admin = bool(getattr(current_user, 'is_admin', False))
    if not fb or not fb.public_id or (fb.user_id != current_user.id and not is_admin):
        return jsonify({'error': 'not_found'}), 404
    return _serve_feedback_image(_feedback_images_path(fb.public_id), name)


@app.route('/api/feedback/<fid>/replies/<int:reply_id>/images/<name>', methods=['GET'])
@login_required
def feedback_reply_image_get(fid, reply_id, name):
    """Downloads an image attached to reply ``reply_id`` of feedback ``fid`` (sender or administrator only)."""
    fb = _feedback_by_ref(fid)
    reply = db.session.get(FeedbackReply, reply_id)
    is_admin = bool(getattr(current_user, 'is_admin', False))
    if not fb or not fb.public_id or not reply or reply.feedback_id != fb.id or (fb.user_id != current_user.id and not is_admin):
        return jsonify({'error': 'not_found'}), 404
    return _serve_feedback_image(_feedback_reply_images_path(fb.public_id, reply.id), name)


def _feedback_chunk_target(fid, reply_id):
    """Validates admin ownership and resolves (fb, reply, directory) for chunked feedback uploads."""
    if not bool(getattr(current_user, 'is_admin', False)):
        return None, None, None, (jsonify({'error': 'forbidden'}), 403)
    fb = _feedback_by_ref(fid)
    if not fb or fb.user_id != current_user.id or not fb.public_id:
        return None, None, None, (jsonify({'error': 'not_found'}), 404)
    if not os.path.isdir(_feedback_dir(fb.public_id)):
        return None, None, None, (jsonify({'error': 'not_found'}), 404)
    reply = None
    if reply_id is not None:
        try:
            rid = int(reply_id)
        except (TypeError, ValueError):
            return None, None, None, (jsonify({'error': 'invalid_reply_id'}), 400)
        reply = db.session.get(FeedbackReply, rid)
        if not reply or reply.feedback_id != fb.id or reply.user_id != current_user.id:
            return None, None, None, (jsonify({'error': 'not_found'}), 404)
        if reply.created_at and (datetime.utcnow() - reply.created_at).total_seconds() > _FEEDBACK_IMAGES_WINDOW:
            return None, None, None, (jsonify({'error': 'expired'}), 409)
        directory = _feedback_reply_images_path(fb.public_id, reply.id)
    else:
        if fb.created_at and (datetime.utcnow() - fb.created_at).total_seconds() > _FEEDBACK_IMAGES_WINDOW:
            return None, None, None, (jsonify({'error': 'expired'}), 409)
        directory = _feedback_images_path(fb.public_id)
    return fb, reply, directory, None


def _feedback_chunk_dir(directory, upload_id):
    if not _FEEDBACK_CHUNK_ID_RE.fullmatch(str(upload_id or '')):
        return None
    return os.path.join(directory, f'.upload_{upload_id}')


@app.route('/api/feedback/<fid>/images/chunk/init', methods=['POST'])
@login_required
def feedback_images_chunk_init(fid):
    """Starts a chunked attachment upload for an administrator's feedback or reply (no size cap)."""
    data = request.get_json(silent=True) or {}
    reply_id = data.get('reply_id')
    if reply_id in ('', None):
        reply_id = None
    fb, reply, directory, err = _feedback_chunk_target(fid, reply_id)
    if err:
        return err
    if not rate_limit(f"rl:feedback_images_chunk_init:user:{current_user.id}", 40, 3600):
        return jsonify({'error': 'rate_limit'}), 429
    try:
        total_size = int(data.get('size'))
    except (TypeError, ValueError):
        return jsonify({'error': 'invalid_size'}), 400
    if total_size < 0:
        return jsonify({'error': 'invalid_size'}), 400
    existing = _feedback_image_names_in(directory)
    if len(existing) + 1 > _FEEDBACK_IMAGES_MAX_COUNT:
        return jsonify({'error': 'too_many_images'}), 400
    filename = os.path.basename(str(data.get('filename') or 'file'))[:200]
    upload_id = f"fbu_{int(time.time())}_{os.urandom(8).hex()}"
    upload_dir = _feedback_chunk_dir(directory, upload_id)
    os.makedirs(os.path.dirname(directory), mode=0o700, exist_ok=True)
    os.makedirs(directory, mode=0o700, exist_ok=True)
    os.makedirs(upload_dir, mode=0o700, exist_ok=False)
    total_chunks = (total_size + _FEEDBACK_CHUNK_SIZE_BYTES - 1) // _FEEDBACK_CHUNK_SIZE_BYTES if total_size > 0 else 0
    meta = {
        'filename': filename,
        'size': total_size,
        'chunk_size': _FEEDBACK_CHUNK_SIZE_BYTES,
        'total_chunks': total_chunks,
        'received': 0,
        'received_chunks': [],
        'reply_id': reply.id if reply else None,
        'created': int(time.time()),
        'state': 'receiving',
    }
    fd = os.open(os.path.join(upload_dir, 'meta.json'), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as handle:
        json.dump(meta, handle)
    return jsonify({'upload_id': upload_id, 'chunk_size': _FEEDBACK_CHUNK_SIZE_BYTES, 'total_chunks': total_chunks})


@app.route('/api/feedback/<fid>/images/chunk', methods=['POST'])
@login_required
def feedback_images_chunk(fid):
    """Receives one CDN-safe chunk for an administrator's feedback/reply attachment."""
    upload_id = (request.form.get('upload_id') or '').strip()
    reply_id_raw = (request.form.get('reply_id') or '').strip()
    reply_id = reply_id_raw if reply_id_raw else None
    fb, reply, directory, err = _feedback_chunk_target(fid, reply_id)
    if err:
        return err
    if not rate_limit(f"rl:feedback_images_chunk:user:{current_user.id}", 600, 60):
        return jsonify({'error': 'rate_limit'}), 429
    upload_dir = _feedback_chunk_dir(directory, upload_id)
    meta_path = os.path.join(upload_dir, 'meta.json') if upload_dir else None
    chunk_file = request.files.get('chunk')
    try:
        index = int(request.form.get('index'))
    except (TypeError, ValueError):
        index = -1
    if not upload_dir or not os.path.isfile(meta_path) or not chunk_file or index < 0:
        return jsonify({'error': 'invalid_chunk'}), 400
    with _chunk_upload_lock(upload_dir):
        meta = _load_chunk_meta(meta_path)
        if not meta or meta.get('state') != 'receiving':
            return jsonify({'error': 'upload_not_found'}), 404
        total_size = int(meta.get('size') or 0)
        total_chunks = int(meta.get('total_chunks') or 0)
        chunk_size = int(meta.get('chunk_size') or _FEEDBACK_CHUNK_SIZE_BYTES)
        if index >= total_chunks:
            return jsonify({'error': 'invalid_chunk_index'}), 409
        expected = min(chunk_size, total_size - (index * chunk_size))
        part_path = os.path.join(upload_dir, f'chunk_{index:08d}.part')
        received_chunks = {int(v) for v in (meta.get('received_chunks') or [])}
        if index in received_chunks and os.path.isfile(part_path) and os.path.getsize(part_path) == expected:
            return jsonify({'received': int(meta.get('received') or 0), 'total': total_size, 'index': index, 'duplicate': True})
        payload = chunk_file.stream.read(chunk_size + 1)
        if len(payload) != expected:
            return jsonify({'error': 'invalid_chunk_size'}), 400
        fd = os.open(part_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'wb') as handle:
            handle.write(payload)
        if index not in received_chunks:
            received_chunks.add(index)
            meta['received'] = int(meta.get('received') or 0) + len(payload)
        meta['received_chunks'] = sorted(received_chunks)
        meta['updated'] = int(time.time())
        _save_chunk_meta(meta_path, meta)
    return jsonify({'received': meta['received'], 'total': total_size, 'index': index})


@app.route('/api/feedback/<fid>/images/chunk/complete', methods=['POST'])
@login_required
def feedback_images_chunk_complete(fid):
    """Assembles an administrator's chunked attachment without loading the full file into memory."""
    data = request.get_json(silent=True) or {}
    upload_id = str(data.get('upload_id') or '').strip()
    reply_id = data.get('reply_id')
    if reply_id in ('', None):
        reply_id = None
    fb, reply, directory, err = _feedback_chunk_target(fid, reply_id)
    if err:
        return err
    upload_dir = _feedback_chunk_dir(directory, upload_id)
    meta_path = os.path.join(upload_dir, 'meta.json') if upload_dir else None
    if not upload_dir or not os.path.isfile(meta_path):
        return jsonify({'error': 'upload_not_found'}), 404
    try:
        with _chunk_upload_lock(upload_dir):
            meta = _load_chunk_meta(meta_path)
            if not meta or meta.get('state') != 'receiving':
                return jsonify({'error': 'upload_not_found'}), 404
            total_size = int(meta.get('size') or 0)
            total_chunks = int(meta.get('total_chunks') or 0)
            chunk_size = int(meta.get('chunk_size') or _FEEDBACK_CHUNK_SIZE_BYTES)
            received_chunks = {int(v) for v in (meta.get('received_chunks') or [])}
            if len(received_chunks) != total_chunks:
                return jsonify({'error': 'incomplete_upload'}), 409
            existing = _feedback_image_names_in(directory)
            if len(existing) + 1 > _FEEDBACK_IMAGES_MAX_COUNT:
                shutil.rmtree(upload_dir, ignore_errors=True)
                return jsonify({'error': 'too_many_images'}), 400
            head = b''
            if total_chunks > 0:
                first_part = os.path.join(upload_dir, 'chunk_00000000.part')
                if not os.path.isfile(first_part):
                    return jsonify({'error': 'incomplete_upload'}), 409
                with open(first_part, 'rb') as first_handle:
                    head = first_handle.read(16)
            kind = _feedback_image_kind(head)
            is_non_image = kind is None
            if kind is None:
                kind = _feedback_safe_extension(meta.get('filename'))
            number = max([int(name[:2]) for name in existing] + [0]) + 1
            dest_name = f'{number:02d}.{kind}'
            dest_path = os.path.join(directory, dest_name)
            temp_path = dest_path + '.tmp'
            written = 0
            fd = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                with os.fdopen(fd, 'wb') as out_handle:
                    for index in range(total_chunks):
                        part_path = os.path.join(upload_dir, f'chunk_{index:08d}.part')
                        expected = min(chunk_size, total_size - (index * chunk_size))
                        if not os.path.isfile(part_path) or os.path.getsize(part_path) != expected:
                            raise ValueError('missing_chunk')
                        with open(part_path, 'rb') as part_handle:
                            shutil.copyfileobj(part_handle, out_handle, length=1024 * 1024)
                        written += expected
                if written != total_size:
                    raise ValueError('size_mismatch')
                os.replace(temp_path, dest_path)
            except Exception:
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
                return jsonify({'error': 'incomplete_upload'}), 409
            meta['state'] = 'completed'
            _save_chunk_meta(meta_path, meta)
        shutil.rmtree(upload_dir, ignore_errors=True)
        if is_non_image:
            log_force(f"FEEDBACK-ADMIN-FILES: saved=1 non_image=1 chunked=1 bytes={total_size}")
        try:
            if reply is None:
                _write_feedback_info(fb, images=[
                    {'file': name, 'bytes': os.path.getsize(os.path.join(directory, name))}
                    for name in _feedback_image_names(fb.public_id)])
            else:
                _write_feedback_info(fb)
        except Exception as e:
            log_force(f"FEEDBACK-INFO-ERROR: feedback={fb.public_id} err={e}")
        return jsonify({'saved': 1, 'images': len(_feedback_image_names_in(directory)), 'file': dest_name})
    except OSError as e:
        log_force(f"FEEDBACK-CHUNK-COMPLETE-ERROR: feedback={fb.public_id} err={e}")
        return jsonify({'error': 'save_failed'}), 500
