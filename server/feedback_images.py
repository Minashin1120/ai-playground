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
_FEEDBACK_ADMIN_FILE_MAX_BYTES = 20 * 1024 * 1024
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
    max_bytes = _FEEDBACK_ADMIN_FILE_MAX_BYTES if allow_any_file else _FEEDBACK_IMAGE_MAX_BYTES
    accepted = []
    non_image_count = 0
    for upload in uploads:
        data = upload.stream.read(max_bytes + 1)
        if len(data) > max_bytes:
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
