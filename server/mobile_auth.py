"""Native client authentication. Loaded before all request hooks; no startup I/O."""

MOBILE_TOKEN_PREFIX = 'aip_android_'
MOBILE_TOKEN_TTL = 30 * 24 * 60 * 60
MOBILE_GRANT_TTL = 600
MOBILE_POLL_INTERVAL = 5
MOBILE_ENDPOINT_METHODS = {
    'mobile_me': {'GET'}, 'mobile_revoke': {'POST'}, 'mobile_preferences': {'GET', 'PUT'},
    'prompt_presets_api': {'GET', 'PUT'},
    # Native sign-in is deliberately separate from the legacy browser pairing
    # endpoints.  The latter remains available as a deprecated fallback.
    'mobile_setup': {'GET', 'PUT'},
    # Passkey / TOTP management for the signed-in native client.
    'mobile_security': {'GET'},
    'mobile_security_totp_setup': {'POST'}, 'mobile_security_totp_enable': {'POST'},
    'mobile_security_totp_disable': {'POST'},
    'mobile_security_passkey_options': {'POST'}, 'mobile_security_passkey_verify': {'POST'},
    'mobile_security_passkey_remove': {'POST'}, 'mobile_security_preferences': {'POST'},
    # Chat Turnstile gate for a signed-in app: browser check, then a ticket redeemed here.
    'mobile_security_turnstile': {'POST'}, 'mobile_security_turnstile_complete': {'POST'},
    # Web bot detection reports: rapid-send lock and suspicious-tap telemetry.
    'bot_lock': {'POST'}, 'bot_telemetry': {'POST'},
    # In-app account ZIP import during first-run setup reuses the tested Web
    # chunked-upload routes with the native bearer token.
    'start_account_import_upload': {'POST'}, 'account_import_upload_chunk': {'POST'},
    'complete_account_import_upload': {'POST'}, 'cancel_account_import_upload': {'DELETE'},
    'import_account_data': {'POST'},
    'handle_threads': {'GET', 'POST'}, 'handle_thread_item': {'GET', 'DELETE'},
    # Settings > 費用: account-wide estimated cost for one period (owner-only aggregation).
    'handle_usage_costs': {'GET'},
    'update_thread_settings': {'GET', 'PUT'}, 'update_title': {'PUT'},
    'toggle_bookmark': {'POST'}, 'branch_thread': {'POST'},
    # Message delete from the bubble controls (owner-checked in the route, like Web).
    'delete_message': {'DELETE'},
    # Chat-screen lock icon: an admin decrypts/re-encrypts their own thread (re-auth below).
    'admin_toggle_thread_encryption': {'POST'},
    'chat_stream': {'POST'}, 'chat_stream_resume': {'POST'}, 'stop_chat': {'POST'},
    'save_local_model_turn': {'POST'},
    'temporary_chat_heartbeat': {'POST'}, 'estimate_prompt_tokens_api': {'POST'},
    'generate_title_api': {'POST'},
    'math_steps_progress': {'POST'}, 'math_steps_simplify': {'POST'},
    'math_steps_repair_diagram': {'POST'},
    'upload': {'POST'}, 'upload_init': {'POST'}, 'upload_chunk': {'POST'},
    'upload_complete': {'POST'}, 'serve_file': {'GET', 'HEAD'},
    'serve_file_thumb': {'GET', 'HEAD'}, 'get_storage_usage': {'GET'},
    'get_files_lib': {'GET'},
    'toggle_file_favorite': {'POST'}, 'delete_files_batch': {'POST'},
    'rename_library_file': {'POST'}, 'get_file_usage_chats': {'GET'},
    # Recorded mic input (STT API / current LLM) and the `/settings` AI command, as on Web.
    'transcribe': {'POST'}, 'apply_ai_settings_prompt': {'POST'},
    # One-shot speech-to-speech for transcription models (the dock records, then sends the clip).
    'speech_to_speech': {'POST'},
    'handle_skills': {'GET', 'POST'}, 'handle_skill_item': {'GET', 'PUT', 'DELETE'},
    'handle_gems': {'GET', 'POST'}, 'handle_gem_item': {'GET', 'PUT', 'DELETE'},
    'handle_projects': {'GET', 'POST'}, 'handle_project_item': {'GET', 'PUT', 'DELETE'},
    'handle_project_threads': {'GET'},
    'handle_project_files': {'GET', 'POST'}, 'handle_project_file_item': {'PUT', 'DELETE'},
    'read_project_file_api': {'POST'},
    'export_thread_pdf': {'GET'},
    'gemini_batch_status_api': {'GET'}, 'list_batch_jobs_api': {'GET'},
    'cancel_batch_job_api': {'POST'}, 'delete_batch_job_api': {'DELETE'},
    'mcp_service.chat_decision': {'POST'},
    'mcp_service.list_servers': {'GET'}, 'mcp_service.update_server': {'PUT'},
    # Unauthenticated custom servers only; Bearer/OAuth secrets stay on Web (ANDROID_ONLY.md).
    'mcp_service.add_custom_server': {'POST'}, 'mcp_service.delete_server': {'DELETE'},
    'mcp_service.test_server': {'POST'}, 'mcp_service.list_server_tools': {'GET'},
    'feedback': {'GET', 'POST'},
    # The sender deletes their own feedback and its files; administrators manage all feedback
    # (status, reply, delete) as on Web. Both are checked in the routes.
    'feedback_delete': {'DELETE'}, 'feedback_update': {'POST'},
    # Replies by the sender (their own feedback) or an administrator, checked in the route.
    'feedback_reply': {'POST'},
    # Attachments kept only on the device, added to the feedback's chat copy (feedback_chat_copy.py).
    'feedback_chat_file': {'POST'},
    # Images attached to the user's own feedback (feedback_images.py).
    'feedback_images': {'POST'},
    'feedback_image_get': {'GET'},
    # Chunked admin attachments for feedback or reply (feedback_images.py).
    'feedback_images_chunk_init': {'POST'},
    'feedback_images_chunk': {'POST'},
    'feedback_images_chunk_complete': {'POST'},
    # Images attached to the user's own reply (feedback_images.py).
    'feedback_reply_images': {'POST'},
    'feedback_reply_image_get': {'GET'},
    # Native clients use the same authenticated provider sessions as Web for
    # realtime audio/music. These endpoints never return provider API keys.
    # Settings modal parity (routes_mobile_account.py): account, sessions, 2FA and
    # data transfer. Sensitive ones also require a recent re-authentication.
    'mobile_reauth_options': {'POST'}, 'mobile_reauth': {'POST'},
    'mobile_account_credentials': {'POST'}, 'mobile_account_delete': {'POST'},
    'mobile_easy_login': {'POST'},
    'mobile_sessions': {'GET'}, 'mobile_sessions_revoke': {'POST'},
    'mobile_sessions_revoke_others': {'POST'}, 'mobile_sessions_revoke_all': {'POST'},
    'mobile_security_disable_2fa': {'POST'}, 'mobile_security_e2ee': {'POST'},
    # BAN screen details and the appeal form (routes_mobile_account.py), open during a BAN.
    'mobile_ban_status': {'GET'}, 'mobile_ban_appeal': {'POST'},
    'encryption_scan': {'GET'},
    'unlink_google': {'POST'}, 'unlink_minashin': {'POST'}, 'mobile_account_link_start': {'POST'},
    # Serverless mode (routes_mobile_sync.py): chat sync and the user's own API keys.
    'mobile_sync_changes': {'GET'}, 'mobile_sync_push': {'POST'}, 'mobile_secrets_export': {'POST'},
    # Administrators' serverless-mode diagnostics (no chat text or files).
    'mobile_diagnostics': {'POST'},
    'export_account_data': {'POST'}, 'get_latest_account_export': {'GET'},
    'download_account_export': {'GET'}, 'get_account_transfer_status': {'GET'},
    'cancel_account_transfer': {'POST'},
    'account_dedupe_preview': {'POST'}, 'account_dedupe_execute': {'POST'},
    'realtime_start': {'POST'}, 'realtime_stream': {'GET'}, 'realtime_audio': {'POST'},
    'realtime_text': {'POST'}, 'realtime_mute': {'POST'},
    'realtime_commit': {'POST'}, 'realtime_cancel': {'POST'}, 'realtime_save': {'POST'},
    'gemini_session': {'POST'}, 'save_sts_direct': {'POST'},
    'gemini_music_start': {'POST'}, 'gemini_music_stream': {'GET'},
    'gemini_music_command': {'POST'}, 'gemini_music_cancel': {'POST'}, 'gemini_music_save': {'POST'},
}
MOBILE_PUBLIC_ENDPOINTS = {
    'mobile_device', 'mobile_token',
    'mobile_auth_signup', 'mobile_auth_login', 'mobile_auth_google', 'mobile_auth_totp', 'mobile_auth_exchange',
    'mobile_auth_passkey_options', 'mobile_auth_passkey_verify',
    'mobile_auth_2fa_webauthn_options', 'mobile_auth_2fa_webauthn_verify',
}
MOBILE_SETUP_ENDPOINTS = {
    'mobile_setup', 'mobile_security', 'mobile_security_totp_setup', 'mobile_security_totp_enable',
    'mobile_security_totp_disable', 'mobile_security_passkey_options', 'mobile_security_passkey_verify',
    'mobile_security_passkey_remove', 'mobile_security_preferences',
    'start_account_import_upload', 'account_import_upload_chunk', 'complete_account_import_upload',
    'cancel_account_import_upload', 'import_account_data',
}
# Endpoints limited to first-run setup (none: the settings Data tab imports too).
MOBILE_FIRST_RUN_ONLY_ENDPOINTS = set()
# After setup, these need a re-authentication within MOBILE_REAUTH_TTL on this
# device (password, TOTP or passkey; see routes_mobile_account.py). Archives
# contain decrypted provider keys, so creating/downloading/importing them is
# covered too.
MOBILE_REAUTH_TTL = 600
MOBILE_REAUTH_ENDPOINTS = {
    'mobile_account_delete', 'mobile_easy_login', 'mobile_sessions_revoke_all',
    'mobile_security_disable_2fa', 'export_account_data', 'download_account_export',
    'start_account_import_upload', 'import_account_data', 'unlink_google', 'unlink_minashin',
    'mobile_account_link_start', 'admin_toggle_thread_encryption', 'mobile_secrets_export',
}


def _mobile_reauth_key(session_row):
    return 'mobile:reauth:' + _mobile_digest(session_row.session_id)


def _mobile_recently_reauthenticated():
    row = getattr(g, 'mobile_session', None)
    if row is None:
        return False
    try:
        return bool(redis_conn.get(_mobile_reauth_key(row)))
    except Exception:
        return False


def _mobile_digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def _mobile_enabled():
    return app.config.get('MOBILE_API_ENABLED', os.getenv('MOBILE_API_ENABLED', '1')) not in (False, '0', 'false', 'off')


def _mobile_error(code, status=400, retry_after=MOBILE_POLL_INTERVAL):
    response = jsonify({'error': code})
    response.status_code = status
    if status == 401:
        response.headers['WWW-Authenticate'] = 'Bearer realm="android"'
    if status == 429 or code == 'slow_down':
        response.headers['Retry-After'] = str(retry_after)
    return response


def _mobile_session_expires_at(row):
    anchor = row.last_seen_at or row.created_at
    if row.created_at and anchor and anchor < row.created_at:
        anchor = row.created_at
    if not anchor:
        return None
    return anchor + timedelta(seconds=MOBILE_TOKEN_TTL)


@login_manager.request_loader
def _load_mobile_user(req):
    # The early guard enforces a cookie-free, explicitly scoped HTTPS request.
    if not getattr(g, 'mobile_bearer_request', False):
        return None
    token = req.headers.get('Authorization', '')[7:]
    sid = 'android:' + _mobile_digest(token)
    row = UserSession.query.filter_by(session_id=sid, is_revoked=False).first()
    expires_at = _mobile_session_expires_at(row) if row else None
    if not row or not expires_at or expires_at <= datetime.utcnow():
        return None
    user = db.session.get(User, row.user_id)
    if user is not None:
        g.mobile_session = row
    return user


@app.before_request
def mobile_request_guard():
    # Timing only: persist nothing until the authenticated account's log consent is checked.
    # This is the first application hook, for both native and browser requests.
    g.request_started_monotonic = time.monotonic()
    endpoint = request.endpoint
    header = request.headers.get('Authorization', '')
    is_mobile_path = request.path.startswith('/api/mobile/') or endpoint == 'mobile_connect'
    is_bearer = header.lower().startswith('bearer ') and (
        header[7:].startswith(MOBILE_TOKEN_PREFIX) or endpoint in MOBILE_ENDPOINT_METHODS or is_mobile_path
    )
    if not is_mobile_path and not is_bearer:
        return
    g.mobile_request = True
    if not _mobile_enabled():
        return _mobile_error('mobile_api_disabled', 503)
    if not _is_secure_request():
        return _mobile_error('https_required', 400)
    if endpoint in MOBILE_PUBLIC_ENDPOINTS or is_bearer:
        # Neither cookies nor browser-origin requests may acquire the native
        # CSRF exemption. Native HTTP clients must use a separate cookie jar.
        if request.headers.get('Cookie') or request.headers.get('Origin'):
            return _mobile_error('cookies_or_origin_not_allowed', 400)
    if endpoint in MOBILE_PUBLIC_ENDPOINTS:
        if header:
            return _mobile_error('authorization_not_allowed', 400)
        if request.method != 'POST' or not request.is_json:
            return _mobile_error('json_post_required', 415)
        # Standard Integrity tokens and WebAuthn assertion payloads exceed the
        # legacy 4 KiB native-auth limit. Bound them while allowing both fields.
        request.max_content_length = 32 * 1024
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return _mobile_error('invalid_request')
        g.mobile_public_request = True
    if is_bearer:
        allowed = MOBILE_ENDPOINT_METHODS.get(endpoint, set())
        if request.method not in allowed:
            return _mobile_error('insufficient_scope', 403)
        if not re.fullmatch(r'aip_android_[A-Za-z0-9_-]{43}', header[7:]) or not header.startswith('Bearer '):
            return _mobile_error('invalid_token', 401)
        g.mobile_bearer_request = True
        if not current_user.is_authenticated or not getattr(g, 'mobile_session', None):
            return _mobile_error('invalid_token', 401)
        if not current_user.is_setup_completed and endpoint not in MOBILE_SETUP_ENDPOINTS and endpoint != 'mobile_revoke':
            return _mobile_error('setup_required', 403)
        if current_user.is_setup_completed and endpoint in MOBILE_FIRST_RUN_ONLY_ENDPOINTS:
            return _mobile_error('setup_already_completed', 403)
        if current_user.is_setup_completed and endpoint in MOBILE_REAUTH_ENDPOINTS and not _mobile_recently_reauthenticated():
            if endpoint != 'mobile_easy_login' or not (request.get_json(silent=True) or {}).get('cancel'):
                return _mobile_error('reauth_required', 403)
    elif endpoint in MOBILE_ENDPOINT_METHODS:
        return _mobile_error('invalid_token', 401)


@app.after_request
def mobile_response_headers(response):
    if getattr(g, 'mobile_request', False):
        response.headers['Cache-Control'] = 'private, no-store, no-transform, max-age=0'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        # Existing non-API guards sometimes return HTML/redirects. Native
        # callers receive machine-readable errors before a stream is opened.
        if getattr(g, 'mobile_bearer_request', False) and response.status_code >= 300 and response.status_code != 304 and not response.is_json:
            code = ('maintenance' if response.status_code == 503 else
                    'server_error' if response.status_code >= 500 else 'request_blocked')
            status = response.status_code if response.status_code >= 400 else 403
            replacement = _mobile_error(code, status)
            replacement.headers['Cache-Control'] = 'private, no-store, no-transform, max-age=0'
            replacement.headers['Pragma'] = 'no-cache'
            replacement.headers['Referrer-Policy'] = 'no-referrer'
            return replacement
    return response
