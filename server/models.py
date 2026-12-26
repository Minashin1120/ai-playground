class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True)
    google_id = db.Column(db.String(128), unique=True, nullable=True, index=True)
    google_email = db.Column(db.String(128), nullable=True)
    minashin_sub = db.Column(db.String(128), unique=True, nullable=True, index=True)
    minashin_email = db.Column(db.String(128), nullable=True)
    is_admin = db.Column(db.Boolean, default=False)
    admin_api_key_mode = db.Column(db.String(24), default="env_fallback")
    password_hash = db.Column(db.String(255))
    system_prompt = db.Column(db.Text, default="")
    system_prompt_enabled = db.Column(db.Boolean, default=True)
    apply_global_system_prompt = db.Column(db.Boolean, default=True)
    apply_auto_system_prompt_notices = db.Column(db.Boolean, default=True)
    auto_system_prompt_notices_config = db.Column(db.Text, nullable=True)
    prompt_presets = db.Column(db.Text, nullable=True)
    openai_api_key = db.Column(db.Text, nullable=True)
    gemini_api_key = db.Column(db.Text, nullable=True)
    gemini_free_api_key = db.Column(db.Text, nullable=True)
    anthropic_api_key = db.Column(db.Text, nullable=True)
    deepseek_api_key = db.Column(db.Text, nullable=True)
    zai_api_key = db.Column(db.Text, nullable=True)
    kimi_api_key = db.Column(db.Text, nullable=True)
    mistral_api_key = db.Column(db.Text, nullable=True)
    ideogram_api_key = db.Column(db.Text, nullable=True)
    sarashina_api_key = db.Column(db.Text, nullable=True)
    model_api_keys = db.Column(db.Text, nullable=True)
    gemini_backend = db.Column(db.String(24), default="gemini_api")
    gemini_vertex_project = db.Column(db.Text, nullable=True)
    gemini_vertex_location = db.Column(db.String(64), default="global")
    gemini_vertex_credentials_json = db.Column(db.Text, nullable=True)
    xai_api_key = db.Column(db.Text, nullable=True)
    google_api_key = db.Column(db.Text, nullable=True)
    google_cloud_project = db.Column(db.Text, nullable=True)
    mic_transcribe_mode = db.Column(db.String(16), default="stt_api")
    stt_model = db.Column(db.String(64), default="gpt-4o-mini-transcribe")
    llm_transcribe_prompt = db.Column(db.Text, nullable=True)
    enter_to_send = db.Column(db.Boolean, default=False)
    use_sw_cache = db.Column(db.Boolean, default=False)
    clear_cache_on_version_update = db.Column(db.Boolean, default=False)
    theme_color = db.Column(db.String(16), default="")
    liquid_glass_enabled = db.Column(db.Boolean, default=False)
    light_mode_enabled = db.Column(db.Boolean, default=False)
    auto_search_on_links = db.Column(db.Boolean, default=True)
    compact_prompt_mode = db.Column(db.Boolean, default=False)
    minimal_prompt_mode = db.Column(db.Boolean, default=False)
    use_last_chat_settings = db.Column(db.Boolean, default=False)
    branch_include_project = db.Column(db.Boolean, default=False)
    voice_studio_ui = db.Column(db.Boolean, default=True)
    # 数学ステップ解説: 全体スイッチ、詳細設定JSON、プロンプトバーの既定値
    math_steps_enabled = db.Column(db.Boolean, default=False)
    math_steps_config = db.Column(db.Text, nullable=True)
    default_math_steps = db.Column(db.Boolean, default=False)
    # PromptCache: 自動有効化などの詳細設定JSON
    prompt_cache_config = db.Column(db.Text, nullable=True)
    temp_chat_timeout_seconds = db.Column(db.Integer, default=_TEMP_CHAT_DEFAULT_TIMEOUT_SECONDS)
    default_model = db.Column(db.String(64), default="gemini-3.6-flash")
    default_enable_search = db.Column(db.Boolean, default=False)
    default_gemini_free_tier = db.Column(db.Boolean, default=False)
    default_gemini_flex = db.Column(db.Boolean, default=False)
    default_enable_url_context = db.Column(db.Boolean, default=False)
    default_enable_maps = db.Column(db.Boolean, default=False)
    default_enable_python = db.Column(db.Boolean, default=True)
    default_enable_file_creation = db.Column(db.Boolean, default=True)
    default_enable_thinking = db.Column(db.Boolean, default=False)
    default_thinking_level = db.Column(db.String(16), default="high")
    default_thinking_budget = db.Column(db.Integer, default=4096)
    default_reasoning_effort = db.Column(db.String(16), default="medium")
    default_enable_system_prompt = db.Column(db.Boolean, default=False)
    default_enable_mcp = db.Column(db.Boolean, default=True)
    default_safety_setting = db.Column(db.String(16), default="default")
    default_vision_model = db.Column(db.String(64), default="gemini-3-flash-preview")
    rich_paste_prompt_default = db.Column(db.Text, nullable=True)
    rich_paste_prompt_use_custom_default = db.Column(db.Boolean, default=False)
    last_model = db.Column(db.String(64), nullable=True)
    last_enable_search = db.Column(db.Boolean, default=False)
    last_gemini_free_tier = db.Column(db.Boolean, default=False)
    last_gemini_flex = db.Column(db.Boolean, default=False)
    last_enable_url_context = db.Column(db.Boolean, default=False)
    last_enable_maps = db.Column(db.Boolean, default=False)
    last_enable_python = db.Column(db.Boolean, default=True)
    last_enable_file_creation = db.Column(db.Boolean, default=True)
    last_enable_thinking = db.Column(db.Boolean, default=False)
    last_thinking_level = db.Column(db.String(16), default="high")
    last_thinking_budget = db.Column(db.Integer, default=4096)
    last_reasoning_effort = db.Column(db.String(16), default="medium")
    last_enable_system_prompt = db.Column(db.Boolean, default=False)
    last_enable_mcp = db.Column(db.Boolean, default=True)
    last_safety_setting = db.Column(db.String(16), default="default")
    last_skill_uuid = db.Column(db.String(36), nullable=True)
    easy_login_hash = db.Column(db.Text, nullable=True)
    easy_login_expires_at = db.Column(db.DateTime, nullable=True)
    is_setup_completed = db.Column(db.Boolean, default=False)
    enable_e2ee = db.Column(db.Boolean, default=False)
    # 2FA Fields
    is_2fa_enabled = db.Column(db.Boolean, default=False)
    totp_secret = db.Column(db.String(255), nullable=True)  # Fernet-encrypted TOTP secret
    webauthn_credentials = db.Column(db.Text, nullable=True) # JSON list
    passkey_only_login = db.Column(db.Boolean, default=False)
    skip_2fa_on_google_login = db.Column(db.Boolean, default=False)
    default_2fa_method = db.Column(db.String(16), default='totp')
    bot_detection_enabled = db.Column(db.Boolean, default=True)
    is_bot_banned = db.Column(db.Boolean, default=False)
    bot_banned_at = db.Column(db.DateTime, nullable=True)
    bot_ban_reason = db.Column(db.Text, nullable=True)
    bot_unbanned_at = db.Column(db.DateTime, nullable=True)
    bot_unban_notice = db.Column(db.Boolean, default=False)
    bot_evidence = db.Column(db.Text, nullable=True)
    appeal_blocked = db.Column(db.Boolean, default=False)
    appeal_block_reason = db.Column(db.Text, nullable=True)
    appeal_blocked_at = db.Column(db.DateTime, nullable=True)
    enable_latency_metrics = db.Column(db.Boolean, default=False)
    enable_client_debug_log = db.Column(db.Boolean, default=False)
    show_header_feedback_button = db.Column(db.Boolean, default=False)
    enable_server_diagnostic_log = db.Column(db.Boolean, default=False)
    server_diagnostic_log_retention_hours = db.Column(db.Integer, default=1)
    threads = db.relationship('Thread', backref='user', lazy=True, cascade="all, delete-orphan")
    skills = db.relationship('Skill', backref='user', lazy=True, cascade="all, delete-orphan")
    projects = db.relationship('Project', backref='user', lazy=True, cascade="all, delete-orphan")
    sessions = db.relationship('UserSession', backref='user', lazy=True, cascade="all, delete-orphan")
    def set_password(self, password): self.password_hash = generate_password_hash(password)
    def check_password(self, password): return check_password_hash(self.password_hash, password)

class UserSession(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    session_id = db.Column(db.String(128), unique=True, index=True, nullable=False)
    user_agent = db.Column(db.Text, nullable=True)
    ip_address = db.Column(db.String(64), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_seen_at = db.Column(db.DateTime, default=datetime.utcnow)
    is_revoked = db.Column(db.Boolean, default=False)
    revoked_at = db.Column(db.DateTime, nullable=True)

class UserClientToken(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    token = db.Column(db.String(128), index=True, nullable=False)
    ip_address = db.Column(db.String(64), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_seen_at = db.Column(db.DateTime, default=datetime.utcnow)

class BannedIdentifier(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    kind = db.Column(db.String(16), index=True, nullable=False)  # ip / cookie
    value = db.Column(db.String(255), index=True, nullable=False)
    reason = db.Column(db.Text, nullable=True)
    source_user_id = db.Column(db.Integer, nullable=True)
    source_username = db.Column(db.String(80), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class Thread(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    public_id = db.Column(db.String(64), unique=True, index=True, nullable=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    title = db.Column(db.String(200), default="New Chat")
    is_bookmarked = db.Column(db.Boolean, default=False)
    bookmarked_at = db.Column(db.DateTime, nullable=True)
    is_temporary = db.Column(db.Boolean, default=False)
    custom_instruction = db.Column(db.Text, nullable=True)
    include_global_instruction = db.Column(db.Boolean, default=True)
    project_id = db.Column(db.Integer, db.ForeignKey('project.id', ondelete='SET NULL'), nullable=True, index=True)
    include_project_instruction = db.Column(db.Boolean, default=True)
    last_model = db.Column(db.String(64), nullable=True)
    last_skill_uuid = db.Column(db.String(36), nullable=True)
    enable_prompt_caching = db.Column(db.Boolean, default=False)
    prompt_cache_provider = db.Column(db.String(32), nullable=True)
    # Set when the user clears the cache so the next enable uses a new provider cache key.
    prompt_cache_nonce = db.Column(db.String(32), nullable=True)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow)
    # Stable per-user identity of the source record this thread was imported
    # from (e.g. "thread:<source-public-id>").  Used to detect duplicate
    # imports instead of relying on the globally-unique public_id.
    import_signature = db.Column(db.String(64), nullable=True, index=True)
    messages = db.relationship('Message', backref='thread', cascade="all, delete-orphan", lazy=True)
    batch_jobs = db.relationship('GeminiBatchJob', back_populates='thread', cascade="all, delete-orphan", lazy=True)

class Message(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    thread_id = db.Column(db.Integer, db.ForeignKey('thread.id'), nullable=False, index=True)
    role = db.Column(db.String(20))
    content = db.Column(MESSAGE_PAYLOAD_TEXT)
    model = db.Column(db.String(50))
    image_url = db.Column(db.Text)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    tokens = db.Column(db.Integer, default=0)
    tokens_in = db.Column(db.Integer, default=0)
    tokens_out = db.Column(db.Integer, default=0)
    tokens_thought = db.Column(db.Integer, default=0)
    thought_data = db.Column(MESSAGE_PAYLOAD_TEXT)
    quote_text = db.Column(MESSAGE_PAYLOAD_TEXT)
    is_encrypted = db.Column(db.Boolean, default=False)
    thought_signature = db.Column(MESSAGE_PAYLOAD_TEXT, nullable=True)
    skill_uuid = db.Column(db.String(36), nullable=True)
    skill_name = db.Column(db.String(100), nullable=True)
    # 送信時のプロンプト設定と添付参照（JSON。ユーザー発言のみ。本文・画像そのものではなく設定とファイル参照を保存する）
    prompt_options = db.Column(db.Text, nullable=True)
    # 数学ステップの進捗（JSON: current / max_reached / simplified）
    math_steps_state = db.Column(db.Text, nullable=True)
    # 回答を生成したジョブ。処理時間の内訳（chat_latency_trace）と回答を結び付ける。
    job_id = db.Column(db.String(64), nullable=True, index=True)
    parent_id = db.Column(db.Integer, db.ForeignKey('message.id'), nullable=True)
    children = db.relationship('Message', backref=db.backref('parent', remote_side=[id]), lazy=True)

class ThreadBranch(db.Model):
    """A branch owns its origin metadata; deleting the source never cascades."""
    thread_id = db.Column(db.Integer, db.ForeignKey('thread.id'), primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    request_id = db.Column(db.String(80), nullable=True)
    origin = db.Column(db.Text, nullable=False)
    selected_message_id = db.Column(db.Integer, nullable=True)
    thread = db.relationship('Thread', backref=db.backref('branch_record', uselist=False, cascade='all, delete-orphan'))
    __table_args__ = (db.UniqueConstraint('user_id', 'request_id'),)


class GeminiBatchJob(db.Model):
    """Application state for an asynchronous provider Batch API request."""
    __tablename__ = 'gemini_batch_job'
    id = db.Column(db.Integer, primary_key=True)
    job_id = db.Column(db.String(96), unique=True, nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False, index=True)
    thread_id = db.Column(db.Integer, db.ForeignKey('thread.id'), nullable=False, index=True)
    user_message_id = db.Column(db.Integer, nullable=False, index=True)
    assistant_message_id = db.Column(db.Integer, nullable=False, index=True)
    provider_job_name = db.Column(db.String(255), unique=True, nullable=True)
    provider = db.Column(db.String(24), nullable=False, default='gemini')
    output_file_id = db.Column(db.String(255), nullable=True)
    error_file_id = db.Column(db.String(255), nullable=True)
    model = db.Column(db.String(80), nullable=False)
    gemini_free_tier = db.Column(db.Boolean, default=False)
    state = db.Column(db.String(40), nullable=False, default='JOB_STATE_QUEUED', index=True)
    status_text = db.Column(db.String(255), nullable=True)
    error = db.Column(db.Text, nullable=True)
    notified_at = db.Column(db.DateTime, nullable=True)
    completed_at = db.Column(db.DateTime, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    thread = db.relationship('Thread', back_populates='batch_jobs', foreign_keys=[thread_id], lazy='joined')

class FileCache(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False, index=True)
    rel_path = db.Column(db.Text, nullable=False, index=True)
    provider = db.Column(db.String(32), nullable=False, index=True)
    size_bytes = db.Column(db.Integer, nullable=True)
    mtime = db.Column(db.Integer, nullable=True)
    mime_type = db.Column(db.String(128), nullable=True)
    file_id = db.Column(db.String(256), nullable=True)
    file_uri = db.Column(db.Text, nullable=True)
    state = db.Column(db.String(32), default="unknown")
    last_error = db.Column(db.Text, nullable=True)
    retries = db.Column(db.Integer, default=0)
    last_checked_at = db.Column(db.DateTime, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    # Content hash of the plaintext file (sha256 hex).  Set when a file is
    # imported so repeat imports can be detected and skipped.
    import_signature = db.Column(db.String(64), nullable=True, index=True)

class Skill(db.Model):
    __tablename__ = 'skill'
    id = db.Column(db.Integer, primary_key=True)
    uuid = db.Column(db.String(36), unique=True, index=True, nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    name = db.Column(db.String(100), nullable=False)
    description = db.Column(db.Text, nullable=True)
    instruction = db.Column(db.Text, nullable=False)
    # Legacy columns kept so older clients using /api/gems keep working.
    fixed_prompts_json = db.Column(db.Text, nullable=True)
    default_model = db.Column(db.String(64), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    # Source identity of the imported skill (e.g. "skill:<source-uuid>") so repeat
    # imports of the same skill can be detected.
    import_signature = db.Column(db.String(64), nullable=True, index=True)


class Project(db.Model):
    __tablename__ = 'project'
    id = db.Column(db.Integer, primary_key=True)
    uuid = db.Column(db.String(36), unique=True, index=True, nullable=False, default=lambda: str(__import__("uuid").uuid4()))
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False, index=True)
    name = db.Column(db.String(100), nullable=False)
    description = db.Column(db.Text, nullable=True)
    instruction = db.Column(db.Text, default="")
    use_vision_for_images = db.Column(db.Boolean, default=False)
    vision_model = db.Column(db.String(64), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    import_signature = db.Column(db.String(64), nullable=True, index=True)
    files = db.relationship('ProjectFile', backref='project', lazy=True, cascade="all, delete-orphan")
    threads = db.relationship('Thread', backref='project', lazy=True, passive_deletes=True)


class ProjectFile(db.Model):
    __tablename__ = 'project_file'
    __table_args__ = (
        db.UniqueConstraint('project_id', 'rel_path', name='uq_project_file_path'),
    )
    id = db.Column(db.Integer, primary_key=True)
    project_id = db.Column(db.Integer, db.ForeignKey('project.id', ondelete='CASCADE'), nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False, index=True)
    rel_path = db.Column(db.String(512), nullable=False)
    display_name = db.Column(db.String(255), nullable=True)
    note = db.Column(db.String(300), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

def _new_feedback_public_id():
    """Random identifier shown to people and used for the feedback's directory (12 lowercase hex characters)."""
    return secrets.token_hex(6)


class Feedback(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    # The identifier people see and quote; ``id`` stays an internal key (see server/routes_admin_feedback.py).
    public_id = db.Column(db.String(16), unique=True, index=True, nullable=True, default=_new_feedback_public_id)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    title = db.Column(db.String(200), default="")
    message = db.Column(db.Text, nullable=False)
    status = db.Column(db.String(20), default="new")  # new, in_review, replied, rejected, resolved, resolved_unreleased
    admin_reply = db.Column(db.Text, nullable=True)
    handled_by = db.Column(db.String(80), nullable=True)
    # Name of the AI agent that sent the feedback through scripts/send_agent_feedback.py (shown instead of the account).
    agent_name = db.Column(db.String(40), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow)
    # Stable identity of the imported feedback row so repeat imports can be
    # detected (feedback has no natural key of its own).
    import_signature = db.Column(db.String(64), nullable=True, index=True)

class FeedbackReply(db.Model):
    """One reply in a feedback's history, by an administrator or by the sender (server/routes_admin_feedback.py)."""
    id = db.Column(db.Integer, primary_key=True)
    feedback_id = db.Column(db.Integer, db.ForeignKey('feedback.id', ondelete='CASCADE'), nullable=False, index=True)
    # Who wrote it. No foreign key: an administrator's reply stays after their account is deleted.
    user_id = db.Column(db.Integer, nullable=True)
    role = db.Column(db.String(10), nullable=False, default='user')  # admin, user (the sender)
    author = db.Column(db.String(80), nullable=True)
    message = db.Column(db.Text, nullable=False)
    # True/False when the activity log was sent with the reply (``feedback/<ID>/logs/reply-<id>.jsonl``).
    activity_log_saved = db.Column(db.Boolean, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class BanAppeal(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    # No foreign key: appeals are bot-detection records and outlive the account
    # (ensure_ban_appeal_outlives_account drops the constraint on existing databases).
    user_id = db.Column(db.Integer, nullable=False, index=True)
    username = db.Column(db.String(80), nullable=False)
    message = db.Column(db.Text, nullable=False)
    status = db.Column(db.String(20), default="new")  # new, in_review, replied, resolved, rejected
    admin_note = db.Column(db.Text, nullable=True)
    admin_reply = db.Column(db.Text, nullable=True)
    admin_read_at = db.Column(db.DateTime, nullable=True)
    replied_at = db.Column(db.DateTime, nullable=True)
    handled_at = db.Column(db.DateTime, nullable=True)
    handled_by = db.Column(db.String(80), nullable=True)
    ban_reason = db.Column(db.Text, nullable=True)
    ban_at = db.Column(db.DateTime, nullable=True)
    ip_address = db.Column(db.String(64), nullable=True)
    user_agent = db.Column(db.Text, nullable=True)
    evidence = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow)

class BotEvidenceLog(db.Model):
    """Persistent log of bot-detection events for moderation and ban review."""
    __tablename__ = 'bot_evidence_log'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, nullable=False, index=True)
    username = db.Column(db.String(80), nullable=True)
    event_type = db.Column(db.String(32), nullable=False)  # telemetry, turnstile_fail, verify_ok, verify_fail, ban
    score = db.Column(db.Float, nullable=True)
    behavior_score = db.Column(db.Float, nullable=True)
    reasons = db.Column(db.Text, nullable=True)
    details = db.Column(db.Text, nullable=True)
    ip_address = db.Column(db.String(64), nullable=True)
    user_agent = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)

class AppSetting(db.Model):
    key = db.Column(db.String(64), primary_key=True)
    value = db.Column(db.Text, nullable=True)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow)

class FirstTokenLatencyMetric(db.Model):
    __tablename__ = 'first_token_latency_metric'
    __table_args__ = (
        db.Index('idx_ft_latency_user_created', 'user_id', 'created_at'),
        db.Index('idx_ft_latency_user_event_created', 'user_id', 'first_event_type', 'created_at'),
    )
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False, index=True)
    thread_public_id = db.Column(db.String(64), nullable=True, index=True)
    job_id = db.Column(db.String(64), nullable=True, index=True)
    model = db.Column(db.String(80), nullable=True)
    first_event_type = db.Column(db.String(32), nullable=True)
    latency_seconds = db.Column(db.Float, nullable=False)
    latency_ms = db.Column(db.Integer, nullable=False)
    client_sent_at = db.Column(db.DateTime, nullable=True)
    ip_address = db.Column(db.String(64), nullable=True)
    user_agent = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    # Stable identity of the imported metric row so repeat imports can be
    # detected (job_id is regenerated on every import).
    import_signature = db.Column(db.String(64), nullable=True, index=True)

class ChatLatencyTrace(db.Model):
    __tablename__ = 'chat_latency_trace'
    __table_args__ = (
        db.UniqueConstraint('job_id', name='uq_chat_latency_trace_job_id'),
        db.Index('idx_chat_latency_trace_user_created', 'user_id', 'created_at'),
        db.Index('idx_chat_latency_trace_thread_created', 'thread_public_id', 'created_at'),
    )
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False, index=True)
    thread_public_id = db.Column(db.String(64), nullable=True, index=True)
    job_id = db.Column(db.String(64), nullable=False, index=True)
    model = db.Column(db.String(80), nullable=True)
    execution_path = db.Column(db.String(24), nullable=True)
    client_sent_at = db.Column(db.DateTime, nullable=True)
    client_first_event_type = db.Column(db.String(32), nullable=True)
    client_first_latency_ms = db.Column(db.Integer, nullable=True)
    route_received_at = db.Column(db.DateTime, nullable=True)
    route_dispatch_at = db.Column(db.DateTime, nullable=True)
    route_stream_open_at = db.Column(db.DateTime, nullable=True)
    worker_started_at = db.Column(db.DateTime, nullable=True)
    provider_request_started_at = db.Column(db.DateTime, nullable=True)
    provider_first_chunk_at = db.Column(db.DateTime, nullable=True)
    provider_first_status_at = db.Column(db.DateTime, nullable=True)
    provider_first_thought_at = db.Column(db.DateTime, nullable=True)
    provider_first_content_at = db.Column(db.DateTime, nullable=True)
    stream_first_pubsub_at = db.Column(db.DateTime, nullable=True)
    stream_first_status_to_client_at = db.Column(db.DateTime, nullable=True)
    stream_first_thought_to_client_at = db.Column(db.DateTime, nullable=True)
    stream_first_content_to_client_at = db.Column(db.DateTime, nullable=True)
    stream_done_at = db.Column(db.DateTime, nullable=True)
    worker_done_at = db.Column(db.DateTime, nullable=True)
    client_done_at = db.Column(db.DateTime, nullable=True)
    client_total_latency_ms = db.Column(db.Integer, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    # Stable identity of the imported trace row so repeat imports can be
    # detected (job_id is regenerated on every import).
    import_signature = db.Column(db.String(64), nullable=True, index=True)


# --- Android sync (serverless mode) -------------------------------------------------
from sqlalchemy import event as _sa_event, select as _sa_select  # noqa: E402
from sqlalchemy.orm import Session as _SyncOrmSession  # noqa: E402

# Side tables so the thread/message tables keep their shape: which threads changed and
# when (sync_thread_state), which messages came from which device record
# (sync_message_ref, unique per user so a retry days later never duplicates), and which
# synced chats were deleted (sync_tombstone).
class SyncThreadState(db.Model):
    __tablename__ = 'sync_thread_state'
    thread_id = db.Column(db.Integer, primary_key=True, autoincrement=False)
    user_id = db.Column(db.Integer, nullable=False)
    client_uuid = db.Column(db.String(36), nullable=True)
    changed_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    __table_args__ = (
        db.UniqueConstraint('user_id', 'client_uuid', name='uq_sync_thread_client'),
        db.Index('ix_sync_thread_changed', 'user_id', 'changed_at'),
    )


class SyncMessageRef(db.Model):
    __tablename__ = 'sync_message_ref'
    message_id = db.Column(db.Integer, primary_key=True, autoincrement=False)
    thread_id = db.Column(db.Integer, nullable=False, index=True)
    user_id = db.Column(db.Integer, nullable=False)
    client_uuid = db.Column(db.String(36), nullable=False)
    __table_args__ = (db.UniqueConstraint('user_id', 'client_uuid', name='uq_sync_message_client'),)


class SyncTombstone(db.Model):
    __tablename__ = 'sync_tombstone'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, nullable=False)
    public_id = db.Column(db.String(64), nullable=True)
    client_uuid = db.Column(db.String(36), nullable=True)
    deleted_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    __table_args__ = (db.Index('ix_sync_tombstone_user', 'user_id', 'deleted_at'),)


def _sync_touch_threads(connection, thread_ids, now=None):
    """Mark threads as changed for /api/mobile/v1/sync/changes (Core statements, safe inside a flush)."""
    ids = sorted({int(t) for t in thread_ids if t})
    if not ids:
        return
    now = now or datetime.utcnow()
    state = SyncThreadState.__table__
    thread = Thread.__table__
    owners = dict(connection.execute(
        _sa_select(thread.c.id, thread.c.user_id).where(thread.c.id.in_(ids))
    ).all())
    existing = {row[0] for row in connection.execute(_sa_select(state.c.thread_id).where(state.c.thread_id.in_(ids))).all()}
    for thread_id in ids:
        if thread_id in existing:
            connection.execute(state.update().where(state.c.thread_id == thread_id).values(changed_at=now))
        elif thread_id in owners:
            connection.execute(state.insert().values(thread_id=thread_id, user_id=owners[thread_id], changed_at=now))


def _sync_after_flush(session, flush_context):
    if session.info.get('sync_suppress'):
        return
    try:
        touched = set()
        for obj in list(session.new) + list(session.dirty):
            if isinstance(obj, Message) and obj.thread_id:
                touched.add(obj.thread_id)
            elif isinstance(obj, Thread) and obj.id:
                touched.add(obj.id)
        connection = session.connection()
        state = SyncThreadState.__table__
        refs = SyncMessageRef.__table__
        tombstones = SyncTombstone.__table__
        for obj in list(session.deleted):
            if isinstance(obj, Message) and obj.thread_id:
                touched.add(obj.thread_id)
                connection.execute(refs.delete().where(refs.c.message_id == obj.id))
            elif isinstance(obj, Thread) and obj.id:
                touched.discard(obj.id)
                row = connection.execute(_sa_select(state.c.client_uuid).where(state.c.thread_id == obj.id)).first()
                if not obj.is_temporary:
                    connection.execute(tombstones.insert().values(
                        user_id=obj.user_id, public_id=obj.public_id,
                        client_uuid=row[0] if row else None, deleted_at=datetime.utcnow()))
                connection.execute(state.delete().where(state.c.thread_id == obj.id))
                connection.execute(refs.delete().where(refs.c.thread_id == obj.id))
        _sync_touch_threads(connection, touched)
    except Exception:
        # Sync bookkeeping must never break a chat save; the next change retries it.
        try:
            logger.exception('sync bookkeeping failed')
        except Exception:
            pass


_sa_event.listen(_SyncOrmSession, 'after_flush', _sync_after_flush)


# MCP外部連携（mcp_service）のモデル定義を db.create_all() より前に登録する。
# mcp_service は app/mcp_service に置き、PyPI の公式 mcp SDK との名前衝突を避けている。
from mcp_service import models as _mcp_models  # noqa: E402,F401
