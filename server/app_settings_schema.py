_CHAT_CORE_BUNDLES = {}


def chat_core_bundles():
    """Browser files of chat_core in load order (scripts/build_frontend.sh writes chat_core.min.<version>.<n>.js)."""
    version = str(app.config.get('SYSTEM_VERSION') or '').lower()
    cached = _CHAT_CORE_BUNDLES.get(version)
    if cached:
        return cached
    pattern = re.compile(r'^chat_core\.min\.' + re.escape(version) + r'\.(\d+)\.js$')
    try:
        names = os.listdir(os.path.join(app.static_folder, 'js'))
    except OSError:
        names = []
    found = sorted((int(match.group(1)), name) for name in names for match in [pattern.match(name)] if match)
    bundles = [f'js/{name}' for _index, name in found]
    if bundles:
        _CHAT_CORE_BUNDLES[version] = bundles
    return bundles


@app.context_processor
def inject_csrf():
    is_admin = current_user.is_authenticated and bool(getattr(current_user, "is_admin", False))
    initial_theme_color = normalize_theme_color(getattr(current_user, 'theme_color', '')) if current_user.is_authenticated else ""
    initial_liquid_glass_enabled = bool(getattr(current_user, 'liquid_glass_enabled', False)) if current_user.is_authenticated else False
    initial_light_mode_enabled = bool(getattr(current_user, 'light_mode_enabled', False)) if current_user.is_authenticated else False
    return {
        'csrf_token': get_csrf_token(),
        'app_version': app.config.get('APP_VERSION'),
        'system_version': app.config.get('SYSTEM_VERSION'),
        'chat_core_bundles': chat_core_bundles(),
        'is_admin': is_admin,
        'upload_concurrency': app.config.get('UPLOAD_CONCURRENCY', 3),
        'initial_theme_color': initial_theme_color,
        'initial_theme_css': build_theme_css_vars(initial_theme_color),
        'initial_liquid_glass_enabled': initial_liquid_glass_enabled,
        'initial_light_mode_enabled': initial_light_mode_enabled,
    }

def validate_csrf():
    if getattr(g, 'mobile_session', None) is not None or getattr(g, 'mobile_public_request', False):
        return True
    token = request.headers.get('X-CSRF-Token') or request.form.get('csrf_token')
    session_token = session.get('csrf_token')
    if not token or not session_token:
        return False
    try:
        return secrets.compare_digest(str(token), str(session_token))
    except Exception:
        return False

def get_app_setting(key, default=None):
    try:
        row = AppSetting.query.get(key)
        if row is None:
            return default
        return row.value
    except Exception:
        return default

def set_app_setting(key, value):
    row = AppSetting.query.get(key)
    if row is None:
        row = AppSetting(key=key, value=str(value))
        db.session.add(row)
    else:
        row.value = str(value)
    row.updated_at = datetime.utcnow()
    safe_db_commit()

def ensure_app_setting(key, default):
    try:
        row = AppSetting.query.get(key)
        if row is None:
            db.session.add(AppSetting(key=key, value=str(default)))
            safe_db_commit()
    except Exception:
        pass

def try_alter(sql):
    """
    Executes a raw SQL command.
    WARNING: This function executes raw SQL and is potentially vulnerable to SQL injection if used with untrusted input.
    It should ONLY be used for internal schema migrations with hardcoded SQL strings.
    """
    try:
        with db.engine.connect() as conn:
            conn.execute(text("SET SESSION lock_wait_timeout=1"))
            conn.execute(text(sql))
            conn.commit()
    except Exception:
        pass

def _skill_quote(name):
    if db.engine.dialect.name in ('mysql', 'mariadb'):
        return f"`{name}`"
    return f'"{name}"'


def _skill_table_columns(conn, table):
    return {c['name'] for c in inspect(conn).get_columns(table)}


def _rename_skill_column_if_needed(conn, table, old_name, new_name, legacy_type):
    """Rename a legacy ``gem`` column to its ``skill`` name (idempotent)."""
    columns = _skill_table_columns(conn, table)
    if old_name not in columns or new_name in columns:
        return
    try:
        if db.engine.dialect.name in ('mysql', 'mariadb'):
            conn.execute(text(
                f"ALTER TABLE `{table}` CHANGE COLUMN `{old_name}` `{new_name}` {legacy_type}"
            ))
        else:
            conn.execute(text(
                f'ALTER TABLE "{table}" RENAME COLUMN "{old_name}" TO "{new_name}"'
            ))
    except Exception:
        # Another worker may have completed the rename first.
        with db.engine.connect() as check_conn:
            if new_name in _skill_table_columns(check_conn, table):
                return
        raise


def ensure_skill_schema():
    """Rename the legacy ``gem`` table and columns to ``skill`` before ``db.create_all()``.

    This must run before ``db.create_all()``: otherwise a fresh ``skill`` table
    would be created next to the populated legacy ``gem`` table and the data
    would become unreachable.  Every step is idempotent so repeated worker
    startups are safe.
    """
    engine = db.engine
    try:
        with engine.begin() as conn:
            tables = set(inspect(conn).get_table_names())
            if 'gem' in tables:
                if 'skill' not in tables:
                    if engine.dialect.name in ('mysql', 'mariadb'):
                        conn.execute(text("RENAME TABLE `gem` TO `skill`"))
                    else:
                        conn.execute(text('ALTER TABLE "gem" RENAME TO "skill"'))
                else:
                    gem_count = conn.execute(text(
                        f"SELECT COUNT(*) FROM {_skill_quote('gem')}"
                    )).scalar() or 0
                    skill_count = conn.execute(text(
                        f"SELECT COUNT(*) FROM {_skill_quote('skill')}"
                    )).scalar() or 0
                    # A previous partial startup may have created an empty
                    # ``skill`` table before the migration ran.
                    if gem_count and not skill_count:
                        conn.execute(text('DROP TABLE "skill"'))
                        if engine.dialect.name in ('mysql', 'mariadb'):
                            conn.execute(text("RENAME TABLE `gem` TO `skill`"))
                        else:
                            conn.execute(text('ALTER TABLE "gem" RENAME TO "skill"'))
            tables = set(inspect(conn).get_table_names())
            if 'user' in tables:
                _rename_skill_column_if_needed(conn, 'user', 'last_gem_uuid', 'last_skill_uuid', 'VARCHAR(36)')
            if 'thread' in tables:
                _rename_skill_column_if_needed(conn, 'thread', 'last_gem_uuid', 'last_skill_uuid', 'VARCHAR(36)')
            if 'message' in tables:
                _rename_skill_column_if_needed(conn, 'message', 'gem_uuid', 'skill_uuid', 'VARCHAR(36)')
                _rename_skill_column_if_needed(conn, 'message', 'gem_name', 'skill_name', 'VARCHAR(100)')
    except Exception as exc:
        # Multiple gunicorn/worker processes start at once; another process may
        # have completed the table rename between our inspection and DDL.
        try:
            table_names = set(inspect(db.engine).get_table_names())
        except Exception:
            table_names = set()
        if 'skill' in table_names and 'gem' not in table_names:
            logger.info("Skill schema migration was already applied by another worker")
            return
        logger.exception("SKILL-SCHEMA-MIGRATION-ERROR: %s", exc)
        raise


def _ensure_required_user_flags(columns, column_type="BOOLEAN DEFAULT 0"):
    # Inspect and alter on the same connection: SQLite may otherwise prepare DDL
    # using a pooled connection's stale schema after another connection changed it.
    with db.engine.begin() as conn:
        if 'user' not in set(inspect(conn).get_table_names()):
            return
        for column in columns:
            if column in {c['name'] for c in inspect(conn).get_columns('user')}:
                continue
            try:
                if db.engine.dialect.name in ('mysql', 'mariadb'):
                    conn.execute(text("SET SESSION lock_wait_timeout=5"))
                conn.execute(text(f"ALTER TABLE user ADD COLUMN {column} {column_type}"))
            except Exception:
                # Another startup worker may already have completed this DDL.
                if column not in {c['name'] for c in inspect(conn).get_columns('user')}:
                    raise
            if column not in {c['name'] for c in inspect(conn).get_columns('user')}:
                raise RuntimeError(f"Required database column user.{column} is missing")


def ensure_user_liquid_glass_column():
    """Ensure login-critical visual preferences exist before any User query."""
    _ensure_required_user_flags(('liquid_glass_enabled', 'light_mode_enabled'))


def ensure_thread_last_model_column():
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='thread' "
                "AND COLUMN_NAME='last_model'"
            )).scalar()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE thread ADD COLUMN last_model VARCHAR(64)"))
    except Exception:
        pass

def ensure_user_minashin_columns():
    """Add the Minashin SSO columns to the user table.

    These are required by the minashin login/settings queries and must exist
    before any authenticated request, so they are applied unconditionally at
    startup (like the other correctness-critical ensure_* migrations).
    """
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='user' "
                "AND COLUMN_NAME='minashin_sub'"
            )).scalar()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE user ADD COLUMN minashin_sub VARCHAR(128) NULL"))
            res_email = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='user' "
                "AND COLUMN_NAME='minashin_email'"
            )).scalar()
            if not res_email:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE user ADD COLUMN minashin_email VARCHAR(128) NULL"))
            try:
                conn.execute(text(
                    "CREATE UNIQUE INDEX ux_user_minashin_sub ON user (minashin_sub)"
                ))
            except Exception:
                # Index already exists (duplicate key on index name).
                pass
            conn.commit()
    except Exception:
        pass

def ensure_thread_temporary_column():
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='thread' "
                "AND COLUMN_NAME='is_temporary'"
            )).scalar()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE thread ADD COLUMN is_temporary BOOLEAN DEFAULT 0"))
    except Exception:
        pass

def ensure_thread_prompt_caching_columns():
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='thread' "
                "AND COLUMN_NAME='enable_prompt_caching'"
            )).scalar()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE thread ADD COLUMN enable_prompt_caching BOOLEAN DEFAULT 0"))
            res2 = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='thread' "
                "AND COLUMN_NAME='prompt_cache_provider'"
            )).scalar()
            if not res2:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE thread ADD COLUMN prompt_cache_provider VARCHAR(32)"))
            res3 = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='thread' "
                "AND COLUMN_NAME='prompt_cache_nonce'"
            )).scalar()
            if not res3:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE thread ADD COLUMN prompt_cache_nonce VARCHAR(32)"))
    except Exception:
        pass

def ensure_import_signature_columns():
    """Add the import dedupe columns used by account-data imports.

    These must exist before any import query touches them, so they are applied
    unconditionally at startup (like the other correctness-critical ensure_*
    migrations) rather than gated behind RUN_SCHEMA_MIGRATIONS.
    """
    candidates = [
        ("thread", "import_signature", "ALTER TABLE thread ADD COLUMN import_signature VARCHAR(64)"),
        ("skill", "import_signature", "ALTER TABLE skill ADD COLUMN import_signature VARCHAR(64)"),
        ("feedback", "import_signature", "ALTER TABLE feedback ADD COLUMN import_signature VARCHAR(64)"),
        ("file_cache", "import_signature", "ALTER TABLE file_cache ADD COLUMN import_signature VARCHAR(64)"),
        ("first_token_latency_metric", "import_signature", "ALTER TABLE first_token_latency_metric ADD COLUMN import_signature VARCHAR(64)"),
        ("chat_latency_trace", "import_signature", "ALTER TABLE chat_latency_trace ADD COLUMN import_signature VARCHAR(64)"),
    ]
    try:
        table_names = set(inspect(db.engine).get_table_names())
    except Exception:
        table_names = set()
    try:
        with db.engine.connect() as conn:
            for table, column, ddl in candidates:
                if table not in table_names:
                    continue
                try:
                    res = conn.execute(text(
                        "SELECT COUNT(*) FROM information_schema.COLUMNS "
                        "WHERE TABLE_SCHEMA=DATABASE() "
                        "AND TABLE_NAME=:tbl AND COLUMN_NAME=:col"
                    ), {"tbl": table, "col": column}).scalar()
                except Exception:
                    res = 0
                if not res:
                    try:
                        conn.execute(text("SET SESSION lock_wait_timeout=1"))
                        conn.execute(text(ddl))
                        conn.commit()
                    except Exception:
                        try:
                            conn.rollback()
                        except Exception:
                            pass
    except Exception:
        pass

def ensure_feedback_agent_column():
    """Add ``feedback.agent_name`` (the AI agent that sent a feedback) before any feedback query selects it."""
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='feedback' "
                "AND COLUMN_NAME='agent_name'"
            )).scalar()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE feedback ADD COLUMN agent_name VARCHAR(40)"))
    except Exception:
        pass

def ensure_ban_appeal_outlives_account():
    """Drop ``ban_appeal``'s foreign key to ``user`` so appeals survive account deletion.

    Bot-detection records (appeals included) are kept after the account is
    deleted; with the constraint in place deleting the user would fail. Applied
    unconditionally at startup like the other correctness-critical ensure_* steps.
    """
    try:
        if db.engine.dialect.name != 'mysql':
            return
        with db.engine.connect() as conn:
            names = [row[0] for row in conn.execute(text(
                "SELECT CONSTRAINT_NAME FROM information_schema.KEY_COLUMN_USAGE "
                "WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='ban_appeal' "
                "AND COLUMN_NAME='user_id' AND REFERENCED_TABLE_NAME='user'"
            )).fetchall()]
            for name in names:
                if not re.fullmatch(r'[A-Za-z0-9_]+', str(name or '')):
                    continue
                try:
                    conn.execute(text("SET SESSION lock_wait_timeout=1"))
                    conn.execute(text(f"ALTER TABLE ban_appeal DROP FOREIGN KEY `{name}`"))
                    conn.commit()
                except Exception:
                    try:
                        conn.rollback()
                    except Exception:
                        pass
    except Exception:
        pass

def ensure_feedback_public_ids():
    """Adds ``feedback.public_id`` and gives feedback created earlier a random id (renaming its directory)."""
    try:
        inspector = inspect(db.engine)
        if 'feedback' not in inspector.get_table_names():
            return
        if 'public_id' not in {c['name'] for c in inspector.get_columns('feedback')}:
            with db.engine.connect() as conn:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE feedback ADD COLUMN public_id VARCHAR(16)"))
                conn.commit()
        for fb in Feedback.query.filter(Feedback.public_id.is_(None)).all():
            _ensure_feedback_public_id(fb)
        safe_db_commit()
        if 'ix_feedback_public_id' not in {i['name'] for i in inspect(db.engine).get_indexes('feedback')}:
            with db.engine.connect() as conn:
                conn.execute(text("CREATE UNIQUE INDEX ix_feedback_public_id ON feedback (public_id)"))
                conn.commit()
    except Exception as e:
        log_force(f"FEEDBACK-PUBLIC-ID-ERROR: {e}")


def ensure_message_token_io_columns():
    try:
        with db.engine.connect() as conn:
            res_in = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='message' "
                "AND COLUMN_NAME='tokens_in'"
            )).scalar()
            if not res_in:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE message ADD COLUMN tokens_in INTEGER DEFAULT 0"))
            res_out = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='message' "
                "AND COLUMN_NAME='tokens_out'"
            )).scalar()
            if not res_out:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE message ADD COLUMN tokens_out INTEGER DEFAULT 0"))
            res_thought = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='message' "
                "AND COLUMN_NAME='tokens_thought'"
            )).scalar()
            if not res_thought:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE message ADD COLUMN tokens_thought INTEGER DEFAULT 0"))
    except Exception:
        pass

def ensure_message_job_id_column():
    """Link an assistant answer to the job that produced its processing-time trace."""
    try:
        with db.engine.connect() as conn:
            exists = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='message' "
                "AND COLUMN_NAME='job_id'"
            )).scalar()
            if not exists:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE message ADD COLUMN job_id VARCHAR(64) NULL"))
                conn.commit()
    except Exception:
        pass

def ensure_message_prompt_options_column():
    """Add message.prompt_options (prompt-bar settings recorded per user prompt)."""
    try:
        with db.engine.connect() as conn:
            exists = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='message' "
                "AND COLUMN_NAME='prompt_options'"
            )).scalar()
            if not exists:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE message ADD COLUMN prompt_options TEXT NULL"))
    except Exception:
        pass

def ensure_message_payload_longtext_columns():
    """Keep large encrypted messages and reasoning payloads above MySQL TEXT's 64 KiB limit."""
    if db.engine.dialect.name not in ('mysql', 'mariadb'):
        return

    required_columns = ('content', 'thought_data', 'quote_text', 'thought_signature')
    lock_name = 'ai_chat_message_payload_longtext_v1'
    with db.engine.connect() as conn:
        acquired = conn.execute(
            text("SELECT GET_LOCK(:lock_name, 30)"),
            {'lock_name': lock_name},
        ).scalar()
        if acquired != 1:
            raise RuntimeError("Could not acquire the message payload schema migration lock")
        try:
            rows = conn.execute(text(
                "SELECT COLUMN_NAME, DATA_TYPE FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='message' "
                "AND COLUMN_NAME IN ('content', 'thought_data', 'quote_text', 'thought_signature')"
            )).mappings().all()
            types_by_name = {row['COLUMN_NAME']: str(row['DATA_TYPE']).lower() for row in rows}
            missing = [name for name in required_columns if name not in types_by_name]
            if missing:
                raise RuntimeError(
                    "Required message payload columns are missing: " + ", ".join(missing)
                )
            for column_name in required_columns:
                if types_by_name[column_name] != 'longtext':
                    conn.execute(text(
                        f"ALTER TABLE message MODIFY COLUMN `{column_name}` LONGTEXT NULL"
                    ))

            verified = conn.execute(text(
                "SELECT COLUMN_NAME, DATA_TYPE FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='message' "
                "AND COLUMN_NAME IN ('content', 'thought_data', 'quote_text', 'thought_signature')"
            )).mappings().all()
            verified_types = {
                row['COLUMN_NAME']: str(row['DATA_TYPE']).lower() for row in verified
            }
            invalid = [
                name for name in required_columns if verified_types.get(name) != 'longtext'
            ]
            if invalid:
                raise RuntimeError(
                    "Required message payload columns are not LONGTEXT: " + ", ".join(invalid)
                )
        finally:
            conn.execute(
                text("SELECT RELEASE_LOCK(:lock_name)"),
                {'lock_name': lock_name},
            )

def ensure_user_system_prompt_columns():
    try:
        with db.engine.connect() as conn:
            columns = [
                ("system_prompt_enabled", "ALTER TABLE user ADD COLUMN system_prompt_enabled BOOLEAN DEFAULT 1"),
                ("apply_global_system_prompt", "ALTER TABLE user ADD COLUMN apply_global_system_prompt BOOLEAN DEFAULT 1"),
                ("apply_auto_system_prompt_notices", "ALTER TABLE user ADD COLUMN apply_auto_system_prompt_notices BOOLEAN DEFAULT 1"),
                ("auto_system_prompt_notices_config", "ALTER TABLE user ADD COLUMN auto_system_prompt_notices_config TEXT"),
            ]
            for column_name, ddl in columns:
                res = conn.execute(text(
                    "SELECT COUNT(*) FROM information_schema.COLUMNS "
                    "WHERE TABLE_SCHEMA=DATABASE() "
                    "AND TABLE_NAME='user' "
                    "AND COLUMN_NAME=:column_name"
                ), {"column_name": column_name}).scalar()
                if not res:
                    conn.execute(text("SET SESSION lock_wait_timeout=1"))
                    conn.execute(text(ddl))
    except Exception:
        pass

def ensure_user_file_creation_columns():
    """Add the create_file tool default / last-used columns to the user table.

    The chat request flow reads these columns on every authenticated User SELECT,
    so they must exist before any request.  Applied unconditionally at startup
    (like the other correctness-critical ensure_* migrations) rather than gated
    behind RUN_SCHEMA_MIGRATIONS.
    """
    try:
        with db.engine.connect() as conn:
            columns = [
                ("default_enable_file_creation", "ALTER TABLE user ADD COLUMN default_enable_file_creation BOOLEAN DEFAULT 1"),
                ("last_enable_file_creation", "ALTER TABLE user ADD COLUMN last_enable_file_creation BOOLEAN DEFAULT 1"),
            ]
            for column_name, ddl in columns:
                res = conn.execute(text(
                    "SELECT COUNT(*) FROM information_schema.COLUMNS "
                    "WHERE TABLE_SCHEMA=DATABASE() "
                    "AND TABLE_NAME='user' "
                    "AND COLUMN_NAME=:column_name"
                ), {"column_name": column_name}).scalar()
                if not res:
                    conn.execute(text("SET SESSION lock_wait_timeout=1"))
                    conn.execute(text(ddl))
            conn.commit()
    except Exception:
        pass

def ensure_user_mcp_enable_columns():
    """Add the MCP default / last-used toggle columns to the user table.

    The chat request flow reads these columns on every authenticated User SELECT
    and on every send, so they must exist before any request.  Applied
    unconditionally at startup (like the other correctness-critical ensure_*
    migrations) rather than gated behind RUN_SCHEMA_MIGRATIONS.
    """
    try:
        with db.engine.connect() as conn:
            columns = [
                ("default_enable_mcp", "ALTER TABLE user ADD COLUMN default_enable_mcp BOOLEAN DEFAULT 1"),
                ("last_enable_mcp", "ALTER TABLE user ADD COLUMN last_enable_mcp BOOLEAN DEFAULT 1"),
            ]
            for column_name, ddl in columns:
                res = conn.execute(text(
                    "SELECT COUNT(*) FROM information_schema.COLUMNS "
                    "WHERE TABLE_SCHEMA=DATABASE() "
                    "AND TABLE_NAME='user' "
                    "AND COLUMN_NAME=:column_name"
                ), {"column_name": column_name}).scalar()
                if not res:
                    conn.execute(text("SET SESSION lock_wait_timeout=1"))
                    conn.execute(text(ddl))
            conn.commit()
    except Exception:
        pass

def ensure_user_gemini_backend_columns():
    try:
        with db.engine.connect() as conn:
            columns = [
                ("gemini_backend", "ALTER TABLE user ADD COLUMN gemini_backend VARCHAR(24) DEFAULT 'gemini_api'"),
                ("gemini_vertex_project", "ALTER TABLE user ADD COLUMN gemini_vertex_project TEXT"),
                ("gemini_vertex_location", "ALTER TABLE user ADD COLUMN gemini_vertex_location VARCHAR(64) DEFAULT 'global'"),
                ("gemini_vertex_credentials_json", "ALTER TABLE user ADD COLUMN gemini_vertex_credentials_json TEXT"),
                ("gemini_free_api_key", "ALTER TABLE user ADD COLUMN gemini_free_api_key TEXT"),
                ("default_gemini_free_tier", "ALTER TABLE user ADD COLUMN default_gemini_free_tier BOOLEAN DEFAULT 0"),
                ("last_gemini_free_tier", "ALTER TABLE user ADD COLUMN last_gemini_free_tier BOOLEAN DEFAULT 0"),
                ("default_gemini_flex", "ALTER TABLE user ADD COLUMN default_gemini_flex BOOLEAN DEFAULT 0"),
                ("last_gemini_flex", "ALTER TABLE user ADD COLUMN last_gemini_flex BOOLEAN DEFAULT 0"),
            ]
            for column_name, ddl in columns:
                res = conn.execute(text(
                    "SELECT COUNT(*) FROM information_schema.COLUMNS "
                    "WHERE TABLE_SCHEMA=DATABASE() "
                    "AND TABLE_NAME='user' "
                    "AND COLUMN_NAME=:column_name"
                ), {"column_name": column_name}).scalar()
                if not res:
                    conn.execute(text("SET SESSION lock_wait_timeout=1"))
                    conn.execute(text(ddl))
            conn.commit()
    except Exception:
        pass

def ensure_user_deepseek_api_key_column():
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='user' "
                "AND COLUMN_NAME='deepseek_api_key'"
            )).scalar()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE user ADD COLUMN deepseek_api_key TEXT"))
    except Exception:
        pass

def ensure_user_kimi_api_key_column():
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='user' "
                "AND COLUMN_NAME='kimi_api_key'"
            )).scalar()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE user ADD COLUMN kimi_api_key TEXT"))
    except Exception:
        pass

def ensure_user_zai_api_key_column():
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='user' "
                "AND COLUMN_NAME='zai_api_key'"
            )).scalar()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE user ADD COLUMN zai_api_key TEXT"))
    except Exception:
        pass

def ensure_user_mistral_api_key_column():
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='user' "
                "AND COLUMN_NAME='mistral_api_key'"
            )).scalar()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE user ADD COLUMN mistral_api_key TEXT"))
    except Exception:
        pass

def ensure_user_ideogram_api_key_column():
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='user' "
                "AND COLUMN_NAME='ideogram_api_key'"
            )).scalar()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE user ADD COLUMN ideogram_api_key TEXT"))
    except Exception:
        pass

def ensure_user_sarashina_api_key_column():
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='user' "
                "AND COLUMN_NAME='sarashina_api_key'"
            )).scalar()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE user ADD COLUMN sarashina_api_key TEXT"))
    except Exception:
        pass

def ensure_user_anthropic_api_key_column():
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='user' "
                "AND COLUMN_NAME='anthropic_api_key'"
            )).scalar()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE user ADD COLUMN anthropic_api_key TEXT"))
    except Exception:
        pass

def ensure_user_2fa_default_columns():
    try:
        with db.engine.connect() as conn:
            columns = [
                ("skip_2fa_on_google_login", "ALTER TABLE user ADD COLUMN skip_2fa_on_google_login BOOLEAN DEFAULT 0"),
                ("default_2fa_method", "ALTER TABLE user ADD COLUMN default_2fa_method VARCHAR(16) DEFAULT 'totp'"),
            ]
            for column_name, ddl in columns:
                res = conn.execute(text(
                    "SELECT COUNT(*) FROM information_schema.COLUMNS "
                    "WHERE TABLE_SCHEMA=DATABASE() "
                    "AND TABLE_NAME='user' "
                    "AND COLUMN_NAME=:column_name"
                ), {"column_name": column_name}).scalar()
                if not res:
                    conn.execute(text("SET SESSION lock_wait_timeout=1"))
                    conn.execute(text(ddl))
    except Exception:
        pass

def ensure_user_admin_api_key_mode_column():
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='user' "
                "AND COLUMN_NAME='admin_api_key_mode'"
            )).scalar()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE user ADD COLUMN admin_api_key_mode VARCHAR(24) DEFAULT 'env_fallback'"))
    except Exception:
        pass

def ensure_user_model_api_keys_column():
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='user' "
                "AND COLUMN_NAME='model_api_keys'"
            )).scalar()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE user ADD COLUMN model_api_keys TEXT"))
    except Exception:
        pass

def ensure_user_temp_chat_timeout_column():
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='user' "
                "AND COLUMN_NAME='temp_chat_timeout_seconds'"
            )).scalar()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text(
                    f"ALTER TABLE user ADD COLUMN temp_chat_timeout_seconds INTEGER DEFAULT {_TEMP_CHAT_DEFAULT_TIMEOUT_SECONDS}"
                ))
    except Exception:
        pass

def ensure_user_compact_prompt_mode_column():
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='user' "
                "AND COLUMN_NAME='compact_prompt_mode'"
            )).scalar()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE user ADD COLUMN compact_prompt_mode BOOLEAN DEFAULT 0"))
    except Exception:
        pass

def ensure_user_minimal_prompt_mode_column():
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='user' "
                "AND COLUMN_NAME='minimal_prompt_mode'"
            )).scalar()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE user ADD COLUMN minimal_prompt_mode BOOLEAN DEFAULT 0"))
    except Exception:
        pass

def ensure_user_branch_include_project_column():
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='user' "
                "AND COLUMN_NAME='branch_include_project'"
            )).scalar()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE user ADD COLUMN branch_include_project BOOLEAN DEFAULT 0"))
    except Exception:
        pass

def ensure_user_voice_studio_ui_column():
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='user' "
                "AND COLUMN_NAME='voice_studio_ui'"
            )).scalar()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE user ADD COLUMN voice_studio_ui BOOLEAN DEFAULT 1"))
    except Exception:
        pass

def ensure_user_math_steps_columns():
    try:
        with db.engine.connect() as conn:
            columns = [
                ("math_steps_enabled", "ALTER TABLE user ADD COLUMN math_steps_enabled BOOLEAN DEFAULT 0"),
                ("math_steps_config", "ALTER TABLE user ADD COLUMN math_steps_config TEXT"),
                ("default_math_steps", "ALTER TABLE user ADD COLUMN default_math_steps BOOLEAN DEFAULT 0"),
            ]
            for column_name, ddl in columns:
                res = conn.execute(text(
                    "SELECT COUNT(*) FROM information_schema.COLUMNS "
                    "WHERE TABLE_SCHEMA=DATABASE() "
                    "AND TABLE_NAME='user' "
                    "AND COLUMN_NAME=:column_name"
                ), {"column_name": column_name}).scalar()
                if not res:
                    conn.execute(text("SET SESSION lock_wait_timeout=1"))
                    conn.execute(text(ddl))
    except Exception:
        pass

def ensure_message_math_steps_state_column():
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME='message' "
                "AND COLUMN_NAME='math_steps_state'"
            )).scalar()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE message ADD COLUMN math_steps_state TEXT"))
    except Exception:
        pass

def ensure_skill_fixed_prompts_column():
    try:
        from sqlalchemy import text
        db.session.execute(text("ALTER TABLE skill ADD COLUMN fixed_prompts_json TEXT"))
        db.session.commit()
        logger.info("Column fixed_prompts_json added to skill table.")
    except Exception:
        db.session.rollback()


def ensure_skill_default_model_column():
    try:
        from sqlalchemy import text
        db.session.execute(text("ALTER TABLE skill ADD COLUMN default_model VARCHAR(64)"))
        db.session.commit()
        logger.info("Column default_model added to skill table.")
    except Exception:
        db.session.rollback()
def ensure_chat_latency_trace_columns():
    try:
        with db.engine.connect() as conn:
            columns = [
                ("client_done_at", "ALTER TABLE chat_latency_trace ADD COLUMN client_done_at DATETIME"),
                ("client_total_latency_ms", "ALTER TABLE chat_latency_trace ADD COLUMN client_total_latency_ms INTEGER"),
            ]
            for column_name, ddl in columns:
                res = conn.execute(text(
                    "SELECT COUNT(*) FROM information_schema.COLUMNS "
                    "WHERE TABLE_SCHEMA=DATABASE() "
                    "AND TABLE_NAME='chat_latency_trace' "
                    "AND COLUMN_NAME=:col"
                ), {"col": column_name}).scalar()
                if not res:
                    conn.execute(text("SET SESSION lock_wait_timeout=1"))
                    conn.execute(text(ddl))
    except Exception:
        pass

def ensure_user_stt_settings_columns():
    try:
        with db.engine.connect() as conn:
            columns = [
                ("mic_transcribe_mode", "ALTER TABLE user ADD COLUMN mic_transcribe_mode VARCHAR(16) DEFAULT 'stt_api'"),
                ("stt_model", "ALTER TABLE user ADD COLUMN stt_model VARCHAR(64)"),
                ("llm_transcribe_prompt", "ALTER TABLE user ADD COLUMN llm_transcribe_prompt TEXT"),
            ]
            for column_name, ddl in columns:
                res = conn.execute(text(
                    "SELECT COUNT(*) FROM information_schema.COLUMNS "
                    "WHERE TABLE_SCHEMA=DATABASE() "
                    "AND TABLE_NAME='user' "
                    "AND COLUMN_NAME=:column_name"
                ), {"column_name": column_name}).scalar()
                if not res:
                    conn.execute(text("SET SESSION lock_wait_timeout=1"))
                    conn.execute(text(ddl))
    except Exception:
        pass

def cleanup_user_temp_system_prompt_columns():
    try:
        with db.engine.connect() as conn:
            for column_name in ("temp_system_prompt", "temp_system_prompt_enabled"):
                res = conn.execute(text(
                    "SELECT COUNT(*) FROM information_schema.COLUMNS "
                    "WHERE TABLE_SCHEMA=DATABASE() "
                    "AND TABLE_NAME='user' "
                    "AND COLUMN_NAME=:column_name"
                ), {"column_name": column_name}).scalar()
                if res:
                    conn.execute(text("SET SESSION lock_wait_timeout=1"))
                    conn.execute(text(f"ALTER TABLE user DROP COLUMN {column_name}"))
    except Exception:
        pass

def ensure_user_debug_settings_columns():
    # Required by every User SELECT, even when optional migrations are disabled.
    _ensure_required_user_flags(('enable_client_debug_log', 'enable_server_diagnostic_log', 'show_header_feedback_button'))
    _ensure_required_user_flags(('server_diagnostic_log_retention_hours',), 'INTEGER DEFAULT 1')


def ensure_bot_evidence_columns():
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text("SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='user' AND TABLE_SCHEMA=DATABASE() AND COLUMN_NAME='bot_evidence'")).fetchone()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE user ADD COLUMN bot_evidence TEXT"))
                conn.commit()
    except Exception:
        pass
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text("SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='ban_appeal' AND TABLE_SCHEMA=DATABASE() AND COLUMN_NAME='evidence'")).fetchone()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE ban_appeal ADD COLUMN evidence TEXT"))
                conn.commit()
    except Exception:
        pass

def ensure_user_cache_settings_columns():
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text("SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='user' AND TABLE_SCHEMA=DATABASE() AND COLUMN_NAME='clear_cache_on_version_update'")).fetchone()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE user ADD COLUMN clear_cache_on_version_update BOOLEAN DEFAULT 0"))
                conn.commit()
    except Exception:
        pass

def ensure_user_default_model_columns():
    try:
        with db.engine.connect() as conn:
            # check default_model
            res = conn.execute(text("SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='user' AND TABLE_SCHEMA=DATABASE() AND COLUMN_NAME='default_model'")).fetchone()
            if not res:
                conn.execute(text("ALTER TABLE user ADD COLUMN default_model VARCHAR(64) DEFAULT 'gemini-3.6-flash'"))
                conn.commit()
            # check last_model
            res = conn.execute(text("SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='user' AND TABLE_SCHEMA=DATABASE() AND COLUMN_NAME='last_model'")).fetchone()
            if not res:
                conn.execute(text("ALTER TABLE user ADD COLUMN last_model VARCHAR(64)"))
                conn.commit()
            # The preview endpoint is retired. Preserve thread-level references
            # for history, but move any remaining user settings to the GA model.
            conn.execute(text(
                "UPDATE user SET default_model='gemini-3.1-flash-lite' "
                "WHERE default_model='gemini-3.1-flash-lite-preview'"
            ))
            conn.execute(text(
                "UPDATE user SET last_model='gemini-3.1-flash-lite' "
                "WHERE last_model='gemini-3.1-flash-lite-preview'"
            ))
            conn.commit()
            # check default_enable_url_context / default_enable_maps
            res = conn.execute(text("SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='user' AND TABLE_SCHEMA=DATABASE() AND COLUMN_NAME='default_enable_url_context'")).fetchone()
            if not res:
                conn.execute(text("ALTER TABLE user ADD COLUMN default_enable_url_context BOOLEAN DEFAULT 0"))
                conn.commit()
            res = conn.execute(text("SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='user' AND TABLE_SCHEMA=DATABASE() AND COLUMN_NAME='default_enable_maps'")).fetchone()
            if not res:
                conn.execute(text("ALTER TABLE user ADD COLUMN default_enable_maps BOOLEAN DEFAULT 0"))
                conn.commit()
            # check last_enable_url_context / last_enable_maps
            res = conn.execute(text("SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='user' AND TABLE_SCHEMA=DATABASE() AND COLUMN_NAME='last_enable_url_context'")).fetchone()
            if not res:
                conn.execute(text("ALTER TABLE user ADD COLUMN last_enable_url_context BOOLEAN DEFAULT 0"))
                conn.commit()
            res = conn.execute(text("SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='user' AND TABLE_SCHEMA=DATABASE() AND COLUMN_NAME='last_enable_maps'")).fetchone()
            if not res:
                conn.execute(text("ALTER TABLE user ADD COLUMN last_enable_maps BOOLEAN DEFAULT 0"))
                conn.commit()
            res = conn.execute(text("SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='user' AND TABLE_SCHEMA=DATABASE() AND COLUMN_NAME='rich_paste_prompt_default'")).fetchone()
            if not res:
                conn.execute(text("ALTER TABLE user ADD COLUMN rich_paste_prompt_default TEXT"))
                conn.commit()
            res = conn.execute(text("SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='user' AND TABLE_SCHEMA=DATABASE() AND COLUMN_NAME='rich_paste_prompt_use_custom_default'")).fetchone()
            if not res:
                conn.execute(text("ALTER TABLE user ADD COLUMN rich_paste_prompt_use_custom_default BOOLEAN DEFAULT 0"))
                conn.commit()
    except Exception as e:
        logger.error(f"Failed to ensure user default model columns: {e}")

def ensure_user_google_columns():
    try:
        with db.engine.connect() as conn:
            # google_id
            res = conn.execute(text("SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='user' AND TABLE_SCHEMA=DATABASE() AND COLUMN_NAME='google_id'")).fetchone()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE user ADD COLUMN google_id VARCHAR(128) UNIQUE"))
                conn.execute(text("ALTER TABLE user ADD INDEX idx_user_google_id (google_id)"))
                conn.commit()
            # google_email
            res = conn.execute(text("SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='user' AND TABLE_SCHEMA=DATABASE() AND COLUMN_NAME='google_email'")).fetchone()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE user ADD COLUMN google_email VARCHAR(128)"))
                conn.commit()
    except Exception:
        pass

def ensure_db_index(table_name, index_name, ddl):
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text(
                "SELECT COUNT(*) FROM information_schema.STATISTICS "
                "WHERE TABLE_SCHEMA=DATABASE() "
                "AND TABLE_NAME=:table_name "
                "AND INDEX_NAME=:index_name"
            ), {
                "table_name": table_name,
                "index_name": index_name
            }).scalar()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text(ddl))
    except Exception:
        pass

def ensure_performance_indexes():
    ensure_db_index(
        "thread",
        "idx_thread_public_id",
        "CREATE INDEX idx_thread_public_id ON thread (public_id)"
    )
    ensure_db_index(
        "thread",
        "idx_thread_user_bookmark_updated",
        "CREATE INDEX idx_thread_user_bookmark_updated ON thread (user_id, is_bookmarked, bookmarked_at, updated_at)"
    )
    ensure_db_index(
        "message",
        "idx_message_thread_ts_id",
        "CREATE INDEX idx_message_thread_ts_id ON message (thread_id, timestamp, id)"
    )
    ensure_db_index(
        "message",
        "idx_message_thread_id",
        "CREATE INDEX idx_message_thread_id ON message (thread_id, id)"
    )

def ensure_user_vision_model_columns():
    try:
        with db.engine.connect() as conn:
            res = conn.execute(text("SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='user' AND TABLE_SCHEMA=DATABASE() AND COLUMN_NAME='default_vision_model'")).fetchone()
            if not res:
                conn.execute(text("SET SESSION lock_wait_timeout=1"))
                conn.execute(text("ALTER TABLE user ADD COLUMN default_vision_model VARCHAR(64) DEFAULT 'gemini-3-flash-preview'"))
                conn.commit()
    except Exception:
        pass

def ensure_batch_job_columns():
    """Add provider/result metadata to the shared Gemini/OpenAI Batch table."""
    columns = [
        ('provider', "ALTER TABLE gemini_batch_job ADD COLUMN provider VARCHAR(24) NOT NULL DEFAULT 'gemini'"),
        ('output_file_id', "ALTER TABLE gemini_batch_job ADD COLUMN output_file_id VARCHAR(255)"),
        ('error_file_id', "ALTER TABLE gemini_batch_job ADD COLUMN error_file_id VARCHAR(255)"),
        ('gemini_free_tier', "ALTER TABLE gemini_batch_job ADD COLUMN gemini_free_tier BOOLEAN DEFAULT 0"),
    ]
    try:
        table_names = set(inspect(db.engine).get_table_names())
        if 'gemini_batch_job' not in table_names:
            return
        with db.engine.connect() as conn:
            for column_name, ddl in columns:
                present = conn.execute(text(
                    "SELECT COUNT(*) FROM information_schema.COLUMNS "
                    "WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='gemini_batch_job' "
                    "AND COLUMN_NAME=:column_name"
                ), {'column_name': column_name}).scalar()
                if present:
                    continue
                try:
                    conn.execute(text("SET SESSION lock_wait_timeout=1"))
                    conn.execute(text(ddl))
                    conn.commit()
                except Exception:
                    conn.rollback()
    except Exception:
        pass


def ensure_project_schema():
    """Ensure Project / ProjectFile tables and Thread project columns exist (SQLite + MySQL)."""
    try:
        with db.engine.begin() as conn:
            insp = inspect(conn)
            tables = set(insp.get_table_names())
            is_mysql = db.engine.dialect.name in ('mysql', 'mariadb')
            if 'thread' in tables:
                t_cols = {c['name'] for c in insp.get_columns('thread')}
                if 'project_id' not in t_cols:
                    if is_mysql:
                        conn.execute(text("SET SESSION lock_wait_timeout=5"))
                    conn.execute(text("ALTER TABLE thread ADD COLUMN project_id INTEGER NULL"))
                if 'include_project_instruction' not in t_cols:
                    if is_mysql:
                        conn.execute(text("SET SESSION lock_wait_timeout=5"))
                    conn.execute(text("ALTER TABLE thread ADD COLUMN include_project_instruction BOOLEAN DEFAULT 1"))
            if 'project' in tables:
                p_cols = {c['name'] for c in insp.get_columns('project')}
                if 'use_vision_for_images' not in p_cols:
                    if is_mysql:
                        conn.execute(text("SET SESSION lock_wait_timeout=5"))
                    conn.execute(text("ALTER TABLE project ADD COLUMN use_vision_for_images BOOLEAN DEFAULT 0"))
                if 'vision_model' not in p_cols:
                    if is_mysql:
                        conn.execute(text("SET SESSION lock_wait_timeout=5"))
                    conn.execute(text("ALTER TABLE project ADD COLUMN vision_model VARCHAR(64) NULL"))
    except Exception as exc:
        logger.warning("ensure_project_schema warning: %s", exc)
    ensure_db_index(
        "thread",
        "idx_thread_project_id",
        "CREATE INDEX idx_thread_project_id ON thread (user_id, project_id, updated_at)"
    )
