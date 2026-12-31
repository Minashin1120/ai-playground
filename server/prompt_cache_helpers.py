"""Shared prompt-caching helpers across providers (OpenAI, Claude, Kimi, Gemini, Grok)."""

_PROMPT_CACHE_ALLOWED_TTLS = (
    '30m', '12h', 'in_memory', '24h', '5m', '15m', '1h', 'implicit',
)

PROMPT_CACHE_AUTO_THRESHOLD_MIN = 1
PROMPT_CACHE_AUTO_THRESHOLD_MAX = 10_000_000
PROMPT_CACHE_CONFIG_DEFAULTS = {
    'auto_enable_enabled': False,
    'auto_enable_threshold': 10000,
}


def normalize_prompt_cache_config(value):
    """Return the clamped per-user PromptCache settings (always a full dict)."""
    raw = value
    if isinstance(value, str):
        try:
            raw = json.loads(value)
        except (TypeError, ValueError):
            raw = None
    if not isinstance(raw, dict):
        raw = {}
    enabled_raw = raw.get('auto_enable_enabled', PROMPT_CACHE_CONFIG_DEFAULTS['auto_enable_enabled'])
    if isinstance(enabled_raw, str):
        enabled = enabled_raw.strip().lower() in ('1', 'true', 'yes', 'on')
    else:
        enabled = bool(enabled_raw)
    thresh_raw = raw.get('auto_enable_threshold', PROMPT_CACHE_CONFIG_DEFAULTS['auto_enable_threshold'])
    try:
        if isinstance(thresh_raw, bool):
            raise ValueError('bool')
        threshold = int(float(thresh_raw))
    except (TypeError, ValueError):
        threshold = PROMPT_CACHE_CONFIG_DEFAULTS['auto_enable_threshold']
    threshold = max(PROMPT_CACHE_AUTO_THRESHOLD_MIN, min(PROMPT_CACHE_AUTO_THRESHOLD_MAX, threshold))
    return {
        'auto_enable_enabled': enabled,
        'auto_enable_threshold': threshold,
    }


def dump_prompt_cache_config(value):
    """Serialize a normalized PromptCache config for storage in the TEXT column."""
    return json.dumps(normalize_prompt_cache_config(value), ensure_ascii=False, separators=(",", ":"))

_OPENAI_24H_ONLY_PREFIXES = (
    'gpt-5.5',
)

_OPENAI_EXTENDED_RETENTION_BASES = (
    'gpt-5.4',
    'gpt-5.2',
    'gpt-5.1',
    'gpt-5.1-codex',
    'gpt-5.1-codex-max',
    'gpt-5.1-codex-mini',
    'gpt-5.1-chat-latest',
    'gpt-5',
    'gpt-5-codex',
    'gpt-4.1',
)

_GEMINI_EXPLICIT_CACHE_EXCLUDED = (
    'image', 'tts', 'transcribe', 'live', 'audio', 'embedding', 'nano-banana',
)


def _normalize_prompt_cache_ttl(raw):
    val = str(raw or '').strip().lower()
    return val if val in _PROMPT_CACHE_ALLOWED_TTLS else ''


def _is_openai_gpt56_or_later(model_key_l):
    m = str(model_key_l or '').strip().lower()
    return m == 'gpt-5.6' or m.startswith('gpt-5.6-') or m == 'gpt-6' or m.startswith('gpt-6.') or m.startswith('gpt-6-')


def _openai_prompt_cache_retention_mode(model_key_l):
    """Return '24h_only', 'in_memory_or_24h', or None per OpenAI official prompt caching docs."""
    m = str(model_key_l or '').strip().lower()
    if not m or _is_openai_gpt56_or_later(m):
        return None
    if m in ('gpt-5.5', 'gpt-5.5-pro') or re.fullmatch(r'gpt-5\.5(?:-pro)?-\d{4}-\d{2}-\d{2}', m):
        return '24h_only'
    for base in _OPENAI_EXTENDED_RETENTION_BASES:
        if m == base or re.fullmatch(re.escape(base) + r'-\d{4}-\d{2}-\d{2}', m):
            return 'in_memory_or_24h'
    return None


def _apply_openai_prompt_cache_kwargs(kwargs, model_key_l, options, is_grok=False):
    """Apply OpenAI / xAI Responses API prompt caching parameters to ``kwargs`` in place.

    Rules:
    - Never auto-enable caching when ``enable_prompt_caching`` is False.
    - On OpenAI GPT-5.6+/6.x with PromptCache OFF, send ``prompt_cache_options: {"mode": "explicit"}``
      (without explicit breakpoints) to prevent unintended automatic 1.25x cache writes.
    - When ON, always send the thread-scoped ``prompt_cache_key`` (never shared across threads/users).
    - Never leak OpenAI-only caching options into Grok (``is_grok=True``) requests.
    """
    enabled = bool((options or {}).get('enable_prompt_caching'))
    cache_key = (options or {}).get('prompt_cache_key')
    ttl = _normalize_prompt_cache_ttl((options or {}).get('prompt_cache_ttl'))
    if is_grok:
        if enabled and cache_key:
            kwargs['prompt_cache_key'] = cache_key
            return f"grok key={cache_key}"
        return None
    if not enabled:
        if _is_openai_gpt56_or_later(model_key_l):
            extra_body = dict(kwargs.get('extra_body') or {})
            extra_body['prompt_cache_options'] = {'mode': 'explicit'}
            kwargs['extra_body'] = extra_body
            return "openai off (mode=explicit)"
        return None
    parts = []
    if cache_key:
        kwargs['prompt_cache_key'] = cache_key
        parts.append(f"key={cache_key}")
    if _is_openai_gpt56_or_later(model_key_l):
        chosen_ttl = '12h' if ttl == '12h' else '30m'
        extra_body = dict(kwargs.get('extra_body') or {})
        extra_body['prompt_cache_options'] = {'mode': 'implicit', 'ttl': chosen_ttl}
        kwargs['extra_body'] = extra_body
        parts.append(f"ttl={chosen_ttl}")
    else:
        mode = _openai_prompt_cache_retention_mode(model_key_l)
        if mode == '24h_only':
            kwargs['prompt_cache_retention'] = '24h'
            parts.append("retention=24h")
        elif mode == 'in_memory_or_24h':
            chosen_ret = 'in_memory' if ttl == 'in_memory' else '24h'
            kwargs['prompt_cache_retention'] = chosen_ret
            parts.append(f"retention={chosen_ret}")
    return "openai " + " ".join(parts) if parts else None


def _claude_prompt_cache_control(options):
    ttl = _normalize_prompt_cache_ttl((options or {}).get('prompt_cache_ttl'))
    if ttl == '1h':
        return {'type': 'ephemeral', 'ttl': '1h'}
    return {'type': 'ephemeral'}


def _kimi_prompt_cache_options(options):
    ttl = _normalize_prompt_cache_ttl((options or {}).get('prompt_cache_ttl'))
    return {'mode': 'implicit', 'ttl': '1h' if ttl == '1h' else '5m'}


def _append_dynamic_system_notice(options, notice, dedup_substring=None, case_insensitive=False):
    """Append a toggleable/state-dependent notice after the stable system prompt prefix.

    Keeps the stable system prompt at the start for all providers so toggling search,
    Python, skills, or project files preserves the cached stable prefix.
    """
    text = str(notice or '').strip()
    if not text or not isinstance(options, dict):
        return False
    curr = str(options.get('system_prompt') or '')
    needle = str(dedup_substring if dedup_substring is not None else text).strip()
    if needle:
        if case_insensitive:
            if needle.lower() in curr.lower():
                return False
        elif needle in curr:
            return False
    if 'system_prompt_stable' not in options:
        options['system_prompt_stable'] = curr.strip()
    dyn = options.get('system_prompt_dynamic_parts')
    if not isinstance(dyn, list):
        dyn = []
        options['system_prompt_dynamic_parts'] = dyn
    dyn.append(text)
    options['system_prompt'] = f"{curr}\n\n{text}".strip() if curr.strip() else text
    return True


def _split_system_prompt_layers(options, extra_dynamic=None):
    """Return ``(stable_text, dynamic_text)`` preserving stable prefix ordering."""
    opts = options if isinstance(options, dict) else {}
    full = str(opts.get('system_prompt') or '').strip()
    has_split = 'system_prompt_stable' in opts
    stable = str(opts.get('system_prompt_stable') or '').strip() if has_split else full
    dyn_parts = [str(p).strip() for p in (opts.get('system_prompt_dynamic_parts') or []) if str(p or '').strip()]
    if extra_dynamic:
        extra = str(extra_dynamic).strip()
        if extra and extra not in dyn_parts and extra not in stable:
            dyn_parts.append(extra)
    dynamic = "\n\n".join(dyn_parts).strip()
    if not has_split and extra_dynamic and dynamic:
        return stable, dynamic
    if has_split:
        return stable, dynamic
    return full, ''


def _is_gemini_4_model(model_key_l):
    m = str(model_key_l or '').strip().lower()
    return m.startswith('gemini-4') or m in (
        'gemini-neon', 'gemini-carbon', 'gemini-helium', 'gemini-hydrogen', 'gemini-argon',
    )


def _is_gemini_explicit_cache_model(model_key_l):
    m = str(model_key_l or '').strip().lower()
    if not m or _is_gemini_4_model(m):
        return False
    if not (m.startswith('gemini-3') or m.startswith('gemini-2.5')):
        return False
    return not any(tok in m for tok in _GEMINI_EXPLICIT_CACHE_EXCLUDED)


def _gemini_explicit_cache_ttl_seconds(raw_ttl):
    ttl = _normalize_prompt_cache_ttl(raw_ttl)
    return {'5m': 300, '15m': 900, '1h': 3600}.get(ttl)


def _gemini_explicit_cache_min_tokens(model_key_l):
    m = str(model_key_l or '').strip().lower()
    return 2048 if m.startswith('gemini-2.5') else 4096


def _gemini_explicit_cache_redis_key(prompt_cache_key):
    return f"gemini_explicit_cache:{prompt_cache_key}"


def _apply_gemini4_cache_opt_out(conf, model_key_l, options, log_fn=None):
    """Opt out of Gemini 4 paid cache writes when PromptCache is OFF."""
    if not _is_gemini_4_model(model_key_l):
        return False
    if (options or {}).get('enable_prompt_caching'):
        return False
    try:
        if hasattr(types, 'RequestCacheControl'):
            mode_enum = getattr(types, 'RequestCacheControlMode', None)
            mode_val = getattr(mode_enum, 'OFF', 'OFF') if mode_enum is not None else 'OFF'
            conf['cache_control'] = types.RequestCacheControl(mode=mode_val)
        else:
            existing = conf.get('http_options')
            extra = {}
            kwargs = {}
            if existing is not None:
                if isinstance(existing, dict):
                    kwargs = dict(existing)
                    extra = dict(kwargs.get('extra_body') or {})
                else:
                    for field in ('base_url', 'api_version', 'headers', 'timeout'):
                        val = getattr(existing, field, None)
                        if val is not None:
                            kwargs[field] = val
                    extra = dict(getattr(existing, 'extra_body', None) or {})
            extra['cacheControl'] = {'mode': 'OFF'}
            kwargs['extra_body'] = extra
            conf['http_options'] = types.HttpOptions(**kwargs)
        if log_fn:
            log_fn("Gemini 4 PromptCache OFF: cacheControl.mode=OFF applied")
        return True
    except Exception as exc:
        if log_fn:
            log_fn(f"Gemini 4 cacheControl opt-out skipped: {exc}")
        return False


def _serialize_gemini_prefix_for_hash(model_key, system_instruction, tools, prefix_contents):
    h = hashlib.sha256()
    h.update(str(model_key or '').encode('utf-8'))
    h.update(b'\0')
    h.update(str(system_instruction or '').encode('utf-8'))
    h.update(b'\0')
    for t in (tools or []):
        if hasattr(t, 'model_dump_json'):
            h.update(t.model_dump_json().encode('utf-8', errors='ignore'))
        else:
            h.update(repr(t).encode('utf-8', errors='ignore'))
        h.update(b'\0')
    for c in (prefix_contents or []):
        if hasattr(c, 'model_dump_json'):
            h.update(c.model_dump_json().encode('utf-8', errors='ignore'))
        else:
            h.update(repr(c).encode('utf-8', errors='ignore'))
        h.update(b'\0')
    return h.hexdigest()


def _estimate_gemini_prefix_tokens(model_key, system_instruction, prefix_contents):
    total = count_tokens(str(system_instruction or ''), model_key) if system_instruction else 0
    for c in (prefix_contents or []):
        parts = getattr(c, 'parts', None) or []
        for p in parts:
            txt = getattr(p, 'text', None)
            if txt:
                total += count_tokens(str(txt), model_key)
            elif getattr(p, 'inline_data', None) is not None or getattr(p, 'file_data', None) is not None:
                total += 1024
    return total


def _maybe_apply_gemini_explicit_cache(client, model_key, conf, prefix_contents, options, log_fn=None, usage_ledger=None):
    """Create or reuse a thread-scoped Gemini 3/2.5 explicit cache when requested.

    Returns ``(applied: bool, cache_name: str | None)``.
    Mutates ``conf`` on success: moves ``system_instruction``/``tools``/``tool_config``
    into the explicit cache and sets ``conf['cached_content'] = cache_name``.
    """
    opts = options if isinstance(options, dict) else {}
    if not opts.get('enable_prompt_caching'):
        return False, None
    if opts.get('gemini_free_tier'):
        return False, None
    model_l = str(model_key or '').strip().lower()
    if not _is_gemini_explicit_cache_model(model_l):
        return False, None
    ttl_sec = _gemini_explicit_cache_ttl_seconds(opts.get('prompt_cache_ttl'))
    if not ttl_sec:
        return False, None
    cache_key = str(opts.get('prompt_cache_key') or '').strip()
    if not cache_key:
        return False, None
    sys_inst = conf.get('system_instruction')
    tools = conf.get('tools')
    tool_config = conf.get('tool_config')
    if not sys_inst and not prefix_contents:
        return False, None
    # Function tools with Python callables cannot be reliably serialized into cachedContents.
    if any(callable(t) for t in (tools or [])):
        if log_fn:
            log_fn("Gemini explicit cache skipped: callable function tools present")
        return False, None
    min_tokens = _gemini_explicit_cache_min_tokens(model_l)
    est_tokens = _estimate_gemini_prefix_tokens(model_key, sys_inst, prefix_contents)
    if est_tokens < min_tokens:
        if log_fn:
            log_fn(f"Gemini explicit cache skipped: est_tokens={est_tokens} < min={min_tokens}")
        return False, None
    prefix_hash = _serialize_gemini_prefix_for_hash(model_key, sys_inst, tools, prefix_contents)
    redis_key = _gemini_explicit_cache_redis_key(cache_key)
    now_ts = time.time()
    cached_meta = None
    try:
        raw_saved = r.get(redis_key)
        if raw_saved:
            cached_meta = json.loads(raw_saved.decode('utf-8'))
    except Exception:
        cached_meta = None
    if (
        isinstance(cached_meta, dict)
        and cached_meta.get('name')
        and cached_meta.get('model') == model_key
        and cached_meta.get('prefix_hash') == prefix_hash
        and float(cached_meta.get('expires_at') or 0) > now_ts + 15
    ):
        cache_name = cached_meta['name']
        conf.pop('system_instruction', None)
        conf.pop('tools', None)
        conf.pop('tool_config', None)
        conf['cached_content'] = cache_name
        if log_fn:
            log_fn(f"Gemini explicit cache reused: key={cache_key} ttl={ttl_sec}s")
        return True, cache_name
    try:
        create_kwargs = {'ttl': f"{int(ttl_sec)}s"}
        if sys_inst:
            create_kwargs['system_instruction'] = sys_inst
        if tools:
            create_kwargs['tools'] = tools
        if tool_config is not None:
            create_kwargs['tool_config'] = tool_config
        if prefix_contents:
            create_kwargs['contents'] = list(prefix_contents)
        created = client.caches.create(
            model=model_key,
            config=types.CreateCachedContentConfig(**create_kwargs),
        )
        cache_name = getattr(created, 'name', None)
        if not cache_name:
            return False, None
        usage_meta = getattr(created, 'usage_metadata', None)
        stored_tokens = _usage_value(usage_meta, 'total_token_count', 'totalTokenCount') if usage_meta is not None else None
        if stored_tokens is None:
            stored_tokens = est_tokens
        meta_payload = {
            'name': cache_name,
            'model': model_key,
            'prefix_hash': prefix_hash,
            'ttl_seconds': int(ttl_sec),
            'tokens': int(stored_tokens),
            'expires_at': now_ts + int(ttl_sec),
        }
        try:
            r.setex(redis_key, max(60, int(ttl_sec)), json.dumps(meta_payload, ensure_ascii=False))
        except Exception:
            pass
        if usage_ledger is not None:
            storage_call = usage_ledger.begin(model_key, 'google')
            storage_call.record['explicit_cache'] = True
            storage_call.record['cache_storage_tokens'] = int(stored_tokens)
            storage_call.record['cache_storage_ttl_seconds'] = int(ttl_sec)
            storage_call.finished = True
        conf.pop('system_instruction', None)
        conf.pop('tools', None)
        conf.pop('tool_config', None)
        conf['cached_content'] = cache_name
        if log_fn:
            log_fn(
                f"Gemini explicit cache created: key={cache_key} ttl={ttl_sec}s "
                f"tokens={stored_tokens}"
            )
        return True, cache_name
    except Exception as exc:
        if log_fn:
            log_fn(f"Gemini explicit cache fallback to implicit: {str(exc)[:160]}")
        return False, None


def _delete_thread_gemini_explicit_cache(thread, user=None):
    """Best-effort delete a thread's active Gemini explicit cache when PromptCache is cleared."""
    try:
        cache_key = _thread_prompt_cache_key(thread)
        redis_key = _gemini_explicit_cache_redis_key(cache_key)
        raw_saved = r.get(redis_key)
        if not raw_saved:
            return False
        try:
            r.delete(redis_key)
        except Exception:
            pass
        meta = json.loads(raw_saved.decode('utf-8'))
        cache_name = meta.get('name') if isinstance(meta, dict) else None
        model_key = meta.get('model') if isinstance(meta, dict) else None
        if not cache_name or user is None:
            return False
        resolved = _resolve_chat_model_auth(user, model_key or 'gemini-3.8-flash', gemini_free_tier=False)
        api_key = resolved.get('api_key')
        if not api_key:
            return False
        client = _get_gemini_client(api_key)
        client.caches.delete(name=cache_name)
        log_force(f"Gemini explicit cache deleted for cleared thread key={cache_key}")
        return True
    except Exception as exc:
        log_force(f"Gemini explicit cache delete skipped: {str(exc)[:140]}")
        return False
