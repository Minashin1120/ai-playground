"""Sarashina API branch of `background_chat_task`.

Handles all 9 Sarashina models:
- Chat / Thinking: sarashina3.2-mini-thinking, sarashina3.2v-nano-thinking, sarashina3-nano
- Guard (Moderation): sarashina3-guard
- Embeddings: sarashina3-embedding
- Rerank: sarashina3-rerank
- Translate: sarashina3.2-translate
- Speech Synthesis (TTS): sarashina3.2-tts
- Speech Recognition (ASR): sarashina3.2-asr

Module-level helpers are resolved through the `app` namespace because `app.py`
execs every server part into one module.
"""

BACKGROUND_STREAM_EARLY_RETURN = object()


def _sarashina_reasoning_effort(req_effort):
    eff = str(req_effort or "").strip().lower()
    if eff in ("low", "medium", "high"):
        return eff
    if eff in ("minimal", "none"):
        return "low"
    if eff in ("xhigh", "max"):
        return "high"
    return "medium"


def _sarashina_stream_embedding(local):
    _mark_provider_request_started = local.get("_mark_provider_request_started")
    api_keys = local.get("api_keys") or {}
    final_message_text = local.get("final_message_text") or ""
    full_res = local.get("full_res") or ""
    model_key = local.get("model_key")
    options = local.get("options") or {}
    pub = local.get("pub")

    api_key = api_keys.get("sarashina")
    if not api_key:
        pub("error", "Sarashina API Key is not configured.")
        return BACKGROUND_STREAM_EARLY_RETURN
    if not final_message_text.strip():
        pub("error", "Sarashina3 embedding: ベクトル化するテキストを入力してください。")
        return BACKGROUND_STREAM_EARLY_RETURN

    task_type = str(options.get("sarashina_embedding_task_type") or "RETRIEVAL_QUERY").strip().upper()
    if task_type not in SARASHINA_EMBEDDING_TASK_TYPES:
        task_type = "RETRIEVAL_QUERY"

    _mark_provider_request_started()
    log_force(f"Sarashina Embeddings request: model={model_key} task_type={task_type}")
    data = _sarashina_embeddings_request(
        api_key, final_message_text, task_type=task_type, model_id=model_key
    )
    items = data.get("data") or []
    values = items[0].get("embedding") if items and isinstance(items[0], dict) else None
    if not isinstance(values, list) or not values:
        pub("error", "Sarashina3 embedding からベクトルが返されませんでした。")
        return BACKGROUND_STREAM_EARLY_RETURN

    dims = len(values)
    preview = ", ".join(f"{float(v):.6f}" for v in values[:12])
    usage_obj = data.get("usage") or {}
    prompt_tokens = usage_obj.get("prompt_tokens")
    if prompt_tokens is None:
        prompt_tokens = count_tokens_for_display(final_message_text, model_key)

    out = (
        f"**Sarashina3 Embedding**\n\n"
        f"- Task Type: `{task_type}`\n"
        f"- 次元数: **{dims}**\n"
        f"- 入力トークン数: **{prompt_tokens}**\n"
        f"- 先頭12次元: `[{preview}{', ...' if dims > 12 else ''}]`\n\n"
        f"*入力テキストの埋め込みベクトルを生成しました（未正規化ベクトル。類似度計算にはコサイン類似度を使用してください）。*"
    )
    pub("content", out)
    full_res += out
    _record_direct_usage(
        model_key,
        "sarashina",
        input_tokens=int(prompt_tokens or 0),
        output_tokens=0,
    )
    return full_res


def _sarashina_stream_rerank(local):
    _mark_provider_request_started = local.get("_mark_provider_request_started")
    api_keys = local.get("api_keys") or {}
    final_message_text = local.get("final_message_text") or ""
    full_res = local.get("full_res") or ""
    loaded_files = local.get("loaded_files") or []
    model_key = local.get("model_key")
    options = local.get("options") or {}
    pub = local.get("pub")

    api_key = api_keys.get("sarashina")
    if not api_key:
        pub("error", "Sarashina API Key is not configured.")
        return BACKGROUND_STREAM_EARLY_RETURN

    query, docs = _sarashina_parse_rerank_input(final_message_text, options, loaded_files)
    if not query:
        pub("error", "Sarashina3 rerank: クエリ（検索文）を入力してください。")
        return BACKGROUND_STREAM_EARLY_RETURN
    if not docs:
        pub(
            "error",
            "Sarashina3 rerank: リランキング対象の文書を1〜20件指定してください（オプション欄に1行ずつ入力するか、`---` 区切り、またはテキストファイルを添付してください）。",
        )
        return BACKGROUND_STREAM_EARLY_RETURN

    task_type = str(options.get("sarashina_rerank_task_type") or "GENERAL_RETRIEVAL").strip().upper()
    if task_type not in SARASHINA_RERANK_TASK_TYPES:
        task_type = "GENERAL_RETRIEVAL"
    query_instruction = str(options.get("sarashina_rerank_instruction") or "").strip()

    _mark_provider_request_started()
    log_force(f"Sarashina Rerank request: model={model_key} task_type={task_type} docs={len(docs)}")
    data = _sarashina_rerank_request(
        api_key,
        query,
        docs,
        task_type=task_type,
        query_instruction=query_instruction,
        model_id=model_key,
    )
    items = data.get("data") or []
    results = items[0].get("result") if items and isinstance(items[0], dict) else []
    usage_obj = data.get("usage") or {}
    prompt_tokens = usage_obj.get("prompt_tokens")

    lines = [
        "**Sarashina3 Rerank 結果**\n",
        f"- Task Type: `{task_type}`",
        f"- クエリ: {query}",
        f"- 対象文書数: **{len(docs)}**",
    ]
    if task_type == "CUSTOMIZE" and query_instruction:
        lines.append(f"- カスタム指示: {query_instruction}")
    lines.append("")
    lines.append("| 順位 | 文書ID | スコア | 内容プレビュー |")
    lines.append("|---:|---:|---:|---|")
    for rank, item in enumerate(results or [], start=1):
        doc_id = int(item.get("document_id", 0))
        score = float(item.get("score", 0.0))
        doc_text = docs[doc_id] if 0 <= doc_id < len(docs) else ""
        preview = doc_text.replace("\n", " ").replace("|", "\\|")
        if len(preview) > 120:
            preview = preview[:120] + "…"
        lines.append(f"| {rank} | #{doc_id + 1} | `{score:.6f}` | {preview} |")

    out = "\n".join(lines)
    pub("content", out)
    full_res += out
    _record_direct_usage(
        model_key,
        "sarashina",
        input_tokens=int(prompt_tokens or 0),
        output_tokens=0,
    )
    return full_res


def _sarashina_stream_translate(local):
    _mark_provider_request_started = local.get("_mark_provider_request_started")
    api_keys = local.get("api_keys") or {}
    final_message_text = local.get("final_message_text") or ""
    full_res = local.get("full_res") or ""
    loaded_files = local.get("loaded_files") or []
    model_key = local.get("model_key")
    options = local.get("options") or {}
    pub = local.get("pub")

    api_key = api_keys.get("sarashina")
    if not api_key:
        pub("error", "Sarashina API Key is not configured.")
        return BACKGROUND_STREAM_EARLY_RETURN

    text_to_translate = final_message_text
    for fi in loaded_files:
        if fi.get("text") and str(fi.get("text")).strip():
            text_to_translate = (text_to_translate + "\n\n" if text_to_translate.strip() else "") + str(fi["text"])

    if not text_to_translate.strip():
        pub("error", "Sarashina3.2 translate: 翻訳するテキストを入力してください。")
        return BACKGROUND_STREAM_EARLY_RETURN

    source_lang = str(options.get("sarashina_translate_source") or "").strip().lower()
    target_lang = str(options.get("sarashina_translate_target") or "").strip().lower()
    style = str(options.get("sarashina_translate_style") or "auto").strip().lower()

    _mark_provider_request_started()
    log_force(f"Sarashina Translate request: source={source_lang or 'auto'} target={target_lang or 'auto'} style={style}")
    res = _sarashina_translate_request(
        api_key,
        text_to_translate,
        source_lang=source_lang,
        target_lang=target_lang,
        style=style,
    )
    translated = res.get("translated_text") or ""
    pub("content", translated)
    full_res += translated
    _record_direct_usage(
        model_key,
        "sarashina",
        characters=len(text_to_translate),
    )
    return full_res


def _sarashina_stream_tts(local):
    _mark_provider_request_started = local.get("_mark_provider_request_started")
    api_keys = local.get("api_keys") or {}
    final_message_text = local.get("final_message_text") or ""
    full_res = local.get("full_res") or ""
    generated_images = local.get("generated_images")
    model_key = local.get("model_key")
    options = local.get("options") or {}
    pub = local.get("pub")
    user_config = local.get("user_config") or {}
    user_id = local.get("user_id")

    api_key = api_keys.get("sarashina")
    if not api_key:
        pub("error", "Sarashina API Key is not configured.")
        return BACKGROUND_STREAM_EARLY_RETURN

    voice = str(options.get("tts_voice") or "ja_f_1").strip()
    if voice not in SARASHINA_TTS_VOICES:
        voice = "ja_f_1"
    resp_fmt = str(options.get("sarashina_tts_format") or "wav").strip().lower()
    if resp_fmt not in SARASHINA_TTS_FORMATS:
        resp_fmt = "wav"
    speed = options.get("tts_speed")
    seed = options.get("sarashina_tts_seed")

    pub("content", "**Processing Audio Generation...**\n")
    _mark_provider_request_started()
    log_force(f"Sarashina TTS request: voice={voice} format={resp_fmt}")
    raw_audio, actual_fmt = _sarashina_tts_request(
        api_key,
        final_message_text,
        voice=voice,
        response_format=resp_fmt,
        speed=speed,
        seed=seed,
        model_id=model_key,
    )

    if actual_fmt == "pcm":
        audio_bytes = _pcm_to_wav_bytes(raw_audio, rate=24000)
        ext = "wav"
    elif actual_fmt == "opus":
        audio_bytes = raw_audio
        ext = "ogg"
    else:
        audio_bytes = raw_audio
        ext = actual_fmt

    speech_file_name = f"speech_{int(time.time())}_{os.urandom(4).hex()}.{ext}"
    _save_user_generated_bytes(
        user_id, audio_bytes, speech_file_name, user_config.get("enable_e2ee")
    )
    audio_url = f"/files/{user_id}/{speech_file_name}"
    audio_tag = f'\n<audio controls src="{audio_url}" class="w-full mt-2"></audio>\n'
    full_res += audio_tag
    pub("content", audio_tag)
    if isinstance(generated_images, list):
        generated_images.append(f"{user_id}/{speech_file_name}")
    _record_direct_usage(
        model_key,
        "sarashina",
        characters=len(final_message_text or ""),
    )
    return full_res


def _sarashina_stream_asr(local):
    _mark_provider_request_started = local.get("_mark_provider_request_started")
    api_keys = local.get("api_keys") or {}
    final_message_text = local.get("final_message_text") or ""
    full_res = local.get("full_res") or ""
    loaded_files = local.get("loaded_files") or []
    model_key = local.get("model_key")
    options = local.get("options") or {}
    pub = local.get("pub")

    api_key = api_keys.get("sarashina")
    if not api_key:
        pub("error", "Sarashina API Key is not configured.")
        return BACKGROUND_STREAM_EARLY_RETURN

    audio_fi = next(
        (
            fi for fi in loaded_files
            if fi.get("bytes") and str(fi.get("mime", "")).startswith("audio/")
        ),
        None,
    )
    if not audio_fi:
        pub("error", "Sarashina3.2 ASR: 文字起こしには音声ファイル（WAV/MP3/M4A/OGG/WebM等、60秒以内）を添付してください。")
        return BACKGROUND_STREAM_EARLY_RETURN

    audio_name = audio_fi.get("name") or "audio.wav"
    wav_bytes, est_duration = _sarashina_audio_to_16k_wav(audio_fi["bytes"], filename=audio_name)

    resp_fmt = str(options.get("sarashina_asr_response_format") or "verbose_json").strip().lower()
    if resp_fmt not in SARASHINA_ASR_RESPONSE_FORMATS:
        resp_fmt = "verbose_json"
    keywords = str(options.get("sarashina_asr_keywords") or "").strip()
    if not keywords and final_message_text.strip():
        # Allow user to pass keywords directly in the prompt box when attaching audio
        keywords = final_message_text.strip()
    biasing_threshold = options.get("sarashina_asr_biasing_threshold")

    _mark_provider_request_started()
    log_force(f"Sarashina ASR request: file={audio_name} dur={est_duration:.2f}s fmt={resp_fmt}")
    res = _sarashina_asr_request(
        api_key,
        wav_bytes,
        filename=audio_name,
        response_format=resp_fmt,
        keywords=keywords,
        biasing_threshold=biasing_threshold,
        model_id=model_key,
    )
    transcript = res.get("text") or ""
    out = transcript
    if resp_fmt == "verbose_json":
        meta_parts = []
        if res.get("language"):
            meta_parts.append(f"言語: `{res['language']}`")
        if res.get("duration") is not None:
            meta_parts.append(f"長さ: `{float(res['duration']):.2f}秒`")
        if res.get("fingerprint"):
            meta_parts.append(f"Fingerprint: `{res['fingerprint']}`")
        if meta_parts:
            out = (out + "\n\n" if out else "") + "---\n" + " / ".join(meta_parts)

    if not out:
        out = "（音声からテキストが検出されませんでした）"
    pub("content", out)
    full_res += out
    dur_ms = int(round((float(res.get("duration") or est_duration or 0.0)) * 1000))
    _record_direct_usage(
        model_key,
        "sarashina",
        duration_ms=dur_ms,
        audio_in_ms=dur_ms,
    )
    return full_res


def background_stream_sarashina(local):
    """Run the Sarashina branch and return the values the stream tail needs."""
    _auto_notice_text = local.get("_auto_notice_text")
    _execute_project_file_tool = local.get("_execute_project_file_tool")
    _execute_skill_tool = local.get("_execute_skill_tool")
    _mark_provider_request_started = local.get("_mark_provider_request_started")
    _project_files_tool_enabled = local.get("_project_files_tool_enabled")
    _refresh_pending_job = local.get("_refresh_pending_job")
    _skills_tool_enabled = local.get("_skills_tool_enabled")
    api_keys = local.get("api_keys") or {}
    check_stop = local.get("check_stop")
    final_message_text = local.get("final_message_text") or ""
    final_openai_usage = local.get("final_openai_usage")
    full_res = local.get("full_res") or ""
    history = local.get("history") or []
    job_id = local.get("job_id")
    loaded_files = local.get("loaded_files") or []
    m = local.get("m")
    model_key = local.get("model_key")
    model_key_l = local.get("model_key_l") or str(model_key or "").lower()
    o_client = local.get("o_client")
    options = local.get("options") or {}
    pub = local.get("pub")
    req_reasoning_effort = local.get("req_reasoning_effort")
    search_used = local.get("search_used")
    signature_parts = local.get("signature_parts")
    thought_accumulated = local.get("thought_accumulated") or ""
    usage = local.get("usage")

    try:
        if check_stop():
            return BACKGROUND_STREAM_EARLY_RETURN

        if is_sarashina_embedding_model_key(model_key_l):
            res = _sarashina_stream_embedding(local)
            if res is BACKGROUND_STREAM_EARLY_RETURN:
                return BACKGROUND_STREAM_EARLY_RETURN
            return (res, m, search_used, thought_accumulated, usage, final_openai_usage)

        if is_sarashina_rerank_model_key(model_key_l):
            res = _sarashina_stream_rerank(local)
            if res is BACKGROUND_STREAM_EARLY_RETURN:
                return BACKGROUND_STREAM_EARLY_RETURN
            return (res, m, search_used, thought_accumulated, usage, final_openai_usage)

        if is_sarashina_translate_model_key(model_key_l):
            res = _sarashina_stream_translate(local)
            if res is BACKGROUND_STREAM_EARLY_RETURN:
                return BACKGROUND_STREAM_EARLY_RETURN
            return (res, m, search_used, thought_accumulated, usage, final_openai_usage)

        if is_sarashina_tts_model_key(model_key_l):
            res = _sarashina_stream_tts(local)
            if res is BACKGROUND_STREAM_EARLY_RETURN:
                return BACKGROUND_STREAM_EARLY_RETURN
            return (res, m, search_used, thought_accumulated, usage, final_openai_usage)

        if is_sarashina_asr_model_key(model_key_l):
            res = _sarashina_stream_asr(local)
            if res is BACKGROUND_STREAM_EARLY_RETURN:
                return BACKGROUND_STREAM_EARLY_RETURN
            return (res, m, search_used, thought_accumulated, usage, final_openai_usage)

        # Chat Completions models:
        # sarashina3.2-mini-thinking, sarashina3.2v-nano-thinking, sarashina3-nano, sarashina3-guard
        log_force(f"Routing: Sarashina Chat Completions Branch ({model_key})")
        is_thinking = is_sarashina_thinking_model_key(model_key_l)
        is_vision = is_sarashina_vision_model_key(model_key_l)
        is_guard = is_sarashina_guard_model_key(model_key_l)
        supports_tools = is_sarashina_tool_model_key(model_key_l)

        messages = []
        sys_prompt = options.get("system_prompt") or ""
        if sys_prompt and not is_guard:
            messages.append({"role": "system", "content": sys_prompt})

        for hist_m in history:
            msg_item = {"role": hist_m["role"], "content": hist_m["content"]}
            if is_thinking and hist_m.get("role") == "assistant":
                enc_reasoning = _sarashina_extract_reasoning_signature(hist_m.get("signature"))
                if enc_reasoning:
                    msg_item["reasoning"] = enc_reasoning
            messages.append(msg_item)

        user_text = final_message_text
        image_files = [
            fi for fi in loaded_files
            if fi.get("bytes") and str(fi.get("mime", "")).startswith("image/")
        ]
        for fi in loaded_files:
            if fi.get("text") and not (fi.get("bytes") and str(fi.get("mime", "")).startswith("image/")):
                user_text += f"\n\n[File: {fi.get('send_name') or fi.get('name') or 'file'}]\n{fi['text']}"

        if image_files and is_vision:
            if len(image_files) > 1:
                pub("error", "sarashina3.2v-nano-thinking は1回のリクエストにつき画像を1枚までしか添付できません。")
                return BACKGROUND_STREAM_EARLY_RETURN
            img_fi = image_files[0]
            data_url = _sarashina_prepare_vision_image(img_fi["bytes"], img_fi.get("mime") or "image/png")
            user_parts = []
            if user_text.strip():
                user_parts.append({"type": "text", "text": user_text})
            user_parts.append({"type": "image_url", "image_url": {"url": data_url}})
            messages.append({"role": "user", "content": user_parts})
        elif image_files and not is_vision:
            vision_model = (options.get("image_vision_model") or "").strip()
            analysis_prompt = _auto_notice_text("image_analysis") or DEFAULT_IMAGE_ANALYSIS_PROMPT
            if not vision_model:
                pub(
                    "error",
                    f"{model_key} は画像入力に非対応です。画像を扱うには sarashina3.2v-nano-thinking を選択するか、設定でデフォルトVisionモデルを指定してください。",
                )
                return BACKGROUND_STREAM_EARLY_RETURN
            pub("status", "画像を vision model で解析中...")
            analysis_texts = []
            for idx, fi in enumerate(image_files):
                pub("image_analysis", f"画像 {idx + 1}/{len(image_files)} 解析中...")
                if check_stop():
                    return BACKGROUND_STREAM_EARLY_RETURN
                analysis_result = _analyze_image_with_vision_model(
                    vision_model,
                    fi.get("bytes"),
                    str(fi.get("mime", "image/png")),
                    analysis_prompt,
                    api_keys,
                )
                if analysis_result:
                    analysis_texts.append(f"--- Image {idx + 1} ---\n{analysis_result}")
                    pub("image_analysis", f"画像 {idx + 1}/{len(image_files)} 解析完了")
                else:
                    pub("image_analysis", f"画像 {idx + 1}/{len(image_files)} 解析失敗")
                if check_stop():
                    return BACKGROUND_STREAM_EARLY_RETURN
            if analysis_texts:
                analysis_block = (
                    "The user attached the following image(s). Detailed descriptions are provided below:\n\n"
                    + "\n\n".join(analysis_texts)
                )
                if user_text.strip():
                    messages.append({"role": "system", "content": analysis_block})
                else:
                    user_text = analysis_block
                pub("image_analysis", f"全{len(analysis_texts)}枚の画像解析完了。Sarashina で応答生成中...")
            else:
                pub("error", "画像の解析に失敗しました。Vision Model の API 設定を確認してください。")
                return BACKGROUND_STREAM_EARLY_RETURN
            messages.append({"role": "user", "content": user_text})
        else:
            if not user_text.strip():
                pub("error", "Sarashina への入力が空です。")
                return BACKGROUND_STREAM_EARLY_RETURN
            messages.append({"role": "user", "content": user_text})

        req_kwargs = {
            "model": model_key,
            "messages": messages,
            "stream": True,
        }
        if is_thinking:
            req_kwargs["reasoning_effort"] = _sarashina_reasoning_effort(req_reasoning_effort)

        # Optional documented sampling / generation parameters
        temp_val = clamp_float(options.get("temperature"), 0.0, 2.0)
        if temp_val is not None:
            req_kwargs["temperature"] = temp_val
        top_p_val = clamp_float(options.get("top_p"), 0.01, 1.0)
        if top_p_val is not None:
            req_kwargs["top_p"] = top_p_val
        freq_val = clamp_float(options.get("frequency_penalty"), -2.0, 2.0)
        if freq_val is not None:
            req_kwargs["frequency_penalty"] = freq_val
        pres_val = clamp_float(options.get("presence_penalty"), -2.0, 2.0)
        if pres_val is not None:
            req_kwargs["presence_penalty"] = pres_val
        max_tok_cap = 32768 if is_thinking else 8000
        raw_max_tok = options.get("max_output_tokens") or options.get("max_completion_tokens")
        if raw_max_tok is not None and str(raw_max_tok).strip() != "":
            try:
                mt = max(1, min(max_tok_cap, int(raw_max_tok)))
                req_kwargs["max_completion_tokens"] = mt
            except (TypeError, ValueError):
                pass
        extra_body = {}
        rep_val = clamp_float(options.get("repetition_penalty"), 0.01, 10.0)
        if rep_val is not None:
            extra_body["repetition_penalty"] = rep_val
        raw_top_k = options.get("top_k")
        if raw_top_k is not None and str(raw_top_k).strip() != "":
            try:
                tk = int(raw_top_k)
                if tk >= -1:
                    extra_body["top_k"] = tk
            except (TypeError, ValueError):
                pass
        if extra_body:
            req_kwargs["extra_body"] = extra_body

        sarashina_tools = []
        if supports_tools:
            if _skills_tool_enabled:
                sarashina_tools.append(build_skill_tool_openai_chat())
            if _project_files_tool_enabled:
                sarashina_tools.append(build_project_file_tool_openai_chat())

        _mark_provider_request_started()
        final_openai_usage = None
        last_reasoning_b64 = ""
        max_rounds = 8
        for s_round in range(max_rounds + 1):
            if sarashina_tools:
                req_kwargs["tools"] = sarashina_tools
                req_kwargs["tool_choice"] = "none" if s_round == max_rounds else "auto"
            stream = o_client.chat.completions.create(**req_kwargs)
            chunk_count = 0
            round_content = ""
            round_reasoning_parts = []
            streamed_tool_calls = {}
            for chunk in stream:
                _latency_mark_once(job_id, "provider_first_chunk_ms")
                if check_stop():
                    break
                chunk_count += 1
                if chunk_count % 20 == 0:
                    _refresh_pending_job()

                u_obj = getattr(chunk, "usage", None)
                if u_obj:
                    final_openai_usage = u_obj

                choices = getattr(chunk, "choices", None)
                if not choices:
                    continue
                delta = choices[0].delta

                # Sarashina thinking models return encrypted base64 in delta.reasoning
                r_enc = getattr(delta, "reasoning", None)
                if not r_enc:
                    extra = getattr(delta, "__pydantic_extra__", None) or {}
                    r_enc = extra.get("reasoning")
                if r_enc and isinstance(r_enc, str):
                    round_reasoning_parts.append(r_enc)

                c_content = getattr(delta, "content", None)
                if c_content:
                    round_content += c_content
                    full_res += c_content
                    pub("content", c_content)

                if supports_tools:
                    accumulate_deepseek_tool_call_deltas(
                        streamed_tool_calls,
                        getattr(delta, "tool_calls", None) or [],
                    )

            if round_reasoning_parts:
                last_reasoning_b64 = "".join(round_reasoning_parts)

            if not streamed_tool_calls or s_round == max_rounds:
                break

            assistant_tool_calls = []
            for tool_index in sorted(streamed_tool_calls):
                tool_state = streamed_tool_calls[tool_index]
                assistant_tool_calls.append({
                    "id": tool_state["id"] or f"sarashina_tool_{s_round}_{tool_index}",
                    "type": "function",
                    "function": {
                        "name": tool_state["name"],
                        "arguments": tool_state["arguments"],
                    },
                })
            asst_msg = {
                "role": "assistant",
                "content": round_content,
                "tool_calls": assistant_tool_calls,
            }
            if is_thinking and last_reasoning_b64:
                asst_msg["reasoning"] = last_reasoning_b64
            messages.append(asst_msg)

            for tool_call in assistant_tool_calls:
                call_id = tool_call["id"]
                function_data = tool_call["function"]
                call_name = function_data.get("name")
                call_arguments = function_data.get("arguments") or ""
                if call_name == SKILL_TOOL_NAME:
                    try:
                        parsed_arguments = json.loads(call_arguments or "{}")
                        if not isinstance(parsed_arguments, dict):
                            raise ValueError("arguments must be a JSON object")
                        result = _execute_skill_tool(str(parsed_arguments.get("name") or ""))
                    except Exception as tool_exc:
                        result = f"Error: Invalid use_skill arguments: {tool_exc}"
                elif call_name == PROJECT_FILE_TOOL_NAME and _project_files_tool_enabled:
                    try:
                        parsed_arguments = json.loads(call_arguments or "{}")
                        if not isinstance(parsed_arguments, dict):
                            raise ValueError("arguments must be a JSON object")
                        result = _execute_project_file_tool(
                            str(parsed_arguments.get("name") or ""),
                            offset=parsed_arguments.get("offset", 0),
                            limit=parsed_arguments.get("limit", PROJECT_FILE_READ_DEFAULT_LIMIT),
                        )
                    except Exception as tool_exc:
                        result = f"Error: Invalid read_project_file arguments: {tool_exc}"
                else:
                    result = f"Error: Unsupported tool: {call_name or '(missing name)'}"
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": result,
                })

        if is_thinking and last_reasoning_b64 and isinstance(signature_parts, list):
            enc_sig = _sarashina_encode_reasoning_signature(last_reasoning_b64)
            if enc_sig:
                signature_parts.append(enc_sig)

        if is_guard and full_res.strip():
            suffix = _sarashina_format_guard_output(full_res)
            if suffix:
                full_res += suffix
                pub("content", suffix)

    except Exception as e:
        logger.exception("Sarashina Error (%s)", model_key)
        pub("error", f"Sarashina Error: {str(e)}")

    return (full_res, m, search_used, thought_accumulated, usage, final_openai_usage)
