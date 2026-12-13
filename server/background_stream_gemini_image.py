"""Gemini image generation branch of `background_chat_task`.

Extracted from `server/background_stream_gemini.py`.  The branch used to run
inline in `background_chat_task`, so it shared that function's locals.  It now
receives a `locals()` snapshot as ``local`` and returns the updated answer text.

Module-level helpers are resolved through the `app` namespace because `app.py`
execs every server part into one module.
"""

# Returned to the caller when this branch ended the whole task.
BACKGROUND_STREAM_EARLY_RETURN = object()


def background_stream_gemini_image(local):
    """Generate images and return the updated answer text."""

    _build_non_llm_image_context = local.get("_build_non_llm_image_context")
    _mark_provider_request_started = local.get("_mark_provider_request_started")
    _persist_batch_failure = local.get("_persist_batch_failure")
    _submit_gemini_batch = local.get("_submit_gemini_batch")
    batch_mode = local.get("batch_mode")
    check_stop = local.get("check_stop")
    final_message_text = local.get("final_message_text")
    full_res = local.get("full_res")
    g_client = local.get("g_client")
    gemini_backend_mode = local.get("gemini_backend_mode")
    generated_images = local.get("generated_images")
    job_id = local.get("job_id")
    loaded_files = local.get("loaded_files")
    model_key = local.get("model_key")
    options = local.get("options")
    pub = local.get("pub")
    thread_id = local.get("thread_id")
    user_config = local.get("user_config")
    user_id = local.get("user_id")

    try:
        def _collect_gemini_image_output_parts(resp_obj, keep_only_last_image=False):
            text_chunks = []
            image_parts = []
            seen_part_ids = set()

            def _append_parts(parts_seq):
                for _part in parts_seq or []:
                    # Gemini 3 image models can return intermediate thought
                    # images/text. They are reasoning artifacts, not user-facing
                    # output, and must not be saved as the final generated image.
                    if bool(getattr(_part, "thought", False)):
                        continue
                    part_id = id(_part)
                    if part_id in seen_part_ids:
                        continue
                    seen_part_ids.add(part_id)
                    if hasattr(_part, 'text') and _part.text:
                        txt = str(_part.text)
                        if txt.strip():
                            text_chunks.append(txt)
                    if hasattr(_part, 'inline_data') and _part.inline_data:
                        image_parts.append(_part)

            _append_parts(getattr(resp_obj, 'parts', None) or [])
            for cand in getattr(resp_obj, 'candidates', None) or []:
                _append_parts(getattr(getattr(cand, 'content', None), 'parts', None) or [])

            if keep_only_last_image and len(image_parts) > 1:
                image_parts = [image_parts[-1]]
            return text_chunks, image_parts

        def _save_gemini_image_part(part_obj):
            mime = getattr(part_obj.inline_data, "mime_type", None) or "image/png"
            ext_map = {
                "image/png": "png",
                "image/jpeg": "jpg",
                "image/webp": "webp",
                "image/svg+xml": "svg",
            }
            ext = ext_map.get(mime, "png")
            fn2 = f"gen_{int(time.time())}_{len(generated_images)}.{ext}"
            img_data = part_obj.inline_data.data
            if isinstance(img_data, str):
                img_data = _decode_base64_limited(img_data, 50 * 1024 * 1024)
            _save_user_generated_bytes(
                user_id, img_data, fn2, user_config.get('enable_e2ee')
            )
            generated_images.append(f"{user_id}/{fn2}")
            return fn2, mime

        def _load_nb3_mask_bytes(mask_name, base_bytes):
            norm = os.path.normpath(str(mask_name))
            if norm.startswith("..") or os.path.isabs(norm) or not norm.startswith(f"{user_id}/"):
                raise RuntimeError("Invalid mask path.")
            mask_path = os.path.join(app.config['UPLOAD_FOLDER'], norm)
            encrypted_mask_path = mask_path + '.enc'
            mask_bytes = None
            if os.path.exists(mask_path):
                with open(mask_path, 'rb') as f:
                    mask_bytes = f.read()
            elif os.path.exists(encrypted_mask_path):
                with open(encrypted_mask_path, 'rb') as f:
                    mask_bytes = decrypt_bytes(f.read())
            if not mask_bytes:
                raise RuntimeError("Mask file not found.")
            source_info = _probe_image(base_bytes)
            mask_info = _probe_image(mask_bytes)
            if not source_info or not mask_info:
                raise RuntimeError("Unreadable mask or input image.")
            if (source_info['width'], source_info['height']) != (mask_info['width'], mask_info['height']):
                raise RuntimeError("マスク画像は入力画像と同じサイズにしてください。")
            mask_mime = mimetypes.guess_type(str(mask_name))[0]
            if mask_mime != 'image/png':
                converted = _convert_image_to_png(mask_bytes)
                if not converted:
                    raise RuntimeError("マスク画像をPNGへ変換できませんでした。")
                mask_bytes = converted
            return mask_bytes

        # [FIX] Apply System Prompt to Image Prompts if available
        mk_lower = str(model_key or "").lower()
        if mk_lower == "gemini-nano-banana-3":
            img_model = "gemini-nano-banana-3"
        elif mk_lower == "gemini-nano-banana-2.1":
            img_model = "gemini-nano-banana-2.1"
        elif "gemini-3.1-flash-lite-image" in mk_lower:
            img_model = "gemini-3.1-flash-lite-image"
        elif "gemini-3.1-flash-image" in mk_lower:
            img_model = "gemini-3.1-flash-image"
        elif "2.5" in mk_lower:
            img_model = "gemini-2.5-flash-image"
        else:
            img_model = "gemini-3-pro-image"

        is_nb3 = img_model == "gemini-nano-banana-3"
        nb3_task_raw = str(options.get('gemini_image_task') or '').strip().lower() if is_nb3 else ''
        nb3_task = (
            "UPSCALE" if nb3_task_raw == "upscale"
            else "SVG_LAYERING" if nb3_task_raw == "svg_layering"
            else None
        )
        # Prompt-driven NB3 workflows. The API has no task enum for them; their
        # instructions are auto system prompt notices (user-editable).
        nb3_prompt_tasks = {
            "segmentation", "layer_decomposition", "instance_segmentation",
            "depth_map", "normal_map",
        }
        nb3_preset_task = nb3_task_raw if nb3_task_raw in nb3_prompt_tasks else None
        nb3_bg_raw = str(options.get('gemini_image_background') or '').strip().lower() if (is_nb3 and not nb3_task and not nb3_preset_task) else ''
        nb3_background = (
            "TRANSPARENT" if nb3_bg_raw == "transparent"
            else "OPAQUE" if nb3_bg_raw == "opaque"
            else "AUTO" if nb3_bg_raw == "auto"
            else None
        )
        if nb3_preset_task == "segmentation":
            nb3_background = "TRANSPARENT"
        elif nb3_preset_task == "layer_decomposition":
            nb3_background = "AUTO"
        elif nb3_preset_task:
            nb3_background = None
        nb3_fmt_raw = str(options.get('gemini_image_format') or '').strip().lower() if (is_nb3 and nb3_task != "SVG_LAYERING") else ''
        nb3_format = (
            "IMAGE_PNG" if nb3_fmt_raw in ("image/png", "png")
            else "IMAGE_JPEG" if nb3_fmt_raw in ("image/jpeg", "jpeg", "jpg")
            else None
        )
        if nb3_background == "TRANSPARENT" and nb3_format == "IMAGE_JPEG":
            nb3_format = "IMAGE_PNG"
        if nb3_preset_task:
            # Segmentation, layer decomposition and dense maps need lossless PNG.
            nb3_format = "IMAGE_PNG"

        if nb3_task == "SVG_LAYERING":
            # Layered SVG is single-turn only per Gemini API specification.
            img_prompt, history_image_parts = final_message_text, []
        else:
            img_prompt, history_image_parts = _build_non_llm_image_context(final_message_text)
        if options.get('system_prompt') and nb3_task != "UPSCALE":
            img_prompt = f"{options.get('system_prompt')}\n\n{img_prompt}"

        aspect_allowed = {
            "1:1", "1:4", "1:8", "2:3", "3:2", "3:4", "4:1",
            "4:3", "4:5", "5:4", "8:1", "9:16", "16:9", "21:9",
            "auto"
        }
        size_allowed = {"1K", "2K", "4K", "8K"} if is_nb3 else {"1K", "2K", "4K"}
        aspect_val = options.get('gemini_image_aspect')
        if aspect_val:
            aspect_val = str(aspect_val).strip()
            if aspect_val not in aspect_allowed or aspect_val == "auto":
                aspect_val = None
        if nb3_task == "UPSCALE":
            # Direct upsampling preserves input aspect ratio; setting aspect_ratio returns 400.
            aspect_val = None
        size_raw = str(options.get('gemini_image_size') or '').strip()
        # Nano Banana 3 accepts custom WIDTHxHEIGHT dimensions (API/SDK only) instead of a
        # preset tier. They are mutually exclusive with aspectRatio.
        custom_size_val = None
        if is_nb3 and nb3_task is None and size_raw.lower() == "custom":
            custom_raw = str(options.get('gemini_image_custom_size') or '').strip()
            match = re.fullmatch(r"(\d{2,5})\s*[xX×]\s*(\d{2,5})", custom_raw)
            if not match:
                raise RuntimeError("カスタムサイズは「幅x高さ」で指定してください（例: 1536x1024）。")
            custom_w, custom_h = int(match.group(1)), int(match.group(2))
            if not (16 <= custom_w <= 2048 and 16 <= custom_h <= 2048):
                raise RuntimeError("カスタムサイズは各辺16〜2048pxで指定してください。")
            if not (512 * 512 <= custom_w * custom_h <= 2048 * 2048):
                raise RuntimeError("カスタムサイズの総画素は0.26〜4.2MP（512x512〜2048x2048相当）にしてください。")
            if max(custom_w / custom_h, custom_h / custom_w) > 8:
                raise RuntimeError("カスタムサイズのアスペクト比は1:8〜8:1にしてください。")
            custom_size_val = f"{custom_w}x{custom_h}"
        size_val = size_raw.upper() if size_raw else None
        if size_val:
            if size_val not in size_allowed:
                size_val = "4K" if (size_val == "8K" and not is_nb3) else None
        if nb3_task == "UPSCALE" and size_val not in ("2K", "4K", "8K"):
            size_val = "2K"
        image_cfg_kwargs = {}
        if custom_size_val:
            image_cfg_kwargs["image_size"] = custom_size_val
        else:
            if aspect_val:
                image_cfg_kwargs["aspect_ratio"] = aspect_val
            if img_model == "gemini-3.1-flash-lite-image":
                # Nano Banana 2 Lite supports 1K output only.
                image_cfg_kwargs["image_size"] = "1K"
            elif size_val and (
                "gemini-3-pro-image" in img_model
                or img_model in ("gemini-3.1-flash-image", "gemini-nano-banana-2.1", "gemini-nano-banana-3")
            ):
                image_cfg_kwargs["image_size"] = size_val
        if is_nb3 and gemini_backend_mode == "vertex_ai":
            # personGeneration is a Vertex AI ImageConfig field; the Gemini API
            # generateContent endpoint rejects it with 400 INVALID_ARGUMENT.
            person_gen = str(options.get('gemini_person_generation') or '').strip().lower()
            if person_gen in ("allow_all", "allow_adult", "allow_none"):
                image_cfg_kwargs["person_generation"] = person_gen.upper()
        config_kwargs = {
            "candidate_count": 1,
            "response_modalities": ["TEXT", "IMAGE"],
            "safety_settings": [
                types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_NONE"),
                types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_NONE"),
                types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_NONE"),
                types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_NONE")
            ]
        }
        if not is_nb3:
            config_kwargs["temperature"] = 0.7
        # Flex is offered for Gemini 3 Pro Image and 2.5 Flash Image. It is a
        # synchronous, paid-only tier and is meaningless with Batch.
        flex_image_active = bool(
            options.get('gemini_flex')
            and not options.get('gemini_free_tier')
            and not batch_mode
            and img_model in ("gemini-3-pro-image", "gemini-2.5-flash-image")
        )
        if flex_image_active:
            config_kwargs["service_tier"] = types.ServiceTier.FLEX
            config_kwargs["http_options"] = types.HttpOptions(timeout=_GEMINI_FLEX_TIMEOUT_MS)
            log_force(f"Gemini Flex tier enabled for image job={job_id} model={img_model}")

        def _gemini_image_generate(contents, cfg):
            """Generate one image, retrying Flex 503 indefinitely and other shedable errors with backoff."""
            attempt = 0
            while True:
                try:
                    return g_client.models.generate_content(
                        model=img_model,
                        contents=contents,
                        config=types.GenerateContentConfig(**cfg),
                    )
                except Exception as exc:
                    text = str(exc)
                    is_flex_503 = flex_image_active and (
                        "503" in text or "UNAVAILABLE" in text
                    )
                    retryable = flex_image_active and (
                        "503" in text or "429" in text
                        or "UNAVAILABLE" in text or "RESOURCE_EXHAUSTED" in text
                        or "504" in text or "DEADLINE_EXCEEDED" in text
                    )
                    if not retryable or (not is_flex_503 and attempt >= _GEMINI_FLEX_RETRIES):
                        raise
                    if check_stop and check_stop():
                        raise InterruptedError("stopped") from exc
                    attempt += 1
                    delay = min(30, 5 * (2 ** min(attempt - 1, 3)))
                    retry_limit = "∞" if is_flex_503 else str(_GEMINI_FLEX_RETRIES)
                    log_force(
                        f"Gemini Flex image busy, retry {attempt}/{retry_limit} "
                        f"in {delay}s for {job_id}: {text[:200]}"
                    )
                    if is_flex_503 and pub:
                        pub("status", f"Gemini Flexが混雑しています (503)。{delay}秒後に自動再試行します（{attempt}回目）...")
                    remaining = delay
                    while remaining > 0 and not (check_stop and check_stop()):
                        step = min(1.0, remaining)
                        time.sleep(step)
                        remaining -= step
                    if check_stop and check_stop():
                        raise InterruptedError("stopped") from exc
        if img_model in ("gemini-nano-banana-3", "gemini-nano-banana-2.1", "gemini-3.1-flash-image", "gemini-3.1-flash-image-preview", "gemini-3.1-flash-lite-image"):
            default_level = (
                "medium" if img_model in ("gemini-nano-banana-3", "gemini-nano-banana-2.1")
                else "minimal" if img_model == "gemini-3.1-flash-lite-image"
                else "high"
            )
            raw_lvl = str(options.get('thinking_level') or default_level).lower()
            if img_model in ("gemini-nano-banana-3", "gemini-nano-banana-2.1"):
                nano_banana2_lvl = raw_lvl if raw_lvl in ("minimal", "medium", "high") else default_level
            elif raw_lvl in ("low", "minimal"):
                nano_banana2_lvl = "minimal"
            elif raw_lvl in ("medium", "high"):
                nano_banana2_lvl = "high"
            else:
                nano_banana2_lvl = default_level
            # Gemini 3.1 Flash image models support minimal/high; Nano Banana 2.1 / 3 also support medium.
            # The UI checkbox controls thought output visibility; internal thinking remains model-driven.
            if nb3_task != "UPSCALE":
                config_kwargs["thinking_config"] = types.ThinkingConfig(
                    include_thoughts=bool(options.get('enable_thinking')),
                    thinking_level=nano_banana2_lvl
                )
            # Google Search grounding is supported by Nano Banana 2/2.1/3,
            # but unsupported by Nano Banana 2 Lite and NB3 upscale/svg_layering tasks.
            if img_model != "gemini-3.1-flash-lite-image" and options.get('enable_search') and nb3_task not in ("UPSCALE", "SVG_LAYERING") and not nb3_preset_task:
                config_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]
            # NB3, NB2.1 and 3.1 Flash Image also support Google Image Search grounding.
            image_search = (
                bool(options.get('gemini_image_search'))
                and (
                    img_model in ("gemini-nano-banana-3", "gemini-nano-banana-2.1")
                    or "gemini-3.1-flash-image" in img_model
                )
            )
            if image_search and nb3_task not in ("UPSCALE", "SVG_LAYERING") and not nb3_preset_task:
                image_search_types = types.SearchTypes(
                    web_search=types.WebSearch() if options.get('enable_search') else None,
                    image_search=types.ImageSearch(),
                )
                config_kwargs["tools"] = [
                    types.Tool(google_search=types.GoogleSearch(search_types=image_search_types))
                ]
        if image_cfg_kwargs:
            config_kwargs["image_config"] = types.ImageConfig(**image_cfg_kwargs)

        _mark_provider_request_started()
        gemini_image_parts = []
        nb3_part_records = []
        history_image_refs_included = set()
        def _upload_nano_banana_input_file(fi, mime, label):
            data = fi.get('bytes')
            if not data:
                return None
            file_name = os.path.basename(fi.get('send_name') or fi.get('name') or fi.get('path') or label)
            suffix = os.path.splitext(file_name)[1] or ('.mp4' if mime.startswith('video/') else '.pdf')
            with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
                tmp.write(data)
                tmp.flush()
                uploaded = g_client.files.upload(
                    file=tmp.name,
                    config={"mime_type": mime, "display_name": file_name[:128]},
                )
            uploaded_name = getattr(uploaded, 'name', None)
            state_obj = getattr(uploaded, 'state', None)
            state = getattr(state_obj, 'name', None) or state_obj
            deadline = time.time() + 120
            while state == 'PROCESSING' and uploaded_name and time.time() < deadline:
                time.sleep(2)
                uploaded = g_client.files.get(name=uploaded_name)
                state_obj = getattr(uploaded, 'state', None)
                state = getattr(state_obj, 'name', None) or state_obj
            if state and state != 'ACTIVE':
                raise RuntimeError(f"Gemini {label} processing failed: {state}")
            uri = getattr(uploaded, 'uri', None) or uploaded_name
            if not uri:
                raise RuntimeError(f"Gemini {label} upload returned no URI")
            return types.Part.from_uri(uri, mime_type=mime), uri

        image_reference_count = 0
        for fi in loaded_files:
            mime = str(fi.get('mime') or '')
            if fi.get('bytes') and mime.startswith('image/'):
                if img_model in ("gemini-3.1-flash-lite-image", "gemini-nano-banana-2.1", "gemini-nano-banana-3") and image_reference_count >= 14:
                    continue
                gemini_image_parts.append(types.Part.from_bytes(data=fi['bytes'], mime_type=mime))
                nb3_part_records.append({"kind": "image", "bytes": fi['bytes'], "mime": mime})
                image_reference_count += 1
            elif img_model in ("gemini-nano-banana-2.1", "gemini-nano-banana-3") and nb3_task != "UPSCALE" and fi.get('bytes') and mime.startswith('video/'):
                if gemini_backend_mode != "gemini_api":
                    raise RuntimeError("動画を使った画像生成にはGemini APIバックエンドが必要です。")
                pub("status", "動画をGeminiへアップロード中...")
                video_res = _upload_nano_banana_input_file(fi, mime, "video")
                if video_res:
                    video_part, video_uri = video_res
                    gemini_image_parts.append(video_part)
                    nb3_part_records.append({"kind": "uri", "uri": video_uri, "mime": mime})
            elif img_model in ("gemini-nano-banana-2.1", "gemini-nano-banana-3") and nb3_task != "UPSCALE" and fi.get('bytes') and (mime == 'application/pdf' or fi.get('is_pdf')):
                pdf_mime = mime or 'application/pdf'
                if len(fi['bytes']) <= 20 * 1024 * 1024:
                    gemini_image_parts.append(types.Part.from_bytes(data=fi['bytes'], mime_type=pdf_mime))
                    nb3_part_records.append({"kind": "inline", "bytes": fi['bytes'], "mime": pdf_mime})
                else:
                    if gemini_backend_mode != "gemini_api":
                        raise RuntimeError("大容量PDFを使うにはGemini APIバックエンドが必要です。")
                    pub("status", "PDFをGeminiへアップロード中...")
                    pdf_res = _upload_nano_banana_input_file(fi, pdf_mime, "PDF")
                    if pdf_res:
                        pdf_part, pdf_uri = pdf_res
                        gemini_image_parts.append(pdf_part)
                        nb3_part_records.append({"kind": "uri", "uri": pdf_uri, "mime": pdf_mime})
        for hp in history_image_parts:
            if img_model in ("gemini-3.1-flash-lite-image", "gemini-nano-banana-2.1", "gemini-nano-banana-3") and image_reference_count >= 14:
                break
            ref = hp.get("ref")
            if ref and ref in history_image_refs_included:
                continue
            gemini_image_parts.append(types.Part.from_bytes(data=hp['bytes'], mime_type=hp['mime']))
            nb3_part_records.append({"kind": "image", "bytes": hp['bytes'], "mime": hp['mime']})
            image_reference_count += 1
            if ref:
                history_image_refs_included.add(ref)

        if nb3_task == "UPSCALE" and not gemini_image_parts:
            raise RuntimeError("Direct Upsampling には入力画像が必要です（1〜14枚）。")
        if nb3_task == "UPSCALE" and size_val == "8K":
            # 8K upsampling needs a 2K-tier input (>2048 patches of 32x32 px or a
            # long side of at least 4096 px); smaller inputs return 400 from the API.
            for rec in nb3_part_records:
                if rec.get("kind") != "image":
                    continue
                info = _probe_image(rec["bytes"])
                if info and not (
                    info["width"] * info["height"] > 2048 * 1024
                    or max(info["width"], info["height"]) >= 4096
                ):
                    raise RuntimeError(
                        "8KへのDirect Upsamplingには2K以上の入力画像が必要です。"
                        "先に2Kへアップスケールしてから8Kを指定してください。"
                    )

        nb3_extra_body = {}
        if is_nb3:
            nb3_extra_image_cfg = {}
            if nb3_background:
                nb3_extra_image_cfg["background"] = nb3_background
            if nb3_task:
                nb3_extra_image_cfg["task"] = nb3_task
            nb3_extra_gen_cfg = {}
            if nb3_extra_image_cfg:
                nb3_extra_gen_cfg["imageConfig"] = nb3_extra_image_cfg
            if nb3_format:
                nb3_extra_gen_cfg["responseFormat"] = {"image": {"mimeType": nb3_format}}
            if nb3_extra_gen_cfg:
                nb3_extra_body["generationConfig"] = nb3_extra_gen_cfg

            mask_name = options.get('image_mask') if (not nb3_task and not nb3_preset_task) else None
            if mask_name:
                base_rec = next((r for r in nb3_part_records if r["kind"] == "image"), None)
                if not base_rec:
                    raise RuntimeError("マスク編集には入力画像が必要です。")
                mask_bytes = _load_nb3_mask_bytes(mask_name, base_rec["bytes"])
                masked_parts = []
                base_tagged = False
                for rec in nb3_part_records:
                    if rec["kind"] == "image" and not base_tagged:
                        masked_parts.append({
                            "inlineData": {
                                "mimeType": rec["mime"],
                                "data": base64.b64encode(rec["bytes"]).decode("ascii"),
                            },
                            "imageMetadata": {"referenceType": "BASE_IMAGE"},
                        })
                        masked_parts.append({
                            "inlineData": {
                                "mimeType": "image/png",
                                "data": base64.b64encode(mask_bytes).decode("ascii"),
                            },
                            "imageMetadata": {"referenceType": "MASK"},
                        })
                        base_tagged = True
                    elif rec["kind"] in ("image", "inline"):
                        masked_parts.append({
                            "inlineData": {
                                "mimeType": rec["mime"],
                                "data": base64.b64encode(rec["bytes"]).decode("ascii"),
                            },
                        })
                    elif rec["kind"] == "uri":
                        masked_parts.append({
                            "fileData": {"mimeType": rec["mime"], "fileUri": rec["uri"]},
                        })
                masked_parts.append({"text": img_prompt})
                nb3_extra_body["contents"] = [{"role": "user", "parts": masked_parts}]

            nb3_http_kwargs = {"timeout": 360000}
            if nb3_extra_body:
                nb3_http_kwargs["extra_body"] = nb3_extra_body
            config_kwargs["http_options"] = types.HttpOptions(**nb3_http_kwargs)
            log_force(
                f"Nano Banana 3 request job={job_id} task={nb3_task or nb3_preset_task or 'auto'} "
                f"size={image_cfg_kwargs.get('image_size') or '1K'} bg={nb3_background or 'auto'} "
                f"fmt={nb3_format or 'auto'} mask={bool(mask_name)} inputs={len(gemini_image_parts)} "
                f"image_search={image_search}"
            )

        request_contents = (
            list(gemini_image_parts)
            if nb3_task == "UPSCALE"
            else [*gemini_image_parts, types.Part(text=img_prompt)]
        )

        if batch_mode:
            _mark_provider_request_started()
            try:
                batch_cfg_kwargs = {k: v for k, v in config_kwargs.items() if k != "http_options"}
                _submit_gemini_batch(
                    img_model,
                    request_contents,
                    batch_cfg_kwargs,
                )
            except Exception as batch_error:
                logger.exception('Gemini Image Batch submission failed')
                _persist_batch_failure(str(batch_error))
            return BACKGROUND_STREAM_EARLY_RETURN

        resp = _gemini_image_generate(
            request_contents,
            config_kwargs
        )

        text_outputs, image_outputs = _collect_gemini_image_output_parts(
            resp,
            keep_only_last_image=(img_model in ("gemini-nano-banana-2.1", "gemini-3.1-flash-image", "gemini-3.1-flash-image-preview", "gemini-3.1-flash-lite-image"))
        )

        if not image_outputs and nb3_task != "UPSCALE" and img_model in ("gemini-nano-banana-3", "gemini-nano-banana-2.1", "gemini-3.1-flash-image", "gemini-3.1-flash-image-preview", "gemini-3.1-flash-lite-image"):
            log_force(
                f"Nano Banana returned text-only output; retrying with image-only mode. "
                f"thread={thread_id} job={job_id}"
            )
            retry_cfg_kwargs = dict(config_kwargs)
            retry_cfg_kwargs.pop("tools", None)
            retry_cfg_kwargs["response_modalities"] = ["IMAGE"]
            retry_prompt = (
                f"{img_prompt}\n\n"
                "Return an image for this request. Do not answer with text only."
            )
            if is_nb3 and nb3_extra_body.get("contents"):
                retry_extra = json.loads(json.dumps(nb3_extra_body))
                retry_extra["contents"][0]["parts"][-1]["text"] = retry_prompt
                retry_cfg_kwargs["http_options"] = types.HttpOptions(timeout=360000, extra_body=retry_extra)
            retry_resp = _gemini_image_generate(
                [
                    *gemini_image_parts,
                    types.Part(text=retry_prompt)
                ],
                retry_cfg_kwargs
            )
            retry_text_outputs, retry_image_outputs = _collect_gemini_image_output_parts(
                retry_resp,
                keep_only_last_image=(not is_nb3)
            )
            if retry_image_outputs:
                resp = retry_resp
                text_outputs, image_outputs = retry_text_outputs, retry_image_outputs

        for txt in text_outputs:
            pub("content", txt)
            full_res += txt + ("\n" if not txt.endswith("\n") else "")

        for part in image_outputs:
            fn2, saved_mime = _save_gemini_image_part(part)
            if saved_mime == "image/svg+xml":
                pub("content", f"\n[SVG をダウンロード ({fn2})](/files/{user_id}/{fn2})\n")
            else:
                pub("content", f"\n![Image](/files/{user_id}/{fn2})\n")
            full_res += f"Generated Image for: {final_message_text}\n"

        if not image_outputs and not text_outputs:
            pub("error", "No image output returned.")
        else:
            if custom_size_val:
                # Custom dimensions up to ~1 MP bill at 1K; larger ones at 2K.
                custom_w, custom_h = [int(v) for v in custom_size_val.split("x")]
                img_res = "1k" if custom_w * custom_h <= 1024 * 1024 else "2k"
            else:
                img_res = str(image_cfg_kwargs.get("image_size") or "1k").lower()
            _record_direct_usage(
                img_model,
                'google',
                enrich_existing=True,
                usage=getattr(resp, 'usage_metadata', None),
                images=len(image_outputs),
                operation=('edit' if gemini_image_parts else 'generate'),
                resolution=(img_res if img_res in ('1k', '2k', '4k', '8k') else '1k'),
            )
    except Exception as e:
        logger.exception("Gemini Image Gen Error")
        pub("error", f"Gemini Image Gen Error: {str(e)}")

    return full_res
