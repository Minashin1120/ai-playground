package com.minashin1120.aiplayground.data

import org.json.JSONObject
import java.util.Locale

/**
 * One control of a Web generation panel (`composer_gen_image.html` / `composer_gen_media.html`).
 * [options] are (value, label) pairs as in the Web `<select>`; [disabledValues] are `<option disabled>`.
 */
data class GenField(
    val key: String,
    val label: String,
    val kind: Kind,
    val defaultValue: String = "",
    val options: List<Pair<String, String>> = emptyList(),
    val disabledValues: Set<String> = emptySet(),
    val min: Double? = null,
    val max: Double? = null,
    val step: Double = 1.0,
    val integer: Boolean = false,
    val placeholder: String = "",
    val suffix: String = "",
    /** Tailwind input width (`w-16` = 64dp); 0 lets the control size itself. */
    val width: Int = 0,
    /** Hidden by the Web rules but still sent with its value, like a hidden DOM input. */
    val hidden: Boolean = false,
    val enabled: Boolean = true,
    /** Sent to the server (a few Web inputs are display-only). */
    val sent: Boolean = true,
) {
    enum class Kind { Select, Number, Text, Check, Range }

    fun error(value: String): String? {
        if (!sent) return null
        return when (kind) {
            Kind.Check -> if (value in listOf("true", "false")) null else "$label を選択してください。"
            Kind.Select -> if (options.any { it.first == value }) null else "$label の選択値が無効です。"
            Kind.Number, Kind.Range -> {
                if (value.isBlank()) return null
                val number = value.toDoubleOrNull()
                if (number == null || !number.isFinite() || (min != null && number < min) || (max != null && number > max) ||
                    (integer && number % 1.0 != 0.0)) "$label の数値を確認してください。" else null
            }
            Kind.Text -> null
        }
    }
}

/**
 * A Web options panel (`bg-gray-800/70 border rounded-lg text-[10px]`), or the Lyria RealTime studio bar
 * ([studioBar]) and the input-limit notes ([limits]) that sit in the same place.
 */
data class GenPanel(
    val id: String,
    val fields: List<GenField> = emptyList(),
    val note: String = "",
    /** `text-xs` panels (TTS) instead of `text-[10px]`. */
    val large: Boolean = false,
    val studioBar: Boolean = false,
    val limitsTitle: String = "",
    val limits: List<String> = emptyList(),
)

private fun select(
    key: String,
    label: String,
    default: String,
    vararg options: Pair<String, String>,
    disabled: Set<String> = emptySet(),
    hidden: Boolean = false,
    enabled: Boolean = true,
    sent: Boolean = true,
) = GenField(key, label, GenField.Kind.Select, default, options.toList(), disabled, hidden = hidden, enabled = enabled, sent = sent)
private fun plain(vararg values: String) = values.map { it to it }.toTypedArray()
private fun number(key: String, label: String, default: String = "", min: Double? = null, max: Double? = null, step: Double = 1.0,
                   placeholder: String = "", width: Int = 64, suffix: String = "", hidden: Boolean = false, enabled: Boolean = true) =
    GenField(key, label, GenField.Kind.Number, default, min = min, max = max, step = step, integer = step == 1.0,
        placeholder = placeholder, width = width, suffix = suffix, hidden = hidden, enabled = enabled)
private fun check(key: String, label: String, default: Boolean = false, enabled: Boolean = true) =
    GenField(key, label, GenField.Kind.Check, default.toString(), enabled = enabled)

private val VIDEO_ASPECTS = plain("16:9", "4:3", "1:1", "9:16", "3:4", "3:2", "2:3")
private val OPENAI_TTS_VOICES = listOf("alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer", "verse", "marin", "cedar")
val GEMINI_TTS_VOICES = listOf(
    "Zephyr", "Puck", "Charon", "Kore", "Fenrir", "Leda", "Orus", "Aoede", "Callirrhoe", "Autonoe",
    "Enceladus", "Iapetus", "Umbriel", "Algieba", "Despina", "Erinome", "Algenib", "Rasalgethi", "Laomedeia", "Achernar",
    "Alnilam", "Schedar", "Gacrux", "Pulcherrima", "Achird", "Zubenelgenubi", "Vindemiatrix", "Sadachbia", "Sadaltager", "Sulafat",
)
private val GROK_TTS_VOICES = listOf("Eve", "Ara", "Rex", "Sal", "Leo")

// Web model predicates (p05).
fun isGptImageModel(m: String) = m.contains("gpt-image")
fun isGeminiImageModel(m: String) = m.contains("gemini") && (m.contains("image") || m.contains("nano"))
fun isGrokImageModel(m: String) = m.contains("grok") && (m.contains("imagine") || m.contains("image")) && !m.contains("video")
fun isGrokVideoModel(m: String) = m.contains("grok") && m.contains("video")
fun isIdeogramModel(m: String) = m.startsWith("ideogram-")
fun isWaifu2xModel(m: String) = m.lowercase(Locale.ROOT).trim() == "waifu2x"
fun isRealEsrganModel(m: String) = m.lowercase(Locale.ROOT).trim() == "realesrgan"
fun isLocalUpscalerModel(m: String) = isWaifu2xModel(m) || isRealEsrganModel(m)
fun isNanoBanana3Model(m: String) = m.lowercase(Locale.ROOT).trim() == "gemini-nano-banana-3"
fun isNanoBanana3Upscale(model: String, values: Map<String, String>) =
    isNanoBanana3Model(model) && values["gemini_image_task"] == "upscale"
fun isNanoBanana3SvgLayering(model: String, values: Map<String, String>) =
    isNanoBanana3Model(model) && values["gemini_image_task"] == "svg_layering"
fun isNanoBanana3MaskEnabled(model: String, values: Map<String, String>) =
    isNanoBanana3Model(model) && (values["gemini_image_task"].isNullOrBlank() || values["gemini_image_task"] == "auto")
fun isIdeogramBackgroundRemoval(model: String, values: Map<String, String>) =
    isIdeogramModel(model) && values["ideogram_operation"] == "remove_background"
fun isIdeogramObjectRemoval(model: String, values: Map<String, String>) =
    isIdeogramModel(model) && values["ideogram_operation"] == "remove_object"
fun ideogramPromptForSend(model: String, values: Map<String, String>, draft: String) =
    when {
        isIdeogramBackgroundRemoval(model, values) -> "背景を削除"
        isIdeogramObjectRemoval(model, values) -> "オブジェクトを削除"
        isNanoBanana3Upscale(model, values) -> "画像をアップスケール"
        else -> draft
    }

/** Web `ideogramModelTraits`: which Ideogram panel fields a model takes. */
data class IdeogramTraits(
    val edit: Boolean, val quality: Boolean, val speed: Boolean, val resolution: Boolean,
    val style: Boolean, val negative: Boolean, val styleOptions: List<String>,
    val resolution4k: Boolean = false,
)

fun ideogramTraits(m: String): IdeogramTraits {
    val lower = m.lowercase(Locale.ROOT)
    val is46 = lower == "ideogram-4.6"
    val isEdit = is46 || lower == "ideogram-4.5"
    return IdeogramTraits(
        edit = isEdit,
        quality = isEdit,
        speed = !isEdit,
        resolution = isEdit || lower == "ideogram-4.0",
        style = lower == "ideogram-3.0" || lower == "ideogram-2a" || lower == "ideogram-2.0",
        negative = lower == "ideogram-3.0" || lower == "ideogram-2.0",
        styleOptions = if (lower == "ideogram-3.0") listOf("auto", "general", "realistic", "design", "fiction", "stylized")
        else listOf("auto", "general", "realistic", "design", "render_3d", "anime"),
        resolution4k = is46,
    )
}
fun isGeminiVideoModel(m: String) = m.startsWith("veo-") || m.contains("omni-flash") || m.contains("omni-1.1-flash")
fun isGeminiMusicModel(m: String) = m.startsWith("lyria-")
fun isLyriaRealtimeModel(m: String) = m == "lyria-realtime-exp"

/** Web `getTtsProvider`. */
fun ttsProvider(model: String): String? {
    val m = model.lowercase(Locale.ROOT)
    return when {
        m.contains("google-tts") -> "google"
        m.contains("gemini") && m.contains("tts") -> "gemini"
        m.contains("grok-tts") || m.contains("xai-tts") -> "xai"
        m == "sarashina3.2-tts" || (m.startsWith("sarashina") && m.contains("tts")) -> "sarashina"
        m.contains("tts") -> "openai"
        else -> null
    }
}

/** Web `updateTtsUi` defaults: the voice and language a provider starts with. */
fun ttsDefaults(provider: String): Pair<String, String> = when (provider) {
    "gemini" -> "Kore" to ""
    "google" -> "auto" to "ja-JP"
    "xai" -> "Eve" to "ja"
    "sarashina" -> "ja_f_1" to ""
    else -> "alloy" to ""
}

/**
 * The Web panels shown for [modelId] with the Web `update*Ui` rules applied (`p07`). [values] is the
 * shared panel state; like the Web DOM inputs, values carry over between models that use the same panel.
 */
fun generationPanels(modelId: String, values: Map<String, String> = emptyMap()): List<GenPanel> = buildList {
    val m = modelId.lowercase(Locale.ROOT)
    if (isGptImageModel(m)) {
        val is26 = m == "gpt-image-2.6-sunburst" || m == "gpt-image-2.6-flare"
        val format = values["image_format"] ?: "jpeg"
        val gif = is26 && format == "gif"
        val formatOptions = if (is26) {
            arrayOf("jpeg" to "JPEG", "png" to "PNG", "webp" to "WebP", "gif" to "GIF")
        } else {
            arrayOf("jpeg" to "JPEG", "png" to "PNG", "webp" to "WebP")
        }
        add(GenPanel("gpt-image", listOfNotNull(
            select("image_size", "Size", "1024x1024", "1024x1024" to "1024x1024", "1536x1024" to "1536x1024", "1024x1536" to "1024x1536", "auto" to "Auto"),
            select("image_quality", "Quality", "medium", "low" to "Low", "medium" to "Medium", "high" to "High", "xhigh" to "X-High", "max" to "Max", "auto" to "Auto"),
            if (is26) select("image_complexity", "Complexity", "auto", "auto" to "Auto", "low" to "Low", "medium" to "Medium", "high" to "High") else null,
            select("image_format", "Format", "jpeg", *formatOptions),
            number("image_compression", "Compression", "85", 0.0, 100.0, hidden = format in setOf("png", "gif", "svg")),
            if (gif) number("image_frame_count", "Frames", "9", 2.0, 16.0, width = 48) else null,
            if (gif) number("image_frame_duration_ms", "Frame ms", "200", 20.0, 2000.0, width = 64) else null,
        ), "※ GPT-Image のみ有効"))
    }
    if (isGeminiImageModel(m)) {
        val lite = m.contains("gemini-3.1-flash-lite-image")
        val nb3 = m == "gemini-nano-banana-3"
        val nb3Tasks = setOf("auto", "segmentation", "layer_decomposition", "instance_segmentation", "depth_map", "normal_map", "upscale", "svg_layering")
        val task = if (nb3) values["gemini_image_task"]?.takeIf { it in nb3Tasks } ?: "auto" else "auto"
        val isUpscale = nb3 && task == "upscale"
        val isSvg = nb3 && task == "svg_layering"
        val preset = nb3 && task in setOf("segmentation", "layer_decomposition", "instance_segmentation", "depth_map", "normal_map")
        val isSegment = preset && task == "segmentation"
        val isLayer = preset && task == "layer_decomposition"
        val bg = if (nb3 && !isUpscale && !isSvg) values["gemini_image_background"]?.takeIf { it in setOf("auto", "transparent", "opaque") } ?: "auto" else "auto"
        val size = if (isUpscale) "2K" else values["gemini_image_size"] ?: "1K"
        val custom = nb3 && !isUpscale && !isSvg && size == "custom"
        val imageSearchModel = nb3 || m == "gemini-nano-banana-2.1" ||
            (m.contains("gemini-3.1-flash-image") && !lite)
        val sizeDisabled = when {
            lite -> setOf("2K", "4K", "8K")
            isUpscale -> setOf("1K", "custom")
            !nb3 -> setOf("8K", "custom")
            else -> emptySet()
        }
        val sizeOptions = if (nb3) arrayOf(
            "1K" to "1K", "2K" to "2K", "4K" to "4K", "8K" to "8K", "custom" to "Custom (WxH)")
        else plain("1K", "2K", "4K")
        val note = when {
            isUpscale -> "※ Direct Upsampling: 1〜14枚の画像のみ入力（指示文不要 / 8Kは2K以上の入力が必要 / アスペクト比維持）"
            isSvg -> "※ Layered SVG: 編集可能なSVGとPNGプレビューを同時生成（単一ターン・検索無効）"
            isSegment -> "※ Object cutout: 透過PNGで切り抜き（対象はプロンプトで指定 / 自動でPNG・透過）"
            isLayer -> "※ Layer decomposition: 3〜6枚の透過PNGレイヤー（背景を自動生成 / 自動でPNG）"
            preset -> "※ Dense Visual Perception: PNGマップを生成（対象はプロンプトで指定 / 自動でPNG）"
            custom -> "※ Custom WxH: 16〜2048px / 0.26〜4.2MP / アスペクト比1:8〜8:1（Aspectとは併用不可）"
            nb3 -> "※ Nano Banana 3: 1K〜8K・カスタムWxH・透過PNG・レイヤー分解・マスク編集・動画入力・Image検索対応"
            imageSearchModel -> "※ Nano Banana: Image検索グラウンディング対応"
            else -> "※ Nano Banana 系のみ有効"
        }
        add(GenPanel("gemini-image", listOfNotNull(
            if (nb3) select("gemini_image_task", "Task", "auto", "auto" to "生成・編集 (Auto)", "segmentation" to "Object cutout (transparent)", "layer_decomposition" to "Layer decomposition", "instance_segmentation" to "Instance segmentation map", "depth_map" to "Depth map", "normal_map" to "Normal map", "upscale" to "Upscale (2K/4K/8K)", "svg_layering" to "Layered SVG") else null,
            select("gemini_image_aspect", "Aspect", "1:1", "1:1" to "1:1", "auto" to "Auto", *plain("1:4", "1:8", "2:3", "3:2", "3:4", "4:1", "4:3", "4:5", "5:4", "8:1", "9:16", "16:9", "21:9"), hidden = isUpscale || custom),
            select("gemini_image_size", "Size", if (isUpscale) "2K" else "1K", *sizeOptions, disabled = sizeDisabled),
            if (nb3) GenField("gemini_image_custom_size", "Custom WxH", GenField.Kind.Text, "1536x1024",
                placeholder = "1536x1024", width = 112, hidden = !custom) else null,
            if (nb3) select("gemini_image_background", "Background", "auto", "auto" to "Auto", "transparent" to "Transparent (PNG)", "opaque" to "Opaque", hidden = isUpscale || isSvg || preset) else null,
            if (nb3) select("gemini_image_format", "Format", "auto", "auto" to "Auto", "image/png" to "PNG", "image/jpeg" to "JPEG", hidden = isSvg || preset, disabled = if (bg == "transparent") setOf("image/jpeg") else emptySet()) else null,
            if (imageSearchModel) check("gemini_image_search", "Image search").copy(hidden = isUpscale || isSvg || preset) else null,
            if (nb3) select("gemini_person_generation", "People (Vertex)", "auto", "auto" to "Auto", "allow_all" to "Allow all", "allow_adult" to "Allow adult", "allow_none" to "None", hidden = isUpscale || isSvg) else null,
        ), note))
    }
    if (isGrokImageModel(m)) {
        val resolution = m == "grok-imagine-image-quality" || m == "grok-imagine-image-2.0"
        add(GenPanel("grok-image", listOf(
            number("grok_image_count", "Count", "1", 1.0, 10.0, width = 48),
            select("grok_image_aspect", "Aspect", "1:1", "auto" to "Auto", "1:1" to "1:1 (Square)", "16:9" to "16:9 (Landscape)", "9:16" to "9:16 (Portrait)",
                *plain("4:3", "3:4", "3:2", "2:3", "2:1", "1:2", "19.5:9", "9:19.5", "20:9", "9:20")),
            select("grok_image_resolution", "Res", "1k", "1k" to "1K", "2k" to "2K", hidden = !resolution),
            select("grok_image_quality", "Quality", "medium", "medium" to "Medium", "low" to "Low", hidden = m != "grok-imagine-image-2.0"),
            select("grok_image_format", "Format", "url", "url" to "URL", "b64_json" to "Base64"),
        ), "※ Grok Imagine"))
    }
    if (isIdeogramModel(m)) {
        val traits = ideogramTraits(m)
        val removeBackground = values["ideogram_operation"] == "remove_background"
        val removeObject = values["ideogram_operation"] == "remove_object"
        val removeAction = removeBackground || removeObject
        val allow4k = traits.resolution4k && values["ideogram_quality"]?.lowercase(Locale.ROOT) != "very_low"
        add(GenPanel("ideogram-image", listOf(
            select("ideogram_operation", "操作", "generate", "generate" to "生成・編集", "remove_background" to "背景を削除", "remove_object" to "Object Remover"),
            number("ideogram_count", "Count", "1", 1.0, 8.0, width = 48, hidden = removeAction),
            select("ideogram_aspect", "Aspect", "auto", "auto" to "Auto", "1:1" to "1:1 (Square)", "4:5" to "4:5", "5:4" to "5:4", "3:4" to "3:4", "4:3" to "4:3",
                "2:3" to "2:3", "3:2" to "3:2", "9:16" to "9:16 (Portrait)", "16:9" to "16:9 (Landscape)", *plain("10:16", "16:10", "1:2", "2:1", "1:3", "3:1"), hidden = removeAction),
            select("ideogram_resolution", "Res", "1k", "1k" to "1K", "2k" to "2K", "4k" to "4K", hidden = removeAction || !traits.resolution,
                disabled = if (allow4k) emptySet() else setOf("4k")),
            select("ideogram_quality", "Quality", "", "" to "Auto", "very_low" to "Very low", "low" to "Low", "medium" to "Medium", "high" to "High", hidden = removeAction || !traits.quality),
            select("ideogram_speed", "Speed", "default", "default" to "Default", "turbo" to "Turbo", "quality" to "Quality", hidden = removeAction || !traits.speed),
            select("ideogram_magic_prompt", "Magic", "auto", "auto" to "Auto", "on" to "On", "off" to "Off", hidden = removeAction),
            select("ideogram_style_type", "Style", "auto", *traits.styleOptions.map { option -> option to (if (option == "auto") "Auto" else option) }.toTypedArray(), hidden = removeAction || !traits.style),
            GenField("ideogram_negative_prompt", "Negative", GenField.Kind.Text, placeholder = "除外したい要素", width = 160, hidden = removeAction || !traits.negative),
            number("ideogram_seed", "Seed", "", 0.0, 2147483647.0, placeholder = "auto", width = 96, hidden = removeBackground),
        ).map { if (removeAction && it.key != "ideogram_operation" && !(removeObject && it.key == "ideogram_seed")) it.copy(sent = false) else it }, if (removeBackground) "※ 背景を削除: 画像1枚 / 25MBまで / PNG・JPEG・WEBP。添付がない場合は表示中のブランチの最後の画像。送信ボタンだけで実行し、透過PNGで出力"
        else if (removeObject) "※ Object Remover: 画像1枚 + 同じサイズの白黒マスク画像が必要です。マスクの白い部分を削除します"
        else if (m == "ideogram-4.6") "※ Ideogram 4.6: 4K出力対応（Very lowは2Kまで）。画像あり・AspectがAutoのときは Precise Edit（元画像と同サイズ）、Aspect指定時は生成API（images）でリサイズ編集"
        else if (traits.edit) "※ Ideogram 4.5: 画像あり・AspectがAutoのときは Precise Edit（元画像と同サイズ）、Aspect指定時は生成API（images）でリサイズ編集"
        else "※ Ideogram: テキストからの生成のみ（画像編集は Ideogram 4.6 / 4.5 のみ）"))
    }
    if (isWaifu2xModel(m)) {
        val arch = values["waifu2x_arch"]?.takeIf { it in setOf("cunet", Waifu2xCatalog.ARCH_UP_CONV7) } ?: "swin_unet"
        val isCunet = arch == "cunet"
        val isUpconv7 = arch == Waifu2xCatalog.ARCH_UP_CONV7
        val scale = values["waifu2x_scale"]?.takeIf { it in setOf("1", "2", "4") } ?: "2"
        val is1x = scale == "1"
        add(GenPanel("waifu2x", listOf(
            select(
                "waifu2x_arch", "Arch", "swin_unet",
                "swin_unet" to "SwinUNet (高品質)", "cunet" to "CUNet (軽量 ~4.9MB)",
                Waifu2xCatalog.ARCH_UP_CONV7 to "UpConv7 (高速 ~1.1MB)",
            ),
            select(
                "waifu2x_style", "Style", "art",
                "art" to "イラスト (art)", "art_scan" to "スキャン・漫画 (art_scan)", "photo" to "写真 (photo)",
                disabled = when {
                    isCunet -> setOf("art_scan", "photo")
                    isUpconv7 -> setOf("art_scan")
                    else -> emptySet()
                },
            ),
            select(
                "waifu2x_scale", "Scale", "2",
                "2" to "2x", "4" to "4x", "1" to "1x (ノイズ除去のみ)",
                disabled = when {
                    isCunet -> setOf("4")
                    isUpconv7 -> setOf("1", "4")
                    else -> emptySet()
                },
            ),
            select(
                "waifu2x_noise", "Noise", "1",
                "-1" to "なし", "0" to "0 (最弱)", "1" to "1 (弱)", "2" to "2 (中)", "3" to "3 (強)",
                disabled = if (is1x) setOf("-1") else emptySet(),
            ),
            select(
                "waifu2x_compute", "Mode", Waifu2xCatalog.COMPUTE_GPU_MAX,
                Waifu2xCatalog.COMPUTE_GPU_MAX to "GPU最大 (Vulkan/NNAPI)",
                Waifu2xCatalog.COMPUTE_STANDARD to "標準 (CPU)",
                disabled = if (isUpconv7) setOf(Waifu2xCatalog.COMPUTE_STANDARD) else emptySet(),
            ),
        ), "※ 端末内ローカル処理（推論はサーバーへ送信されません・初回モデル取得 約5〜18MB。既定でVulkan GPU・静的形状最適化・大タイルバッチ・全コア並列で最大性能実行）"))
    }
    if (isRealEsrganModel(m)) {
        val selectedModel = values["realesrgan_model"]?.takeIf { it in RealEsrganCatalog.BY_KEY } ?: RealEsrganCatalog.DEFAULT_MODEL
        val supportsDenoise = RealEsrganCatalog.BY_KEY[selectedModel]?.supportsDenoise == true
        add(GenPanel("realesrgan", listOf(
            select(
                "realesrgan_model", "Model", RealEsrganCatalog.DEFAULT_MODEL,
                "realesr-general-x4v3" to "General v3 (軽量・汎用 4x / ~9.7MB)",
                "RealESRGAN_x4plus" to "x4plus (高精細・写真/汎用 4x / ~67MB)",
                "RealESRGAN_x2plus" to "x2plus (高精細・写真/汎用 2x / ~67MB)",
                "RealESRGAN_x4plus_anime_6B" to "x4plus Anime 6B (アニメ・イラスト 4x / ~18MB)",
                "realesr-animevideov3" to "AnimeVideo v3 (超軽量・アニメ 4x / ~2.5MB)",
            ),
            select(
                "realesrgan_outscale", "Outscale", RealEsrganCatalog.OUTSCALE_AUTO,
                "auto" to "自動 (モデル標準)",
                "4" to "4x",
                "3" to "3x",
                "2" to "2x",
                "1" to "1x",
            ),
            select(
                "realesrgan_denoise", "Denoise", "1.0",
                "1.0" to "1.0 (ディテール優先)",
                "0.75" to "0.75 (弱)",
                "0.5" to "0.5 (バランス)",
                "0.25" to "0.25 (強)",
                "0.0" to "0.0 (ノイズ除去優先)",
                enabled = supportsDenoise,
                sent = supportsDenoise,
            ),
            select(
                "realesrgan_compute", "Mode", RealEsrganCatalog.COMPUTE_STANDARD,
                RealEsrganCatalog.COMPUTE_STANDARD to "標準 (CPU)",
                RealEsrganCatalog.COMPUTE_GPU_MAX to "GPU最大 (NNAPI)",
            ),
        ), "※ 端末内ローカル処理（推論はサーバーへ送信されません・初回モデル取得 約2.5〜67MB。GPU最大はNNAPI・大タイル・バッチ推論でGPU/NPUを優先活用）"))
    }
    if (m.startsWith("grok-") && !isGrokImageModel(m) && !isGrokVideoModel(m) && !m.contains("voice")) {
        val noLogprobs = m.contains("grok-4.20")
        add(GenPanel("xai-chat", listOf(
            number("xai_temperature", "Temp", "", 0.0, 2.0, 0.1, "default"),
            number("xai_top_p", "Top P", "", 0.0, 1.0, 0.05, "default"),
            number("xai_max_completion_tokens", "Max output", "", 1.0, null, placeholder = "default", width = 80),
            number("xai_seed", "Seed", "", null, null, placeholder = "default", width = 80),
            number("xai_presence_penalty", "Presence", "", -2.0, 2.0, 0.1, "default"),
            number("xai_frequency_penalty", "Frequency", "", -2.0, 2.0, 0.1, "default"),
            GenField("xai_stop", "Stop", GenField.Kind.Text, placeholder = "comma separated (max 4)", width = 160),
            select("xai_response_format", "Format", "text", "text" to "Text", "json_object" to "JSON object"),
            select("xai_tool_choice", "Tools", "auto", "auto" to "Auto", "none" to "None", "required" to "Required"),
            check("xai_parallel_tool_calls", "Parallel tools", true),
            check("xai_logprobs", "Logprobs", enabled = !noLogprobs),
            number("xai_top_logprobs", "Top logs", "", 0.0, 8.0, placeholder = "0-8", width = 56, enabled = !noLogprobs),
        ), "※ xAI Chat Completions"))
    }
    if (isGrokVideoModel(m)) {
        add(GenPanel("grok-video", listOf(
            number("grok_video_duration", "Duration", "5", 1.0, 15.0, width = 48, suffix = "sec"),
            select("grok_video_aspect", "Aspect", "16:9", *VIDEO_ASPECTS),
            select("grok_video_resolution", "Resolution", "720p", *plain("720p", "480p", "1080p"),
                disabled = if (m !in setOf("grok-imagine-video-1.5", "grok-imagine-video-1.5-lite")) setOf("1080p") else emptySet()),
        ), "※ Grok Imagine Video"))
    }
    if (isGeminiVideoModel(m)) {
        val no4k = m == "veo-3.1-lite-generate-preview" || m == "veo-3.1-fast-generate-preview" || m == "gemini-omni-flash"
        add(GenPanel("gemini-video", listOf(
            // Gemini Omni 1.1 Flash makes fixed-length clips, so the Web hides the duration input.
            number("gemini_video_duration", "Duration", "8", 1.0, 12.0, width = 48, suffix = "sec", hidden = m == "gemini-omni-1.1-flash"),
            select("gemini_video_aspect", "Aspect", "16:9", *VIDEO_ASPECTS),
            select("gemini_video_resolution", "Resolution", "720p", *plain("720p", "1080p", "4K"), disabled = if (no4k) setOf("4K") else emptySet()),
        ), "※ 4Kは Veo 3.1 / Gemini Omni 1.1 Flash のみ対応"))
    }
    if (isGeminiMusicModel(m) && !isLyriaRealtimeModel(m)) {
        add(GenPanel("gemini-music", listOf(check("music_instrumental", "インストゥルメンタル（歌詞なし）")),
            "※ Lyria 3.5 / Lyria 3（歌詞・楽曲構造テキストも返却）"))
    }
    if (isLyriaRealtimeModel(m)) add(GenPanel("lyria-realtime", studioBar = true))
    if (isMistralOcrModel(m)) {
        add(GenPanel("mistral-ocr", listOf(
            select("ocr_table_format", "Table", "", "" to "本文内", "markdown" to "Markdown", "html" to "HTML"),
            GenField("ocr_pages", "Pages", GenField.Kind.Text, placeholder = "0-2 / 0,2-4", width = 112),
            check("ocr_extract_header", "Header"),
            check("ocr_extract_footer", "Footer"),
            check("ocr_include_blocks", "Blocks"),
            check("ocr_include_image_base64", "画像抽出", true),
        ), "※ 履歴は送信しません"))
    }
    if (m == "sarashina3-embedding") {
        add(GenPanel("sarashina-embedding", listOf(
            select("sarashina_embedding_task_type", "Task Type", "RETRIEVAL_QUERY",
                "RETRIEVAL_QUERY" to "RETRIEVAL_QUERY",
                "RETRIEVAL_DOCUMENT" to "RETRIEVAL_DOCUMENT",
                "SEMANTIC_SIMILARITY" to "SEMANTIC_SIMILARITY",
                "QUESTION_ANSWERING" to "QUESTION_ANSWERING",
                "FACT_VERIFICATION" to "FACT_VERIFICATION",
                "CLASSIFICATION" to "CLASSIFICATION",
                "CLUSTERING" to "CLUSTERING"),
        ), "1536次元ベクトル（コサイン類似度推奨）"))
    }
    if (m == "sarashina3-rerank") {
        val isCustom = (values["sarashina_rerank_task_type"] ?: "GENERAL_RETRIEVAL") == "CUSTOMIZE"
        add(GenPanel("sarashina-rerank", listOf(
            select("sarashina_rerank_task_type", "Task Type", "GENERAL_RETRIEVAL",
                "GENERAL_RETRIEVAL" to "GENERAL_RETRIEVAL",
                "GENERAL_QA" to "GENERAL_QA",
                "NEWS_RETRIEVAL" to "NEWS_RETRIEVAL",
                "SEMANTIC_SIMILARITY" to "SEMANTIC_SIMILARITY",
                "CUSTOMIZE" to "CUSTOMIZE"),
            GenField("sarashina_rerank_instruction", "指示", GenField.Kind.Text, placeholder = "独自のリランキング指示", width = 220, hidden = !isCustom),
            GenField("sarashina_rerank_documents", "文書", GenField.Kind.Text, placeholder = "1〜20件（改行または --- 区切り）", width = 260),
        ), "入力欄にクエリ、上に文書リストを入力してください"))
    }
    if (m == "sarashina3.2-translate") {
        add(GenPanel("sarashina-translate", listOf(
            select("sarashina_translate_source", "翻訳元", "", "" to "自動判定", "ja" to "日本語 (ja)", "en" to "英語 (en)"),
            select("sarashina_translate_target", "翻訳先", "", "" to "自動判定", "ja" to "日本語 (ja)", "en" to "英語 (en)"),
            select("sarashina_translate_style", "文体", "auto", "auto" to "auto", "plain" to "plain（常体）", "polite" to "polite（敬体・β）"),
        ), "日英・英日翻訳（最大5,000文字）"))
    }
    if (m == "sarashina3.2-asr") {
        add(GenPanel("sarashina-asr", listOf(
            select("sarashina_asr_response_format", "形式", "verbose_json", "verbose_json" to "verbose_json", "json" to "json", "text" to "text"),
            GenField("sarashina_asr_keywords", "Keywords", GenField.Kind.Text, placeholder = "固有名詞（カンマ区切り、最大200語）", width = 220),
            GenField("sarashina_asr_biasing_threshold", "閾値", GenField.Kind.Text, "0.5", placeholder = "0.5", width = 72),
        ), "音声ファイルを添付してください（60秒以内）"))
    }
    imageInputLimits(m)?.let { (title, lines) -> add(GenPanel("image-input-limits", limitsTitle = title, limits = lines)) }
    ttsProvider(m)?.let { provider -> add(ttsPanel(m, provider, values)) }
}

/** Web `GEMINI_INTERACTIONS_TTS_MODELS`: Style and Voice design / replication IDs. */
val GEMINI_INTERACTIONS_TTS_MODELS = setOf("gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts")

private fun ttsPanel(model: String, provider: String, values: Map<String, String>): GenPanel {
    val interactions = provider == "gemini" && model.lowercase(Locale.ROOT) in GEMINI_INTERACTIONS_TTS_MODELS
    val (defaultVoice, defaultLanguage) = ttsDefaults(provider)
    val voices = when (provider) {
        "gemini" -> GEMINI_TTS_VOICES.map { it to it }
        "google" -> listOf("auto" to "Auto (Studio/Neural2)", "custom" to "Custom Voice Name")
        "xai" -> GROK_TTS_VOICES.map { it to it }
        "sarashina" -> listOf("ja_f_1" to "ja_f_1（女性 1）", "ja_f_2" to "ja_f_2（女性 2）", "ja_m_1" to "ja_m_1（男性 1）")
        else -> OPENAI_TTS_VOICES.map { it to it }
    }
    val customShown = provider == "xai" || interactions || (provider == "google" && values["tts_voice"] == "custom")
    val (min, max) = when (provider) {
        "google" -> 0.25 to 2.0
        "xai" -> 0.7 to 1.5
        else -> 0.25 to 4.0
    }
    return GenPanel("audio-gen", listOf(
        GenField("tts_voice", "Voice", GenField.Kind.Select, defaultVoice, voices),
        GenField("tts_voice_custom", "Custom Voice", GenField.Kind.Text,
            placeholder = if (interactions) "voice_... / voicekey_..." else "e.g. en-US-Wavenet-D", width = 192, hidden = !customShown),
        GenField("tts_style", "Style", GenField.Kind.Text, placeholder = "e.g. warm and cheerful", width = 224, hidden = !interactions),
        GenField("tts_language", "Lang", GenField.Kind.Text, defaultLanguage, placeholder = "ja-JP", width = 80, hidden = provider != "google" && provider != "xai"),
        GenField("tts_speed", "Speed", GenField.Kind.Range, "1", min = min, max = max, step = 0.05, enabled = provider != "gemini"),
        select("sarashina_tts_format", "Format", "wav", "wav" to "WAV", "mp3" to "MP3", "flac" to "FLAC", "opus" to "Opus", "pcm" to "PCM", hidden = provider != "sarashina"),
        GenField("sarashina_tts_seed", "Seed", GenField.Kind.Text, placeholder = "自動", width = 80, hidden = provider != "sarashina"),
    ), note = when (provider) {
        "gemini" -> if (interactions) "(本文はそのまま読み上げ。話し方はStyleで指定・速度はStyleで調整)" else "(Gemini TTSは速度変更非対応)"
        "xai" -> "xAI TTS supports speed 0.7–1.5 and speech tags"
        "sarashina" -> "2〜700文字（日本語）"
        else -> ""
    }, large = true)
}

/** Web `updateImageInputLimits`: the note shown under the panels for image-capable models. */
fun imageInputLimits(model: String): Pair<String, List<String>>? {
    val m = model.lowercase(Locale.ROOT)
    return when {
        m.contains("gpt-image") -> "GPT-Image 入力制限" to listOf(
            "最大 16 枚 / 画像1枚あたり 50MB 未満 / PNG・JPG・WEBP", "マスク使用時: PNGのみ、4MB未満、元画像と同サイズ")
        m == "deepseek-v4.1-flash" || m == "deepseek-v4-flash-vision-exp" -> "DeepSeek V4.1 Flash 入力制限" to listOf(
            "JPEG・PNG・GIF・WebP / 画像1枚あたり最大32MB / リクエスト合計48MB", "画像は約800×800相当へ自動リサイズ（1枚あたり最大384トークン）")
        m.contains("deepseek") -> null
        isGeminiImageModel(m) -> when {
            m.contains("gemini-3.1-flash-lite-image") -> "Nano Banana 2 Lite 入力目安" to listOf(
                "画像生成・編集 / 1K出力 / 最大14枚の参照画像に対応", "複数参照や連続編集より、低遅延・大量生成向けです")
            m == "gemini-nano-banana-3" -> "Nano Banana 3 入力目安" to listOf(
                "画像生成・編集 / 1K・2K・4K・8K・カスタムWxH出力 / 最大14枚の参照画像・動画・PDF入力に対応",
                "透過PNG・レイヤー分解・オブジェクト切り抜き・Direct Upsampling・Layered SVG・マスク編集・Image検索に対応します",
                "Taskから物体切り抜き・レイヤー分解・インスタンス分割・深度マップ・法線マップを選択できます（対象はプロンプトで指定）",
            )
            m == "gemini-nano-banana-2.1" -> "Nano Banana 2.1 入力目安" to listOf(
                "画像生成・編集 / 1K・2K・4K出力 / 最大14枚の参照画像に対応", "動画を参考にした画像生成にも対応します")
            m.contains("gemini-3.1-flash-image") -> "Nano Banana 2 入力目安" to listOf("画像入力は最大3枚程度を推奨（Gemini 3.1 Flash Image）")
            m.contains("gemini-2.5") && m.contains("image") -> "Nano Banana 入力目安" to listOf("画像入力は最大3枚までが推奨")
            else -> "Nano Banana Pro 入力目安" to listOf("高精度は最大5枚 / 合計14枚まで対応")
        }
        isMistralOcrModel(m) -> "Mistral OCR 4 入力" to listOf(
            "PDF / PNG / JPEG / TIFF / BMP / GIF / WEBP / DOCX / PPTX、または公開URL",
            "最大 512MB / 会話履歴は送信しません / チャット補完・Search・Python・Canvas 非対応")
        isIdeogramModel(m) -> if (ideogramTraits(m).edit) (if (m == "ideogram-4.6") "Ideogram 4.6 入力制限" else "Ideogram 4.5 入力制限") to listOf(
            "編集する画像1枚 + 参考画像は最大4枚 / 1枚あたり25MBまで / PNG・JPEG・WEBP",
            "画像がない場合は直前の画像を編集します。背景削除と Object Remover も利用できます")
        else "Ideogram 入力" to listOf("生成・編集では画像入力は Ideogram 4.6 / 4.5 のみ。背景削除と Object Remover は全モデルで利用できます")
        m.contains("grok") -> "Grok 画像入力制限" to listOf("最大 20MiB / PNG・JPG のみ / 枚数制限なし")
        m == "sarashina3.2v-nano-thinking" -> "Sarashina3.2v 画像入力制限" to listOf("PNG / JPEG のみ・1リクエスト1枚まで", "総ピクセル数 50,176〜2,304,000 / アスペクト比 1:200〜200:1")
        else -> null
    }
}

/**
 * The value a field sends: an unset field uses its default, a disabled `<option>` falls back like the
 * Web (`1080p` for Veo 4K, `720p` for Grok 1080p, `1K` for Nano Banana 2 Lite), and a disabled input sends
 * nothing (Grok 4.20 logprobs).
 */
fun genFieldValue(field: GenField, values: Map<String, String>): String {
    val stored = values[field.key] ?: field.defaultValue
    // A value from another model's list (an OpenAI voice after switching to Gemini TTS) uses this list's default.
    val raw = if (field.kind == GenField.Kind.Select && field.options.none { it.first == stored }) field.defaultValue else stored
    if (field.kind == GenField.Kind.Select && raw in field.disabledValues) {
        return when (field.key) {
            "gemini_video_resolution" -> "1080p"
            "grok_video_resolution" -> "720p"
            "ideogram_resolution" -> "2k"
            else -> field.defaultValue
        }
    }
    if (!field.enabled && field.kind != GenField.Kind.Range) return if (field.kind == GenField.Kind.Check) "false" else ""
    if (field.kind == GenField.Kind.Range) {
        val number = raw.toDoubleOrNull() ?: 1.0
        return number.coerceIn(field.min ?: number, field.max ?: number).toString()
    }
    return raw
}

/** Only the fields of the panels shown for [modelId] are serialized; other panels never leak into the request. */
fun generationOptionsPayload(modelId: String, values: Map<String, String>): JSONObject = JSONObject().apply {
    generationPanels(modelId, values).flatMap { it.fields }.filter { it.sent }.forEach { field ->
        val value = genFieldValue(field, values)
        field.error(value)?.let { throw IllegalArgumentException(it) }
        when (field.kind) {
            GenField.Kind.Check -> put(field.key, value.toBooleanStrict())
            else -> if (value.isNotBlank()) put(field.key, value)
        }
    }
}
