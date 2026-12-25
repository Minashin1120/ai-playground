package com.minashin1120.aiplayground.data

import java.util.Locale

/*
 * Which composer options the Web shows for a model, and in which state. This is a port of
 * chat_core part08 `toggleOptions()` with the helpers of part06/part07 (`isLlmModel`,
 * `isBatchModelKey`, `applyMcpPromptChipUi`, …). Keep the order of the checks identical: several
 * later steps undo earlier ones exactly as in the Web code (e.g. Maps ends up hidden for every
 * model that is not a DeepSeek or reasoning-effort model).
 */

/** State of one option: shown at all, dimmed (`opacity-50 pointer-events-none`), checkbox disabled, forced value. */
data class OptionRule(
    val visible: Boolean = true,
    val dimmed: Boolean = false,
    val disabled: Boolean = false,
    /** Non-null when the Web code sets the checkbox value; the user cannot change it while [disabled]. */
    val forced: Boolean? = null,
) {
    val interactive: Boolean get() = visible && !dimmed && !disabled
}

data class ComposerRules(
    val search: OptionRule,
    val urls: OptionRule,
    val maps: OptionRule,
    val python: OptionRule,
    val file: OptionRule,
    val mcp: OptionRule,
    val sysPrompt: OptionRule,
    val thinking: OptionRule,
    /** Enabled `<option>` values of the Thinking level select (min/low/medium/high). */
    val thinkingLevels: Set<String>,
    /** Value the select switches to when the current level is not allowed. */
    val thinkingFallback: String?,
    val budgetEnabled: Boolean,
    val effort: OptionRule,
    val effortOptions: List<String>,
    val effortFallback: String,
    val promptCache: OptionRule,
    val canvas: OptionRule,
    val coding: OptionRule,
    val batch: OptionRule,
    val geminiFree: OptionRule = OptionRule(visible = false),
    val geminiFlex: OptionRule = OptionRule(visible = false),
    val mask: Boolean,
    /** True when [thinking] hosts the reasoning-effort levels (Web shows one Thinking control for both). */
    val effortAsThinking: Boolean = false,
)

val THINKING_LEVELS = listOf("minimal", "low", "medium", "high", "xhigh")
val EFFORT_LEVELS = listOf("none", "low", "medium", "high", "xhigh", "max")
/** Web `#reasoning-effort` option text. */
val EFFORT_OPTION_LABELS = mapOf("none" to "None", "low" to "Low", "medium" to "Med", "high" to "High", "xhigh" to "XHigh", "max" to "Max")

fun isMistralOcrModel(model: String): Boolean {
    val m = model.lowercase(Locale.ROOT)
    return m == "mistral-ocr-4-0" || m == "mistral-ocr-latest" || m.startsWith("mistral-ocr")
}

fun isIdeogramModelKey(model: String): Boolean = model.lowercase(Locale.ROOT).startsWith("ideogram-")

fun isWaifu2xModelKey(model: String): Boolean = model.lowercase(Locale.ROOT).trim() == "waifu2x"

fun isRealEsrganModelKey(model: String): Boolean = model.lowercase(Locale.ROOT).trim() == "realesrgan"

fun isLocalUpscalerModelKey(model: String): Boolean = isWaifu2xModelKey(model) || isRealEsrganModelKey(model)

fun isSarashinaModelKey(model: String): Boolean = model.lowercase(Locale.ROOT).startsWith("sarashina")

fun isSarashinaThinkingModelKey(model: String): Boolean =
    model.lowercase(Locale.ROOT) in setOf("sarashina3.2-mini-thinking", "sarashina3.2v-nano-thinking")

fun isSarashinaNonChatModelKey(model: String): Boolean =
    model.lowercase(Locale.ROOT) in setOf(
        "sarashina3-embedding",
        "sarashina3-rerank",
        "sarashina3.2-translate",
        "sarashina3.2-tts",
        "sarashina3.2-asr",
    )

fun isGeminiImageModelKey(model: String): Boolean {
    val m = model.lowercase(Locale.ROOT)
    return m.contains("gemini") && (m.contains("image") || m.contains("nano"))
}

fun isGeminiVideoModelKey(model: String): Boolean {
    val m = model.lowercase(Locale.ROOT)
    return m.startsWith("veo-") || m.contains("omni-flash") || m.contains("omni-1.1-flash")
}

fun isGeminiMusicModelKey(model: String): Boolean = model.lowercase(Locale.ROOT).startsWith("lyria")

fun isGeminiEmbeddingModelKey(model: String): Boolean = model.lowercase(Locale.ROOT).contains("embedding")

/** Web `isLlmModel`. */
fun isLlmModel(model: String): Boolean {
    val m = model.lowercase(Locale.ROOT)
    if (isMistralOcrModel(m) || isIdeogramModelKey(m) || isLocalUpscalerModelKey(m) || isSarashinaNonChatModelKey(m)) return false
    if (listOf("tts", "transcribe", "realtime", "voice-agent", "native-audio", "live", "image", "video").any { m.contains(it) } ||
        isGeminiVideoModelKey(m) || isGeminiMusicModelKey(m) || isGeminiEmbeddingModelKey(m)) return false
    if (m.contains("gemini") && (m.contains("image") || m.contains("nano"))) return false
    return m.contains("gpt") || m.contains("gemini") || m.contains("grok") || m.contains("deepseek") || m.startsWith("glm-") ||
        m.startsWith("sarashina") || m.startsWith("deep-research-") || m.startsWith("antigravity-")
}

/** Web `isBatchModelKey`. */
fun isBatchModelKey(model: String): Boolean {
    val m = model.trim().lowercase(Locale.ROOT)
    if (m.startsWith("gpt-")) return !Regex("(image|audio|tts|transcribe|realtime|search)").containsMatchIn(m)
    if (m.startsWith("grok-")) return !Regex("(image|video|voice|audio|tts|realtime)").containsMatchIn(m)
    if (m.startsWith("glm-")) return !Regex("(image|audio|tts|transcribe|realtime|video|embedding|ocr)").containsMatchIn(m)
    if (!m.startsWith("gemini-")) return false
    return !Regex("(embedding|video|veo|music|lyria|native-audio|tts|live|transcribe|agent|deep-research|robotics|computer-use)").containsMatchIn(m)
}

/** Gemini Flex (`service_tier="flex"`) models; mirrors `GEMINI_FLEX_MODELS` in the Web chat core. */
val GEMINI_FLEX_MODELS = setOf(
    "gemini-4-neon", "gemini-4-carbon", "gemini-4-argon", "gemini-4-hydrogen", "gemini-4-helium",
    "gemini-3.8-flash", "gemini-3.8-flash-cyber", "gemini-3.6-flash",
    "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.1-pro-preview",
    "gemini-3-flash-preview", "gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.5-flash-lite",
    "gemini-3-pro-image", "gemini-2.5-flash-image",
)

fun isGeminiFlexModel(model: String): Boolean = model.trim().lowercase(Locale.ROOT) in GEMINI_FLEX_MODELS

/** Web `mcpModelSupported`. */
fun mcpModelSupported(model: String): Boolean {
    val m = model.lowercase(Locale.ROOT)
    if (m.isBlank()) return false
    if (m.startsWith("glm-")) return false
    if (m.contains("claude") || m.startsWith("kimi")) return true
    return isLlmModel(m)
}

/** API provider used by the PromptCache model lock (Web `getModelApiProvider`). */
fun modelApiProvider(model: String): String? {
    val m = model.lowercase(Locale.ROOT).trim()
    if (m.isEmpty()) return null
    if (m.contains("claude")) return "anthropic"
    if (m.contains("deepseek")) return "deepseek"
    if (m.startsWith("glm-")) return "zai"
    if (m.startsWith("sarashina")) return "sarashina"
    if (m.contains("grok") && !m.contains("gpt")) return "xai"
    if (m.contains("google-tts")) return "google"
    if (m.contains("gemini") || m.startsWith("veo-") || m.startsWith("lyria-") || m.startsWith("deep-research-") || m.startsWith("antigravity-")) return "gemini"
    if (m == "waifu2x" || m == "realesrgan" || m == "anime-denoise") return "local"
    return "openai"
}

val PROVIDER_LABELS = mapOf(
    "openai" to "OpenAI", "gemini" to "Gemini", "anthropic" to "Anthropic (Claude)",
    "xai" to "xAI (Grok)", "deepseek" to "DeepSeek", "zai" to "Z.AI (GLM)", "google" to "Google Cloud",
    "local" to "Local (On-Device)",
)

private class MutableRule(var visible: Boolean = true, var dimmed: Boolean = false, var disabled: Boolean = false, var forced: Boolean? = null) {
    fun freeze() = OptionRule(visible, dimmed, disabled, forced)
    fun off() { forced = false }
}

/** Web `toggleOptions()` for [model]; [mcpEnabledServer] is whether any MCP server is enabled. */
fun composerRules(model: String, mcpEnabledServer: Boolean, geminiBackend: String = "gemini_api"): ComposerRules {
    val ml = model.lowercase(Locale.ROOT)
    val isDeepSeek = ml.contains("deepseek")
    val isZai = ml.startsWith("glm-")
    val isSearchModel = model == "gpt-5-search-api"
    val isTts = model.contains("tts")
    val isOcr = isMistralOcrModel(model)
    val isNb2Lite = ml.contains("gemini-3.1-flash-lite-image")
    val isNb3 = ml == "gemini-nano-banana-3"
    val isNb21 = ml == "gemini-nano-banana-2.1"
    val isNb2 = (ml.contains("gemini-3.1-flash-image") && !isNb2Lite) || isNb21 || isNb3
    val isClaude = ml.contains("claude")
    val isCyber = ml == "gemini-3.8-flash-cyber"
    val llm = isLlmModel(model)
    val isGeminiImage = isGeminiImageModelKey(model)
    val isGrokImage = ml.contains("grok") && (ml.contains("imagine") || ml.contains("image")) && !ml.contains("video")
    val isGrokVideo = ml.contains("grok") && ml.contains("video")
    val isIdeogram = isIdeogramModelKey(model)
    val isLocalUpscaler = isLocalUpscalerModelKey(model)

    val search = MutableRule()
    val urls = MutableRule(visible = false)
    val maps = MutableRule(visible = false)
    val python = MutableRule()
    val sys = MutableRule()
    val thinking = MutableRule(visible = false)
    var levels = THINKING_LEVELS.toMutableSet()
    var fallback: String? = null
    var budget = false

    val promptCacheSupported = llm && !isDeepSeek && !isTts && !ml.contains("realtime") && !ml.contains("native-audio") && !ml.contains("live")
    val promptCache = if (promptCacheSupported) MutableRule() else MutableRule(dimmed = true, disabled = true, forced = false)

    when {
        isTts || isOcr || isLocalUpscaler -> {
            search.dimmed = true; search.off(); search.disabled = true
            urls.dimmed = true; urls.off(); urls.disabled = true
            maps.dimmed = true; maps.off(); maps.disabled = true
            python.dimmed = true; python.off(); python.disabled = true
            sys.off(); sys.disabled = true; sys.dimmed = true
        }
        isNb2 || isNb2Lite -> {
            maps.off(); maps.visible = false; maps.dimmed = true
            thinking.visible = true
            levels = if (isNb21 || isNb3) mutableSetOf("minimal", "medium", "high") else mutableSetOf("minimal", "high")
            fallback = if (isNb21 || isNb3) "medium" else if (isNb2Lite) "minimal" else "high"
            thinking.disabled = false
            if (isNb2Lite) { search.off(); search.disabled = true; search.dimmed = true }
        }
        isGeminiImage -> { maps.off(); maps.visible = false; maps.dimmed = true }
        isClaude -> {
            thinking.visible = true
            budget = true
            levels = mutableSetOf()
            python.dimmed = true; python.off()
        }
        isCyber -> {
            thinking.visible = true
            thinking.forced = true; thinking.disabled = true
            levels = mutableSetOf("low", "medium", "high"); fallback = "medium"
            listOf(search, urls, maps, python).forEach { it.dimmed = true }
            listOf(search, maps, python).forEach { it.off(); it.disabled = true }
            urls.off(); urls.disabled = true
            sys.disabled = false; sys.dimmed = false
        }
        model.contains("gemini") && !isGeminiImage -> {
            thinking.visible = true
            urls.visible = true; urls.dimmed = false
            val gemini3 = model.contains("gemini-3") || model.contains("gemini-4")
            if (gemini3) { maps.visible = true; maps.dimmed = false } else { maps.off(); maps.visible = false; maps.dimmed = true }
            val flash = model.contains("flash")
            when (model) {
                "gemini-4-helium" -> { levels = mutableSetOf("minimal", "low", "medium", "high", "xhigh"); fallback = "high" }
                "gemini-4-hydrogen", "gemini-4-neon" -> { levels = mutableSetOf("low", "medium", "high", "xhigh"); fallback = "high" }
                "gemini-4-carbon", "gemini-4-argon", "gemini-3.8-flash", "gemini-3.7-flash" -> { levels = mutableSetOf("low", "medium", "high"); fallback = "medium" }
                "gemini-3.6-flash" -> { levels = mutableSetOf("medium", "high"); fallback = "medium" }
                "gemini-3.5-flash-lite" -> { levels = mutableSetOf("minimal", "medium", "high"); fallback = "minimal" }
                else -> { levels = if (flash) mutableSetOf("minimal", "low", "medium", "high") else mutableSetOf("low", "high"); fallback = if (flash) null else "high" }
            }
            if (gemini3) { thinking.forced = true; thinking.disabled = true } else thinking.disabled = false
            budget = model.contains("gemini-2.5")
        }
    }

    val supportsEffort = llm && (listOf("gpt-5", "o1", "o3", "grok-4.3", "grok-4.5", "grok-4.6", "grok-4.20-0309-reasoning", "grok-build", "multi-agent")
        .any { ml.contains(it) } || (ml.contains("gpt") && !ml.contains("tts")))
    var effortVisible = false
    when {
        supportsEffort -> { effortVisible = true; search.dimmed = false }
        isDeepSeek -> {
            effortVisible = true
            search.dimmed = false
            urls.off(); urls.dimmed = true
            maps.off(); maps.dimmed = true
        }
        !isOcr && !isLocalUpscaler -> { search.dimmed = false; maps.off(); maps.visible = false; maps.dimmed = true }
    }

    if (isTts) python.dimmed = true
    else {
        python.dimmed = false
        if ((!isGeminiImage || isNb2) && !model.contains("gpt-image")) { sys.disabled = false; sys.dimmed = false }
    }
    if ((isGeminiImage && !isNb2) || model.contains("gpt-image") || isGrokImage || isIdeogram || isLocalUpscaler || isGrokVideo || isOcr) {
        sys.off(); sys.disabled = true; sys.dimmed = true
    }
    if (llm) { python.visible = true; python.disabled = false } else { python.off(); python.disabled = true; python.visible = false }
    if (isSearchModel) {
        search.forced = true; search.disabled = true; search.dimmed = true
        python.off(); python.disabled = true; python.dimmed = true
    } else if (!model.contains("tts") && !isOcr && !isNb2Lite && !isLocalUpscaler) {
        search.disabled = false
    }
    if (isCyber) {
        listOf(search, maps, python).forEach { it.off(); it.disabled = true }
        urls.off(); urls.disabled = true
        listOf(search, urls, maps, python).forEach { it.dimmed = true }
    }
    if (isLocalUpscaler) {
        listOf(search, urls, maps, python).forEach { it.off(); it.disabled = true; it.dimmed = true }
        sys.off(); sys.disabled = true; sys.dimmed = true
    }
    if (isZai) {
        listOf(search, python).forEach { it.off(); it.disabled = true; it.dimmed = true }
    }
    val isSarashina = isSarashinaModelKey(ml)
    val isSarashinaThinking = isSarashinaThinkingModelKey(ml)
    if (isSarashina) {
        listOf(search, python).forEach { it.off(); it.disabled = true; it.dimmed = true }
        effortVisible = isSarashinaThinking
        if (!isSarashinaThinking) {
            thinking.visible = false
        }
        if (isSarashinaNonChatModelKey(ml) || ml == "sarashina3-guard") {
            sys.off(); sys.disabled = true; sys.dimmed = true
        }
    }

    val gpt56 = ml == "gpt-5.6" || ml.startsWith("gpt-5.6-")
    val gpt6 = ml.startsWith("gpt-6")
    val gpt6AllowsNone = ml == "gpt-6-sol" || ml == "gpt-6-luna" || ml == "gpt-6.1-terra"
    val deepSeekFlash = ml in setOf("deepseek-v4.1-flash", "deepseek-v4-flash-0731", "deepseek-v4-flash", "deepseek-v4-flash-vision-exp")
    val deepSeekPro = ml == "deepseek-v4-pro"
    val grok45 = ml.contains("grok-4.5")
    val grok46 = ml.contains("grok-4.6")
    val effortOptions = EFFORT_LEVELS.filter { value ->
        when (value) {
            "max" -> gpt56 || gpt6 || deepSeekFlash || deepSeekPro
            "xhigh" -> grok46 || ml.contains("multi-agent") || gpt56 || gpt6
            "medium" -> isSarashinaThinking || ml.contains("grok-4.3") || grok45 || grok46 || ml.contains("grok-4.20-0309-reasoning") ||
                ml.contains("grok-build") || ml.contains("multi-agent") || ml.contains("gpt-5") || gpt6 || ml.contains("o1") || ml.contains("o3")
            "none" -> ml.contains("grok-4.3") || ml.contains("grok-build") || ml.contains("gpt-5") || gpt6AllowsNone || deepSeekFlash || deepSeekPro
            "low" -> !deepSeekPro
            else -> true
        }
    }
    val chipDim = isOcr
    val effortFallback = if (isDeepSeek) "high" else "medium"
    // Web は reasoning-effort モデルでも Gemini と同じ Thinking ボタン
    // （ON/OFF＋レベル）を表示し、Effort は別控件として出さない。
    val effortAsThinking = effortVisible
    val effortThinkingRule = OptionRule(
        visible = true,
        disabled = "none" !in effortOptions,
        forced = if ("none" in effortOptions) null else true,
    )
    return ComposerRules(
        search = search.freeze(),
        urls = urls.freeze(),
        maps = maps.freeze(),
        python = python.freeze(),
        file = OptionRule(),
        mcp = OptionRule(visible = mcpModelSupported(model) && mcpEnabledServer),
        sysPrompt = sys.freeze(),
        thinking = if (effortAsThinking) effortThinkingRule else thinking.freeze(),
        thinkingLevels = if (effortAsThinking) effortOptions.toSet() else levels,
        thinkingFallback = if (effortAsThinking) effortFallback else fallback,
        budgetEnabled = if (effortAsThinking) false else budget,
        effort = OptionRule(visible = false),
        effortOptions = effortOptions,
        effortFallback = effortFallback,
        promptCache = promptCache.freeze(),
        canvas = OptionRule(dimmed = chipDim),
        coding = OptionRule(dimmed = chipDim),
        batch = OptionRule(visible = isBatchModelKey(model), disabled = !isBatchModelKey(model)),
        geminiFree = OptionRule(visible = modelApiProvider(model) == "gemini" && geminiBackend != "vertex_ai"),
        geminiFlex = OptionRule(visible = isGeminiFlexModel(model)),
        mask = model.contains("gpt-image") || isIdeogramModelKey(model) || isNb3,
        effortAsThinking = effortAsThinking,
    )
}

/** Web selects shared by every model (`#thinking-level`, `#thinking-budget`, `#reasoning-effort`, `#safety-setting`, `#prompt-cache-ttl`). */
val COMPOSER_SELECT_DEFAULTS = mapOf(
    "thinking_level" to "high",
    "thinking_budget" to "4096",
    "reasoning_effort" to "medium",
    "safety_setting" to "default",
    "prompt_cache_ttl" to "",
)

data class PromptCacheTtlOption(val value: String, val label: String)
data class PromptCacheTtlSpec(val defaultValue: String, val options: List<PromptCacheTtlOption>)

/** Web `getPromptCacheTtlSpec`: per-model cache retention/TTL choices when PromptCache is ON. */
fun promptCacheTtlSpec(model: String, freeTier: Boolean = false): PromptCacheTtlSpec? {
    val m = model.trim().lowercase()
    if (m.isEmpty()) return null
    if (m == "gpt-5.6" || m.startsWith("gpt-5.6-") || m == "gpt-6" || m.startsWith("gpt-6.") || m.startsWith("gpt-6-")) {
        return PromptCacheTtlSpec(
            defaultValue = "30m",
            options = listOf(PromptCacheTtlOption("30m", "30m (1.25×)"), PromptCacheTtlOption("12h", "12h (2.5×)")),
        )
    }
    val oaiExtBases = listOf(
        "gpt-5.4", "gpt-5.2", "gpt-5.1", "gpt-5.1-codex", "gpt-5.1-codex-max",
        "gpt-5.1-codex-mini", "gpt-5.1-chat-latest", "gpt-5", "gpt-5-codex", "gpt-4.1",
    )
    if (oaiExtBases.any { b -> m == b || Regex("^${Regex.escape(b)}-\\d{4}-\\d{2}-\\d{2}$").matches(m) }) {
        return PromptCacheTtlSpec(
            defaultValue = "24h",
            options = listOf(PromptCacheTtlOption("24h", "24h"), PromptCacheTtlOption("in_memory", "In-Mem")),
        )
    }
    if (m.startsWith("claude-")) {
        return PromptCacheTtlSpec(
            defaultValue = "5m",
            options = listOf(PromptCacheTtlOption("5m", "5m (1.25×)"), PromptCacheTtlOption("1h", "1h (2×)")),
        )
    }
    if (m.startsWith("kimi-")) {
        return PromptCacheTtlSpec(
            defaultValue = "5m",
            options = listOf(PromptCacheTtlOption("5m", "5m (1×)"), PromptCacheTtlOption("1h", "1h (2×)")),
        )
    }
    val isGeminiExplicit = (m.startsWith("gemini-3") || m.startsWith("gemini-2.5")) &&
        !m.startsWith("gemini-4") &&
        listOf("image", "tts", "transcribe", "live", "audio", "embedding", "nano-banana").none { m.contains(it) }
    if (isGeminiExplicit && !freeTier) {
        return PromptCacheTtlSpec(
            defaultValue = "implicit",
            options = listOf(
                PromptCacheTtlOption("implicit", "Auto (無料)"),
                PromptCacheTtlOption("5m", "5m (保管課金)"),
                PromptCacheTtlOption("15m", "15m (保管課金)"),
                PromptCacheTtlOption("1h", "1h (保管課金)"),
            ),
        )
    }
    return null
}

/** Text and tone of `#prompt-token-estimate` (Web `renderPromptTokenEstimate`); null hides the line. */
data class TokenEstimateLine(val text: String, val tone: String)

fun tokenEstimateLine(hasInput: Boolean, pending: Boolean, data: org.json.JSONObject?): TokenEstimateLine? {
    if (!hasInput) return null
    if (pending) return TokenEstimateLine("入力トークンを計算中...", "muted")
    if (data == null) return TokenEstimateLine("入力トークンを計算できませんでした", "error")
    if (!data.optBoolean("countable")) return TokenEstimateLine("このモデルは入力トークン表示対象外です", "muted")
    val incomplete = data.optInt("files_non_text") + data.optInt("files_missing") + data.optInt("files_error") > 0
    val prefix = if (incomplete) "一部のみ " else ""
    val total = String.format(java.util.Locale.US, "%,d", data.optLong("tokens_total"))
    return TokenEstimateLine(
        "入力見積: $prefix$total tokens · 詳細",
        "count",
    )
}
