package com.minashin1120.aiplayground.data

import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.InputStream

data class ThreadItem(
    val id: String,
    val title: String,
    val model: String,
    val isBookmarked: Boolean = false,
    val isTemporary: Boolean = false,
    val projectId: String? = null,
    val projectName: String = "",
    val updatedAt: String = "",
)
data class ChatMessage(val id: String, val role: String, val content: String,
                       val thought: String = "", val files: List<String> = emptyList(),
                       val parentId: Int? = null, val model: String = "",
                       /** Web message meta: token counts, encryption, quote and Skill shown in the bubble footer. */
                       val tokens: Int? = null, val tokensIn: Int? = null, val tokensOut: Int? = null,
                       val tokensContent: Int? = null, val tokensThought: Int? = null,
                       val encrypted: Boolean? = null, val quote: String = "", val skillName: String = "",
                       /** Web `batch_job`: shown as the Batch card above the answer. */
                       val batch: BatchInfo? = null,
                       /** Web `processing_time`: total answer time and its breakdown shown under the bubble. */
                       val processing: ProcessingTime? = null,
                       /** `created_at` (UTC ISO), shown as 作成 in the branch manager. */
                       val createdAt: String = "", val promptOptions: JSONObject? = null, val missingFiles: Set<String> = emptySet(),
                       /** UI-only identity retained when sync replaces a pending message id. Never sent to the server. */
                       val conversationKey: String? = null,
                       /** Server `math_steps_state`: step progress and simplified step texts. */
                       val mathStepsState: MathStepsState? = null,
                       /** Server `job_id` when present, sent as a fallback lookup key for math-steps requests. */
                       val jobId: String? = null)
/**
 * One composer attachment (Web `#upload-list` row). [name] is the send name ("送信名"), [defaultName] what it
 * falls back to; [source] is Web `upload` / `library`. After an image edit, [original] keeps the pre-edit file,
 * sent too when [attachOriginal] ("元画像も添付") is on, and [edited] adds the Web marker hint to the request.
 */
/** Web `processing_time`: non-overlapping answer phases (send/queue/provider/generation/receive). */
data class ProcessingPhase(val key: String, val ms: Long)
data class ProcessingTime(
    val totalMs: Long,
    val firstResponseMs: Long? = null,
    val phases: List<ProcessingPhase> = emptyList(),
    val source: String = "message",
)

fun parseProcessingTime(row: JSONObject?): ProcessingTime? {
    if (row == null) return null
    val total = row.nullableLong("total_ms") ?: return null
    if (total < 0) return null
    val phases = row.optJSONArray("phases")?.let { rows ->
        (0 until rows.length()).mapNotNull { index ->
            val phase = rows.optJSONObject(index) ?: return@mapNotNull null
            val key = phase.optString("key")
            val ms = phase.nullableLong("ms") ?: return@mapNotNull null
            if (key.isBlank() || ms < 0) null else ProcessingPhase(key, ms)
        }
    }.orEmpty()
    return ProcessingTime(
        totalMs = total,
        firstResponseMs = row.nullableLong("first_response_ms")?.takeIf { it >= 0 },
        phases = phases,
        source = row.optString("source", "message"),
    )
}

data class Attachment(
    val name: String,
    val reference: String,
    val mime: String = "",
    val source: String = "upload",
    val defaultName: String = name,
    val original: Attachment? = null,
    val attachOriginal: Boolean = false,
    val edited: Boolean = false,
)

/** Web `MARKER_HINT_TEXT`: sent as `marker_system_prompt` while an edited image is attached. */
const val MARKER_HINT_TEXT = "編集済みの画像を見てください。"

/** Web `collectAttachmentItemsForSend`: each row, then its original when "元画像も添付" is on; duplicates merged. */
fun attachmentItemsForSend(attachments: List<Attachment>): List<Attachment> {
    val items = LinkedHashMap<String, Attachment>()
    fun push(item: Attachment) {
        val previous = items[item.reference]
        if (previous == null) items[item.reference] = item
        else if (previous.source == "library" && item.source == "upload") items[item.reference] = previous.copy(source = "upload")
    }
    attachments.forEach { attachment ->
        push(attachment)
        if (attachment.attachOriginal) attachment.original?.let(::push)
    }
    return items.values.toList()
}
data class ModelInfo(val id: String, val name: String, val provider: String, val providerLabel: String,
                     val mode: String, val capabilities: Set<String>, val deprecated: Boolean,
                     val selectable: Boolean,
                     val description: String = "", val price: String = "", val category: String = "",
                     val implementedAt: String = "", val implementedRank: Int = 0, val emoji: String = "",
                     val tags: Set<String> = emptySet(), val webCatalogOrder: Int = Int.MAX_VALUE,
                     /** Web `MODELS` group icon (`fas fa-star text-yellow-400`) and description, for the picker headers. */
                     val categoryIcon: String = "", val categoryDescription: String = "",
                     val apiId: String = "", val agenticView: Boolean = false,
                     /** Web `getModelCapabilitySearchTerms`: extra words the picker search matches. */
                     val searchTerms: List<String> = emptyList()) {
    fun supports(capability: String) = capability in capabilities
}
data class Account(val id: Int, val name: String, val models: List<ModelInfo>, val defaultModel: String,
                   val encrypted: Boolean)
/** A Bearer token and the server ([origin], `https://host/`) that issued it; null means the official host. */
data class StoredSession(val token: String, val expiresAt: Long, val origin: String? = null)

data class LibraryFile(
    val displayName: String,
    val filepath: String,
    val url: String,
    val thumbnailUrl: String,
    val type: String,
    val ext: String,
    val isFavorite: Boolean,
    val timestamp: Long,
) {
    val isImage: Boolean get() = type == "image" || thumbnailUrl.isNotBlank()
}

data class CodingTarget(val id: String, val code: String, val language: String, val messageId: String)

data class Skill(
    val uuid: String,
    val name: String,
    val description: String,
    val instruction: String,
)

data class ProjectFileItem(
    val id: Int,
    val filepath: String,
    val filename: String,
    val note: String = "",
    val mime: String = "",
    val isImage: Boolean = false,
    val size: Long = 0L,
    val url: String = "",
    val thumbnailUrl: String = "",
)

data class ProjectItem(
    val uuid: String,
    val name: String,
    val description: String = "",
    val instruction: String = "",
    val useVisionForImages: Boolean = false,
    val visionModel: String = "",
    val effectiveVisionModel: String = "",
    val fileCount: Int = 0,
    val threadCount: Int = 0,
    val files: List<ProjectFileItem> = emptyList(),
)

data class Preferences(
    val username: String,
    val defaultModel: String,
    val defaultEnableThinking: Boolean,
    val defaultEnableSearch: Boolean,
    val enterToSend: Boolean,
    val lightModeEnabled: Boolean,
    val autoSearchOnLinks: Boolean,
    val themeColor: String,
    val tempChatTimeoutSeconds: Int,
    val e2eeEnabled: Boolean,
    val twoFactorEnabled: Boolean,
    val hasTotp: Boolean,
    val hasWebauthn: Boolean,
    val sessionCreatedAt: String,
    val sessionExpiresAt: String,
    val deviceName: String,
    val defaultEnableUrlContext: Boolean = false,
    val defaultEnableMaps: Boolean = false,
    val defaultEnablePython: Boolean = false,
    val defaultEnableFileCreation: Boolean = true,
    val defaultEnableSystemPrompt: Boolean = false,
    val defaultEnableMcp: Boolean = true,
    val defaultThinkingLevel: String = "high",
    val defaultThinkingBudget: Int = 4096,
    val defaultReasoningEffort: String = "medium",
    val defaultSafetySetting: String = "default",
    val defaultVisionModel: String = "gemini-3-flash-preview",
    val useLastChatSettings: Boolean = false,
    val branchIncludeProject: Boolean = false,
    val voiceStudioUi: Boolean = true,
    val liquidGlassEnabled: Boolean = false,
    val compactPromptMode: Boolean = false,
    val minimalPromptMode: Boolean = false,
    val promptBarMode: String = "normal",
    val micTranscribeMode: String = "stt_api",
    val sttModel: String = "gpt-4o-mini-transcribe",
    val systemPrompt: String = "",
    val systemPromptEnabled: Boolean = true,
    val applyGlobalSystemPrompt: Boolean = true,
    val applyAutoSystemPromptNotices: Boolean = true,
    val globalSystemPrompt: String = "",
    val globalSystemPromptEnabled: Boolean = true,
    val richPastePromptDefault: String = "",
    val richPastePromptUseCustomDefault: Boolean = false,
    val lastModel: String = "",
    val lastEnableSearch: Boolean = false,
    val lastEnableUrlContext: Boolean = false,
    val lastEnableMaps: Boolean = false,
    val lastEnablePython: Boolean = true,
    val lastEnableFileCreation: Boolean = true,
    val lastEnableThinking: Boolean = false,
    val lastThinkingLevel: String = "high",
    val lastThinkingBudget: Int = 4096,
    val lastReasoningEffort: String = "medium",
    val lastEnableSystemPrompt: Boolean = false,
    val lastEnableMcp: Boolean = true,
    val lastSafetySetting: String = "default",
    val skip2faOnGoogleLogin: Boolean = false,
    val default2faMethod: String = "totp",
    val googleEmail: String = "",
    val minashinEmail: String = "",
    val globalSystemPromptEffective: String = "",
    val globalSystemPromptUsesTimeFallback: Boolean = false,
    val autoSystemPrompts: List<AutoSystemPrompt> = emptyList(),
    val llmTranscribePrompt: String = "",
    val llmTranscribePromptDefault: String = "",
    val enableLatencyMetrics: Boolean = false,
    val enableClientDebugLog: Boolean = false,
    val showHeaderFeedbackButton: Boolean = false,
    val enableServerDiagnosticLog: Boolean = false,
    val serverDiagnosticLogRetentionHours: Int = 1,
    val passkeyOnlyLogin: Boolean = false,
    /** Provider key fields (`openai_key` …) mapped to the server mask; blank when not set. */
    val providerKeys: Map<String, String> = emptyMap(),
    /** Model ids with a model-specific key (values are never sent to the device). */
    val modelApiKeys: Set<String> = emptySet(),
    val geminiBackend: String = "gemini_api",
    val geminiVertexProject: String = "",
    val geminiVertexLocation: String = "global",
    val geminiVertexCredentialsSet: Boolean = false,
    val googleProject: String = "",
    val isAdmin: Boolean = false,
    /** Web `isBotDetectionActive`: rapid sends lock the account and suspicious taps are reported. */
    val botDetectionActive: Boolean = false,
    val googleLinked: Boolean = false,
    val minashinLinked: Boolean = false,
    /** Web `migration_status` / `migration_progress` of the E2EE switch. */
    val migrationStatus: String = "idle",
    val migrationProgress: String = "",
    val defaultGeminiFreeTier: Boolean = false,
    val lastGeminiFreeTier: Boolean = false,
    val defaultGeminiFlex: Boolean = false,
    val lastGeminiFlex: Boolean = false,
    /** 「数学ステップ解説」master switch, prompt-bar default and the gear options (`math_steps_*`). */
    val mathStepsEnabled: Boolean = false,
    val mathStepsConfig: MathStepsConfig = MathStepsConfig(),
    val promptCacheConfig: PromptCacheConfig = PromptCacheConfig(),
    val promptPresets: List<PromptPreset> = emptyList(),
    val defaultMathSteps: Boolean = false,
) {
    val effectivePromptBarMode: String
        get() = when {
            promptBarMode in listOf("normal", "compact", "minimal") -> promptBarMode
            minimalPromptMode -> "minimal"
            compactPromptMode -> "compact"
            else -> "normal"
        }
}

data class McpServerInfo(
    val id: Int,
    val name: String,
    val enabled: Boolean,
    val connectionState: String,
    val authStatus: String,
    val toolCount: Int,
    val isPreset: Boolean,
    val description: String,
    val url: String = "",
    val authType: String = "none",
    val lastError: String = "",
    val oauthClientRegistered: Boolean = false,
    val authHasToken: Boolean = false,
)

data class PromptPreset(val id: String, val name: String, val model: String, val options: JSONObject)

fun parsePresetRows(rows: org.json.JSONArray?): List<PromptPreset> = rows?.let { array -> buildList {
    for (i in 0 until array.length()) {
        val row = array.optJSONObject(i) ?: continue
        if (row.optString("id").isNotBlank() && row.optString("model").isNotBlank()) {
            add(PromptPreset(row.optString("id"), row.optString("name"), row.optString("model"), row.optJSONObject("options") ?: JSONObject()))
        }
    }
} }.orEmpty()

data class FeedbackItem(
    val id: Int,
    /** Random identifier shown to people and used in the API; empty for answers of an older server. */
    val publicId: String,
    val title: String,
    val message: String,
    val status: String,
    val adminReply: String,
    val createdAt: String,
    /** Images attached to the feedback (0 for answers of an older server). */
    val imageCount: Int = 0,
    val images: List<String> = emptyList(),
    // Shown to administrators only (Web `#fb-admin-list`); the server sends the paths to administrators only.
    val userId: Int? = null,
    val agentName: String = "",
    val handledBy: String = "",
    val logFile: String = "",
    val chatFile: String = "",
    val imageDir: String = "",
    /** Web `.fb-replies`: replies by administrators and the sender, oldest first. */
    val replies: List<FeedbackReply> = emptyList(),
)

/** One reply of a feedback (Web `feedbackRepliesHtml`); [author] and [logFile] are sent to administrators only. */
data class FeedbackReply(
    val id: Int,
    /** `admin` or `user` (the sender). */
    val role: String,
    val message: String,
    val createdAt: String,
    val author: String = "",
    val logFile: String = "",
    val imageCount: Int = 0,
    val images: List<String> = emptyList(),
    val imageDir: String = "",
    val chatFile: String = "",
)

/** GET `/api/feedback?all=1`: every feedback for an administrator, otherwise the user's own. */
data class FeedbackList(val items: List<FeedbackItem>, val isAdmin: Boolean)

data class StorageUsage(
    val usedBytes: Long,
    val limitBytes: Long,
    val usedMb: String,
    val limitMb: String,
    val unlimited: Boolean,
)

fun parsePreferences(json: JSONObject): Preferences = Preferences(
    username = json.nullableString("username"),
    defaultModel = json.nullableString("default_model"),
    defaultEnableThinking = json.optBoolean("default_enable_thinking"),
    defaultEnableSearch = json.optBoolean("default_enable_search"),
    enterToSend = json.optBoolean("enter_to_send"),
    lightModeEnabled = json.optBoolean("light_mode_enabled"),
    autoSearchOnLinks = json.optBoolean("auto_search_on_links", true),
    themeColor = json.nullableString("theme_color"),
    tempChatTimeoutSeconds = json.optInt("temp_chat_timeout_seconds", 90),
    e2eeEnabled = json.optBoolean("enable_e2ee"),
    twoFactorEnabled = json.optBoolean("is_2fa_enabled"),
    hasTotp = json.optBoolean("has_totp"),
    hasWebauthn = json.optBoolean("has_webauthn"),
    sessionCreatedAt = json.nullableString("session_created_at"),
    sessionExpiresAt = json.nullableString("session_expires_at"),
    deviceName = json.nullableString("device_name"),
    defaultEnableUrlContext = json.optBoolean("default_enable_url_context"),
    defaultEnableMaps = json.optBoolean("default_enable_maps"),
    defaultEnablePython = json.optBoolean("default_enable_python"),
    defaultEnableFileCreation = json.optBoolean("default_enable_file_creation", true),
    defaultEnableSystemPrompt = json.optBoolean("default_enable_system_prompt"),
    defaultEnableMcp = json.optBoolean("default_enable_mcp", true),
    defaultThinkingLevel = json.nullableString("default_thinking_level").ifBlank { "high" },
    defaultThinkingBudget = json.optInt("default_thinking_budget", 4096),
    defaultReasoningEffort = json.nullableString("default_reasoning_effort").ifBlank { "medium" },
    defaultSafetySetting = json.nullableString("default_safety_setting").ifBlank { "default" },
    defaultVisionModel = json.nullableString("default_vision_model").ifBlank { "gemini-3-flash-preview" },
    useLastChatSettings = json.optBoolean("use_last_chat_settings"),
    branchIncludeProject = json.optBoolean("branch_include_project"),
    voiceStudioUi = json.optBoolean("voice_studio_ui", true),
    liquidGlassEnabled = json.optBoolean("liquid_glass_enabled"),
    compactPromptMode = json.optBoolean("compact_prompt_mode"),
    minimalPromptMode = json.optBoolean("minimal_prompt_mode"),
    promptBarMode = json.nullableString("prompt_bar_mode").ifBlank {
        when {
            json.optBoolean("minimal_prompt_mode") -> "minimal"
            json.optBoolean("compact_prompt_mode") -> "compact"
            else -> "normal"
        }
    },
    micTranscribeMode = json.nullableString("mic_transcribe_mode").ifBlank { "stt_api" },
    sttModel = json.nullableString("stt_model").ifBlank { "gpt-4o-mini-transcribe" },
    systemPrompt = json.nullableString("system_prompt"),
    systemPromptEnabled = json.optBoolean("system_prompt_enabled", true),
    applyGlobalSystemPrompt = json.optBoolean("apply_global_system_prompt", true),
    applyAutoSystemPromptNotices = json.optBoolean("apply_auto_system_prompt_notices", true),
    globalSystemPrompt = json.nullableString("global_system_prompt"),
    globalSystemPromptEnabled = json.optBoolean("global_system_prompt_enabled", true),
    richPastePromptDefault = json.nullableString("rich_paste_prompt_default"),
    richPastePromptUseCustomDefault = json.optBoolean("rich_paste_prompt_use_custom_default"),
    lastModel = json.nullableString("last_model"),
    lastEnableSearch = json.optBoolean("last_enable_search"),
    lastEnableUrlContext = json.optBoolean("last_enable_url_context"),
    lastEnableMaps = json.optBoolean("last_enable_maps"),
    lastEnablePython = json.optBoolean("last_enable_python", true),
    lastEnableFileCreation = json.optBoolean("last_enable_file_creation", true),
    lastEnableThinking = json.optBoolean("last_enable_thinking"),
    lastThinkingLevel = json.nullableString("last_thinking_level").ifBlank { "high" },
    lastThinkingBudget = json.optInt("last_thinking_budget", 4096),
    lastReasoningEffort = json.nullableString("last_reasoning_effort").ifBlank { "medium" },
    lastEnableSystemPrompt = json.optBoolean("last_enable_system_prompt"),
    lastEnableMcp = json.optBoolean("last_enable_mcp", true),
    lastSafetySetting = json.nullableString("last_safety_setting").ifBlank { "default" },
    skip2faOnGoogleLogin = json.optBoolean("skip_2fa_on_google_login"),
    default2faMethod = json.nullableString("default_2fa_method").ifBlank { "totp" },
    googleEmail = json.nullableString("google_email"),
    minashinEmail = json.nullableString("minashin_email"),
    globalSystemPromptEffective = json.nullableString("global_system_prompt_effective"),
    globalSystemPromptUsesTimeFallback = json.optBoolean("global_system_prompt_uses_time_fallback"),
    autoSystemPrompts = json.optJSONObject("auto_system_prompt_notices_config")?.let(::parseAutoSystemPrompts).orEmpty(),
    llmTranscribePrompt = json.nullableString("llm_transcribe_prompt"),
    llmTranscribePromptDefault = json.nullableString("llm_transcribe_prompt_default"),
    enableLatencyMetrics = json.optBoolean("enable_latency_metrics"),
    enableClientDebugLog = json.optBoolean("enable_client_debug_log"),
    showHeaderFeedbackButton = json.optBoolean("show_header_feedback_button"),
    enableServerDiagnosticLog = json.optBoolean("enable_server_diagnostic_log"),
    serverDiagnosticLogRetentionHours = json.optInt("server_diagnostic_log_retention_hours", 1).coerceIn(1, 8760),
    passkeyOnlyLogin = json.optBoolean("passkey_only_login"),
    providerKeys = PROVIDER_KEY_FIELDS.associateWith { json.nullableString(it) },
    modelApiKeys = json.optJSONObject("model_api_keys")?.keys()?.asSequence()?.toSet().orEmpty(),
    geminiBackend = json.nullableString("gemini_backend").ifBlank { "gemini_api" },
    geminiVertexProject = json.nullableString("gemini_vertex_project"),
    geminiVertexLocation = json.nullableString("gemini_vertex_location").ifBlank { "global" },
    geminiVertexCredentialsSet = json.nullableString("gemini_vertex_credentials_json").isNotBlank(),
    googleProject = json.nullableString("google_project"),
    isAdmin = json.optBoolean("is_admin"),
    botDetectionActive = json.optBoolean("bot_detection_active"),
    googleLinked = json.optBoolean("google_linked", json.nullableString("google_email").isNotBlank()),
    minashinLinked = json.optBoolean("minashin_linked", json.nullableString("minashin_email").isNotBlank()),
    migrationStatus = json.nullableString("migration_status").ifBlank { "idle" },
    migrationProgress = json.nullableString("migration_progress"),
    defaultGeminiFreeTier = json.optBoolean("default_gemini_free_tier"),
    lastGeminiFreeTier = json.optBoolean("last_gemini_free_tier"),
    defaultGeminiFlex = json.optBoolean("default_gemini_flex"),
    lastGeminiFlex = json.optBoolean("last_gemini_flex"),
    mathStepsEnabled = json.optBoolean("math_steps_enabled"),
    mathStepsConfig = json.mathStepsConfig(),
    promptCacheConfig = json.promptCacheConfig(),
    defaultMathSteps = json.optBoolean("default_math_steps"),
    promptPresets = parsePresetRows(json.optJSONArray("prompt_presets")),
)

/** Server mask for stored secrets (Web `_SECRET_MASK`): sending it back keeps the stored value. */
const val SECRET_MASK = "********"

val PROVIDER_KEY_FIELDS = listOf(
    "openai_key", "gemini_key", "gemini_free_key", "deepseek_key", "zai_key", "kimi_key", "mistral_key", "ideogram_key", "sarashina_key", "anthropic_key", "xai_key", "google_key",
)

/** One row of the Web "自動注入システムプロンプト" list (`AUTO_SYS_PROMPT_ITEMS`). */
data class AutoSystemPrompt(
    val key: String, val label: String, val enabled: Boolean, val text: String, val defaultText: String,
    val hint: String = "", val barLocked: Boolean = false,
)

/** Web order and labels; the server supplies the current value and default text. */
val AUTO_SYSTEM_PROMPT_ITEMS = listOf(
    Triple("python", "Python 実行案内", ""),
    Triple("deepseek_python", "DeepSeek Python（ツール実行）", ""),
    Triple("gemini_code_execution", "Gemini コード実行（サンドボックスの実行時間制限）", ""),
    Triple("python_file_creation", "Python + ファイル作成（Gemini コード実行時）", ""),
    Triple("gemini_local_python", "Gemini 音声/動画/PDF/DOCX + Python（ローカル実行）", ""),
    Triple("grok_search", "Search補助（Grok）", ""),
    Triple("openai_search", "Search補助（OpenAI/xAI Responses）", ""),
    Triple("marker", "Marker編集時", ""),
    Triple("attachment_names", "添付ファイル名（LLM入力時）", "利用可能変数: {{attachment_names}} / {{attachment_count}}"),
    Triple("quote_source", "引用元（引用して送信時）", "利用可能変数: {{quote_source}}（引用元の発言者と会話内の番号が入ります）"),
    Triple("mathjax", "MathJax（LaTeX数式）", ""),
    Triple("mathcalc", "筆算・縦書き計算図（mathcalc）", ""),
    Triple("image_analysis", "画像解析（Vision Model指示文）", ""),
    Triple("nano_banana_segmentation", "Nano Banana 3 物体セグメンテーション", ""),
    Triple("nano_banana_layer_decomposition", "Nano Banana 3 レイヤー分解", ""),
    Triple("nano_banana_instance_segmentation", "Nano Banana 3 インスタンスセグメンテーション", ""),
    Triple("nano_banana_depth_map", "Nano Banana 3 深度マップ", ""),
    Triple("nano_banana_normal_map", "Nano Banana 3 法線マップ", ""),
    Triple("mcp", "MCP（外部ツール接続）", "利用可能変数: {{mcp_tools}}（接続中のMCPツール一覧が入ります）"),
    Triple("skills", "Skills（保存した指示の利用）", "利用可能変数: {{skills}} / {{skill_count}}"),
    Triple("project_files", "プロジェクト共有ファイル（参照案内）", "利用可能変数: {{project_name}} / {{project_files}} / {{project_file_count}}"),
    Triple("gpt_live_translate", "GPT-Live 同時通訳（話しながら翻訳）", "利用可能変数: {{target_language}}（選択した翻訳先言語名が入ります）"),
    Triple("math_steps_current_step", "数学ステップ（表示中のステップ）", "利用可能変数: {{step_label}} / {{step_content}}"),
)

fun parseAutoSystemPrompts(json: JSONObject): List<AutoSystemPrompt> = AUTO_SYSTEM_PROMPT_ITEMS.map { (key, label, hint) ->
    val row = json.optJSONObject(key)
    AutoSystemPrompt(
        key = key, label = label,
        enabled = row?.optBoolean("enabled", true) ?: true,
        text = row?.nullableString("text").orEmpty(),
        defaultText = row?.nullableString("default_text").orEmpty(),
        hint = hint, barLocked = key == "mcp" || key == "skills",
    )
}

fun parseMcpServers(json: JSONObject): List<McpServerInfo> {
    val rows = json.optJSONArray("servers") ?: return emptyList()
    return (0 until rows.length()).map { index ->
        val row = rows.getJSONObject(index)
        McpServerInfo(
            id = row.optInt("id"),
            name = row.nullableString("name").ifBlank { "MCP" },
            enabled = row.optBoolean("enabled"),
            connectionState = row.nullableString("connection_state"),
            authStatus = row.nullableString("auth_status"),
            toolCount = row.optInt("tool_count"),
            isPreset = row.optBoolean("is_preset"),
            description = row.nullableString("description"),
            url = row.nullableString("url"),
            authType = row.nullableString("auth_type").ifBlank { "none" },
            lastError = row.nullableString("last_error"),
            oauthClientRegistered = row.optBoolean("oauth_client_registered"),
            authHasToken = row.optBoolean("auth_has_token"),
        )
    }
}

fun parseFeedbackItems(json: JSONObject): List<FeedbackItem> {
    val rows = json.optJSONArray("items") ?: return emptyList()
    return (0 until rows.length()).map { index ->
        val row = rows.getJSONObject(index)
        FeedbackItem(
            id = row.optInt("id"),
            publicId = row.nullableString("public_id"),
            title = row.nullableString("title"),
            message = row.nullableString("message"),
            status = row.nullableString("status"),
            adminReply = row.nullableString("admin_reply"),
            createdAt = row.nullableString("created_at"),
            imageCount = row.optInt("image_count"),
            images = row.optJSONArray("images")?.let { arr -> (0 until arr.length()).mapNotNull { arr.optString(it).takeIf(String::isNotBlank) } }.orEmpty(),
            userId = if (row.isNull("user_id")) null else row.optInt("user_id"),
            agentName = row.nullableString("agent_name"),
            handledBy = row.nullableString("handled_by"),
            logFile = row.nullableString("log_file"),
            chatFile = row.nullableString("chat_file"),
            imageDir = row.nullableString("image_dir"),
            replies = parseFeedbackReplies(row),
        )
    }
}

/** `replies` of a feedback; an older server sends only the latest administrator reply (`admin_reply`). */
private fun parseFeedbackReplies(row: JSONObject): List<FeedbackReply> {
    val rows = row.optJSONArray("replies") ?: return row.nullableString("admin_reply").takeIf { it.isNotBlank() }
        ?.let { listOf(FeedbackReply(0, "admin", it, row.nullableString("updated_at"))) }.orEmpty()
    return (0 until rows.length()).mapNotNull { index -> rows.optJSONObject(index) }.map { reply ->
        FeedbackReply(
            id = reply.optInt("id"),
            role = reply.nullableString("role").ifBlank { "user" },
            message = reply.nullableString("message"),
            createdAt = reply.nullableString("created_at"),
            author = reply.nullableString("author"),
            logFile = reply.nullableString("log_file"),
            chatFile = reply.nullableString("chat_file"),
            imageCount = reply.optInt("image_count"),
            images = reply.optJSONArray("images")?.let { arr -> (0 until arr.length()).mapNotNull { arr.optString(it).takeIf(String::isNotBlank) } }.orEmpty(),
            imageDir = reply.nullableString("image_dir"),
        )
    }
}

fun parseFeedbackList(json: JSONObject): FeedbackList = FeedbackList(parseFeedbackItems(json), json.optBoolean("is_admin"))

fun parseStorageUsage(json: JSONObject): StorageUsage = StorageUsage(
    usedBytes = json.optLong("used_bytes"),
    limitBytes = json.optLong("limit_bytes"),
    usedMb = json.optString("used_mb", "0"),
    limitMb = json.optString("limit_mb", "unlimited"),
    unlimited = json.optBoolean("is_unlimited"),
)

fun parseLibraryFiles(json: JSONObject): List<LibraryFile> {
    val rows = json.optJSONArray("files") ?: return emptyList()
    return (0 until rows.length()).map { index ->
        val row = rows.getJSONObject(index)
        LibraryFile(
            displayName = row.nullableString("filename").ifBlank { row.nullableString("original_filename") },
            filepath = row.nullableString("filepath"),
            url = row.nullableString("url"),
            thumbnailUrl = row.nullableString("thumbnail_url"),
            type = row.optString("type", "file"),
            ext = row.optString("ext"),
            isFavorite = row.optBoolean("is_favorite"),
            timestamp = row.optLong("ts", 0L),
        )
    }
}

fun parseSkills(rows: JSONArray): List<Skill> = (0 until rows.length()).map { index ->
    val row = rows.getJSONObject(index)
    Skill(
        uuid = row.nullableString("uuid"),
        name = row.nullableString("name").ifBlank { "Skill" },
        description = row.nullableString("description"),
        instruction = row.nullableString("instruction"),
    )
}

fun parseProjectFile(row: JSONObject): ProjectFileItem = ProjectFileItem(
    id = row.optInt("id"),
    filepath = row.nullableString("filepath"),
    filename = row.nullableString("filename").ifBlank { row.nullableString("original_filename") },
    note = row.nullableString("note"),
    mime = row.nullableString("mime"),
    isImage = row.optBoolean("is_image") || row.nullableString("type") == "image",
    size = row.optLong("size", 0L),
    url = row.nullableString("url"),
    thumbnailUrl = row.nullableString("thumbnail_url"),
)

fun parseProject(row: JSONObject): ProjectItem {
    val fileArray = row.optJSONArray("files")
    val files = if (fileArray != null) {
        (0 until fileArray.length()).mapNotNull { i -> fileArray.optJSONObject(i)?.let(::parseProjectFile) }
    } else emptyList()
    return ProjectItem(
        uuid = row.nullableString("uuid"),
        name = row.nullableString("name").ifBlank { "Project" },
        description = row.nullableString("description"),
        instruction = row.nullableString("instruction"),
        useVisionForImages = row.optBoolean("use_vision_for_images", false),
        visionModel = row.nullableString("vision_model"),
        effectiveVisionModel = row.nullableString("effective_vision_model"),
        fileCount = row.optInt("file_count", files.size),
        threadCount = row.optInt("thread_count", 0),
        files = files,
    )
}

fun parseProjects(rows: JSONArray): List<ProjectItem> = (0 until rows.length()).mapNotNull { index ->
    rows.optJSONObject(index)?.let(::parseProject)
}

/** Web: the Skill candidates show while the whole (trimmed) input starts with `@`; the rest is the filter. */
fun skillMentionQuery(text: String): String? = text.trim().takeIf { it.startsWith("@") }?.substring(1)

/** Web `selectSkillSuggestion`: the input keeps only the text before its last `@`. */
fun replaceSkillMention(text: String): String = text.substringBeforeLast('@', "").trimEnd()

/** Live-only progress cards for streamed search and tool execution. */
enum class CardKind { PYTHON, MCP, CODING, TOOL }

data class StatusCard(
    val id: String,
    val kind: CardKind,
    val label: String,
    val detail: String = "",
    val code: String = "",
    val output: String = "",
    val done: Boolean = false,
    /** The MCP call failed (Web `.mcp-box.mcp-error`). */
    val failed: Boolean = false,
    /** The dashed note under an MCP card: the result summary or the error message. */
    val note: String = "",
    val images: List<String> = emptyList(),
)

data class McpDecision(
    val id: String,
    val jobId: String,
    val serverName: String,
    val toolName: String,
    val argsPreview: String,
)

/** Web `/banned` appeal box: the latest appeal, the block state and the form's result. */
data class BanAppealState(
    val latestAt: String = "",
    val latestStatus: String = "",
    val adminReply: String = "",
    val blocked: Boolean = false,
    val blockReason: String = "",
    val sending: Boolean = false,
    val submitted: Boolean = false,
    val error: String = "",
)

/** Web `showBotLockOverlay` state. */
data class AccountLock(val message: String, val untilMillis: Long)

class ApiException(val status: Int, val payload: JSONObject, val retryAfter: Long = 5) : IOException() {
    val code: String get() = payload.optString("code").ifBlank { payload.optString("error") }
    override val message: String get() = when {
        code == "passkey_unavailable" -> "パスキーでログインできません。「パスキーのみでログイン」を有効にしたアカウントか確認してください。"
        code == "invalid_auth_code" -> "外部ログインを確認できませんでした。もう一度ログインしてください。"
        code == "setup_already_completed" -> "初回設定はすでに完了しています。アプリを再起動してください。"
        status == 401 -> "ログインの有効期限が切れました。もう一度連携してください。"
        code == "invalid_credentials" -> "ユーザー名またはパスワードが正しくありません。"
        code == "username_taken" -> "そのユーザー名はすでに使われています。"
        code == "invalid_username" -> "ユーザー名は3〜80文字で、@は使えません。"
        code == "invalid_password" -> "パスワードは8〜256文字で入力してください。"
        code == "invalid_2fa" -> "2段階認証コードが正しくありません。"
        code == "setup_required" -> "初回設定を完了してください。"
        code == "invalid_vertex_credentials" -> "Vertex AIのサービスアカウントJSONを確認してください。"
        code == "turnstile_required" -> "Webで安全性の確認が必要です。「Web設定」を開いて確認してください。"
        code == "account_locked" -> payload.optString("message").ifBlank { "アカウントが一時的にロックされています。" }
        status >= 500 && status != 503 && (code == "request_blocked" || code == "server_error") -> "サーバーでエラーが発生しました。しばらくしてからお試しください。"
        code == "banned" || code == "request_blocked" -> "アカウントの利用が制限されています。Webで状態を確認してください。"
        status == 429 -> "アクセスが集中しています。${retryAfter}秒以上待って再試行してください。"
        status == 503 -> "サービスを一時的に利用できません。しばらくしてからお試しください。"
        else -> payload.optString("error", "通信エラー（HTTP $status）").take(500)
    }
}

fun JSONArray.strings(): List<String> = (0 until length()).map { getString(it) }
fun JSONObject.nullableString(name: String): String = if (isNull(name)) "" else optString(name)
fun parseThreadItem(row: JSONObject): ThreadItem = ThreadItem(
    id = row.get("id").toString(),
    title = row.nullableString("title"),
    model = row.nullableString("last_model"),
    isBookmarked = row.optBoolean("is_bookmarked"),
    isTemporary = row.optBoolean("is_temporary"),
    projectId = row.nullableString("project_id").ifBlank { null },
    projectName = row.nullableString("project_name"),
    updatedAt = row.nullableString("updated_at"),
)
fun parseModels(json: JSONObject): List<ModelInfo> {
    val rows = json.optJSONArray("models")
    if (rows == null) return json.optJSONArray("model_ids")?.strings().orEmpty().map {
        ModelInfo(it, it, "", "", "chat", setOf("chat", "attachments"), false, true)
    }
    return (0 until rows.length()).map { index ->
        val row = rows.getJSONObject(index)
        ModelInfo(
            id = row.getString("id"), name = row.optString("name", row.getString("id")),
            provider = row.optString("provider"), providerLabel = row.optString("provider_label"),
            mode = row.optString("mode", "chat"),
            capabilities = row.optJSONArray("capabilities")?.strings()?.toSet().orEmpty(),
            deprecated = row.optBoolean("deprecated"), selectable = row.optBoolean("selectable", true),
            description = row.nullableString("description"), price = row.nullableString("price"),
            category = row.nullableString("category"), implementedAt = row.nullableString("implementedAt"),
            implementedRank = row.optInt("implementedRank"), emoji = row.nullableString("emoji"),
            tags = row.optJSONArray("tags")?.strings()?.toSet().orEmpty(),
        )
    }
}
fun parseMessage(row: JSONObject): ChatMessage {
    val attachmentText = row.nullableString("image_url")
    val files = if (attachmentText.isBlank()) emptyList() else runCatching {
        JSONArray(attachmentText).strings()
    }.getOrElse { listOf(attachmentText) }
    return ChatMessage(row.get("id").toString(), row.optString("role"), row.nullableString("content"),
        row.nullableString("thought_data"), files,
        parentId = if (row.isNull("parent_id")) null else row.optInt("parent_id"),
        model = row.nullableString("model"),
        tokens = row.nullableInt("tokens"), tokensIn = row.nullableInt("tokens_in"),
        tokensOut = row.nullableInt("tokens_out"), tokensContent = row.nullableInt("tokens_content"),
        tokensThought = row.nullableInt("tokens_thought"),
        encrypted = if (row.has("is_encrypted") && !row.isNull("is_encrypted")) row.optBoolean("is_encrypted") else null,
        quote = row.nullableString("quote_text"),
        skillName = row.nullableString("skill_name").ifBlank { row.nullableString("skill_name") },
        batch = parseBatchInfo(row), processing = parseProcessingTime(row.optJSONObject("processing_time")),
        createdAt = row.nullableString("created_at"),
        promptOptions = row.optJSONObject("prompt_options"),
        missingFiles = row.optJSONArray("missing_files")?.strings()?.toSet() ?: emptySet(),
        mathStepsState = MathStepsState.parse(row.opt("math_steps_state")),
        jobId = row.nullableString("job_id").ifBlank { null })
}

fun parseMessages(json: JSONObject): List<ChatMessage> {
    val rows = json.optJSONArray("messages") ?: JSONArray()
    return (0 until rows.length()).map { index -> parseMessage(rows.getJSONObject(index)) }
}

/** Integer field that may be absent or JSON null. */
fun JSONObject.nullableInt(name: String): Int? =
    if (!has(name) || isNull(name)) null else optDouble(name).takeIf { !it.isNaN() }?.toInt()

/** Long field that may be absent or JSON null. */
fun JSONObject.nullableLong(name: String): Long? =
    if (!has(name) || isNull(name)) null else optDouble(name).takeIf { !it.isNaN() }?.toLong()

/** Cache tokens reported by saved API calls; null when no call reported cache fields. */
data class CacheUsage(val read: Int, val write: Int, val ttls: Map<String, Int> = emptyMap())

fun cacheUsage(thought: String): CacheUsage? {
    if (!thought.contains("cache_")) return null
    val calls = runCatching { JSONObject(thought).optJSONArray("pricing_calls") }.getOrNull() ?: return null
    var read = 0; var write = 0; var known = false
    val ttls = mutableMapOf<String, Int>()
    for (index in 0 until calls.length()) {
        val call = calls.optJSONObject(index) ?: continue
        val readTokens = call.nullableInt("cache_read_tokens")
        val writeTokens = call.nullableInt("cache_write_tokens")
        var ttlTotal = 0
        for (ttl in listOf("5m", "1h", "30m", "12h")) {
            val value = call.nullableInt("cache_write_${ttl}_tokens") ?: continue
            ttls[ttl] = (ttls[ttl] ?: 0) + value
            ttlTotal += value
            known = true
        }
        if (readTokens != null || writeTokens != null) known = true
        read += readTokens ?: 0
        write += maxOf(writeTokens ?: 0, ttlTotal)
    }
    return if (known) CacheUsage(read, write, ttls) else null
}

/** Web `parseContextInputTokensFromThought`: extracts single-request input tokens from thought JSON. */
private fun parseContextInputTokensFromThought(thought: String): Int? {
    if (thought.isBlank()) return null
    val meta = runCatching { JSONObject(thought) }.getOrNull() ?: return null
    fun nonNegInt(obj: JSONObject, key: String): Int? {
        if (!obj.has(key) || obj.isNull(key)) return null
        val n = obj.optDouble(key, Double.NaN)
        return if (!n.isNaN() && n >= 0.0) n.toInt() else null
    }
    nonNegInt(meta, "context_input_tokens")?.let { return it }
    val calls = meta.optJSONArray("pricing_calls")
    if (calls != null && calls.length() > 0) {
        for (i in calls.length() - 1 downTo 0) {
            val row = calls.optJSONObject(i) ?: continue
            val rowIn = nonNegInt(row, "input_tokens")
            val rowOut = nonNegInt(row, "output_tokens")
            if (rowIn != null && rowOut != null) return rowIn
        }
        for (i in calls.length() - 1 downTo 0) {
            val row = calls.optJSONObject(i) ?: continue
            nonNegInt(row, "input_tokens")?.let { return it }
        }
    }
    return nonNegInt(meta, "pricing_input_tokens")
}

/** Web `estimateContextTokens`: current context window usage based on the latest assistant turn + trailing user turns. */
fun estimateContextTokens(messages: List<ChatMessage>): Int {
    var trailingUser = 0
    for (i in messages.lastIndex downTo 0) {
        val m = messages[i]
        if (m.role == "assistant") {
            val baseIn = parseContextInputTokensFromThought(m.thought) ?: m.tokensIn?.takeIf { it >= 0 }
            val contentOut = m.tokensContent?.takeIf { it >= 0 }
            val totalOut = m.tokensOut?.takeIf { it >= 0 }
            val thoughtOut = m.tokensThought?.takeIf { it >= 0 }
            val baseOut = when {
                contentOut != null -> contentOut
                totalOut != null -> if (thoughtOut != null) maxOf(0, totalOut - thoughtOut) else totalOut
                else -> 0
            }
            if (baseIn != null) return baseIn + baseOut + trailingUser
            m.tokens?.takeIf { it >= 0 }?.let { return it + trailingUser }
            if (baseOut > 0) return baseOut + trailingUser
            continue
        }
        if (m.role == "user") {
            val userTok = m.tokensIn?.takeIf { it >= 0 } ?: m.tokens?.takeIf { it >= 0 }
            if (userTok != null) trailingUser += userTok
        }
    }
    return trailingUser
}

/** Web `buildTokenTotals`: sums per-message totals and estimates current context tokens; a field is null when no message reported it. */
data class TokenTotals(val total: Int, val tokensIn: Int?, val tokensOut: Int?, val tokensContent: Int?, val tokensThought: Int?,
                       val cacheRead: Int? = null, val cacheWrite: Int? = null, val cacheWriteTtls: Map<String, Int> = emptyMap(),
                       val context: Int = total)

fun buildTokenTotals(messages: List<ChatMessage>): TokenTotals {
    var total = 0
    var sumIn = 0; var hasIn = false
    var sumOut = 0; var hasOut = false
    var sumContent = 0; var hasContent = false
    var sumThought = 0; var hasThought = false
    var sumCacheRead = 0; var sumCacheWrite = 0; var hasCache = false
    val cacheTtls = mutableMapOf<String, Int>()
    messages.forEach { m ->
        val rowTotal = m.tokens ?: if (m.tokensIn != null || m.tokensOut != null) (m.tokensIn ?: 0) + (m.tokensOut ?: 0) else null
        if (rowTotal != null) total += rowTotal
        m.tokensIn?.let { sumIn += it; hasIn = true }
        m.tokensOut?.let { sumOut += it; hasOut = true }
        m.tokensContent?.let { sumContent += it; hasContent = true }
        m.tokensThought?.let { sumThought += it; hasThought = true }
        cacheUsage(m.thought)?.let { usage ->
            sumCacheRead += usage.read; sumCacheWrite += usage.write; hasCache = true
            usage.ttls.forEach { (ttl, value) -> cacheTtls[ttl] = (cacheTtls[ttl] ?: 0) + value }
        }
    }
    val contextTokens = estimateContextTokens(messages)
    return TokenTotals(total, sumIn.takeIf { hasIn }, sumOut.takeIf { hasOut }, sumContent.takeIf { hasContent }, sumThought.takeIf { hasThought },
        sumCacheRead.takeIf { hasCache }, sumCacheWrite.takeIf { hasCache }, if (hasCache) cacheTtls else emptyMap(),
        context = contextTokens)
}

/** Web bubble footer token label: `In a / Out b (Thought c)`, or `N tokens`, or null. */
fun messageTokenLabel(message: ChatMessage): String? {
    val parts = buildList {
        message.tokensIn?.let { add("In $it") }
        message.tokensOut?.let { out ->
            add(if ((message.tokensThought ?: 0) > 0) "Out $out (Thought ${message.tokensThought})" else "Out $out")
        }
    }
    return when {
        parts.isNotEmpty() -> parts.joinToString(" / ")
        message.tokens != null -> "${message.tokens} tokens"
        else -> null
    }
}

/** Numeric database id, or null for local optimistic messages. */
fun numericId(message: ChatMessage): Int? = message.id.toIntOrNull()

/** Active branch path ending at [leafId], oldest first. Falls back to the newest message. */
fun activeBranchPath(messages: List<ChatMessage>, leafId: Int?): List<ChatMessage> {
    val byId = messages.mapNotNull { message -> numericId(message)?.let { it to message } }.toMap()
    if (byId.isEmpty()) return messages
    val start = leafId?.let { byId[it] } ?: byId.values.maxByOrNull { numericId(it) ?: 0 } ?: return messages
    val path = ArrayDeque<ChatMessage>()
    val seen = HashSet<Int>()
    var current: ChatMessage? = start
    while (current != null) {
        val id = numericId(current) ?: break
        if (!seen.add(id)) break
        path.addFirst(current)
        current = current.parentId?.let { byId[it] }
    }
    return path.toList()
}

/** Messages that share one parent, used for branch navigation. */
fun siblingGroup(messages: List<ChatMessage>, message: ChatMessage): List<ChatMessage> =
    messages.filter { numericId(it) != null && it.parentId == message.parentId }
        .sortedBy { numericId(it) ?: 0 }

/** Follows the highest-id child chain from [startId] to the latest leaf of that branch. */
fun latestLeafId(messages: List<ChatMessage>, startId: Int): Int {
    val children = messages.groupBy { it.parentId }
    var current = startId
    while (true) {
        val next = children[current]?.mapNotNull { numericId(it) }?.maxOrNull() ?: return current
        current = next
    }
}

/** Extracts role and plain text from the server PDF payload for native rendering. */
fun parsePdfMessages(payload: JSONObject): List<ChatMessage> {
    val rows = payload.optJSONArray("messages") ?: return emptyList()
    return (0 until rows.length()).map { index ->
        val row = rows.getJSONObject(index)
        ChatMessage(index.toString(), row.optString("role"), row.nullableString("content"),
            row.nullableString("thought_text"))
    }
}

/** Merges the code and output events that share one Python execution id. */
fun upsertPythonCard(cards: List<StatusCard>, payload: JSONObject): List<StatusCard> {
    val id = payload.optString("id").ifBlank { "python" }
    val code = payload.optString("code")
    val output = payload.optString("output")
    val index = cards.indexOfFirst { it.kind == CardKind.PYTHON && it.id == id }
    val previous = if (index >= 0) cards[index] else null
    val card = StatusCard(
        id = id, kind = CardKind.PYTHON, label = "Python",
        code = code.ifBlank { previous?.code.orEmpty() },
        output = output.ifBlank { previous?.output.orEmpty() },
        done = payload.has("output") || previous?.done == true,
        images = payload.optJSONArray("images")?.let { images ->
            (0 until images.length()).mapNotNull { images.optString(it).takeIf(String::isNotBlank) }
        } ?: previous?.images.orEmpty(),
    )
    return if (index >= 0) cards.toMutableList().also { it[index] = card } else cards + card
}

/** Renders structured tool events without leaking raw protocol JSON into the answer text. */
/**
 * Web `handleMcpStreamEvent`: `start` adds a running card, `result` marks it done with the first line of
 * the summary, `error` marks it failed with the message. Decision events do not create cards.
 */
fun upsertMcpCard(cards: List<StatusCard>, payload: JSONObject?): List<StatusCard> {
    val type = payload?.optString("type").orEmpty()
    if (payload == null || type !in setOf("start", "result", "error")) return cards
    val id = payload.optString("id").ifBlank { "mcp_" + cards.count { it.kind == CardKind.MCP } }
    val tool = payload.optString("tool_name").ifBlank { payload.optString("internal_name") }
    val label = "${payload.optString("server_name").ifBlank { "MCP" }} / $tool"
    val index = cards.indexOfFirst { it.kind == CardKind.MCP && it.id == id }
    val card = when (type) {
        "start" -> if (index >= 0) return cards else StatusCard(id, CardKind.MCP, label)
        "result" -> StatusCard(id, CardKind.MCP, label, done = true,
            note = payload.optString("summary").lineSequence().firstOrNull().orEmpty().take(220))
        else -> StatusCard(id, CardKind.MCP, label, done = true, failed = true,
            note = payload.optString("message").ifBlank { "MCPツールの実行に失敗しました" }.take(300))
    }
    return if (index >= 0) cards.toMutableList().also { it[index] = card } else cards + card
}

/**
 * Web `appendCodingLiveDiff`: one "Live Code Changes" entry per edit ([StatusCard.label] is the
 * "Edit n · language" line, [StatusCard.output] the diff); a repeated edit index is ignored.
 */
fun appendCodingDiff(cards: List<StatusCard>, payload: JSONObject?): List<StatusCard> {
    val diff = payload?.optString("diff").orEmpty()
    if (payload == null || diff.isEmpty()) return cards
    val editIndex = payload.optInt("edit_index", 0).coerceAtLeast(0)
    val id = if (editIndex > 0) "coding-edit-$editIndex" else "coding-${cards.count { it.kind == CardKind.CODING }}"
    if (editIndex > 0 && cards.any { it.kind == CardKind.CODING && it.id == id }) return cards
    val repair = payload.optInt("repair_attempt", 0).takeIf { it > 0 }?.let { " · Auto repair $it" }.orEmpty()
    val language = payload.optString("language").ifBlank { "text" }
    return cards + StatusCard(id, CardKind.CODING, "Edit $editIndex · $language$repair", output = diff, done = true)
}

fun upsertToolCard(cards: List<StatusCard>, type: String, content: Any?): List<StatusCard> {
    val payload = content as? JSONObject
    if (type == "mcp") return upsertMcpCard(cards, payload)
    if (type.startsWith("mcp")) return cards
    if (type == "coding_diff") return appendCodingDiff(cards, payload)
    val kind = CardKind.TOOL
    val id = payload?.optString("id")?.takeIf { it.isNotBlank() }
        ?: payload?.optString("tool_call_id")?.takeIf { it.isNotBlank() }
        ?: payload?.optString("target_id")?.takeIf { it.isNotBlank() }
        ?: "${kind.name.lowercase()}-${cards.count { it.kind == kind }}"
    val innerType = payload?.optString("type").orEmpty()
    val done = type.endsWith("resolved") || payload?.optBoolean("done") == true ||
        type == "coding_diff" || innerType in setOf("result", "error", "decision_resolved")
    val label = when (kind) {
        CardKind.MCP -> payload?.optString("tool_name")?.ifBlank { "MCPツール" } ?: "MCPツール"
        CardKind.CODING -> "Coding差分"
        else -> payload?.optString("name")?.ifBlank { "ツール" } ?: "ツール"
    }
    val detail = payload?.optString("message").orEmpty()
        .ifBlank { payload?.optString("summary").orEmpty() }
        .ifBlank { payload?.optString("status").orEmpty() }
    val output = when (kind) {
        CardKind.CODING -> payload?.optString("diff").orEmpty()
        else -> payload?.optString("output").orEmpty().ifBlank { payload?.optString("result").orEmpty() }
    }
    val card = StatusCard(id, kind, label, detail = detail, output = output, done = done)
    val index = cards.indexOfFirst { it.kind == kind && it.id == id }
    return if (index >= 0) cards.toMutableList().also { it[index] = card } else cards + card
}

private val IMAGE_EXTENSIONS = setOf("png", "jpg", "jpeg", "gif", "webp", "bmp", "heic", "heif", "avif")
private val AUDIO_EXTENSIONS = setOf("wav", "mp3", "m4a", "ogg", "flac", "aac", "opus")
private val VIDEO_EXTENSIONS = setOf("mp4", "mov", "mkv", "avi", "m4v", "webm", "3gp")
private val TEXT_EXTENSIONS = setOf("txt", "md", "markdown", "json", "yaml", "yml", "csv", "tsv", "log",
    "py", "js", "ts", "tsx", "jsx", "html", "css", "xml", "kt", "java", "c", "cpp", "h", "sh", "sql")

/** Categories used to pick a MIME-appropriate attachment preview and label. */
enum class AttachmentKind { IMAGE, AUDIO, VIDEO, PDF, TEXT, FILE }

fun attachmentKind(name: String, mime: String = ""): AttachmentKind {
    val ext = name.substringBefore('?').substringAfterLast('.', "").lowercase()
    val type = mime.substringBefore(';').trim().lowercase()
    return when {
        ext in IMAGE_EXTENSIONS || type.startsWith("image/") -> AttachmentKind.IMAGE
        ext in AUDIO_EXTENSIONS || type.startsWith("audio/") -> AttachmentKind.AUDIO
        ext in VIDEO_EXTENSIONS || type.startsWith("video/") -> AttachmentKind.VIDEO
        ext == "pdf" || type == "application/pdf" -> AttachmentKind.PDF
        ext in TEXT_EXTENSIONS || type.startsWith("text/") -> AttachmentKind.TEXT
        else -> AttachmentKind.FILE
    }
}

fun attachmentKindIcon(kind: AttachmentKind): String = when (kind) {
    AttachmentKind.IMAGE -> "🖼"
    AttachmentKind.AUDIO -> "🎵"
    AttachmentKind.VIDEO -> "🎬"
    AttachmentKind.PDF -> "📄"
    AttachmentKind.TEXT -> "📝"
    AttachmentKind.FILE -> "📎"
}

/** Best-effort extension for providers that only report a MIME type (e.g. FileProvider). */
fun extensionForMime(mime: String): String = when (mime.substringBefore(';').trim().lowercase()) {
    "image/jpeg" -> "jpg"
    "image/png" -> "png"
    "image/webp" -> "webp"
    "image/gif" -> "gif"
    "image/heic" -> "heic"
    "image/heif" -> "heif"
    "audio/mpeg" -> "mp3"
    "audio/mp4", "audio/m4a", "audio/x-m4a" -> "m4a"
    "audio/wav", "audio/x-wav" -> "wav"
    "audio/ogg" -> "ogg"
    "audio/flac" -> "flac"
    "video/mp4" -> "mp4"
    "video/quicktime" -> "mov"
    "video/webm" -> "webm"
    "application/pdf" -> "pdf"
    "text/plain" -> "txt"
    else -> ""
}

fun formatByteSize(bytes: Long): String {
    if (bytes < 0) return ""
    if (bytes < 1024) return "$bytes B"
    val units = listOf("KB", "MB", "GB")
    var value = bytes.toDouble() / 1024
    var unit = 0
    while (value >= 1024 && unit < units.lastIndex) { value /= 1024; unit++ }
    return if (value >= 10 || value % 1.0 == 0.0) "${value.toInt()} ${units[unit]}"
    else String.format(java.util.Locale.US, "%.1f %s", value, units[unit])
}

fun isImageReference(reference: String): Boolean =
    reference.substringBefore('?').substringAfterLast('.', "").lowercase() in IMAGE_EXTENSIONS

/**
 * Accepts only a same-origin attachment reference. Provider URLs, other hosts and
 * path traversal are rejected so the Bearer token is never attached to foreign hosts.
 */
fun fileReferencePath(value: String): String? {
    val raw = value.trim()
    if (raw.isEmpty()) return null
    val path = if (raw.startsWith("http://") || raw.startsWith("https://")) {
        val base = ServerOrigin.current
        val url = raw.toHttpUrlOrNull() ?: return null
        if (url.scheme != base.scheme || url.host != base.host || url.port != base.port) return null
        url.encodedPath
    } else raw
    val stripped = when {
        path.startsWith("/files/") -> path.removePrefix("/files/")
        path.startsWith("files/") -> path.removePrefix("files/")
        else -> path
    }
    if (stripped.isEmpty() || stripped.startsWith('/')) return null
    if (stripped.contains("://") || stripped.contains(':') || stripped.contains('?') || stripped.contains('#')) return null
    val segments = stripped.split('/')
    if (segments.any { it.isBlank() || it == ".." }) return null
    return stripped
}

/** A pending WebAuthn ceremony that the UI must run through Credential Manager. */
data class CredentialRequest(val kind: String, val transactionId: String, val publicKeyJson: String)

data class PasskeyInfo(val id: String, val name: String, val createdAt: String?)

data class SecurityInfo(
    val is2faEnabled: Boolean,
    val hasTotp: Boolean,
    val hasWebauthn: Boolean,
    val default2fa: String,
    val passkeyOnlyLogin: Boolean,
    val skip2faOnGoogle: Boolean,
    val passkeys: List<PasskeyInfo>,
)

fun parseSecurityInfo(json: JSONObject): SecurityInfo {
    val keys = json.optJSONArray("passkeys") ?: JSONArray()
    val passkeys = buildList {
        for (index in 0 until keys.length()) {
            val item = keys.optJSONObject(index) ?: continue
            val id = item.nullableString("id") ?: continue
            add(PasskeyInfo(id, item.nullableString("name") ?: "パスキー", item.nullableString("created_at")))
        }
    }
    return SecurityInfo(
        is2faEnabled = json.optBoolean("is_2fa_enabled"),
        hasTotp = json.optBoolean("has_totp"),
        hasWebauthn = json.optBoolean("has_webauthn"),
        default2fa = json.nullableString("default_2fa_method").ifBlank { "totp" },
        passkeyOnlyLogin = json.optBoolean("passkey_only_login"),
        skip2faOnGoogle = json.optBoolean("skip_2fa_on_google_login"),
        passkeys = passkeys,
    )
}

fun readBoundedUtf8(input: InputStream, limit: Int): String {
    return String(readBoundedBytes(input, limit.toLong()), Charsets.UTF_8)
}

fun readBoundedBytes(input: InputStream, limit: Long): ByteArray {
    val output = ByteArrayOutputStream()
    val buffer = ByteArray(8192)
    var total = 0L
    while (true) {
        val count = input.read(buffer)
        if (count < 0) break
        total += count
        if (total > limit) throw IOException("応答が大きすぎます。表示件数を減らしてください。")
        output.write(buffer, 0, count)
    }
    return output.toByteArray()
}

/**
 * The pending / streaming answer bubble of the Web (`sendMessage`): the skeleton with its status and
 * sub line until the first answer event, the search box, image analysis, the reasoning placeholder
 * and a stream error.
 */
/** Chronological entry shown above the streamed answer text during live streaming. */
sealed class LiveTimelineEntry {
    abstract val id: String
    data class Thought(override val id: String, val text: String) : LiveTimelineEntry()
    data class Python(override val id: String) : LiveTimelineEntry()
}

/** Appends a thought delta to the chronological live timeline, grouping consecutive thought deltas. */
fun appendLiveThought(live: LiveAnswer, delta: String): LiveAnswer {
    if (delta.isEmpty()) return live.copy(thoughtPlaceholder = null)
    val timeline = live.timeline.toMutableList()
    val last = timeline.lastOrNull()
    if (last is LiveTimelineEntry.Thought) {
        timeline[timeline.lastIndex] = last.copy(text = last.text + delta)
    } else {
        timeline += LiveTimelineEntry.Thought("live-thought-${timeline.count { it is LiveTimelineEntry.Thought }}", delta)
    }
    return live.copy(thoughtPlaceholder = null, timeline = timeline)
}

/** Registers a Python execution card in the chronological live timeline on first appearance. */
fun appendLivePython(live: LiveAnswer, id: String): LiveAnswer {
    val cardId = id.ifBlank { "python" }
    if (live.timeline.any { it is LiveTimelineEntry.Python && it.id == cardId }) return live
    return live.copy(timeline = live.timeline + LiveTimelineEntry.Python(cardId))
}

data class LiveAnswer(
    val model: String = "",
    /** `.skeleton-status`; null once the first answer event arrived (`beginPendingToStreamTransition`). */
    val pendingStatus: String? = null,
    val pendingSub: String = "",
    val pendingStartedAt: Long? = null,
    /** `markApiAccepted` ran (the status only moves to 接続完了 once). */
    val accepted: Boolean = false,
    /** `search_status`: "searching", "done" (Search complete, removed after 2s) or "". */
    val search: String = "",
    val imageAnalysis: String? = null,
    /** The collapsed "Thinking Process" placeholder shown for reasoning requests until thoughts arrive. */
    val thoughtPlaceholder: String? = null,
    /** Chronological Thinking / Python entries shown above the streamed answer text. */
    val timeline: List<LiveTimelineEntry> = emptyList(),
    val error: String? = null,
)

/** Web `getPendingSkeletonKind`. */
fun pendingSkeletonKind(model: String): String {
    val m = model.lowercase()
    return when {
        m.contains("video") || m.startsWith("veo") || m.startsWith("sora") -> "video"
        m.contains("tts") || m.contains("transcribe") || m.contains("realtime") || m.contains("voice") ||
            m.contains("native-audio") || (m.contains("live") && m.contains("gemini")) -> "audio"
        m.contains("gpt-image") || m.contains("imagine-image") || m.startsWith("ideogram-") || (m.contains("image") && !m.contains("vision")) ||
            (m.contains("gemini") && (m.contains("image") || m.contains("nano"))) -> "image"
        m.contains("ocr") -> "text"
        m.contains("build") || m.contains("code-fast") || m.contains("coding") -> "code"
        else -> "text"
    }
}

/** Web `shouldShowReasoningProgress`: reasoning was requested for a model that streams reasoning. */
fun showsReasoningProgress(model: String, enableThinking: Boolean, effort: String): Boolean {
    val m = model.lowercase()
    val requested = enableThinking || (effort.isNotBlank() && effort.lowercase() != "none")
    val capable = m.contains("gemini") || m.contains("o1") || m.contains("o3") || m.contains("gpt-5") || m.contains("gpt-6") ||
        (m.contains("reasoning") && !m.contains("non-reasoning"))
    return requested && capable
}

/** Server thought_data may carry provider metadata; only its text belongs in Thinking Process. */
internal fun reasoningText(raw: String): String {
    val value = raw.trim()
    return when {
        value.startsWith("{") -> runCatching { JSONObject(value).optString("text").takeUnless { it == "null" }.orEmpty() }.getOrDefault(raw)
        value.startsWith("[") -> runCatching {
            val parts = JSONArray(value)
            (0 until parts.length()).mapNotNull { index ->
                when (val part = parts.opt(index)) {
                    is String -> part
                    is JSONObject -> part.optString("text").takeIf { it.isNotBlank() && it != "null" }
                    else -> null
                }
            }.joinToString("\n")
        }.getOrDefault(raw)
        else -> raw
    }
}

/** Match the server prompt-options allowlist; never persist request text or credentials here. */
internal fun promptOptionsRecord(body: JSONObject): JSONObject = JSONObject().apply {
    listOf(
        "turn_time_notice", "canvas_mode", "coding_mode", "math_steps", "browser_fast_mode", "batch_mode", "enable_search", "gemini_free_tier",
        "gemini_flex",
        "enable_url_context", "enable_maps", "enable_python", "enable_file_creation", "enable_mcp",
        "enable_skills", "enable_thinking", "thinking_level", "thinking_budget", "reasoning_effort", "safety_setting",
        "enable_prompt_caching", "prompt_cache_ttl", "image_vision_model", "image_mask", "tts_voice", "tts_voice_custom",
        "tts_language", "tts_speed", "image_size", "image_quality", "image_complexity", "image_format",
        "image_compression", "image_frame_count", "image_frame_duration_ms",
        "gemini_image_aspect", "gemini_image_size", "gemini_image_background", "gemini_image_format", "gemini_image_task",
        "gemini_image_custom_size", "gemini_image_search", "gemini_person_generation",
        "grok_image_aspect", "grok_image_resolution",
        "grok_image_quality", "grok_image_format", "grok_image_count", "ideogram_operation", "ideogram_aspect",
        "ideogram_resolution", "ideogram_quality", "ideogram_speed", "ideogram_magic_prompt", "ideogram_style_type",
        "ideogram_count", "ideogram_seed", "xai_temperature", "xai_top_p", "xai_max_completion_tokens",
        "xai_seed", "xai_presence_penalty", "xai_frequency_penalty", "xai_response_format", "xai_tool_choice",
        "xai_parallel_tool_calls", "xai_logprobs", "xai_top_logprobs", "grok_video_duration", "grok_video_aspect",
        "grok_video_resolution", "gemini_video_duration", "gemini_video_aspect", "gemini_video_resolution", "music_instrumental",
        "ocr_table_format", "ocr_extract_header", "ocr_extract_footer", "ocr_include_blocks", "ocr_include_image_base64",
        "ocr_pages", "waifu2x_arch", "waifu2x_style", "waifu2x_scale", "waifu2x_noise", "waifu2x_compute",
        "realesrgan_model", "realesrgan_outscale", "realesrgan_denoise", "realesrgan_compute"
    ).forEach { key -> if (body.has(key) && !body.isNull(key)) put(key, body.get(key)) }
}

/** Search completion is message metadata, independent of whether the provider exposes thoughts. */
internal fun reasoningSearchUsed(raw: String): Boolean =
    runCatching { JSONObject(raw).optBoolean("search_used") }.getOrDefault(false)

/** Replay only the text belonging to this unchanged user turn. */
internal fun savedPromptText(row: JSONObject): String? = runCatching {
    val record = JSONObject(row.optString("thought_data"))
    val text = record.opt("prompt_text")
    if (text is String && record.optString("prompt_source") == row.optString("content") &&
        record.optString("prompt_quote") == row.optString("quote_text").takeIf { it != "null" }.orEmpty()) text else null
}.getOrNull()
