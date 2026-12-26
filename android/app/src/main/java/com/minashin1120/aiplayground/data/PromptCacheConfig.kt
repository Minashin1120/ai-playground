package com.minashin1120.aiplayground.data

import org.json.JSONObject

/**
 * Per-user PromptCache settings (server `prompt_cache_config`).
 * Shared between Web and Android so auto-enable threshold stays synced across clients.
 */
data class PromptCacheConfig(
    val autoEnableEnabled: Boolean = false,
    val autoEnableThreshold: Int = DEFAULT_AUTO_THRESHOLD,
) {
    fun normalized(): PromptCacheConfig = copy(
        autoEnableThreshold = autoEnableThreshold.coerceIn(MIN_AUTO_THRESHOLD, MAX_AUTO_THRESHOLD),
    )

    fun toJson(): JSONObject {
        val safe = normalized()
        return JSONObject()
            .put("auto_enable_enabled", safe.autoEnableEnabled)
            .put("auto_enable_threshold", safe.autoEnableThreshold)
    }

    companion object {
        const val MIN_AUTO_THRESHOLD = 1
        const val MAX_AUTO_THRESHOLD = 10_000_000
        const val DEFAULT_AUTO_THRESHOLD = 10_000

        fun parse(raw: Any?): PromptCacheConfig {
            val json = when (raw) {
                is JSONObject -> raw
                is String -> runCatching { JSONObject(raw) }.getOrNull()
                else -> null
            } ?: return PromptCacheConfig()
            val enabledRaw = json.opt("auto_enable_enabled")
            val enabled = when (enabledRaw) {
                is Boolean -> enabledRaw
                is String -> enabledRaw.trim().lowercase() in setOf("1", "true", "yes", "on")
                is Number -> enabledRaw.toInt() != 0
                else -> false
            }
            val threshRaw = json.opt("auto_enable_threshold")
            val parsedThreshold = when (threshRaw) {
                is Boolean -> DEFAULT_AUTO_THRESHOLD
                is Number -> threshRaw.toInt()
                is String -> threshRaw.trim().toDoubleOrNull()?.toInt() ?: DEFAULT_AUTO_THRESHOLD
                else -> DEFAULT_AUTO_THRESHOLD
            }
            return PromptCacheConfig(
                autoEnableEnabled = enabled,
                autoEnableThreshold = parsedThreshold.coerceIn(MIN_AUTO_THRESHOLD, MAX_AUTO_THRESHOLD),
            )
        }
    }
}

/** `prompt_cache_config` of the mobile preferences payload. */
fun JSONObject.promptCacheConfig(): PromptCacheConfig = PromptCacheConfig.parse(opt("prompt_cache_config"))
