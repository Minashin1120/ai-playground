package com.minashin1120.aiplayground

import com.minashin1120.aiplayground.data.ApiException
import com.minashin1120.aiplayground.data.ConnectionStatus
import com.minashin1120.aiplayground.data.connectionStatusForHttp
import com.minashin1120.aiplayground.data.direct.DirectRouter
import com.minashin1120.aiplayground.data.direct.GeminiDirect
import com.minashin1120.aiplayground.data.direct.OpenAiResponsesDirect
import com.minashin1120.aiplayground.data.local.LocalChatBackend
import com.minashin1120.aiplayground.data.local.LocalSettingsStore
import com.minashin1120.aiplayground.data.python.EmbeddedPythonExecutor
import org.json.JSONObject
import java.io.IOException

/**
 * Decides whether a normal-mode send that could not reach the Playground server can fall back
 * transparently to on-device direct provider APIs (plus embedded Python when installed) and queue
 * the answer in the account outbox for automatic sync once the server returns.
 */
internal object ServerDownFallback {
    fun isServerDownError(error: Throwable): Boolean = when {
        error is ApiException && (error.status == 503 || connectionStatusForHttp(error.status) == ConnectionStatus.SERVER_DOWN) -> true
        error is ApiException -> false
        error is IOException -> true
        else -> false
    }

    fun canFallback(
        body: JSONObject,
        settings: LocalSettingsStore,
        router: DirectRouter,
        modeOf: (String) -> String,
        pythonExecutor: EmbeddedPythonExecutor,
    ): Boolean {
        if (body.optBoolean("coding_mode") ||
            body.optBoolean("batch_mode") ||
            body.optBoolean("enable_mcp") ||
            body.optBoolean("enable_file_creation")
        ) return false
        val model = body.optString("model")
        if (model.isBlank()) return false
        val mode = modeOf(model)
        val route = router.route(model, mode) ?: return false
        val vertexCreds = settings.vertexCredentials()
        val hasVertex = route.provider == "gemini" &&
            route.engine is GeminiDirect &&
            settings.preferences().optString("gemini_backend") == "vertex_ai" &&
            !vertexCreds.isNullOrBlank() &&
            (settings.preferences().optString("gemini_vertex_project").isNotBlank() ||
                runCatching { JSONObject(vertexCreds).optString("project_id").isNotBlank() }.getOrDefault(false))
        val hasCredentials = route.provider == "local" ||
            hasVertex ||
            settings.apiKeyFor(model, body.optBoolean("gemini_free_tier")) != null
        if (!hasCredentials) return false
        if (body.optBoolean("enable_python") && mode == "chat") {
            val cloudPython = (route.provider == "openai" && route.engine is OpenAiResponsesDirect) ||
                (route.engine is GeminiDirect && !LocalChatBackend.hasNonImagePayloadAttachments(body))
            if (!cloudPython && !pythonExecutor.isAvailable) return false
        }
        return true
    }
}
