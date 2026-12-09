package com.minashin1120.aiplayground.data.direct

import com.minashin1120.aiplayground.data.RealEsrganEngine
import com.minashin1120.aiplayground.data.Waifu2xEngine

/**
 * Chooses the provider API for a model in serverless mode (server `providers.py` classification).
 * Returns null for models whose generation is not available on the device yet. [bases] overrides a
 * provider's API origin (tests only).
 */
class DirectRouter(
    private val http: DirectHttp,
    private val bases: Map<String, String> = emptyMap(),
    private val waifu2xEngine: Waifu2xEngine? = null,
    private val realEsrganEngine: RealEsrganEngine? = null,
) {
    val tokenCounter = ProviderTokenCounter(http, bases)

    data class Route(val provider: String, val engine: DirectEngine)

    private fun base(provider: String, default: String) = bases[provider] ?: default

    /** Gemini through Vertex AI with a service account kept on the device. */
    fun vertexGemini(target: VertexTarget): DirectEngine = GeminiDirect(http, vertex = target)

    fun vertexAuth(credentialsJson: String): VertexAuth = VertexAuth(http, credentialsJson)

    fun route(modelId: String, mode: String): Route? {
        val id = modelId.lowercase()
        return when {
            id == "waifu2x" && waifu2xEngine != null -> Route("local", Waifu2xDirect(waifu2xEngine))
            id == "realesrgan" && realEsrganEngine != null -> Route("local", RealEsrganDirect(realEsrganEngine))
            id.startsWith("claude") -> Route("anthropic", AnthropicDirect(http, base("anthropic", "https://api.anthropic.com")))
            // Media models (server image / TTS / transcription / video branches).
            mode == "image" && id.startsWith("gpt-image") -> Route("openai", OpenAiImageDirect(http, base("openai", "https://api.openai.com")))
            mode == "image" && id.startsWith("grok-imagine-image") -> Route("xai", XaiImageDirect(http, base("xai", "https://api.x.ai")))
            mode == "image" && id.startsWith("ideogram-") -> Route("ideogram", IdeogramImageDirect(http, base("ideogram", "https://api.ideogram.ai")))
            mode == "tts" && id.startsWith("gemini") -> Route("gemini", TtsDirect(http, "gemini", bases["gemini"]))
            mode == "tts" && id.startsWith("google-tts") -> Route("google", TtsDirect(http, "google", bases["google"]))
            mode == "tts" && id.startsWith("grok") -> Route("xai", TtsDirect(http, "xai", bases["xai"]))
            mode == "tts" && id.startsWith("gpt") -> Route("openai", TtsDirect(http, "openai", bases["openai"]))
            mode == "transcription" && id.startsWith("gpt") -> Route("openai", TranscriptionDirect(http, base("openai", "https://api.openai.com")))
            mode == "video" && id.startsWith("veo-") -> Route("gemini", VideoDirect(http, "gemini", bases["gemini"]))
            mode == "video" && id.startsWith("grok-imagine-video") -> Route("xai", VideoDirect(http, "xai", bases["xai"]))
            id.startsWith("gemini") && (mode == "chat" || mode == "image") ->
                Route("gemini", GeminiDirect(http, base("gemini", "https://generativelanguage.googleapis.com")))
            id.startsWith("grok") && mode == "chat" -> Route("xai", OpenAiResponsesDirect(http, xai = true, baseUrl = base("xai", "https://api.x.ai")))
            id.startsWith("gpt") && id.contains("search") -> Route("openai",
                ChatCompletionsDirect(http, base("openai", "https://api.openai.com") + "/v1", acceptsImages = false, openAiSearch = true))
            (id.startsWith("gpt") || id.startsWith("o1") || id.startsWith("o3") || id.startsWith("o4") || id.startsWith("chatgpt")) && mode == "chat" ->
                Route("openai", OpenAiResponsesDirect(http, baseUrl = base("openai", "https://api.openai.com")))
            id.startsWith("deepseek") && mode == "chat" -> Route("deepseek", ChatCompletionsDirect(http, base("deepseek", "https://api.deepseek.com"),
                acceptsImages = id in setOf("deepseek-v4.1-flash", "deepseek-v4-flash-vision-exp")))
            id.startsWith("glm-") && mode == "chat" -> Route("zai", ChatCompletionsDirect(http,
                base("zai", "https://api.z.ai") + "/api/paas/v4",
                acceptsImages = id in setOf("glm-5.3-flash", "glm-5.3-flashx", "glm-4.6v", "glm-4.6v-flashx", "glm-4.6v-flash", "glm-4.5v")))
            id.startsWith("kimi") && mode == "chat" -> Route("kimi", ChatCompletionsDirect(http, base("kimi", "https://api.moonshot.ai") + "/v1", acceptsImages = false))
            id.startsWith("mistral") && mode == "chat" -> Route("mistral", ChatCompletionsDirect(http, base("mistral", "https://api.mistral.ai") + "/v1", acceptsImages = true))
            id == "sarashina3.2-translate" && mode == "chat" -> Route(
                "sarashina",
                SarashinaTranslateDirect(http, base("sarashina", "https://api.sarashina.ai") + "/v1"),
            )
            id.startsWith("sarashina") && mode == "chat" && id != "sarashina3-rerank" -> Route(
                "sarashina",
                ChatCompletionsDirect(http, base("sarashina", "https://api.sarashina.ai") + "/v1", acceptsImages = id == "sarashina3.2v-nano-thinking"),
            )
            else -> null
        }
    }
}
