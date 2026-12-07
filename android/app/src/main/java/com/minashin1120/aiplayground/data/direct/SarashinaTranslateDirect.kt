package com.minashin1120.aiplayground.data.direct

import org.json.JSONObject

/**
 * Direct-mode client for `sarashina3.2-translate` (`POST /v1/translate`, matching server
 * `server/sarashina.py` and `server/background_stream_sarashina.py`).
 */
class SarashinaTranslateDirect(
    private val http: DirectHttp,
    private val baseUrl: String = "https://api.sarashina.ai/v1",
) : DirectEngine {
    override suspend fun run(
        request: DirectRequest,
        emit: (JSONObject) -> Unit,
        onProgress: (String, String) -> Unit,
    ): DirectResult {
        val textToTranslate = collectText(request)
        if (textToTranslate.isBlank()) {
            throw DirectApiException(0, "Sarashina3.2 translate: 翻訳するテキストを入力してください。")
        }
        if (textToTranslate.length > MAX_INPUT_CHARS) {
            throw DirectApiException(
                0,
                "Sarashina3.2 translate の入力上限は5,000文字です（現在 ${textToTranslate.length} 文字）。",
            )
        }
        val sourceOption = request.options.optString("sarashina_translate_source")
        val targetOption = request.options.optString("sarashina_translate_target")
        val styleOption = request.options.optString("sarashina_translate_style", "auto").trim().lowercase()
        val (src, tgt) = detectLangs(textToTranslate, sourceOption, targetOption)

        val payload = JSONObject()
            .put("text", textToTranslate)
            .put("source_lang", src)
            .put("target_lang", tgt)
        if (tgt == "ja" && styleOption in VALID_STYLES) {
            payload.put("style", styleOption)
        }

        emit(event("status", "APIへ送信完了。翻訳中です..."))
        val reply = http.postJson(
            "$baseUrl/translate",
            mapOf("Authorization" to "Bearer ${request.apiKey}"),
            payload,
        )
        val translated = reply.optString("translated_text")
        if (translated.isNotEmpty()) {
            emit(event("content", translated))
        }
        onProgress(translated, "")
        return DirectResult(content = translated)
    }

    internal fun collectText(request: DirectRequest): String {
        val turn = request.turns.lastOrNull { it.role == "user" } ?: return ""
        var text = turn.text
        for (att in turn.attachments) {
            val attText = att.text
            if (!attText.isNullOrBlank()) {
                text = if (text.isNotBlank()) "$text\n\n$attText" else attText
            }
        }
        return text
    }

    internal fun detectLangs(text: String, sourceLang: String = "", targetLang: String = ""): Pair<String, String> {
        var src = sourceLang.trim().lowercase()
        var tgt = targetLang.trim().lowercase()
        if (src !in VALID_LANGS) src = ""
        if (tgt !in VALID_LANGS) tgt = ""
        when {
            src.isEmpty() && tgt.isEmpty() -> {
                val hasJp = JP_CHAR_REGEX.containsMatchIn(text)
                src = if (hasJp) "ja" else "en"
                tgt = if (hasJp) "en" else "ja"
            }
            src.isNotEmpty() && tgt.isEmpty() -> tgt = if (src == "ja") "en" else "ja"
            tgt.isNotEmpty() && src.isEmpty() -> src = if (tgt == "ja") "en" else "ja"
            src == tgt -> tgt = if (src == "ja") "en" else "ja"
        }
        return src to tgt
    }

    private companion object {
        const val MAX_INPUT_CHARS = 5000
        val VALID_LANGS = setOf("ja", "en")
        val VALID_STYLES = setOf("auto", "plain", "polite")
        val JP_CHAR_REGEX = Regex("""[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]""")
    }
}
