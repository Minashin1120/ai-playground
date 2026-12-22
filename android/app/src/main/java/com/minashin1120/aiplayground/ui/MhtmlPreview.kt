package com.minashin1120.aiplayground.ui

import android.view.ViewGroup
import android.webkit.CookieManager
import android.webkit.WebChromeClient
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.ByteArrayInputStream
import java.nio.charset.Charset
import java.util.Base64

internal const val MHTML_PREVIEW_URL = "https://mhtml-preview.invalid/preview"

private const val MHTML_MAX_INPUT_BYTES = 20 * 1024 * 1024
private const val MHTML_MAX_RESOURCE_BYTES = 5 * 1024 * 1024
private const val MHTML_MAX_TOTAL_RESOURCE_BYTES = 15 * 1024 * 1024
private const val MHTML_MAX_PARTS = 300

internal fun isMhtmlFile(name: String, ext: String = "", mime: String = ""): Boolean {
    val cleanName = name.substringBefore('?').substringBefore('#')
    val resolvedExt = ext.trim().trimStart('.').lowercase()
        .ifBlank { cleanName.substringAfterLast('.', "").lowercase() }
    if (resolvedExt == "mhtml" || resolvedExt == "mht") return true
    val type = mime.substringBefore(';').trim().lowercase()
    return type == "multipart/related" || type == "message/rfc822" || type == "application/x-mimearchive"
}

private data class MhtmlResource(val mime: String, val bytes: ByteArray, val charset: String?)

private sealed interface MhtmlPreviewState {
    data object Loading : MhtmlPreviewState
    data object Failed : MhtmlPreviewState
    data class Ready(val html: String) : MhtmlPreviewState
}

@Composable
internal fun MhtmlPreview(
    reference: String,
    loader: FileBytesLoader,
    onDownload: () -> Unit,
    onOpenExternal: () -> Unit,
) {
    var state by remember(reference) { mutableStateOf<MhtmlPreviewState>(MhtmlPreviewState.Loading) }
    var webFailed by remember(reference) { mutableStateOf(false) }

    LaunchedEffect(reference) {
        state = MhtmlPreviewState.Loading
        webFailed = false
        val bytes = runCatching { loader(reference, false, MHTML_MAX_INPUT_BYTES.toLong()) }.getOrNull()
        val html = if (bytes != null) {
            withContext(Dispatchers.IO) { runCatching { buildMhtmlPreviewHtml(bytes) }.getOrNull() }
        } else {
            null
        }
        state = if (html != null) MhtmlPreviewState.Ready(html) else MhtmlPreviewState.Failed
    }

    FilePreviewContentTransition(targetState = state) { current ->
        when (current) {
            MhtmlPreviewState.Loading -> Box(
                Modifier.fillMaxWidth().heightIn(min = 180.dp),
                contentAlignment = Alignment.Center,
            ) {
                CircularProgressIndicator()
            }
            MhtmlPreviewState.Failed -> UnsupportedPreview(onDownload = onDownload, onOpen = onOpenExternal)
            is MhtmlPreviewState.Ready -> {
                if (webFailed) {
                    UnsupportedPreview(onDownload = onDownload, onOpen = onOpenExternal)
                } else {
                    AndroidView(
                        modifier = Modifier.fillMaxSize().heightIn(min = 320.dp),
                        factory = { viewContext ->
                            WebView(viewContext).apply {
                                layoutParams = ViewGroup.LayoutParams(
                                    ViewGroup.LayoutParams.MATCH_PARENT,
                                    ViewGroup.LayoutParams.MATCH_PARENT,
                                )
                                settings.apply {
                                    javaScriptEnabled = false
                                    allowFileAccess = false
                                    allowContentAccess = false
                                    setSupportMultipleWindows(false)
                                    mediaPlaybackRequiresUserGesture = true
                                }
                                CookieManager.getInstance().setAcceptThirdPartyCookies(this, false)
                                webChromeClient = WebChromeClient()
                                val docBytes = current.html.toByteArray(Charsets.UTF_8)
                                webViewClient = object : WebViewClient() {
                                    override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean = true

                                    override fun shouldInterceptRequest(view: WebView, request: WebResourceRequest): WebResourceResponse? {
                                        if (request.isForMainFrame && request.url.toString() == MHTML_PREVIEW_URL) {
                                            return WebResourceResponse("text/html", "UTF-8", ByteArrayInputStream(docBytes))
                                        }
                                        val scheme = request.url.scheme.orEmpty().lowercase()
                                        if (scheme == "data") return null
                                        return WebResourceResponse("text/plain", "UTF-8", ByteArrayInputStream(ByteArray(0)))
                                    }

                                    override fun onReceivedError(view: WebView, request: WebResourceRequest, error: WebResourceError) {
                                        if (request.isForMainFrame) webFailed = true
                                    }
                                }
                                loadUrl(MHTML_PREVIEW_URL)
                            }
                        },
                        onRelease = { view ->
                            view.stopLoading()
                            view.destroy()
                        },
                    )
                }
            }
        }
    }
}

/** Parses an MHTML archive into sanitized self-contained HTML with inlined data-URI resources. */
internal fun buildMhtmlPreviewHtml(bytes: ByteArray): String? {
    if (bytes.isEmpty() || bytes.size > MHTML_MAX_INPUT_BYTES) return null
    val raw = String(bytes, Charsets.ISO_8859_1)
    val (topHeaders, topBody) = splitMhtmlHeadersAndBody(raw)
    val topTitle = topHeaders["subject"]?.trim().orEmpty()

    val parts = ArrayList<Pair<Map<String, String>, String>>()
    collectMhtmlArchiveParts(topHeaders, topBody, parts, MHTML_MAX_PARTS, 0)

    var mainHtml: String? = null
    var plainText: String? = null
    val resources = HashMap<String, MhtmlResource>()
    var totalResourceBytes = 0

    for ((headers, body) in parts) {
        val ctypeHeader = headers["content-type"].orEmpty()
        val ctype = ctypeHeader.substringBefore(';').trim().lowercase().ifBlank { "text/plain" }
        val encoding = headers["content-transfer-encoding"].orEmpty().trim().lowercase()
        val charset = extractMhtmlHeaderParam(ctypeHeader, "charset")
        val payload = decodeMhtmlTransferPayload(body, encoding)
        if (payload.isEmpty()) continue

        if (ctype == "text/html" && mainHtml == null) {
            mainHtml = decodeMhtmlString(payload, charset)
            continue
        }
        if (ctype == "text/plain" && plainText == null) {
            plainText = decodeMhtmlString(payload, charset)
            continue
        }
        val isResource = ctype == "text/css" ||
            ctype.startsWith("image/") ||
            ctype.startsWith("font/") ||
            ctype.startsWith("audio/") ||
            ctype.startsWith("video/")
        if (!isResource) continue
        if (payload.size > MHTML_MAX_RESOURCE_BYTES || totalResourceBytes + payload.size > MHTML_MAX_TOTAL_RESOURCE_BYTES) continue
        totalResourceBytes += payload.size
        val res = MhtmlResource(ctype, payload, charset)
        val cid = headers["content-id"].orEmpty().trim().removePrefix("<").removeSuffix(">").lowercase()
        val loc = headers["content-location"].orEmpty().trim()
        if (cid.isNotEmpty()) resources["cid:$cid"] = res
        if (loc.isNotEmpty()) {
            resources[loc] = res
            resources[loc.substringBefore('#').substringBefore('?')] = res
        }
    }

    val htmlSource = mainHtml
    if (htmlSource.isNullOrBlank()) {
        val bodyText = escapeMhtmlHtml(plainText ?: "プレビュー可能な本文が見つかりませんでした。")
        val titleText = escapeMhtmlHtml(topTitle.ifBlank { "MHTML Preview" })
        return "<!doctype html><html><head><meta charset=\"utf-8\">" +
            "<meta name=\"referrer\" content=\"no-referrer\">" +
            "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none';\">" +
            "<title>$titleText</title>" +
            "<style>body{margin:0;padding:16px;font:13px/1.6 monospace;background:#fff;color:#0f172a}pre{white-space:pre-wrap;word-break:break-word;margin:0}</style>" +
            "</head><body><pre>$bodyText</pre></body></html>"
    }

    var sanitized = sanitizeMhtmlHtml(htmlSource)
    sanitized = inlineMhtmlResources(sanitized, resources)
    val cspMeta = "<meta charset=\"utf-8\">" +
        "<meta name=\"referrer\" content=\"no-referrer\">" +
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; img-src data:; style-src 'unsafe-inline' data:; font-src data:; media-src data:; base-uri 'none'; form-action 'none';\">"
    val headRegex = Regex("<head\\b[^>]*>", RegexOption.IGNORE_CASE)
    val headMatch = headRegex.find(sanitized)
    return if (headMatch != null) {
        val insertAt = headMatch.range.last + 1
        buildString(sanitized.length + cspMeta.length) {
            append(sanitized, 0, insertAt)
            append(cspMeta)
            append(sanitized, insertAt, sanitized.length)
        }
    } else {
        val titleText = escapeMhtmlHtml(topTitle.ifBlank { "MHTML Preview" })
        "<!doctype html><html><head>$cspMeta<title>$titleText</title></head><body>$sanitized</body></html>"
    }
}

private fun sanitizeMhtmlHtml(input: String): String {
    var html = input
    for (tag in listOf("script", "iframe", "frame", "frameset", "object", "embed", "applet", "noscript")) {
        val pairRegex = Regex("<$tag\\b[^>]*>[\\s\\S]*?</$tag\\s*>", RegexOption.IGNORE_CASE)
        html = pairRegex.replace(html, "")
        val selfRegex = Regex("<$tag\\b[^>]*?/?>", RegexOption.IGNORE_CASE)
        html = selfRegex.replace(html, "")
    }
    html = Regex("<base\\b[^>]*>", RegexOption.IGNORE_CASE).replace(html, "")
    html = Regex("<meta\\b[^>]*http-equiv\\s*=\\s*['\"]?(?:refresh|content-security-policy|set-cookie)['\"]?[^>]*>", RegexOption.IGNORE_CASE)
        .replace(html, "")
    html = Regex("\\s+on[a-z]+\\s*=\\s*(?:\"[^\"]*\"|'[^']*'|[^\\s>]+)", RegexOption.IGNORE_CASE).replace(html, "")
    html = Regex("(\\s+(?:href|src|action|poster|background)\\s*=\\s*['\"]?)\\s*(?:javascript|vbscript):[^'\"\\s>]*", RegexOption.IGNORE_CASE)
        .replace(html) { "${it.groupValues[1]}#" }
    return html
}

private fun inlineMhtmlResources(input: String, resources: Map<String, MhtmlResource>): String {
    var html = input
    val linkRegex = Regex("<link\\b[^>]*>", RegexOption.IGNORE_CASE)
    html = linkRegex.replace(html) { match ->
        val tag = match.value
        val rel = Regex("rel\\s*=\\s*\"([^\"]*)\"|rel\\s*=\\s*'([^']*)'|rel\\s*=\\s*([^\\s>]+)", RegexOption.IGNORE_CASE)
            .find(tag)?.let { it.groupValues[1].ifEmpty { it.groupValues[2].ifEmpty { it.groupValues[3] } } }.orEmpty().lowercase()
        val href = Regex("href\\s*=\\s*\"([^\"]*)\"|href\\s*=\\s*'([^']*)'|href\\s*=\\s*([^\\s>]+)", RegexOption.IGNORE_CASE)
            .find(tag)?.let { it.groupValues[1].ifEmpty { it.groupValues[2].ifEmpty { it.groupValues[3] } } }.orEmpty()
        if ("stylesheet" in rel) {
            val res = lookupMhtmlResource(href, resources)
            if (res != null && res.mime == "text/css") {
                val css = decodeMhtmlString(res.bytes, res.charset)
                return@replace "<style>${rewriteMhtmlCssUrls(css, resources)}</style>"
            }
        }
        ""
    }
    val attrUrlRegex = Regex("(\\b(?:src|poster|background)\\s*=\\s*)(?:\"([^\"]*)\"|'([^']*)')", RegexOption.IGNORE_CASE)
    html = attrUrlRegex.replace(html) { match ->
        val prefix = match.groupValues[1]
        val quote = if (match.groupValues[2].isNotEmpty() || match.value.contains('"')) "\"" else "'"
        val ref = match.groupValues[2].ifEmpty { match.groupValues[3] }
        if (ref.startsWith("data:", ignoreCase = true)) return@replace match.value
        val res = lookupMhtmlResource(ref, resources)
        if (res != null && res.mime != "text/css") {
            "$prefix$quote${toMhtmlDataUri(res)}$quote"
        } else {
            ""
        }
    }
    return rewriteMhtmlCssUrls(html, resources)
}

private fun rewriteMhtmlCssUrls(text: String, resources: Map<String, MhtmlResource>): String {
    val urlRegex = Regex("url\\(\\s*(['\"]?)([^'\"()]+?)\\1\\s*\\)", RegexOption.IGNORE_CASE)
    return urlRegex.replace(text) { match ->
        val ref = match.groupValues[2].trim()
        if (ref.isEmpty() || ref.startsWith("#") || ref.startsWith("data:", ignoreCase = true)) return@replace match.value
        val res = lookupMhtmlResource(ref, resources)
        if (res != null && res.mime != "text/css") {
            "url('${toMhtmlDataUri(res)}')"
        } else {
            "url('')"
        }
    }
}

private fun lookupMhtmlResource(rawRef: String, resources: Map<String, MhtmlResource>): MhtmlResource? {
    val ref = rawRef.trim()
    if (ref.isEmpty() || ref.startsWith("#") || ref.startsWith("data:", ignoreCase = true)) return null
    if (ref.startsWith("cid:", ignoreCase = true)) {
        val key = "cid:" + ref.substring(4).trim().removePrefix("<").removeSuffix(">").lowercase()
        return resources[key]
    }
    return resources[ref] ?: resources[ref.substringBefore('#').substringBefore('?')]
}

private fun toMhtmlDataUri(res: MhtmlResource): String {
    val encoded = Base64.getEncoder().encodeToString(res.bytes)
    return "data:${res.mime};base64,$encoded"
}

private fun splitMhtmlHeadersAndBody(raw: String): Pair<Map<String, String>, String> {
    val crlf = raw.indexOf("\r\n\r\n")
    val lf = raw.indexOf("\n\n")
    val splitAt: Int
    val sepLen: Int
    if (crlf >= 0 && (lf < 0 || crlf < lf)) {
        splitAt = crlf
        sepLen = 4
    } else if (lf >= 0) {
        splitAt = lf
        sepLen = 2
    } else {
        return emptyMap<String, String>() to raw
    }
    val headerRaw = raw.substring(0, splitAt).replace(Regex("\r?\n[ \t]+"), " ")
    val body = raw.substring(splitAt + sepLen)
    val headers = LinkedHashMap<String, String>()
    for (line in headerRaw.split(Regex("\r?\n"))) {
        val colon = line.indexOf(':')
        if (colon > 0) {
            headers[line.substring(0, colon).trim().lowercase()] = line.substring(colon + 1).trim()
        }
    }
    return headers to body
}

private fun extractMhtmlHeaderParam(header: String, name: String): String? {
    val regex = Regex("(?:^|;)\\s*$name\\s*=\\s*(?:\"([^\"]*)\"|([^;\\s]*))", RegexOption.IGNORE_CASE)
    val match = regex.find(header) ?: return null
    return match.groupValues[1].ifEmpty { match.groupValues[2] }.trim().ifEmpty { null }
}

private fun collectMhtmlArchiveParts(
    headers: Map<String, String>,
    body: String,
    out: MutableList<Pair<Map<String, String>, String>>,
    maxParts: Int,
    depth: Int,
) {
    if (out.size >= maxParts || depth > 8) return
    val ctype = headers["content-type"].orEmpty()
    val boundary = extractMhtmlHeaderParam(ctype, "boundary")
    if (ctype.lowercase().startsWith("multipart/") && !boundary.isNullOrEmpty()) {
        val marker = "--$boundary"
        val chunks = body.split(marker)
        for (i in 1 until chunks.size) {
            if (out.size >= maxParts) break
            val chunk = chunks[i]
            if (chunk.startsWith("--")) break
            val trimmed = chunk.removePrefix("\r\n").removePrefix("\n")
            val (partHeaders, partBody) = splitMhtmlHeadersAndBody(trimmed)
            collectMhtmlArchiveParts(partHeaders, partBody, out, maxParts, depth + 1)
        }
        return
    }
    out += headers to body
}

private fun decodeMhtmlTransferPayload(body: String, encoding: String): ByteArray = when (encoding) {
    "base64" -> runCatching {
        Base64.getMimeDecoder().decode(body.trim())
    }.getOrElse { ByteArray(0) }
    "quoted-printable" -> decodeMhtmlQuotedPrintable(body)
    else -> body.toByteArray(Charsets.ISO_8859_1)
}

private fun decodeMhtmlQuotedPrintable(body: String): ByteArray {
    val cleaned = body.replace(Regex("=\r?\n"), "")
    val out = ArrayList<Byte>(cleaned.length)
    var i = 0
    while (i < cleaned.length) {
        val ch = cleaned[i]
        if (ch == '=' && i + 2 < cleaned.length) {
            val hex = cleaned.substring(i + 1, i + 3).toIntOrNull(16)
            if (hex != null) {
                out.add(hex.toByte())
                i += 3
                continue
            }
        }
        out.add((ch.code and 0xFF).toByte())
        i++
    }
    return out.toByteArray()
}

private fun decodeMhtmlString(bytes: ByteArray, charsetName: String?): String {
    val charset = runCatching {
        if (charsetName.isNullOrBlank()) Charsets.UTF_8 else Charset.forName(charsetName)
    }.getOrElse { Charsets.UTF_8 }
    return String(bytes, charset)
}

private fun escapeMhtmlHtml(text: String): String = text
    .replace("&", "&amp;")
    .replace("<", "&lt;")
    .replace(">", "&gt;")
    .replace("\"", "&quot;")
