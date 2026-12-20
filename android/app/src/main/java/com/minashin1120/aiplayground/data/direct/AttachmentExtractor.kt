package com.minashin1120.aiplayground.data.direct

import org.w3c.dom.Node
import org.xmlpull.v1.XmlPullParser
import org.xmlpull.v1.XmlPullParserFactory
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.nio.charset.Charset
import java.util.Base64
import java.util.zip.ZipInputStream
import javax.xml.parsers.DocumentBuilderFactory

/**
 * Turns an attachment into what a provider accepts (server `storage.py` text extraction): images and
 * PDFs stay binary, DOCX paragraphs, PPTX slides, and XLSX cells become text, plain text files are
 * decoded, and anything else is reported as not readable on the device.
 */
object AttachmentExtractor {
    private const val MAX_TEXT_CHARS = 400_000
    private val TEXT_EXTENSIONS = setOf(
        "txt", "md", "markdown", "csv", "tsv", "json", "xml", "html", "htm", "css", "js", "ts", "kt", "java", "py",
        "rb", "go", "rs", "c", "h", "cpp", "hpp", "cs", "swift", "php", "sh", "yaml", "yml", "toml", "ini", "log", "sql",
    )

    fun prepare(name: String, mime: String, bytes: ByteArray): DirectAttachment {
        val ext = name.substringAfterLast('.', "").lowercase()
        val type = mime.lowercase()
        return when {
            type.startsWith("image/") || type == "application/pdf" || type.startsWith("audio/") || type.startsWith("video/") ->
                DirectAttachment(name, type, bytes = bytes)
            ext == "pdf" -> DirectAttachment(name, "application/pdf", bytes = bytes)
            ext == "docx" -> DirectAttachment(name, type, text = runCatching { docxText(bytes) }.getOrElse { "（DOCXを読み取れませんでした）" })
            ext == "pptx" -> DirectAttachment(name, type, text = runCatching { pptxText(bytes) }.getOrElse { "（PPTXを読み取れませんでした）" })
            ext == "xlsx" -> DirectAttachment(name, type, text = runCatching { xlsxText(bytes) }.getOrElse { "（XLSXを読み取れませんでした）" })
            ext == "mhtml" || ext == "mht" || type == "multipart/related" ->
                DirectAttachment(name, type.ifBlank { "multipart/related" }, text = runCatching { mhtmlText(bytes) }.getOrElse { "（MHTMLを読み取れませんでした）" })
            type.startsWith("text/") || ext in TEXT_EXTENSIONS -> DirectAttachment(name, type.ifBlank { "text/plain" },
                text = String(bytes, Charsets.UTF_8).take(MAX_TEXT_CHARS))
            else -> DirectAttachment(name, type, text = "（この形式の内容は端末では読み取れません）")
        }
    }

    private fun zipEntries(bytes: ByteArray, wanted: (String) -> Boolean): Map<String, ByteArray> {
        val out = LinkedHashMap<String, ByteArray>()
        var total = 0L
        ZipInputStream(ByteArrayInputStream(bytes)).use { zip ->
            while (true) {
                val entry = zip.nextEntry ?: break
                if (!entry.isDirectory && wanted(entry.name)) {
                    val data = zip.readNBytesCompat(32L * 1024 * 1024)
                    total += data.size
                    if (total > 64L * 1024 * 1024) break
                    out[entry.name] = data
                }
            }
        }
        return out
    }

    private fun parser(data: ByteArray): XmlPullParser = XmlPullParserFactory.newInstance().apply { isNamespaceAware = false }
        .newPullParser().apply { setInput(ByteArrayInputStream(data), "UTF-8") }

    /** Numbered paragraphs, like the server's DOCX extraction. */
    fun docxText(bytes: ByteArray): String {
        val document = zipEntries(bytes) { it == "word/document.xml" }["word/document.xml"] ?: return ""
        val paragraphs = mutableListOf<String>()
        val xml = parser(document)
        val current = StringBuilder()
        while (xml.next() != XmlPullParser.END_DOCUMENT) {
            when (xml.eventType) {
                XmlPullParser.START_TAG -> when (xml.name) { "w:tab" -> current.append('\t'); "w:br" -> current.append('\n') }
                XmlPullParser.TEXT -> if (xml.text != null) current.append(xml.text)
                XmlPullParser.END_TAG -> if (xml.name == "w:p") {
                    val text = current.toString().trim()
                    if (text.isNotEmpty()) paragraphs += text
                    current.clear()
                }
            }
        }
        return paragraphs.mapIndexed { index, text -> "[${index + 1}] $text" }.joinToString("\n").take(MAX_TEXT_CHARS)
    }

    /** Slide text in slide order, like the server's PPTX extraction. */
    fun pptxText(bytes: ByteArray): String {
        val slideRegex = Regex("^ppt/slides/slide(\\d+)\\.xml$")
        val slides = zipEntries(bytes) { slideRegex.matches(it) }
            .entries
            .mapNotNull { entry ->
                val num = slideRegex.matchEntire(entry.key)?.groupValues?.getOrNull(1)?.toIntOrNull() ?: return@mapNotNull null
                num to entry.value
            }
            .sortedBy { it.first }
        val factory = DocumentBuilderFactory.newInstance().apply {
            isNamespaceAware = false
            isExpandEntityReferences = false
            runCatching { setFeature("http://apache.org/xml/features/disallow-doctype-decl", true) }
        }
        val blocks = mutableListOf<String>()
        var totalChars = 0
        for ((slideNum, data) in slides) {
            val doc = factory.newDocumentBuilder().parse(ByteArrayInputStream(data))
            val paragraphs = doc.getElementsByTagName("a:p")
            val lines = mutableListOf<String>()
            for (i in 0 until paragraphs.length) {
                val pNode = paragraphs.item(i) ?: continue
                val sb = StringBuilder()
                collectSlideParagraphText(pNode, sb)
                val line = sb.toString().trim()
                if (line.isNotEmpty()) lines += line
            }
            if (lines.isEmpty()) continue
            val block = "[Slide $slideNum]\n" + lines.joinToString("\n")
            val remaining = MAX_TEXT_CHARS - totalChars
            if (remaining <= 0) break
            val clipped = block.take(remaining)
            blocks += clipped
            totalChars += clipped.length
        }
        return blocks.joinToString("\n\n").take(MAX_TEXT_CHARS)
    }

    private fun collectSlideParagraphText(node: Node, out: StringBuilder) {
        val children = node.childNodes
        for (i in 0 until children.length) {
            val child = children.item(i) ?: continue
            when (child.nodeType) {
                Node.ELEMENT_NODE -> when (child.nodeName) {
                    "a:br" -> out.append('\n')
                    "a:t" -> out.append(child.textContent.orEmpty())
                    else -> collectSlideParagraphText(child, out)
                }
                else -> collectSlideParagraphText(child, out)
            }
        }
    }

    /** Each sheet as tab-separated rows, like the server's XLSX → TSV conversion. */
    fun xlsxText(bytes: ByteArray): String {
        val entries = zipEntries(bytes) { it == "xl/sharedStrings.xml" || (it.startsWith("xl/worksheets/sheet") && it.endsWith(".xml")) }
        val shared = mutableListOf<String>()
        entries["xl/sharedStrings.xml"]?.let { data ->
            val xml = parser(data)
            val current = StringBuilder()
            var inside = false
            while (xml.next() != XmlPullParser.END_DOCUMENT) {
                when (xml.eventType) {
                    XmlPullParser.START_TAG -> if (xml.name == "si") { inside = true; current.clear() }
                    XmlPullParser.TEXT -> if (inside && xml.text != null) current.append(xml.text)
                    XmlPullParser.END_TAG -> if (xml.name == "si") { inside = false; shared += current.toString() }
                }
            }
        }
        val sheets = entries.keys.filter { it.startsWith("xl/worksheets/") }
            .sortedBy { it.removePrefix("xl/worksheets/sheet").removeSuffix(".xml").toIntOrNull() ?: Int.MAX_VALUE }
        val out = StringBuilder()
        sheets.forEachIndexed { index, key ->
            out.append("# Sheet ").append(index + 1).append('\n')
            val xml = parser(entries.getValue(key))
            val row = mutableListOf<String>()
            var cellType = ""
            var value = StringBuilder()
            var inValue = false
            while (xml.next() != XmlPullParser.END_DOCUMENT) {
                when (xml.eventType) {
                    XmlPullParser.START_TAG -> when (xml.name) {
                        "row" -> row.clear()
                        "c" -> { cellType = xml.getAttributeValue(null, "t").orEmpty(); value = StringBuilder() }
                        "v", "t" -> inValue = true
                    }
                    XmlPullParser.TEXT -> if (inValue && xml.text != null) value.append(xml.text)
                    XmlPullParser.END_TAG -> when (xml.name) {
                        "v", "t" -> inValue = false
                        "c" -> row += if (cellType == "s") shared.getOrNull(value.toString().trim().toIntOrNull() ?: -1).orEmpty() else value.toString()
                        "row" -> out.append(row.joinToString("\t")).append('\n')
                    }
                }
            }
            if (out.length > MAX_TEXT_CHARS) return out.toString().take(MAX_TEXT_CHARS)
        }
        return out.toString().trimEnd()
    }

    /** Readable metadata and HTML/plain text extracted from a .mhtml / .mht archive. */
    fun mhtmlText(bytes: ByteArray): String {
        if (bytes.isEmpty() || bytes.size > 100 * 1024 * 1024) return ""
        val raw = String(bytes, Charsets.ISO_8859_1)
        val (topHeaders, topBody) = splitMimeHeadersAndBody(raw)
        val metadata = mutableListOf<String>()
        var seenUrl = false
        var hasTitle = false
        topHeaders["subject"]?.let { value ->
            val clean = decodeMimeHeaderValue(value)
            if (clean.isNotEmpty()) { metadata += "Title: $clean"; hasTitle = true }
        }
        for (key in listOf("snapshot-content-location", "content-location")) {
            val value = topHeaders[key]?.trim().orEmpty()
            if (value.isNotEmpty() && !seenUrl) {
                metadata += "URL: $value"
                seenUrl = true
            }
        }
        topHeaders["date"]?.trim()?.takeIf { it.isNotEmpty() }?.let { metadata += "Date: $it" }

        val htmlSections = mutableListOf<String>()
        val plainSections = mutableListOf<String>()
        val htmlTitles = mutableListOf<String>()
        val parts = ArrayList<Pair<Map<String, String>, String>>()
        collectMhtmlParts(topHeaders, topBody, parts, maxParts = 500)
        for ((headers, body) in parts) {
            val contentTypeHeader = headers["content-type"].orEmpty()
            val contentType = contentTypeHeader.substringBefore(';').trim().lowercase().ifBlank { "text/plain" }
            if (contentType != "text/html" && contentType != "text/plain") continue
            val encoding = headers["content-transfer-encoding"].orEmpty().trim().lowercase()
            val charset = extractMimeParam(contentTypeHeader, "charset")
            val decodedBytes = decodeMimeTransferBytes(body, encoding)
            val decoded = decodeMimeBytes(decodedBytes, charset)
            if (decoded.isBlank()) continue
            if (contentType == "text/html") {
                val (titleText, bodyText) = extractVisibleHtmlText(decoded)
                if (titleText.isNotEmpty() && titleText !in htmlTitles) htmlTitles += titleText
                if (bodyText.isNotEmpty()) htmlSections += bodyText
            } else {
                val normalized = normalizeMhtmlText(decoded)
                if (normalized.isNotEmpty()) plainSections += normalized
            }
        }
        if (!hasTitle && htmlTitles.isNotEmpty()) metadata.add(0, "Title: ${htmlTitles.first()}")
        val sections = if (htmlSections.isNotEmpty()) htmlSections else plainSections
        val output = mutableListOf<String>()
        if (metadata.isNotEmpty()) output += metadata.joinToString("\n")
        if (sections.isNotEmpty()) output += sections.joinToString("\n\n")
        return output.joinToString("\n\n").trim().take(MAX_TEXT_CHARS)
    }

    private fun collectMhtmlParts(
        headers: Map<String, String>,
        body: String,
        out: MutableList<Pair<Map<String, String>, String>>,
        maxParts: Int,
        depth: Int = 0,
    ) {
        if (out.size >= maxParts || depth > 8) return
        val contentType = headers["content-type"].orEmpty()
        val boundary = extractMimeParam(contentType, "boundary")
        if (contentType.lowercase().startsWith("multipart/") && !boundary.isNullOrEmpty()) {
            val marker = "--$boundary"
            val chunks = body.split(marker)
            for (i in 1 until chunks.size) {
                if (out.size >= maxParts) break
                val chunk = chunks[i]
                if (chunk.startsWith("--")) break
                val trimmed = chunk.removePrefix("\r\n").removePrefix("\n")
                val (partHeaders, partBody) = splitMimeHeadersAndBody(trimmed)
                collectMhtmlParts(partHeaders, partBody, out, maxParts, depth + 1)
            }
            return
        }
        out += headers to body
    }

    private fun splitMimeHeadersAndBody(raw: String): Pair<Map<String, String>, String> {
        val crlfIdx = raw.indexOf("\r\n\r\n")
        val lfIdx = raw.indexOf("\n\n")
        val (headerPart, bodyPart) = when {
            crlfIdx >= 0 && (lfIdx < 0 || crlfIdx < lfIdx) -> raw.substring(0, crlfIdx) to raw.substring(crlfIdx + 4)
            lfIdx >= 0 -> raw.substring(0, lfIdx) to raw.substring(lfIdx + 2)
            else -> return emptyMap<String, String>() to raw
        }
        val headers = LinkedHashMap<String, String>()
        var lastKey: String? = null
        for (line in headerPart.split(Regex("\r?\n"))) {
            if (line.startsWith(" ") || line.startsWith("\t")) {
                if (lastKey != null) headers[lastKey] = headers[lastKey].orEmpty() + " " + line.trim()
                continue
            }
            val colon = line.indexOf(':')
            if (colon <= 0) continue
            val key = line.substring(0, colon).trim().lowercase()
            val value = line.substring(colon + 1).trim()
            headers[key] = value
            lastKey = key
        }
        return headers to bodyPart
    }

    private fun extractMimeParam(headerValue: String, paramName: String): String? {
        val regex = Regex("""(?i)\b${Regex.escape(paramName)}\s*=\s*(?:"([^"]*)"|([^;\s]+))""")
        val match = regex.find(headerValue) ?: return null
        return (match.groupValues[1].ifEmpty { match.groupValues[2] }).trim().ifEmpty { null }
    }

    private fun decodeMimeHeaderValue(raw: String): String {
        val encodedWord = Regex("""=\?([^?]+)\?([bBqQ])\?([^?]*)\?=""")
        return encodedWord.replace(raw) { m ->
            val charset = m.groupValues[1]
            val mode = m.groupValues[2].lowercase()
            val payload = m.groupValues[3]
            val bytes = when (mode) {
                "b" -> runCatching { Base64.getDecoder().decode(payload) }.getOrNull()
                "q" -> decodeQuotedPrintable(payload.replace('_', ' '))
                else -> null
            } ?: return@replace m.value
            decodeMimeBytes(bytes, charset)
        }.replace(Regex("\\s+"), " ").trim()
    }

    private fun decodeMimeTransferBytes(body: String, encoding: String): ByteArray = when (encoding) {
        "base64" -> {
            val cleaned = body.filter { !it.isWhitespace() }
            runCatching { Base64.getDecoder().decode(cleaned) }.getOrElse { body.toByteArray(Charsets.ISO_8859_1) }
        }
        "quoted-printable" -> decodeQuotedPrintable(body)
        else -> body.toByteArray(Charsets.ISO_8859_1)
    }

    private fun decodeQuotedPrintable(input: String): ByteArray {
        val out = ByteArrayOutputStream(input.length)
        var i = 0
        while (i < input.length) {
            val ch = input[i]
            if (ch == '=') {
                if (i + 1 < input.length && input[i + 1] == '\n') { i += 2; continue }
                if (i + 2 < input.length && input[i + 1] == '\r' && input[i + 2] == '\n') { i += 3; continue }
                if (i + 2 < input.length) {
                    val hi = input[i + 1].digitToIntOrNull(16)
                    val lo = input[i + 2].digitToIntOrNull(16)
                    if (hi != null && lo != null) {
                        out.write((hi shl 4) or lo)
                        i += 3
                        continue
                    }
                }
            }
            out.write(ch.code and 0xFF)
            i++
        }
        return out.toByteArray()
    }

    private fun decodeMimeBytes(bytes: ByteArray, charsetName: String?): String {
        val charset = charsetName?.let { runCatching { Charset.forName(it) }.getOrNull() } ?: Charsets.UTF_8
        return String(bytes, charset)
    }

    private fun extractVisibleHtmlText(html: String): Pair<String, String> {
        val titleMatch = Regex("""(?is)<title\b[^>]*>(.*?)</title>""").find(html)
        val title = titleMatch?.groupValues?.getOrNull(1)?.let { decodeHtmlEntities(it).replace(Regex("\\s+"), " ").trim() }.orEmpty()
        val bodyMatch = Regex("""(?is)<body\b[^>]*>(.*)</body>""").find(html)
        var work = bodyMatch?.groupValues?.getOrNull(1) ?: html
        work = work.replace(Regex("""(?s)<!--.*?-->"""), " ")
        for (tag in listOf("script", "style", "noscript", "template", "svg")) {
            work = work.replace(Regex("""(?is)<$tag\b[^>]*>.*?</$tag>"""), " ")
        }
        work = work.replace(Regex("""(?is)<(?:br|/p|/div|/li|/tr|/h[1-6]|/section|/article|/header|/footer)\b[^>]*>"""), "\n")
        work = work.replace(Regex("""(?s)<[^>]+>"""), " ")
        work = decodeHtmlEntities(work)
        return title to normalizeMhtmlText(work)
    }

    private fun decodeHtmlEntities(text: String): String = text
        .replace(Regex("""&#(\d+);""")) { m ->
            m.groupValues[1].toIntOrNull()?.takeIf { it in 1..0x10FFFF }?.let { String(Character.toChars(it)) } ?: m.value
        }
        .replace(Regex("""&#[xX]([0-9a-fA-F]+);""")) { m ->
            m.groupValues[1].toIntOrNull(16)?.takeIf { it in 1..0x10FFFF }?.let { String(Character.toChars(it)) } ?: m.value
        }
        .replace("&nbsp;", " ")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&amp;", "&")

    private fun normalizeMhtmlText(text: String): String {
        val out = mutableListOf<String>()
        var prevBlank = false
        for (line in text.split(Regex("\r?\n"))) {
            val cleaned = line.replace(Regex("[\\t\\u00A0 ]+"), " ").trim()
            if (cleaned.isEmpty()) {
                if (out.isNotEmpty() && !prevBlank) { out += ""; prevBlank = true }
                continue
            }
            out += cleaned
            prevBlank = false
        }
        while (out.isNotEmpty() && out.last().isEmpty()) out.removeAt(out.lastIndex)
        return out.joinToString("\n")
    }
}
