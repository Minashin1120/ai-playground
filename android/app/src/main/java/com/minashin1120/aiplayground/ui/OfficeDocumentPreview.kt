package com.minashin1120.aiplayground.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.xmlpull.v1.XmlPullParser
import org.xmlpull.v1.XmlPullParserFactory
import java.io.ByteArrayInputStream
import java.util.zip.ZipInputStream

/*
 * Native Jetpack Compose preview for Office documents (DOCX, XLSX, PPTX) without WebView.
 * Parses OOXML entries safely in memory with strict byte/entry caps.
 */

private const val MAX_OFFICE_ENTRY_BYTES = 16L * 1024 * 1024
private const val MAX_OFFICE_TOTAL_BYTES = 32L * 1024 * 1024
private const val MAX_OFFICE_DOWNLOAD_BYTES = 24L * 1024 * 1024

internal fun officeDocumentFormat(name: String, ext: String = "", mime: String = ""): String? {
    val cleanExt = ext.trim().trimStart('.').lowercase()
        .ifBlank { name.substringBefore('?').substringAfterLast('.', "").lowercase() }
    val type = mime.substringBefore(';').trim().lowercase()
    return when {
        cleanExt == "docx" || type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document" -> "docx"
        cleanExt == "xlsx" || cleanExt == "xlsm" ||
            type == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" ||
            type == "application/vnd.ms-excel.sheet.macroenabled.12" -> "xlsx"
        cleanExt == "pptx" || type == "application/vnd.openxmlformats-officedocument.presentationml.presentation" -> "pptx"
        else -> null
    }
}

internal enum class DocxAlignment { START, CENTER, END }

internal data class DocxRun(
    val text: String,
    val bold: Boolean = false,
    val italic: Boolean = false,
    val underline: Boolean = false,
    val strike: Boolean = false,
    val colorHex: String? = null,
    val highlight: String? = null,
    val fontSizeSp: Float? = null,
)

internal sealed interface DocxBlock {
    data class Paragraph(
        val runs: List<DocxRun>,
        val headingLevel: Int = 0,
        val alignment: DocxAlignment = DocxAlignment.START,
        val isBullet: Boolean = false,
    ) : DocxBlock

    data class Table(val rows: List<List<String>>) : DocxBlock
}

internal data class DocxDocument(val blocks: List<DocxBlock>)

internal data class XlsxSheet(val name: String, val rows: List<List<String>>)

internal data class XlsxWorkbook(val sheets: List<XlsxSheet>)

internal data class PptxSlide(val number: Int, val paragraphs: List<String>)

internal data class PptxPresentation(val slides: List<PptxSlide>)

private fun readZipEntriesLimited(bytes: ByteArray, wanted: (String) -> Boolean): Map<String, ByteArray> {
    val out = LinkedHashMap<String, ByteArray>()
    var total = 0L
    var entriesRead = 0
    ZipInputStream(ByteArrayInputStream(bytes)).use { zip ->
        while (entriesRead < 512) {
            val entry = zip.nextEntry ?: break
            entriesRead++
            if (!entry.isDirectory && wanted(entry.name)) {
                val buf = java.io.ByteArrayOutputStream()
                val chunk = ByteArray(8192)
                var entrySize = 0L
                while (true) {
                    val read = zip.read(chunk)
                    if (read <= 0) break
                    entrySize += read
                    if (entrySize > MAX_OFFICE_ENTRY_BYTES || total + entrySize > MAX_OFFICE_TOTAL_BYTES) {
                        break
                    }
                    buf.write(chunk, 0, read)
                }
                val data = buf.toByteArray()
                total += data.size
                out[entry.name] = data
                if (total >= MAX_OFFICE_TOTAL_BYTES) break
            }
        }
    }
    return out
}

private fun newOfficeXmlParser(data: ByteArray): XmlPullParser =
    XmlPullParserFactory.newInstance().apply { isNamespaceAware = false }.newPullParser().apply {
        setInput(ByteArrayInputStream(data), "UTF-8")
    }

private fun XmlPullParser.attr(vararg names: String): String? {
    for (i in 0 until attributeCount) {
        val attrName = getAttributeName(i)
        if (attrName in names) return getAttributeValue(i)
    }
    return null
}

private fun parseDocxHeadingLevel(styleVal: String?): Int {
    val raw = styleVal?.trim() ?: return 0
    if (raw.isEmpty()) return 0
    val lower = raw.lowercase()
    if (lower == "title") return 1
    if (lower == "subtitle") return 2
    Regex("^heading\\s*([1-6])$").matchEntire(lower)?.let { return it.groupValues[1].toInt() }
    Regex("^([1-6])$").matchEntire(lower)?.let { return it.groupValues[1].toInt() }
    return 0
}

private fun parseDocxAlignment(jcVal: String?): DocxAlignment = when (jcVal?.trim()?.lowercase()) {
    "center" -> DocxAlignment.CENTER
    "right", "end" -> DocxAlignment.END
    else -> DocxAlignment.START
}

private fun parseDocxOnOff(xml: XmlPullParser): Boolean {
    val v = xml.attr("w:val", "val")?.trim()?.lowercase() ?: return true
    return v != "0" && v != "false" && v != "off" && v != "none"
}

private fun parseDocxHexColor(raw: String?): String? {
    val clean = raw?.trim()?.removePrefix("#") ?: return null
    if (clean.length != 6) return null
    return if (clean.all { it in '0'..'9' || it in 'a'..'f' || it in 'A'..'F' }) clean.uppercase() else null
}

internal fun parseDocxDocument(bytes: ByteArray): DocxDocument {
    val entries = readZipEntriesLimited(bytes) { it == "word/document.xml" }
    val docXml = entries["word/document.xml"] ?: return DocxDocument(emptyList())
    val xml = newOfficeXmlParser(docXml)
    val blocks = mutableListOf<DocxBlock>()

    var tableDepth = 0
    var currentTableRows = mutableListOf<List<String>>()
    var currentRowCells = mutableListOf<String>()
    var inCell = false
    val cellParagraphs = mutableListOf<String>()
    val cellCurrentPara = StringBuilder()

    var inPara = false
    var paraHeading = 0
    var paraAlign = DocxAlignment.START
    var paraBullet = false
    var paraRuns = mutableListOf<DocxRun>()

    var inRun = false
    var inRunPr = false
    var inText = false
    var runBold = false
    var runItalic = false
    var runUnderline = false
    var runStrike = false
    var runColor: String? = null
    var runHighlight: String? = null
    var runSizeSp: Float? = null
    val runText = StringBuilder()

    fun flushRun() {
        if (runText.isNotEmpty()) {
            paraRuns += DocxRun(
                text = runText.toString(),
                bold = runBold,
                italic = runItalic,
                underline = runUnderline,
                strike = runStrike,
                colorHex = runColor,
                highlight = runHighlight,
                fontSizeSp = runSizeSp,
            )
            runText.clear()
        }
    }

    while (xml.next() != XmlPullParser.END_DOCUMENT) {
        when (xml.eventType) {
            XmlPullParser.START_TAG -> when (xml.name) {
                "w:tbl" -> {
                    tableDepth++
                    if (tableDepth == 1) {
                        currentTableRows = mutableListOf()
                    }
                }
                "w:tr" -> if (tableDepth == 1) {
                    currentRowCells = mutableListOf()
                }
                "w:tc" -> if (tableDepth == 1) {
                    inCell = true
                    cellParagraphs.clear()
                    cellCurrentPara.clear()
                }
                "w:p" -> {
                    if (inCell) {
                        cellCurrentPara.clear()
                    } else if (tableDepth == 0) {
                        inPara = true
                        paraHeading = 0
                        paraAlign = DocxAlignment.START
                        paraBullet = false
                        paraRuns = mutableListOf()
                    }
                }
                "w:pStyle" -> if (inPara && !inCell) {
                    paraHeading = parseDocxHeadingLevel(xml.attr("w:val", "val"))
                }
                "w:jc" -> if (inPara && !inCell) {
                    paraAlign = parseDocxAlignment(xml.attr("w:val", "val"))
                }
                "w:numPr" -> if (inPara && !inCell) {
                    paraBullet = true
                }
                "w:r" -> if (inPara && !inCell) {
                    inRun = true
                    inRunPr = false
                    runBold = false
                    runItalic = false
                    runUnderline = false
                    runStrike = false
                    runColor = null
                    runHighlight = null
                    runSizeSp = null
                    runText.clear()
                }
                "w:rPr" -> if (inRun) inRunPr = true
                "w:b" -> if (inRunPr) runBold = parseDocxOnOff(xml)
                "w:i" -> if (inRunPr) runItalic = parseDocxOnOff(xml)
                "w:u" -> if (inRunPr) runUnderline = parseDocxOnOff(xml)
                "w:strike", "w:dstrike" -> if (inRunPr) runStrike = parseDocxOnOff(xml)
                "w:color" -> if (inRunPr) runColor = parseDocxHexColor(xml.attr("w:val", "val"))
                "w:highlight" -> if (inRunPr) {
                    val v = xml.attr("w:val", "val")?.trim()?.lowercase()
                    if (!v.isNullOrBlank() && v != "none") runHighlight = v
                }
                "w:sz" -> if (inRunPr) {
                    val halfPts = xml.attr("w:val", "val")?.toFloatOrNull()
                    if (halfPts != null && halfPts > 0f) {
                        runSizeSp = (halfPts / 2f).coerceIn(9f, 36f)
                    }
                }
                "w:t" -> if (inCell || inRun) inText = true
                "w:tab" -> {
                    if (inCell) cellCurrentPara.append("  ")
                    else if (inRun) runText.append("    ")
                }
                "w:br", "w:cr" -> {
                    if (inCell) cellCurrentPara.append('\n')
                    else if (inRun) runText.append('\n')
                }
            }
            XmlPullParser.TEXT -> {
                val t = xml.text
                if (inText && !t.isNullOrEmpty()) {
                    if (inCell) cellCurrentPara.append(t)
                    else if (inRun) runText.append(t)
                }
            }
            XmlPullParser.END_TAG -> when (xml.name) {
                "w:t" -> inText = false
                "w:rPr" -> inRunPr = false
                "w:r" -> if (inRun) {
                    flushRun()
                    inRun = false
                    inRunPr = false
                    inText = false
                }
                "w:p" -> {
                    if (inCell) {
                        val line = cellCurrentPara.toString().trim()
                        if (line.isNotEmpty()) cellParagraphs += line
                        cellCurrentPara.clear()
                    } else if (inPara) {
                        inPara = false
                        val hasContent = paraRuns.any { it.text.isNotBlank() }
                        if (hasContent) {
                            blocks += DocxBlock.Paragraph(
                                runs = paraRuns,
                                headingLevel = paraHeading,
                                alignment = paraAlign,
                                isBullet = paraBullet,
                            )
                        }
                    }
                }
                "w:tc" -> if (tableDepth == 1 && inCell) {
                    inCell = false
                    currentRowCells += cellParagraphs.joinToString("\n")
                    cellParagraphs.clear()
                }
                "w:tr" -> if (tableDepth == 1) {
                    if (currentRowCells.isNotEmpty()) currentTableRows += currentRowCells.toList()
                    currentRowCells.clear()
                }
                "w:tbl" -> {
                    if (tableDepth == 1 && currentTableRows.isNotEmpty()) {
                        blocks += DocxBlock.Table(currentTableRows.toList())
                        currentTableRows.clear()
                    }
                    if (tableDepth > 0) tableDepth--
                }
            }
        }
    }
    return DocxDocument(blocks)
}

private fun columnIndexFromCellRef(ref: String?): Int? {
    if (ref.isNullOrBlank()) return null
    var col = 0
    var seen = false
    for (ch in ref) {
        if (ch in 'A'..'Z') {
            col = col * 26 + (ch - 'A' + 1)
            seen = true
        } else if (ch in 'a'..'z') {
            col = col * 26 + (ch - 'a' + 1)
            seen = true
        } else {
            break
        }
    }
    return if (seen && col > 0) col - 1 else null
}

internal fun parseXlsxWorkbook(bytes: ByteArray): XlsxWorkbook {
    val entries = readZipEntriesLimited(bytes) {
        it == "xl/workbook.xml" || it == "xl/sharedStrings.xml" ||
            (it.startsWith("xl/worksheets/sheet") && it.endsWith(".xml"))
    }
    val sheetNames = mutableListOf<String>()
    entries["xl/workbook.xml"]?.let { data ->
        val xml = newOfficeXmlParser(data)
        while (xml.next() != XmlPullParser.END_DOCUMENT) {
            if (xml.eventType == XmlPullParser.START_TAG && xml.name == "sheet") {
                val name = xml.attr("name")?.trim()
                if (!name.isNullOrEmpty()) sheetNames += name
            }
        }
    }
    val shared = mutableListOf<String>()
    entries["xl/sharedStrings.xml"]?.let { data ->
        val xml = newOfficeXmlParser(data)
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
    val sheetKeys = entries.keys.filter { it.startsWith("xl/worksheets/sheet") && it.endsWith(".xml") }
        .sortedBy { it.removePrefix("xl/worksheets/sheet").removeSuffix(".xml").toIntOrNull() ?: Int.MAX_VALUE }
    val sheets = sheetKeys.mapIndexed { idx, key ->
        val data = entries[key] ?: return@mapIndexed XlsxSheet(sheetNames.getOrElse(idx) { "Sheet${idx + 1}" }, emptyList())
        val xml = newOfficeXmlParser(data)
        val rows = mutableListOf<List<String>>()
        val currentRow = mutableListOf<String>()
        var cellType = ""
        var cellColIndex: Int? = null
        var inValue = false
        val valueBuf = StringBuilder()
        while (xml.next() != XmlPullParser.END_DOCUMENT) {
            when (xml.eventType) {
                XmlPullParser.START_TAG -> when (xml.name) {
                    "row" -> currentRow.clear()
                    "c" -> {
                        cellType = xml.attr("t").orEmpty()
                        cellColIndex = columnIndexFromCellRef(xml.attr("r"))
                        valueBuf.clear()
                    }
                    "v", "t" -> inValue = true
                }
                XmlPullParser.TEXT -> if (inValue && xml.text != null) valueBuf.append(xml.text)
                XmlPullParser.END_TAG -> when (xml.name) {
                    "v", "t" -> inValue = false
                    "c" -> {
                        val raw = valueBuf.toString()
                        val resolved = if (cellType == "s") raw.toIntOrNull()?.let { shared.getOrNull(it) } ?: raw else raw
                        val targetCol = cellColIndex
                        if (targetCol != null && targetCol < 200) {
                            while (currentRow.size < targetCol) currentRow += ""
                        }
                        currentRow += resolved
                    }
                    "row" -> {
                        if (currentRow.any { it.isNotBlank() } && rows.size < 500) {
                            rows += currentRow.toList()
                        }
                    }
                }
            }
        }
        val maxCols = rows.maxOfOrNull { it.size } ?: 0
        val normalized = if (maxCols == 0) emptyList() else rows.map { r ->
            if (r.size >= maxCols) r else r + List(maxCols - r.size) { "" }
        }
        XlsxSheet(sheetNames.getOrElse(idx) { "Sheet${idx + 1}" }, normalized)
    }
    return XlsxWorkbook(sheets)
}

internal fun parsePptxPresentation(bytes: ByteArray): PptxPresentation {
    val slideRegex = Regex("^ppt/slides/slide(\\d+)\\.xml$")
    val entries = readZipEntriesLimited(bytes) { slideRegex.matches(it) }
    val ordered = entries.entries.mapNotNull { (name, data) ->
        val num = slideRegex.matchEntire(name)?.groupValues?.getOrNull(1)?.toIntOrNull() ?: return@mapNotNull null
        num to data
    }.sortedBy { it.first }
    val slides = ordered.map { (num, data) ->
        val xml = newOfficeXmlParser(data)
        val paragraphs = mutableListOf<String>()
        var inPara = false
        var inText = false
        val current = StringBuilder()
        while (xml.next() != XmlPullParser.END_DOCUMENT) {
            when (xml.eventType) {
                XmlPullParser.START_TAG -> when (xml.name) {
                    "a:p" -> { inPara = true; current.clear() }
                    "a:t" -> if (inPara) inText = true
                    "a:br" -> if (inPara) current.append('\n')
                }
                XmlPullParser.TEXT -> if (inText && xml.text != null) current.append(xml.text)
                XmlPullParser.END_TAG -> when (xml.name) {
                    "a:t" -> inText = false
                    "a:p" -> if (inPara) {
                        inPara = false
                        val line = current.toString().trim()
                        if (line.isNotEmpty()) paragraphs += line
                    }
                }
            }
        }
        PptxSlide(num, paragraphs)
    }
    return PptxPresentation(slides)
}

private fun docxHighlightColor(name: String?): Color? = when (name?.lowercase()) {
    "yellow" -> Color(0xFFFEF08A)
    "green" -> Color(0xFFBBF7D0)
    "cyan" -> Color(0xFFA5F3FC)
    "magenta" -> Color(0xFFF5D0FE)
    "red" -> Color(0xFFFECACA)
    "blue" -> Color(0xFFBFDBFE)
    "darkyellow" -> Color(0xFFFDE047)
    "lightgray", "gray" -> Color(0xFFE5E7EB)
    else -> null
}

private fun parseColorHexOrNull(hex: String?): Color? {
    if (hex == null || hex.length != 6) return null
    val rgb = hex.toLongOrNull(16) ?: return null
    return Color((0xFF000000L or rgb).toInt())
}

private sealed interface OfficePreviewState {
    data object Loading : OfficePreviewState
    data class Error(val message: String) : OfficePreviewState
    data class Docx(val document: DocxDocument) : OfficePreviewState
    data class Xlsx(val workbook: XlsxWorkbook) : OfficePreviewState
    data class Pptx(val presentation: PptxPresentation) : OfficePreviewState
}

@Composable
internal fun OfficeDocumentPreview(
    reference: String,
    format: String,
    loader: FileBytesLoader,
    onDownload: () -> Unit,
    onOpenExternal: () -> Unit,
) {
    var state by remember(reference, format) { mutableStateOf<OfficePreviewState>(OfficePreviewState.Loading) }

    LaunchedEffect(reference, format) {
        state = OfficePreviewState.Loading
        val bytes = runCatching { loader(reference, false, MAX_OFFICE_DOWNLOAD_BYTES) }.getOrNull()
        if (bytes == null) {
            state = OfficePreviewState.Error("ファイルを読み込めませんでした。")
            return@LaunchedEffect
        }
        val parsed = withContext(Dispatchers.Default) {
            runCatching {
                when (format) {
                    "docx" -> parseDocxDocument(bytes)
                    "xlsx" -> parseXlsxWorkbook(bytes)
                    "pptx" -> parsePptxPresentation(bytes)
                    else -> null
                }
            }
        }
        state = parsed.fold(
            onSuccess = { value ->
                when (value) {
                    is DocxDocument -> if (value.blocks.isEmpty()) OfficePreviewState.Error("文書の内容が空です。") else OfficePreviewState.Docx(value)
                    is XlsxWorkbook -> if (value.sheets.all { it.rows.isEmpty() }) OfficePreviewState.Error("シートの内容が空です。") else OfficePreviewState.Xlsx(value)
                    is PptxPresentation -> if (value.slides.isEmpty()) OfficePreviewState.Error("スライドの内容が空です。") else OfficePreviewState.Pptx(value)
                    else -> OfficePreviewState.Error("この形式はプレビューできません。")
                }
            },
            onFailure = { OfficePreviewState.Error("ファイルを解析できませんでした。") },
        )
    }

    FilePreviewContentTransition(targetState = state) { current ->
        when (current) {
            OfficePreviewState.Loading -> Box(
                Modifier.fillMaxWidth().heightIn(min = 180.dp),
                contentAlignment = Alignment.Center,
            ) {
                CircularProgressIndicator()
            }
            is OfficePreviewState.Error -> Column(
                Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 24.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                Text(current.message, fontSize = 12.sp, color = Color(0xFFCBD5F5))
                Row(Modifier.padding(top = 12.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    listOf("ダウンロード" to onDownload, "外部アプリで開く" to onOpenExternal).forEach { (label, action) ->
                        val shape = RoundedCornerShape(4.dp)
                        Text(
                            label, fontSize = 12.sp, color = Color.White,
                            modifier = Modifier.clip(shape).background(Tw.gray800).border(1.dp, Tw.gray700, shape)
                                .clickable(role = Role.Button, onClick = action).padding(horizontal = 12.dp, vertical = 4.dp),
                        )
                    }
                }
            }
            is OfficePreviewState.Docx -> DocxDocumentView(current.document)
            is OfficePreviewState.Xlsx -> XlsxWorkbookView(current.workbook)
            is OfficePreviewState.Pptx -> PptxPresentationView(current.presentation)
        }
    }
}

@Composable
private fun DocxDocumentView(doc: DocxDocument) {
    val pageShape = RoundedCornerShape(10.dp)
    SelectionContainer {
        Column(
            Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .clip(pageShape)
                .background(Color.White)
                .border(1.dp, Color(0xFFE2E8F0), pageShape)
                .padding(horizontal = 16.dp, vertical = 18.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            doc.blocks.forEach { block ->
                when (block) {
                    is DocxBlock.Paragraph -> DocxParagraphView(block)
                    is DocxBlock.Table -> DocxTableView(block.rows)
                }
            }
        }
    }
}

@Composable
private fun DocxParagraphView(paragraph: DocxBlock.Paragraph) {
    val baseSize = when (paragraph.headingLevel) {
        1 -> 20.sp
        2 -> 17.sp
        3 -> 15.sp
        4, 5, 6 -> 14.sp
        else -> 13.5.sp
    }
    val headingBold = paragraph.headingLevel in 1..6
    val align = when (paragraph.alignment) {
        DocxAlignment.CENTER -> TextAlign.Center
        DocxAlignment.END -> TextAlign.End
        DocxAlignment.START -> TextAlign.Start
    }
    val annotated = remember(paragraph) {
        buildAnnotatedString {
            if (paragraph.isBullet) {
                withStyle(SpanStyle(color = Color(0xFF475569), fontWeight = FontWeight.Bold)) {
                    append("• ")
                }
            }
            paragraph.runs.forEach { run ->
                val textColor = parseColorHexOrNull(run.colorHex) ?: Color(0xFF111827)
                val bg = docxHighlightColor(run.highlight) ?: Color.Unspecified
                val decorations = mutableListOf<TextDecoration>()
                if (run.underline) decorations += TextDecoration.Underline
                if (run.strike) decorations += TextDecoration.LineThrough
                val deco = when (decorations.size) {
                    0 -> null
                    1 -> decorations[0]
                    else -> TextDecoration.combine(decorations)
                }
                withStyle(
                    SpanStyle(
                        color = textColor,
                        background = bg,
                        fontWeight = if (run.bold || headingBold) FontWeight.Bold else FontWeight.Normal,
                        fontStyle = if (run.italic) FontStyle.Italic else FontStyle.Normal,
                        textDecoration = deco,
                        fontSize = run.fontSizeSp?.sp ?: baseSize,
                    ),
                ) {
                    append(run.text)
                }
            }
        }
    }
    val topPad = when (paragraph.headingLevel) {
        1 -> 6.dp
        2 -> 4.dp
        else -> 0.dp
    }
    val maxRunSp = paragraph.runs.mapNotNull { it.fontSizeSp }.maxOrNull() ?: baseSize.value
    Text(
        text = annotated,
        fontSize = baseSize,
        lineHeight = (maxOf(baseSize.value, maxRunSp) * 1.55f).sp,
        textAlign = align,
        modifier = Modifier
            .fillMaxWidth()
            .padding(top = topPad, start = if (paragraph.isBullet) 8.dp else 0.dp),
    )
}

@Composable
private fun DocxTableView(rows: List<List<String>>) {
    if (rows.isEmpty()) return
    val maxCols = rows.maxOfOrNull { it.size } ?: return
    if (maxCols == 0) return
    val borderColor = Color(0xFFCBD5E1)
    Box(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState())) {
        Column(Modifier.border(1.dp, borderColor, RoundedCornerShape(4.dp))) {
            rows.forEachIndexed { rowIdx, cells ->
                Row(
                    Modifier
                        .background(if (rowIdx == 0) Color(0xFFF1F5F9) else Color.White)
                        .border(0.5.dp, borderColor),
                ) {
                    for (col in 0 until maxCols) {
                        val text = cells.getOrNull(col).orEmpty()
                        Box(
                            Modifier
                                .widthIn(min = 84.dp, max = 220.dp)
                                .border(0.5.dp, borderColor)
                                .padding(horizontal = 8.dp, vertical = 6.dp),
                        ) {
                            Text(
                                text = text,
                                fontSize = 12.sp,
                                lineHeight = 17.sp,
                                fontWeight = if (rowIdx == 0) FontWeight.SemiBold else FontWeight.Normal,
                                color = Color(0xFF111827),
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun XlsxWorkbookView(workbook: XlsxWorkbook) {
    var selectedIdx by remember(workbook) { mutableIntStateOf(0) }
    val active = workbook.sheets.getOrNull(selectedIdx) ?: workbook.sheets.firstOrNull() ?: return
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        if (workbook.sheets.size > 1) {
            Row(
                Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                workbook.sheets.forEachIndexed { idx, sheet ->
                    val selected = idx == selectedIdx
                    val shape = RoundedCornerShape(8.dp)
                    Text(
                        text = sheet.name,
                        fontSize = 11.5.sp,
                        fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
                        color = if (selected) Color.White else Color(0xFFCBD5E1),
                        modifier = Modifier
                            .clip(shape)
                            .background(if (selected) Color(0xFF2563EB) else Color(0xFF1E293B))
                            .border(1.dp, if (selected) Color(0xFF60A5FA) else Color(0xFF334155), shape)
                            .clickable(role = Role.Tab) { selectedIdx = idx }
                            .padding(horizontal = 10.dp, vertical = 5.dp),
                    )
                }
            }
        }
        SelectionContainer {
            Column(
                Modifier
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState())
                    .clip(RoundedCornerShape(10.dp))
                    .background(Color.White)
                    .padding(8.dp),
            ) {
                if (active.rows.isEmpty()) {
                    Text("このシートは空です。", fontSize = 12.sp, color = Color(0xFF64748B), modifier = Modifier.padding(12.dp))
                } else {
                    DocxTableView(active.rows)
                }
            }
        }
    }
}

@Composable
private fun PptxPresentationView(presentation: PptxPresentation) {
    SelectionContainer {
        Column(
            Modifier.fillMaxWidth().verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            val total = presentation.slides.size
            presentation.slides.forEach { slide ->
                val shape = RoundedCornerShape(10.dp)
                Column(
                    Modifier
                        .fillMaxWidth()
                        .clip(shape)
                        .background(Color.White)
                        .border(1.dp, Color(0xFFE2E8F0), shape)
                        .padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Text(
                        text = "スライド ${slide.number} / $total",
                        fontSize = 11.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = Color(0xFF64748B),
                    )
                    if (slide.paragraphs.isEmpty()) {
                        Text("（テキストなし）", fontSize = 12.sp, color = Color(0xFF94A3B8))
                    } else {
                        slide.paragraphs.forEachIndexed { idx, para ->
                            Text(
                                text = para,
                                fontSize = if (idx == 0) 15.sp else 13.sp,
                                lineHeight = if (idx == 0) 22.sp else 19.sp,
                                fontWeight = if (idx == 0) FontWeight.Bold else FontWeight.Normal,
                                color = Color(0xFF111827),
                            )
                        }
                    }
                }
            }
        }
    }
}
