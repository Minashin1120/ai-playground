package com.minashin1120.aiplayground.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.compositionLocalOf
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.unit.takeOrElse
import androidx.compose.ui.graphics.takeOrElse
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.positionInWindow
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.platform.UriHandler
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.Constraints
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.R
import com.minashin1120.aiplayground.data.isDenoisableStaticImageReference
import com.minashin1120.aiplayground.data.isGptGeneratedImageMessage
import com.minashin1120.aiplayground.data.codingTargetKey
import com.minashin1120.aiplayground.data.CANVAS_PLACEHOLDER_TEXT
import com.minashin1120.aiplayground.data.parseCanvasMarkdown
import kotlinx.coroutines.delay

/*
 * Markdown as the Web chat renders it: `marked` (GFM, `breaks: true`) with the custom code renderer
 * of chat_core part08, inside a `white-space: pre-wrap` `.content-area`. Because of pre-wrap, the
 * newline marked writes after each block (not after code blocks) shows as an empty line, which is
 * why blocks are separated by a margin plus one line box.
 */

/** Body text of an AI answer: 15.2px / 26.144px, `letter-spacing: .01em`. */
internal val MarkdownBodySize = 15.2.sp
internal val MarkdownLineHeight = 26.144.sp
private val ParagraphGap = 16.dp
private val CodeGap = 11.4.dp
private val ListItemGap = 4.dp
private val ListIndent = 24.dp

/** Actions offered by rendered code blocks (download is saved through the system file picker). */
internal class MarkdownCodeActions(
    val onDownload: (code: String, language: String) -> Unit = { _, _ -> },
    val onCodingTarget: ((code: String, language: String) -> Unit)? = null,
    /** Key of the explicit Coding target (`codingTargetKey`); its button shows the pin. */
    val selectedCodingKey: String? = null,
)

internal val LocalMarkdownCodeActions = compositionLocalOf { MarkdownCodeActions() }

/**
 * Text that should flash after jumping to a quote: the selection to find, the current pulse alpha and
 * the callback that reports where the selection was laid out (window Y), so the jump can put it under
 * the top bar instead of wherever the previous reader left it.
 */
internal data class QuoteFlash(
    val query: String,
    val alpha: Float,
    val onLocated: ((Float) -> Unit)? = null,
)

internal val LocalQuoteFlash = compositionLocalOf<QuoteFlash?> { null }

/** The translucent yellow used for the quote's flash; the bubble background uses the same color. */
internal val QuoteFlashColor = Color(0xFFFDE047)

/** [text] with the part matching [quote] flashing; a no-op AnnotatedString when there is no match. */
internal fun quoteFlashText(text: String, quote: String, alpha: Float): AnnotatedString {
    if (alpha <= 0f) return AnnotatedString(text)
    val range = findQuoteRange(text, quote) ?: return AnnotatedString(text)
    return AnnotatedString(
        text,
        spanStyles = listOf(AnnotatedString.Range(
            SpanStyle(background = QuoteFlashColor.copy(alpha = 0.5f * alpha)),
            range.first,
            range.last + 1,
        )),
    )
}

/**
 * Markdown message body. [startCollapsed] mirrors Web: stored answers show code blocks collapsed,
 * while an answer that is still streaming keeps them open.
 */
@Composable
fun MarkdownText(
    text: String,
    loader: FileBytesLoader? = null,
    onOpen: (String) -> Unit = {},
    startCollapsed: Boolean = true,
    /** Web Canvas mode: fenced blocks are shown in the Canvas panel and replaced here. */
    canvasMode: Boolean = false,
    /** The quoted selection to flash after a quote jump, and the pulse alpha (0 when idle). */
    flashQuote: String? = null,
    flashAlpha: Float = 0f,
    /** Reports the quoted range's window Y once it is laid out, so the jump can align it. */
    onQuoteFlashLocated: ((Float) -> Unit)? = null,
) {
    val blocks = remember(text, canvasMode) { parseMarkdownBlocks(if (canvasMode) parseCanvasMarkdown(text).renderText else text) }
    MarkdownBlocksContent(
        blocks = blocks,
        loader = loader,
        onOpen = onOpen,
        startCollapsed = startCollapsed,
        flashQuote = flashQuote,
        flashAlpha = flashAlpha,
        onQuoteFlashLocated = onQuoteFlashLocated,
    )
}

internal val LocalMarkdownFootnotes = staticCompositionLocalOf<Map<String, Int>> { emptyMap() }

@Composable
internal fun MarkdownBlocksContent(
    blocks: List<MarkdownBlock>,
    loader: FileBytesLoader? = null,
    onOpen: (String) -> Unit = {},
    startCollapsed: Boolean = true,
    flashQuote: String? = null,
    flashAlpha: Float = 0f,
    onQuoteFlashLocated: ((Float) -> Unit)? = null,
    footnotes: Map<String, Int> = remember(blocks) {
        blocks.filterIsInstance<MarkdownBlock.Footnotes>().flatMap { it.items }.associate { it.id to it.number }
    },
) {
    val colors = markdownColors()
    val base = TextStyle(
        color = colors.text, fontSize = MarkdownBodySize, lineHeight = MarkdownLineHeight,
        letterSpacing = 0.01.em, fontFamily = WebFonts.sans,
    )
    // Web opens every link in a new tab; here internal `/files/...` links open in-app and external links use the system handler.
    val uriHandler = LocalUriHandler.current
    val safeHandler = remember(uriHandler, onOpen) { SafeUriHandler(uriHandler, onOpen) }
    val flash = if (flashAlpha > 0f && !flashQuote.isNullOrBlank())
        QuoteFlash(flashQuote, flashAlpha, onQuoteFlashLocated) else null
    CompositionLocalProvider(
        LocalUriHandler provides safeHandler,
        LocalQuoteFlash provides flash,
        LocalMarkdownFootnotes provides footnotes,
    ) {
        MessageSelection {
            PreWrapBlocks(blocks, base, colors, loader, onOpen, startCollapsed, leadingLine = false)
        }
    }
}

private class SafeUriHandler(
    private val base: UriHandler,
    private val onOpenFile: (String) -> Unit,
) : UriHandler {
    override fun openUri(uri: String) {
        val internalFile = appFileLinkReference(uri)
        if (internalFile != null) {
            onOpenFile(internalFile)
            return
        }
        runCatching { base.openUri(uri) }
    }
}

/** Height of one pre-wrap line box (the empty line produced by marked's `\n` between blocks). */
@Composable
private fun lineBox(style: TextStyle): Dp = with(LocalDensity.current) { style.lineHeight.toDp() }

private fun MarkdownBlock.marginTop(): Dp = when (this) {
    is MarkdownBlock.Quote, is MarkdownBlock.Table -> ParagraphGap
    is MarkdownBlock.Code -> CodeGap
    is MarkdownBlock.ChatError -> 8.dp
    MarkdownBlock.Rule -> 24.dp
    MarkdownBlock.CanvasPlaceholder -> 14.4.dp
    is MarkdownBlock.Svg -> 11.2.dp
    is MarkdownBlock.Details -> 0.dp
    is MarkdownBlock.FileCard -> 6.dp
    is MarkdownBlock.Footnotes -> 12.dp
    else -> 0.dp
}

private fun MarkdownBlock.marginBottom(): Dp = when (this) {
    is MarkdownBlock.Paragraph, is MarkdownBlock.ListBlock, is MarkdownBlock.Quote, is MarkdownBlock.Table,
    is MarkdownBlock.Image, is MarkdownBlock.Math, is MarkdownBlock.Audio -> ParagraphGap
    is MarkdownBlock.Code -> CodeGap
    MarkdownBlock.Rule -> 24.dp
    is MarkdownBlock.Heading, is MarkdownBlock.ChatError -> 0.dp
    MarkdownBlock.CanvasPlaceholder -> 14.4.dp
    is MarkdownBlock.Svg -> 11.2.dp
    is MarkdownBlock.Details -> ParagraphGap
    is MarkdownBlock.FileCard -> 8.dp
    is MarkdownBlock.Footnotes -> 4.dp
}

/** Code blocks come from a custom renderer that does not end with a newline. */
private fun MarkdownBlock.followedByNewline(): Boolean =
    this !is MarkdownBlock.Code && this !is MarkdownBlock.ChatError && this !is MarkdownBlock.FileCard && this !is MarkdownBlock.Footnotes && !(this is MarkdownBlock.Svg && fromCode)

@Composable
private fun PreWrapBlocks(
    blocks: List<MarkdownBlock>,
    style: TextStyle,
    colors: MarkdownColors,
    loader: FileBytesLoader?,
    onOpen: (String) -> Unit,
    startCollapsed: Boolean,
    leadingLine: Boolean,
) {
    val line = lineBox(style)
    Column(Modifier.fillMaxWidth()) {
        if (leadingLine) Spacer(Modifier.height(line))
        var pendingMargin = 0.dp
        var previousHadLine = true
        blocks.forEachIndexed { index, block ->
            // Adjacent block margins collapse; a line box between them keeps both.
            val top = if (previousHadLine) pendingMargin + block.marginTop() else maxOf(pendingMargin, block.marginTop())
            if (top > 0.dp) Spacer(Modifier.height(top))
            key(index) { BlockContent(block, style, colors, loader, onOpen, startCollapsed) }
            pendingMargin = block.marginBottom()
            previousHadLine = block.followedByNewline()
            if (previousHadLine) {
                Spacer(Modifier.height(pendingMargin + line))
                pendingMargin = 0.dp
            }
        }
        if (pendingMargin > 0.dp) Spacer(Modifier.height(pendingMargin))
    }
}

private fun headingStyle(level: Int, base: TextStyle, colors: MarkdownColors): TextStyle {
    val size = base.fontSize.takeOrElse { 16.sp }
    return when (level) {
        1 -> base.copy(fontSize = size * 1.35f, lineHeight = size * 1.35f * 1.38f, fontWeight = FontWeight.Bold)
        2 -> base.copy(fontSize = size * 1.2f, lineHeight = size * 1.2f * 1.38f, fontWeight = FontWeight.Bold)
        3 -> base.copy(fontSize = size * 1.08f, lineHeight = size * 1.08f * 1.4f, fontWeight = FontWeight.Bold)
        4 -> base.copy(fontWeight = FontWeight.Bold)
        5 -> base.copy(fontSize = size * 0.92f, fontWeight = FontWeight.SemiBold)
        else -> base.copy(fontSize = size * 0.88f, fontWeight = FontWeight.SemiBold, color = colors.quote)
    }
}

@Composable
private fun FootnotesBlock(block: MarkdownBlock.Footnotes, style: TextStyle, colors: MarkdownColors) {
    val noteStyle = style.copy(fontSize = 13.5.sp, lineHeight = 20.sp, color = colors.quote)
    Column(Modifier.fillMaxWidth()) {
        Box(Modifier.fillMaxWidth().height(1.dp).background(colors.rule))
        Spacer(Modifier.height(10.dp))
        block.items.forEach { item ->
            Row(Modifier.fillMaxWidth().padding(bottom = 4.dp)) {
                Text("${item.number}.", style = noteStyle, modifier = Modifier.width(24.dp), textAlign = TextAlign.End)
                Spacer(Modifier.width(6.dp))
                Box(Modifier.weight(1f)) {
                    InlineText(item.text, noteStyle, colors)
                }
            }
        }
    }
}

@Composable
private fun BlockContent(
    block: MarkdownBlock,
    style: TextStyle,
    colors: MarkdownColors,
    loader: FileBytesLoader?,
    onOpen: (String) -> Unit,
    startCollapsed: Boolean,
) {
    when (block) {
        is MarkdownBlock.Paragraph -> InlineText(block.text, style, colors)
        is MarkdownBlock.Heading -> InlineText(block.text, headingStyle(block.level, style, colors), colors)
        // `border-left: 4px solid` in the theme color with 16px padding; the bar is drawn so it follows the content height.
        is MarkdownBlock.Quote -> Box(
            Modifier.fillMaxWidth().drawBehind { drawRect(colors.quoteBar, size = Size(4.dp.toPx(), size.height)) }.padding(start = 20.dp),
        ) {
            PreWrapBlocks(block.blocks, style.copy(color = colors.quote, fontStyle = FontStyle.Italic), colors, loader, onOpen,
                startCollapsed, leadingLine = true)
        }
        is MarkdownBlock.ListBlock -> ListContent(block, style, colors, loader, onOpen, startCollapsed, depth = 0)
        is MarkdownBlock.Code -> CodeBlock(block, colors, startCollapsed)
        is MarkdownBlock.ChatError -> ChatErrorBlock(block.text)
        is MarkdownBlock.Math -> MathBlock(block, style)
        is MarkdownBlock.Table -> TableBlock(block, colors)
        is MarkdownBlock.Image -> DenoisableChatImageBlock(
            reference = block.reference,
            alt = block.alt.ifBlank { null },
            loader = loader,
            onOpen = onOpen,
            showButton = (LocalShowGptImageDenoise.current || isGptGeneratedImageMessage("", block.reference)) && isDenoisableStaticImageReference(block.reference),
            modifier = Modifier.fillMaxWidth(),
            fitMaxWidth = 320.dp,
        )
        MarkdownBlock.Rule -> Box(Modifier.fillMaxWidth().height(1.dp).background(colors.rule))
        MarkdownBlock.CanvasPlaceholder -> CanvasPlaceholderPill(style)
        is MarkdownBlock.Svg -> SvgRenderBox(block.markup, style, block.fromCode)
        is MarkdownBlock.Details -> DetailsBlock(block, style, colors, loader, onOpen, startCollapsed)
        is MarkdownBlock.Audio -> InlineAudioPlayer(block.src, onOpen)
        is MarkdownBlock.FileCard -> FileCardBlock(block, onOpen)
        is MarkdownBlock.Footnotes -> FootnotesBlock(block, style, colors)
    }
}

@Composable
private fun ListContent(
    block: MarkdownBlock.ListBlock,
    style: TextStyle,
    colors: MarkdownColors,
    loader: FileBytesLoader?,
    onOpen: (String) -> Unit,
    startCollapsed: Boolean,
    depth: Int,
) {
    Column(Modifier.fillMaxWidth()) {
        block.items.forEachIndexed { index, item ->
            Row(Modifier.fillMaxWidth().padding(bottom = ListItemGap)) {
                Box(Modifier.width(ListIndent), contentAlignment = Alignment.TopEnd) {
                    if (item.checked == null || block.ordered) {
                        val marker = when {
                            block.ordered -> "${block.start + index}."
                            depth == 0 -> "•"
                            depth == 1 -> "◦"
                            else -> "▪"
                        }
                        Text(marker, style = style, modifier = Modifier.padding(end = 6.dp), textAlign = TextAlign.End)
                    }
                }
                Column(Modifier.weight(1f)) {
                    item.blocks.forEachIndexed { blockIndex, child ->
                        val firstLine = blockIndex == 0
                        when (child) {
                            is MarkdownBlock.ListBlock -> ListContent(child, style, colors, loader, onOpen, startCollapsed, depth + 1)
                            is MarkdownBlock.Paragraph -> {
                                if (firstLine && item.checked != null) {
                                    var checked by rememberSaveable(item.checked) { mutableStateOf(item.checked) }
                                    Row(verticalAlignment = Alignment.CenterVertically) {
                                        Box(
                                            Modifier
                                                .padding(end = 4.dp)
                                                .clip(RoundedCornerShape(6.dp))
                                                .toggleable(
                                                    value = checked,
                                                    role = Role.Checkbox,
                                                    onValueChange = { checked = it },
                                                )
                                                .padding(2.dp),
                                            contentAlignment = Alignment.Center,
                                        ) {
                                            WebCheckbox(checked, onCheckedChange = null, accent = colors.link)
                                        }
                                        InlineText(child.text, style, colors)
                                    }
                                } else InlineText(child.text, style, colors)
                                if (block.loose) Spacer(Modifier.height(ParagraphGap))
                            }
                            else -> {
                                if (child.marginTop() > 0.dp) Spacer(Modifier.height(child.marginTop()))
                                BlockContent(child, style, colors, loader, onOpen, startCollapsed)
                                if (child.marginBottom() > 0.dp) Spacer(Modifier.height(child.marginBottom()))
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Code blocks
// ---------------------------------------------------------------------------------------------

@Composable
private fun CodeBlock(block: MarkdownBlock.Code, colors: MarkdownColors, startCollapsed: Boolean) {
    // Web renders new code blocks collapsed and reapplies their prior state by block position on each stream update.
    // The parent keys blocks by position, so keep this state while the code text changes and the live row is handed off.
    var collapsed by rememberSaveable { mutableStateOf(startCollapsed) }
    var previewOpen by rememberSaveable { mutableStateOf(false) }
    var copied by remember { mutableStateOf<Boolean?>(null) }
    LaunchedEffect(copied) { if (copied != null) { delay(2000); copied = null } }
    val clipboard = LocalClipboardManager.current
    val actions = LocalMarkdownCodeActions.current
    val shape = RoundedCornerShape(16.dp)
    ModalHost(previewOpen) { HtmlCodePreviewDialog(block.text) { previewOpen = false } }
    Column(
        Modifier
            .fillMaxWidth()
            .clip(shape)
            .background(colors.codeWrapper)
            .border(1.dp, colors.codeWrapperBorder, shape),
    ) {
        Row(
            Modifier
                .fillMaxWidth()
                .heightIn(min = 28.dp)
                .background(colors.codeHeader)
                .padding(start = 10.4.dp, end = 6.4.dp, top = 3.2.dp, bottom = 3.2.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.4.dp),
        ) {
            Text(
                block.language.ifBlank { "TEXT" }, color = colors.codeHeaderText, fontSize = 10.88.sp, lineHeight = 13.06.sp,
                fontWeight = FontWeight.Medium, letterSpacing = 0.01.em, modifier = Modifier.weight(1f).graphicsAlpha(0.75f),
            )
            CodeActionButton(if (collapsed) R.drawable.fa_solid_chevron_down else R.drawable.fa_solid_chevron_up,
                if (collapsed) "展開" else "折りたたむ", colors) { collapsed = !collapsed }
            if (block.language.lowercase() != "diff" && actions.onCodingTarget != null) {
                val active = actions.selectedCodingKey == codingTargetKey(block.language.ifBlank { "text" }, block.text)
                CodeActionButton(if (active) R.drawable.fa_solid_thumbtack else R.drawable.fa_solid_quote_right,
                    if (active) "編集対象に設定済み" else "編集対象に指定", colors) { actions.onCodingTarget.invoke(block.text, block.language) }
            }
            if (isHtmlPreviewCandidate(block.language, block.text)) {
                CodeActionButton(R.drawable.fa_solid_up_right_from_square, "プレビュー", colors) { previewOpen = true }
            }
            CodeActionButton(R.drawable.fa_solid_download, "ダウンロード", colors) { actions.onDownload(block.text, block.language) }
            CodeActionButton(
                when (copied) { true -> R.drawable.fa_solid_check; false -> R.drawable.fa_solid_times; null -> R.drawable.fa_solid_copy },
                "コピー", colors,
            ) {
                copied = runCatching { clipboard.setText(AnnotatedString(block.text)) }.isSuccess
            }
        }
        // Web `.code-body`: max-height/opacity/padding animate on the collapse toggle.
        AnimatedVisibility(
            visible = !collapsed,
            enter = expandFadeIn(LocalReduceMotion.current),
            exit = shrinkFadeOut(LocalReduceMotion.current),
        ) {
            Column {
                Box(Modifier.fillMaxWidth().height(1.dp).background(colors.codeWrapperBorder))
                val highlighted = remember(block.text, block.language, colors.syntax) { highlightCode(block.text, block.language, colors.syntax) }
                val shown = remember(highlighted) { highlighted.withSelectionBreaks() }
                MessageSelection {
                    Text(
                        shown,
                        color = colors.codeText,
                        fontFamily = WebFonts.mono, fontSize = 13.68.sp, lineHeight = 21.2.sp, letterSpacing = 0.01.em,
                        softWrap = false,
                        modifier = Modifier
                            .fillMaxWidth()
                            .background(colors.codeBody)
                            .horizontalScroll(rememberScrollState())
                            .padding(13.68.dp),
                    )
                }
            }
        }
    }
}

private fun Modifier.graphicsAlpha(alpha: Float): Modifier = this.alpha(alpha)

/** `.code-actions button`: 24.8px, 5.6px corners, 11.2px glyph. */
@Composable
internal fun CodeActionButton(@androidx.annotation.DrawableRes icon: Int, label: String, colors: MarkdownColors, onClick: () -> Unit) {
    Box(
        Modifier
            .size(24.8.dp)
            .clip(RoundedCornerShape(5.6.dp))
            .clickable(onClickLabel = label, role = Role.Button, onClick = onClick),
        contentAlignment = Alignment.Center,
    ) { FaIcon(icon, label, size = 11.2.dp, tint = colors.codeHeaderText) }
}

private val KEYWORDS = setOf(
    "fun", "val", "var", "class", "object", "interface", "if", "else", "when", "for", "while", "do", "return", "break", "continue",
    "import", "package", "private", "public", "protected", "internal", "override", "open", "data", "sealed", "enum", "companion",
    "suspend", "inline", "try", "catch", "finally", "throw", "is", "in", "as", "by", "this", "super", "typealias", "const", "lateinit",
    "def", "from", "with", "lambda", "yield", "pass", "raise", "global", "nonlocal", "async", "await", "and", "or", "not", "elif", "except",
    "function", "let", "new", "delete", "typeof", "instanceof", "extends", "implements", "static", "switch", "case", "default", "export",
    "void", "int", "long", "float", "double", "char", "boolean", "byte", "short", "struct", "union", "unsigned", "signed", "sizeof",
    "func", "go", "defer", "chan", "map", "range", "select", "type", "fn", "mut", "impl", "trait", "pub", "use", "mod", "match", "where", "loop",
    "SELECT", "FROM", "WHERE", "INSERT", "UPDATE", "DELETE", "JOIN", "ON", "GROUP", "ORDER", "BY", "AS", "AND", "OR",
)
private val LITERALS = setOf("true", "false", "null", "None", "True", "False", "nil", "undefined", "NaN")
private val TITLE_AFTER = setOf("fun", "def", "function", "func", "fn", "class", "interface", "object", "struct", "enum", "trait")

/** A small language-agnostic highlighter using the highlight.js theme colors. */
internal fun highlightCode(code: String, language: String, colors: SyntaxColors): AnnotatedString = buildAnnotatedString {
    val lang = language.lowercase()
    val hashComments = lang in setOf("python", "py", "bash", "sh", "shell", "zsh", "ruby", "rb", "yaml", "yml", "toml", "r", "perl", "pl", "")
    val slashComments = lang !in setOf("python", "py", "bash", "sh", "shell", "zsh", "yaml", "yml", "toml", "")
    if (lang in setOf("text", "plaintext", "txt", "")) { append(code); return@buildAnnotatedString }
    var i = 0
    var previousWord = ""
    while (i < code.length) {
        val c = code[i]
        val rest = code.substring(i)
        when {
            slashComments && rest.startsWith("//") -> {
                val end = code.indexOf('\n', i).let { if (it < 0) code.length else it }
                withStyle(SpanStyle(color = colors.comment, fontStyle = FontStyle.Italic)) { append(code.substring(i, end)) }
                i = end
            }
            slashComments && rest.startsWith("/*") -> {
                val end = code.indexOf("*/", i + 2).let { if (it < 0) code.length else it + 2 }
                withStyle(SpanStyle(color = colors.comment, fontStyle = FontStyle.Italic)) { append(code.substring(i, end)) }
                i = end
            }
            hashComments && c == '#' -> {
                val end = code.indexOf('\n', i).let { if (it < 0) code.length else it }
                withStyle(SpanStyle(color = colors.comment, fontStyle = FontStyle.Italic)) { append(code.substring(i, end)) }
                i = end
            }
            c == '"' || c == '\'' || c == '`' -> {
                var end = i + 1
                while (end < code.length && code[end] != c && code[end] != '\n') { if (code[end] == '\\') end++; end++ }
                end = (end + 1).coerceAtMost(code.length)
                withStyle(SpanStyle(color = colors.string)) { append(code.substring(i, end)) }
                i = end
            }
            c.isDigit() && (i == 0 || !code[i - 1].isLetterOrDigit() && code[i - 1] != '_') -> {
                var end = i
                while (end < code.length && (code[end].isLetterOrDigit() || code[end] == '.' || code[end] == '_')) end++
                withStyle(SpanStyle(color = colors.number)) { append(code.substring(i, end)) }
                i = end
            }
            c.isLetter() || c == '_' -> {
                var end = i
                while (end < code.length && (code[end].isLetterOrDigit() || code[end] == '_')) end++
                val word = code.substring(i, end)
                when {
                    word in KEYWORDS -> withStyle(SpanStyle(color = colors.keyword)) { append(word) }
                    word in LITERALS -> withStyle(SpanStyle(color = colors.literal)) { append(word) }
                    previousWord in TITLE_AFTER -> withStyle(SpanStyle(color = if (previousWord == "fun" || previousWord == "def" ||
                        previousWord == "function" || previousWord == "func" || previousWord == "fn") colors.title else colors.builtIn)) { append(word) }
                    else -> append(word)
                }
                previousWord = word
                i = end
                continue
            }
            else -> { append(c); i++ }
        }
        if (!c.isWhitespace()) previousWord = ""
    }
}

/** Web `buildChatErrorBubbleHtml`: `text-red-400 text-xs border border-red-500 p-2 rounded` with a warning glyph. */
/** `.chat-error-box`: also drawn for a stream `error` event (`buildChatErrorBubbleHtml`). */
@Composable
internal fun ChatErrorBlock(text: String) {
    val shape = RoundedCornerShape(4.dp)
    Row(
        Modifier
            .fillMaxWidth()
            .border(1.dp, Tw.red500, shape)
            .padding(8.dp),
    ) {
        FaIcon(R.drawable.fa_solid_triangle_exclamation, null, size = 12.dp, tint = Tw.red400, modifier = Modifier.padding(top = 2.dp, end = 4.dp))
        Text("Error: ${text.trim().ifBlank { "Unknown error" }}", color = Tw.red400, fontSize = 12.sp, lineHeight = 16.sp)
    }
}

@Composable
private fun MathBlock(block: MarkdownBlock.Math, style: TextStyle) {
    val state = rememberMathState(block.tex, true)
    val color = style.color.takeOrElse { LocalContentColor.current }
    val svg = (state as? MathState.Ready)?.svg
    val drawing = svg?.let { rememberMathDrawing(it, color) }
    // The readable text approximation: shown while MathJax loads or if it cannot set the formula, and copied otherwise.
    val rendered = remember(block.tex) { latexToDisplay(block.tex) }
    val scroll = rememberScrollState()
    val trace = rememberInteractionTrace("math_block")
    val naturalWidth = with(LocalDensity.current) { svg?.let { (it.widthEm * WEB_MATH_SCALE * style.fontSize.takeOrElse { 16.sp }.toPx()).toInt() } }
    TraceMathRendering(trace, state, scroll, naturalWidth, WEB_MATH_SCALE)
    // A quote of a display formula is the one-line approximation, which is not in the paragraphs around it.
    val flash = LocalQuoteFlash.current
    val reportsQuote = flash != null && formulaHoldsQuote(
        rendered.replace(Regex("""\s*\n\s*"""), " ").trim(), flash.query)
    Box(
        Modifier.fillMaxWidth()
            .then(if (reportsQuote) Modifier.onGloballyPositioned { flash?.onLocated?.invoke(it.positionInWindow().y) } else Modifier)
            .observeInteraction(trace, scroll).horizontalScroll(scroll).padding(vertical = 15.2.dp),
        contentAlignment = Alignment.Center,
    ) {
        if (svg != null && drawing != null) {
            MathDisplayText(svg, drawing, rendered, color, style)
        } else {
            Text(rendered, style = style.copy(fontFamily = FontFamily.Serif, fontStyle = FontStyle.Italic), textAlign = TextAlign.Center)
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Tables (auto layout like a 100%-wide HTML table)
// ---------------------------------------------------------------------------------------------

@Composable
private fun TableBlock(block: MarkdownBlock.Table, colors: MarkdownColors) {
    val columnCount = maxOf(block.headers.size, block.rows.maxOfOrNull { it.size } ?: 0)
    if (columnCount == 0) return
    val cellStyle = TextStyle(
        color = colors.text, fontSize = 13.68.sp, lineHeight = 23.53.sp, letterSpacing = 0.01.em, fontFamily = WebFonts.sans,
    )
    val headStyle = cellStyle.copy(color = colors.tableHeadText, fontWeight = FontWeight.SemiBold)
    val hasHeader = block.headers.isNotEmpty()
    val rows = if (hasHeader) listOf(block.headers) + block.rows else block.rows
    val geometry = remember { TableGeometry() }
    val density = LocalDensity.current
    val border = with(density) { 1.dp.toPx() }
    BoxWithConstraints(Modifier.fillMaxWidth()) {
        val available = with(density) { maxWidth.toPx() }.toInt()
        val scroll = rememberScrollState()
        Box(Modifier.horizontalScroll(scroll)) {
            Layout(
                content = {
                    rows.forEachIndexed { rowIndex, row ->
                        for (column in 0 until columnCount) {
                            val cell = row.getOrNull(column).orEmpty()
                            Box(Modifier.padding(horizontal = 13.6.dp, vertical = 9.6.dp)) {
                                InlineText(cell, if (rowIndex == 0 && hasHeader) headStyle else cellStyle, colors)
                            }
                        }
                    }
                },
                modifier = Modifier.drawBehind {
                    drawRect(colors.table, size = Size(geometry.width.toFloat(), geometry.height.toFloat()))
                    if (hasHeader && geometry.rowTops.size > 1) {
                        drawRect(colors.tableHead, size = Size(geometry.width.toFloat(), geometry.rowTops[1].toFloat()))
                    }
                    geometry.rowTops.forEach { y -> drawRect(colors.tableBorder, Offset(0f, y.toFloat()), Size(geometry.width.toFloat(), border)) }
                    drawRect(colors.tableBorder, Offset(0f, geometry.height - border), Size(geometry.width.toFloat(), border))
                    geometry.columnLefts.forEach { x -> drawRect(colors.tableBorder, Offset(x.toFloat(), 0f), Size(border, geometry.height.toFloat())) }
                    drawRect(colors.tableBorder, Offset(geometry.width - border, 0f), Size(border, geometry.height.toFloat()))
                },
            ) { measurables, _ ->
                val maxWidths = IntArray(columnCount)
                val minWidths = IntArray(columnCount)
                measurables.forEachIndexed { index, measurable ->
                    val column = index % columnCount
                    maxWidths[column] = maxOf(maxWidths[column], measurable.maxIntrinsicWidth(Constraints.Infinity))
                    minWidths[column] = maxOf(minWidths[column], measurable.minIntrinsicWidth(Constraints.Infinity))
                }
                val widths = tableColumnWidths(minWidths, maxWidths, available - border.toInt())
                val placeables = measurables.mapIndexed { index, measurable ->
                    val w = widths[index % columnCount]
                    measurable.measure(Constraints(minWidth = w, maxWidth = w))
                }
                val rowHeights = (0 until rows.size).map { row ->
                    (0 until columnCount).maxOf { column -> placeables[row * columnCount + column].height }
                }
                val totalWidth = widths.sum() + border.toInt()
                val totalHeight = rowHeights.sum() + border.toInt()
                geometry.width = totalWidth
                geometry.height = totalHeight
                geometry.rowTops = rowHeights.runningFold(0) { acc, h -> acc + h }.dropLast(1)
                geometry.columnLefts = widths.toList().runningFold(0) { acc, w -> acc + w }.dropLast(1)
                layout(totalWidth, totalHeight) {
                    var y = 0
                    rowHeights.forEachIndexed { row, height ->
                        var x = 0
                        for (column in 0 until columnCount) {
                            placeables[row * columnCount + column].placeRelative(x, y)
                            x += widths[column]
                        }
                        y += height
                    }
                }
            }
        }
    }
}

private class TableGeometry {
    var width = 0
    var height = 0
    var rowTops: List<Int> = emptyList()
    var columnLefts: List<Int> = emptyList()
}

/**
 * Column widths of an auto-layout table stretched to [available]: extra space follows the
 * max-content widths; when content does not fit, columns shrink toward their min-content width.
 */
internal fun tableColumnWidths(minWidths: IntArray, maxWidths: IntArray, available: Int): IntArray {
    val sumMax = maxWidths.sum()
    val sumMin = minWidths.sum()
    if (sumMax <= 0) return IntArray(maxWidths.size) { available / maxOf(1, maxWidths.size) }
    return when {
        sumMax <= available -> IntArray(maxWidths.size) { i -> maxWidths[i] * available / sumMax }
            .also { widths -> widths[widths.lastIndex] += available - widths.sum() }
        sumMin < available -> {
            val extra = available - sumMin
            val flexible = (sumMax - sumMin).coerceAtLeast(1)
            IntArray(maxWidths.size) { i -> minWidths[i] + (maxWidths[i] - minWidths[i]) * extra / flexible }
                .also { widths -> widths[widths.lastIndex] += available - widths.sum() }
        }
        else -> minWidths.copyOf()
    }
}

/** File name of the code-block download (Web `.download-btn` handler: `code.<ext>`, Dockerfile, Makefile). */
internal fun codeDownloadName(language: String): String {
    val lang = language.lowercase().ifBlank { "txt" }
    if (lang == "dockerfile") return "Dockerfile"
    if (lang == "makefile") return "Makefile"
    val map = mapOf(
        "python" to "py", "javascript" to "js", "typescript" to "ts", "markdown" to "md",
        "html" to "html", "css" to "css", "json" to "json", "xml" to "xml", "sql" to "sql",
        "bash" to "sh", "sh" to "sh", "shell" to "sh", "zsh" to "sh",
        "c" to "c", "cpp" to "cpp", "csharp" to "cs", "cs" to "cs",
        "java" to "java", "kotlin" to "kt", "swift" to "swift",
        "go" to "go", "rust" to "rs", "ruby" to "rb", "php" to "php",
        "perl" to "pl", "lua" to "lua", "r" to "r", "matlab" to "m",
        "yaml" to "yaml", "yml" to "yaml", "toml" to "toml", "ini" to "ini",
        "plaintext" to "txt", "text" to "txt",
    )
    var ext = map[lang] ?: lang
    if (lang.length > 8 || Regex("[^a-z0-9]").containsMatchIn(lang)) ext = "txt"
    return "code.$ext"
}

/** Provides the code-block actions to every [MarkdownText] below. */
@Composable
internal fun ProvideMarkdownCodeActions(actions: MarkdownCodeActions, content: @Composable () -> Unit) {
    CompositionLocalProvider(LocalMarkdownCodeActions provides actions, content = content)
}

/** Kept for callers that only need the plain body color. */
@Composable
internal fun markdownTextColor(): Color = markdownColors().text

@Suppress("unused")
private fun widthCap(): Modifier = Modifier.widthIn(max = 832.dp)

/** `.canvas-code-placeholder`: a dashed theme pill in place of a fence while Canvas mode is on. */
@Composable
private fun CanvasPlaceholderPill(style: TextStyle) {
    val web = LocalWebPalette.current
    Box(
        Modifier.fillMaxWidth().clip(CircleShape).background(web.theme.rgb(0.12f))
            .drawBehind {
                drawRoundRect(web.theme.rgb(0.5f), cornerRadius = androidx.compose.ui.geometry.CornerRadius(size.height / 2),
                    style = androidx.compose.ui.graphics.drawscope.Stroke(1.dp.toPx(),
                        pathEffect = androidx.compose.ui.graphics.PathEffect.dashPathEffect(floatArrayOf(4.dp.toPx(), 3.dp.toPx()))))
            }
            .padding(horizontal = 16.dp, vertical = 12.8.dp),
        contentAlignment = Alignment.Center,
    ) { Text(CANVAS_PLACEHOLDER_TEXT, style = style.copy(color = web.theme200)) }
}

/** Optional handler provided by Math Steps so tapping a diagram reveals a single-diagram repair button. */
internal data class MathSvgRepairHandler(
    val onRepair: (diagramIndex: Int, done: (Boolean, String?) -> Unit) -> Unit,
)

internal val LocalMathSvgRepair = compositionLocalOf<MathSvgRepairHandler?> { null }
internal val LocalMathSvgIndexCounter = compositionLocalOf<IntArray?> { null }

/** Web `.svg-render-box`: the drawing on a light, checkered card; it never loads external references. */
@Composable
private fun SvgRenderBox(markup: String, style: TextStyle, fromCode: Boolean = false) {
    val svg = remember(markup) {
        if (markup.length > 300_000) null else runCatching { com.caverock.androidsvg.SVG.getFromString(markup) }.getOrNull()
    }
    if (svg == null && !fromCode) { Text(markup, style = style); return }
    val repairHandler = if (fromCode) LocalMathSvgRepair.current else null
    val counter = if (fromCode) LocalMathSvgIndexCounter.current else null
    val diagramIndex = remember(markup, counter) {
        if (counter != null) {
            val idx = counter[0]
            counter[0] = idx + 1
            idx
        } else 0
    }
    var repairOpen by remember(markup) { mutableStateOf(false) }
    var repairing by remember(markup) { mutableStateOf(false) }
    var repairError by remember(markup) { mutableStateOf<String?>(null) }
    val shape = RoundedCornerShape(12.dp)
    val density = LocalDensity.current.density
    val cardBg = Color(0xFFF8FAFC)
    var sampleBgIsLight by remember(markup) { mutableStateOf(true) }
    Column(
        Modifier.fillMaxWidth().clip(shape).background(cardBg).border(1.dp, Color(148, 163, 184).copy(alpha = 0.25f), shape)
            .then(
                if (repairHandler != null) Modifier.clickable { repairOpen = !repairOpen; repairError = null }
                else Modifier
            )
            .padding(12.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        BoxWithConstraints(Modifier.fillMaxWidth(), contentAlignment = Alignment.Center) {
            val available = constraints.maxWidth.coerceAtLeast(1)
            val frame = remember(markup, available, density) {
                if (svg == null) return@remember null
                runCatching {
                    val box = svg.documentViewBox
                    val docW = svg.documentWidth.takeIf { it > 0 } ?: box?.width() ?: 300f
                    val docH = svg.documentHeight.takeIf { it > 0 } ?: box?.height() ?: 150f
                    val fill = fromCode && svg.documentWidth <= 0f
                    val scale = (available / (docW * density)).let { if (fill) it else it.coerceAtMost(1f) } * density
                    SvgFrame((docW * scale).toInt().coerceIn(1, 4096), (docH * scale).toInt().coerceIn(1, 4096))
                }.getOrNull()
            }
            val animated = remember(markup) { svgHasAnimation(markup) && svgAnimationSafe(markup) }
            val animate = LocalSvgAnimation.current && !LocalReduceMotion.current
            var webViewFailed by remember(markup) { mutableStateOf(false) }
            if (animated && animate && frame != null && !webViewFailed) {
                AnimatedSvg(markup, frame.width, frame.height, onError = { webViewFailed = true })
            } else {
                val bitmap = remember(markup, available, density, frame) {
                    if (svg == null || frame == null) return@remember null
                    runCatching {
                        svg.setDocumentWidth(frame.width.toFloat()); svg.setDocumentHeight(frame.height.toFloat())
                        android.graphics.Bitmap.createBitmap(frame.width, frame.height, android.graphics.Bitmap.Config.ARGB_8888)
                            .also { svg.renderToCanvas(android.graphics.Canvas(it)) }
                    }.getOrNull()
                }
                LaunchedEffect(bitmap, markup) {
                    sampleBgIsLight = sampleSvgBottomRightIsLight(bitmap, cardBg)
                }
                if (bitmap != null) androidx.compose.foundation.Image(bitmap.asImageBitmap(), contentDescription = null)
                else if (fromCode) Text("SVGを描画できませんでした", style = style.copy(fontSize = 12.sp, color = Color(0xFF64748B)), textAlign = TextAlign.Center, modifier = Modifier.fillMaxWidth())
                else Text(markup, style = style)
            }
        }
        if (repairHandler != null && (repairOpen || repairing || repairError != null)) {
            val buttonBg = if (sampleBgIsLight) Color(0xFF0F172A) else Color(0xFFF8FAFC)
            val buttonFg = if (sampleBgIsLight) Color(0xFFF8FAFC) else Color(0xFF0F172A)
            val buttonBorder = if (sampleBgIsLight) Color(0x33FFFFFF) else Color(0x330F172A)
            val errorColor = if (sampleBgIsLight) Color(0xFFDC2626) else Color(0xFFFCA5A5)
            Row(
                Modifier.fillMaxWidth().padding(top = 2.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.End),
            ) {
                repairError?.let { err ->
                    Text(err, fontSize = 11.sp, color = errorColor, modifier = Modifier.weight(1f))
                }
                val btnShape = RoundedCornerShape(8.dp)
                Row(
                    Modifier
                        .clip(btnShape)
                        .background(if (repairing) buttonBg.copy(alpha = 0.72f) else buttonBg)
                        .border(1.dp, buttonBorder, btnShape)
                        .clickable(enabled = !repairing) {
                            repairing = true
                            repairError = null
                            repairHandler.onRepair(diagramIndex) { ok, err ->
                                repairing = false
                                if (ok) repairOpen = false
                                else repairError = err ?: "図を修正できませんでした"
                            }
                        }
                        .padding(horizontal = 10.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    FaIcon(R.drawable.fa_solid_screwdriver_wrench, null, size = 11.dp, tint = buttonFg)
                    Text(
                        if (repairing) "図を修正しています…" else "この図を修正",
                        fontSize = 11.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = buttonFg,
                    )
                }
            }
        }
    }
}

private fun sampleSvgBottomRightIsLight(bitmap: android.graphics.Bitmap?, cardBg: Color): Boolean {
    if (bitmap == null || bitmap.width <= 0 || bitmap.height <= 0) return true
    return runCatching {
        val bgR = cardBg.red * 255f
        val bgG = cardBg.green * 255f
        val bgB = cardBg.blue * 255f
        val startX = (bitmap.width * 0.60f).toInt().coerceIn(0, bitmap.width - 1)
        val startY = (bitmap.height * 0.78f).toInt().coerceIn(0, bitmap.height - 1)
        val stepX = ((bitmap.width - startX) / 8).coerceAtLeast(1)
        val stepY = ((bitmap.height - startY) / 4).coerceAtLeast(1)
        var sumLum = 0f
        var count = 0
        var y = startY
        while (y < bitmap.height) {
            var x = startX
            while (x < bitmap.width) {
                val px = bitmap.getPixel(x, y)
                val a = ((px ushr 24) and 0xFF) / 255f
                val r = (((px ushr 16) and 0xFF) * a) + bgR * (1f - a)
                val g = (((px ushr 8) and 0xFF) * a) + bgG * (1f - a)
                val b = ((px and 0xFF) * a) + bgB * (1f - a)
                sumLum += (0.2126f * r + 0.7152f * g + 0.0722f * b) / 255f
                count += 1
                x += stepX
            }
            y += stepY
        }
        if (count == 0) true else (sumLum / count) >= 0.55f
    }.getOrDefault(true)
}

private data class SvgFrame(val width: Int, val height: Int)

/** Browser `<details>`: "▶ summary" toggles the content ("▼" while open). */
@Composable
private fun DetailsBlock(
    block: MarkdownBlock.Details,
    style: TextStyle,
    colors: MarkdownColors,
    loader: FileBytesLoader?,
    onOpen: (String) -> Unit,
    startCollapsed: Boolean,
) {
    var open by remember(block) { mutableStateOf(block.open) }
    Column(Modifier.fillMaxWidth()) {
        Row(
            Modifier.clickable(role = androidx.compose.ui.semantics.Role.Button, onClickLabel = if (open) "閉じる" else "開く") { open = !open },
            verticalAlignment = Alignment.Top,
        ) {
            Text(if (open) "▼ " else "▶ ", style = style.copy(fontSize = style.fontSize * 0.75f))
            InlineText(block.summary, style, colors)
        }
        if (open) PreWrapBlocks(block.blocks, style, colors, loader, onOpen, startCollapsed, leadingLine = false)
    }
}
