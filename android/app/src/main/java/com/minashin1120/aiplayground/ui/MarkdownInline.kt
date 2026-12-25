package com.minashin1120.aiplayground.ui

import androidx.compose.foundation.text.InlineTextContent
import androidx.compose.foundation.text.appendInlineContent
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.LocalTextStyle
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.takeOrElse
import androidx.compose.ui.layout.LayoutCoordinates
import androidx.compose.ui.layout.layout
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.positionInWindow
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.LinkAnnotation
import androidx.compose.ui.text.ParagraphStyle
import androidx.compose.ui.text.Placeholder
import androidx.compose.ui.text.PlaceholderVerticalAlign
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.TextLinkStyles
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.BaselineShift
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.text.withLink
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.Constraints
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.isSpecified
import androidx.compose.ui.unit.sp
import androidx.compose.ui.unit.takeOrElse

// ---------------------------------------------------------------------------------------------
// Inline Markdown
// ---------------------------------------------------------------------------------------------

private val InlineCodeSize = 13.68.sp
private const val CODE_PAD = "codepad"

/** Inline code spans carry a start/end placeholder so the background gets the Web 6.4px padding. */
internal data class InlineMarkdown(val text: AnnotatedString, val codeRanges: List<IntRange>, val math: List<InlineMath> = emptyList())

/** A formula placeholder at [start] in the text; its alternate text is the [latexToDisplay] approximation ([alternate]). */
internal data class InlineMath(val id: String, val tex: String, val display: Boolean, val start: Int, val alternate: String = "")

/**
 * [InlineMarkdown] with each typeset formula ([ready] ids) reduced to its [MathCopyText] token, so a long press
 * selects the formula whole. Formulas still loading keep their approximation as text.
 */
internal fun InlineMarkdown.withMathTokens(ready: Set<String>): InlineMarkdown {
    if (math.none { it.id in ready && it.alternate.isNotEmpty() }) return this
    val source = text
    val formulas = math
    var cursor = 0
    var shift = 0
    // Original end offset of each swapped formula and the total shift from there on.
    val shifts = mutableListOf<Pair<Int, Int>>()
    val moved = mutableListOf<InlineMath>()
    val built = buildAnnotatedString {
        formulas.forEach { item ->
            val placed = item.copy(start = item.start + shift)
            if (item.id !in ready || item.alternate.isEmpty()) { moved += placed; return@forEach }
            val end = item.start + item.alternate.length
            append(source.subSequence(cursor, item.start))
            // The styles over the whole formula (its serif italic, an enclosing bold or heading size) size the placeholder.
            val piece = source.subSequence(item.start, end)
            val styles = piece.spanStyles.filter { it.start == 0 && it.end == piece.length }
            styles.forEach { pushStyle(it.item) }
            val token = MathCopyText.token(item.alternate)
            appendInlineContent(item.id, token)
            repeat(styles.size) { pop() }
            moved += placed
            shift += token.length - item.alternate.length
            shifts += end to shift
            cursor = end
        }
        append(source.subSequence(cursor, source.length))
    }
    fun shiftAt(offset: Int) = shifts.lastOrNull { it.first <= offset }?.second ?: 0
    return InlineMarkdown(built, codeRanges.map { (it.first + shiftAt(it.first))..(it.last + shiftAt(it.first)) }, moved)
}

private class InlineParts {
    val codeRanges = mutableListOf<IntRange>()
    val math = mutableListOf<InlineMath>()
}

private const val MATH_PREFIX = "math:"
private val BEGIN_ENV = Regex("^\\\\begin\\{([a-zA-Z*]+)\\}")

private val AUTOLINK = Regex("^<(https?://[^>\\s]+)>")
private val BARE_URL = Regex("^(https?://|www\\.)[^\\s<]*[^\\s<?!.,:*_~)\\]]")
private val ESCAPABLE = "\\`*_{}[]()#+-.!|~<>$"

internal fun parseInlineMarkdown(
    source: String,
    colors: MarkdownColors,
    footnotes: Map<String, Int> = emptyMap(),
): InlineMarkdown {
    val parts = InlineParts()
    val text = buildAnnotatedString { appendInline(source, colors, parts, footnotes) }
    return InlineMarkdown(text, parts.codeRanges, parts.math)
}

private val INLINE_FOOTNOTE_REF = Regex("^\\[\\^([^\\s\\]]+)]")

private fun AnnotatedString.Builder.appendInline(
    source: String,
    colors: MarkdownColors,
    parts: InlineParts,
    footnotes: Map<String, Int> = emptyMap(),
) {
    var i = 0
    val plain = StringBuilder()
    fun flush() { if (plain.isNotEmpty()) { append(plain.toString()); plain.clear() } }
    // MathJax draws the formula in place of its text approximation (shown while loading or if it fails).
    fun math(tex: String, display: Boolean) {
        flush()
        val id = MATH_PREFIX + parts.math.size
        val alternate = latexToDisplay(tex).ifEmpty { " " }
        parts.math += InlineMath(id, tex, display, length, alternate)
        withStyle(SpanStyle(fontFamily = FontFamily.Serif, fontStyle = FontStyle.Italic)) {
            // Add the placeholder only after typesetting in withMathTokens. Copying slices
            // with existing inline annotations leaves zero-length spans at formula boundaries;
            // Android never measures those spans and Compose crashes reading their width.
            append(alternate)
        }
    }
    while (i < source.length) {
        if (source.startsWith("\\\\(", i) || source.startsWith("\\\\[", i)) {
            val display = source[i + 2] == '['
            val closer = if (display) "\\\\]" else "\\\\)"
            val end = source.indexOf(closer, i + 3)
            if (end > i + 3) {
                math(source.substring(i + 3, end), display)
                i = end + 3
                continue
            }
        }
        val c = source[i]
        val rest = source.substring(i)
        // Escapes
        if (c == '\\' && i + 1 < source.length && source[i + 1] in ESCAPABLE && !rest.startsWith("\\(") && !rest.startsWith("\\[")) {
            plain.append(source[i + 1]); i += 2; continue
        }
        // Display math $$ … $$ / \[ … \] inside a paragraph: MathJax sets it on its own centered line.
        val closer = when {
            rest.startsWith("$$") -> "$$"
            rest.startsWith("\\[") -> "\\]"
            else -> null
        }
        if (closer != null) {
            val end = source.indexOf(closer, i + 2)
            if (end > i + 2 && source.substring(i + 2, end).isNotBlank()) {
                flush()
                withStyle(ParagraphStyle(textAlign = TextAlign.Center)) { math(source.substring(i + 2, end), true) }
                i = end + 2; continue
            }
        }
        // Environments outside delimiters (Web protects `\begin{env}…\end{env}` and MathJax sets them as display math).
        if (rest.startsWith("\\begin{")) {
            val env = BEGIN_ENV.find(rest)
            if (env != null) {
                val close = "\\end{${env.groupValues[1]}}"
                val end = source.indexOf(close, i + env.value.length)
                if (end > i + env.value.length) {
                    flush()
                    withStyle(ParagraphStyle(textAlign = TextAlign.Center)) { math(source.substring(i, end + close.length), true) }
                    i = end + close.length; continue
                }
            }
        }
        // Inline math \( … \); like Web, a full-width \（ or \） from the model also delimits it.
        if (rest.startsWith("\\(") || rest.startsWith("\\（")) {
            val end = listOf(source.indexOf("\\)", i + 2), source.indexOf("\\）", i + 2)).filter { it >= 0 }.minOrNull() ?: -1
            if (end > 0) {
                math(source.substring(i + 2, end), false)
                i = end + 2; continue
            }
        }
        if (c == '$' && i + 1 < source.length && source[i + 1] != ' ' && source[i + 1] != '$') {
            val end = source.indexOf('$', i + 1)
            if (end > i + 1 && source[end - 1] != ' ') {
                val body = source.substring(i + 1, end)
                val singleLine = !body.contains('\n')
                val multilineTex = !body.contains("\n\n") && body.contains('\\')
                if (singleLine || multilineTex) {
                    math(if (singleLine) body else body.replace('\n', ' '), false)
                    i = end + 1; continue
                }
            }
        }
        // Code spans (one or more backticks)
        if (c == '`') {
            var ticks = 0
            while (i + ticks < source.length && source[i + ticks] == '`') ticks++
            val fence = "`".repeat(ticks)
            val end = source.indexOf(fence, i + ticks)
            if (end > 0) {
                flush()
                var code = source.substring(i + ticks, end).replace('\n', ' ')
                if (code.length > 2 && code.startsWith(" ") && code.endsWith(" ")) code = code.substring(1, code.length - 1)
                val startIndex = length
                appendInlineContent(CODE_PAD, "\u2060")
                withStyle(SpanStyle(fontFamily = WebFonts.mono, fontSize = InlineCodeSize, color = colors.inlineCode)) { append(code) }
                appendInlineContent(CODE_PAD, "\u2060")
                parts.codeRanges += startIndex until length
                i = end + ticks; continue
            }
        }
        // Images (non-attachment images render as their alt text)
        if (rest.startsWith("![")) {
            val match = Regex("^!\\[([^\\]]*)]\\(([^)\\s]+)(?:\\s+\"[^\"]*\")?\\)").find(rest)
            if (match != null) { flush(); append(match.groupValues[1]); i += match.value.length; continue }
        }
        // Footnote references [^id]
        if (c == '[' && i + 1 < source.length && source[i + 1] == '^' && footnotes.isNotEmpty()) {
            val match = INLINE_FOOTNOTE_REF.find(rest)
            val number = match?.let { footnotes[it.groupValues[1]] }
            if (match != null && number != null) {
                flush()
                withStyle(SpanStyle(color = colors.link, fontSize = 0.75.em, baselineShift = BaselineShift.Superscript, fontWeight = FontWeight.SemiBold)) {
                    append("[$number]")
                }
                i += match.value.length
                continue
            }
        }
        // Links
        if (c == '[') {
            val match = Regex("^\\[((?:[^\\[\\]]|\\[[^\\]]*])*)]\\(\\s*<?([^)\\s>]+)>?(?:\\s+\"[^\"]*\")?\\s*\\)").find(rest)
            if (match != null) {
                flush()
                val url = markdownLinkTarget(match.groupValues[2])
                if (url == null) appendInline(match.groupValues[1], colors, parts, footnotes)
                else withLink(LinkAnnotation.Url(url, TextLinkStyles(SpanStyle(color = colors.link, textDecoration = TextDecoration.Underline)))) {
                    appendInline(match.groupValues[1], colors, parts, footnotes)
                }
                i += match.value.length; continue
            }
        }
        val autolink = AUTOLINK.find(rest)
        if (autolink != null) {
            flush()
            val url = safeWebUrl(autolink.groupValues[1])
            if (url == null) append(autolink.groupValues[1])
            else withLink(LinkAnnotation.Url(url, TextLinkStyles(SpanStyle(color = colors.link, textDecoration = TextDecoration.Underline)))) { append(autolink.groupValues[1]) }
            i += autolink.value.length
            continue
        }
        if (c == '<') {
            val consumed = appendInlineHtml(rest, colors, parts, ::flush)
            if (consumed > 0) { i += consumed; continue }
        }
        val previous = if (i > 0) source[i - 1] else ' '
        if ((c == 'h' || c == 'w') && !previous.isLetterOrDigit()) {
            val match = BARE_URL.find(rest)
            if (match != null) {
                flush()
                val raw = match.value
                val url = safeWebUrl(if (raw.startsWith("www.")) "http://$raw" else raw)
                if (url == null) append(raw)
                else withLink(LinkAnnotation.Url(url, TextLinkStyles(SpanStyle(color = colors.link, textDecoration = TextDecoration.Underline)))) { append(raw) }
                i += raw.length; continue
            }
        }
        // Strong / emphasis / strikethrough
        if (rest.startsWith("**") || rest.startsWith("__")) {
            val marker = rest.substring(0, 2)
            val end = source.indexOf(marker, i + 2)
            if (end > i + 2 && !source[i + 2].isWhitespace() && !source[end - 1].isWhitespace()) {
                flush()
                withStyle(SpanStyle(fontWeight = FontWeight.Bold)) { appendInline(source.substring(i + 2, end), colors, parts, footnotes) }
                i = end + 2; continue
            }
        }
        if (rest.startsWith("~~")) {
            val end = source.indexOf("~~", i + 2)
            if (end > i + 2) {
                flush()
                withStyle(SpanStyle(textDecoration = TextDecoration.LineThrough)) { appendInline(source.substring(i + 2, end), colors, parts, footnotes) }
                i = end + 2; continue
            }
        }
        if ((c == '*' || (c == '_' && !previous.isLetterOrDigit())) && i + 1 < source.length && !source[i + 1].isWhitespace()) {
            var end = source.indexOf(c, i + 1)
            while (end > 0 && end + 1 < source.length && source[end + 1] == c) end = source.indexOf(c, end + 2)
            if (end > i + 1 && !source[end - 1].isWhitespace() && (c == '*' || end + 1 >= source.length || !source[end + 1].isLetterOrDigit())) {
                flush()
                withStyle(SpanStyle(fontStyle = FontStyle.Italic)) { appendInline(source.substring(i + 1, end), colors, parts, footnotes) }
                i = end + 1; continue
            }
        }
        plain.append(c)
        i++
    }
    flush()
}

private val HTML_BREAK = Regex("^<br\\s*/?>", RegexOption.IGNORE_CASE)
private val HTML_COMMENT = Regex("^<!--[\\s\\S]*?-->")
private val HTML_DROPPED = Regex("^<(script|style|iframe|object|embed|noscript|template)\\b[^>]*>[\\s\\S]*?</\\1\\s*>", RegexOption.IGNORE_CASE)
private val HTML_OPEN = Regex("^<([A-Za-z][A-Za-z0-9-]*)((?:\\s+[^<>]*?)?)\\s*(/?)>")
private val HTML_CLOSE = Regex("^</[A-Za-z][A-Za-z0-9-]*\\s*>")
private val HTML_HREF = Regex("href\\s*=\\s*(\"([^\"]*)\"|'([^']*)'|([^\\s>]+))", RegexOption.IGNORE_CASE)

/**
 * Raw HTML inside an answer, as Web shows it after DOMPurify: `<br>`, the text styles, links and code are
 * drawn; script-like elements vanish with their content; other tags are dropped and their text kept.
 * Returns the characters consumed, or 0 when [rest] does not start with a tag.
 */
private fun AnnotatedString.Builder.appendInlineHtml(rest: String, colors: MarkdownColors, parts: InlineParts, flush: () -> Unit): Int {
    HTML_BREAK.find(rest)?.let { flush(); append("\n"); return it.value.length }
    HTML_COMMENT.find(rest)?.let { flush(); return it.value.length }
    HTML_DROPPED.find(rest)?.let { flush(); return it.value.length }
    val open = HTML_OPEN.find(rest)
    if (open != null) {
        val name = open.groupValues[1].lowercase()
        val closing = Regex("</${Regex.escape(name)}\\s*>", RegexOption.IGNORE_CASE).find(rest, open.value.length)
        val style: SpanStyle? = when (name) {
            "b", "strong" -> SpanStyle(fontWeight = FontWeight.Bold)
            "i", "em", "cite", "var" -> SpanStyle(fontStyle = FontStyle.Italic)
            "u", "ins" -> SpanStyle(textDecoration = TextDecoration.Underline)
            "s", "del", "strike" -> SpanStyle(textDecoration = TextDecoration.LineThrough)
            "sup" -> SpanStyle(baselineShift = BaselineShift.Superscript, fontSize = 0.75.em)
            "sub" -> SpanStyle(baselineShift = BaselineShift.Subscript, fontSize = 0.75.em)
            "small" -> SpanStyle(fontSize = 0.83.em)
            "mark" -> SpanStyle(background = Color(0xFFFEF08A), color = Color(0xFF111827))
            "code", "kbd", "samp", "tt" -> SpanStyle(fontFamily = WebFonts.mono, fontSize = InlineCodeSize, color = colors.inlineCode)
            else -> null
        }
        if (open.groupValues[3].isEmpty() && closing != null && (style != null || name == "a")) {
            flush()
            val inner = rest.substring(open.value.length, closing.range.first)
            val href = if (name == "a") HTML_HREF.find(open.groupValues[2])?.let { m -> m.groupValues.drop(2).firstOrNull { it.isNotEmpty() } }
                ?.let(::markdownLinkTarget) else null
            when {
                href != null -> withLink(LinkAnnotation.Url(href, TextLinkStyles(SpanStyle(color = colors.link, textDecoration = TextDecoration.Underline)))) {
                    appendInline(inner, colors, parts)
                }
                style != null -> withStyle(style) { appendInline(inner, colors, parts) }
                else -> appendInline(inner, colors, parts)
            }
            return closing.range.last + 1
        }
        flush()
        return open.value.length
    }
    HTML_CLOSE.find(rest)?.let { flush(); return it.value.length }
    return 0
}

@Composable
internal fun InlineText(text: String, style: TextStyle, colors: MarkdownColors) {
    val footnotes = LocalMarkdownFootnotes.current
    val parsed = remember(text, colors, footnotes) { parseInlineMarkdown(text, colors, footnotes) }
    val flash = LocalQuoteFlash.current
    val range = remember(parsed, flash?.query) {
        flash?.let { findQuoteRange(parsed.text.text, it.query) }
    }
    val flashed = remember(parsed, flash?.alpha, range) {
        if (flash == null || flash.alpha <= 0f || range == null) parsed
        else InlineMarkdown(
            text = AnnotatedString(
                parsed.text.text,
                spanStyles = parsed.text.spanStyles + AnnotatedString.Range(
                    SpanStyle(background = QuoteFlashColor.copy(alpha = 0.5f * flash.alpha)),
                    range.first,
                    range.last + 1,
                ),
            ),
            codeRanges = parsed.codeRanges,
            math = parsed.math,
        )
    }
    InlineRichText(
        flashed,
        style,
        colors.inlineCodeBackground,
        quoteRange = range,
        onQuoteLocated = flash?.onLocated,
    )
}

/** True inside a bubble-wide selection, so nested text joins it instead of starting its own. */
private val LocalMessageSelection = staticCompositionLocalOf { false }

/** False in list/overview modes (e.g. MathSteps 「すべて表示」) where card taps must win over text selection. */
internal val LocalMessageSelectionEnabled = staticCompositionLocalOf { true }

/** Joins the bubble selection, except for text in an independently scrolling viewport. */
@Composable
internal fun MessageSelection(independent: Boolean = false, content: @Composable () -> Unit) {
    if (!LocalMessageSelectionEnabled.current || (LocalMessageSelection.current && !independent)) content()
    else {
        val trace = LocalInteractionTrace.current ?: rememberInteractionTrace("message")
        ProvideMathCopy {
            SelectionContainer(modifier = Modifier.observeInteraction(trace)) {
                CompositionLocalProvider(LocalMessageSelection provides true, LocalInteractionTrace provides trace, content = content)
            }
        }
    }
}

/** Text with Web inline-code chips: rounded 6.4px background, 6.4px side padding, 24px tall. */
@Composable
internal fun InlineRichText(
    source: InlineMarkdown,
    style: TextStyle,
    codeBackground: Color,
    modifier: Modifier = Modifier,
    maxLines: Int = Int.MAX_VALUE,
    overflow: TextOverflow = TextOverflow.Clip,
    // One-line controls such as the quote bar keep their own tap handling instead
    // of starting a text selection inside the strip.
    selectable: Boolean = true,
    /** The quoted range to report the window position of, and where to report it (quote jump). */
    quoteRange: IntRange? = null,
    onQuoteLocated: ((Float) -> Unit)? = null,
) {
    var textLayout by remember { mutableStateOf<TextLayoutResult?>(null) }
    var textCoords by remember { mutableStateOf<LayoutCoordinates?>(null) }
    val density = LocalDensity.current
    val baseLocalStyle = LocalTextStyle.current
    val hasMath = source.math.isNotEmpty()
    var shrinkWidth by remember { mutableIntStateOf(Constraints.Infinity) }
    val mathStates = source.math.map { item -> key(item.id, item.tex) { rememberMathState(item.tex, item.display) } }
    val ready = source.math.filterIndexed { index, _ -> mathStates[index] is MathState.Ready }.map { it.id }.toSet()
    val parsed = remember(source, ready) { source.withMathTokens(ready) }
    // Long-press word boundaries. The laid-out string has the breaks; quote and code offsets stay
    // in the original string and are mapped when they are read back from the layout.
    val breaks = remember(parsed.text.text) { selectionBreakOffsets(parsed.text.text) }
    val shown = remember(parsed.text, breaks) { parsed.text.withSelectionBreaks(breaks) }
    val shownCode = remember(parsed.codeRanges, breaks) { parsed.codeRanges.map { mapSelectionRange(breaks, it) } }
    val shownQuote = remember(quoteRange, breaks) { quoteRange?.let { mapSelectionRange(breaks, it) } }
    // Formula baselines are read from the laid-out string, whose indexes include the breaks.
    val shownMath = remember(parsed.math, breaks) {
        if (breaks.isEmpty()) parsed.math
        else parsed.math.map { item -> item.copy(start = mapSelectionRange(breaks, item.start..item.start).first) }
    }
    val mathColor = style.color.takeOrElse { LocalContentColor.current }
    val fontPx = with(density) { style.fontSize.takeOrElse { 16.sp }.toPx() }
    // A specified lineHeight makes Compose force every line of the text to that height, so a formula
    // taller than it (e.g. \dfrac) was drawn over the lines above and below. Web only grows the line
    // that holds the formula; without the fixed height the placeholder's metrics expand just that line.
    val tallestMathPx = shownMath.foldIndexed(0f) { index, tallest, item ->
        val svg = (mathStates[index] as? MathState.Ready)?.svg ?: return@foldIndexed tallest
        val scale = fittedMathScale(svg.widthEm, shrinkWidth, fontPx)
        maxOf(tallest, inlineMathHeightEm(svg, scale, item.display) * fontPx)
    }
    val effectiveLineHeight = if (style.lineHeight.isSpecified) style.lineHeight else baseLocalStyle.lineHeight
    val lineHeightPx = if (effectiveLineHeight.isSpecified && effectiveLineHeight.isSp) with(density) { effectiveLineHeight.toPx() } else 0f
    val dropLineHeight = lineHeightPx > 0f && tallestMathPx > lineHeightPx
    val bodyStyle = if (dropLineHeight) {
        style.copy(lineHeight = TextUnit.Unspecified)
    } else style
    val inline = remember(shownMath, mathStates, mathColor, shrinkWidth, fontPx) {
        val map = HashMap<String, InlineTextContent>()
        map[CODE_PAD] = InlineTextContent(Placeholder(6.4.sp, 1.sp, PlaceholderVerticalAlign.TextCenter)) {}
        shownMath.forEachIndexed { index, item ->
            val svg = (mathStates[index] as? MathState.Ready)?.svg ?: return@forEachIndexed
            map[item.id] = inlineMathContent(item, svg, mathColor, shrinkWidth, fontPx, { textCoords }) { textLayout }
        }
        map
    }
    val chipHeight = with(density) { 24.dp.toPx() }
    val radius = with(density) { 6.4.dp.toPx() }
    val needsQuoteLocate = shownQuote != null && onQuoteLocated != null
    var windowTop by remember { mutableFloatStateOf(Float.NaN) }
    // Quote jump: once this block is laid out, tell the conversation where its quoted range starts.
    if (needsQuoteLocate) {
        LaunchedEffect(textLayout, windowTop, shownQuote, onQuoteLocated) {
            val layout = textLayout ?: return@LaunchedEffect
            val range = shownQuote ?: return@LaunchedEffect
            val report = onQuoteLocated ?: return@LaunchedEffect
            if (!windowTop.isFinite() || range.first < 0 || range.first >= layout.layoutInput.text.length) return@LaunchedEffect
            report(windowTop + layout.getBoundingBox(range.first).top)
        }
    }
    val textNode: @Composable () -> Unit = {
        Text(
            shown,
            style = bodyStyle,
            inlineContent = inline,
            onTextLayout = { textLayout = it },
            maxLines = maxLines,
            overflow = overflow,
            modifier = modifier
                .then(
                    if (needsQuoteLocate || hasMath) Modifier.onGloballyPositioned { coords ->
                        textCoords = coords
                        if (needsQuoteLocate) windowTop = coords.positionInWindow().y
                    } else Modifier
                )
                // Screen readers get the approximations, not the formula tokens.
                .then(if (parsed === source) Modifier else Modifier.semantics { contentDescription = source.text.text })
                .then(
                    if (!hasMath) Modifier
                    // Formulas wider than the bubble shrink to fit, so only recompose when a formula's fitted scale actually changes.
                    else Modifier.layout { measurable, constraints ->
                        val maxW = constraints.maxWidth
                        if (maxW != shrinkWidth) {
                            val scaleChanges = shownMath.indices.any { index ->
                                val svg = (mathStates[index] as? MathState.Ready)?.svg ?: return@any false
                                fittedMathScale(svg.widthEm, shrinkWidth, fontPx) != fittedMathScale(svg.widthEm, maxW, fontPx)
                            }
                            if (scaleChanges) shrinkWidth = maxW
                        }
                        val placeable = measurable.measure(constraints)
                        layout(placeable.width, placeable.height) { placeable.place(0, 0) }
                    },
                )
                .drawBehind {
                    val result = textLayout ?: return@drawBehind
                    shownCode.forEach { range ->
                        if (range.first >= result.layoutInput.text.length) return@forEach
                        val last = range.last.coerceAtMost(result.layoutInput.text.length - 1)
                        var lineIndex = result.getLineForOffset(range.first)
                        var segmentStart = range.first
                        for (offset in range.first..last + 1) {
                            val lineAt = if (offset <= last) result.getLineForOffset(offset) else -1
                            if (lineAt != lineIndex) {
                                val isOrphanPad = (last - range.first >= 2) &&
                                    ((segmentStart == range.first && offset - 1 == range.first) ||
                                        (segmentStart == last && offset - 1 == last))
                                if (!isOrphanPad) {
                                    val left = result.getBoundingBox(segmentStart).left
                                    val right = result.getBoundingBox(offset - 1).right
                                    val center = (result.getLineTop(lineIndex) + result.getLineBottom(lineIndex)) / 2f
                                    drawRoundRect(
                                        codeBackground,
                                        topLeft = Offset(left, center - chipHeight / 2f),
                                        size = Size(right - left, chipHeight),
                                        cornerRadius = CornerRadius(radius, radius),
                                    )
                                }
                                lineIndex = lineAt
                                segmentStart = offset
                            }
                        }
                    }
                },
        )
    }
    val body: @Composable () -> Unit = {
        if (dropLineHeight) {
            // Text() merges LocalTextStyle with style, so leaving lineHeight Unspecified on bodyStyle alone
            // still inherits WebTypography.bodyLarge.lineHeight and clips tall inline formulas.
            CompositionLocalProvider(LocalTextStyle provides baseLocalStyle.copy(lineHeight = TextUnit.Unspecified)) {
                textNode()
            }
        } else {
            textNode()
        }
    }
    if (selectable) MessageSelection { body() } else body()
}
