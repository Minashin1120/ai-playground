package com.minashin1120.aiplayground.data

/**
 * Completed portion of a streaming Math Steps answer so the UI renders finished headings,
 * sections, equations, tables, and diagrams progressively without flashing broken Markdown.
 * Mirrors Web `extractCompletedMathStepsStreamText`.
 */
data class MathStepsStreamExtract(
    val completedText: String,
    val pendingKind: String,
    val hasPending: Boolean,
)

data class MathStepsSimplifyPreview(
    val body: String,
    val title: String,
    val partCount: Int,
    val pendingKind: String,
)

private val STREAM_HEADING_PREFIX_RE = Regex("""^\s{0,3}#{1,6}(?:\s|$)""")
private val STREAM_HASH_ONLY_RE = Regex("""^\s{0,3}#+$""")
private val STREAM_FENCE_PREFIX_RE = Regex("""^\s{0,3}(?:`{1,}|~{1,})""")
private val STREAM_FENCE_OPEN_RE = Regex("""^\s{0,3}(`{3,}|~{3,})(.*)$""")
private val STREAM_FENCE_CLOSE_CHARS_RE = Regex("""^(`+|~+)$""")
private val STREAM_TABLE_SEP_RE = Regex("""^\|[\s:-]+\|$""")
private val STREAM_SUBHEADING_RE = Regex("""^\s{0,3}#{3,6}\s+(.+?)\s*#*\s*$""")
private val STREAM_STEP_START_RE = Regex("""^\s{0,3}#{1,6}\s*(?:ス|ステ|ステッ|ステップ|S|St|Ste|Step)?""", RegexOption.IGNORE_CASE)
private val STREAM_STEP_LEADING_HEADING_RE = Regex("""^\s{0,3}#{1,6}\s*(?:ステップ|Step)\s*\d+[^\n]*\n?""", RegexOption.IGNORE_CASE)
private val STREAM_STEP_WORD_RE = Regex("""^\s{0,3}#{1,6}\s*(?:ステップ|Step)""", RegexOption.IGNORE_CASE)

private val STREAM_SUB_ANSWER_RE = Regex("""^(?:最終的な?)?(?:答え|答えの確認|解答の確認|結論)(?:$|[\s（(：:・／/])""")
private val STREAM_SUB_CALC_RE = Regex("""^(?:ノートに書く(?:式|こと|手順|計算|証明)?|計算|途中式|式変形|式|書き直す式|証明|解答)(?:$|[\s（(：:・／/])""")
private val STREAM_SUB_EXPLAIN_RE = Regex("""^(?:説明|解説|考え方|ポイント|見取り図|方針|作戦|公式|例|具体例|確認|理由|メモ|おさらい|前提)(?:$|[\s（(：:・／/])""")

private fun isKnownStreamSectionHeading(rawHeading: String): Boolean {
    val label = rawHeading.trim().trim('*').trimEnd(':', '：').trim()
    if (label.isEmpty()) return false
    return STREAM_SUB_ANSWER_RE.containsMatchIn(label) ||
        STREAM_SUB_CALC_RE.containsMatchIn(label) ||
        STREAM_SUB_EXPLAIN_RE.containsMatchIn(label)
}

private fun findMathStepsSafeInlinePrefix(line: String): String {
    if (line.isEmpty()) return ""
    val trimmed = line.trim()
    if (trimmed.isEmpty()) return ""
    if (STREAM_HEADING_PREFIX_RE.containsMatchIn(line) || STREAM_HASH_ONLY_RE.matches(line)) return ""
    if (STREAM_FENCE_PREFIX_RE.containsMatchIn(line)) return ""
    if (trimmed.startsWith("$$") || trimmed.startsWith("\\[") || trimmed == "$" || trimmed == "\\") return ""
    if (trimmed.startsWith("|")) return ""
    var inCode = false
    var codeTicks = 0
    var inMath = false
    var inParenMath = false
    var boldCount = 0
    var lastSafeEnd = 0
    var i = 0
    val n = line.length
    while (i < n) {
        val ch = line[i]
        if (!inCode && ch == '\\' && i + 1 < n) {
            val nextCh = line[i + 1]
            if (!inMath && nextCh == '(') {
                inParenMath = true
                i += 2
                continue
            }
            if (inParenMath && nextCh == ')') {
                inParenMath = false
                i += 2
                if (!inMath && boldCount % 2 == 0) lastSafeEnd = i
                continue
            }
            i += 2
            continue
        }
        if (!inMath && !inParenMath && ch == '`') {
            var end = i
            while (end < n && line[end] == '`') end++
            val len = end - i
            if (!inCode) {
                inCode = true
                codeTicks = len
            } else if (len == codeTicks) {
                inCode = false
                codeTicks = 0
                if (boldCount % 2 == 0) lastSafeEnd = end
            }
            i = end
            continue
        }
        if (!inCode && !inParenMath && ch == '$') {
            if (i + 1 < n && line[i + 1] == '$') break
            inMath = !inMath
            i++
            if (!inMath && boldCount % 2 == 0) lastSafeEnd = i
            continue
        }
        if (!inCode && !inMath && !inParenMath && ch == '*' && i + 1 < n && line[i + 1] == '*') {
            boldCount++
            i += 2
            if (boldCount % 2 == 0) lastSafeEnd = i
            continue
        }
        if (!inCode && !inMath && !inParenMath && boldCount % 2 == 0) {
            if (ch in "。、！？.!?)）」』】") {
                lastSafeEnd = i + 1
            }
        }
        i++
    }
    return if (lastSafeEnd > 0) line.substring(0, lastSafeEnd) else ""
}

/**
 * Extracts only the completed Markdown prefix of a streaming Math Steps answer.
 * Incomplete headings, code/mathsvg/mathcalc fences, display math, inline math,
 * dangling table headers, and empty section headings are held back until closed.
 */
fun extractCompletedMathStepsStream(rawText: String): MathStepsStreamExtract {
    val source = rawText.replace("\r\n", "\n").replace('\r', '\n')
    if (source.isEmpty()) return MathStepsStreamExtract("", "", false)
    val endsWithNewline = source.endsWith("\n")
    val splitLines = source.split('\n').toMutableList()
    val tailLine = if (endsWithNewline) "" else splitLines.removeAt(splitLines.lastIndex)
    if (endsWithNewline && splitLines.isNotEmpty() && splitLines.last().isEmpty()) {
        splitLines.removeAt(splitLines.lastIndex)
    }

    val out = ArrayList<String>(splitLines.size)
    var openFenceMarker: String? = null
    var openFenceLang = ""
    val pendingFenceLines = ArrayList<String>()
    var openDisplayMath: String? = null
    val pendingMathLines = ArrayList<String>()
    var pendingKind = ""

    for (line in splitLines) {
        val fenceMarker = openFenceMarker
        if (fenceMarker != null) {
            pendingFenceLines += line
            val trimmed = line.trim()
            if (trimmed.length >= fenceMarker.length &&
                trimmed[0] == fenceMarker[0] &&
                STREAM_FENCE_CLOSE_CHARS_RE.matches(trimmed)
            ) {
                out.addAll(pendingFenceLines)
                openFenceMarker = null
                openFenceLang = ""
                pendingFenceLines.clear()
            }
            continue
        }
        val mathDelim = openDisplayMath
        if (mathDelim != null) {
            pendingMathLines += line
            val trimmed = line.trim()
            val closed = (mathDelim == "$$" && (trimmed == "$$" || trimmed.endsWith("$$"))) ||
                (mathDelim == "\\[" && (trimmed == "\\]" || trimmed.endsWith("\\]")))
            if (closed) {
                out.addAll(pendingMathLines)
                openDisplayMath = null
                pendingMathLines.clear()
            }
            continue
        }
        val fenceMatch = STREAM_FENCE_OPEN_RE.matchEntire(line)
        if (fenceMatch != null) {
            val marker = fenceMatch.groupValues[1]
            val rest = fenceMatch.groupValues[2]
            if (!(marker[0] == '`' && rest.contains('`'))) {
                openFenceMarker = marker
                openFenceLang = rest.trim().split(Regex("""\s+""")).firstOrNull().orEmpty().lowercase()
                pendingFenceLines.clear()
                pendingFenceLines += line
                continue
            }
        }
        val trimmed = line.trim()
        if (trimmed == "$$" || (trimmed.startsWith("$$") && !trimmed.substring(2).contains("$$"))) {
            openDisplayMath = "$$"
            pendingMathLines.clear()
            pendingMathLines += line
            continue
        }
        if (trimmed == "\\[" || (trimmed.startsWith("\\[") && !trimmed.contains("\\]"))) {
            openDisplayMath = "\\["
            pendingMathLines.clear()
            pendingMathLines += line
            continue
        }
        out += line
    }

    if (openFenceMarker != null) {
        pendingKind = when (openFenceLang) {
            "mathsvg" -> "mathsvg"
            "mathcalc", "math-calc", "math_calc" -> "mathcalc"
            else -> "code"
        }
    } else if (openDisplayMath != null) {
        pendingKind = "math"
    } else if (tailLine.trim().isNotEmpty()) {
        val trimmedTail = tailLine.trim()
        val lastOut = out.lastOrNull()?.trim().orEmpty()
        val isTableFollowingHeader = lastOut.startsWith("|") && !STREAM_TABLE_SEP_RE.matches(lastOut)
        val safePrefix = if (isTableFollowingHeader) "" else findMathStepsSafeInlinePrefix(tailLine)
        if (safePrefix.isNotEmpty()) {
            out += safePrefix
            if (safePrefix.length < tailLine.length) pendingKind = "text"
        } else if (STREAM_HEADING_PREFIX_RE.containsMatchIn(tailLine) || STREAM_HASH_ONLY_RE.matches(tailLine)) {
            pendingKind = "heading"
        } else if (STREAM_FENCE_PREFIX_RE.containsMatchIn(tailLine)) {
            val lower = trimmedTail.lowercase()
            pendingKind = when {
                lower.contains("mathsvg") -> "mathsvg"
                lower.contains("mathcalc") || lower.contains("math-calc") || lower.contains("math_calc") -> "mathcalc"
                else -> "code"
            }
        } else if (trimmedTail.startsWith("$") || trimmedTail.startsWith("\\[")) {
            pendingKind = "math"
        } else if (trimmedTail.startsWith("|")) {
            pendingKind = "table"
        } else {
            pendingKind = "text"
        }
    }

    while (out.isNotEmpty()) {
        val last = out.last().trim()
        if (last.isEmpty()) {
            out.removeAt(out.lastIndex)
            continue
        }
        if (last.startsWith("|") && (out.size < 2 || !out[out.size - 2].trim().startsWith("|"))) {
            out.removeAt(out.lastIndex)
            if (pendingKind.isEmpty()) pendingKind = "table"
            continue
        }
        val sub = STREAM_SUBHEADING_RE.matchEntire(last)
        if (sub != null && isKnownStreamSectionHeading(sub.groupValues[1])) {
            out.removeAt(out.lastIndex)
            if (pendingKind.isEmpty()) pendingKind = "heading"
            continue
        }
        break
    }

    val completedText = out.joinToString("\n").trim()
    val hasPending = pendingKind.isNotEmpty() || completedText.length < source.trim().length
    return MathStepsStreamExtract(completedText, pendingKind, hasPending)
}

/** True while a streaming answer is still building its first `## ステップ` heading and should show the waiting card. */
fun shouldHoldMathStepsWaiting(rawText: String, expected: Boolean): Boolean {
    val trimmed = rawText.trim()
    if (trimmed.isEmpty()) return expected
    val lines = trimmed.count { it == '\n' } + 1
    val looksLikeStepStart = STREAM_STEP_START_RE.containsMatchIn(trimmed)
    return (expected && trimmed.length < 240 && lines <= 3) ||
        (looksLikeStepStart && trimmed.length < 120 && lines <= 2)
}

/** Extracts the first completed step body from a streaming `/api/math_steps/simplify` response. */
fun extractMathStepsSimplifyPreview(rawText: String): MathStepsSimplifyPreview {
    val extracted = extractCompletedMathStepsStream(rawText)
    if (extracted.completedText.isEmpty()) {
        return MathStepsSimplifyPreview("", "", 0, extracted.pendingKind)
    }
    val parsed = parseMathSteps(extracted.completedText)
    if (parsed.isNotEmpty()) {
        // Once step 2 starts streaming, step 1 is complete; don't show step 2's pending badge under step 1.
        val step1Pending = if (parsed.size >= 2) "" else extracted.pendingKind
        return MathStepsSimplifyPreview(
            body = parsed[0].body,
            title = parsed[0].title,
            partCount = parsed.size,
            pendingKind = step1Pending,
        )
    }
    val stripped = STREAM_STEP_LEADING_HEADING_RE.replaceFirst(extracted.completedText, "").trim()
    if (stripped.isEmpty() || STREAM_STEP_WORD_RE.containsMatchIn(stripped)) {
        return MathStepsSimplifyPreview("", "", 0, extracted.pendingKind)
    }
    return MathStepsSimplifyPreview(
        body = stripped,
        title = "",
        partCount = 1,
        pendingKind = extracted.pendingKind,
    )
}
