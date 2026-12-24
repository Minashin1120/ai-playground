package com.minashin1120.aiplayground.ui

import java.math.BigInteger
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round

// Declarative vertical calculation / math layout SVG renderer (mirrors Web `static/js/math_calc.js`).
// Converts `mathcalc` fenced blocks (polydiv, longdiv, add/sub/mul, synthetic, ladder, tasuki) into
// crisp vector SVG rendered natively through SvgRenderBox and zoomable via SvgViewerDialog.

internal object MathCalcRenderer {
    private const val MAX_INPUT_CHARS = 16_000
    private const val FONT_FAMILY = "'Noto Sans JP', sans-serif"
    internal const val COLOR_INK = "#1e293b"
    internal const val COLOR_ACCENT = "#0369a1"
    internal const val COLOR_RESULT = "#047857"
    internal const val COLOR_ERROR = "#b91c1c"
    internal const val COLOR_MUTED = "#64748b"
    private const val COLOR_BG = "#ffffff"
    internal const val COLOR_RESULT_BG = "#ecfdf5"
    internal const val COLOR_RESULT_BORDER = "#6ee7b7"

    private val SUP_MAP = mapOf(
        '⁰' to '0', '¹' to '1', '²' to '2', '³' to '3', '⁴' to '4',
        '⁵' to '5', '⁶' to '6', '⁷' to '7', '⁸' to '8', '⁹' to '9',
        '⁻' to '-', '⁺' to '+', 'ⁿ' to 'n',
    )
    private val SUP_RUN_RE = Regex("[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺ⁿ]+")
    private val KV_RE = Regex("^([A-Za-z_][A-Za-z0-9_-]*)\\s*[:：]\\s*(.*)$")
    private val LIST_LINE_RE = Regex("^[-=]\\s+")
    private val SUB_REM_RE = Regex("^(?:sub|rem)\\s*:", RegexOption.IGNORE_CASE)
    private val FRAC_RE = Regex("^([+-]?\\s*\\d+)\\s*/\\s*([+-]?\\s*\\d+)$")
    internal val DEC_RE = Regex("^([+-]?)\\s*(\\d+)(?:\\.(\\d+))?$")
    private val NON_NEG_DEC_RE = Regex("^(\\d+)(?:\\.(\\d+))?$")
    internal val LINEAR_TOK_RE = Regex("^([+-]?\\s*(?:\\d+(?:/\\d+)?|\\d+(?:\\.\\d+)?)?)([A-Za-z]+)$")
    internal val DIGITS_ONLY_RE = Regex("^\\d+$")
    private val IDENT_LETTER_RE = Regex("[A-Za-z]")
    private val SIGN_MID_RE = Regex("(^|\\s)-(\\s|$)")
    private val SIGN_LEAD_RE = Regex("^-([0-9A-Za-z(])")

    internal data class Rat(val n: BigInteger, val d: BigInteger)
    internal data class Spec(val fields: Map<String, String>, val lists: Map<String, List<String>>)
    private data class ExprToken(val sup: Boolean, val text: String)
    private data class PolyRow(val kind: String, val cells: List<String>)
    private data class LongDivStep(val subStr: String, val subEnd: Int, val remStr: String, val remEnd: Int)

    fun isMathCalcFence(language: String): Boolean {
        val lower = language.trim().lowercase()
        return lower == "mathcalc" || lower == "math_calc" || lower == "math-calc"
    }

    fun renderSvg(raw: String): String? = runCatching {
        val spec = parseSpec(raw) ?: return null
        val type = spec.fields["type"].orEmpty().trim().lowercase()
        when (type) {
            "polydiv", "poly_div", "polynomial_division" -> renderPolyDiv(spec)
            "longdiv", "long_div", "div", "numdiv" -> renderLongDiv(spec)
            "add", "addition" -> MathCalcLayouts.renderAddSub(spec, isSub = false)
            "sub", "subtraction" -> MathCalcLayouts.renderAddSub(spec, isSub = true)
            "mul", "multiply", "multiplication" -> MathCalcLayouts.renderMul(spec)
            "arith" -> when (spec.fields["op"].orEmpty().trim()) {
                "-", "\u2212" -> MathCalcLayouts.renderAddSub(spec, isSub = true)
                "*", "x", "×", "\u00D7" -> MathCalcLayouts.renderMul(spec)
                "/", "÷", "\u00F7" -> renderLongDiv(spec)
                else -> MathCalcLayouts.renderAddSub(spec, isSub = false)
            }
            "synthetic", "kumitate", "synthetic_division" -> MathCalcLayouts.renderSynthetic(spec)
            "ladder", "sudare", "factor", "gcd", "lcm" -> MathCalcLayouts.renderLadder(
                spec,
                fallbackMode = when (type) { "lcm" -> "lcm"; "factor" -> "factor"; else -> "gcd" },
            )
            "tasuki", "cross", "tasukigake" -> MathCalcLayouts.renderTasuki(spec)
            else -> null
        }
    }.getOrNull()

    fun toPlainText(raw: String): String {
        val spec = parseSpec(raw) ?: return "［筆算］"
        val f = spec.fields
        return when (f["type"].orEmpty().trim().lowercase()) {
            "polydiv", "poly_div", "longdiv", "div", "numdiv" ->
                "［筆算: ${f["dividend"].orEmpty()} ÷ ${f["divisor"] ?: f["div"].orEmpty()}］"
            "add" -> "［筆算: ${getOperands(spec).joinToString(" + ")}］"
            "sub" -> "［筆算: ${getOperands(spec).joinToString(" − ")}］"
            "mul" -> "［筆算: ${getOperands(spec).joinToString(" × ")}］"
            "synthetic", "kumitate" -> "［組立除法: 係数(${f["coeffs"].orEmpty()}), 値=${f["root"].orEmpty()}］"
            "ladder", "sudare", "gcd", "lcm", "factor" ->
                "［すだれ算: ${f["numbers"] ?: spec.lists["steps"]?.firstOrNull().orEmpty()}］"
            "tasuki", "cross", "tasukigake" -> "［たすき掛け: (${f["left"].orEmpty()}) × (${f["right"].orEmpty()})］"
            else -> "［筆算］"
        }
    }

    internal fun escapeXml(str: String): String = buildString(str.length) {
        for (ch in str) {
            when (ch) {
                '&' -> append("&amp;")
                '<' -> append("&lt;")
                '>' -> append("&gt;")
                '"' -> append("&quot;")
                '\'' -> append("&#39;")
                else -> append(ch)
            }
        }
    }

    internal fun normalizeUnicodeMath(str: String): String {
        val basic = str
            .replace('\u2212', '-').replace('\u2013', '-').replace('\u2014', '-').replace('\uFF0D', '-')
            .replace('\uFF0B', '+').replace('\uFF0C', ',').replace('\u3001', ',')
            .replace('\uFF1A', ':').replace('\u00D7', '*').replace('\u2715', '*').replace('\uFF0A', '*')
            .replace('\u00F7', '/').replace('\u3000', ' ')
        return SUP_RUN_RE.replace(basic) { m ->
            val converted = m.value.map { SUP_MAP[it] ?: it }.joinToString("")
            if (converted.length > 1) "^{$converted}" else "^$converted"
        }
    }

    internal fun displaySign(str: String): String {
        var s = SIGN_MID_RE.replace(str, "$1\u2212$2")
        s = SIGN_LEAD_RE.replace(s, "\u2212$1")
        return s.replace('*', '\u00D7')
    }

    internal fun r1(v: Double): String {
        val rounded = round(v * 10.0) / 10.0
        return if (rounded == rounded.toLong().toDouble()) rounded.toLong().toString() else rounded.toString()
    }

    // Rational arithmetic
    private fun rat(n: BigInteger, d: BigInteger = BigInteger.ONE): Rat? {
        if (d == BigInteger.ZERO) return null
        var num = n
        var den = d
        if (den < BigInteger.ZERO) { num = num.negate(); den = den.negate() }
        if (num == BigInteger.ZERO) return Rat(BigInteger.ZERO, BigInteger.ONE)
        val g = num.abs().gcd(den)
        return Rat(num.divide(g), den.divide(g))
    }

    internal fun ratAdd(a: Rat, b: Rat): Rat = rat(a.n * b.d + b.n * a.d, a.d * b.d)!!
    private fun ratSub(a: Rat, b: Rat): Rat = rat(a.n * b.d - b.n * a.d, a.d * b.d)!!
    internal fun ratMul(a: Rat, b: Rat): Rat = rat(a.n * b.n, a.d * b.d)!!
    private fun ratDiv(a: Rat, b: Rat): Rat? = if (b.n == BigInteger.ZERO) null else rat(a.n * b.d, a.d * b.n)
    internal fun ratIsZero(a: Rat): Boolean = a.n == BigInteger.ZERO
    internal fun ratAbs(a: Rat): Rat = if (a.n < BigInteger.ZERO) Rat(a.n.negate(), a.d) else a

    internal fun parseRat(raw: String): Rat? {
        var s = normalizeUnicodeMath(raw).trim()
        if (s.startsWith("(") && s.endsWith(")") && s.length >= 2) s = s.substring(1, s.length - 1).trim()
        if (s.isEmpty()) return null
        FRAC_RE.matchEntire(s)?.let { m ->
            val n = m.groupValues[1].replace(Regex("\\s+"), "").toBigIntegerOrNull() ?: return null
            val d = m.groupValues[2].replace(Regex("\\s+"), "").toBigIntegerOrNull() ?: return null
            return rat(n, d)
        }
        DEC_RE.matchEntire(s)?.let { m ->
            val sign = if (m.groupValues[1] == "-") -1 else 1
            val intP = m.groupValues[2]
            val fracP = m.groupValues[3]
            val rawNum = (intP + fracP).toBigIntegerOrNull() ?: return null
            val num = if (sign < 0) rawNum.negate() else rawNum
            val den = BigInteger.TEN.pow(fracP.length)
            return rat(num, den)
        }
        return null
    }

    internal fun formatRat(r: Rat): String {
        val neg = r.n < BigInteger.ZERO
        val a = r.n.abs()
        val body = if (r.d == BigInteger.ONE) a.toString() else "$a/${r.d}"
        return if (neg) "\u2212$body" else body
    }

    // Math expression tokenizer & SVG renderer
    private fun tokenizeExpr(expr: String): List<ExprToken> {
        val s = displaySign(normalizeUnicodeMath(expr).trim())
        val tokens = mutableListOf<ExprToken>()
        var i = 0
        while (i < s.length) {
            if (s[i] == '^') {
                i++
                if (i < s.length && s[i] == '{') {
                    val end = s.indexOf('}', i + 1)
                    if (end > i) {
                        tokens += ExprToken(true, displaySign(s.substring(i + 1, end)))
                        i = end + 1
                        continue
                    }
                }
                var j = i
                if (j < s.length && (s[j] == '-' || s[j] == '+' || s[j] == '\u2212')) j++
                while (j < s.length && (s[j].isLetterOrDigit())) j++
                if (j > i) {
                    tokens += ExprToken(true, displaySign(s.substring(i, j)))
                    i = j
                    continue
                }
            }
            var j = i + 1
            while (j < s.length && s[j] != '^') j++
            tokens += ExprToken(false, s.substring(i, j))
            i = j
        }
        return tokens
    }

    private fun charAdvance(ch: Char, fontSize: Double): Double = when {
        ch == ' ' || ch == '.' || ch == ',' || ch == ':' || ch == ';' -> fontSize * 0.30
        ch == 'i' || ch == 'l' || ch == 'I' || ch == '1' || ch == '|' -> fontSize * 0.48
        ch == '(' || ch == ')' || ch == '[' || ch == ']' -> fontSize * 0.38
        ch == '+' || ch == '-' || ch == '\u2212' || ch == '=' || ch == '\u00D7' -> fontSize * 0.62
        ch == '/' -> fontSize * 0.45
        ch in '0'..'9' -> fontSize * 0.59
        ch in 'A'..'Z' -> fontSize * 0.68
        ch in 'a'..'z' -> fontSize * 0.56
        ch.code > 0x2E00 -> fontSize * 1.0
        else -> fontSize * 0.62
    }

    private fun measureText(str: String, fontSize: Double): Double = str.sumOf { charAdvance(it, fontSize) }

    internal fun measureExpr(expr: String, fontSize: Double): Double {
        val supSize = fontSize * 0.66
        var w = 0.0
        for (tok in tokenizeExpr(expr)) {
            w += measureText(tok.text, if (tok.sup) supSize else fontSize)
            if (tok.sup) w += fontSize * 0.04
        }
        return w
    }

    internal fun renderExprSvg(
        expr: String,
        x: Double,
        y: Double,
        fontSize: Double = 18.0,
        fill: String = COLOR_INK,
        bold: Boolean = false,
        anchor: String = "end",
    ): String {
        val tokens = tokenizeExpr(expr)
        if (tokens.isEmpty()) return ""
        val weight = if (bold) " font-weight=\"700\"" else ""
        if (tokens.size == 1 && !tokens[0].sup) {
            return "<text x=\"${r1(x)}\" y=\"${r1(y)}\" font-size=\"${r1(fontSize)}\" fill=\"$fill\" text-anchor=\"$anchor\"$weight>${escapeXml(tokens[0].text)}</text>"
        }
        val supSize = fontSize * 0.66
        val supY = y - fontSize * 0.38
        val totalW = measureExpr(expr, fontSize)
        var curX = when (anchor) {
            "end" -> x - totalW
            "middle" -> x - totalW / 2.0
            else -> x
        }
        return buildString {
            for (tok in tokens) {
                val sz = if (tok.sup) supSize else fontSize
                val ty = if (tok.sup) supY else y
                append("<text x=\"${r1(curX)}\" y=\"${r1(ty)}\" font-size=\"${r1(sz)}\" fill=\"$fill\" text-anchor=\"start\"$weight>${escapeXml(tok.text)}</text>")
                curX += measureText(tok.text, sz) + if (tok.sup) fontSize * 0.04 else 0.0
            }
        }
    }

    internal fun wrapSvg(width: Double, height: Double, ariaLabel: String, body: String): String {
        val w = max(80, ceil(width).toInt())
        val h = max(50, ceil(height).toInt())
        return "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 $w $h\" width=\"$w\" height=\"$h\" role=\"img\" aria-label=\"${escapeXml(ariaLabel)}\">" +
            "<rect width=\"$w\" height=\"$h\" rx=\"10\" fill=\"$COLOR_BG\"/>" +
            "<g font-family=\"${escapeXml(FONT_FAMILY)}\">$body</g></svg>"
    }

    private fun parseSpec(raw: String): Spec? {
        val text = raw.replace("\r\n", "\n").replace('\r', '\n')
        if (text.isBlank() || text.length > MAX_INPUT_CHARS) return null
        val fields = LinkedHashMap<String, String>()
        val lists = LinkedHashMap<String, MutableList<String>>()
        var currentListKey: String? = null

        for (rawLine in text.split('\n')) {
            val trimmed = rawLine.trim()
            if (trimmed.isEmpty() || trimmed.startsWith("#")) continue
            val isIndented = rawLine.isNotEmpty() && (rawLine[0] == ' ' || rawLine[0] == '\t')
            if (currentListKey != null && (isIndented || LIST_LINE_RE.containsMatchIn(trimmed) || SUB_REM_RE.containsMatchIn(trimmed) || trimmed.contains('|'))) {
                lists.getOrPut(currentListKey) { mutableListOf() }.add(trimmed)
                continue
            }
            val kv = KV_RE.matchEntire(trimmed)
            if (kv != null) {
                val key = kv.groupValues[1].lowercase().replace('-', '_')
                val value = kv.groupValues[2].trim()
                if (value.isEmpty()) {
                    currentListKey = key
                    lists.getOrPut(key) { mutableListOf() }
                } else {
                    currentListKey = null
                    fields[key] = value
                }
            } else if (currentListKey != null) {
                lists.getOrPut(currentListKey) { mutableListOf() }.add(trimmed)
            }
        }
        return Spec(fields, lists)
    }

    internal fun splitCsv(str: String): List<String> = normalizeUnicodeMath(str).split(',').map { it.trim() }

    internal fun parseOptionalInt(valStr: String?): Int? = valStr?.trim()?.toIntOrNull()

    internal fun getOperands(spec: Spec): List<String> {
        val f = spec.fields
        (f["operands"] ?: f["numbers"])?.let { return splitCsv(it).filter { s -> s.isNotEmpty() } }
        if (f.containsKey("a") && f.containsKey("b")) return listOf(f["a"]!!.trim(), f["b"]!!.trim())
        spec.lists["operands"]?.takeIf { it.isNotEmpty() }?.let { list ->
            return list.map { it.removePrefix("- ").trim() }.filter { it.isNotEmpty() }
        }
        return emptyList()
    }

    // -------------------------------------------------------------------------
    // 1. Polynomial Long Division (polydiv)
    // -------------------------------------------------------------------------
    private fun parsePolyTerm(rawTerm: String, varName: String): Pair<Int, Rat>? {
        var s = normalizeUnicodeMath(rawTerm).trim()
        if (s.isEmpty()) return null
        var sign = BigInteger.ONE
        if (s.startsWith("+")) s = s.substring(1).trim()
        else if (s.startsWith("-")) { sign = BigInteger.ONE.negate(); s = s.substring(1).trim() }
        if (s.isEmpty()) return null

        val re = Regex("^(.*?)${Regex.escape(varName)}(?:\\s*\\^\\s*(?:\\{?(\\d+)\\}?))?$")
        re.matchEntire(s)?.let { m ->
            val coeffPart = m.groupValues[1].replace(Regex("\\s*\\*?\\s*$"), "").trim()
            val deg = m.groupValues[2].takeIf { it.isNotEmpty() }?.toIntOrNull() ?: 1
            val c = if (coeffPart.isEmpty()) Rat(BigInteger.ONE, BigInteger.ONE) else (parseRat(coeffPart) ?: return null)
            return deg to (rat(c.n * sign, c.d) ?: return null)
        }
        val c = parseRat(s) ?: return null
        return 0 to (rat(c.n * sign, c.d) ?: return null)
    }

    private fun parsePolynomial(expr: String, varName: String): MutableMap<Int, Rat>? {
        val s = normalizeUnicodeMath(expr).trim()
        if (s.isEmpty()) return null
        val terms = mutableListOf<String>()
        var depth = 0
        var start = 0
        for (i in s.indices) {
            when (val ch = s[i]) {
                '(', '{' -> depth++
                ')', '}' -> depth = max(0, depth - 1)
                '+', '-' -> if (depth == 0 && i > start) {
                    val prev = s.substring(start, i).trim()
                    if (prev.isNotEmpty() && !prev.endsWith("^") && !prev.endsWith("/")) {
                        terms += prev
                        start = i
                    }
                }
            }
        }
        val last = s.substring(start).trim()
        if (last.isNotEmpty()) terms += last
        if (terms.isEmpty()) return null

        val map = LinkedHashMap<Int, Rat>()
        for (t in terms) {
            val (deg, coeff) = parsePolyTerm(t, varName) ?: return null
            val prev = map[deg] ?: Rat(BigInteger.ZERO, BigInteger.ONE)
            map[deg] = ratAdd(prev, coeff)
        }
        map.entries.removeAll { ratIsZero(it.value) }
        return map
    }

    private fun formatPolyTermText(coeff: Rat, deg: Int, varName: String, isLeading: Boolean): String {
        if (ratIsZero(coeff)) return ""
        val neg = coeff.n < BigInteger.ZERO
        val a = ratAbs(coeff)
        val isOne = a.n == BigInteger.ONE && a.d == BigInteger.ONE
        val mag = if (deg == 0) {
            formatRat(a)
        } else {
            val cStr = if (isOne) "" else if (a.d == BigInteger.ONE) a.n.toString() else "(${a.n}/${a.d})"
            if (deg == 1) "$cStr$varName" else "$cStr$varName^$deg"
        }
        return if (isLeading) (if (neg) "\u2212$mag" else mag) else (if (neg) "\u2212 $mag" else "+ $mag")
    }

    private fun formatPolyInline(map: Map<Int, Rat>, varName: String): String {
        val degs = map.keys.sortedDescending()
        if (degs.isEmpty()) return "0"
        return degs.mapIndexed { idx, d -> formatPolyTermText(map[d]!!, d, varName, idx == 0) }.joinToString(" ")
    }

    private fun renderPolyDiv(spec: Spec): String? {
        val f = spec.fields
        val divisorRaw = f["divisor"] ?: f["div"] ?: return null
        val dividendRaw = f["dividend"] ?: return null
        val explicitList = spec.lists["steps"] ?: spec.lists["rows"] ?: emptyList()
        val hasExplicit = explicitList.isNotEmpty() || dividendRaw.contains('|')
        val stage = parseOptionalInt(f["stage"] ?: f["max_steps"])
        var isPartial = f["partial"].equals("true", ignoreCase = true)

        var divisorLabel = displaySign(normalizeUnicodeMath(divisorRaw).trim())
        val colCount: Int
        val dividendCells: List<String>
        val quotientCells: List<String>
        val rows = mutableListOf<PolyRow>()

        if (!hasExplicit) {
            val varName = (f["var"] ?: f["variable"]).orEmpty().trim().ifEmpty {
                IDENT_LETTER_RE.find(normalizeUnicodeMath("$dividendRaw $divisorRaw"))?.value ?: "x"
            }
            val divMap = parsePolynomial(divisorRaw, varName) ?: return null
            val numMap = parsePolynomial(dividendRaw, varName) ?: return null
            val divDeg = divMap.keys.maxOrNull() ?: return null
            val maxDeg = max(numMap.keys.maxOrNull() ?: 0, 0)
            colCount = maxDeg + 1
            fun colOf(d: Int) = maxDeg - d

            divisorLabel = formatPolyInline(divMap, varName)
            val divCells = MutableList(colCount) { "" }
            var firstNum = true
            for (d in maxDeg downTo 0) {
                val c = numMap[d]
                if (c != null && !ratIsZero(c)) {
                    divCells[colOf(d)] = formatPolyTermText(c, d, varName, firstNum)
                    firstNum = false
                }
            }
            if (firstNum) divCells[colCount - 1] = "0"
            dividendCells = divCells

            val rem = LinkedHashMap(numMap)
            val qMap = LinkedHashMap<Int, Rat>()
            val divLead = divMap[divDeg] ?: return null
            val maxStages = if (stage != null && stage > 0) stage else 999
            var stageDone = 0

            for (d in maxDeg downTo divDeg) {
                val lead = rem[d] ?: continue
                if (ratIsZero(lead)) continue
                if (stageDone >= maxStages) { isPartial = true; break }
                val qDeg = d - divDeg
                val qCoeff = ratDiv(lead, divLead) ?: return null
                qMap[qDeg] = qCoeff

                val subMap = LinkedHashMap<Int, Rat>()
                for ((dd, dc) in divMap) {
                    val prod = ratMul(qCoeff, dc)
                    if (!ratIsZero(prod)) subMap[qDeg + dd] = prod
                }
                for ((sd, sc) in subMap) {
                    val prev = rem[sd] ?: Rat(BigInteger.ZERO, BigInteger.ONE)
                    val next = ratSub(prev, sc)
                    if (ratIsZero(next)) rem.remove(sd) else rem[sd] = next
                }

                val subCells = MutableList(colCount) { "" }
                subMap.keys.sortedDescending().forEachIndexed { idx, sd ->
                    subCells[colOf(sd)] = formatPolyTermText(subMap[sd]!!, sd, varName, idx == 0)
                }
                rows += PolyRow("sub", subCells)
                stageDone++

                val remHigh = rem.keys.maxOrNull() ?: -1
                val hasMoreDiv = remHigh >= divDeg && stageDone < maxStages
                val remCells = MutableList(colCount) { "" }
                if (remHigh < 0) {
                    remCells[min(colCount - 1, colOf(max(0, qDeg)))] = "0"
                } else if (hasMoreDiv) {
                    val bringDownTo = max(0, remHigh - divDeg)
                    var leadRem = true
                    for (rd in remHigh downTo bringDownTo) {
                        val rc = rem[rd]
                        if (rc != null && !ratIsZero(rc)) {
                            remCells[colOf(rd)] = formatPolyTermText(rc, rd, varName, leadRem)
                            leadRem = false
                        }
                    }
                } else {
                    if (remHigh >= divDeg) isPartial = true
                    var leadRem = true
                    for (rd in remHigh downTo 0) {
                        val rc = rem[rd]
                        if (rc != null && !ratIsZero(rc)) {
                            remCells[colOf(rd)] = formatPolyTermText(rc, rd, varName, leadRem)
                            leadRem = false
                        }
                    }
                }
                rows += PolyRow("rem", remCells)
            }

            val qCells = MutableList(colCount) { "" }
            val qDegs = qMap.keys.sortedDescending()
            if (qDegs.isEmpty()) qCells[colCount - 1] = "0"
            else qDegs.forEachIndexed { idx, qd -> qCells[colOf(qd)] = formatPolyTermText(qMap[qd]!!, qd, varName, idx == 0) }
            quotientCells = qCells
        } else {
            fun parseCells(s: String) = normalizeUnicodeMath(s).split('|').map { it.trim() }
            val rawDiv = parseCells(dividendRaw)
            val rawQ = f["quotient"]?.let(::parseCells) ?: emptyList()
            val rawRows = explicitList.map { line ->
                val (kind, body) = when {
                    line.startsWith("sub:", ignoreCase = true) -> "sub" to line.substringAfter(':').trim()
                    line.startsWith("rem:", ignoreCase = true) -> "rem" to line.substringAfter(':').trim()
                    line.startsWith("- ") -> "sub" to line.removePrefix("- ").trim()
                    line.startsWith("= ") -> "rem" to line.removePrefix("= ").trim()
                    else -> "rem" to line
                }
                PolyRow(kind, parseCells(body))
            }
            colCount = maxOf(rawDiv.size, rawQ.size, rawRows.maxOfOrNull { it.cells.size } ?: 0)
            fun pad(list: List<String>) = List(colCount) { i -> list.getOrElse(i) { "" } }
            dividendCells = pad(rawDiv)
            quotientCells = pad(rawQ)
            rawRows.forEach { rows += PolyRow(it.kind, pad(it.cells)) }
        }

        if (colCount <= 0) return null
        val fontSize = 18.0
        val padX = 18.0
        val padY = 14.0
        val colGap = 14.0
        val rowH = 30.0
        val barGap = 8.0

        val divW = max(42.0, measureExpr(divisorLabel, fontSize) + 12.0)
        val colWidths = DoubleArray(colCount) { 36.0 }
        fun consider(cells: List<String>) {
            for (c in 0 until colCount) {
                if (cells[c].isNotEmpty()) colWidths[c] = max(colWidths[c], measureExpr(cells[c], fontSize) + colGap)
            }
        }
        consider(dividendCells); consider(quotientCells); rows.forEach { consider(it.cells) }

        val bracketX = padX + divW + 10.0
        val colLeftX = DoubleArray(colCount)
        val colRightX = DoubleArray(colCount)
        var curX = bracketX + 14.0
        for (c in 0 until colCount) {
            colLeftX[c] = curX
            curX += colWidths[c]
            colRightX[c] = curX - 4.0
        }
        val totalW = curX + padX
        val topLineY = padY + rowH + 6.0
        val qY = topLineY - 10.0
        val divY = topLineY + 24.0

        val sb = StringBuilder()
        for (c in 0 until colCount) {
            if (quotientCells[c].isNotEmpty()) {
                sb.append(renderExprSvg(quotientCells[c], colRightX[c], qY, fontSize, COLOR_ACCENT, bold = true))
            }
        }
        val curveBotY = topLineY + 34.0
        sb.append("<path d=\"M ${r1(bracketX)} ${r1(topLineY)} Q ${r1(bracketX + 10)} ${r1((topLineY + curveBotY) / 2.0)} ${r1(bracketX)} ${r1(curveBotY)} M ${r1(bracketX)} ${r1(topLineY)} L ${r1(curX + 4)} ${r1(topLineY)}\" fill=\"none\" stroke=\"$COLOR_INK\" stroke-width=\"2\" stroke-linecap=\"round\"/>")
        sb.append(renderExprSvg(divisorLabel, bracketX - 8.0, divY, fontSize, COLOR_INK))
        for (c in 0 until colCount) {
            if (dividendCells[c].isNotEmpty()) sb.append(renderExprSvg(dividendCells[c], colRightX[c], divY, fontSize, COLOR_INK))
        }

        var y = divY
        rows.forEachIndexed { idx, row ->
            y += rowH
            val isFinalRem = !isPartial && row.kind == "rem" && idx == rows.lastIndex
            val fill = if (isFinalRem) COLOR_RESULT else COLOR_INK
            var firstCol = -1
            var lastCol = -1
            for (c in 0 until colCount) {
                if (row.cells[c].isNotEmpty()) {
                    if (firstCol < 0) firstCol = c
                    lastCol = c
                    sb.append(renderExprSvg(row.cells[c], colRightX[c], y, fontSize, fill, bold = isFinalRem))
                }
            }
            if (row.kind == "sub" && firstCol >= 0) {
                val lineY = y + barGap
                sb.append("<line x1=\"${r1(colLeftX[firstCol] - 4)}\" y1=\"${r1(lineY)}\" x2=\"${r1(colRightX[lastCol] + 6)}\" y2=\"${r1(lineY)}\" stroke=\"$COLOR_INK\" stroke-width=\"1.5\"/>")
                y += 6.0
            }
        }
        return wrapSvg(totalW, y + padY + 6.0, "整式の割り算の筆算", sb.toString())
    }

    // -------------------------------------------------------------------------
    // 2. Numeric Long Division (longdiv)
    // -------------------------------------------------------------------------
    private fun renderLongDiv(spec: Spec): String? {
        val f = spec.fields
        val dMatch = NON_NEG_DEC_RE.matchEntire(normalizeUnicodeMath((f["divisor"] ?: f["div"]).orEmpty()).trim()) ?: return null
        val nMatch = NON_NEG_DEC_RE.matchEntire(normalizeUnicodeMath(f["dividend"].orEmpty()).trim()) ?: return null
        val dInt = dMatch.groupValues[1]; val dFrac = dMatch.groupValues[2]
        val nInt = nMatch.groupValues[1]; val nFrac = nMatch.groupValues[2]

        val maxDec = (parseOptionalInt(f["decimals"]) ?: 0).coerceIn(0, 8)
        val stage = parseOptionalInt(f["stage"] ?: f["max_steps"])
        var isPartial = f["partial"].equals("true", ignoreCase = true)

        val shift = dFrac.length
        val divisorBig = (dInt + dFrac).toBigIntegerOrNull() ?: return null
        if (divisorBig == BigInteger.ZERO) return null
        val divisorDisp = divisorBig.toString()

        var combined = nInt + nFrac
        var decIndex = nInt.length + shift
        while (combined.length < decIndex) combined += "0"
        while (decIndex > 1 && combined.startsWith("0")) { combined = combined.substring(1); decIndex-- }
        val extraFrac = max(0, maxDec - (combined.length - decIndex))
        if (extraFrac > 0) combined += "0".repeat(extraFrac)

        val totalDigits = combined.length
        val hasDecimal = decIndex < totalDigits
        val quotientSlots = MutableList(totalDigits) { "" }
        val steps = mutableListOf<LongDivStep>()
        val maxStages = if (stage != null && stage > 0) stage else 999

        var cur = BigInteger.ZERO
        var started = false
        var stageDone = 0

        for (i in 0 until totalDigits) {
            cur = cur * BigInteger.TEN + BigInteger.valueOf((combined[i] - '0').toLong())
            val atOrPastOnes = i >= decIndex - 1
            if (!started && cur < divisorBig && !atOrPastOnes) continue
            val qd = cur / divisorBig
            if (qd == BigInteger.ZERO && !started && atOrPastOnes) {
                quotientSlots[i] = "0"; started = true; continue
            }
            if (qd == BigInteger.ZERO && started) {
                quotientSlots[i] = "0"; continue
            }
            if (stageDone >= maxStages) { isPartial = true; break }
            started = true
            quotientSlots[i] = qd.toString()
            val prod = qd * divisorBig
            val rem = cur - prod

            var remStr = rem.toString()
            var remEnd = i
            val nextIdx = i + 1
            var tempRem = rem
            if (nextIdx < totalDigits && stageDone + 1 < maxStages) {
                var brought = if (rem == BigInteger.ZERO) "" else rem.toString()
                var j = nextIdx
                while (j < totalDigits) {
                    val ch = combined[j]
                    tempRem = tempRem * BigInteger.TEN + BigInteger.valueOf((ch - '0').toLong())
                    brought += ch
                    remEnd = j
                    if (tempRem >= divisorBig) break
                    j++
                }
                val stripped = brought.trimStart('0')
                if (stripped.isEmpty()) { remStr = "0"; remEnd = i } else { remStr = stripped }
            } else if (nextIdx < totalDigits) {
                isPartial = true
                val ch = combined[nextIdx]
                remStr = if (rem == BigInteger.ZERO) ch.toString() else "$rem$ch"
                remEnd = nextIdx
            }

            steps += LongDivStep(prod.toString(), i, remStr, remEnd)
            cur = rem
            stageDone++
        }

        if (steps.isEmpty()) {
            quotientSlots[decIndex - 1] = "0"
            steps += LongDivStep("0", decIndex - 1, cur.toString(), totalDigits - 1)
        }

        val fontSize = 19.0
        val cellW = 20.0
        val padX = 20.0
        val padY = 14.0
        val rowH = 29.0
        val divW = max(30.0, divisorDisp.length * cellW * 0.78 + 10.0)
        val bracketX = padX + divW + 10.0
        val gridStartX = bracketX + 14.0
        fun colCenterX(idx: Int) = gridStartX + idx * cellW + cellW * 0.55
        val totalW = gridStartX + totalDigits * cellW + padX
        val topLineY = padY + rowH + 6.0
        val qY = topLineY - 10.0
        val divY = topLineY + 24.0

        val sb = StringBuilder()
        for (i in 0 until totalDigits) {
            if (quotientSlots[i].isNotEmpty()) {
                sb.append("<text x=\"${r1(colCenterX(i))}\" y=\"${r1(qY)}\" font-size=\"${r1(fontSize)}\" fill=\"$COLOR_ACCENT\" font-weight=\"700\" text-anchor=\"middle\">${quotientSlots[i]}</text>")
            }
        }
        if (hasDecimal) {
            val dotX = gridStartX + decIndex * cellW
            sb.append("<text x=\"${r1(dotX)}\" y=\"${r1(qY)}\" font-size=\"${r1(fontSize)}\" fill=\"$COLOR_ACCENT\" font-weight=\"700\" text-anchor=\"middle\">.</text>")
            sb.append("<text x=\"${r1(dotX)}\" y=\"${r1(divY)}\" font-size=\"${r1(fontSize)}\" fill=\"$COLOR_INK\" text-anchor=\"middle\">.</text>")
        }
        val curveBotY = topLineY + 33.0
        sb.append("<path d=\"M ${r1(bracketX)} ${r1(topLineY)} Q ${r1(bracketX + 9)} ${r1((topLineY + curveBotY) / 2.0)} ${r1(bracketX)} ${r1(curveBotY)} M ${r1(bracketX)} ${r1(topLineY)} L ${r1(gridStartX + totalDigits * cellW + 4)} ${r1(topLineY)}\" fill=\"none\" stroke=\"$COLOR_INK\" stroke-width=\"2\" stroke-linecap=\"round\"/>")
        sb.append("<text x=\"${r1(bracketX - 8)}\" y=\"${r1(divY)}\" font-size=\"${r1(fontSize)}\" fill=\"$COLOR_INK\" text-anchor=\"end\">${escapeXml(divisorDisp)}</text>")
        for (i in 0 until totalDigits) {
            sb.append("<text x=\"${r1(colCenterX(i))}\" y=\"${r1(divY)}\" font-size=\"${r1(fontSize)}\" fill=\"$COLOR_INK\" text-anchor=\"middle\">${combined[i]}</text>")
        }

        fun drawDigits(str: String, endIdx: Int, rowY: Double, fill: String, bold: Boolean): Int {
            val wAttr = if (bold) " font-weight=\"700\"" else ""
            val startIdx = endIdx - str.length + 1
            for (k in str.indices) {
                sb.append("<text x=\"${r1(colCenterX(startIdx + k))}\" y=\"${r1(rowY)}\" font-size=\"${r1(fontSize)}\" fill=\"$fill\" text-anchor=\"middle\"$wAttr>${escapeXml(str[k].toString())}</text>")
            }
            return startIdx
        }

        var y = divY
        steps.forEachIndexed { idx, st ->
            y += rowH
            val startIdx = drawDigits(st.subStr, st.subEnd, y, COLOR_INK, false)
            val lineY = y + 8.0
            val x1 = gridStartX + max(0, startIdx) * cellW - 2.0
            val x2 = gridStartX + (max(st.subEnd, st.remEnd) + 1) * cellW + 2.0
            sb.append("<line x1=\"${r1(x1)}\" y1=\"${r1(lineY)}\" x2=\"${r1(x2)}\" y2=\"${r1(lineY)}\" stroke=\"$COLOR_INK\" stroke-width=\"1.5\"/>")
            y += rowH + 5.0
            val isFinal = !isPartial && idx == steps.lastIndex
            drawDigits(st.remStr, st.remEnd, y, if (isFinal) COLOR_RESULT else COLOR_INK, isFinal)
        }

        var totalH = y + padY + 6.0
        if (shift > 0) {
            val noteY = y + 24.0
            val scale = "1" + "0".repeat(shift)
            sb.append("<text x=\"${r1(totalW / 2.0)}\" y=\"${r1(noteY)}\" font-size=\"12\" fill=\"$COLOR_MUTED\" text-anchor=\"middle\">${escapeXml("×$scale して整数で計算")}</text>")
            totalH = noteY + 12.0
        }
        return wrapSvg(totalW, totalH, "数の割り算の筆算", sb.toString())
    }

}
