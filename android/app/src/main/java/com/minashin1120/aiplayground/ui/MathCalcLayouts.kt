package com.minashin1120.aiplayground.ui

import java.math.BigInteger
import kotlin.math.max
import kotlin.math.min

// Arithmetic vertical layouts (add / sub / mul), synthetic division (組立除法),
// ladder division (すだれ算), and cross-factoring (たすき掛け) for `MathCalcRenderer`.

internal object MathCalcLayouts {
    private data class DecParts(val neg: Boolean, val intPart: String, val fracPart: String)
    private data class MulPartial(val str: String, val shift: Int)
    private data class LadderRow(val divisor: String, val values: List<String>)
    private data class LinearTok(val coeff: MathCalcRenderer.Rat, val suffix: String)

    // -------------------------------------------------------------------------
    // 3. Arithmetic Vertical Calculations (add / sub / mul)
    // -------------------------------------------------------------------------
    private fun parseExactDecimal(str: String): DecParts? {
        val m = MathCalcRenderer.DEC_RE.matchEntire(MathCalcRenderer.normalizeUnicodeMath(str).trim()) ?: return null
        return DecParts(m.groupValues[1] == "-", m.groupValues[2], m.groupValues[3])
    }

    private fun decToScaledBig(d: DecParts, maxFrac: Int): BigInteger {
        val v = (d.intPart + d.fracPart + "0".repeat(maxFrac - d.fracPart.length)).toBigInteger()
        return if (d.neg) v.negate() else v
    }

    private fun scaledBigToDecStr(v: BigInteger, fracLen: Int): String {
        val neg = v < BigInteger.ZERO
        var digits = v.abs().toString()
        if (fracLen == 0) return (if (neg) "-" else "") + digits
        while (digits.length <= fracLen) digits = "0$digits"
        return (if (neg) "-" else "") + digits.substring(0, digits.length - fracLen) + "." + digits.substring(digits.length - fracLen)
    }

    fun renderAddSub(spec: MathCalcRenderer.Spec, isSub: Boolean): String? {
        val ops = MathCalcRenderer.getOperands(spec)
        if (ops.size < 2) return null
        val parsed = ops.map { parseExactDecimal(it) ?: return null }
        val maxFrac = parsed.maxOf { it.fracPart.length }
        var acc = decToScaledBig(parsed[0], maxFrac)
        for (i in 1 until parsed.size) {
            val v = decToScaledBig(parsed[i], maxFrac)
            acc = if (isSub) acc - v else acc + v
        }
        val resultStr = spec.fields["result"]?.let { MathCalcRenderer.normalizeUnicodeMath(it).trim() } ?: scaledBigToDecStr(acc, maxFrac)
        val resDec = parseExactDecimal(resultStr)
        val allDecs = if (resDec != null) parsed + resDec else parsed
        val maxInt = max(1, allDecs.maxOf { it.intPart.length + if (it.neg) 1 else 0 })
        val totalCols = maxInt + maxFrac

        val fontSize = 20.0
        val cellW = 20.0
        val padX = 20.0
        val padY = 16.0
        val rowH = 30.0
        val opW = 28.0
        val gridStartX = padX + opW
        val dotX = gridStartX + maxInt * cellW
        val totalW = gridStartX + totalCols * cellW + padX

        var y = padY
        val sb = StringBuilder()
        val carryRaw = spec.fields["carry"]?.let(MathCalcRenderer::splitCsv) ?: emptyList()
        if (carryRaw.isNotEmpty()) {
            y += 14.0
            carryRaw.forEachIndexed { idx, c ->
                val col = totalCols - carryRaw.size + idx
                if (c.isNotEmpty() && col in 0 until totalCols) {
                    sb.append("<text x=\"${MathCalcRenderer.r1(gridStartX + col * cellW + cellW * 0.55)}\" y=\"${MathCalcRenderer.r1(y)}\" font-size=\"12\" fill=\"${MathCalcRenderer.COLOR_MUTED}\" text-anchor=\"middle\">${MathCalcRenderer.escapeXml(c)}</text>")
                }
            }
        }

        fun drawDecRow(dec: DecParts, rowY: Double, fill: String, bold: Boolean) {
            val wAttr = if (bold) " font-weight=\"700\"" else ""
            val intChars = (if (dec.neg) "\u2212" else "") + dec.intPart
            for (k in intChars.indices) {
                val col = maxInt - intChars.length + k
                sb.append("<text x=\"${MathCalcRenderer.r1(gridStartX + col * cellW + cellW * 0.55)}\" y=\"${MathCalcRenderer.r1(rowY)}\" font-size=\"${MathCalcRenderer.r1(fontSize)}\" fill=\"$fill\" text-anchor=\"middle\"$wAttr>${MathCalcRenderer.escapeXml(intChars[k].toString())}</text>")
            }
            if (dec.fracPart.isNotEmpty()) {
                sb.append("<text x=\"${MathCalcRenderer.r1(dotX)}\" y=\"${MathCalcRenderer.r1(rowY)}\" font-size=\"${MathCalcRenderer.r1(fontSize)}\" fill=\"$fill\" text-anchor=\"middle\"$wAttr>.</text>")
                for (k in dec.fracPart.indices) {
                    val col = maxInt + k
                    sb.append("<text x=\"${MathCalcRenderer.r1(gridStartX + col * cellW + cellW * 0.55)}\" y=\"${MathCalcRenderer.r1(rowY)}\" font-size=\"${MathCalcRenderer.r1(fontSize)}\" fill=\"$fill\" text-anchor=\"middle\"$wAttr>${MathCalcRenderer.escapeXml(dec.fracPart[k].toString())}</text>")
                }
            }
        }

        parsed.forEachIndexed { idx, p ->
            y += rowH
            if (idx == parsed.lastIndex) {
                val opSym = if (isSub) "\u2212" else "+"
                sb.append("<text x=\"${MathCalcRenderer.r1(padX + opW * 0.45)}\" y=\"${MathCalcRenderer.r1(y)}\" font-size=\"${MathCalcRenderer.r1(fontSize)}\" fill=\"${MathCalcRenderer.COLOR_ACCENT}\" font-weight=\"700\" text-anchor=\"middle\">$opSym</text>")
            }
            drawDecRow(p, y, MathCalcRenderer.COLOR_INK, false)
        }
        val lineY = y + 9.0
        sb.append("<line x1=\"${MathCalcRenderer.r1(padX)}\" y1=\"${MathCalcRenderer.r1(lineY)}\" x2=\"${MathCalcRenderer.r1(totalW - padX + 4)}\" y2=\"${MathCalcRenderer.r1(lineY)}\" stroke=\"${MathCalcRenderer.COLOR_INK}\" stroke-width=\"2\"/>")
        y += rowH + 6.0
        if (resDec != null) drawDecRow(resDec, y, MathCalcRenderer.COLOR_RESULT, true)
        else sb.append(MathCalcRenderer.renderExprSvg(resultStr, totalW - padX, y, fontSize, MathCalcRenderer.COLOR_RESULT, bold = true))

        return MathCalcRenderer.wrapSvg(totalW, y + padY + 6.0, if (isSub) "引き算の筆算" else "足し算の筆算", sb.toString())
    }

    fun renderMul(spec: MathCalcRenderer.Spec): String? {
        val ops = MathCalcRenderer.getOperands(spec)
        if (ops.size < 2) return null
        val a = parseExactDecimal(ops[0]) ?: return null
        val b = parseExactDecimal(ops[1]) ?: return null

        val aIntStr = a.intPart + a.fracPart
        val bIntStr = b.intPart + b.fracPart
        val aBig = aIntStr.toBigInteger()
        val bBig = bIntStr.toBigInteger()
        val resNeg = a.neg != b.neg && aBig != BigInteger.ZERO && bBig != BigInteger.ZERO
        val resBig = aBig * bBig
        val resFrac = a.fracPart.length + b.fracPart.length
        val resDec = parseExactDecimal(scaledBigToDecStr(if (resNeg) resBig.negate() else resBig, resFrac)) ?: return null

        val bDigits = bBig.toString()
        val partials = mutableListOf<MulPartial>()
        if (bDigits.length > 1) {
            for (i in bDigits.indices) {
                val d = BigInteger.valueOf((bDigits[bDigits.length - 1 - i] - '0').toLong())
                val prod = aBig * d
                if (prod == BigInteger.ZERO) continue
                partials += MulPartial(prod.toString(), i)
            }
            if (partials.isEmpty()) partials += MulPartial("0", 0)
        }

        val stage = MathCalcRenderer.parseOptionalInt(spec.fields["stage"] ?: spec.fields["max_steps"])
        val shownPartials = if (stage != null && stage > 0) partials.take(stage) else partials
        val isPartial = stage != null && stage > 0 && stage < partials.size

        val resLen = resDec.intPart.length + resDec.fracPart.length + if (resDec.neg) 1 else 0
        val aLen = aIntStr.length + if (a.neg) 1 else 0
        val bLen = bIntStr.length + if (b.neg) 1 else 0
        val maxPartialCols = shownPartials.maxOfOrNull { it.str.length + it.shift } ?: 0
        val totalCols = maxOf(resLen, aLen, bLen, maxPartialCols, 2)

        val fontSize = 20.0
        val cellW = 20.0
        val padX = 20.0
        val padY = 16.0
        val rowH = 30.0
        val opW = 28.0
        val gridStartX = padX + opW
        val totalW = gridStartX + totalCols * cellW + padX

        var y = padY
        val sb = StringBuilder()

        fun drawDigitsWithDot(dec: DecParts, rowY: Double, fill: String, bold: Boolean) {
            val wAttr = if (bold) " font-weight=\"700\"" else ""
            val chars = (if (dec.neg) "\u2212" else "") + dec.intPart + dec.fracPart
            val startCol = totalCols - chars.length
            for (k in chars.indices) {
                sb.append("<text x=\"${MathCalcRenderer.r1(gridStartX + (startCol + k) * cellW + cellW * 0.55)}\" y=\"${MathCalcRenderer.r1(rowY)}\" font-size=\"${MathCalcRenderer.r1(fontSize)}\" fill=\"$fill\" text-anchor=\"middle\"$wAttr>${MathCalcRenderer.escapeXml(chars[k].toString())}</text>")
            }
            if (dec.fracPart.isNotEmpty()) {
                val dotCol = totalCols - dec.fracPart.length
                sb.append("<text x=\"${MathCalcRenderer.r1(gridStartX + dotCol * cellW)}\" y=\"${MathCalcRenderer.r1(rowY)}\" font-size=\"${MathCalcRenderer.r1(fontSize)}\" fill=\"$fill\" text-anchor=\"middle\"$wAttr>.</text>")
            }
        }

        y += rowH; drawDigitsWithDot(a, y, MathCalcRenderer.COLOR_INK, false)
        y += rowH
        sb.append("<text x=\"${MathCalcRenderer.r1(padX + opW * 0.45)}\" y=\"${MathCalcRenderer.r1(y)}\" font-size=\"${MathCalcRenderer.r1(fontSize)}\" fill=\"${MathCalcRenderer.COLOR_ACCENT}\" font-weight=\"700\" text-anchor=\"middle\">\u00D7</text>")
        drawDigitsWithDot(b, y, MathCalcRenderer.COLOR_INK, false)

        val line1Y = y + 9.0
        sb.append("<line x1=\"${MathCalcRenderer.r1(padX)}\" y1=\"${MathCalcRenderer.r1(line1Y)}\" x2=\"${MathCalcRenderer.r1(totalW - padX + 4)}\" y2=\"${MathCalcRenderer.r1(line1Y)}\" stroke=\"${MathCalcRenderer.COLOR_INK}\" stroke-width=\"2\"/>")
        y += 6.0

        if (shownPartials.isNotEmpty()) {
            for (p in shownPartials) {
                y += rowH
                val endCol = totalCols - 1 - p.shift
                val startCol = endCol - p.str.length + 1
                for (k in p.str.indices) {
                    sb.append("<text x=\"${MathCalcRenderer.r1(gridStartX + (startCol + k) * cellW + cellW * 0.55)}\" y=\"${MathCalcRenderer.r1(y)}\" font-size=\"${MathCalcRenderer.r1(fontSize)}\" fill=\"${MathCalcRenderer.COLOR_INK}\" text-anchor=\"middle\">${MathCalcRenderer.escapeXml(p.str[k].toString())}</text>")
                }
            }
            if (!isPartial) {
                val line2Y = y + 9.0
                sb.append("<line x1=\"${MathCalcRenderer.r1(padX)}\" y1=\"${MathCalcRenderer.r1(line2Y)}\" x2=\"${MathCalcRenderer.r1(totalW - padX + 4)}\" y2=\"${MathCalcRenderer.r1(line2Y)}\" stroke=\"${MathCalcRenderer.COLOR_INK}\" stroke-width=\"2\"/>")
                y += rowH + 6.0
                drawDigitsWithDot(resDec, y, MathCalcRenderer.COLOR_RESULT, true)
            }
        } else {
            y += rowH
            drawDigitsWithDot(resDec, y, MathCalcRenderer.COLOR_RESULT, true)
        }
        return MathCalcRenderer.wrapSvg(totalW, y + padY + 6.0, "掛け算の筆算", sb.toString())
    }

    // -------------------------------------------------------------------------
    // 4. Synthetic Division (synthetic / kumitate)
    // -------------------------------------------------------------------------
    fun renderSynthetic(spec: MathCalcRenderer.Spec): String? {
        val f = spec.fields
        val coeffsRaw = f["coeffs"] ?: f["coefficients"] ?: return null
        val rootRaw = f["root"] ?: f["divisor"] ?: f["c"] ?: return null
        val coeffTokens = MathCalcRenderer.splitCsv(coeffsRaw).filter { it.isNotEmpty() }
        if (coeffTokens.size < 2) return null

        val n = coeffTokens.size
        val style = f["style"].orEmpty().trim().lowercase().ifEmpty { "jp" }
        val isLeft = style == "left" || style == "west"
        val stage = MathCalcRenderer.parseOptionalInt(f["stage"] ?: f["max_steps"])
        var isPartial = f["partial"].equals("true", ignoreCase = true)

        var topRow = coeffTokens.map { MathCalcRenderer.displaySign(MathCalcRenderer.normalizeUnicodeMath(it).trim()) }
        val midRow = MutableList(n) { "" }
        val botRow = MutableList(n) { "" }
        val rootLabel = MathCalcRenderer.displaySign(MathCalcRenderer.normalizeUnicodeMath(rootRaw).trim())

        val explicitMul = f["mul"] ?: f["row2"] ?: f["middle"]
        val explicitBot = f["result"] ?: f["bottom"]
        if (!explicitMul.isNullOrEmpty() || !explicitBot.isNullOrEmpty()) {
            if (!explicitMul.isNullOrEmpty()) {
                val parts = MathCalcRenderer.splitCsv(explicitMul)
                val offset = if (parts.size == n - 1) 1 else 0
                for (i in parts.indices) {
                    if (i + offset < n && parts[i].isNotEmpty()) midRow[i + offset] = MathCalcRenderer.displaySign(parts[i])
                }
            }
            if (!explicitBot.isNullOrEmpty()) {
                val parts = MathCalcRenderer.splitCsv(explicitBot)
                for (i in parts.indices) {
                    if (i < n && parts[i].isNotEmpty()) botRow[i] = MathCalcRenderer.displaySign(parts[i])
                }
            }
            if (botRow[n - 1].isEmpty()) isPartial = true
        } else {
            val cRats = coeffTokens.map { MathCalcRenderer.parseRat(it) ?: return null }
            val rRat = MathCalcRenderer.parseRat(rootRaw) ?: return null
            topRow = cRats.map(MathCalcRenderer::formatRat)
            val maxCol = if (stage != null && stage > 0) min(n - 1, stage) else (n - 1)
            if (maxCol < n - 1) isPartial = true
            val botRats = arrayOfNulls<MathCalcRenderer.Rat>(n)
            botRats[0] = cRats[0]
            botRow[0] = MathCalcRenderer.formatRat(cRats[0])
            for (i in 1..maxCol) {
                val mVal = MathCalcRenderer.ratMul(botRats[i - 1]!!, rRat)
                val bVal = MathCalcRenderer.ratAdd(cRats[i], mVal)
                midRow[i] = MathCalcRenderer.formatRat(mVal)
                botRats[i] = bVal
                botRow[i] = MathCalcRenderer.formatRat(bVal)
            }
        }

        val fontSize = 18.0
        val padX = 20.0
        val padY = 16.0
        val rowH = 32.0
        val colWidths = DoubleArray(n) { i ->
            maxOf(40.0, MathCalcRenderer.measureExpr(topRow[i], fontSize) + 18.0, MathCalcRenderer.measureExpr(midRow[i], fontSize) + 18.0, MathCalcRenderer.measureExpr(botRow[i], fontSize) + 18.0)
        }
        val rootW = max(38.0, MathCalcRenderer.measureExpr(rootLabel, fontSize) + 18.0)

        var curX = padX
        var leftBracketX = 0.0
        var rightBracketX = 0.0
        val colLeftX = DoubleArray(n)
        val colRightX = DoubleArray(n)
        if (isLeft) { curX += rootW; leftBracketX = curX; curX += 12.0 }
        val coeffsStartX = curX
        for (i in 0 until n) {
            colLeftX[i] = curX; curX += colWidths[i]; colRightX[i] = curX - 6.0
        }
        val coeffsEndX = curX
        if (!isLeft) { rightBracketX = curX + 6.0; curX = rightBracketX + rootW }

        val totalW = curX + padX
        val y0 = padY + 22.0
        val y1 = y0 + rowH
        val lineY = y1 + 10.0
        val y2 = lineY + 26.0
        val totalH = y2 + padY + 8.0

        val sb = StringBuilder()
        if (isLeft) {
            sb.append(MathCalcRenderer.renderExprSvg(rootLabel, leftBracketX - 10.0, y0, fontSize, MathCalcRenderer.COLOR_ACCENT, bold = true))
            sb.append("<path d=\"M ${MathCalcRenderer.r1(leftBracketX)} ${MathCalcRenderer.r1(padY + 4)} L ${MathCalcRenderer.r1(leftBracketX)} ${MathCalcRenderer.r1(lineY)} L ${MathCalcRenderer.r1(coeffsEndX + 4)} ${MathCalcRenderer.r1(lineY)}\" fill=\"none\" stroke=\"${MathCalcRenderer.COLOR_INK}\" stroke-width=\"2\"/>")
        } else {
            sb.append("<path d=\"M ${MathCalcRenderer.r1(rightBracketX)} ${MathCalcRenderer.r1(padY + 4)} L ${MathCalcRenderer.r1(rightBracketX)} ${MathCalcRenderer.r1(y0 + 8)} L ${MathCalcRenderer.r1(rightBracketX + rootW)} ${MathCalcRenderer.r1(y0 + 8)}\" fill=\"none\" stroke=\"${MathCalcRenderer.COLOR_INK}\" stroke-width=\"2\"/>")
            sb.append(MathCalcRenderer.renderExprSvg(rootLabel, rightBracketX + rootW * 0.5, y0, fontSize, MathCalcRenderer.COLOR_ACCENT, bold = true, anchor = "middle"))
            sb.append("<line x1=\"${MathCalcRenderer.r1(coeffsStartX - 4)}\" y1=\"${MathCalcRenderer.r1(lineY)}\" x2=\"${MathCalcRenderer.r1(coeffsEndX + 4)}\" y2=\"${MathCalcRenderer.r1(lineY)}\" stroke=\"${MathCalcRenderer.COLOR_INK}\" stroke-width=\"2\"/>")
        }
        for (i in 0 until n) {
            if (topRow[i].isNotEmpty()) sb.append(MathCalcRenderer.renderExprSvg(topRow[i], colRightX[i], y0, fontSize, MathCalcRenderer.COLOR_INK))
            if (midRow[i].isNotEmpty()) sb.append(MathCalcRenderer.renderExprSvg(midRow[i], colRightX[i], y1, fontSize, MathCalcRenderer.COLOR_INK))
        }
        val remLeft = colLeftX[n - 1] - 2.0
        val remW = colWidths[n - 1] + 4.0
        if (!isPartial && botRow[n - 1].isNotEmpty()) {
            sb.append("<rect x=\"${MathCalcRenderer.r1(remLeft)}\" y=\"${MathCalcRenderer.r1(lineY + 4)}\" width=\"${MathCalcRenderer.r1(remW)}\" height=\"28\" rx=\"5\" fill=\"${MathCalcRenderer.COLOR_RESULT_BG}\" stroke=\"${MathCalcRenderer.COLOR_RESULT_BORDER}\" stroke-width=\"1\"/>")
        }
        sb.append("<line x1=\"${MathCalcRenderer.r1(remLeft - 2)}\" y1=\"${MathCalcRenderer.r1(lineY + 2)}\" x2=\"${MathCalcRenderer.r1(remLeft - 2)}\" y2=\"${MathCalcRenderer.r1(y2 + 8)}\" stroke=\"${MathCalcRenderer.COLOR_INK}\" stroke-width=\"1.5\"/>")
        for (i in 0 until n) {
            if (botRow[i].isNotEmpty()) {
                val fill = if (i == n - 1) MathCalcRenderer.COLOR_RESULT else MathCalcRenderer.COLOR_ACCENT
                sb.append(MathCalcRenderer.renderExprSvg(botRow[i], colRightX[i], y2, fontSize, fill, bold = true))
            }
        }
        return MathCalcRenderer.wrapSvg(totalW, totalH, "組立除法", sb.toString())
    }

    // -------------------------------------------------------------------------
    // 5. Ladder Division (ladder / sudare / gcd / lcm / factor)
    // -------------------------------------------------------------------------
    private fun smallestPrimeFactor(n: BigInteger): BigInteger? {
        val two = BigInteger.valueOf(2)
        val three = BigInteger.valueOf(3)
        if (n < two) return null
        if (n.mod(two) == BigInteger.ZERO) return two
        if (n.mod(three) == BigInteger.ZERO) return three
        var d = BigInteger.valueOf(5)
        val limit = BigInteger.valueOf(100_000)
        val six = BigInteger.valueOf(6)
        while (d * d <= n && d <= limit) {
            if (n.mod(d) == BigInteger.ZERO) return d
            val d2 = d + two
            if (n.mod(d2) == BigInteger.ZERO) return d2
            d += six
        }
        return n
    }

    private fun computeAutoLadder(nums: List<BigInteger>, mode: String): List<LadderRow> {
        val current = nums.toMutableList()
        val rows = mutableListOf<LadderRow>()
        val maxSteps = 24
        if (current.size == 1) {
            var v = current[0]
            while (v > BigInteger.ONE && rows.size < maxSteps) {
                val p = smallestPrimeFactor(v)
                if (p == null || p == v) break
                rows += LadderRow(p.toString(), listOf(v.toString()))
                v /= p
            }
            rows += LadderRow("", listOf(v.toString()))
            return rows
        }
        val isLcm = mode == "lcm"
        var guard = 0
        while (guard < maxSteps) {
            guard++
            var g = current[0]
            for (i in 1 until current.size) g = g.gcd(current[i])
            var chosen: BigInteger? = if (g > BigInteger.ONE) smallestPrimeFactor(g) else null
            if (chosen == null && isLcm && current.size >= 3) {
                var best: BigInteger? = null
                for (i in current.indices) {
                    for (j in i + 1 until current.size) {
                        val pg = current[i].gcd(current[j])
                        if (pg > BigInteger.ONE) {
                            val p = smallestPrimeFactor(pg)
                            if (p != null && (best == null || p < best)) best = p
                        }
                    }
                }
                chosen = best
            }
            if (chosen == null) break
            rows += LadderRow(chosen.toString(), current.map { it.toString() })
            for (i in current.indices) {
                if (current[i].mod(chosen) == BigInteger.ZERO) current[i] = current[i] / chosen
            }
        }
        rows += LadderRow("", current.map { it.toString() })
        return rows
    }

    fun renderLadder(spec: MathCalcRenderer.Spec, fallbackMode: String): String? {
        val f = spec.fields
        var rows = mutableListOf<LadderRow>()
        val stepsList = spec.lists["steps"]
        val rowsList = spec.lists["rows"]
        if (!stepsList.isNullOrEmpty()) {
            for (line in stepsList) {
                val cleaned = line.removePrefix("- ").trim()
                if (cleaned.isEmpty()) continue
                if (cleaned.contains('|')) {
                    val div = cleaned.substringBefore('|').trim()
                    val vals = MathCalcRenderer.splitCsv(cleaned.substringAfter('|')).filter { it.isNotEmpty() }
                    if (vals.isNotEmpty()) rows += LadderRow(div, vals)
                } else {
                    val vals = MathCalcRenderer.splitCsv(cleaned).filter { it.isNotEmpty() }
                    if (vals.isNotEmpty()) rows += LadderRow("", vals)
                }
            }
        } else if (!rowsList.isNullOrEmpty()) {
            val divs = f["divisors"]?.let(MathCalcRenderer::splitCsv) ?: emptyList()
            rowsList.forEachIndexed { idx, line ->
                val vals = MathCalcRenderer.splitCsv(line.removePrefix("- ").trim()).filter { it.isNotEmpty() }
                if (vals.isNotEmpty()) rows += LadderRow(divs.getOrElse(idx) { "" }.trim(), vals)
            }
        } else {
            val rawStr = f["numbers"] ?: f["operands"] ?: f["n"] ?: return null
            val rawNums = MathCalcRenderer.splitCsv(rawStr).filter { it.isNotEmpty() }
            if (rawNums.isEmpty()) return null
            val bigNums = rawNums.map { s ->
                if (!MathCalcRenderer.DIGITS_ONLY_RE.matches(s)) return null
                val v = s.toBigIntegerOrNull() ?: return null
                if (v <= BigInteger.ZERO) return null
                v
            }
            val mode = f["mode"].orEmpty().lowercase().ifEmpty { if (bigNums.size == 1) "factor" else fallbackMode }
            rows = computeAutoLadder(bigNums, mode).toMutableList()
        }

        if (rows.isEmpty()) return null
        val stage = MathCalcRenderer.parseOptionalInt(f["stage"] ?: f["max_steps"])
        val isPartial = stage != null && stage > 0 && stage < rows.size - 1
        if (stage != null && stage > 0 && stage + 1 < rows.size) {
            rows = rows.take(stage + 1).toMutableList()
            rows[rows.lastIndex] = LadderRow("", rows.last().values)
        }
        val colCount = rows.maxOf { it.values.size }
        if (colCount <= 0) return null

        val fontSize = 18.0
        val padX = 20.0
        val padY = 14.0
        val rowH = 34.0
        val divW = max(32.0, rows.maxOf { if (it.divisor.isNotEmpty()) MathCalcRenderer.measureExpr(it.divisor, fontSize) + 12.0 else 0.0 })
        val colWidths = DoubleArray(colCount) { 36.0 }
        for (r in rows) {
            r.values.forEachIndexed { c, v -> colWidths[c] = max(colWidths[c], MathCalcRenderer.measureExpr(v, fontSize) + 20.0) }
        }
        val bracketX = padX + divW + 6.0
        val colRightX = DoubleArray(colCount)
        var curX = bracketX + 12.0
        for (c in 0 until colCount) { curX += colWidths[c]; colRightX[c] = curX - 6.0 }
        val lineEndX = curX + 6.0
        val totalW = lineEndX + padX

        val sb = StringBuilder()
        var y = padY
        rows.forEachIndexed { idx, row ->
            val topY = y + 4.0
            y += rowH
            val textY = y - 8.0
            val isFinal = !isPartial && idx == rows.lastIndex && row.divisor.isEmpty()
            if (row.divisor.isNotEmpty()) {
                sb.append(MathCalcRenderer.renderExprSvg(row.divisor, bracketX - 8.0, textY, fontSize, MathCalcRenderer.COLOR_ACCENT, bold = true))
                sb.append("<path d=\"M ${MathCalcRenderer.r1(bracketX)} ${MathCalcRenderer.r1(topY)} L ${MathCalcRenderer.r1(bracketX)} ${MathCalcRenderer.r1(y)} L ${MathCalcRenderer.r1(lineEndX)} ${MathCalcRenderer.r1(y)}\" fill=\"none\" stroke=\"${MathCalcRenderer.COLOR_INK}\" stroke-width=\"1.8\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>")
            }
            row.values.forEachIndexed { c, v ->
                sb.append(MathCalcRenderer.renderExprSvg(v, colRightX[c], textY, fontSize, if (isFinal) MathCalcRenderer.COLOR_RESULT else MathCalcRenderer.COLOR_INK, bold = isFinal))
            }
        }
        return MathCalcRenderer.wrapSvg(totalW, y + padY + 4.0, "すだれ算（連除法）", sb.toString())
    }

    // -------------------------------------------------------------------------
    // 6. Cross Factoring / Tasukigake (tasuki / cross)
    // -------------------------------------------------------------------------
    private fun parseLinearToken(raw: String): LinearTok? {
        val s = MathCalcRenderer.normalizeUnicodeMath(raw).trim()
        MathCalcRenderer.parseRat(s)?.let { return LinearTok(it, "") }
        MathCalcRenderer.LINEAR_TOK_RE.matchEntire(s)?.let { m ->
            val cPart = m.groupValues[1].replace(Regex("\\s+"), "")
            val c = when (cPart) {
                "", "+" -> MathCalcRenderer.Rat(BigInteger.ONE, BigInteger.ONE)
                "-" -> MathCalcRenderer.Rat(BigInteger.ONE.negate(), BigInteger.ONE)
                else -> MathCalcRenderer.parseRat(cPart) ?: return null
            }
            return LinearTok(c, m.groupValues[2])
        }
        return null
    }

    private fun formatLinearProduct(t1: LinearTok, t2: LinearTok): String {
        val c = MathCalcRenderer.ratMul(t1.coeff, t2.coeff)
        val suf = t1.suffix + t2.suffix
        if (suf.isEmpty()) return MathCalcRenderer.formatRat(c)
        if (MathCalcRenderer.ratIsZero(c)) return "0"
        val neg = c.n < BigInteger.ZERO
        val a = MathCalcRenderer.ratAbs(c)
        val isOne = a.n == BigInteger.ONE && a.d == BigInteger.ONE
        val varDisp = if (t1.suffix.isNotEmpty() && t1.suffix == t2.suffix) "${t1.suffix}^2" else suf
        val cStr = if (isOne) "" else MathCalcRenderer.formatRat(a)
        return (if (neg) "\u2212" else "") + cStr + varDisp
    }

    fun renderTasuki(spec: MathCalcRenderer.Spec): String? {
        val f = spec.fields
        val leftParts = MathCalcRenderer.splitCsv((f["left"] ?: f["a"]).orEmpty()).filter { it.isNotEmpty() }
        val rightParts = MathCalcRenderer.splitCsv((f["right"] ?: f["c"]).orEmpty()).filter { it.isNotEmpty() }
        if (leftParts.size < 2 || rightParts.size < 2) return null

        val pRaw = leftParts[0]; val rRaw = leftParts[1]
        val qRaw = rightParts[0]; val sRaw = rightParts[1]
        val explicitCross = f["cross"]?.let(MathCalcRenderer::splitCsv) ?: emptyList()
        val explicitBottom = f["bottom"]?.let(MathCalcRenderer::splitCsv) ?: emptyList()

        val pTok = parseLinearToken(pRaw); val rTok = parseLinearToken(rRaw)
        val qTok = parseLinearToken(qRaw); val sTok = parseLinearToken(sRaw)

        var topCross = explicitCross.getOrElse(0) { "" }.takeIf { it.isNotEmpty() }?.let(MathCalcRenderer::displaySign) ?: ""
        var botCross = explicitCross.getOrElse(1) { "" }.takeIf { it.isNotEmpty() }?.let(MathCalcRenderer::displaySign) ?: ""
        var botLeft = explicitBottom.getOrElse(0) { "" }.takeIf { it.isNotEmpty() }?.let(MathCalcRenderer::displaySign) ?: ""
        var botMid = explicitBottom.getOrElse(1) { "" }.takeIf { it.isNotEmpty() }?.let(MathCalcRenderer::displaySign) ?: ""
        var botSum = explicitBottom.getOrElse(2) { "" }.takeIf { it.isNotEmpty() }?.let(MathCalcRenderer::displaySign) ?: ""
        var numericSum: MathCalcRenderer.Rat? = null

        if (pTok != null && rTok != null && qTok != null && sTok != null) {
            if (botLeft.isEmpty()) botLeft = formatLinearProduct(pTok, rTok)
            if (botMid.isEmpty()) botMid = formatLinearProduct(qTok, sTok)
            if (topCross.isEmpty()) topCross = formatLinearProduct(rTok, qTok)
            if (botCross.isEmpty()) botCross = formatLinearProduct(pTok, sTok)
            val sumRat = MathCalcRenderer.ratAdd(MathCalcRenderer.ratMul(rTok.coeff, qTok.coeff), MathCalcRenderer.ratMul(pTok.coeff, sTok.coeff))
            numericSum = sumRat
            if (botSum.isEmpty()) {
                val sameSuf = if ((rTok.suffix + qTok.suffix) == (pTok.suffix + sTok.suffix)) (rTok.suffix + qTok.suffix) else ""
                botSum = if (sameSuf.isEmpty()) MathCalcRenderer.formatRat(sumRat)
                else if (MathCalcRenderer.ratIsZero(sumRat)) "0"
                else {
                    val neg = sumRat.n < BigInteger.ZERO
                    val a = MathCalcRenderer.ratAbs(sumRat)
                    val cStr = if (a.n == BigInteger.ONE && a.d == BigInteger.ONE) "" else MathCalcRenderer.formatRat(a)
                    (if (neg) "\u2212" else "") + cStr + sameSuf
                }
            }
        } else {
            if (topCross.isEmpty()) topCross = "${MathCalcRenderer.displaySign(rRaw)}·${MathCalcRenderer.displaySign(qRaw)}"
            if (botCross.isEmpty()) botCross = "${MathCalcRenderer.displaySign(pRaw)}·${MathCalcRenderer.displaySign(sRaw)}"
            if (botLeft.isEmpty()) botLeft = "${MathCalcRenderer.displaySign(pRaw)}·${MathCalcRenderer.displaySign(rRaw)}"
            if (botMid.isEmpty()) botMid = "${MathCalcRenderer.displaySign(qRaw)}·${MathCalcRenderer.displaySign(sRaw)}"
            if (botSum.isEmpty()) botSum = "$topCross + $botCross"
        }

        var status = f["status"].orEmpty().trim().lowercase()
        if (status.isEmpty() && !f["target"].isNullOrBlank() && numericSum != null) {
            parseLinearToken(f["target"]!!)?.let { tTok ->
                status = if (tTok.coeff.n == numericSum.n && tTok.coeff.d == numericSum.d) "ok" else "ng"
            }
        }
        val sumColor = if (status == "ng") MathCalcRenderer.COLOR_ERROR else MathCalcRenderer.COLOR_RESULT

        val fontSize = 18.0
        val padX = 24.0
        val padY = 18.0
        val crossGap = 62.0
        val arrowGap = 44.0

        val wLeft = maxOf(44.0, MathCalcRenderer.measureExpr(pRaw, fontSize), MathCalcRenderer.measureExpr(rRaw, fontSize), MathCalcRenderer.measureExpr(botLeft, fontSize)) + 12.0
        val wMid = maxOf(44.0, MathCalcRenderer.measureExpr(qRaw, fontSize), MathCalcRenderer.measureExpr(sRaw, fontSize), MathCalcRenderer.measureExpr(botMid, fontSize)) + 12.0
        val wRight = maxOf(48.0, MathCalcRenderer.measureExpr(topCross, fontSize), MathCalcRenderer.measureExpr(botCross, fontSize), MathCalcRenderer.measureExpr(botSum, fontSize)) + 16.0

        val col1Cx = padX + wLeft / 2.0
        val col2Cx = padX + wLeft + crossGap + wMid / 2.0
        val col3Cx = padX + wLeft + crossGap + wMid + arrowGap + wRight / 2.0
        val totalW = padX + wLeft + crossGap + wMid + arrowGap + wRight + padX

        val yTop = padY + 20.0
        val yBot = yTop + 56.0
        val lineY = yBot + 16.0
        val yRes = lineY + 26.0

        val sb = StringBuilder()
        sb.append(MathCalcRenderer.renderExprSvg(pRaw, col1Cx, yTop, fontSize, MathCalcRenderer.COLOR_ACCENT, bold = true, anchor = "middle"))
        sb.append(MathCalcRenderer.renderExprSvg(rRaw, col1Cx, yBot, fontSize, MathCalcRenderer.COLOR_ACCENT, bold = true, anchor = "middle"))
        sb.append(MathCalcRenderer.renderExprSvg(qRaw, col2Cx, yTop, fontSize, MathCalcRenderer.COLOR_ACCENT, bold = true, anchor = "middle"))
        sb.append(MathCalcRenderer.renderExprSvg(sRaw, col2Cx, yBot, fontSize, MathCalcRenderer.COLOR_ACCENT, bold = true, anchor = "middle"))

        val x1Edge = padX + wLeft + 4.0
        val x2Edge = padX + wLeft + crossGap - 4.0
        val yTopMid = yTop - 6.0
        val yBotMid = yBot - 6.0
        sb.append("<line x1=\"${MathCalcRenderer.r1(x1Edge)}\" y1=\"${MathCalcRenderer.r1(yTopMid)}\" x2=\"${MathCalcRenderer.r1(x2Edge)}\" y2=\"${MathCalcRenderer.r1(yBotMid)}\" stroke=\"${MathCalcRenderer.COLOR_MUTED}\" stroke-width=\"1.8\" stroke-linecap=\"round\"/>")
        sb.append("<line x1=\"${MathCalcRenderer.r1(x1Edge)}\" y1=\"${MathCalcRenderer.r1(yBotMid)}\" x2=\"${MathCalcRenderer.r1(x2Edge)}\" y2=\"${MathCalcRenderer.r1(yTopMid)}\" stroke=\"${MathCalcRenderer.COLOR_MUTED}\" stroke-width=\"1.8\" stroke-linecap=\"round\"/>")

        val ax1 = padX + wLeft + crossGap + wMid + 4.0
        val ax2 = ax1 + arrowGap - 10.0
        for (ay in listOf(yTopMid, yBotMid)) {
            sb.append("<line x1=\"${MathCalcRenderer.r1(ax1)}\" y1=\"${MathCalcRenderer.r1(ay)}\" x2=\"${MathCalcRenderer.r1(ax2)}\" y2=\"${MathCalcRenderer.r1(ay)}\" stroke=\"${MathCalcRenderer.COLOR_MUTED}\" stroke-width=\"1.6\"/>")
            sb.append("<path d=\"M ${MathCalcRenderer.r1(ax2 - 6)} ${MathCalcRenderer.r1(ay - 4)} L ${MathCalcRenderer.r1(ax2 + 1)} ${MathCalcRenderer.r1(ay)} L ${MathCalcRenderer.r1(ax2 - 6)} ${MathCalcRenderer.r1(ay + 4)}\" fill=\"none\" stroke=\"${MathCalcRenderer.COLOR_MUTED}\" stroke-width=\"1.6\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>")
        }

        sb.append(MathCalcRenderer.renderExprSvg(topCross, col3Cx, yTop, fontSize, MathCalcRenderer.COLOR_INK, anchor = "middle"))
        sb.append(MathCalcRenderer.renderExprSvg(botCross, col3Cx, yBot, fontSize, MathCalcRenderer.COLOR_INK, anchor = "middle"))

        sb.append("<line x1=\"${MathCalcRenderer.r1(padX)}\" y1=\"${MathCalcRenderer.r1(lineY)}\" x2=\"${MathCalcRenderer.r1(padX + wLeft)}\" y2=\"${MathCalcRenderer.r1(lineY)}\" stroke=\"${MathCalcRenderer.COLOR_INK}\" stroke-width=\"1.8\"/>")
        sb.append("<line x1=\"${MathCalcRenderer.r1(padX + wLeft + crossGap)}\" y1=\"${MathCalcRenderer.r1(lineY)}\" x2=\"${MathCalcRenderer.r1(padX + wLeft + crossGap + wMid)}\" y2=\"${MathCalcRenderer.r1(lineY)}\" stroke=\"${MathCalcRenderer.COLOR_INK}\" stroke-width=\"1.8\"/>")
        sb.append("<line x1=\"${MathCalcRenderer.r1(padX + wLeft + crossGap + wMid + arrowGap)}\" y1=\"${MathCalcRenderer.r1(lineY)}\" x2=\"${MathCalcRenderer.r1(totalW - padX)}\" y2=\"${MathCalcRenderer.r1(lineY)}\" stroke=\"${MathCalcRenderer.COLOR_INK}\" stroke-width=\"1.8\"/>")

        sb.append(MathCalcRenderer.renderExprSvg(botLeft, col1Cx, yRes, fontSize, MathCalcRenderer.COLOR_INK, bold = true, anchor = "middle"))
        sb.append(MathCalcRenderer.renderExprSvg(botMid, col2Cx, yRes, fontSize, MathCalcRenderer.COLOR_INK, bold = true, anchor = "middle"))
        val badge = when (status) { "ok" -> " ○"; "ng" -> " ×"; else -> "" }
        sb.append(MathCalcRenderer.renderExprSvg(botSum + badge, col3Cx, yRes, fontSize, sumColor, bold = true, anchor = "middle"))

        var totalH = yRes + padY + 6.0
        f["caption"]?.takeIf { it.isNotBlank() }?.let { cap ->
            val capY = yRes + 26.0
            sb.append(MathCalcRenderer.renderExprSvg(cap, totalW / 2.0, capY, 13.0, MathCalcRenderer.COLOR_MUTED, anchor = "middle"))
            totalH = capY + 14.0
        }
        return MathCalcRenderer.wrapSvg(totalW, totalH, "たすき掛けの図", sb.toString())
    }
}
