package com.minashin1120.aiplayground.ui

import org.junit.Assert.*
import org.junit.Test

class MathCalcRendererTest {
    private fun extractSvgText(svg: String): String =
        Regex("<text[^>]*>(.*?)</text>").findAll(svg).joinToString("") { it.groupValues[1] }

    @Test fun rendersPolynomialLongDivisionAutoAndPartialStage() {
        val full = MathCalcRenderer.renderSvg(
            """
            type: polydiv
            divisor: x - 3
            dividend: 2x^3 + 2x^2 - 23x + 10
            """.trimIndent(),
        )
        assertNotNull("Expected polydiv SVG to render", full)
        assertTrue("Expected SVG root in: $full", full!!.startsWith("<svg "))
        assertTrue("Expected closing SVG tag in: $full", full.endsWith("</svg>"))
        assertTrue("Expected remainder 13 in: $full", full.contains("13"))
        assertTrue("Expected aria-label in: $full", full.contains("整式の割り算の筆算"))

        val partial = MathCalcRenderer.renderSvg(
            """
            type: polydiv
            divisor: x - 3
            dividend: 2x^3 + 2x^2 - 23x + 10
            stage: 1
            """.trimIndent(),
        )
        assertNotNull("Expected partial polydiv SVG to render", partial)
        assertTrue("Expected partial SVG (${partial!!.length}) to be shorter than full (${full.length})", partial.length < full.length)
    }

    @Test fun rendersNumericLongDivisionAddSubMul() {
        val longDiv = MathCalcRenderer.renderSvg("type: longdiv\ndivisor: 208\ndividend: 871")
        assertNotNull("Expected longdiv SVG to render", longDiv)
        val longDivText = extractSvgText(longDiv!!)
        assertTrue("Expected 832 in longdiv text '$longDivText'", longDivText.contains("832"))
        assertTrue("Expected 39 in longdiv text '$longDivText'", longDivText.contains("39"))

        val decDiv = MathCalcRenderer.renderSvg("type: longdiv\ndivisor: 4\ndividend: 1\ndecimals: 2")
        assertNotNull("Expected decimal longdiv SVG to render", decDiv)
        assertTrue("Expected decimal point in decDiv: $decDiv", decDiv!!.contains("."))

        val add = MathCalcRenderer.renderSvg("type: add\noperands: 12.34, 5.6")
        assertNotNull("Expected add SVG to render", add)
        assertTrue("Expected aria-label in add: $add", add!!.contains("足し算の筆算"))
        val addText = extractSvgText(add)
        assertTrue("Expected 17.94 in add text '$addText'", addText.contains("17.94"))

        val sub = MathCalcRenderer.renderSvg("type: sub\noperands: 1000, 347")
        assertNotNull("Expected sub SVG to render", sub)
        assertTrue("Expected aria-label in sub: $sub", sub!!.contains("引き算の筆算"))
        val subText = extractSvgText(sub)
        assertTrue("Expected 653 in sub text '$subText'", subText.contains("653"))

        val mul = MathCalcRenderer.renderSvg("type: mul\noperands: 123, 45")
        assertNotNull("Expected mul SVG to render", mul)
        assertTrue("Expected aria-label in mul: $mul", mul!!.contains("掛け算の筆算"))
        val mulText = extractSvgText(mul)
        assertTrue("Expected 5535 in mul text '$mulText'", mulText.contains("5535"))
    }

    @Test fun rendersSyntheticLadderAndTasuki() {
        val syn = MathCalcRenderer.renderSvg("type: synthetic\ncoeffs: 2, 2, -23, 10\nroot: 3")
        assertNotNull(syn)
        assertTrue(syn!!.contains("13"))
        assertTrue(syn.contains("組立除法"))

        val ladder = MathCalcRenderer.renderSvg("type: ladder\nnumbers: 24, 36")
        assertNotNull(ladder)
        assertTrue(ladder!!.contains("すだれ算"))

        val ladderLcm = MathCalcRenderer.renderSvg("type: ladder\nmode: lcm\nnumbers: 12, 18, 30")
        assertNotNull(ladderLcm)
        assertTrue(ladderLcm!!.contains("すだれ算"))

        val tasuki = MathCalcRenderer.renderSvg("type: tasuki\nleft: 2, 3\nright: 3, 1\ntarget: 11\ncaption: (2x + 3)(3x + 1)")
        assertNotNull(tasuki)
        assertTrue(tasuki!!.contains("11 ○"))
        assertTrue(tasuki.contains("たすき掛け"))
    }

    @Test fun markdownBlocksRenderMathCalcAsNonRepairableSvgAndFallbackWhenInvalid() {
        val valid = parseMarkdownBlocks(
            """
            通常のチャットでも筆算が出ます。

            ```mathcalc
            type: synthetic
            coeffs: 2, 2, -23, 10
            root: 3
            ```
            """.trimIndent(),
        )
        val svgBlock = valid.filterIsInstance<MarkdownBlock.Svg>().single()
        assertTrue(svgBlock.fromCode)
        assertFalse(svgBlock.repairable)
        assertTrue(svgBlock.markup.contains("組立除法"))

        val invalid = parseMarkdownBlocks(
            """
            ```mathcalc
            type: unknown_kind
            ```
            """.trimIndent(),
        )
        assertTrue(invalid.filterIsInstance<MarkdownBlock.Svg>().isEmpty())
        assertEquals(1, invalid.filterIsInstance<MarkdownBlock.Code>().size)
    }

    @Test fun quoteNavigationConvertsMathCalcFenceToPlainSummary() {
        val md = """
            前文
            ```mathcalc
            type: polydiv
            divisor: x - 3
            dividend: 2x^3 + 2x^2 - 23x + 10
            ```
            後文
        """.trimIndent()
        val quoted = readerQuoteText(md)
        assertTrue(quoted.contains("［筆算: 2x^3 + 2x^2 - 23x + 10 ÷ x - 3］"))
        assertFalse(quoted.contains("type: polydiv"))
    }
}
