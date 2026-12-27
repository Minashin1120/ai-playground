package com.minashin1120.aiplayground.ui

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class MathJaxRendererTest {
    @Test fun sizeAndBaselineComeFromTheMathJaxViewBox() {
        // MathJax 3 SVG output for x^2: the viewBox is in 1/1000 em with the baseline at y = 0.
        val markup = """<svg style="vertical-align: -0.025ex;" xmlns="http://www.w3.org/2000/svg" width="2.016ex" height="2.072ex" role="img" focusable="false" viewBox="0 -905.6 891 916.6"><g stroke="currentColor" fill="currentColor"></g></svg>"""
        val svg = parseMathSvg(markup)!!
        assertEquals(0.891f, svg.widthEm, 1e-4f)
        assertEquals(0.9056f, svg.ascentEm, 1e-4f)
        assertEquals(0.011f, svg.depthEm, 1e-4f)
        assertEquals(0.9166f, svg.heightEm, 1e-4f)
    }

    @Test fun drawingFillsTheGivenAreaInTheTextColor() {
        val markup = """<svg style="vertical-align: -0.025ex;" xmlns="http://www.w3.org/2000/svg" width="2.016ex" height="2.072ex" viewBox="0 -905.6 891 916.6"><g stroke="currentColor" fill="currentColor" stroke-width="0"><rect width="10" height="20"></rect></g></svg>"""
        val drawn = mathSvgForDrawing(markup, androidx.compose.ui.graphics.Color(0xFF112233))
        // Only the root size goes: AndroidSVG would size the formula from it instead of the area it is given.
        assertEquals(
            """<svg style="vertical-align: -0.025ex;" xmlns="http://www.w3.org/2000/svg" viewBox="0 -905.6 891 916.6"><g stroke="#112233" fill="#112233" stroke-width="0"><rect width="10" height="20"></rect></g></svg>""",
            drawn,
        )
    }

    @Test fun unusableOutputFallsBackToTheApproximation() {
        assertNull(parseMathSvg(""))
        assertNull(parseMathSvg("<svg></svg>"))
        assertNull(parseMathSvg("""<svg viewBox="0 0 0 10"></svg>"""))
        assertNull(parseMathSvg("""<svg viewBox="0 -10 10 x"></svg>"""))
        // Unnormalized MathJax labeled-equation SVG has no root viewBox and width=1 nested <svg data-table>:
        // must not read the nested viewBox (which would render as a 0px-wide blank box).
        val unnormalizedTagged = """<svg style="min-width: 30ex; vertical-align: -1.5ex;" xmlns="http://www.w3.org/2000/svg" width="100%" height="5.2ex"><g transform="scale(0.018,-0.018) translate(0, -1400)"><g data-mml-node="mtable"><g transform="translate(0 1400) matrix(1 0 0 -1 0 0) scale(55)"><svg data-table="true" preserveAspectRatio="xMidYMid" viewBox="-5000 -1400 1 2500"><g></g></svg></g></g></g></svg>"""
        assertNull(parseMathSvg(unnormalizedTagged))
    }

    @Test fun normalizedTaggedEquationParsesRootViewBox() {
        val normalized = """<svg style="vertical-align: -1.5ex;" xmlns="http://www.w3.org/2000/svg" width="35.294ex" height="5.656ex" viewBox="0 -1400.0 15600.0 2500.0"><g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="mtable"><g transform="translate(2800.0,0)"></g><g data-labels="true" transform="translate(13600.0,0)"></g></g></g></svg>"""
        val svg = parseMathSvg(normalized)!!
        assertEquals(15.6f, svg.widthEm, 1e-4f)
        assertEquals(1.4f, svg.ascentEm, 1e-4f)
        assertEquals(1.1f, svg.depthEm, 1e-4f)
    }

    @Test fun formulasMatchTheTextXHeightLikeWebMathJax() {
        // Noto Sans JP x-height (0.543em) over the MathJax TeX font's (0.442em).
        assertEquals(1.2285f, WEB_MATH_SCALE, 1e-3f)
        assertEquals(0.436f, TEXT_CENTER_EM, 1e-4f)
    }

    @Test fun formulasWiderThanTheTextShrinkToFitIt() {
        // 10em of TeX at 16px is about 197px, so a 300px line keeps Web's scale.
        assertEquals(WEB_MATH_SCALE, fittedMathScale(10f, 300, 16f), 1e-6f)
        // On a 101px line it shrinks to 100px: one pixel of slack for the rounded-up placeholder.
        val scale = fittedMathScale(10f, 101, 16f)
        assertEquals(100f, 10f * scale * 16f, 1e-3f)
        // Before the width is known the formula keeps its natural size.
        assertEquals(WEB_MATH_SCALE, fittedMathScale(10f, androidx.compose.ui.unit.Constraints.Infinity, 16f), 1e-6f)
    }

    @Test fun tallFormulasNeedTheirLineToGrow() {
        // MathJax 3 SVG output for x^4-\dfrac1{x^4} and 21\sqrt5 (the viewBox is in 1/1000 em).
        val fraction = parseMathSvg("""<svg viewBox="0 -1342 3679.6 2080.7"></svg>""")!!
        val plain = parseMathSvg("""<svg viewBox="0 -949.5 2353 1060"></svg>""")!!
        val line = 1.72f
        // A \dfrac is about 2.85em tall: a 1.72em line cannot hold it, so the text drops the fixed height.
        assertEquals(true, inlineMathHeightEm(fraction, WEB_MATH_SCALE, false) > line)
        // Ordinary inline math still fits the line and keeps Web's fixed line height.
        assertEquals(true, inlineMathHeightEm(plain, WEB_MATH_SCALE, false) < line)
        // Web's display formula keeps 1em above and below it.
        assertEquals(
            2f,
            inlineMathHeightEm(plain, WEB_MATH_SCALE, true) - inlineMathHeightEm(plain, WEB_MATH_SCALE, false),
            1e-3f,
        )
    }

    @Test fun displayFormulasAreOneSelectablePlaceholderOverTheirApproximation() {
        // The rendered formula stays text, so a selection includes it and copies the approximation.
        val approximation = latexToDisplay("\\begin{aligned} a &= 1 \\\\ b &= 2 \\end{aligned}")
        val text = displayMathText(approximation)
        val copied = MathCopyText.restore(text.text)
        assertEquals(false, copied.contains('\n'))
        assertEquals(approximation.replace(Regex("""\s*\n\s*"""), " ").trim(), copied)
        // One character under the placeholder: a long press cannot select a zero-width word inside it. Word
        // selection only takes letters, so the character must be one.
        assertEquals(1, text.text.codePointCount(0, text.length))
        assertEquals(true, Character.isLetterOrDigit(text.text.codePointAt(0)))
        val placeholders = text.getStringAnnotations(0, text.length)
        assertEquals(1, placeholders.size)
        assertEquals(0, placeholders[0].start)
        assertEquals(text.length, placeholders[0].end)
        assertEquals(" ", MathCopyText.restore(displayMathText("").text))
    }

    @Test fun formulaTokensRestoreToTheirApproximationsInsideText() {
        val a = MathCopyText.token("a² + b²")
        val b = MathCopyText.token("x₁")
        assertEquals(a, MathCopyText.token("a² + b²"))
        assertEquals("式 a² + b² と x₁ 😀", MathCopyText.restore("式 $a と $b 😀"))
        assertEquals("plain", MathCopyText.restore("plain"))
    }
}
