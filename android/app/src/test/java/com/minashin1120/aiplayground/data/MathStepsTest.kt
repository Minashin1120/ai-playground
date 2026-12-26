package com.minashin1120.aiplayground.data

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Step parsing and progress rules shared with the server contract. */
class MathStepsTest {
    @Test fun splitsJapaneseHeadingsAndKeepsBodies() {
        val text = """
            前置きは無視します。

            ## ステップ 1 問題を整理する
            与えられた数を確認します。

            ```mathsvg
            <svg viewBox="0 0 10 10"><circle cx="5" cy="5" r="4"/></svg>
            ```

            ## ステップ2 公式を使う
            公式に代入します。
        """.trimIndent()
        val steps = parseMathSteps(text)
        assertEquals(2, steps.size)
        assertEquals("問題を整理する", steps[0].title)
        assertTrue(steps[0].body.contains("与えられた数"))
        assertTrue(steps[0].body.contains("mathsvg"))
        assertEquals("公式を使う", steps[1].title)
        assertTrue(steps[1].body.contains("公式に代入"))
    }

    @Test fun acceptsEnglishAndLevelThreeHeadings() {
        val text = "### ステップ1 準備\n本文A\n\n## Step 2 計算\n本文B"
        val steps = parseMathSteps(text)
        assertEquals(listOf("準備", "計算"), steps.map { it.title })
        assertEquals(listOf(1, 2), steps.map { it.number })
    }

    @Test fun ignoresHeadingsInsideFencedCode() {
        val text = """
            ## ステップ 1 最初
            計算します。

            ```text
            ## ステップ 2 これはコード
            ```

            ## ステップ 2 次
            完了です。
        """.trimIndent()
        val steps = parseMathSteps(text)
        assertEquals(2, steps.size)
        assertEquals("次", steps[1].title)
        assertTrue(steps[0].body.contains("## ステップ 2 これはコード"))
    }

    @Test fun noHeadingFallsBackToNormalMarkdown() {
        assertTrue(parseMathSteps("ただの回答です。\n\n**太字**").isEmpty())
    }

    @Test fun progressClampsAndNeverDecreasesMax() {
        val parsed = MathStepsState.parse(JSONObject("""{"current":3,"max_reached":1,"simplified":{"2":"やさしい"}}"""))!!
        assertEquals(3, parsed.current)
        assertEquals(3, parsed.maxReached)
        assertEquals("やさしい", parsed.simplified[2])
        val moved = parsed.withCurrent(1)
        assertEquals(1, moved.current)
        assertEquals(3, moved.maxReached)
        assertEquals(120, MathStepsState.parse(JSONObject("""{"current":999}"""))!!.current)
        assertNull(MathStepsState.parse(null))
    }

    @Test fun expandedStepsRoundTripAndFlatten() {
        val state = MathStepsState.parse(JSONObject(
            """{"current":0,"max_reached":0,"expanded":{"0":[{"title":"さらに整理","body":"やさしい本文"}]}}""",
        ))!!
        assertEquals("やさしい本文", state.expanded.getValue(0)[0].body)
        val saved = state.toJson().getJSONObject("expanded").getJSONArray("0").getJSONObject(0)
        assertEquals("さらに整理", saved.getString("title"))
        assertEquals("やさしい本文", saved.getString("body"))

        val original = parseMathSteps("## ステップ 1 整理\n本文1\n\n## ステップ 2 計算\n本文2")
        val views = buildMathStepViews(
            original,
            mapOf(0 to listOf(MathStepPart("さらに整理", "やさしい本文1"), MathStepPart("続き", "やさしい本文2"))),
        )
        assertEquals(3, views.size)
        assertEquals(0, views[0].sourceIndex)
        assertEquals(1, views[1].partIndex)
        assertEquals(1, views[2].sourceIndex)
        assertTrue(mathStepsPdfText(original.joinToString("\n\n") { "## ステップ ${it.number} ${it.title}\n${it.body}" }, state).contains("やさしい本文"))
    }

    @Test fun configUsesDefaultsAndRejectsUnknownValues() {
        val defaults = MathStepsConfig()
        assertEquals(false, defaults.basics)
        assertEquals("easy", defaults.level)
        assertEquals("normal", defaults.stepSize)
        assertEquals("auto", defaults.diagrams)
        assertEquals(true, defaults.animation)

        val parsed = MathStepsConfig.parse(JSONObject("""{"basics":true,"level":"huge","step_size":"tiny","diagrams":"sometimes","animation":false}"""))
        assertEquals(true, parsed.basics)
        assertEquals("easy", parsed.level)
        assertEquals("normal", parsed.stepSize)
        assertEquals("auto", parsed.diagrams)
        assertEquals(false, parsed.animation)
    }

    @Test fun copyTextKeepsHeadingsAndReplacesMathSvg() {
        val text = "## ステップ 1 整理\n本文\n\n```mathsvg\n<svg viewBox=\"0 0 1 1\"></svg>\n```"
        val copied = mathStepsCopyText(text)
        assertTrue(copied.contains("## ステップ 1 整理"))
        assertTrue(copied.contains("［図］"))
        assertTrue(!copied.contains("```mathsvg"))
    }

    @Test fun promptValuesFollowEachOption() {
        val values = MathStepsConfig(basics = true, level = "detailed", stepSize = "small", diagrams = "off", animation = false).promptValues()
        assertEquals("expected 5 prompt placeholders", 5, values.size)
        val basics = values.getValue("math_basics")
        assertTrue("math_basics should forbid standalone review step: $basics", basics.contains("独立した復習ステップは作らず"))
        assertTrue("math_basics should explain before equation: $basics", basics.contains("立式・変形する直前に"))
        assertTrue("math_basics should mention quote follow-up: $basics", basics.contains("引用への追加質問"))
        assertTrue("math_basics should note concise basis on follow-up: $basics", basics.contains("使う直前に必要な根拠だけを簡潔に添える"))
        val level = values.getValue("math_level")
        assertTrue("math_level should mention standard approach: $level", level.contains("王道手順の着眼点"))
        assertTrue("math_level should mention rationale: $level", level.contains("根拠"))
        assertTrue("math_level should require per-op calculations: $level", level.contains("1操作ごとの途中計算"))
        val stepSize = values.getValue("math_step_size")
        assertTrue("math_step_size should say small: $stepSize", stepSize.contains("小さめ"))
        assertTrue("math_step_size should keep intermediate steps: $stepSize", stepSize.contains("途中式は省略しない"))
        val diagrams = values.getValue("math_diagrams")
        assertTrue("math_diagrams should disable diagrams: $diagrams", diagrams.contains("使わない"))
        val animation = values.getValue("math_animation")
        assertTrue("math_animation should keep static only: $animation", animation.contains("静止画"))
    }

    @Test fun parsesStepSectionsAndIgnoresFences() {
        val d = '$'
        val body = """
            先頭の導入です。

            ### 説明
            公式を使います。

            ```text
            ### ノートに書く式
            フェンス内は無視
            ```

            ### ノートに書く式
            ${d}(x + 3)^2 = x^2 + 6x + 9${d}

            ### 答え
            ${d}x^2 + 6x + 9${d}
        """.trimIndent()
        val sections = parseMathStepSections(body)
        assertEquals("leading text should merge into first explain section: $sections", 3, sections.size)
        assertEquals("explain kind: ${sections[0]}", MathStepSectionKind.EXPLAIN, sections[0].kind)
        assertTrue("merged explain should keep leading text: ${sections[0].body}", sections[0].body.contains("先頭の導入です。"))
        assertTrue("merged explain should keep body text: ${sections[0].body}", sections[0].body.contains("公式を使います。"))
        assertTrue("fenced heading should stay in explain: ${sections[0].body}", sections[0].body.contains("フェンス内は無視"))
        assertEquals("calc kind: ${sections[1]}", MathStepSectionKind.CALC, sections[1].kind)
        assertEquals("calc label: ${sections[1]}", "ノートに書く式", sections[1].label)
        assertEquals("answer kind: ${sections[2]}", MathStepSectionKind.ANSWER, sections[2].kind)
        assertEquals("answer label: ${sections[2]}", "答え", sections[2].label)

        val leadBeforeCalc = parseMathStepSections("先に導入。\n\n### ノートに書く式\n${d}1+1=2${d}")
        assertEquals("leading text before calc stays separate: $leadBeforeCalc", 2, leadBeforeCalc.size)
        assertEquals("lead before calc kind: ${leadBeforeCalc[0]}", MathStepSectionKind.EXPLAIN, leadBeforeCalc[0].kind)
        assertEquals("second section calc kind: ${leadBeforeCalc[1]}", MathStepSectionKind.CALC, leadBeforeCalc[1].kind)
        assertTrue("plain body should not split", parseMathStepSections("見出しなしの通常本文です。").isEmpty())
    }

    @Test fun expandedDepthRoundTripAndBadgeFormatting() {
        val state = MathStepsState.parse(
            JSONObject(
                """{"current":0,"max_reached":0,"expanded":{"0":[{"title":"A","body":"本文A","depth":2},{"title":"B","body":"本文B","depth":9}]}}"""
            )
        )!!
        assertEquals("depth 2 should parse", 2, state.expanded.getValue(0)[0].depth)
        assertEquals("depth should clamp to max", MathStepsState.MAX_SIMPLIFY_DEPTH, state.expanded.getValue(0)[1].depth)
        val serialized = state.toJson().getJSONObject("expanded").getJSONArray("0")
        assertEquals("depth 2 should serialize", 2, serialized.getJSONObject(0).getInt("depth"))
        assertEquals("clamped depth should serialize", MathStepsState.MAX_SIMPLIFY_DEPTH, serialized.getJSONObject(1).getInt("depth"))

        val original = parseMathSteps("## ステップ 1 整理\n本文1")
        val views = buildMathStepViews(original, state.expanded)
        assertEquals("badge Lv.2 1/2", "やさしい説明 Lv.2 1/2", mathStepBadgeText(views[0]))
        assertEquals("badge Lv.4 2/2", "やさしい説明 Lv.4 2/2", mathStepBadgeText(views[1]))

        val plainViews = buildMathStepViews(original, emptyMap())
        assertEquals("plain badge should be empty", "", mathStepBadgeText(plainViews[0]))
    }

    @Test fun normalizesSlashFractionsOnlyInsideLatexDelimiters() {
        val d = '$'
        val input = """
            最後の座標の \(y\) 成分が \(3/2\) なら、\(5/2\) に直します。
            ノートの ${d}-18/6=-3${d} と ${d}(0+2)/2=1${d} と ${d}f(-1/3)${d} と ${d}(x+1)/(x-2)${d}。
            単位 ${d}\text{km/h}${d} や三連 ${d}1/2/3${d} や日付 2026/12/18 や `3/2` はそのまま。
            ```mathsvg
            <svg viewBox="0 0 10 10"><text x="1" y="5">-13/27</text></svg>
            ```
        """.trimIndent()
        val actual = normalizeMathStepSlashFractions(input)
        assertTrue("inline 3/2 should become frac: $actual", actual.contains("""\(\frac{3}{2}\)"""))
        assertTrue("inline 5/2 should become frac: $actual", actual.contains("""\(\frac{5}{2}\)"""))
        assertTrue("negative fraction should keep minus outside: $actual", actual.contains("""${d}-\frac{18}{6}=-3${d}"""))
        assertTrue("parenthesized numerator should become frac: $actual", actual.contains("""${d}\frac{0+2}{2}=1${d}"""))
        assertTrue("function arg fraction should become frac: $actual", actual.contains("""${d}f(-\frac{1}{3})${d}"""))
        assertTrue("both parenthesized should become frac: $actual", actual.contains("""${d}\frac{x+1}{x-2}${d}"""))
        assertTrue("text unit should stay untouched: $actual", actual.contains("""${d}\text{km/h}${d}"""))
        assertTrue("chained slash should stay untouched: $actual", actual.contains("""${d}1/2/3${d}"""))
        assertTrue("prose date should stay untouched: $actual", actual.contains("2026/12/18"))
        assertTrue("inline code should stay untouched: $actual", actual.contains("`3/2`"))
        assertTrue("mathsvg text should stay untouched: $actual", actual.contains("-13/27"))
    }

    @Test fun resolvesHorizontalSwipeDeltaAndRubberBandOffset() {
        assertEquals(
            "narrow width should clamp distance threshold to min",
            96f,
            mathStepSwipeDistanceThreshold(280f, 96f, 148f),
        )
        assertEquals(
            "medium width should scale threshold to 22%",
            110f,
            mathStepSwipeDistanceThreshold(500f, 96f, 148f),
        )
        assertEquals(
            "wide width should clamp distance threshold to max",
            148f,
            mathStepSwipeDistanceThreshold(700f, 96f, 148f),
        )

        val next = resolveMathStepSwipeDelta(
            dragPx = -120f, velocityPxPerSec = -100f, current = 0, lastIndex = 2,
            thresholdPx = 96f, flickMinPx = 52f, flickVelocityPxPerSec = 750f,
        )
        assertEquals("deliberate swipe left should advance to next step", 1, next)

        val prev = resolveMathStepSwipeDelta(
            dragPx = 120f, velocityPxPerSec = 100f, current = 2, lastIndex = 2,
            thresholdPx = 96f, flickMinPx = 52f, flickVelocityPxPerSec = 750f,
        )
        assertEquals("deliberate swipe right should return to previous step", -1, prev)

        val flick = resolveMathStepSwipeDelta(
            dragPx = -60f, velocityPxPerSec = -850f, current = 1, lastIndex = 2,
            thresholdPx = 96f, flickMinPx = 52f, flickVelocityPxPerSec = 750f,
        )
        assertEquals("fast flick past min drag should advance", 1, flick)

        val reversedFlick = resolveMathStepSwipeDelta(
            dragPx = -60f, velocityPxPerSec = 900f, current = 1, lastIndex = 2,
            thresholdPx = 96f, flickMinPx = 52f, flickVelocityPxPerSec = 750f,
        )
        assertEquals("flick reversing back toward origin must not switch step", 0, reversedFlick)

        val shortDrag = resolveMathStepSwipeDelta(
            dragPx = -65f, velocityPxPerSec = -250f, current = 0, lastIndex = 2,
            thresholdPx = 96f, flickMinPx = 52f, flickVelocityPxPerSec = 750f,
        )
        assertEquals("modest slow drag should not switch step", 0, shortDrag)

        val blockedStart = resolveMathStepSwipeDelta(
            dragPx = 140f, velocityPxPerSec = 900f, current = 0, lastIndex = 2,
            thresholdPx = 96f, flickMinPx = 52f, flickVelocityPxPerSec = 750f,
        )
        assertEquals("swipe right on first step must stay", 0, blockedStart)

        val blockedEnd = resolveMathStepSwipeDelta(
            dragPx = -140f, velocityPxPerSec = -900f, current = 2, lastIndex = 2,
            thresholdPx = 96f, flickMinPx = 52f, flickVelocityPxPerSec = 750f,
        )
        assertEquals("swipe left on last step must stay", 0, blockedEnd)

        val rubberStart = clampMathStepDragOffset(
            rawDragPx = 160f, current = 0, lastIndex = 2, maxDragPx = 220f, boundaryMaxPx = 28f,
        )
        assertEquals("boundary pull should be clamped to boundaryMaxPx", 28f, rubberStart)

        val normalDrag = clampMathStepDragOffset(
            rawDragPx = -80f, current = 0, lastIndex = 2, maxDragPx = 220f, boundaryMaxPx = 28f,
        )
        assertEquals("normal drag inside bounds should follow finger", -80f, normalDrag)
    }

    @Test
    fun streamingCompletedPrefixHoldsIncompleteBlocksAndRendersClosedOnes() {
        val partialHeading = extractCompletedMathStepsStream("## ステ")
        assertEquals("", partialHeading.completedText)
        assertEquals("heading", partialHeading.pendingKind)
        assertTrue(shouldHoldMathStepsWaiting("## ステ", expected = true))

        val unclosedSvg = """
            ## ステップ 1 整理する
            ### 説明
            まず、条件を確認します。
            ```mathsvg
            <svg viewBox="0 0 100 60"><rect x="0"
        """.trimIndent()
        val svgHeld = extractCompletedMathStepsStream(unclosedSvg)
        assertTrue(svgHeld.completedText.contains("まず、条件を確認します。"))
        assertFalse(svgHeld.completedText.contains("<svg"))
        assertEquals("mathsvg", svgHeld.pendingKind)

        val closedSvg = "$unclosedSvg width=\"40\" height=\"40\"/></svg>\n```\n"
        val svgDone = extractCompletedMathStepsStream(closedSvg)
        assertTrue(svgDone.completedText.contains("<svg"))
        assertEquals("", svgDone.pendingKind)

        val unclosedDisplayMath = "## ステップ 1 計算\n### ノートに書く式\n$$\nx^2 + 2x"
        val mathHeld = extractCompletedMathStepsStream(unclosedDisplayMath)
        assertFalse(mathHeld.completedText.contains("x^2 + 2x"))
        assertEquals("math", mathHeld.pendingKind)

        val simplifyPreview = extractMathStepsSimplifyPreview(
            "## ステップ 1 やさしく整理\n### 説明\nゆっくり確認します。\n## ステップ 2 次へ\n### 説明\n```mathsvg\n<svg"
        )
        assertEquals(2, simplifyPreview.partCount)
        assertTrue(simplifyPreview.body.contains("ゆっくり確認します。"))
        assertEquals("", simplifyPreview.pendingKind)
    }

    @Test
    fun mathStepsStatePreservesSimplifySourceId() {
        val parsed = MathStepsState.parse(
            JSONObject("""{"current":1,"max_reached":2,"simplify_source_id":77,"expanded":{"0":[{"title":"t","body":"b","depth":1}]}}""")
        )
        assertEquals(77, parsed?.simplifySourceId)
        assertEquals(77, parsed?.toJson()?.optInt("simplify_source_id"))

        val plain = MathStepsState.parse(JSONObject("""{"current":0,"max_reached":0}"""))
        assertNull(plain?.simplifySourceId)
        assertFalse(plain?.toJson()?.has("simplify_source_id") == true)
    }
}
