package com.minashin1120.aiplayground.ui

import org.junit.Assert.*
import org.junit.Test

class MarkdownTextTest {
    @Test fun doubledMathDelimitersRemainMathInsideParagraphsAndLists() {
        val colors = markdownColorsFor(webPalette(light = false, themeColor = null))
        val parsed = parseInlineMarkdown("式 \\\\(x^2\\\\) と \\\\(y\\\\)", colors)
        assertEquals(listOf("x^2", "y"), parsed.math.map { it.tex })
    }

    @Test fun quoteBarTextParsesInlineMarkdownAndMath() {
        val colors = markdownColorsFor(webPalette(light = false, themeColor = null))
        val parsed = parseInlineMarkdown("**強調** と `code` と \\\\(x^2\\\\)", colors)
        assertTrue(parsed.text.text.contains("強調"))
        assertFalse(parsed.text.text.contains("**"))
        assertFalse(parsed.text.text.contains("`code`"))
        assertEquals(listOf("x^2"), parsed.math.map { it.tex })
    }

    @Test fun parsesHeadingsQuotesListsAndCodeWithoutExecutingMarkup() {
        val blocks = parseMarkdownBlocks("""# 見出し

> 引用
- 項目

```kotlin
println("安全")
```
""")
        assertEquals(MarkdownBlock.Heading(1, "見出し"), blocks[0])
        val quote = blocks[1] as MarkdownBlock.Quote
        assertEquals(listOf(MarkdownBlock.Paragraph("引用")), quote.blocks)
        val list = blocks[2] as MarkdownBlock.ListBlock
        assertFalse(list.ordered)
        assertEquals(listOf(MarkdownBlock.Paragraph("項目")), list.items.single().blocks)
        val code = blocks[3] as MarkdownBlock.Code
        assertEquals("kotlin", code.language)
        assertEquals("println(\"安全\")", code.text)
    }

    @Test fun orderedListsKeepNumbersAndNestedItems() {
        val blocks = parseMarkdownBlocks("""1. 軽量です
2. `suspend` 関数
   - 入れ子の項目
3. 構造化
""")
        val list = blocks.single() as MarkdownBlock.ListBlock
        assertTrue(list.ordered)
        assertEquals(1, list.start)
        assertEquals(3, list.items.size)
        val nested = list.items[1].blocks[1] as MarkdownBlock.ListBlock
        assertEquals(listOf(MarkdownBlock.Paragraph("入れ子の項目")), nested.items.single().blocks)
        assertEquals(5, (parseMarkdownBlocks("5. five\n6. six").single() as MarkdownBlock.ListBlock).start)
    }

    @Test fun multiLineQuotesFormOneBlock() {
        val quote = parseMarkdownBlocks("> 1行目\n> 2行目").single() as MarkdownBlock.Quote
        assertEquals(listOf(MarkdownBlock.Paragraph("1行目\n2行目")), quote.blocks)
    }

    @Test fun taskItemsAreRecognised() {
        val list = parseMarkdownBlocks("- [x] done\n- [ ] todo").single() as MarkdownBlock.ListBlock
        assertEquals(listOf(true, false), list.items.map { it.checked })
    }

    @Test fun chatErrorBecomesAnErrorBoxAndPyexecIsHidden() {
        val blocks = parseMarkdownBlocks("本文\n\n```pyexec\n{\"code\":\"1\"}\n```\n\n```chat_error\nrate_limit\n```")
        assertEquals(listOf(MarkdownBlock.Paragraph("本文"), MarkdownBlock.ChatError("rate_limit")), blocks)
    }

    @Test fun unclosedFenceRemainsABoundedCodeBlock() {
        val blocks = parseMarkdownBlocks("```text\n<not-html>")
        assertEquals("<not-html>", (blocks.single() as MarkdownBlock.Code).text)
    }

    @Test fun onlyAbsoluteHttpLinksAreAllowed() {
        assertEquals("https://example.com/docs", safeWebUrl("https://example.com/docs"))
        assertNull(safeWebUrl("javascript:alert(1)"))
        assertNull(safeWebUrl("https:///missing-host"))
    }

    @Test fun linksFollowWebHrefs() {
        assertEquals("https://example.com/a", markdownLinkTarget(" https://example.com/a "))
        assertEquals("mailto:someone@example.com", markdownLinkTarget("mailto:someone@example.com"))
        assertEquals("tel:0120000000", markdownLinkTarget("tel:0120000000"))
        assertEquals("https://example.com/b", markdownLinkTarget("//example.com/b"))
        assertTrue(markdownLinkTarget("/help")!!.endsWith("/help"))
        assertNull(markdownLinkTarget("javascript:alert(1)"))
        assertNull(markdownLinkTarget("mailto:"))
        assertNull(markdownLinkTarget("#section"))
    }

    @Test fun tablesAreParsedIntoHeadersAndRows() {
        val blocks = parseMarkdownBlocks("""
| 名前 | 値 |
| --- | --- |
| a | 1 |
| b | 2 |
""")
        val table = blocks.single() as MarkdownBlock.Table
        assertEquals(listOf("名前", "値"), table.headers)
        assertEquals(listOf(listOf("a", "1"), listOf("b", "2")), table.rows)
    }

    @Test fun replyImagesAreCollectedForTheViewerInOrder() {
        val refs = markdownImageReferences("前 ![a](https://example.com/a.png) 中 ![b](http://example.com/b.png) ![c](https://example.com/c.jpg \"t\")")
        assertEquals(listOf("https://example.com/a.png", "https://example.com/c.jpg"), refs)
    }

    @Test fun displayMathIsCapturedAsItsOwnBlock() {
        val blocks = parseMarkdownBlocks("$$\nE = mc^2\n$$")
        val math = blocks.single() as MarkdownBlock.Math
        assertTrue(math.display)
        assertEquals("E = mc^2", math.tex)
        val bracketed = parseMarkdownBlocks("\\[a^2 + b^2 = c^2\\]")
        assertTrue((bracketed.single() as MarkdownBlock.Math).display)
    }

    @Test fun displayMathInsideAParagraphRendersOnItsOwnCenteredLine() {
        val colors = markdownColorsFor(webPalette(light = false, themeColor = null))
        val source = "例: \\( E = mc^2 \\) や公式 $$ x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a} $$ など、\\[a^2\\] も"
        val parsed = parseInlineMarkdown(source, colors).text
        assertEquals("例: E = mc² や公式 x = (-b ± √(b² - 4ac))/(2a) など、a² も", parsed.text)
        val centered = parsed.paragraphStyles.filter { it.item.textAlign == androidx.compose.ui.text.style.TextAlign.Center }
        assertEquals(listOf("x = (-b ± √(b² - 4ac))/(2a)", "a²"), centered.map { parsed.text.substring(it.start, it.end) })
        // An empty pair stays literal instead of producing a blank line.
        assertEquals("a $$$$ b", parseInlineMarkdown("a $$$$ b", colors).text.text)
    }

    @Test fun formulasBecomeMathJaxPlaceholdersOverTheirApproximation() {
        val colors = markdownColorsFor(webPalette(light = false, themeColor = null))
        val parsed = parseInlineMarkdown("面積 \\(\\pi r^2\\) と \$x_1\$ と \$\$\\int_0^1 x\\,dx\$\$ と `\$y\$`", colors)
        assertEquals(
            listOf("\\pi r^2" to false, "x_1" to false, "\\int_0^1 x\\,dx" to true),
            parsed.math.map { it.tex to it.display },
        )
        assertEquals(parsed.math.map { it.id }.distinct().size, parsed.math.size)
        // Each placeholder starts where its approximation does, so a failed MathJax shows the text in place.
        parsed.math.forEach { item ->
            val approximation = latexToDisplay(item.tex)
            assertEquals(approximation, parsed.text.text.substring(item.start, item.start + approximation.length))
        }
        // Code spans keep their dollar signs as text.
        assertTrue(parsed.text.text.contains("\$y\$"))
        // Like Web, a full-width closing parenthesis from the model still ends the formula.
        val fullWidth = parseInlineMarkdown("「\\(b_n\\）」に置き換える", colors)
        assertEquals(listOf("b_n"), fullWidth.math.map { it.tex })
    }

    @Test fun typesetFormulasBecomeOneTokenThatCopiesTheApproximation() {
        val colors = markdownColorsFor(webPalette(light = false, themeColor = null))
        val parsed = parseInlineMarkdown("項 \\(a_{n+1}\\) に `code` と **\\(6n^2\\)** を足す", colors)
        val (first, second) = parsed.math
        val tokens = parsed.withMathTokens(setOf(first.id, second.id))
        // Each typeset formula is one character, still under its placeholder, and copying restores the text.
        assertEquals(parsed.text.text, MathCopyText.restore(tokens.text.text))
        tokens.math.forEach { item ->
            val annotation = tokens.text.getStringAnnotations(item.start, item.start + 1).single()
            assertEquals(item.id, annotation.item)
            assertEquals(1, tokens.text.text.codePointCount(annotation.start, annotation.end))
        }
        // The code chip moves with the text before it.
        fun chip(markdown: InlineMarkdown) = markdown.codeRanges.single().let { markdown.text.text.substring(it.first, it.last + 1) }
        assertEquals("\u2060code\u2060", chip(parsed))
        assertEquals(chip(parsed), chip(tokens))
        // A formula still loading keeps its approximation as text.
        val partial = parsed.withMathTokens(setOf(second.id))
        assertEquals(first.alternate, partial.text.text.substring(partial.math[0].start, partial.math[0].start + first.alternate.length))
        assertEquals(parsed, parsed.withMathTokens(emptySet()))
    }

    @Test fun typesettingAtParagraphBoundariesDoesNotLeaveEmptyPlaceholders() {
        val colors = markdownColorsFor(webPalette(light = false, themeColor = null))
        for (source in listOf("\\(x\\)", "\\(x\\) text", "text \\(x\\)", "\\(x\\)\\(y\\)", "**\\(x\\)** と `code`")) {
            val parsed = parseInlineMarkdown(source, colors)
            // Loading/failed formulas are ordinary text, without stale inline annotations.
            assertTrue(parsed.text.getStringAnnotations(0, parsed.text.length).none { annotation ->
                parsed.math.any { it.id == annotation.item }
            })
            for (ready in listOf(parsed.math.map { it.id }.toSet(), setOf(parsed.math.first().id))) {
                val rendered = parsed.withMathTokens(ready)
                val placeholders = rendered.text.getStringAnnotations(0, rendered.text.length)
                    .filter { annotation -> parsed.math.any { it.id == annotation.item } }
                assertEquals(source, ready.size, placeholders.size)
                assertTrue(source, placeholders.all { it.start < it.end })
                assertEquals(parsed.text.text, MathCopyText.restore(rendered.text.text))
            }
        }
    }

    @Test fun environmentsOutsideDelimitersAreDisplayMathLikeWeb() {
        val colors = markdownColorsFor(webPalette(light = false, themeColor = null))
        val source = "次の式:\n\\begin{align}\na &= b \\\\\nc &= d\n\\end{align}\n以上"
        val parsed = parseInlineMarkdown(source, colors)
        val math = parsed.math.single()
        assertTrue(math.display)
        assertEquals("\\begin{align}\na &= b \\\\\nc &= d\n\\end{align}", math.tex)
        assertTrue(parsed.text.text.endsWith("以上"))
        // An unclosed environment stays text.
        assertTrue(parseInlineMarkdown("\\begin{align} a", colors).math.isEmpty())
    }

    @Test fun attachmentsAndHttpsImagesBecomeImageBlocks() {
        val blocks = parseMarkdownBlocks("![図](/files/123/pic.png)")
        assertEquals(MarkdownBlock.Image("123/pic.png", "図"), blocks.single())
        // Web shows images on other sites with <img>; plain http stays text (the site is https only).
        assertEquals(MarkdownBlock.Image("https://example.org/a.png", "x"), parseMarkdownBlocks("![x](https://example.org/a.png \"t\")").single())
        assertTrue(parseMarkdownBlocks("![x](http://example.org/a.png)").single() is MarkdownBlock.Paragraph)
    }

    @Test fun rawHtmlFollowsTheSanitizedWebRendering() {
        val colors = markdownColorsFor(webPalette(light = false, themeColor = null))
        assertEquals("a\nb", parseInlineMarkdown("a<br>b", colors).text.text)
        val bold = parseInlineMarkdown("x <b>太字</b> y", colors).text
        assertEquals("x 太字 y", bold.text)
        assertTrue(bold.spanStyles.any { it.item.fontWeight == androidx.compose.ui.text.font.FontWeight.Bold })
        assertEquals("H2O", parseInlineMarkdown("H<sub>2</sub>O", colors).text.text)
        assertEquals("前後", parseInlineMarkdown("前<script>alert(1)</script>後", colors).text.text)
        assertEquals("考えた", parseInlineMarkdown("<think>考えた</think>", colors).text.text)
        assertEquals("a < b", parseInlineMarkdown("a < b", colors).text.text)
        val link = parseInlineMarkdown("<a href=\"https://example.org\">site</a>", colors).text
        assertEquals("site", link.text)
        assertEquals(1, link.getLinkAnnotations(0, link.length).size)
        assertEquals(1, parseInlineMarkdown("<a href=\"javascript:alert(1)\">x</a>", colors).text.text.length)
        val blocks = parseMarkdownBlocks("前\n<svg viewBox=\"0 0 10 10\">\n<rect width=\"10\" height=\"10\"/>\n</svg>\n後\n<hr>")
        assertEquals(MarkdownBlock.Paragraph("前"), blocks[0])
        assertTrue(blocks[1] is MarkdownBlock.Svg)
        assertEquals(MarkdownBlock.Paragraph("後"), blocks[2])
        assertEquals(MarkdownBlock.Rule, blocks[3])
    }

    @Test fun closedSvgFencesAreDrawnAboveTheCode() {
        val svg = "<svg viewBox=\"0 0 10 10\"><rect width=\"10\" height=\"10\"/></svg>"
        assertEquals(
            listOf(MarkdownBlock.Svg(svg, fromCode = true), MarkdownBlock.Code("svg", svg)),
            parseMarkdownBlocks("```svg\n$svg\n```"),
        )
        // Still streaming: the open fence stays code only.
        assertEquals(listOf(MarkdownBlock.Code("svg", svg)), parseMarkdownBlocks("```svg\n$svg"))
        val prolog = "<?xml version=\"1.0\"?>\n$svg"
        assertEquals(prolog, renderableSvgCode("xml", prolog))
        assertEquals(null, renderableSvgCode("xml", "<root/>"))
        assertEquals(null, renderableSvgCode("python", svg))
        assertEquals(null, renderableSvgCode("svg", "<svg viewBox=\"0 0 1 1\"><rect"))
    }

    @Test fun rawDetailsAndTablesFollowTheBrowser() {
        assertEquals(
            MarkdownBlock.Details("詳しく", listOf(MarkdownBlock.Paragraph("本文です")), open = false),
            parseMarkdownBlocks("<details>\n<summary>詳しく</summary>\n\n本文です\n</details>").single(),
        )
        assertTrue((parseMarkdownBlocks("<details open><summary>s</summary>x</details>").single() as MarkdownBlock.Details).open)
        assertEquals(
            listOf(MarkdownBlock.Paragraph("前"), MarkdownBlock.Table(listOf("名前", "値"), listOf(listOf("a", "<b>1</b>"))), MarkdownBlock.Paragraph("後")),
            parseMarkdownBlocks("前\n<table>\n<tr><th>名前</th><th>値</th></tr>\n<tr><td>a</td><td><b>1</b></td></tr>\n</table>\n後"),
        )
        assertEquals(MarkdownBlock.Table(emptyList(), listOf(listOf("x"))), parseMarkdownBlocks("<table><tr><td>x</td></tr></table>").single())
    }

    @Test fun setextHeadingsAndRules() {
        assertEquals(MarkdownBlock.Heading(1, "Title"), parseMarkdownBlocks("Title\n===").single())
        assertEquals(MarkdownBlock.Rule, parseMarkdownBlocks("***").single())
    }

    @Test fun codeDownloadNamesFollowWeb() {
        assertEquals("code.kt", codeDownloadName("kotlin"))
        assertEquals("code.py", codeDownloadName("Python"))
        assertEquals("code.txt", codeDownloadName(""))
        assertEquals("Dockerfile", codeDownloadName("dockerfile"))
        assertEquals("code.txt", codeDownloadName("objective-c"))
        assertEquals("code.vue", codeDownloadName("vue"))
    }

    @Test fun tableColumnsStretchLikeAnAutoLayoutTable() {
        assertArrayEquals(intArrayOf(100, 200), tableColumnWidths(intArrayOf(10, 20), intArrayOf(50, 100), 300))
        val shrunk = tableColumnWidths(intArrayOf(40, 40), intArrayOf(200, 200), 200)
        assertEquals(200, shrunk.sum())
        assertArrayEquals(intArrayOf(80, 90), tableColumnWidths(intArrayOf(80, 90), intArrayOf(300, 300), 100))
    }

    @Test fun serverAudioTagBecomesAnInlinePlayer() {
        val blocks = parseMarkdownBlocks("読み上げです。\n\n<audio controls src=\"/files/7/speech_1_ab.wav\" class=\"w-full mt-2\"></audio>\n")
        assertEquals(MarkdownBlock.Paragraph("読み上げです。"), blocks[0])
        assertEquals(MarkdownBlock.Audio("/files/7/speech_1_ab.wav"), blocks[1])
        assertEquals(2, blocks.size)
        assertEquals("/files/7/a.mp3?x=1&y=2", parseHtmlAudioSource("<audio controls><source src='/files/7/a.mp3?x=1&amp;y=2' type=\"audio/mpeg\"></audio>"))
        assertNull(parseHtmlAudioSource("<audio controls></audio>"))
        // An audio tag without a source is dropped; an unclosed one does not swallow the text after it.
        assertEquals(listOf(MarkdownBlock.Paragraph("後ろ")), parseMarkdownBlocks("<audio controls>\n\n後ろ"))
    }

    @Test fun audioTimeUsesMinutesAndSeconds() {
        assertEquals("0:00", formatAudioTime(-5))
        assertEquals("0:59", formatAudioTime(59_999))
        assertEquals("2:05", formatAudioTime(125_000))
    }

    @Test fun createdAndEditedFileLinksBecomeFileCards() {
        val created = parseMarkdownBlocks(
            "修正しました。\n\n📄 **ファイルを作成しました:** [志望理由書_修正版.docx](/files/1/doc_123.docx)\n",
        )
        assertEquals(2, created.size)
        assertEquals(MarkdownBlock.Paragraph("修正しました。"), created[0])
        assertEquals(
            MarkdownBlock.FileCard("1/doc_123.docx", "志望理由書_修正版.docx", "ファイルを作成しました"),
            created[1],
        )

        val edited = parseMarkdownBlocks("📄 **ファイルを編集しました:** [report.xlsx](/files/2/rep_9.xlsx)")
        assertEquals(
            listOf(MarkdownBlock.FileCard("2/rep_9.xlsx", "report.xlsx", "ファイルを編集しました")),
            edited,
        )

        val standalone = parseMarkdownBlocks("[memo.pdf](/files/3/memo.pdf)")
        assertEquals(
            listOf(MarkdownBlock.FileCard("3/memo.pdf", "memo.pdf", "")),
            standalone,
        )

        val external = parseMarkdownBlocks("[Example](https://example.com/file.docx)")
        assertEquals(listOf(MarkdownBlock.Paragraph("[Example](https://example.com/file.docx)")), external)

        val image = parseMarkdownBlocks("![図](/files/1/fig.png)")
        assertEquals(listOf(MarkdownBlock.Image("1/fig.png", "図")), image)
    }

    @Test fun appFileLinkReferenceMatchesOnlyServerFiles() {
        assertEquals("1/doc.docx", appFileLinkReference("/files/1/doc.docx"))
        assertNull(appFileLinkReference("/help"))
        assertNull(appFileLinkReference("https://example.com/files/1/doc.docx"))
    }

    @Test fun imageSyntaxInsideCodeOrEscapedStaysText() {
        val blocks = parseMarkdownBlocks("- `![Alt text](image-url)` Image\n- ``![x](https://example.org/a.png)``\n- \\![y](https://example.org/b.png)")
        val list = blocks.single() as MarkdownBlock.ListBlock
        assertEquals(3, list.items.size)
        list.items.forEach { item ->
            assertTrue(item.blocks.single() is MarkdownBlock.Paragraph)
        }
        assertTrue(markdownImageReferences("- `![Alt text](image-url)`\n```\n![z](https://example.org/c.png)\n```").isEmpty())

        val colors = markdownColorsFor(webPalette(light = false, themeColor = null))
        val inline = parseInlineMarkdown("HTML: `<details><summary>More</summary>Hidden text</details>`", colors)
        assertFalse(inline.text.text.substring(inline.codeRanges.single().first, inline.codeRanges.single().last + 1).startsWith(" "))
    }

    @Test fun footnotesAreExtractedAndReferencedOutsideCode() {
        val blocks = parseMarkdownBlocks("脚注の例です。[^1]\n\n`[^1]` はそのまま。\n\n[^1]: これが脚注です。")
        assertEquals(3, blocks.size)
        val footnotes = blocks.last() as MarkdownBlock.Footnotes
        assertEquals(listOf(FootnoteItem(1, "1", "これが脚注です。")), footnotes.items)

        val colors = markdownColorsFor(webPalette(light = false, themeColor = null))
        val inline = parseInlineMarkdown("脚注の例です。[^1] と `[^1]`", colors, mapOf("1" to 1))
        assertTrue(inline.text.text.contains("[1]"))
        assertTrue(inline.text.text.contains("[^1]"))
    }
}
