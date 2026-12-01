package com.minashin1120.aiplayground.ui

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.ByteArrayOutputStream
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class OfficeDocumentPreviewTest {
    private fun zipOf(vararg entries: Pair<String, String>): ByteArray {
        val out = ByteArrayOutputStream()
        ZipOutputStream(out).use { zip ->
            entries.forEach { (name, content) ->
                zip.putNextEntry(ZipEntry(name))
                zip.write(content.toByteArray(Charsets.UTF_8))
                zip.closeEntry()
            }
        }
        return out.toByteArray()
    }

    @Test fun detectsOfficeFormatsFromNameExtAndMime() {
        assertEquals("docx", officeDocumentFormat("志望理由書_修正版.docx"))
        assertEquals("xlsx", officeDocumentFormat("sheet.XLSX"))
        assertEquals("xlsx", officeDocumentFormat("macro.xlsm"))
        assertEquals("pptx", officeDocumentFormat("deck.pptx"))
        assertEquals("docx", officeDocumentFormat("document", ext = "docx"))
        assertEquals(
            "docx",
            officeDocumentFormat("noext", mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        )
        assertNull(officeDocumentFormat("report.pdf"))
        assertNull(officeDocumentFormat("readme.txt"))
    }

    @Test fun parsesDocxParagraphsStylesAndTables() {
        val docXml = """
            <?xml version="1.0" encoding="UTF-8" standalone="yes"?>
            <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
              <w:body>
                <w:p>
                  <w:pPr><w:pStyle w:val="Heading1"/><w:jc w:val="center"/></w:pPr>
                  <w:r><w:t>志望理由書</w:t></w:r>
                </w:p>
                <w:p>
                  <w:pPr><w:numPr><w:ilvl w:val="0"/></w:numPr></w:pPr>
                  <w:r>
                    <w:rPr>
                      <w:b/>
                      <w:i/>
                      <w:u w:val="single"/>
                      <w:color w:val="FF0000"/>
                      <w:highlight w:val="yellow"/>
                      <w:sz w:val="28"/>
                    </w:rPr>
                    <w:t>強調された項目</w:t>
                  </w:r>
                </w:p>
                <w:tbl>
                  <w:tr>
                    <w:tc><w:p><w:r><w:t>項目</w:t></w:r></w:p></w:tc>
                    <w:tc><w:p><w:r><w:t>内容</w:t></w:r></w:p></w:tc>
                  </w:tr>
                  <w:tr>
                    <w:tc><w:p><w:r><w:t>氏名</w:t></w:r></w:p></w:tc>
                    <w:tc><w:p><w:r><w:t>山田太郎</w:t></w:r></w:p></w:tc>
                  </w:tr>
                </w:tbl>
              </w:body>
            </w:document>
        """.trimIndent()
        val parsed = parseDocxDocument(zipOf("word/document.xml" to docXml))
        assertEquals(3, parsed.blocks.size)

        val heading = parsed.blocks[0] as DocxBlock.Paragraph
        assertEquals(1, heading.headingLevel)
        assertEquals(DocxAlignment.CENTER, heading.alignment)
        assertEquals("志望理由書", heading.runs.single().text)

        val bullet = parsed.blocks[1] as DocxBlock.Paragraph
        assertTrue(bullet.isBullet)
        val run = bullet.runs.single()
        assertEquals("強調された項目", run.text)
        assertTrue(run.bold)
        assertTrue(run.italic)
        assertTrue(run.underline)
        assertEquals("FF0000", run.colorHex)
        assertEquals("yellow", run.highlight)
        assertEquals(14f, run.fontSizeSp!!, 0.01f)

        val table = parsed.blocks[2] as DocxBlock.Table
        assertEquals(listOf(listOf("項目", "内容"), listOf("氏名", "山田太郎")), table.rows)
    }

    @Test fun parsesXlsxWorkbookWithSheetNamesAndSparseColumns() {
        val workbookXml = """
            <workbook><sheets><sheet name="集計" sheetId="1"/></sheets></workbook>
        """.trimIndent()
        val sharedStringsXml = """
            <sst><si><t>品目</t></si><si><t>合計</t></si></sst>
        """.trimIndent()
        val sheet1Xml = """
            <worksheet><sheetData>
              <row r="1">
                <c r="A1" t="s"><v>0</v></c>
                <c r="C1" t="s"><v>1</v></c>
              </row>
              <row r="2">
                <c r="A2"><v>10</v></c>
                <c r="C2"><v>20</v></c>
              </row>
            </sheetData></worksheet>
        """.trimIndent()
        val wb = parseXlsxWorkbook(
            zipOf(
                "xl/workbook.xml" to workbookXml,
                "xl/sharedStrings.xml" to sharedStringsXml,
                "xl/worksheets/sheet1.xml" to sheet1Xml,
            ),
        )
        assertEquals(1, wb.sheets.size)
        assertEquals("集計", wb.sheets[0].name)
        assertEquals(listOf(listOf("品目", "", "合計"), listOf("10", "", "20")), wb.sheets[0].rows)
    }

    @Test fun parsesPptxSlidesInNumericOrder() {
        val slide2 = """<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:p><a:r><a:t>2枚目</a:t></a:r></a:p></p:sld>"""
        val slide1 = """<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:p><a:r><a:t>タイトル</a:t></a:r></a:p><a:p><a:r><a:t>本文</a:t></a:r></a:p></p:sld>"""
        val pres = parsePptxPresentation(
            zipOf(
                "ppt/slides/slide2.xml" to slide2,
                "ppt/slides/slide1.xml" to slide1,
            ),
        )
        assertEquals(listOf(1, 2), pres.slides.map { it.number })
        assertEquals(listOf("タイトル", "本文"), pres.slides[0].paragraphs)
        assertEquals(listOf("2枚目"), pres.slides[1].paragraphs)
    }
}
