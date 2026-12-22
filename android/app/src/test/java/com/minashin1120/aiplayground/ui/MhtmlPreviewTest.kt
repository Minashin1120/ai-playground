package com.minashin1120.aiplayground.ui

import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Base64

class MhtmlPreviewTest {

    @Test
    fun detectsMhtmlFilesByExtensionOrMime() {
        assertTrue(isMhtmlFile("page.mhtml"))
        assertTrue(isMhtmlFile("page.MHT?download=1"))
        assertTrue(isMhtmlFile("archive", ext = "mhtml"))
        assertTrue(isMhtmlFile("archive", mime = "multipart/related; boundary=abc"))
        assertFalse(isMhtmlFile("notes.txt"))
        assertFalse(isMhtmlFile("index.html", mime = "text/html"))
    }

    @Test
    fun rendersSanitizedHtmlWithInlinedResources() {
        val pngBase64 = Base64.getEncoder().encodeToString(byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47))
        val mhtml = """
            From: <Saved by Blink>
            Subject: Sample Page
            MIME-Version: 1.0
            Content-Type: multipart/related; boundary="BOUND"

            --BOUND
            Content-Type: text/html; charset=utf-8
            Content-Location: https://example.com/index.html

            <!doctype html><html><head><title>Sample</title><link rel="stylesheet" href="https://example.com/style.css"></head>
            <body><h1>Hello MHTML</h1><img src="cid:img1"><script>alert(1)</script><a href="javascript:alert(2)" onclick="alert(3)">Link</a></body></html>
            --BOUND
            Content-Type: text/css; charset=utf-8
            Content-Location: https://example.com/style.css

            body { color: rgb(1, 2, 3); }
            --BOUND
            Content-Type: image/png
            Content-ID: <img1>
            Content-Transfer-Encoding: base64

            $pngBase64
            --BOUND--
        """.trimIndent().toByteArray(Charsets.UTF_8)

        val rendered = buildMhtmlPreviewHtml(mhtml)
        assertNotNull(rendered)
        val html = rendered!!
        assertTrue(html.contains("Hello MHTML"))
        assertTrue(html.contains("color: rgb(1, 2, 3)"))
        assertTrue(html.contains("data:image/png;base64,$pngBase64"))
        assertTrue(html.contains("Content-Security-Policy"))
        assertFalse(html.contains("<script"))
        assertFalse(html.contains("onclick="))
        assertFalse(html.contains("javascript:"))
    }

    @Test
    fun handlesEmptyBytesAndPlainTextFallback() {
        assertNull(buildMhtmlPreviewHtml(ByteArray(0)))

        val plainMhtml = """
            Subject: Plain
            MIME-Version: 1.0
            Content-Type: text/plain; charset=utf-8

            <script>not html</script>
        """.trimIndent().toByteArray(Charsets.UTF_8)
        val rendered = buildMhtmlPreviewHtml(plainMhtml)!!
        assertTrue(rendered.contains("&lt;script&gt;not html&lt;/script&gt;"))
        assertFalse(rendered.contains("<script>"))
    }
}
