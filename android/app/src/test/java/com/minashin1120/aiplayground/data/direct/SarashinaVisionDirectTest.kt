package com.minashin1120.aiplayground.data.direct

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.io.ByteArrayOutputStream
import java.util.Base64

@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35])
class SarashinaVisionDirectTest {
    private val http = DirectHttp(allowedHosts = emptySet(), allowCleartextLocalhost = true)

    @Suppress("DEPRECATION")
    private fun encodeImage(width: Int, height: Int, format: Bitmap.CompressFormat): ByteArray {
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        bitmap.eraseColor(Color.rgb(32, 120, 210))
        val out = ByteArrayOutputStream()
        assertTrue(bitmap.compress(format, 90, out))
        bitmap.recycle()
        return out.toByteArray()
    }

    private fun sarashinaEngine(): ChatCompletionsDirect =
        DirectRouter(http).route("sarashina3.2v-nano-thinking", "chat")!!.engine as ChatCompletionsDirect

    @Suppress("DEPRECATION")
    @Test fun webpImageIsConvertedToPngDataUrlAndEmptyPromptOmitsTextPart() {
        val webp = encodeImage(300, 300, Bitmap.CompressFormat.WEBP)
        val turns = listOf(
            DirectTurn("user", "", listOf(DirectAttachment("photo.webp", "image/webp", webp))),
        )
        val payload = sarashinaEngine().buildPayload(
            DirectRequest("sarashina3.2v-nano-thinking", "secret-key", "", turns, JSONObject()),
        )
        val parts = payload.getJSONArray("messages").getJSONObject(0).getJSONArray("content")
        assertEquals(1, parts.length())
        val imagePart = parts.getJSONObject(0)
        assertEquals("image_url", imagePart.getString("type"))
        val url = imagePart.getJSONObject("image_url").getString("url")
        assertTrue(url.startsWith("data:image/png;base64,"))
        val decodedBytes = Base64.getDecoder().decode(url.removePrefix("data:image/png;base64,"))
        val decoded = BitmapFactory.decodeByteArray(decodedBytes, 0, decodedBytes.size)
        assertNotNull(decoded)
        assertEquals(300, decoded!!.width)
        assertEquals(300, decoded.height)
        decoded.recycle()
    }

    @Test fun validJpegIsSentUnchangedWithNormalizedMime() {
        val jpeg = encodeImage(320, 240, Bitmap.CompressFormat.JPEG)
        val turns = listOf(
            DirectTurn("user", "説明して", listOf(DirectAttachment("photo.jpg", "image/jpg", jpeg))),
        )
        val payload = sarashinaEngine().buildPayload(
            DirectRequest("sarashina3.2v-nano-thinking", "secret-key", "", turns, JSONObject()),
        )
        val parts = payload.getJSONArray("messages").getJSONObject(0).getJSONArray("content")
        assertEquals(2, parts.length())
        assertEquals("text", parts.getJSONObject(0).getString("type"))
        assertEquals("説明して", parts.getJSONObject(0).getString("text"))
        val url = parts.getJSONObject(1).getJSONObject("image_url").getString("url")
        assertTrue(url.startsWith("data:image/jpeg;base64,"))
        val decodedBytes = Base64.getDecoder().decode(url.removePrefix("data:image/jpeg;base64,"))
        assertArrayEquals(jpeg, decodedBytes)
    }

    @Test fun oversizedImageIsScaledDownWithinMaxPixels() {
        val large = encodeImage(2000, 1500, Bitmap.CompressFormat.JPEG)
        val turns = listOf(
            DirectTurn("user", "確認", listOf(DirectAttachment("large.jpg", "image/jpeg", large))),
        )
        val payload = sarashinaEngine().buildPayload(
            DirectRequest("sarashina3.2v-nano-thinking", "secret-key", "", turns, JSONObject()),
        )
        val parts = payload.getJSONArray("messages").getJSONObject(0).getJSONArray("content")
        val url = parts.getJSONObject(1).getJSONObject("image_url").getString("url")
        assertTrue(url.startsWith("data:image/jpeg;base64,"))
        val decodedBytes = Base64.getDecoder().decode(url.removePrefix("data:image/jpeg;base64,"))
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(decodedBytes, 0, decodedBytes.size, bounds)
        val pixels = bounds.outWidth.toLong() * bounds.outHeight.toLong()
        assertTrue("expected pixels in 50176..2304000, got ${bounds.outWidth}x${bounds.outHeight}",
            pixels in 50_176L..2_304_000L)
    }

    @Test fun tooSmallImageFailsWithJapaneseValidationError() {
        val small = encodeImage(100, 100, Bitmap.CompressFormat.PNG)
        val turns = listOf(
            DirectTurn("user", "確認", listOf(DirectAttachment("tiny.png", "image/png", small))),
        )
        val error = runCatching {
            sarashinaEngine().buildPayload(
                DirectRequest("sarashina3.2v-nano-thinking", "secret-key", "", turns, JSONObject()),
            )
        }.exceptionOrNull()
        assertTrue("expected DirectApiException, got $error", error is DirectApiException)
        assertTrue(error!!.message!!.contains("50,176"))
    }

    @Test fun multipleImagesInLatestTurnAreRejectedAndHistoryImagesAreOmitted() {
        val img = encodeImage(256, 256, Bitmap.CompressFormat.PNG)
        val twoImages = listOf(
            DirectTurn(
                "user",
                "比較",
                listOf(
                    DirectAttachment("a.png", "image/png", img),
                    DirectAttachment("b.png", "image/png", img),
                ),
            ),
        )
        val multiError = runCatching {
            sarashinaEngine().buildPayload(
                DirectRequest("sarashina3.2v-nano-thinking", "secret-key", "", twoImages, JSONObject()),
            )
        }.exceptionOrNull()
        assertTrue("expected DirectApiException, got $multiError", multiError is DirectApiException)
        assertTrue(multiError!!.message!!.contains("1枚まで"))

        val withHistory = listOf(
            DirectTurn("user", "前の画像", listOf(DirectAttachment("old.png", "image/png", img))),
            DirectTurn("assistant", "見ました"),
            DirectTurn("user", "新しい画像", listOf(DirectAttachment("new.png", "image/png", img))),
        )
        val payload = sarashinaEngine().buildPayload(
            DirectRequest("sarashina3.2v-nano-thinking", "secret-key", "", withHistory, JSONObject()),
        )
        val messages = payload.getJSONArray("messages")
        assertEquals(3, messages.length())
        assertEquals("前の画像", messages.getJSONObject(0).getString("content"))
        val latestParts = messages.getJSONObject(2).getJSONArray("content")
        assertEquals(2, latestParts.length())
        assertEquals("image_url", latestParts.getJSONObject(1).getString("type"))
    }
}
