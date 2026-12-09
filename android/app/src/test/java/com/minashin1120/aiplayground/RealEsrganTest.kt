package com.minashin1120.aiplayground

import com.minashin1120.aiplayground.data.RealEsrganCatalog
import com.minashin1120.aiplayground.data.RealEsrganEngine
import com.minashin1120.aiplayground.data.RealEsrganException
import com.minashin1120.aiplayground.data.RealEsrganModelStore
import com.minashin1120.aiplayground.data.RealEsrganOptions
import com.minashin1120.aiplayground.data.StreamingPngEncoder
import com.minashin1120.aiplayground.data.StreamingRowResampler
import com.minashin1120.aiplayground.data.composerRules
import com.minashin1120.aiplayground.data.generationOptionsPayload
import com.minashin1120.aiplayground.data.generationPanels
import com.minashin1120.aiplayground.data.isLlmModel
import com.minashin1120.aiplayground.data.isRealEsrganModel
import com.minashin1120.aiplayground.data.modelApiProvider
import kotlinx.coroutines.runBlocking
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.security.MessageDigest
import java.util.Locale

class RealEsrganTest {
    @Test
    fun catalogHasAll5VerifiedModelsAndValidNormalization() {
        assertEquals(5, RealEsrganCatalog.MODELS.size)
        for (spec in RealEsrganCatalog.MODELS) {
            assertTrue("sha256 format invalid for ${spec.key}", spec.sha256.matches(Regex("^[0-9a-f]{64}$")))
            assertTrue("size invalid for ${spec.key}", spec.sizeBytes > 0L)
            assertTrue("url invalid for ${spec.key}", spec.url.startsWith("https://huggingface.co/"))
            assertTrue("netScale invalid for ${spec.key}", spec.netScale == 2 || spec.netScale == 4)
        }

        val defNorm = RealEsrganCatalog.normalizeOptions(RealEsrganOptions(model = "unknown", outscale = "99", denoise = 2.5f))
        assertEquals(RealEsrganCatalog.DEFAULT_MODEL, defNorm.model)
        assertEquals(RealEsrganCatalog.OUTSCALE_AUTO, defNorm.outscale)
        assertEquals(1.0f, defNorm.denoise, 1e-4f)
        assertEquals(4, RealEsrganCatalog.effectiveScale(defNorm))

        val x2Opts = RealEsrganOptions(model = "RealESRGAN_x2plus", outscale = "auto")
        assertEquals(2, RealEsrganCatalog.effectiveScale(x2Opts))
        assertEquals("photo_realesrgan_2x.png", RealEsrganCatalog.buildOutputFileName("photo.jpg", x2Opts))

        val anime2x = RealEsrganOptions(model = "RealESRGAN_x4plus_anime_6B", outscale = "2", computeMode = RealEsrganCatalog.COMPUTE_GPU_MAX)
        assertEquals(2, RealEsrganCatalog.effectiveScale(anime2x))
        assertTrue(RealEsrganCatalog.formatSummary(anime2x).contains("GPU最大"))
    }

    @Test
    fun tileConfigAndDimensionsMatchSpec() {
        for (tier in listOf("compact", "medium", "heavy")) {
            val stdTile = RealEsrganEngine.chooseTileSize(tier, gpuMax = false)
            val gpuTile = RealEsrganEngine.chooseTileSize(tier, gpuMax = true)
            assertEquals(0, stdTile % 16)
            assertEquals(0, gpuTile % 16)
            assertTrue(gpuTile >= stdTile)
        }

        val cfg = RealEsrganEngine.createTileConfig(w = 256, h = 256, netScale = 4, tileSize = 128)
        assertEquals(1024, cfg.yW)
        assertEquals(1024, cfg.yH)
        assertEquals(48, cfg.outputCrop)
        assertEquals(16, cfg.blendSize)
        assertEquals(416, cfg.outTileSize)

        RealEsrganEngine.validateDimensions(1, 1, 4)
        RealEsrganEngine.validateDimensions(8192, 8192, 4)
        for ((w, h, s) in listOf(Triple(0, 64, 4), Triple(64, 0, 4), Triple(-1, 64, 2), Triple(64, 64, 0))) {
            var threw = false
            try {
                RealEsrganEngine.validateDimensions(w, h, s)
            } catch (_: RealEsrganException) {
                threw = true
            }
            assertTrue("Expected RealEsrganException for ${w}x${h}@${s}x", threw)
        }
    }

    @Test
    fun streamingRowResamplerPreservesConstantColorAndRowCount() {
        val cases = listOf(
            intArrayOf(16, 16, 8, 8),
            intArrayOf(16, 16, 12, 12),
            intArrayOf(16, 16, 4, 4),
            intArrayOf(8, 8, 16, 16),
        )
        for (c in cases) {
            val srcW = c[0]
            val srcH = c[1]
            val dstW = c[2]
            val dstH = c[3]
            val resampler = StreamingRowResampler(srcW, srcH, dstW, dstH)
            val constRow = FloatArray(srcW * 3) { idx ->
                when (idx % 3) {
                    0 -> 0.25f
                    1 -> 0.5f
                    else -> 0.75f
                }
            }
            val emitted = mutableListOf<Int>()
            for (sy in 0 until srcH) {
                resampler.pushRow(sy, constRow, 0) { dy, outRow ->
                    emitted += dy
                    for (dx in 0 until dstW) {
                        assertEquals(0.25f, outRow[dx * 3], 1e-3f)
                        assertEquals(0.5f, outRow[dx * 3 + 1], 1e-3f)
                        assertEquals(0.75f, outRow[dx * 3 + 2], 1e-3f)
                    }
                }
            }
            assertEquals(dstH, emitted.size)
            assertEquals(dstH, resampler.emittedCount)
        }

        // Verify StreamingPngEncoder remains usable for RGB output
        val png = StreamingPngEncoder(width = 2, height = 2, hasAlpha = false).use { enc ->
            enc.writeRow(ByteArray(6))
            enc.writeRow(ByteArray(6))
            enc.finish()
        }
        assertTrue(png.size > 33)
    }

    @Test
    fun composerRulesAndGenerationPanelMatchWeb() {
        assertTrue(isRealEsrganModel("realesrgan"))
        assertFalse(isLlmModel("realesrgan"))
        assertEquals("local", modelApiProvider("realesrgan"))

        val rules = composerRules("realesrgan", mcpEnabledServer = true)
        assertTrue(rules.search.disabled)
        assertTrue(rules.search.dimmed)
        assertTrue(rules.urls.disabled)
        assertTrue(rules.maps.disabled)
        assertTrue(rules.python.disabled)
        assertTrue(rules.sysPrompt.disabled)
        assertFalse(rules.mcp.visible)

        // General v3 enables denoise strength
        val generalPanels = generationPanels("realesrgan", mapOf("realesrgan_model" to "realesr-general-x4v3"))
        assertEquals(1, generalPanels.size)
        assertEquals("realesrgan", generalPanels.single().id)
        val dnGeneral = generalPanels.single().fields.first { it.key == "realesrgan_denoise" }
        assertTrue(dnGeneral.enabled)
        assertTrue(dnGeneral.sent)

        // Other models disable denoise strength and omit it from payload without validation error
        val x4Panels = generationPanels("realesrgan", mapOf("realesrgan_model" to "RealESRGAN_x4plus"))
        val dnX4 = x4Panels.single().fields.first { it.key == "realesrgan_denoise" }
        assertFalse(dnX4.enabled)
        assertFalse(dnX4.sent)
        val payload = generationOptionsPayload("realesrgan", mapOf("realesrgan_model" to "RealESRGAN_x4plus", "realesrgan_outscale" to "2"))
        assertEquals("RealESRGAN_x4plus", payload.optString("realesrgan_model"))
        assertEquals("2", payload.optString("realesrgan_outscale"))
        assertFalse(payload.has("realesrgan_denoise"))
    }

    @Test
    fun modelStoreDownloadsVerifiesCachesAndRejectsCorruptPayload() = runBlocking {
        val dir = Files.createTempDirectory("realesrgan-store-test").toFile()
        val server = MockWebServer()
        try {
            server.start()
            val payload = "mock-realesrgan-onnx-payload".toByteArray()
            val sha = MessageDigest.getInstance("SHA-256").digest(payload)
                .joinToString("") { b -> "%02x".format(Locale.US, b) }
            val spec = RealEsrganCatalog.resolve(RealEsrganOptions(model = "realesr-general-x4v3"))
                .copy(sha256 = sha, sizeBytes = payload.size.toLong())

            server.enqueue(MockResponse.Builder().code(200).body(payload.decodeToString()).build())
            val store = RealEsrganModelStore(dir, urlOverride = { server.url("/model.onnx").toString() })
            val file = store.ensureModel(spec)
            assertTrue(file.isFile)
            assertEquals(payload.size.toLong(), store.cachedBytes())
            assertEquals(1, store.cachedCount())

            val cachedFile = store.ensureModel(spec)
            assertEquals(file.absolutePath, cachedFile.absolutePath)
            assertEquals(1, server.requestCount)

            assertTrue(store.clearAll())
            assertEquals(0, store.cachedCount())

            server.enqueue(MockResponse.Builder().code(200).body("corrupted").build())
            var failed = false
            try {
                store.ensureModel(spec)
            } catch (_: IOException) {
                failed = true
            }
            assertTrue(failed)
            assertFalse(File(dir, spec.localFileName).exists())
        } finally {
            server.close()
            dir.deleteRecursively()
        }
    }
}
