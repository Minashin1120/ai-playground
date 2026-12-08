package com.minashin1120.aiplayground

import com.minashin1120.aiplayground.data.Waifu2xCatalog
import com.minashin1120.aiplayground.data.Waifu2xEngine
import com.minashin1120.aiplayground.data.Waifu2xModelStore
import com.minashin1120.aiplayground.data.Waifu2xOptions
import com.minashin1120.aiplayground.data.composerRules
import com.minashin1120.aiplayground.data.generationPanels
import com.minashin1120.aiplayground.data.isLlmModel
import com.minashin1120.aiplayground.data.isWaifu2xModel
import com.minashin1120.aiplayground.data.modelApiProvider
import kotlinx.coroutines.runBlocking
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.security.MessageDigest
import java.util.Locale

class Waifu2xTest {
    @Test
    fun catalogHasAll51VerifiedModelsAndValidNormalization() {
        assertEquals(51, Waifu2xCatalog.MODELS.size)
        for ((key, spec) in Waifu2xCatalog.MODELS) {
            assertEquals(key, spec.key)
            assertTrue("sha256 format invalid for $key", spec.sha256.matches(Regex("^[0-9a-f]{64}$")))
            assertTrue("size invalid for $key", spec.sizeBytes > 0L)
            assertTrue("offset invalid for $key", spec.offset > 0)
        }

        val cunetNorm = Waifu2xCatalog.normalizeOptions(Waifu2xOptions(arch = "cunet", style = "photo", scale = 4, noise = -1))
        assertEquals("cunet", cunetNorm.arch)
        assertEquals("art", cunetNorm.style)
        assertEquals(2, cunetNorm.scale)
        assertEquals(-1, cunetNorm.noise)

        val swin1x = Waifu2xCatalog.normalizeOptions(Waifu2xOptions(arch = "swin_unet", style = "art", scale = 1, noise = -1))
        assertEquals(1, swin1x.noise)
        assertEquals("swin_unet/art/1x/1", Waifu2xCatalog.resolve(swin1x).key)
    }

    @Test
    fun seamConfigAndBlendFilterMatchNunifSpec() {
        val cfg = Waifu2xEngine.createSeamConfig(w = 256, h = 256, scale = 2, offset = 16, tileSize = 112, blendSize = 8)
        assertEquals(512, cfg.yW)
        assertEquals(512, cfg.yH)
        assertEquals(192, cfg.outTileSize)
        assertEquals(8, cfg.padLeft)
        assertEquals(8, cfg.padTop)

        val filter = Waifu2xEngine.createBlendFilter(cfg.outTileSize, 8)
        assertNotNull(filter)
        assertEquals(192 * 192, filter!!.size)
        assertEquals(1f / 9f, filter[0], 1e-5f)
        assertEquals(1f, filter[96 * 192 + 96], 1e-5f)

        assertNull(Waifu2xEngine.createBlendFilter(128, 0))
    }

    @Test(expected = IOException::class)
    fun dimensionGuardRejectsExcessiveOutput() {
        Waifu2xEngine.validateDimensions(4096, 4096, 4)
    }

    @Test
    fun composerRulesAndGenerationPanelMatchWeb() {
        assertTrue(isWaifu2xModel("waifu2x"))
        assertFalse(isLlmModel("waifu2x"))
        assertEquals("local", modelApiProvider("waifu2x"))

        val rules = composerRules("waifu2x", mcpEnabledServer = true)
        assertTrue("search should be disabled for waifu2x: $rules", rules.search.disabled)
        assertTrue("search should be dimmed for waifu2x: $rules", rules.search.dimmed)
        assertTrue("urls should be disabled for waifu2x: $rules", rules.urls.disabled)
        assertTrue("maps should be disabled for waifu2x: $rules", rules.maps.disabled)
        assertTrue("python should be disabled for waifu2x: $rules", rules.python.disabled)
        assertTrue("sysPrompt should be disabled for waifu2x: $rules", rules.sysPrompt.disabled)
        assertTrue("sysPrompt should be dimmed for waifu2x: $rules", rules.sysPrompt.dimmed)
        assertFalse("mcp should be hidden for waifu2x: $rules", rules.mcp.visible)

        val panels = generationPanels("waifu2x", mapOf("waifu2x_arch" to "cunet", "waifu2x_scale" to "1"))
        assertEquals(1, panels.size)
        assertEquals("waifu2x", panels.single().id)
        val styleField = panels.single().fields.first { it.key == "waifu2x_style" }
        assertTrue("photo" in styleField.disabledValues)
        val scaleField = panels.single().fields.first { it.key == "waifu2x_scale" }
        assertTrue("4" in scaleField.disabledValues)
        val noiseField = panels.single().fields.first { it.key == "waifu2x_noise" }
        assertTrue("-1" in noiseField.disabledValues)
    }

    @Test
    fun modelStoreDownloadsVerifiesCachesAndRejectsCorruptPayload() = runBlocking {
        val dir = Files.createTempDirectory("waifu2x-store-test").toFile()
        val server = MockWebServer()
        try {
            server.start()
            val payload = "mock-waifu2x-onnx-payload".toByteArray()
            val sha = MessageDigest.getInstance("SHA-256").digest(payload)
                .joinToString("") { b -> "%02x".format(Locale.US, b) }
            val spec = Waifu2xCatalog.resolve(Waifu2xOptions(arch = "cunet", style = "art", scale = 2, noise = 1))
                .copy(sha256 = sha, sizeBytes = payload.size.toLong())

            server.enqueue(MockResponse.Builder().code(200).body(payload.decodeToString()).build())
            val store = Waifu2xModelStore(dir, urlOverride = { server.url("/model.onnx").toString() })
            val file = store.ensureModel(spec)
            assertTrue(file.isFile)
            assertEquals(payload.size.toLong(), store.cachedBytes())
            assertEquals(1, store.cachedCount())

            // Second call uses verified cache without hitting MockWebServer.
            val cachedFile = store.ensureModel(spec)
            assertEquals(file.absolutePath, cachedFile.absolutePath)
            assertEquals(1, server.requestCount)

            assertTrue(store.clearAll())
            assertEquals(0, store.cachedCount())

            // Corrupted payload must fail SHA-256 verification and leave no file behind.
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
