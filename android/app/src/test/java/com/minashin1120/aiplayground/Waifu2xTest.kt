package com.minashin1120.aiplayground

import ai.onnxruntime.OrtException
import com.minashin1120.aiplayground.data.AnimeDenoiser
import com.minashin1120.aiplayground.data.OnnxFp16Converter
import com.minashin1120.aiplayground.data.OnnxProviderTier
import com.minashin1120.aiplayground.data.StreamingPngEncoder
import com.minashin1120.aiplayground.data.Waifu2xCatalog
import com.minashin1120.aiplayground.data.Waifu2xEngine
import com.minashin1120.aiplayground.data.Waifu2xException
import com.minashin1120.aiplayground.data.Waifu2xMemorySnapshot
import com.minashin1120.aiplayground.data.Waifu2xModelStore
import com.minashin1120.aiplayground.data.Waifu2xNcnnCatalog
import com.minashin1120.aiplayground.data.Waifu2xNcnnNative
import com.minashin1120.aiplayground.data.Waifu2xNcnnRunner
import com.minashin1120.aiplayground.data.Waifu2xOptions
import com.minashin1120.aiplayground.data.Waifu2xTilePlanner
import com.minashin1120.aiplayground.data.composerRules
import com.minashin1120.aiplayground.data.generationPanels
import com.minashin1120.aiplayground.data.inspectOptimizedOnnxGraph
import com.minashin1120.aiplayground.data.isLlmModel
import com.minashin1120.aiplayground.data.isWaifu2xModel
import com.minashin1120.aiplayground.data.modelApiProvider
import com.minashin1120.aiplayground.data.readOnnxPrimaryInputSymbolicDims
import com.minashin1120.aiplayground.data.waifu2xOrtErrorCode
import kotlinx.coroutines.runBlocking
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.file.Files
import java.security.MessageDigest
import java.util.Locale
import java.util.zip.CRC32
import java.util.zip.Inflater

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
    fun upconv7FastModelsNormalizeToVulkanTwoXAndHaveVerifiedNcnnEntries() {
        // UpConv7 ships 2x only and runs exclusively through the native Vulkan path.
        val upNorm = Waifu2xCatalog.normalizeOptions(
            Waifu2xOptions(
                arch = Waifu2xCatalog.ARCH_UP_CONV7,
                style = "photo",
                scale = 4,
                noise = -1,
                computeMode = Waifu2xCatalog.COMPUTE_STANDARD,
            ),
        )
        assertEquals(Waifu2xCatalog.ARCH_UP_CONV7, upNorm.arch)
        assertEquals("photo", upNorm.style)
        assertEquals(2, upNorm.scale)
        assertEquals(-1, upNorm.noise)
        assertEquals(Waifu2xCatalog.COMPUTE_GPU_MAX, upNorm.computeMode)
        assertEquals("upconv7/photo/2x/-1", Waifu2xCatalog.resolve(upNorm).key)

        // art_scan is not part of the old model family; fall back to illustration.
        val scanNorm = Waifu2xCatalog.normalizeOptions(
            Waifu2xOptions(arch = Waifu2xCatalog.ARCH_UP_CONV7, style = "art_scan", scale = 2, noise = 0),
        )
        assertEquals("art", scanNorm.style)
        assertEquals("upconv7/art/2x/0", Waifu2xCatalog.resolve(scanNorm).key)

        val upKeys = Waifu2xNcnnCatalog.MODELS.keys.filter { it.startsWith("upconv7/") }.toSet()
        assertEquals(10, upKeys.size)
        assertEquals(Waifu2xCatalog.UP_CONV7_MODELS.keys, upKeys)
        for (key in upKeys) {
            val spec = Waifu2xNcnnCatalog.MODELS.getValue(key)
            assertEquals(2, spec.scale)
            assertEquals(7, spec.prepadding)
            assertEquals(1047L, spec.paramSizeBytes)
            assertEquals(1106248L, spec.binSizeBytes)
            assertTrue("upconv7 URL should use the upstream models directory: ${spec.paramUrl}",
                spec.paramUrl.contains("/models/models-upconv_7"))
            assertTrue("upconv7 cache names should not collide with CUNet", spec.localParamName.startsWith("upconv7_"))
        }

        // prepadding 7 keeps the balanced 480px plan within the padded area budget.
        val plan = Waifu2xTilePlanner.chooseBalancedNcnnTile(
            maxSquareTile = 480, w = 1440, h = 1920, scale = 2, prepadding = 7, channels = 3,
            maxStripBytes = 64L * 1024L * 1024L,
        )
        assertTrue((plan.tileX + 14L) * (plan.tileY + 14L) <= (480L + 14L) * (480L + 14L))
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

    @Test
    fun dimensionValidationAllowsAnyPositiveImageSizeAndRejectsNonPositive() {
        // Any positive image size (tiny 1x1 icons up to ultra high-res outputs) must be accepted.
        Waifu2xEngine.validateDimensions(1, 1, 2)
        Waifu2xEngine.validateDimensions(8, 8, 4)
        Waifu2xEngine.validateDimensions(15, 16, 2)
        Waifu2xEngine.validateDimensions(4096, 4096, 2)
        Waifu2xEngine.validateDimensions(4096, 4096, 4)
        Waifu2xEngine.validateDimensions(8192, 8192, 2)
        Waifu2xEngine.validateDimensions(16384, 16384, 2)

        for ((w, h, s) in listOf(Triple(0, 64, 2), Triple(64, 0, 2), Triple(-1, 64, 2), Triple(64, 64, 0))) {
            var threw = false
            try {
                Waifu2xEngine.validateDimensions(w, h, s)
            } catch (_: Waifu2xException) {
                threw = true
            }
            assertTrue("Expected Waifu2xException for ${w}x${h}@${s}x", threw)
        }

        // AnimeDenoiser also allows any positive image dimensions.
        AnimeDenoiser.validateDimensions(1, 1)
        AnimeDenoiser.validateDimensions(8192, 8192)
        var denoiseThrew = false
        try {
            AnimeDenoiser.validateDimensions(0, 100)
        } catch (_: IOException) {
            denoiseThrew = true
        }
        assertTrue("Expected AnimeDenoiser.validateDimensions to reject zero dimension", denoiseThrew)
    }

    @Test
    fun gpuMaxModeOptionsTileSizesAndAlphaProbe() {
        val defaultOpts = Waifu2xCatalog.normalizeOptions(Waifu2xOptions())
        assertEquals(Waifu2xCatalog.COMPUTE_GPU_MAX, defaultOpts.computeMode)

        val gpuOpts = Waifu2xCatalog.normalizeOptions(Waifu2xOptions(computeMode = Waifu2xCatalog.COMPUTE_GPU_MAX))
        assertEquals(Waifu2xCatalog.COMPUTE_GPU_MAX, gpuOpts.computeMode)
        assertTrue(Waifu2xCatalog.formatSummary(gpuOpts).contains("GPU最大"))

        val stdOpts = Waifu2xCatalog.normalizeOptions(Waifu2xOptions(computeMode = Waifu2xCatalog.COMPUTE_STANDARD))
        assertEquals(Waifu2xCatalog.COMPUTE_STANDARD, stdOpts.computeMode)

        val unknownOpts = Waifu2xCatalog.normalizeOptions(Waifu2xOptions(computeMode = "invalid"))
        assertEquals(Waifu2xCatalog.COMPUTE_GPU_MAX, unknownOpts.computeMode)

        assertEquals(128, Waifu2xEngine.chooseTileSize("cunet", gpuMax = false))
        assertEquals(256, Waifu2xEngine.chooseTileSize("cunet", gpuMax = true))
        assertEquals(112, Waifu2xEngine.chooseTileSize("swin_unet", gpuMax = false))
        val swinGpuTile = Waifu2xEngine.chooseTileSize("swin_unet", gpuMax = true)
        assertEquals(208, swinGpuTile)
        assertEquals(0, (swinGpuTile - 16) % 48)

        val swinSpec = Waifu2xCatalog.resolve(Waifu2xOptions(arch = "swin_unet", style = "art", scale = 2, noise = 1))
        val optSwin512 = Waifu2xEngine.chooseOptimalTileSize(swinSpec, 512, 512, gpuMax = true, isVulkanGpu = true)
        assertEquals(0, (optSwin512 - 16) % 48)
        assertEquals("Expected 512x512 SwinUNet 2x to pick minimal single-tile 48-step bucket 544", 544, optSwin512)
        assertEquals(1, Waifu2xEngine.createSeamConfig(512, 512, swinSpec.scale, swinSpec.offset, optSwin512, swinSpec.blendSize).let { it.hBlocks * it.wBlocks })
        assertEquals(688, Waifu2xEngine.chooseOptimalTileSize(swinSpec, 1080, 1920, gpuMax = true, isVulkanGpu = true))
        assertEquals("Expected 2048x2048 SwinUNet 2x to pick 48-step bucket 544 (4x4, fewer redundant pixels than 784)", 544, Waifu2xEngine.chooseOptimalTileSize(swinSpec, 2048, 2048, gpuMax = true, isVulkanGpu = true))
        assertEquals(304, Waifu2xEngine.chooseOptimalTileSize(swinSpec, 280, 280, gpuMax = true, isVulkanGpu = true))
        assertEquals(208, Waifu2xEngine.chooseOptimalTileSize(swinSpec, 180, 180, gpuMax = true, isVulkanGpu = true))
        assertEquals(112, Waifu2xEngine.chooseOptimalTileSize(swinSpec, 96, 96, gpuMax = true, isVulkanGpu = true))

        val cunetSpec = Waifu2xCatalog.resolve(Waifu2xOptions(arch = "cunet", style = "art", scale = 2, noise = 1))
        val optCunet1024 = Waifu2xEngine.chooseOptimalTileSize(cunetSpec, 1024, 1024, gpuMax = true, isVulkanGpu = true)
        assertEquals(0, optCunet1024 % 4)
        assertTrue("Expected larger adaptive CUNet tile for 1024x1024, got $optCunet1024", optCunet1024 >= 512)

        // Synthetic minimal ONNX protobuf header to verify symbolic dimension extraction
        fun pbLenDelim(fieldNum: Int, payload: ByteArray): ByteArray {
            val out = ByteArrayOutputStream()
            out.write((fieldNum shl 3) or 2)
            var v = payload.size
            while (v >= 0x80) {
                out.write((v and 0x7F) or 0x80)
                v = v ushr 7
            }
            out.write(v)
            out.write(payload)
            return out.toByteArray()
        }
        fun pbDimParam(s: String): ByteArray = pbLenDelim(1, pbLenDelim(2, s.toByteArray(Charsets.UTF_8)))
        fun pbDimVal(n: Int): ByteArray = pbLenDelim(1, byteArrayOf(0x08, n.toByte()))
        val shapeBytes = ByteArrayOutputStream().apply {
            write(pbDimParam("batch_size"))
            write(pbDimVal(3))
            write(pbDimParam("input_height"))
            write(pbDimParam("input_width"))
        }.toByteArray()
        val tensorType = pbLenDelim(2, shapeBytes)
        val typeProto = pbLenDelim(1, tensorType)
        val valueInfo = ByteArrayOutputStream().apply {
            write(pbLenDelim(1, "x".toByteArray(Charsets.UTF_8)))
            write(pbLenDelim(2, typeProto))
        }.toByteArray()
        val graphProto = pbLenDelim(11, valueInfo)
        val modelProto = pbLenDelim(7, graphProto)
        val sym = readOnnxPrimaryInputSymbolicDims(modelProto, primaryInputFallback = "x")
        assertEquals("x", sym.inputName)
        assertEquals("batch_size", sym.batchDim)
        assertEquals("input_height", sym.heightDim)
        assertEquals("input_width", sym.widthDim)

        // Fast alpha probe for region decoding
        assertFalse(Waifu2xEngine.probeImageHasAlpha(byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xE0.toByte())))
        val rgbPng = StreamingPngEncoder(width = 2, height = 2, hasAlpha = false).use { enc ->
            enc.writeRow(ByteArray(6))
            enc.writeRow(ByteArray(6))
            enc.finish()
        }
        assertFalse(Waifu2xEngine.probeImageHasAlpha(rgbPng))
        val rgbaPng = StreamingPngEncoder(width = 2, height = 2, hasAlpha = true).use { enc ->
            enc.writeRow(ByteArray(8))
            enc.writeRow(ByteArray(8))
            enc.finish()
        }
        assertTrue(Waifu2xEngine.probeImageHasAlpha(rgbaPng))

        // WebP VP8X alpha bit check
        val webpAlpha = ByteArray(24)
        "RIFF".toByteArray().copyInto(webpAlpha, 0)
        "WEBP".toByteArray().copyInto(webpAlpha, 8)
        "VP8X".toByteArray().copyInto(webpAlpha, 12)
        webpAlpha[20] = 0x10
        assertTrue(Waifu2xEngine.probeImageHasAlpha(webpAlpha))
        webpAlpha[20] = 0x00
        assertFalse(Waifu2xEngine.probeImageHasAlpha(webpAlpha))
    }

    @Test
    fun streamingPngEncoderProducesValidRgbAndRgbaPng() {
        val rgbBytes = StreamingPngEncoder(width = 3, height = 2, hasAlpha = false).use { enc ->
            enc.writeRow(byteArrayOf(255.toByte(), 0, 0, 0, 255.toByte(), 0, 0, 0, 255.toByte()))
            enc.writeRow(byteArrayOf(128.toByte(), 128.toByte(), 128.toByte(), 255.toByte(), 255.toByte(), 0, 0, 255.toByte(), 255.toByte()))
            enc.finish()
        }
        val rgbDecoded = decodeTestPng(rgbBytes)
        assertEquals(3, rgbDecoded.width)
        assertEquals(2, rgbDecoded.height)
        assertEquals(2, rgbDecoded.colorType)
        assertEquals(
            listOf(255, 0, 0, 0, 255, 0, 0, 0, 255, 128, 128, 128, 255, 255, 0, 0, 255, 255),
            rgbDecoded.pixels.map { it.toInt() and 0xFF },
        )

        // RGBA with 2x bilinear alpha interpolation via fillStripRowBytes
        val orig = intArrayOf(
            (0x00 shl 24) or (10 shl 16) or (20 shl 8) or 30,
            (0xFF shl 24) or (40 shl 16) or (50 shl 8) or 60,
            (0x80 shl 24) or (70 shl 16) or (80 shl 8) or 90,
            (0xFF shl 24) or (100 shl 16) or (110 shl 8) or 120,
        )
        val alphaX = Waifu2xEngine.buildAlphaBilinearX(inW = 2, outW = 4, scale = 2)
        val strip = FloatArray(4 * 4 * 3) { idx ->
            when (idx % 3) {
                0 -> 0.2f
                1 -> 0.4f
                else -> 0.6f
            }
        }
        val rowBuf = ByteArray(4 * 4)
        val rgbaBytes = StreamingPngEncoder(width = 4, height = 4, hasAlpha = true).use { enc ->
            for (y in 0 until 4) {
                Waifu2xEngine.fillStripRowBytes(
                    stripPixels = strip,
                    rowInStrip = y,
                    yW = 4,
                    dstY = y,
                    rawRow = rowBuf,
                    hasAlpha = true,
                    origPixels = orig,
                    inW = 2,
                    inH = 2,
                    scale = 2,
                    alphaX = alphaX,
                )
                enc.writeRow(rowBuf)
            }
            enc.finish()
        }
        val rgbaDecoded = decodeTestPng(rgbaBytes)
        assertEquals(4, rgbaDecoded.width)
        assertEquals(4, rgbaDecoded.height)
        assertEquals(6, rgbaDecoded.colorType)
        val apx = rgbaDecoded.pixels
        assertEquals(0, apx[3].toInt() and 0xFF)
        assertEquals(255, apx[3 * 4 + 3].toInt() and 0xFF)
        assertEquals(128, apx[(3 * 4 + 0) * 4 + 3].toInt() and 0xFF)
        assertEquals(255, apx[(3 * 4 + 3) * 4 + 3].toInt() and 0xFF)
        val midAlpha = apx[1 * 4 + 3].toInt() and 0xFF
        assertTrue("Expected interpolated alpha in (0, 255), got $midAlpha", midAlpha in 1..254)
    }

    @Test
    fun bleedTransparentRgbInPlacePreservesAlphaBytes() {
        val px = intArrayOf(
            (0xFF shl 24) or (200 shl 16) or (100 shl 8) or 50,
            0x00000000,
            (0xFF shl 24) or (200 shl 16) or (100 shl 8) or 50,
            0x00000000,
        )
        val hasAlpha = Waifu2xEngine.bleedTransparentRgbInPlace(px, 2, 2)
        assertTrue(hasAlpha)
        assertEquals(0, (px[1] ushr 24) and 0xFF)
        assertEquals(200, (px[1] ushr 16) and 0xFF)
        assertEquals(100, (px[1] ushr 8) and 0xFF)
        assertEquals(50, px[1] and 0xFF)
    }

    private class DecodedPng(val width: Int, val height: Int, val colorType: Int, val pixels: ByteArray)

    private fun decodeTestPng(png: ByteArray): DecodedPng {
        assertTrue(png.size > 33)
        val expectedSig = byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A)
        for (i in expectedSig.indices) assertEquals(expectedSig[i], png[i])

        var pos = 8
        var w = 0
        var h = 0
        var ct = 0
        val idat = ByteArrayOutputStream()
        var sawIend = false
        while (pos < png.size) {
            val len = ByteBuffer.wrap(png, pos, 4).int
            val type = String(png, pos + 4, 4, Charsets.US_ASCII)
            val dataStart = pos + 8
            val crcActual = ByteBuffer.wrap(png, dataStart + len, 4).int
            val crc = CRC32()
            crc.update(png, pos + 4, 4 + len)
            assertEquals("CRC mismatch for $type", crc.value.toInt(), crcActual)
            when (type) {
                "IHDR" -> {
                    val bb = ByteBuffer.wrap(png, dataStart, len)
                    w = bb.int
                    h = bb.int
                    assertEquals(8, bb.get().toInt())
                    ct = bb.get().toInt()
                }
                "IDAT" -> idat.write(png, dataStart, len)
                "IEND" -> sawIend = true
            }
            pos = dataStart + len + 4
        }
        assertTrue(sawIend)
        val bpp = if (ct == 6) 4 else 3
        val inflater = Inflater()
        val raw = ByteArrayOutputStream()
        try {
            val compressed = idat.toByteArray()
            inflater.setInput(compressed)
            val buf = ByteArray(4096)
            while (!inflater.finished()) {
                val n = inflater.inflate(buf)
                if (n <= 0) break
                raw.write(buf, 0, n)
            }
        } finally {
            inflater.end()
        }
        val stream = raw.toByteArray()
        val stride = 1 + w * bpp
        assertEquals(h * stride, stream.size)
        val out = ByteArray(w * h * bpp)
        for (y in 0 until h) {
            val rowOff = y * stride
            assertEquals(1, stream[rowOff].toInt())
            val outOff = y * w * bpp
            for (i in 0 until w * bpp) {
                val left = if (i >= bpp) (out[outOff + i - bpp].toInt() and 0xFF) else 0
                out[outOff + i] = ((stream[rowOff + 1 + i].toInt() and 0xFF) + left).toByte()
            }
        }
        return DecodedPng(w, h, ct, out)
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
        val computeField = panels.single().fields.first { it.key == "waifu2x_compute" }
        val computeValues = computeField.options.map { it.first }
        assertTrue(Waifu2xCatalog.COMPUTE_STANDARD in computeValues)
        assertTrue(Waifu2xCatalog.COMPUTE_GPU_MAX in computeValues)

        val upPanels = generationPanels("waifu2x", mapOf("waifu2x_arch" to Waifu2xCatalog.ARCH_UP_CONV7))
        val upPanel = upPanels.single()
        val upArchField = upPanel.fields.first { it.key == "waifu2x_arch" }
        assertTrue(Waifu2xCatalog.ARCH_UP_CONV7 in upArchField.options.map { it.first })
        val upStyleField = upPanel.fields.first { it.key == "waifu2x_style" }
        assertTrue("art_scan" in upStyleField.disabledValues)
        assertTrue("photo" !in upStyleField.disabledValues)
        val upScaleField = upPanel.fields.first { it.key == "waifu2x_scale" }
        assertTrue("1" in upScaleField.disabledValues && "4" in upScaleField.disabledValues)
        val upComputeField = upPanel.fields.first { it.key == "waifu2x_compute" }
        assertTrue(Waifu2xCatalog.COMPUTE_STANDARD in upComputeField.disabledValues)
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

    @Test
    fun ncnnAccelTierProbeDemotesAfterCrashAndKeepsVerifiedTier() {
        val dir = Files.createTempDirectory("waifu2x-accel").toFile()
        try {
            val state = File(dir, "state.txt")

            // First launch on an FP16-capable device probes the FP16 arithmetic tier.
            val (tier1, probe1) = Waifu2xNcnnRunner.prepareAccelTier(state, fp16Supported = true)
            assertEquals(Waifu2xNcnnRunner.ACCEL_FP16_ARITH, tier1)
            assertTrue(probe1)

            // The process died while probing: the pending marker demotes the device for good.
            val (tier2, probe2) = Waifu2xNcnnRunner.prepareAccelTier(state, fp16Supported = true)
            assertEquals(Waifu2xNcnnRunner.ACCEL_SAFE, tier2)
            assertFalse(probe2)
            val (tier3, probe3) = Waifu2xNcnnRunner.prepareAccelTier(state, fp16Supported = true)
            assertEquals(Waifu2xNcnnRunner.ACCEL_SAFE, tier3)
            assertFalse(probe3)

            // A verified tier is reused without probing.
            state.delete()
            val (tierA, probeA) = Waifu2xNcnnRunner.prepareAccelTier(state, fp16Supported = true)
            assertEquals(Waifu2xNcnnRunner.ACCEL_FP16_ARITH, tierA)
            assertTrue(probeA)
            Waifu2xNcnnRunner.markAccelTierVerified(state, tierA)
            val (tierB, probeB) = Waifu2xNcnnRunner.prepareAccelTier(state, fp16Supported = true)
            assertEquals(Waifu2xNcnnRunner.ACCEL_FP16_ARITH, tierB)
            assertFalse(probeB)

            // Devices without FP16 arithmetic always stay on the safe tier.
            state.delete()
            val (tierSafe, probeSafe) = Waifu2xNcnnRunner.prepareAccelTier(state, fp16Supported = false)
            assertEquals(Waifu2xNcnnRunner.ACCEL_SAFE, tierSafe)
            assertFalse(probeSafe)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun ncnnCatalogHasAll9CunetModelsAndOnnxFp16ConverterPreservesIo() {
        val cunetKeys = Waifu2xCatalog.MODELS.keys.filter { it.startsWith("cunet/") }.toSet()
        assertEquals(9, cunetKeys.size)
        assertTrue(Waifu2xNcnnCatalog.MODELS.keys.containsAll(cunetKeys))
        for ((key, spec) in Waifu2xNcnnCatalog.MODELS) {
            assertEquals(key, spec.key)
            assertTrue("param sha256 invalid for $key", spec.paramSha256.matches(Regex("^[0-9a-f]{64}$")))
            assertTrue("bin sha256 invalid for $key", spec.binSha256.matches(Regex("^[0-9a-f]{64}$")))
            assertTrue(spec.paramSizeBytes > 0L && spec.binSizeBytes > 0L)
            val expectedPad = if (key.startsWith("upconv7/")) 7 else if (spec.scale == 1) 28 else 18
            assertEquals(expectedPad, spec.prepadding)
        }
        // Model-family cache names must stay unique even though UpConv7 and CUNet share file names.
        assertEquals(
            Waifu2xNcnnCatalog.MODELS.size,
            Waifu2xNcnnCatalog.MODELS.values.map { it.localParamName }.distinct().size,
        )
        assertEquals(
            Waifu2xNcnnCatalog.MODELS.size,
            Waifu2xNcnnCatalog.MODELS.values.map { it.localBinName }.distinct().size,
        )

        // Verify RGB and RGBA byte packing & tile candidate step-down for ncnn JNI input
        val argb = intArrayOf((0x80 shl 24) or (10 shl 16) or (20 shl 8) or 30)
        assertEquals(listOf(10, 20, 30), Waifu2xNcnnRunner.packArgbToBytes(argb, 1, 1, hasAlpha = false).map { it.toInt() and 0xFF })
        assertEquals(listOf(10, 20, 30, 128), Waifu2xNcnnRunner.packArgbToBytes(argb, 1, 1, hasAlpha = true).map { it.toInt() and 0xFF })
        val ncnnLarge = Waifu2xNcnnRunner.buildTileCandidates(recommended = 640, w = 1080, h = 1920)
        assertEquals(640, ncnnLarge.first())
        assertTrue(ncnnLarge.size >= 2 && ncnnLarge.last() <= 200)
        val ncnn4k = Waifu2xNcnnRunner.buildTileCandidates(recommended = 400, w = 4096, h = 4096)
        assertTrue("Expected balanced 4K tile >= 400, got ${ncnn4k.first()}", ncnn4k.first() >= 400)
        assertTrue("Expected 4K fallback down to <= 200, got ${ncnn4k.last()}", ncnn4k.last() <= 200)
        val ncnnSmall = Waifu2xNcnnRunner.buildTileCandidates(recommended = 400, w = 300, h = 200)
        assertEquals(300, ncnnSmall.first())

        // Verify IEEE 754 FP32 -> FP16 conversion & overflow clamping
        assertEquals(0x0000, OnnxFp16Converter.floatToHalfBits(0f))
        assertEquals(0x3C00, OnnxFp16Converter.floatToHalfBits(1f))
        assertEquals(0xC000, OnnxFp16Converter.floatToHalfBits(-2f))
        assertEquals(0x7BFF, OnnxFp16Converter.floatToHalfBits(100_000f))
        assertEquals(0xFBFF, OnnxFp16Converter.floatToHalfBits(-100_000f))

        // Synthetic FP32 ONNX ModelProto with input x, output y, Conv node, and FLOAT initializer [1.0, -2.0]
        fun pbLd(fn: Int, payload: ByteArray): ByteArray {
            val out = ByteArrayOutputStream()
            out.write((fn shl 3) or 2)
            var v = payload.size
            while (v >= 0x80) {
                out.write((v and 0x7F) or 0x80)
                v = v ushr 7
            }
            out.write(v)
            out.write(payload)
            return out.toByteArray()
        }
        fun pbVarint(fn: Int, v: Int): ByteArray = byteArrayOf(((fn shl 3) and 0xFF).toByte(), (v and 0x7F).toByte())
        fun pbValueInfo(name: String): ByteArray {
            val tensorType = pbVarint(1, 1) // FLOAT
            return ByteArrayOutputStream().apply {
                write(pbLd(1, name.toByteArray(Charsets.UTF_8)))
                write(pbLd(2, pbLd(1, tensorType)))
            }.toByteArray()
        }
        val rawF32 = ByteBuffer.allocate(8).order(java.nio.ByteOrder.LITTLE_ENDIAN).putFloat(1.0f).putFloat(-2.0f).array()
        val initTensor = ByteArrayOutputStream().apply {
            write(pbVarint(1, 2)) // dims = [2]
            write(pbVarint(2, 1)) // data_type = FLOAT
            write(pbLd(8, "w".toByteArray(Charsets.UTF_8)))
            write(pbLd(9, rawF32))
        }.toByteArray()
        val convNode = ByteArrayOutputStream().apply {
            write(pbLd(1, "x".toByteArray(Charsets.UTF_8)))
            write(pbLd(1, "w".toByteArray(Charsets.UTF_8)))
            write(pbLd(2, "y".toByteArray(Charsets.UTF_8)))
            write(pbLd(4, "Conv".toByteArray(Charsets.UTF_8)))
        }.toByteArray()
        val graph = ByteArrayOutputStream().apply {
            write(pbLd(1, convNode))
            write(pbLd(5, initTensor))
            write(pbLd(11, pbValueInfo("x")))
            write(pbLd(12, pbValueInfo("y")))
        }.toByteArray()
        val model = pbLd(7, graph)

        val fp16Model = OnnxFp16Converter.convertToFp16(model)
        val fp16Text = String(fp16Model, Charsets.ISO_8859_1)
        assertTrue(fp16Text.contains("__fp16_cast_in"))
        assertTrue(fp16Text.contains("__fp16_cast_out"))
        assertTrue(fp16Text.contains("__fp16_in_x"))
        assertTrue(fp16Text.contains("__fp16_out_y"))
        // FP16 raw bytes for [1.0, -2.0] = [0x00, 0x3C, 0x00, 0xC0]
        val expectedRaw = byteArrayOf(0x00, 0x3C, 0x00, 0xC0.toByte())
        var foundFp16Raw = false
        for (i in 0..(fp16Model.size - expectedRaw.size)) {
            if (fp16Model[i] == expectedRaw[0] &&
                fp16Model[i + 1] == expectedRaw[1] &&
                fp16Model[i + 2] == expectedRaw[2] &&
                fp16Model[i + 3] == expectedRaw[3]
            ) {
                foundFp16Raw = true
                break
            }
        }
        assertTrue("Expected FP16 raw initializer bytes [1.0, -2.0] in converted ModelProto", foundFp16Raw)
    }

    @Test
    fun adaptiveTilePlannerMinimizesBlocksWhileEnforcingMemoryAndHeapSafety() {
        // Parse /proc/meminfo MemAvailable and MemFree+Cached fallback
        assertEquals(
            4096,
            Waifu2xTilePlanner.parseMemAvailableMbFromProcMeminfo(
                "MemTotal:       12288000 kB\nMemFree:         512000 kB\nMemAvailable:    4194304 kB\n",
            ),
        )
        assertEquals(
            1500,
            Waifu2xTilePlanner.parseMemAvailableMbFromProcMeminfo(
                "MemTotal:        4096000 kB\nMemFree:         512000 kB\nCached:         1024000 kB\n",
            ),
        )

        val swin2x = Waifu2xCatalog.resolve(Waifu2xOptions(arch = "swin_unet", style = "art", scale = 2, noise = 1))
        val swin4x = Waifu2xCatalog.resolve(Waifu2xOptions(arch = "swin_unet", style = "art", scale = 4, noise = 1))

        val highRam = Waifu2xMemorySnapshot(
            vulkanHeapMb = 4096,
            systemAvailMb = 4500,
            javaMaxBytes = 512L * 1024L * 1024L,
            javaAvailBytes = 440L * 1024L * 1024L,
        )
        val lowRam = Waifu2xMemorySnapshot(
            vulkanHeapMb = 2048,
            systemAvailMb = 600,
            javaMaxBytes = 256L * 1024L * 1024L,
            javaAvailBytes = 140L * 1024L * 1024L,
        )

        // High-RAM device cuts 1080x1920 SwinUNet 2x from 18 tiles (400) down to 6 tiles (688)
        val highPlan = Waifu2xTilePlanner.buildOnnxTileBatchCandidates(
            swin2x, 1080, 1920, OnnxProviderTier.WEBGPU_VULKAN_FP16, highRam,
        )
        assertEquals(688, highPlan.first().first)
        assertEquals(112, highPlan.last().first)
        assertEquals(
            6,
            Waifu2xEngine.createSeamConfig(1080, 1920, swin2x.scale, swin2x.offset, 688, swin2x.blendSize).let { it.hBlocks * it.wBlocks },
        )

        // 4x scale and FP32 stay safely within Dawn's 128 MB storage buffer binding ceiling
        val swin4xTile = Waifu2xTilePlanner.chooseOptimalOnnxTileSize(
            swin4x, 1080, 1920, OnnxProviderTier.WEBGPU_VULKAN_FP16, highRam,
        )
        assertTrue("Expected swin 4x tile <= 592, got $swin4xTile", swin4xTile <= 592)
        val swinFp32Tile = Waifu2xTilePlanner.chooseOptimalOnnxTileSize(
            swin2x, 2048, 2048, OnnxProviderTier.WEBGPU_VULKAN_MAX, highRam,
        )
        assertTrue("Expected swin FP32 tile <= 496, got $swinFp32Tile", swinFp32Tile <= 496)

        // Low available system RAM automatically scales down tile size to prevent lmkd kills
        val lowRamTile = Waifu2xTilePlanner.chooseOptimalOnnxTileSize(
            swin2x, 2048, 2048, OnnxProviderTier.WEBGPU_VULKAN_FP16, lowRam,
        )
        assertTrue("Expected conservative tile on low-RAM device, got $lowRamTile", lowRamTile <= 304)

        // Ultra-large 4096x4096 @ 4x caps tile so strip + I/O buffers fit safely inside Java heap
        val huge4xTile = Waifu2xTilePlanner.chooseOptimalOnnxTileSize(
            swin4x, 4096, 4096, OnnxProviderTier.WEBGPU_VULKAN_FP16, highRam,
        )
        val huge4xJavaBytes = Waifu2xTilePlanner.estimateOnnxJavaHeapBytes(swin4x, 4096, 4096, huge4xTile, batch = 1)
        assertTrue(
            "Expected 4096x4096@4x Java heap ($huge4xJavaBytes) <= budget (${highRam.safeOnnxJavaBytes})",
            huge4xJavaBytes <= highRam.safeOnnxJavaBytes,
        )

        // ncnn balanced rectangular planner:
        // 1) 1080x1920 @ 2x on high RAM -> 6 tiles (down from 15 at 400x400), strictly within 640x640 padded area
        val ncnnHighMax = Waifu2xTilePlanner.maxSafeNcnnSquareTile(highRam.effectiveGpuMemMb, scale = 2, nativeRecommended = 640)
        assertEquals(640, ncnnHighMax)
        val ncnnHighPlans = Waifu2xTilePlanner.buildNcnnTilePlans(
            maxSquareTile = ncnnHighMax, w = 1080, h = 1920, scale = 2, prepadding = 18, channels = 3,
            maxStripBytes = highRam.safeNcnnStripBytes,
        )
        val ncnnPrimary = ncnnHighPlans.first()
        assertEquals(6, ncnnPrimary.totalTiles(1080, 1920))
        assertTrue((ncnnPrimary.tileX + 36L) * (ncnnPrimary.tileY + 36L) <= (640L + 36L) * (640L + 36L))
        assertTrue("Expected step-down fallback plans", ncnnHighPlans.size >= 3 && ncnnHighPlans.last().maxDim <= 160)

        // 2) 1080x1920 @ 2x with 512 budget -> balanced 540x480 = 8 tiles (vs 12 with square 512)
        val ncnnMidPlan = Waifu2xTilePlanner.chooseBalancedNcnnTile(
            maxSquareTile = 512, w = 1080, h = 1920, scale = 2, prepadding = 18, channels = 3,
            maxStripBytes = 32L * 1024L * 1024L,
        )
        assertEquals(8, ncnnMidPlan.totalTiles(1080, 1920))
        assertTrue((ncnnMidPlan.tileX + 36L) * (ncnnMidPlan.tileY + 36L) <= (512L + 36L) * (512L + 36L))

        // 3) 1080x1920 @ 1x on high RAM -> 2 tiles (1080x960) instead of 15 tiles
        val ncnn1xMax = Waifu2xTilePlanner.maxSafeNcnnSquareTile(highRam.effectiveGpuMemMb, scale = 1, nativeRecommended = 640)
        assertEquals(1024, ncnn1xMax)
        val ncnn1xPlan = Waifu2xTilePlanner.chooseBalancedNcnnTile(
            maxSquareTile = ncnn1xMax, w = 1080, h = 1920, scale = 1, prepadding = 28, channels = 3,
            maxStripBytes = highRam.safeNcnnStripBytes,
        )
        assertEquals(2, ncnn1xPlan.totalTiles(1080, 1920))

        // 4) 4096x4096 @ 2x RGBA with tight 16 MB strip cap strictly caps jStrip bytes
        val tightStripBytes = 16L * 1024L * 1024L
        val ncnn4kRgba = Waifu2xTilePlanner.chooseBalancedNcnnTile(
            maxSquareTile = 640, w = 4096, h = 4096, scale = 2, prepadding = 18, channels = 4,
            maxStripBytes = tightStripBytes,
        )
        val actualStripBytes = (4096L * 2L) * (ncnn4kRgba.tileY.toLong() * 2L) * 4L
        assertTrue("Expected strip bytes ($actualStripBytes) <= $tightStripBytes", actualStripBytes <= tightStripBytes)

        // 5) 48-step SwinUNet buckets pick 448 (3x3=9 tiles, 115 MB QKV < 128 MB) instead of 496 for 1254x1254
        val buf128Ram = Waifu2xMemorySnapshot(
            vulkanHeapMb = 5152,
            systemAvailMb = 3000,
            javaMaxBytes = 512L * 1024L * 1024L,
            javaAvailBytes = 380L * 1024L * 1024L,
            maxStorageBufMb = 128,
        )
        val swin1254Tile = Waifu2xTilePlanner.chooseOptimalOnnxTileSize(
            swin2x, 1254, 1254, OnnxProviderTier.WEBGPU_VULKAN_FP16, buf128Ram,
        )
        assertEquals(448, swin1254Tile)
        assertEquals("qualcomm", Waifu2xNcnnNative.mapVulkanVendorIdToEnum(0x5143))
        assertEquals("arm", Waifu2xNcnnNative.mapVulkanVendorIdToEnum(0x13B5))
        assertEquals("imagination", Waifu2xNcnnNative.mapVulkanVendorIdToEnum(0x1010))
        assertEquals("other", Waifu2xNcnnNative.mapVulkanVendorIdToEnum(0))
    }

    @Test
    fun fp16ConverterPreservesStaticSubgraphAndGraphInspectorCountsOps() {
        fun pbLd(fn: Int, payload: ByteArray): ByteArray {
            val out = ByteArrayOutputStream()
            out.write((fn shl 3) or 2)
            var v = payload.size
            while (v >= 0x80) {
                out.write((v and 0x7F) or 0x80)
                v = v ushr 7
            }
            out.write(v)
            out.write(payload)
            return out.toByteArray()
        }
        fun pbVarint(fn: Int, v: Int): ByteArray = byteArrayOf(((fn shl 3) and 0xFF).toByte(), (v and 0x7F).toByte())
        fun pbStr(fn: Int, s: String): ByteArray = pbLd(fn, s.toByteArray(Charsets.UTF_8))
        fun pbValueInfo(name: String): ByteArray = ByteArrayOutputStream().apply {
            write(pbStr(1, name))
            write(pbLd(2, pbLd(1, pbVarint(1, 1))))
        }.toByteArray()
        fun pbAttrInt(name: String, v: Int): ByteArray = ByteArrayOutputStream().apply {
            write(pbStr(1, name))
            write(pbVarint(3, v))
            write(pbVarint(20, 2))
        }.toByteArray()
        fun pbConstNode(outName: String, f32: Float): ByteArray {
            val raw = ByteBuffer.allocate(4).order(java.nio.ByteOrder.LITTLE_ENDIAN).putFloat(f32).array()
            val tensor = ByteArrayOutputStream().apply {
                write(pbVarint(1, 1))
                write(pbVarint(2, 1))
                write(pbLd(9, raw))
            }.toByteArray()
            val attr = ByteArrayOutputStream().apply {
                write(pbStr(1, "value"))
                write(pbLd(5, tensor))
                write(pbVarint(20, 4))
            }.toByteArray()
            return ByteArrayOutputStream().apply {
                write(pbStr(2, outName))
                write(pbStr(4, "Constant"))
                write(pbLd(5, attr))
            }.toByteArray()
        }

        val shapeNode = ByteArrayOutputStream().apply {
            write(pbStr(1, "x")); write(pbStr(2, "s0")); write(pbStr(4, "Shape"))
        }.toByteArray()
        val staticCast = ByteArrayOutputStream().apply {
            write(pbStr(1, "s0")); write(pbStr(2, "s1")); write(pbStr(4, "Cast"))
            write(pbLd(5, pbAttrInt("to", 1)))
        }.toByteArray()
        val powExpConst = pbConstNode("c_exp", -0.5f)
        val powNode = ByteArrayOutputStream().apply {
            write(pbStr(1, "s1")); write(pbStr(1, "c_exp")); write(pbStr(2, "scale")); write(pbStr(4, "Pow"))
        }.toByteArray()
        val dynBiasConst = pbConstNode("c_bias", 1.0f)
        val mulNode = ByteArrayOutputStream().apply {
            write(pbStr(1, "x")); write(pbStr(1, "scale")); write(pbStr(2, "m0")); write(pbStr(4, "Mul"))
        }.toByteArray()
        val addNode = ByteArrayOutputStream().apply {
            write(pbStr(1, "m0")); write(pbStr(1, "c_bias")); write(pbStr(2, "y")); write(pbStr(4, "Add"))
        }.toByteArray()
        val graph = ByteArrayOutputStream().apply {
            write(pbLd(1, shapeNode))
            write(pbLd(1, staticCast))
            write(pbLd(1, powExpConst))
            write(pbLd(1, powNode))
            write(pbLd(1, dynBiasConst))
            write(pbLd(1, mulNode))
            write(pbLd(1, addNode))
            write(pbLd(11, pbValueInfo("x")))
            write(pbLd(12, pbValueInfo("y")))
        }.toByteArray()
        val converted = OnnxFp16Converter.convertToFp16(pbLd(7, graph))
        val text = String(converted, Charsets.ISO_8859_1)
        assertTrue(text.contains("__fp16_static_scale"))
        assertFalse(text.contains("__fp16_static_c_bias"))
        assertTrue(text.contains("__fp16_cast_in"))
        assertTrue(text.contains("__fp16_cast_out"))

        // Verify inspectOptimizedOnnxGraph counts total, Memcpy, FastGelu, and ScatterND nodes
        fun pbOpNode(op: String): ByteArray = pbStr(4, op)
        val optGraph = ByteArrayOutputStream().apply {
            write(pbLd(1, pbOpNode("MatMul")))
            write(pbLd(1, pbOpNode("FastGelu")))
            write(pbLd(1, pbOpNode("BiasGelu")))
            write(pbLd(1, pbOpNode("MemcpyFromHost")))
            write(pbLd(1, pbOpNode("ScatterND")))
        }.toByteArray()
        val tmp = File.createTempFile("waifu2x_opt_inspect_", ".onnx")
        try {
            tmp.writeBytes(pbLd(7, optGraph))
            val stats = inspectOptimizedOnnxGraph(tmp)
            assertNotNull(stats)
            assertEquals(5, stats!!.totalNodes)
            assertEquals(1, stats.cpuMemcpyNodes)
            assertEquals(2, stats.fusedGeluNodes)
            assertEquals(1, stats.scatterNodes)
        } finally {
            tmp.delete()
        }

        // Verify OrtException error code extraction for structured fallback logging
        assertEquals(1, waifu2xOrtErrorCode(OrtException(OrtException.OrtErrorCode.ORT_FAIL, "fail")))
        assertEquals(11, waifu2xOrtErrorCode(OrtException(OrtException.OrtErrorCode.ORT_EP_FAIL, "ep")))
        assertEquals(6, waifu2xOrtErrorCode(Waifu2xException("wrapped", OrtException(OrtException.OrtErrorCode.ORT_RUNTIME_EXCEPTION, "rt"))))
        assertEquals(0, waifu2xOrtErrorCode(IllegalStateException("non-ort")))
    }

    @Test
    fun fp16ConverterFusesMatMulBiasIntoReshapedGemm() {
        fun pbLd(fn: Int, payload: ByteArray): ByteArray {
            val out = ByteArrayOutputStream()
            out.write((fn shl 3) or 2)
            var v = payload.size
            while (v >= 0x80) {
                out.write((v and 0x7F) or 0x80)
                v = v ushr 7
            }
            out.write(v)
            out.write(payload)
            return out.toByteArray()
        }
        fun pbVarint(fn: Int, v: Int): ByteArray = byteArrayOf(((fn shl 3) and 0xFF).toByte(), (v and 0x7F).toByte())
        fun pbStr(fn: Int, s: String): ByteArray = pbLd(fn, s.toByteArray(Charsets.UTF_8))
        fun pbValueInfo(name: String): ByteArray = ByteArrayOutputStream().apply {
            write(pbStr(1, name))
            write(pbLd(2, pbLd(1, pbVarint(1, 1))))
        }.toByteArray()
        fun pbFloatInit(name: String, dims: List<Int>): ByteArray {
            val count = dims.fold(1) { acc, d -> acc * d }
            val raw = ByteBuffer.allocate(count * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN)
            repeat(count) { raw.putFloat(0.25f) }
            return ByteArrayOutputStream().apply {
                for (d in dims) write(pbVarint(1, d))
                write(pbVarint(2, 1))
                write(pbStr(8, name))
                write(pbLd(9, raw.array()))
            }.toByteArray()
        }
        fun pbNode(op: String, inputs: List<String>, output: String): ByteArray = ByteArrayOutputStream().apply {
            for (i in inputs) write(pbStr(1, i))
            write(pbStr(2, output))
            write(pbStr(4, op))
        }.toByteArray()

        // Fusable: MatMul(x, W[4,4]) + Add(bias[4]). Not fusable: MatMul(p, V) + Add(q, p) (bias is an activation).
        val graph = ByteArrayOutputStream().apply {
            write(pbLd(1, pbNode("MatMul", listOf("x", "W"), "mm0")))
            write(pbLd(1, pbNode("Add", listOf("mm0", "bias"), "p")))
            write(pbLd(1, pbNode("MatMul", listOf("p", "V"), "q")))
            write(pbLd(1, pbNode("Add", listOf("q", "p"), "y")))
            write(pbLd(5, pbFloatInit("W", listOf(4, 4))))
            write(pbLd(5, pbFloatInit("V", listOf(4, 4))))
            write(pbLd(5, pbFloatInit("bias", listOf(4))))
            write(pbLd(11, pbValueInfo("x")))
            write(pbLd(12, pbValueInfo("y")))
        }.toByteArray()
        val converted = OnnxFp16Converter.convertToFp16(pbLd(7, graph))
        val text = String(converted, Charsets.ISO_8859_1)
        fun occurrences(token: String): Int = text.windowed(token.length).count { it == token }

        assertTrue(text.contains("Gemm"))
        assertTrue(text.contains("__fp16_gemm_0"))
        assertFalse(text.contains("__fp16_gemm_1"))
        assertTrue(text.contains("__fp16_gemm_in_reshape_0"))
        assertTrue(text.contains("__fp16_gemm_out_reshape_0"))
        assertTrue(text.contains("__fp16_gemm_shape2d_4"))
        assertTrue(text.contains("__fp16_gemm_shape_n_4"))
        assertTrue(text.contains("__fp16_gemm_slice_starts"))
        assertTrue(text.contains("__fp16_gemm_slice_ends"))
        // The fused MatMul consumes the FP16 input cast, and only the unfusable MatMul/Add pair remains.
        assertTrue(text.contains("__fp16_in_x"))
        assertEquals(1, occurrences("MatMul"))
        assertEquals(1, occurrences("Add"))
        assertTrue(text.contains("__fp16_out_y"))
    }
}
