// Memory-aware adaptive tile planner for local Waifu2x on Android (ONNX Runtime & ncnn Vulkan).
// Maximizes tile coverage to minimize block splits while enforcing VRAM, system RAM (lmkd),
// WebGPU storage-buffer, and Java heap safety ceilings so large tiles never crash the app.
package com.minashin1120.aiplayground.data

import java.io.File
import kotlin.math.max
import kotlin.math.min

internal data class Waifu2xMemorySnapshot(
    val vulkanHeapMb: Int,
    val systemAvailMb: Int,
    val javaMaxBytes: Long,
    val javaAvailBytes: Long,
    val maxStorageBufMb: Int = 0,
) {
    /**
     * Conservative unified GPU/RAM headroom in MiB.
     * On Android, GPU memory is shared with system RAM, so capping against MemAvailable
     * prevents lmkd process kills even when VkPhysicalDevice reports a large heap.
     */
    val effectiveGpuMemMb: Int
        get() {
            val sysCap = if (systemAvailMb > 0) (systemAvailMb * 60) / 100 else 0
            return when {
                vulkanHeapMb > 0 && sysCap > 0 -> min(vulkanHeapMb, sysCap)
                vulkanHeapMb > 0 -> vulkanHeapMb
                sysCap > 0 -> sysCap
                else -> 0
            }
        }

    /** Safe Java heap allowance for ONNX strip accumulation + double-buffered tile I/O arrays. */
    val safeOnnxJavaBytes: Long
        get() {
            if (javaMaxBytes <= 0L) return DEFAULT_ONNX_JAVA_BUDGET_BYTES
            val fromAvail = (javaAvailBytes.coerceAtLeast(0L) * 45L) / 100L
            val fromMax = (javaMaxBytes * 40L) / 100L
            return min(fromAvail, fromMax).coerceIn(MIN_ONNX_JAVA_BUDGET_BYTES, MAX_ONNX_JAVA_BUDGET_BYTES)
        }

    /** Safe Java heap allowance for a single ncnn output strip ByteArray (jStrip). */
    val safeNcnnStripBytes: Long
        get() {
            if (javaMaxBytes <= 0L) return DEFAULT_NCNN_STRIP_BUDGET_BYTES
            val fromAvail = (javaAvailBytes.coerceAtLeast(0L) * 22L) / 100L
            val fromMax = (javaMaxBytes * 18L) / 100L
            return min(fromAvail, fromMax).coerceIn(MIN_NCNN_STRIP_BUDGET_BYTES, MAX_NCNN_STRIP_BUDGET_BYTES)
        }

    companion object {
        private const val MIN_ONNX_JAVA_BUDGET_BYTES = 24L * 1024L * 1024L
        private const val DEFAULT_ONNX_JAVA_BUDGET_BYTES = 192L * 1024L * 1024L
        private const val MAX_ONNX_JAVA_BUDGET_BYTES = 224L * 1024L * 1024L

        private const val MIN_NCNN_STRIP_BUDGET_BYTES = 8L * 1024L * 1024L
        private const val DEFAULT_NCNN_STRIP_BUDGET_BYTES = 32L * 1024L * 1024L
        private const val MAX_NCNN_STRIP_BUDGET_BYTES = 48L * 1024L * 1024L
    }
}

internal data class Waifu2xNcnnTilePlan(
    val tileX: Int,
    val tileY: Int,
) {
    val maxDim: Int get() = max(tileX, tileY)

    fun xTiles(w: Int): Int = max(1, (w + tileX - 1) / tileX)
    fun yTiles(h: Int): Int = max(1, (h + tileY - 1) / tileY)
    fun totalTiles(w: Int, h: Int): Int = xTiles(w) * yTiles(h)
}

internal object Waifu2xTilePlanner {
    // All SwinUNet tile sizes satisfy (size - 16) % 48 == 0; 48-step buckets avoid overshooting tile grids
    // (e.g. 1254x1254 fits 3x3 at tile=448 instead of tile=496, cutting compute by 18.4% and staying under 128 MB QKV buffer).
    private val SWIN_VULKAN_BUCKETS = intArrayOf(784, 688, 640, 592, 544, 496, 448, 400, 352, 304, 256, 208, 160, 112)
    private val SWIN_FALLBACK_LADDER = intArrayOf(592, 496, 448, 400, 352, 304, 256, 208, 160, 112)
    private val SWIN_NON_VULKAN_CANDIDATES = intArrayOf(400, 352, 304, 256, 208, 160, 112)

    private val CUNET_ONNX_CANDIDATES = intArrayOf(768, 640, 512, 448, 384, 320, 256, 192, 128)
    private val CUNET_FALLBACK_LADDER = intArrayOf(512, 384, 256, 192, 128)

    private const val UNKNOWN_GPU_MEM_DEFAULT_MB = 2400
    private const val VULKAN_DISPATCH_PENALTY = 98_304L
    private const val NNAPI_DISPATCH_PENALTY = 32_768L
    private const val CPU_DISPATCH_PENALTY = 8_192L

    fun captureMemorySnapshot(vulkanHeapMb: Int, maxStorageBufMb: Int = 0): Waifu2xMemorySnapshot {
        val availMb = readSystemAvailableMemoryMb()
        val rt = Runtime.getRuntime()
        val maxBytes = rt.maxMemory().coerceAtLeast(0L)
        val usedBytes = (rt.totalMemory() - rt.freeMemory()).coerceAtLeast(0L)
        val availBytes = (maxBytes - usedBytes).coerceAtLeast(0L)
        return Waifu2xMemorySnapshot(
            vulkanHeapMb = vulkanHeapMb.coerceAtLeast(0),
            systemAvailMb = availMb,
            javaMaxBytes = maxBytes,
            javaAvailBytes = availBytes,
            maxStorageBufMb = maxStorageBufMb.coerceAtLeast(0),
        )
    }

    internal fun readSystemAvailableMemoryMb(): Int = runCatching {
        val file = File("/proc/meminfo")
        if (!file.isFile) return@runCatching 0
        parseMemAvailableMbFromProcMeminfo(file.readText())
    }.getOrDefault(0)

    internal fun parseMemAvailableMbFromProcMeminfo(text: String): Int {
        var memAvailKb = -1L
        var memFreeKb = 0L
        var cachedKb = 0L
        for (line in text.lineSequence()) {
            when {
                line.startsWith("MemAvailable:") -> {
                    memAvailKb = extractLeadingKb(line)
                    if (memAvailKb > 0L) break
                }
                line.startsWith("MemFree:") -> memFreeKb = extractLeadingKb(line)
                line.startsWith("Cached:") -> cachedKb = extractLeadingKb(line)
            }
        }
        val kb = if (memAvailKb > 0L) memAvailKb else (memFreeKb + cachedKb)
        return if (kb > 0L) (kb / 1024L).toInt().coerceAtLeast(0) else 0
    }

    private fun extractLeadingKb(line: String): Long {
        val colon = line.indexOf(':')
        if (colon < 0) return 0L
        var i = colon + 1
        while (i < line.length && line[i].isWhitespace()) i++
        var value = 0L
        while (i < line.length && line[i] in '0'..'9') {
            value = value * 10L + (line[i] - '0')
            i++
        }
        return value
    }

    fun estimateOnnxJavaHeapBytes(
        spec: Waifu2xModelSpec,
        w: Int,
        h: Int,
        tileSize: Int,
        batch: Int = 1,
    ): Long {
        val cfg = Waifu2xEngine.createSeamConfig(w, h, spec.scale, spec.offset, tileSize, spec.blendSize)
        val safeBatch = batch.coerceAtLeast(1)
        val stripBytesPerPixel = if (spec.blendSize > 0) 16L else 12L
        val stripBytes = cfg.outTileSize.toLong() * cfg.yW.toLong() * stripBytesPerPixel
        // Input tiles pack directly into native direct FloatBuffers; only one output FloatArray slot lives on the Java heap.
        val outTileBytes = cfg.outTileSize.toLong() * cfg.outTileSize.toLong() * 12L
        return stripBytes + safeBatch.toLong() * outTileBytes
    }

    fun maxSafeOnnxTileSize(
        spec: Waifu2xModelSpec,
        tier: OnnxProviderTier,
        memory: Waifu2xMemorySnapshot?,
    ): Int {
        val rawGpuMem = memory?.effectiveGpuMemMb ?: 0
        val effectiveMemMb = if (rawGpuMem > 0) rawGpuMem else UNKNOWN_GPU_MEM_DEFAULT_MB
        val sysAvailMb = memory?.systemAvailMb ?: 0
        val maxStorageBufMb = memory?.maxStorageBufMb ?: 0

        if (spec.arch == "swin_unet") {
            return when (tier) {
                OnnxProviderTier.WEBGPU_VULKAN_FP16,
                OnnxProviderTier.WEBGPU_VULKAN_FP16_COMPAT -> {
                    val hardCap = if (spec.scale >= 4) 592 else 784
                    val memCap = swinTileCapForFp16MemMb(effectiveMemMb)
                    val bufCap = swinTileCapForStorageBufMb(maxStorageBufMb, fp16 = true)
                    min(min(hardCap, memCap), bufCap)
                }
                OnnxProviderTier.WEBGPU_VULKAN_MAX,
                OnnxProviderTier.WEBGPU_VULKAN_COMPAT -> {
                    val hardCap = if (spec.scale >= 4) 400 else 496
                    val memCap = swinTileCapForFp16MemMb(effectiveMemMb / 2)
                    val bufCap = swinTileCapForStorageBufMb(maxStorageBufMb, fp16 = false)
                    min(min(hardCap, memCap), bufCap)
                }
                OnnxProviderTier.NNAPI_GPU_STRICT,
                OnnxProviderTier.NNAPI_COMPAT -> {
                    val hardCap = if (spec.scale >= 4) 304 else 400
                    val memCap = when {
                        effectiveMemMb >= 1000 -> 400
                        effectiveMemMb >= 500 -> 304
                        else -> 208
                    }
                    min(hardCap, memCap)
                }
                OnnxProviderTier.CPU_MAX -> {
                    val hardCap = if (spec.scale >= 4) 208 else 304
                    if (sysAvailMb in 1..599) min(hardCap, 160) else hardCap
                }
                OnnxProviderTier.CPU_STANDARD -> {
                    val hardCap = if (spec.scale >= 4) 160 else 208
                    if (sysAvailMb in 1..599) min(hardCap, 160) else hardCap
                }
            }
        }

        // CUNet ONNX fallback
        return when (tier) {
            OnnxProviderTier.WEBGPU_VULKAN_FP16,
            OnnxProviderTier.WEBGPU_VULKAN_FP16_COMPAT -> {
                val hardCap = if (spec.scale == 1) 768 else 640
                val memCap = cunetOnnxTileCapForFp16MemMb(effectiveMemMb, spec.scale)
                min(hardCap, memCap)
            }
            OnnxProviderTier.WEBGPU_VULKAN_MAX,
            OnnxProviderTier.WEBGPU_VULKAN_COMPAT -> {
                val hardCap = if (spec.scale == 1) 512 else 448
                val memCap = cunetOnnxTileCapForFp16MemMb(effectiveMemMb / 2, spec.scale)
                min(hardCap, memCap)
            }
            OnnxProviderTier.NNAPI_GPU_STRICT,
            OnnxProviderTier.NNAPI_COMPAT -> {
                if (effectiveMemMb in 1..600) 256 else 384
            }
            OnnxProviderTier.CPU_MAX -> if (sysAvailMb in 1..599) 192 else 256
            OnnxProviderTier.CPU_STANDARD -> 192
        }
    }

    private fun swinTileCapForFp16MemMb(memMb: Int): Int = when {
        memMb >= 2200 -> 784
        memMb >= 1500 -> 688
        memMb >= 1000 -> 592
        memMb >= 650 -> 496
        memMb >= 400 -> 400
        memMb >= 250 -> 304
        else -> 208
    }

    private fun swinTileCapForStorageBufMb(maxStorageBufMb: Int, fp16: Boolean): Int {
        if (maxStorageBufMb <= 0) return 784
        // Peak single storage buffer in swin1 QKV projection is tile*tile*288*(2 or 4) bytes.
        val bytesPerPixel = if (fp16) 576L else 1152L
        val safeBudgetBytes = (maxStorageBufMb.toLong() * 1024L * 1024L * 9L) / 10L
        for (bucket in SWIN_VULKAN_BUCKETS) {
            if (bucket.toLong() * bucket.toLong() * bytesPerPixel <= safeBudgetBytes) {
                return bucket
            }
        }
        return 208
    }

    private fun cunetOnnxTileCapForFp16MemMb(memMb: Int, scale: Int): Int = if (scale == 1) {
        when {
            memMb >= 1400 -> 768
            memMb >= 900 -> 640
            memMb >= 550 -> 512
            memMb >= 320 -> 384
            else -> 256
        }
    } else {
        when {
            memMb >= 1900 -> 640
            memMb >= 1300 -> 512
            memMb >= 850 -> 384
            memMb >= 550 -> 320
            memMb >= 320 -> 256
            else -> 192
        }
    }

    fun chooseOptimalOnnxTileSize(
        spec: Waifu2xModelSpec,
        w: Int,
        h: Int,
        tier: OnnxProviderTier,
        memory: Waifu2xMemorySnapshot? = null,
    ): Int {
        val isVulkan = tier == OnnxProviderTier.WEBGPU_VULKAN_FP16 ||
            tier == OnnxProviderTier.WEBGPU_VULKAN_FP16_COMPAT ||
            tier == OnnxProviderTier.WEBGPU_VULKAN_MAX ||
            tier == OnnxProviderTier.WEBGPU_VULKAN_COMPAT
        val maxSafeTile = maxSafeOnnxTileSize(spec, tier, memory)
        val rawCandidates = when {
            spec.arch == "swin_unet" && isVulkan -> SWIN_VULKAN_BUCKETS
            spec.arch == "swin_unet" -> SWIN_NON_VULKAN_CANDIDATES
            else -> CUNET_ONNX_CANDIDATES
        }
        val floorTile = rawCandidates.last()
        val javaBudget = memory?.safeOnnxJavaBytes
        val eligible = rawCandidates.filter { tile ->
            tile <= maxSafeTile &&
                (javaBudget == null || tile == floorTile || estimateOnnxJavaHeapBytes(spec, w, h, tile, batch = 1) <= javaBudget)
        }.ifEmpty { listOf(floorTile) }

        val dispatchPenalty = when {
            isVulkan -> VULKAN_DISPATCH_PENALTY
            tier.isGpu -> NNAPI_DISPATCH_PENALTY
            else -> CPU_DISPATCH_PENALTY
        }

        var bestTile = eligible.first()
        var bestCost = Long.MAX_VALUE
        for (tile in eligible) {
            val cfg = Waifu2xEngine.createSeamConfig(w, h, spec.scale, spec.offset, tile, spec.blendSize)
            val tiles = cfg.hBlocks.toLong() * cfg.wBlocks.toLong()
            val cost = tiles * (tile.toLong() * tile.toLong() + dispatchPenalty)
            if (cost < bestCost || (cost == bestCost && tile < bestTile)) {
                bestCost = cost
                bestTile = tile
            }
        }
        return bestTile
    }

    fun buildOnnxTileBatchCandidates(
        spec: Waifu2xModelSpec,
        w: Int,
        h: Int,
        tier: OnnxProviderTier,
        memory: Waifu2xMemorySnapshot,
    ): List<Pair<Int, Int>> {
        val primaryTile = chooseOptimalOnnxTileSize(spec, w, h, tier, memory)
        val ladder = if (spec.arch == "swin_unet") SWIN_FALLBACK_LADDER else CUNET_FALLBACK_LADDER
        val floorTile = ladder.last()

        val tileSteps = ArrayList<Int>(6)
        tileSteps += primaryTile
        var lastAdded = primaryTile
        for (step in ladder) {
            if (step < lastAdded && (step <= (lastAdded * 82) / 100 || step == floorTile)) {
                tileSteps += step
                lastAdded = step
            }
        }
        if (tileSteps.last() > floorTile) {
            tileSteps += floorTile
        }

        if (spec.arch == "swin_unet" || !tier.isGpu) {
            return tileSteps.distinct().map { it to 1 }
        }

        val optCfg = Waifu2xEngine.createSeamConfig(w, h, spec.scale, spec.offset, primaryTile, spec.blendSize)
        val totalTiles = max(1, optCfg.hBlocks * optCfg.wBlocks)
        val maxBatch = when {
            primaryTile >= 512 -> 1
            primaryTile >= 320 -> 2
            else -> 4
        }
        var optBatch = min(maxBatch, totalTiles).coerceAtLeast(1)
        while (optBatch > 1 && estimateOnnxJavaHeapBytes(spec, w, h, primaryTile, optBatch) > memory.safeOnnxJavaBytes) {
            optBatch -= 1
        }

        val out = ArrayList<Pair<Int, Int>>(tileSteps.size + 1)
        if (optBatch > 1) {
            out += primaryTile to optBatch
        }
        for (t in tileSteps) {
            out += t to 1
        }
        return out.distinct()
    }

    fun maxSafeNcnnSquareTile(
        effectiveGpuMemMb: Int,
        scale: Int,
        nativeRecommended: Int,
    ): Int {
        val axisCap = if (scale == 1) 1024 else 640
        if (effectiveGpuMemMb <= 0) {
            val scaledRec = if (scale == 1) (nativeRecommended * 3) / 2 else nativeRecommended
            return alignDown4(scaledRec.coerceIn(128, axisCap))
        }
        val memCap = if (scale == 1) {
            when {
                effectiveGpuMemMb >= 1800 -> 1024
                effectiveGpuMemMb >= 1200 -> 800
                effectiveGpuMemMb >= 700 -> 640
                effectiveGpuMemMb >= 420 -> 480
                effectiveGpuMemMb >= 240 -> 384
                else -> 256
            }
        } else {
            when {
                effectiveGpuMemMb >= 1900 -> 640
                effectiveGpuMemMb >= 1300 -> 512
                effectiveGpuMemMb >= 850 -> 400
                effectiveGpuMemMb >= 550 -> 320
                effectiveGpuMemMb >= 320 -> 256
                effectiveGpuMemMb >= 180 -> 192
                else -> 128
            }
        }
        return min(axisCap, memCap)
    }

    /**
     * Chooses balanced rectangular tile dimensions (tileX, tileY) that minimize total tile count
     * while staying strictly within both the square-equivalent padded GPU VRAM area budget
     * and the output strip byte budget (Java heap + out_gpu).
     */
    fun chooseBalancedNcnnTile(
        maxSquareTile: Int,
        w: Int,
        h: Int,
        scale: Int,
        prepadding: Int,
        channels: Int,
        maxStripBytes: Long,
    ): Waifu2xNcnnTilePlan {
        val safeW = max(1, w)
        val safeH = max(1, h)
        val safeScale = if (scale == 1) 1 else 2
        val safePad = max(0, prepadding)
        val safeCh = if (channels == 4) 4 else 3
        val axisCap = if (safeScale == 1) 1536 else 1024
        val squareCap = alignDown4(maxSquareTile.coerceIn(64, axisCap))
        val paddedSide = squareCap.toLong() + safePad.toLong() * 2L
        val maxPaddedArea = paddedSide * paddedSide

        val outRowBytes = safeW.toLong() * safeScale.toLong() * safeCh.toLong()
        val rawStripTileY = if (outRowBytes > 0L && maxStripBytes > 0L) {
            (maxStripBytes / (outRowBytes * safeScale.toLong())).coerceAtMost(axisCap.toLong()).toInt()
        } else {
            axisCap
        }
        val minTileDim = 64
        val stripTileYCap = max(minTileDim, alignDown4(min(axisCap, rawStripTileY)))

        val minYtiles = max(1, (safeH + stripTileYCap - 1) / stripTileYCap)
        val maxYtiles = max(minYtiles, (safeH + minTileDim - 1) / minTileDim)

        var bestPlan: Waifu2xNcnnTilePlan? = null
        var bestTotalTiles = Int.MAX_VALUE
        var bestPeakArea = Long.MAX_VALUE
        var bestYtiles = 0

        for (yt in minYtiles..maxYtiles) {
            val rawTileY = (safeH + yt - 1) / yt
            val tileY = max(32, min(axisCap, alignUp4(rawTileY)))
            val effH = min(tileY, safeH)
            if (yt > minYtiles && effH > stripTileYCap) continue
            val paddedH = effH.toLong() + safePad.toLong() * 2L
            val maxPaddedW = maxPaddedArea / paddedH
            val maxEffW = (maxPaddedW - safePad.toLong() * 2L).toInt()
            if (maxEffW < minTileDim && safeW >= minTileDim) continue
            val maxTileX = max(32, min(axisCap, alignDown4(max(32, maxEffW))))
            val xt = max(1, (safeW + maxTileX - 1) / maxTileX)
            val rawTileX = (safeW + xt - 1) / xt
            val tileX = max(32, min(axisCap, alignUp4(rawTileX)))
            val effW = min(tileX, safeW)
            val peakArea = (effW.toLong() + safePad.toLong() * 2L) * paddedH
            if (peakArea > maxPaddedArea && (effW > minTileDim || effH > minTileDim)) continue

            val totalTiles = xt * yt
            val better = when {
                totalTiles < bestTotalTiles -> true
                totalTiles > bestTotalTiles -> false
                peakArea < bestPeakArea -> true
                peakArea > bestPeakArea -> false
                else -> yt > bestYtiles
            }
            if (better) {
                bestTotalTiles = totalTiles
                bestPeakArea = peakArea
                bestYtiles = yt
                bestPlan = Waifu2xNcnnTilePlan(tileX = tileX, tileY = tileY)
            }
            if (xt == 1) break
        }

        if (bestPlan != null) return bestPlan
        val fallbackX = max(32, min(squareCap, alignUp4(safeW)))
        val fallbackY = max(32, min(min(squareCap, stripTileYCap), alignUp4(safeH)))
        return Waifu2xNcnnTilePlan(tileX = fallbackX, tileY = fallbackY)
    }

    fun buildNcnnTilePlans(
        maxSquareTile: Int,
        w: Int,
        h: Int,
        scale: Int,
        prepadding: Int,
        channels: Int,
        maxStripBytes: Long,
    ): List<Waifu2xNcnnTilePlan> {
        val safeScale = if (scale == 1) 1 else 2
        val axisCap = if (safeScale == 1) 1024 else 640
        val startSquare = alignDown4(maxSquareTile.coerceIn(64, axisCap))

        val budgets = ArrayList<Int>(6)
        var cur = startSquare
        while (cur > 128) {
            budgets += cur
            val next = alignDown4((cur * 72) / 100)
            cur = if (next >= cur) cur - 64 else next
        }
        budgets += 128
        if (min(w, h) < 128 || startSquare < 128) {
            budgets += 64
        }

        val plans = ArrayList<Waifu2xNcnnTilePlan>(budgets.size)
        var prevArea = Long.MAX_VALUE
        for (budget in budgets.distinct()) {
            val plan = chooseBalancedNcnnTile(
                maxSquareTile = budget,
                w = w,
                h = h,
                scale = safeScale,
                prepadding = prepadding,
                channels = channels,
                maxStripBytes = maxStripBytes,
            )
            val effArea = min(plan.tileX, w).toLong() * min(plan.tileY, h).toLong()
            if (plans.isEmpty() || (plan != plans.last() && effArea < prevArea)) {
                plans += plan
                prevArea = effArea
            }
        }
        return plans
    }

    private fun alignUp4(v: Int): Int = ((v + 3) / 4) * 4

    private fun alignDown4(v: Int): Int = (v / 4) * 4
}
