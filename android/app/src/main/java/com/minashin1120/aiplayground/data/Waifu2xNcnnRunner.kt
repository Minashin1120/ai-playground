// Native Tencent/ncnn Vulkan FP16 runner for Android Waifu2x (CUNet).
// Streams completed horizontal output strips straight into StreamingPngEncoder while the GPU computes the next strip.
package com.minashin1120.aiplayground.data

import android.util.Log
import com.minashin1120.aiplayground.BuildConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.channels.trySendBlocking
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import java.util.zip.Deflater
import kotlin.math.max
import kotlin.math.min

internal class Waifu2xNcnnRunner(
    private val cacheDir: File? = null,
) {
    private var cachedHandle: Long = 0L
    private var cachedKey: String? = null
    private var cachedTier: Int = -1

    @Synchronized
    private fun ensureHandle(
        spec: Waifu2xNcnnModelSpec,
        paramFile: File,
        binFile: File,
        accelTier: Int,
    ): Pair<Long, Boolean> {
        if (cachedHandle != 0L && cachedKey == spec.key && cachedTier == accelTier) {
            return cachedHandle to true
        }
        close()
        val pipeCacheFile = cacheDir?.let { dir ->
            runCatching { dir.mkdirs() }
            val safeKey = spec.key.replace('/', '_').replace('-', 'm')
            File(dir, "ncnn_pipe_v1_${safeKey}_t${accelTier}.cache")
        }
        val optCacheHit = pipeCacheFile != null && pipeCacheFile.isFile && pipeCacheFile.length() > 0L
        val handle = Waifu2xNcnnNative.nativeCreate(
            paramPath = paramFile.absolutePath,
            binPath = binFile.absolutePath,
            cachePath = pipeCacheFile?.absolutePath ?: "",
            scale = spec.scale,
            prepadding = spec.prepadding,
            accelTier = accelTier,
        )
        if (handle == 0L) {
            throw Waifu2xException("ncnn Vulkan 推論セッションを初期化できませんでした。")
        }
        cachedHandle = handle
        cachedKey = spec.key
        cachedTier = accelTier
        return handle to optCacheHit
    }

    @Synchronized
    fun close() {
        val h = cachedHandle
        cachedHandle = 0L
        cachedKey = null
        cachedTier = -1
        if (h != 0L) {
            runCatching { Waifu2xNcnnNative.nativeDestroy(h) }
        }
    }

    suspend fun runUpscale(
        op: String,
        spec: Waifu2xNcnnModelSpec,
        paramFile: File,
        binFile: File,
        w: Int,
        h: Int,
        hasAlpha: Boolean,
        argbPixels: IntArray,
        checkCancel: () -> Unit,
        onProgress: suspend (label: String, progress: Float) -> Unit,
    ): Waifu2xNcnnRunOutput = coroutineScope {
        checkCancel()
        val channels = if (hasAlpha) 4 else 3
        val outW = w * spec.scale
        val outH = h * spec.scale
        val rowBytes = outW * channels

        val stateFile = cacheDir?.let { File(it, "ncnn_accel_state_v${BuildConfig.VERSION_CODE}.txt") }
        val (accelTier, needsProbe) = prepareAccelTier(stateFile)
        val probeVerified = AtomicBoolean(!needsProbe)

        try {
        onProgress("GPU最大 (ncnn Vulkan FP16) エンジンを初期化中...", 0.22f)
        val initStart = System.currentTimeMillis()
        val (handle, optCacheHit) = withContext(Dispatchers.IO) {
            ensureHandle(spec, paramFile, binFile, accelTier)
        }
        val initMs = System.currentTimeMillis() - initStart
        val fp16Arith = Waifu2xNcnnNative.isFp16ArithmeticActive(handle)
        checkCancel()

        val heapMb = Waifu2xNcnnNative.vulkanHeapBudgetMb()
        val maxTileForTier = if (accelTier >= ACCEL_MAX) MAX_TILE_SIZE_FAST else MAX_TILE_SIZE_SAFE
        val recommended = Waifu2xNcnnNative.recommendedTileSize().coerceIn(128, maxTileForTier)
        val tileCandidates = buildTileCandidates(recommended, w, h, maxTileForTier)
        var lastError: Throwable? = null

        for (tileSize in tileCandidates) {
            checkCancel()
            val xtiles = (w + tileSize - 1) / tileSize
            val ytiles = (h + tileSize - 1) / tileSize
            val totalTiles = xtiles * ytiles
            val parallelGpu = false
            val estStripBytes = rowBytes.toLong() * tileSize.toLong() * spec.scale.toLong()
            val stripCapacity = if (estStripBytes > 8L * 1024L * 1024L) 1 else 2
            Log.i(TAG, "Starting ncnn Vulkan FP16 upscale: key=${spec.key} ${w}x${h} -> ${outW}x${outH} ch=$channels tile=$tileSize tiles=$totalTiles heapMb=$heapMb tier=$accelTier fp16Arith=$fp16Arith optCacheHit=$optCacheHit")
            onProgress("$BACKEND_LABEL Waifu2x 処理中 (1/$totalTiles タイル)...", 0.26f)

            val progressChannel = Channel<Pair<Int, Int>>(capacity = Channel.CONFLATED)
            val stripChannel = Channel<Pair<ByteArray, Int>>(capacity = stripCapacity)
            val cancelRef = AtomicReference<Throwable?>(null)
            var nativeStatus = 0

            val progressJob = launch {
                for ((done, total) in progressChannel) {
                    val safeTotal = total.coerceAtLeast(1)
                    val shown = (done + 1).coerceAtMost(safeTotal)
                    onProgress(
                        "$BACKEND_LABEL Waifu2x 処理中 ($shown/$safeTotal タイル)...",
                        0.26f + (done.toFloat() / safeTotal.toFloat()) * 0.68f,
                    )
                }
            }

            val inferStart = System.currentTimeMillis()
            val attemptResult = runCatching {
                StreamingPngEncoder(outW, outH, hasAlpha, compressionLevel = Deflater.BEST_SPEED).use { pngEncoder ->
                    val pngJob = launch(Dispatchers.Default) {
                        val rowBuf = ByteArray(rowBytes)
                        for ((stripBytes, rowCount) in stripChannel) {
                            for (r in 0 until rowCount) {
                                checkCancel()
                                System.arraycopy(stripBytes, r * rowBytes, rowBuf, 0, rowBytes)
                                pngEncoder.writeRow(rowBuf)
                            }
                        }
                    }

                    try {
                        val status = withContext(Dispatchers.IO) {
                            val callback = object : Waifu2xNcnnCallback {
                                override fun onProgress(doneTiles: Int, totalTiles: Int): Boolean {
                                    if (doneTiles >= 1 && probeVerified.compareAndSet(false, true)) {
                                        markAccelTierVerified(stateFile, accelTier)
                                    }
                                    try {
                                        checkCancel()
                                    } catch (t: Throwable) {
                                        cancelRef.compareAndSet(null, t)
                                        return false
                                    }
                                    progressChannel.trySend(doneTiles to totalTiles)
                                    return true
                                }

                                override fun onStripReady(outBytes: ByteArray, rowCount: Int): Boolean {
                                    try {
                                        checkCancel()
                                    } catch (t: Throwable) {
                                        cancelRef.compareAndSet(null, t)
                                        return false
                                    }
                                    return stripChannel.trySendBlocking(outBytes to rowCount).isSuccess
                                }
                            }
                            Waifu2xNcnnNative.nativeProcessImage(
                                handle = handle,
                                argbPixels = argbPixels,
                                w = w,
                                h = h,
                                channels = channels,
                                tileSize = tileSize,
                                callback = callback,
                            )
                        }
                        nativeStatus = status
                        if (status == 0 && probeVerified.compareAndSet(false, true)) {
                            markAccelTierVerified(stateFile, accelTier)
                        }

                        progressChannel.close()
                        stripChannel.close()
                        progressJob.join()
                        pngJob.join()

                        val cancelled = cancelRef.get()
                        if (cancelled is CancellationException) throw cancelled
                        if (status != 0) {
                            Log.w(TAG, "ncnn Vulkan upscale failed: status=$status key=${spec.key} tile=$tileSize")
                            if (status == -2) {
                                checkCancel()
                                throw CancellationException("Waifu2x 処理がキャンセルされました。")
                            }
                            throw Waifu2xException("ncnn Vulkan 推論エラー (code=$status)。")
                        }
                    } catch (t: Throwable) {
                        progressChannel.close()
                        stripChannel.close(t)
                        progressJob.cancel()
                        pngJob.cancel()
                        throw t
                    }

                    val inferMs = System.currentTimeMillis() - inferStart
                    checkCancel()
                    onProgress("PNG画像を生成中...", 0.96f)
                    val encodeStart = System.currentTimeMillis()
                    val png = pngEncoder.finish()
                    val encodeMs = System.currentTimeMillis() - encodeStart
                    Log.i(TAG, "Finished ncnn Vulkan FP16 upscale: key=${spec.key} tile=$tileSize inferMs=$inferMs encodeMs=$encodeMs pngBytes=${png.size}")
                    Waifu2xNcnnRunOutput(
                        pngBytes = png,
                        tileSize = tileSize,
                        totalTiles = totalTiles,
                        parallelGpu = parallelGpu,
                        fp16Arith = fp16Arith,
                        optCacheHit = optCacheHit,
                        initMs = initMs,
                        inferMs = inferMs,
                        encodeMs = encodeMs,
                    )
                }
            }

            if (attemptResult.isSuccess) {
                return@coroutineScope attemptResult.getOrThrow()
            }
            val err = attemptResult.exceptionOrNull()!!
            if (err is CancellationException) throw err
            logWaifu2xFallback(
                op = op,
                backend = "ncnn_vulkan_fp16",
                tileSize = tileSize,
                batch = 1,
                stage = "ncnn_infer",
                error = err,
                reasonCode = nativeStatus,
            )
            lastError = err
        }
        throw lastError ?: Waifu2xException("ncnn Vulkan 推論に失敗しました。")
        } catch (e: CancellationException) {
            if (!probeVerified.get()) {
                clearAccelProbePending(stateFile, accelTier)
            }
            throw e
        }
    }

    companion object {
        private const val TAG = "Waifu2xNcnnRunner"
        internal const val ACCEL_COMPAT = 0
        internal const val ACCEL_COOPMAT_FP32 = 1
        internal const val ACCEL_MAX = 2
        private const val MAX_TILE_SIZE_SAFE = 400
        private const val MAX_TILE_SIZE_FAST = 512
        const val BACKEND_LABEL = "GPU最大 (ncnn Vulkan FP16)"

        /**
         * Self-healing crash-guard for mobile Vulkan GPU features.
         * Persists a synced probe marker before native init/tile-0; if the previous process died
         * natively during a probe, permanently steps down one acceleration tier for this app version.
         */
        internal fun prepareAccelTier(stateFile: File?): Pair<Int, Boolean> {
            if (stateFile == null) return ACCEL_MAX to false
            var maxSafe = ACCEL_MAX
            var verified = -1
            var pending = -1
            runCatching {
                if (stateFile.isFile) {
                    val parts = stateFile.readText(Charsets.UTF_8).trim().split(',')
                    if (parts.size >= 3) {
                        maxSafe = parts[0].toIntOrNull()?.coerceIn(ACCEL_COMPAT, ACCEL_MAX) ?: ACCEL_MAX
                        verified = parts[1].toIntOrNull()?.coerceIn(-1, ACCEL_MAX) ?: -1
                        pending = parts[2].toIntOrNull()?.coerceIn(-1, ACCEL_MAX) ?: -1
                    }
                }
            }
            if (pending >= 0) {
                // Previous process terminated natively while probing `pending`; step down safely.
                maxSafe = (pending - 1).coerceIn(ACCEL_COMPAT, maxSafe)
                if (verified > maxSafe) verified = -1
                pending = -1
            }
            val tier = maxSafe
            val needsProbe = tier > verified
            val newPending = if (needsProbe) tier else -1
            writeAccelStateSync(stateFile, maxSafe, verified, newPending)
            return tier to needsProbe
        }

        internal fun markAccelTierVerified(stateFile: File?, tier: Int) {
            if (stateFile == null) return
            val clamped = tier.coerceIn(ACCEL_COMPAT, ACCEL_MAX)
            writeAccelStateSync(stateFile, maxSafe = clamped, verified = clamped, pending = -1)
        }

        internal fun clearAccelProbePending(stateFile: File?, tier: Int) {
            if (stateFile == null) return
            val clamped = tier.coerceIn(ACCEL_COMPAT, ACCEL_MAX)
            writeAccelStateSync(stateFile, maxSafe = clamped, verified = -1, pending = -1)
        }

        private fun writeAccelStateSync(stateFile: File, maxSafe: Int, verified: Int, pending: Int) {
            runCatching {
                stateFile.parentFile?.mkdirs()
                FileOutputStream(stateFile, false).use { fos ->
                    fos.write("$maxSafe,$verified,$pending\n".toByteArray(Charsets.UTF_8))
                    fos.flush()
                    runCatching { fos.fd.sync() }
                }
            }
        }

        internal fun buildTileCandidates(
            recommended: Int,
            w: Int,
            h: Int,
            maxTileSize: Int = MAX_TILE_SIZE_FAST,
        ): List<Int> {
            val cap = maxTileSize.coerceIn(128, MAX_TILE_SIZE_FAST)
            val imgCap = ((max(w, h) + 3) / 4) * 4
            val primary = min(recommended.coerceIn(128, cap), max(64, imgCap))
            val step2 = ((primary * 2) / 3 / 4) * 4
            return listOf(primary, step2, 200, 128)
                .filter { it in 64..primary }
                .distinct()
        }

        internal fun packArgbToBytes(argbPixels: IntArray, w: Int, h: Int, hasAlpha: Boolean): ByteArray {
            val count = w * h
            val channels = if (hasAlpha) 4 else 3
            val out = ByteArray(count * channels)
            var dst = 0
            if (hasAlpha) {
                for (i in 0 until count) {
                    val px = argbPixels[i]
                    out[dst++] = ((px ushr 16) and 0xFF).toByte()
                    out[dst++] = ((px ushr 8) and 0xFF).toByte()
                    out[dst++] = (px and 0xFF).toByte()
                    out[dst++] = ((px ushr 24) and 0xFF).toByte()
                }
            } else {
                for (i in 0 until count) {
                    val px = argbPixels[i]
                    out[dst++] = ((px ushr 16) and 0xFF).toByte()
                    out[dst++] = ((px ushr 8) and 0xFF).toByte()
                    out[dst++] = (px and 0xFF).toByte()
                }
            }
            return out
        }
    }
}
