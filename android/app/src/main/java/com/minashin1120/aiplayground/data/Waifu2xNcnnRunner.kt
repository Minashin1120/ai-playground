// Native Tencent/ncnn Vulkan FP16 runner for Android Waifu2x (CUNet).
// Streams completed horizontal output strips straight into StreamingPngEncoder while the GPU computes the next strip.
package com.minashin1120.aiplayground.data

import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.channels.trySendBlocking
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.atomic.AtomicReference
import java.util.zip.Deflater
import kotlin.math.min

internal class Waifu2xNcnnRunner {
    private var cachedHandle: Long = 0L
    private var cachedKey: String? = null

    @Synchronized
    private fun ensureHandle(
        spec: Waifu2xNcnnModelSpec,
        paramFile: File,
        binFile: File,
    ): Long {
        if (cachedHandle != 0L && cachedKey == spec.key) {
            return cachedHandle
        }
        close()
        val handle = Waifu2xNcnnNative.nativeCreate(
            paramPath = paramFile.absolutePath,
            binPath = binFile.absolutePath,
            scale = spec.scale,
            prepadding = spec.prepadding,
        )
        if (handle == 0L) {
            throw Waifu2xException("ncnn Vulkan 推論セッションを初期化できませんでした。")
        }
        cachedHandle = handle
        cachedKey = spec.key
        return handle
    }

    @Synchronized
    fun close() {
        val h = cachedHandle
        cachedHandle = 0L
        cachedKey = null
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
        memory: Waifu2xMemorySnapshot = Waifu2xTilePlanner.captureMemorySnapshot(Waifu2xNcnnNative.vulkanHeapBudgetMb()),
        checkCancel: () -> Unit,
        onProgress: suspend (label: String, progress: Float) -> Unit,
    ): Waifu2xNcnnRunOutput = coroutineScope {
        checkCancel()
        val channels = if (hasAlpha) 4 else 3
        val outW = w * spec.scale
        val outH = h * spec.scale
        val rowBytes = outW * channels

        onProgress("GPU最大 (ncnn Vulkan FP16) エンジンを初期化中...", 0.22f)
        val initStart = System.currentTimeMillis()
        val handle = withContext(Dispatchers.IO) {
            ensureHandle(spec, paramFile, binFile)
        }
        val initMs = System.currentTimeMillis() - initStart
        checkCancel()

        val recommended = Waifu2xNcnnNative.recommendedTileSize()
        val maxSquareTile = Waifu2xTilePlanner.maxSafeNcnnSquareTile(
            effectiveGpuMemMb = memory.effectiveGpuMemMb,
            scale = spec.scale,
            nativeRecommended = recommended,
        )
        val tilePlans = Waifu2xTilePlanner.buildNcnnTilePlans(
            maxSquareTile = maxSquareTile,
            w = w,
            h = h,
            scale = spec.scale,
            prepadding = spec.prepadding,
            channels = channels,
            maxStripBytes = memory.safeNcnnStripBytes,
        )
        var lastError: Throwable? = null

        for (plan in tilePlans) {
            checkCancel()
            val tileX = plan.tileX
            val tileY = plan.tileY
            val tileSize = plan.maxDim
            val xtiles = plan.xTiles(w)
            val ytiles = plan.yTiles(h)
            val totalTiles = xtiles * ytiles
            val parallelGpu = false
            val estStripBytes = rowBytes.toLong() * min(h, tileY).toLong() * spec.scale.toLong()
            val stripCapacity = when {
                estStripBytes > 24L * 1024L * 1024L -> Channel.RENDEZVOUS
                estStripBytes > 8L * 1024L * 1024L -> 1
                else -> 2
            }
            Log.i(
                TAG,
                "Starting ncnn Vulkan FP16 upscale: key=${spec.key} ${w}x${h} -> ${outW}x${outH} ch=$channels tile=${tileX}x${tileY} tiles=$totalTiles (${xtiles}x${ytiles}) heapMb=${memory.vulkanHeapMb} availMb=${memory.systemAvailMb} stripCapMb=${memory.safeNcnnStripBytes / (1024L * 1024L)}",
            )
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
                                tileSizeX = tileX,
                                tileSizeY = tileY,
                                callback = callback,
                            )
                        }
                        nativeStatus = status

                        progressChannel.close()
                        stripChannel.close()
                        progressJob.join()
                        pngJob.join()

                        val cancelled = cancelRef.get()
                        if (cancelled is CancellationException) throw cancelled
                        if (status != 0) {
                            Log.w(TAG, "ncnn Vulkan upscale failed: status=$status key=${spec.key} tile=${tileX}x${tileY}")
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
                    Log.i(TAG, "Finished ncnn Vulkan FP16 upscale: key=${spec.key} tile=${tileX}x${tileY} tiles=$totalTiles inferMs=$inferMs encodeMs=$encodeMs pngBytes=${png.size}")
                    Waifu2xNcnnRunOutput(
                        pngBytes = png,
                        tileSize = tileSize,
                        totalTiles = totalTiles,
                        parallelGpu = parallelGpu,
                        fp16Arith = false,
                        optCacheHit = false,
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
    }

    companion object {
        private const val TAG = "Waifu2xNcnnRunner"
        private const val MAX_TILE_SIZE = 640
        const val BACKEND_LABEL = "GPU最大 (ncnn Vulkan FP16)"

        internal fun buildTileCandidates(
            recommended: Int,
            w: Int,
            h: Int,
            scale: Int = 2,
            prepadding: Int = if (scale == 1) 28 else 18,
            channels: Int = 3,
            maxStripBytes: Long = 32L * 1024L * 1024L,
        ): List<Int> = Waifu2xTilePlanner.buildNcnnTilePlans(
            maxSquareTile = recommended.coerceIn(128, if (scale == 1) 1024 else MAX_TILE_SIZE),
            w = w,
            h = h,
            scale = scale,
            prepadding = prepadding,
            channels = channels,
            maxStripBytes = maxStripBytes,
        ).map { it.maxDim }.distinct()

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
