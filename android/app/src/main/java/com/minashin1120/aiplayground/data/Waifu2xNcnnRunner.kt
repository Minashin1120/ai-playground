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
import kotlin.math.max
import kotlin.math.min

internal class Waifu2xNcnnRunner {
    private var cachedHandle: Long = 0L
    private var cachedKey: String? = null

    @Synchronized
    private fun ensureHandle(spec: Waifu2xNcnnModelSpec, paramFile: File, binFile: File): Long {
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
        spec: Waifu2xNcnnModelSpec,
        paramFile: File,
        binFile: File,
        w: Int,
        h: Int,
        hasAlpha: Boolean,
        argbPixels: IntArray,
        checkCancel: () -> Unit,
        onProgress: suspend (label: String, progress: Float) -> Unit,
    ): ByteArray = coroutineScope {
        checkCancel()
        val channels = if (hasAlpha) 4 else 3
        val outW = w * spec.scale
        val outH = h * spec.scale
        val rowBytes = outW * channels

        onProgress("GPU最大 (ncnn Vulkan FP16) エンジンを初期化中...", 0.22f)
        val handle = withContext(Dispatchers.IO) {
            ensureHandle(spec, paramFile, binFile)
        }
        checkCancel()

        val packedIn = withContext(Dispatchers.Default) {
            packArgbToBytes(argbPixels, w, h, hasAlpha)
        }
        val recommended = Waifu2xNcnnNative.recommendedTileSize().coerceIn(256, 768)
        val tileCandidates = buildTileCandidates(recommended, w, h)
        var lastError: Throwable? = null

        for (tileSize in tileCandidates) {
            checkCancel()
            Log.i(TAG, "Starting ncnn Vulkan FP16 upscale: key=${spec.key} ${w}x${h} -> ${outW}x${outH} ch=$channels tile=$tileSize")

            val progressChannel = Channel<Pair<Int, Int>>(capacity = Channel.CONFLATED)
            val stripChannel = Channel<Pair<ByteArray, Int>>(capacity = 4)
            val cancelRef = AtomicReference<Throwable?>(null)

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
                                inPixels = packedIn,
                                w = w,
                                h = h,
                                channels = channels,
                                tileSize = tileSize,
                                callback = callback,
                            )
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

                    checkCancel()
                    onProgress("PNG画像を生成中...", 0.96f)
                    val png = pngEncoder.finish()
                    Log.i(TAG, "Finished ncnn Vulkan FP16 upscale: key=${spec.key} tile=$tileSize pngBytes=${png.size}")
                    png
                }
            }

            if (attemptResult.isSuccess) {
                return@coroutineScope attemptResult.getOrThrow()
            }
            val err = attemptResult.exceptionOrNull()!!
            if (err is CancellationException) throw err
            lastError = err
        }
        throw lastError ?: Waifu2xException("ncnn Vulkan 推論に失敗しました。")
    }

    companion object {
        private const val TAG = "Waifu2xNcnnRunner"
        const val BACKEND_LABEL = "GPU最大 (ncnn Vulkan FP16)"

        internal fun buildTileCandidates(recommended: Int, w: Int, h: Int): List<Int> {
            val imgCap = ((max(w, h) + 3) / 4) * 4
            val primary = min(recommended.coerceIn(128, 768), max(64, imgCap))
            val step2 = ((primary * 2) / 3 / 4) * 4
            return listOf(primary, step2, 256, 160)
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
