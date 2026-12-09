package com.minashin1120.aiplayground.data.direct

import com.minashin1120.aiplayground.data.ActivityLog
import com.minashin1120.aiplayground.data.RealEsrganCatalog
import com.minashin1120.aiplayground.data.RealEsrganEngine
import com.minashin1120.aiplayground.data.RealEsrganException
import com.minashin1120.aiplayground.data.RealEsrganOptions
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.IOException
import java.util.Locale

/**
 * 100% on-device Real-ESRGAN engine for serverless mode and no-account profile (no API key required).
 */
class RealEsrganDirect(
    private val engine: RealEsrganEngine,
) : DirectEngine {
    override suspend fun run(
        request: DirectRequest,
        emit: (JSONObject) -> Unit,
        onProgress: (content: String, thought: String) -> Unit,
    ): DirectResult {
        val lastUser = request.turns.lastOrNull { it.role == "user" }
        val images = lastUser?.attachments
            ?.filter { it.bytes != null && it.mime.startsWith("image/", ignoreCase = true) }
            .orEmpty()
        if (images.isEmpty()) {
            throw IOException("Real-ESRGAN で高画質化する画像を添付してください（PNG / JPEG / WebP）。")
        }
        if (images.size > 4) {
            throw IOException("Real-ESRGAN は一度に4枚まで処理できます。")
        }

        val rawOpts = RealEsrganOptions(
            model = request.options.optString("realesrgan_model").ifBlank { RealEsrganCatalog.DEFAULT_MODEL },
            outscale = request.options.optString("realesrgan_outscale").ifBlank { RealEsrganCatalog.OUTSCALE_AUTO },
            denoise = request.options.optString("realesrgan_denoise").toFloatOrNull() ?: 1.0f,
            computeMode = request.options.optString("realesrgan_compute").ifBlank { RealEsrganCatalog.COMPUTE_STANDARD },
        )
        val opts = RealEsrganCatalog.normalizeOptions(rawOpts)
        val scale = RealEsrganCatalog.effectiveScale(opts)
        val summaryLabel = RealEsrganCatalog.formatSummary(opts)
        ActivityLog.log("realesrgan.start", "scale" to scale)

        val outputFiles = mutableListOf<DirectOutputFile>()
        val mdParts = mutableListOf<String>()
        val metaLines = mutableListOf<String>()

        try {
            withContext(Dispatchers.Default) {
                val ctx = coroutineContext
                images.forEachIndexed { idx, img ->
                    ctx.ensureActive()
                    val prefix = if (images.size > 1) "[${idx + 1}/${images.size}] " else ""
                    val res = engine.upscale(
                        imageBytes = img.bytes!!,
                        options = opts,
                        checkCancel = { ctx.ensureActive() },
                        onProgress = { label, _ ->
                            emit(event("status", "$prefix$label"))
                        },
                    )
                    val outName = RealEsrganCatalog.buildOutputFileName(img.name, opts)
                    val outFile = DirectOutputFile(outName, "image/png", res.pngBytes)
                    val savedRef = request.saveOutput?.invoke(outFile)
                    if (savedRef != null) {
                        mdParts += "![$outName]($savedRef)"
                    } else {
                        outputFiles += outFile
                    }
                    val secs = String.format(Locale.US, "%.1f", res.elapsedMs / 1000.0)
                    metaLines += "- $outName: ${res.inputWidth}×${res.inputHeight} → ${res.width}×${res.height} (${secs}秒 • ${res.backendLabel} • 端末内処理)"
                    ActivityLog.log("realesrgan.done", "ms" to res.elapsedMs, "width" to res.width, "height" to res.height)
                }
            }
        } catch (e: kotlinx.coroutines.CancellationException) {
            ActivityLog.log("realesrgan.cancelled")
            throw e
        } catch (e: OutOfMemoryError) {
            ActivityLog.log("realesrgan.error")
            throw RealEsrganException("端末のメモリが不足したため処理できませんでした。", e)
        } catch (e: Exception) {
            ActivityLog.log("realesrgan.error")
            throw e
        }

        val summaryText = buildString {
            if (mdParts.isNotEmpty()) {
                append(mdParts.joinToString("\n\n"))
                append("\n\n")
            }
            append("**Real-ESRGAN ローカル処理完了**（$summaryLabel）\n")
            append(metaLines.joinToString("\n"))
        }
        emit(event("content", summaryText))
        onProgress(summaryText, "")
        return DirectResult(content = summaryText, files = outputFiles)
    }
}
