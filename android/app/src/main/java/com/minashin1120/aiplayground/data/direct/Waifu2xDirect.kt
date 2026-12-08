package com.minashin1120.aiplayground.data.direct

import com.minashin1120.aiplayground.data.ActivityLog
import com.minashin1120.aiplayground.data.Waifu2xCatalog
import com.minashin1120.aiplayground.data.Waifu2xEngine
import com.minashin1120.aiplayground.data.Waifu2xException
import com.minashin1120.aiplayground.data.Waifu2xOptions
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.IOException
import java.util.Locale

/**
 * 100% on-device Waifu2x engine for serverless mode and no-account profile (no API key required).
 */
class Waifu2xDirect(
    private val engine: Waifu2xEngine,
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
            throw IOException("Waifu2x で高画質化する画像を添付してください（PNG / JPEG / WebP）。")
        }
        if (images.size > 4) {
            throw IOException("Waifu2x は一度に4枚まで処理できます。")
        }

        val rawOpts = Waifu2xOptions(
            arch = request.options.optString("waifu2x_arch").ifBlank { "swin_unet" },
            style = request.options.optString("waifu2x_style").ifBlank { "art" },
            scale = request.options.optString("waifu2x_scale").toIntOrNull() ?: 2,
            noise = request.options.optString("waifu2x_noise").toIntOrNull() ?: 1,
            computeMode = request.options.optString("waifu2x_compute").ifBlank { Waifu2xCatalog.COMPUTE_STANDARD },
        )
        val opts = Waifu2xCatalog.normalizeOptions(rawOpts)
        val summaryLabel = Waifu2xCatalog.formatSummary(opts)
        ActivityLog.log("waifu2x.start", "scale" to opts.scale)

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
                    val outName = Waifu2xCatalog.buildOutputFileName(img.name, opts)
                    val outFile = DirectOutputFile(outName, "image/png", res.pngBytes)
                    val savedRef = request.saveOutput?.invoke(outFile)
                    if (savedRef != null) {
                        mdParts += "![$outName]($savedRef)"
                    } else {
                        outputFiles += outFile
                    }
                    val secs = String.format(Locale.US, "%.1f", res.elapsedMs / 1000.0)
                    metaLines += "- $outName: ${res.inputWidth}×${res.inputHeight} → ${res.width}×${res.height} (${secs}秒 • ${res.backendLabel} • 端末内処理)"
                    ActivityLog.log("waifu2x.done", "ms" to res.elapsedMs, "width" to res.width, "height" to res.height)
                }
            }
        } catch (e: kotlinx.coroutines.CancellationException) {
            ActivityLog.log("waifu2x.cancelled")
            throw e
        } catch (e: OutOfMemoryError) {
            ActivityLog.log("waifu2x.error")
            throw Waifu2xException("端末のメモリが不足したため処理できませんでした。", e)
        } catch (e: Exception) {
            ActivityLog.log("waifu2x.error")
            throw e
        }

        val summaryText = buildString {
            if (mdParts.isNotEmpty()) {
                append(mdParts.joinToString("\n\n"))
                append("\n\n")
            }
            append("**Waifu2x ローカル処理完了**（$summaryLabel）\n")
            append(metaLines.joinToString("\n"))
        }
        emit(event("content", summaryText))
        onProgress(summaryText, "")
        return DirectResult(content = summaryText, files = outputFiles)
    }
}
