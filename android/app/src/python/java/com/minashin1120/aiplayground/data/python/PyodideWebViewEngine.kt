package com.minashin1120.aiplayground.data.python

import android.annotation.SuppressLint
import android.content.Context
import android.os.Handler
import android.os.Looper
import android.webkit.JavascriptInterface
import android.webkit.RenderProcessGoneDetail
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
import com.minashin1120.aiplayground.data.ActivityLog
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withTimeout
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.util.Base64
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap

/**
 * Sandboxed offline Pyodide execution engine backed by an off-screen WebView and dedicated
 * Web Worker. All network requests outside the virtual `https://pyodide.app.local/` asset host
 * are blocked at `shouldInterceptRequest`, and user code only sees an ephemeral MEMFS `/work`.
 */
class PyodideWebViewEngine(
    private val context: Context,
) : EmbeddedPythonExecutor {
    override val isAvailable: Boolean = true

    private val main = Handler(Looper.getMainLooper())
    private val mutex = Mutex()
    private val pendingPayloads = ConcurrentHashMap<String, String>()
    private val pendingRuns = ConcurrentHashMap<String, CompletableDeferred<PythonRunResult>>()

    @Volatile private var webView: WebView? = null
    @Volatile private var hostReady: CompletableDeferred<Boolean>? = null
    @Volatile private var generation = 0

    private val idleRelease = Runnable { destroyWebView() }

    override suspend fun execute(
        code: String,
        inputImages: List<PythonInputImage>,
        timeoutMs: Long,
    ): PythonRunResult {
        val codeBytes = code.toByteArray(Charsets.UTF_8)
        if (codeBytes.size > EmbeddedPythonExecutor.MAX_CODE_BYTES) {
            return PythonRunResult("Error: Python code exceeds the 256KB limit.")
        }
        return mutex.withLock {
            val started = System.currentTimeMillis()
            ActivityLog.log("tool.python.start", "chars" to code.length, "images" to inputImages.size)
            try {
                val result = runWithCrashRetry(code, inputImages, timeoutMs, started)
                ActivityLog.log(
                    "tool.python.done",
                    "ms" to result.durationMs,
                    "chars" to result.output.length,
                    "images" to result.images.size,
                    "failed" to result.timedOut,
                )
                result
            } catch (e: CancellationException) {
                ActivityLog.log("tool.python.cancelled", "ms" to (System.currentTimeMillis() - started))
                throw e
            } catch (e: Throwable) {
                ActivityLog.log("tool.python.error", "ms" to (System.currentTimeMillis() - started))
                PythonRunResult(
                    output = EmbeddedPythonExecutor.sanitizeOutput("Error: " + (e.message ?: "Python execution failed")),
                    durationMs = System.currentTimeMillis() - started,
                )
            }
        }
    }

    private suspend fun runWithCrashRetry(
        code: String,
        inputImages: List<PythonInputImage>,
        timeoutMs: Long,
        started: Long,
    ): PythonRunResult {
        for (attempt in 0..1) {
            try {
                return runOnce(code, inputImages, timeoutMs, started)
            } catch (e: RenderProcessCrashException) {
                if (attempt == 1) {
                    return PythonRunResult(
                        output = "Error: Embedded Python sandbox crashed and could not recover.",
                        durationMs = System.currentTimeMillis() - started,
                    )
                }
            }
        }
        return PythonRunResult("Error: Embedded Python execution failed.", durationMs = System.currentTimeMillis() - started)
    }

    private suspend fun runOnce(
        code: String,
        inputImages: List<PythonInputImage>,
        timeoutMs: Long,
        started: Long,
    ): PythonRunResult {
        main.removeCallbacks(idleRelease)
        val ready = ensureHostReady()
        val hostOk = try {
            withTimeout(HOST_STARTUP_TIMEOUT_MS) { ready.await() }
        } catch (_: TimeoutCancellationException) {
            destroyWebView()
            return PythonRunResult(
                output = "Error: Embedded Python runtime failed to initialize.",
                timedOut = true,
                durationMs = System.currentTimeMillis() - started,
            )
        }
        if (!hostOk) {
            destroyWebView()
            return PythonRunResult(
                output = "Error: Embedded Python WebView is unavailable on this device.",
                durationMs = System.currentTimeMillis() - started,
            )
        }

        val requestId = "py_" + UUID.randomUUID().toString().replace("-", "")
        val payload = buildRequestJson(code, inputImages)
        val deferred = CompletableDeferred<PythonRunResult>()
        pendingPayloads[requestId] = payload
        pendingRuns[requestId] = deferred

        main.post {
            val view = webView
            if (view == null) {
                deferred.completeExceptionally(RenderProcessCrashException())
            } else {
                // Keep JS timers active while GenerationService holds CPU wake lock.
                runCatching { view.onResume(); view.resumeTimers() }
                view.evaluateJavascript("window.__pyRun(${JSONObject.quote(requestId)});", null)
            }
        }

        return try {
            val raw = withTimeout(timeoutMs) { deferred.await() }
            raw.copy(durationMs = System.currentTimeMillis() - started)
        } catch (_: TimeoutCancellationException) {
            abortRun(requestId)
            PythonRunResult(
                output = "Error: Execution timed out (${timeoutMs / 1000}s limit)",
                timedOut = true,
                durationMs = System.currentTimeMillis() - started,
            )
        } catch (e: CancellationException) {
            abortRun(requestId)
            throw e
        } finally {
            pendingPayloads.remove(requestId)
            pendingRuns.remove(requestId)
            scheduleIdleRelease()
        }
    }

    private fun abortRun(requestId: String) {
        main.post {
            webView?.evaluateJavascript("window.__pyAbort(${JSONObject.quote(requestId)});", null)
        }
    }

    private fun buildRequestJson(code: String, inputImages: List<PythonInputImage>): String {
        val imagesJson = JSONArray()
        inputImages.take(EmbeddedPythonExecutor.MAX_INPUT_IMAGES).forEachIndexed { index, img ->
            if (img.bytes.isEmpty() || img.bytes.size > EmbeddedPythonExecutor.MAX_IMAGE_BYTES) return@forEachIndexed
            val ext = EmbeddedPythonExecutor.normalizeInputExtension(img.mime, img.name)
            imagesJson.put(
                JSONObject()
                    .put("name", "input_${index + 1}.$ext")
                    .put("base64", Base64.getEncoder().encodeToString(img.bytes)),
            )
        }
        return JSONObject()
            .put("code", code)
            .put("images", imagesJson)
            .toString()
    }

    @SuppressLint("SetJavaScriptEnabled", "AddJavascriptInterface")
    private fun ensureHostReady(): CompletableDeferred<Boolean> {
        hostReady?.let { existing ->
            if (webView != null && !existing.isCancelled) return existing
        }
        val deferred = CompletableDeferred<Boolean>()
        hostReady = deferred
        val token = ++generation
        main.post {
            if (token != generation) {
                deferred.complete(false)
                return@post
            }
            val view = runCatching { WebView(context) }.getOrNull()
            if (view == null) {
                deferred.complete(false)
                return@post
            }
            view.settings.apply {
                javaScriptEnabled = true
                blockNetworkLoads = false // Virtual https://pyodide.app.local/ is intercepted locally; all other hosts are blocked.
                allowFileAccess = false
                allowContentAccess = false
                domStorageEnabled = false
                databaseEnabled = false
                setSupportMultipleWindows(false)
            }
            view.addJavascriptInterface(Bridge(token), "AndroidPythonBridge")
            view.webViewClient = SandboxWebViewClient(token)
            webView = view
            view.loadUrl(HOST_URL)
        }
        return deferred
    }

    private fun scheduleIdleRelease() {
        main.removeCallbacks(idleRelease)
        main.postDelayed(idleRelease, IDLE_RELEASE_MS)
    }

    override fun release() {
        main.removeCallbacks(idleRelease)
        destroyWebView()
    }

    private fun destroyWebView() {
        generation++
        val activeRuns = pendingRuns.values.toList()
        pendingRuns.clear()
        pendingPayloads.clear()
        activeRuns.forEach { it.completeExceptionally(RenderProcessCrashException()) }
        hostReady?.complete(false)
        hostReady = null
        main.post {
            webView?.let { view ->
                runCatching {
                    view.stopLoading()
                    view.removeJavascriptInterface("AndroidPythonBridge")
                    view.destroy()
                }
            }
            webView = null
        }
    }

    private inner class Bridge(private val token: Int) {
        @JavascriptInterface
        fun onHostReady() {
            if (token == generation) {
                hostReady?.complete(true)
            }
        }

        @JavascriptInterface
        fun takeRequest(requestId: String): String = pendingPayloads.remove(requestId).orEmpty()

        @JavascriptInterface
        fun onResult(requestId: String, payloadJson: String) {
            if (token != generation) return
            val deferred = pendingRuns.remove(requestId) ?: return
            deferred.complete(parseWorkerResult(payloadJson))
        }
    }

    private inner class SandboxWebViewClient(private val token: Int) : WebViewClient() {
        override fun shouldOverrideUrlLoading(view: WebView?, request: WebResourceRequest?): Boolean = true

        override fun shouldInterceptRequest(view: WebView?, request: WebResourceRequest?): WebResourceResponse {
            val uri = request?.url ?: return forbiddenResponse()
            if (uri.scheme != "https" || uri.host != VIRTUAL_HOST) return forbiddenResponse()
            val path = uri.encodedPath.orEmpty()
            val assetPath = resolveSafeAssetPath(path) ?: return forbiddenResponse()
            val mime = mimeTypeForAsset(assetPath) ?: return forbiddenResponse()
            return try {
                val stream = context.assets.open(assetPath)
                val headers = HashMap<String, String>().apply {
                    put("Access-Control-Allow-Origin", VIRTUAL_ORIGIN)
                    put("Cache-Control", "no-store")
                    if (assetPath.endsWith(".html")) {
                        put(
                            "Content-Security-Policy",
                            "default-src 'self'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; connect-src 'self'; worker-src 'self' blob:; style-src 'none'; img-src 'none';",
                        )
                    }
                }
                WebResourceResponse(mime, if (mime.startsWith("text/") || mime.endsWith("javascript") || mime.endsWith("json")) "UTF-8" else null, 200, "OK", headers, stream)
            } catch (_: Exception) {
                notFoundResponse()
            }
        }

        override fun onRenderProcessGone(view: WebView?, detail: RenderProcessGoneDetail?): Boolean {
            if (token == generation) {
                destroyWebView()
            }
            return true
        }
    }

    private class RenderProcessCrashException : RuntimeException("Python sandbox render process gone")

    internal companion object {
        private const val VIRTUAL_HOST = "pyodide.app.local"
        private const val VIRTUAL_ORIGIN = "https://$VIRTUAL_HOST"
        private const val HOST_URL = "$VIRTUAL_ORIGIN/host.html"
        private const val HOST_STARTUP_TIMEOUT_MS = 20_000L
        private const val IDLE_RELEASE_MS = 120_000L

        private val SAFE_FILENAME = Regex("^[A-Za-z0-9._-]+$")

        internal fun resolveSafeAssetPath(encodedPath: String): String? {
            if (encodedPath.contains("..") || encodedPath.contains('\\')) return null
            return when {
                encodedPath == "/host.html" -> "pyodide_host/host.html"
                encodedPath == "/worker.js" -> "pyodide_host/worker.js"
                encodedPath.startsWith("/pyodide/") -> {
                    val file = encodedPath.removePrefix("/pyodide/")
                    if (file.isEmpty() || file.contains('/') || !SAFE_FILENAME.matches(file)) null
                    else "pyodide/$file"
                }
                else -> null
            }
        }

        internal fun mimeTypeForAsset(assetPath: String): String? = when {
            assetPath.endsWith(".html") -> "text/html"
            assetPath.endsWith(".js") || assetPath.endsWith(".mjs") -> "application/javascript"
            assetPath.endsWith(".wasm") -> "application/wasm"
            assetPath.endsWith(".json") -> "application/json"
            assetPath.endsWith(".zip") || assetPath.endsWith(".whl") -> "application/octet-stream"
            else -> null
        }

        internal fun parseWorkerResult(payloadJson: String): PythonRunResult {
            val obj = runCatching { JSONObject(payloadJson) }.getOrNull()
                ?: return PythonRunResult("Error: Invalid Python worker response.")
            val output = EmbeddedPythonExecutor.sanitizeOutput(obj.optString("output").ifBlank { "Success (No output)" })
            val imagesArr = obj.optJSONArray("images") ?: JSONArray()
            val images = mutableListOf<PythonOutputImage>()
            var totalBytes = 0
            for (i in 0 until imagesArr.length()) {
                if (images.size >= EmbeddedPythonExecutor.MAX_OUTPUT_IMAGES) break
                val item = imagesArr.optJSONObject(i) ?: continue
                val name = item.optString("name").trim()
                val mime = EmbeddedPythonExecutor.mimeForOutputName(name) ?: continue
                val b64 = item.optString("base64")
                if (b64.isEmpty()) continue
                val bytes = runCatching { Base64.getDecoder().decode(b64) }.getOrNull() ?: continue
                if (bytes.isEmpty() || bytes.size > EmbeddedPythonExecutor.MAX_IMAGE_BYTES) continue
                if (totalBytes + bytes.size > EmbeddedPythonExecutor.MAX_TOTAL_OUTPUT_IMAGE_BYTES) continue
                totalBytes += bytes.size
                images += PythonOutputImage(name, mime, bytes)
            }
            return PythonRunResult(output = output, images = images)
        }

        private fun forbiddenResponse(): WebResourceResponse =
            WebResourceResponse("text/plain", "UTF-8", 403, "Forbidden", mapOf("Cache-Control" to "no-store"), ByteArrayInputStream(ByteArray(0)))

        private fun notFoundResponse(): WebResourceResponse =
            WebResourceResponse("text/plain", "UTF-8", 404, "Not Found", mapOf("Cache-Control" to "no-store"), ByteArrayInputStream(ByteArray(0)))
    }
}
