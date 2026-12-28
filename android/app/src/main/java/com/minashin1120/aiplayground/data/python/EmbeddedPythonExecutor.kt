package com.minashin1120.aiplayground.data.python

/** An input image placed in `/work/input_N.<ext>` before running Python code. */
data class PythonInputImage(
    val name: String,
    val mime: String,
    val bytes: ByteArray,
)

/** An output image saved by model-written Python code inside `/work`. */
data class PythonOutputImage(
    val name: String,
    val mime: String,
    val bytes: ByteArray,
)

/** Result of a single sandboxed on-device Python execution. */
data class PythonRunResult(
    val output: String,
    val images: List<PythonOutputImage> = emptyList(),
    val timedOut: Boolean = false,
    val durationMs: Long = 0L,
)

/**
 * Abstract sandboxed on-device Python execution engine.
 * The `standard` flavor provides a lightweight unavailable stub; the `python` flavor backs this
 * with the offline Pyodide WebView/Worker runtime isolated from app files and the network.
 */
interface EmbeddedPythonExecutor {
    val isAvailable: Boolean

    suspend fun execute(
        code: String,
        inputImages: List<PythonInputImage> = emptyList(),
        timeoutMs: Long = DEFAULT_TIMEOUT_MS,
    ): PythonRunResult

    fun release()

    companion object {
        const val DEFAULT_TIMEOUT_MS = 30_000L
        const val MAX_CODE_BYTES = 256 * 1024
        const val MAX_OUTPUT_BYTES = 2 * 1024 * 1024
        const val MAX_INPUT_IMAGES = 8
        const val MAX_OUTPUT_IMAGES = 8
        const val MAX_IMAGE_BYTES = 8 * 1024 * 1024
        const val MAX_TOTAL_OUTPUT_IMAGE_BYTES = 16 * 1024 * 1024

        private val HOST_PATH_REGEX = Regex("(?<![A-Za-z0-9_.-])/(?:data|storage|sdcard|home|root)/[^\\s'\"`<>]+")

        fun sanitizeOutput(raw: String): String {
            val cleaned = HOST_PATH_REGEX.replace(raw, "[path redacted]")
            val bytes = cleaned.toByteArray(Charsets.UTF_8)
            return if (bytes.size <= MAX_OUTPUT_BYTES) {
                cleaned
            } else {
                String(bytes, 0, MAX_OUTPUT_BYTES, Charsets.UTF_8) + "\n[Output truncated at 2MB]"
            }
        }

        fun normalizeInputExtension(mime: String, name: String): String {
            val ext = name.substringAfterLast('.', "").lowercase()
            if (ext in setOf("png", "jpg", "jpeg", "webp", "gif", "bmp")) {
                return if (ext == "jpeg") "jpg" else ext
            }
            val lowerMime = mime.lowercase()
            return when {
                "jpeg" in lowerMime || "jpg" in lowerMime -> "jpg"
                "webp" in lowerMime -> "webp"
                "gif" in lowerMime -> "gif"
                "bmp" in lowerMime -> "bmp"
                else -> "png"
            }
        }

        fun mimeForOutputName(name: String): String? = when (name.substringAfterLast('.', "").lowercase()) {
            "png" -> "image/png"
            "jpg", "jpeg" -> "image/jpeg"
            "webp" -> "image/webp"
            "svg" -> "image/svg+xml"
            else -> null
        }
    }
}

object UnavailablePythonExecutor : EmbeddedPythonExecutor {
    override val isAvailable: Boolean = false

    override suspend fun execute(
        code: String,
        inputImages: List<PythonInputImage>,
        timeoutMs: Long,
    ): PythonRunResult = PythonRunResult(
        output = "Error: Embedded Python is not included in the standard edition.",
    )

    override fun release() = Unit
}
