// Shared On-Device ONNX Session & ModelProto Symbolic Dimension Helpers (Android)
// Used by Waifu2xEngine and RealEsrganEngine.
package com.minashin1120.aiplayground.data

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import ai.onnxruntime.providers.NNAPIFlags
import android.os.Build
import java.io.File
import java.io.RandomAccessFile
import java.nio.charset.StandardCharsets
import java.util.EnumSet
import kotlin.math.max
import kotlin.math.min

internal enum class OnnxProviderTier(val label: String, val isGpu: Boolean) {
    WEBGPU_VULKAN_FP16("GPU最大 (Vulkan FP16)", true),
    WEBGPU_VULKAN_FP16_COMPAT("GPU (Vulkan FP16)", true),
    WEBGPU_VULKAN_MAX("GPU最大 (Vulkan)", true),
    WEBGPU_VULKAN_COMPAT("GPU (Vulkan)", true),
    NNAPI_GPU_STRICT("GPU (NNAPI)", true),
    NNAPI_COMPAT("GPU/NPU (NNAPI)", true),
    CPU_MAX("CPU最大 (XNNPACK)", false),
    CPU_STANDARD("CPU (XNNPACK)", false),
}

internal data class OnnxInputSymbolicDims(
    val inputName: String? = null,
    val batchDim: String? = null,
    val heightDim: String? = null,
    val widthDim: String? = null,
)

internal data class OnnxGraphStats(
    val totalNodes: Int = 0,
    val cpuMemcpyNodes: Int = 0,
    val fusedGeluNodes: Int = 0,
    val scatterNodes: Int = 0,
)

internal data class LocalOnnxSession(
    val session: OrtSession,
    val tier: OnnxProviderTier,
    val dynamicBatch: Boolean,
    val fixedBatchSize: Int? = null,
    val fixedTileSize: Int? = null,
    val graphCaptureEnabled: Boolean = false,
    val graphStats: OnnxGraphStats? = null,
    val optFileBytes: Long = 0L,
)

/**
 * Lightweight protobuf scanner that counts node op types in a saved optimized ONNX graph
 * while skipping multi-megabyte weight initializers via file seeks.
 */
internal fun inspectOptimizedOnnxGraph(modelFile: File?): OnnxGraphStats? {
    if (modelFile == null || !modelFile.isFile || modelFile.length() <= 0L) return null
    return runCatching {
        RandomAccessFile(modelFile, "r").use { raf ->
            val fileLen = raf.length()
            var pos = 0L
            while (pos < fileLen) {
                raf.seek(pos)
                val tag = readProtobufVarintRaf(raf, fileLen) ?: break
                val fieldNum = (tag ushr 3).toInt()
                val wireType = (tag and 7L).toInt()
                when (wireType) {
                    0 -> {
                        readProtobufVarintRaf(raf, fileLen) ?: break
                        pos = raf.filePointer
                    }
                    1 -> pos = raf.filePointer + 8L
                    5 -> pos = raf.filePointer + 4L
                    2 -> {
                        val len = readProtobufVarintRaf(raf, fileLen) ?: break
                        val start = raf.filePointer
                        val end = min(fileLen, start + len)
                        if (fieldNum == 7) {
                            return@runCatching scanGraphNodeStatsRaf(raf, start, end)
                        }
                        pos = end
                    }
                    else -> break
                }
            }
            null
        }
    }.getOrNull()
}

private fun scanGraphNodeStatsRaf(
    raf: RandomAccessFile,
    graphStart: Long,
    graphEnd: Long,
): OnnxGraphStats {
    var totalNodes = 0
    var cpuMemcpyNodes = 0
    var fusedGeluNodes = 0
    var scatterNodes = 0
    var pos = graphStart
    while (pos < graphEnd) {
        raf.seek(pos)
        val tag = readProtobufVarintRaf(raf, graphEnd) ?: break
        val fieldNum = (tag ushr 3).toInt()
        val wireType = (tag and 7L).toInt()
        when (wireType) {
            0 -> {
                readProtobufVarintRaf(raf, graphEnd) ?: break
                pos = raf.filePointer
            }
            1 -> pos = raf.filePointer + 8L
            5 -> pos = raf.filePointer + 4L
            2 -> {
                val len = readProtobufVarintRaf(raf, graphEnd) ?: break
                val start = raf.filePointer
                val end = min(graphEnd, start + len)
                if (fieldNum == 1) {
                    totalNodes += 1
                    val opType = readNodeOpTypeRaf(raf, start, end)
                    when (opType) {
                        "MemcpyFromHost", "MemcpyToHost" -> cpuMemcpyNodes += 1
                        "Gelu", "BiasGelu", "FastGelu", "QuickGelu" -> fusedGeluNodes += 1
                        "ScatterND", "ConstantOfShape" -> scatterNodes += 1
                    }
                }
                pos = end
            }
            else -> break
        }
    }
    return OnnxGraphStats(
        totalNodes = totalNodes,
        cpuMemcpyNodes = cpuMemcpyNodes,
        fusedGeluNodes = fusedGeluNodes,
        scatterNodes = scatterNodes,
    )
}

private fun readNodeOpTypeRaf(raf: RandomAccessFile, nodeStart: Long, nodeEnd: Long): String {
    var pos = nodeStart
    while (pos < nodeEnd) {
        raf.seek(pos)
        val tag = readProtobufVarintRaf(raf, nodeEnd) ?: break
        val fieldNum = (tag ushr 3).toInt()
        val wireType = (tag and 7L).toInt()
        when (wireType) {
            0 -> {
                readProtobufVarintRaf(raf, nodeEnd) ?: break
                pos = raf.filePointer
            }
            1 -> pos = raf.filePointer + 8L
            5 -> pos = raf.filePointer + 4L
            2 -> {
                val len = readProtobufVarintRaf(raf, nodeEnd) ?: break
                val start = raf.filePointer
                val end = min(nodeEnd, start + len)
                if (fieldNum == 4 && len in 1L..128L) {
                    val bytes = ByteArray(len.toInt())
                    raf.readFully(bytes)
                    return String(bytes, StandardCharsets.UTF_8)
                }
                pos = end
            }
            else -> break
        }
    }
    return ""
}

/**
 * Reads only the 4D primary input's symbolic dimension names (e.g. batch_size / input_height / input_width)
 * from an ONNX ModelProto using wire-length seeks so multi-megabyte weight initializers are never read into RAM.
 */
internal fun readOnnxPrimaryInputSymbolicDims(
    modelFile: File,
    primaryInputFallback: String = "x",
): OnnxInputSymbolicDims = runCatching {
    RandomAccessFile(modelFile, "r").use { raf ->
        val fileLen = raf.length()
        if (fileLen <= 0L) return@runCatching OnnxInputSymbolicDims()
        var pos = 0L
        while (pos < fileLen) {
            raf.seek(pos)
            val tag = readProtobufVarintRaf(raf, fileLen) ?: break
            val fieldNum = (tag ushr 3).toInt()
            val wireType = (tag and 7L).toInt()
            when (wireType) {
                0 -> {
                    readProtobufVarintRaf(raf, fileLen) ?: break
                    pos = raf.filePointer
                }
                1 -> pos = raf.filePointer + 8L
                5 -> pos = raf.filePointer + 4L
                2 -> {
                    val len = readProtobufVarintRaf(raf, fileLen) ?: break
                    val start = raf.filePointer
                    val end = min(fileLen, start + len)
                    if (fieldNum == 7) {
                        return@runCatching parseGraphPrimaryInputDimsRaf(raf, start, end, primaryInputFallback)
                    }
                    pos = end
                }
                else -> break
            }
        }
        OnnxInputSymbolicDims()
    }
}.getOrElse { OnnxInputSymbolicDims() }

internal fun readOnnxPrimaryInputSymbolicDims(
    modelBytes: ByteArray,
    primaryInputFallback: String = "x",
): OnnxInputSymbolicDims = runCatching {
    var pos = 0
    val endAll = modelBytes.size
    while (pos < endAll) {
        val (tag, next1) = readProtobufVarintBuf(modelBytes, pos, endAll) ?: break
        pos = next1
        val fieldNum = (tag ushr 3).toInt()
        val wireType = (tag and 7L).toInt()
        when (wireType) {
            0 -> {
                val (_, next2) = readProtobufVarintBuf(modelBytes, pos, endAll) ?: break
                pos = next2
            }
            1 -> pos += 8
            5 -> pos += 4
            2 -> {
                val (lenL, next2) = readProtobufVarintBuf(modelBytes, pos, endAll) ?: break
                val start = next2
                val end = min(endAll.toLong(), start.toLong() + lenL).toInt()
                if (fieldNum == 7) {
                    return@runCatching parseGraphPrimaryInputDimsBuf(modelBytes, start, end, primaryInputFallback)
                }
                pos = end
            }
            else -> break
        }
    }
    OnnxInputSymbolicDims()
}.getOrElse { OnnxInputSymbolicDims() }

private fun readProtobufVarintRaf(raf: RandomAccessFile, limit: Long): Long? {
    var result = 0L
    var shift = 0
    while (raf.filePointer < limit && shift < 64) {
        val b = raf.read()
        if (b < 0) return null
        result = result or ((b and 0x7F).toLong() shl shift)
        if ((b and 0x80) == 0) return result
        shift += 7
    }
    return null
}

private fun readProtobufVarintBuf(buf: ByteArray, start: Int, limit: Int): Pair<Long, Int>? {
    var pos = start
    var result = 0L
    var shift = 0
    while (pos < limit && shift < 64) {
        val b = buf[pos++].toInt() and 0xFF
        result = result or ((b and 0x7F).toLong() shl shift)
        if ((b and 0x80) == 0) return result to pos
        shift += 7
    }
    return null
}

private fun parseGraphPrimaryInputDimsRaf(
    raf: RandomAccessFile,
    graphStart: Long,
    graphEnd: Long,
    primaryInputFallback: String,
): OnnxInputSymbolicDims {
    var fallbackCandidate: OnnxInputSymbolicDims? = null
    var pos = graphStart
    while (pos < graphEnd) {
        raf.seek(pos)
        val tag = readProtobufVarintRaf(raf, graphEnd) ?: break
        val fieldNum = (tag ushr 3).toInt()
        val wireType = (tag and 7L).toInt()
        when (wireType) {
            0 -> {
                readProtobufVarintRaf(raf, graphEnd) ?: break
                pos = raf.filePointer
            }
            1 -> pos = raf.filePointer + 8L
            5 -> pos = raf.filePointer + 4L
            2 -> {
                val len = readProtobufVarintRaf(raf, graphEnd) ?: break
                val start = raf.filePointer
                val end = min(graphEnd, start + len)
                if (fieldNum == 11 && len in 1L..4096L) {
                    val viBytes = ByteArray(len.toInt())
                    raf.readFully(viBytes)
                    val parsed = parseValueInfoSymbolicDims(viBytes, 0, viBytes.size)
                    if (parsed != null) {
                        val nm = parsed.inputName.orEmpty()
                        if (nm == primaryInputFallback || !nm.contains("denoise", ignoreCase = true)) {
                            return parsed
                        }
                        if (fallbackCandidate == null) fallbackCandidate = parsed
                    }
                }
                pos = end
            }
            else -> break
        }
    }
    return fallbackCandidate ?: OnnxInputSymbolicDims()
}

private fun parseGraphPrimaryInputDimsBuf(
    buf: ByteArray,
    graphStart: Int,
    graphEnd: Int,
    primaryInputFallback: String,
): OnnxInputSymbolicDims {
    var fallbackCandidate: OnnxInputSymbolicDims? = null
    var pos = graphStart
    while (pos < graphEnd) {
        val (tag, next1) = readProtobufVarintBuf(buf, pos, graphEnd) ?: break
        pos = next1
        val fieldNum = (tag ushr 3).toInt()
        val wireType = (tag and 7L).toInt()
        when (wireType) {
            0 -> {
                val (_, next2) = readProtobufVarintBuf(buf, pos, graphEnd) ?: break
                pos = next2
            }
            1 -> pos += 8
            5 -> pos += 4
            2 -> {
                val (lenL, next2) = readProtobufVarintBuf(buf, pos, graphEnd) ?: break
                val start = next2
                val end = min(graphEnd.toLong(), start.toLong() + lenL).toInt()
                if (fieldNum == 11 && lenL in 1L..4096L) {
                    val parsed = parseValueInfoSymbolicDims(buf, start, end)
                    if (parsed != null) {
                        val nm = parsed.inputName.orEmpty()
                        if (nm == primaryInputFallback || !nm.contains("denoise", ignoreCase = true)) {
                            return parsed
                        }
                        if (fallbackCandidate == null) fallbackCandidate = parsed
                    }
                }
                pos = end
            }
            else -> break
        }
    }
    return fallbackCandidate ?: OnnxInputSymbolicDims()
}

private fun parseValueInfoSymbolicDims(buf: ByteArray, start: Int, end: Int): OnnxInputSymbolicDims? {
    var name: String? = null
    val dimParams = mutableListOf<String?>()
    var pos = start
    while (pos < end) {
        val (tag, next1) = readProtobufVarintBuf(buf, pos, end) ?: break
        pos = next1
        val fieldNum = (tag ushr 3).toInt()
        val wireType = (tag and 7L).toInt()
        when (wireType) {
            0 -> {
                val (_, next2) = readProtobufVarintBuf(buf, pos, end) ?: break
                pos = next2
            }
            1 -> pos += 8
            5 -> pos += 4
            2 -> {
                val (lenL, next2) = readProtobufVarintBuf(buf, pos, end) ?: break
                val s = next2
                val e = min(end.toLong(), s.toLong() + lenL).toInt()
                if (fieldNum == 1) {
                    name = String(buf, s, e - s, StandardCharsets.UTF_8)
                } else if (fieldNum == 2) {
                    parseTypeProtoDims(buf, s, e, dimParams)
                }
                pos = e
            }
            else -> break
        }
    }
    if (dimParams.size != 4) return null
    return OnnxInputSymbolicDims(
        inputName = name,
        batchDim = dimParams[0],
        heightDim = dimParams[2],
        widthDim = dimParams[3],
    )
}

private fun parseTypeProtoDims(buf: ByteArray, start: Int, end: Int, out: MutableList<String?>) {
    var pos = start
    while (pos < end) {
        val (tag, next1) = readProtobufVarintBuf(buf, pos, end) ?: break
        pos = next1
        val fieldNum = (tag ushr 3).toInt()
        val wireType = (tag and 7L).toInt()
        when (wireType) {
            0 -> {
                val (_, next2) = readProtobufVarintBuf(buf, pos, end) ?: break
                pos = next2
            }
            1 -> pos += 8
            5 -> pos += 4
            2 -> {
                val (lenL, next2) = readProtobufVarintBuf(buf, pos, end) ?: break
                val s = next2
                val e = min(end.toLong(), s.toLong() + lenL).toInt()
                if (fieldNum == 1) {
                    parseTensorTypeDims(buf, s, e, out)
                }
                pos = e
            }
            else -> break
        }
    }
}

private fun parseTensorTypeDims(buf: ByteArray, start: Int, end: Int, out: MutableList<String?>) {
    var pos = start
    while (pos < end) {
        val (tag, next1) = readProtobufVarintBuf(buf, pos, end) ?: break
        pos = next1
        val fieldNum = (tag ushr 3).toInt()
        val wireType = (tag and 7L).toInt()
        when (wireType) {
            0 -> {
                val (_, next2) = readProtobufVarintBuf(buf, pos, end) ?: break
                pos = next2
            }
            1 -> pos += 8
            5 -> pos += 4
            2 -> {
                val (lenL, next2) = readProtobufVarintBuf(buf, pos, end) ?: break
                val s = next2
                val e = min(end.toLong(), s.toLong() + lenL).toInt()
                if (fieldNum == 2) {
                    parseTensorShapeDims(buf, s, e, out)
                }
                pos = e
            }
            else -> break
        }
    }
}

private fun parseTensorShapeDims(buf: ByteArray, start: Int, end: Int, out: MutableList<String?>) {
    var pos = start
    while (pos < end) {
        val (tag, next1) = readProtobufVarintBuf(buf, pos, end) ?: break
        pos = next1
        val fieldNum = (tag ushr 3).toInt()
        val wireType = (tag and 7L).toInt()
        when (wireType) {
            0 -> {
                val (_, next2) = readProtobufVarintBuf(buf, pos, end) ?: break
                pos = next2
            }
            1 -> pos += 8
            5 -> pos += 4
            2 -> {
                val (lenL, next2) = readProtobufVarintBuf(buf, pos, end) ?: break
                val s = next2
                val e = min(end.toLong(), s.toLong() + lenL).toInt()
                if (fieldNum == 1) {
                    out += parseSingleDimensionParam(buf, s, e)
                }
                pos = e
            }
            else -> break
        }
    }
}

private fun parseSingleDimensionParam(buf: ByteArray, start: Int, end: Int): String? {
    var param: String? = null
    var pos = start
    while (pos < end) {
        val (tag, next1) = readProtobufVarintBuf(buf, pos, end) ?: break
        pos = next1
        val fieldNum = (tag ushr 3).toInt()
        val wireType = (tag and 7L).toInt()
        when (wireType) {
            0 -> {
                val (_, next2) = readProtobufVarintBuf(buf, pos, end) ?: break
                pos = next2
            }
            1 -> pos += 8
            5 -> pos += 4
            2 -> {
                val (lenL, next2) = readProtobufVarintBuf(buf, pos, end) ?: break
                val s = next2
                val e = min(end.toLong(), s.toLong() + lenL).toInt()
                if (fieldNum == 2) {
                    param = String(buf, s, e - s, StandardCharsets.UTF_8).takeIf { it.isNotBlank() }
                }
                pos = e
            }
            else -> break
        }
    }
    return param
}

internal fun createLocalOnnxSession(
    modelFile: File,
    tier: OnnxProviderTier,
    primaryInputFallback: String = "input",
    fixedBatchSize: Int? = null,
    fixedTileSize: Int? = null,
    symbolicDims: OnnxInputSymbolicDims? = null,
    preferNchw: Boolean = false,
    optimizedModelFile: File? = null,
    enableGraphCapture: Boolean = false,
    dawnCacheInterfaceAddress: Long = 0L,
    enableGeluApproximation: Boolean = false,
): LocalOnnxSession {
    val env = OrtEnvironment.getEnvironment()
    val allCores = max(1, Runtime.getRuntime().availableProcessors())
    val stdThreads = min(4, max(1, allCores / 2))
    val gpuHelperThreads = min(2, allCores)
    val options = OrtSession.SessionOptions()
    var appliedBatch: Int? = null
    var appliedTile: Int? = null
    var graphCaptureActive = false
    val useCachedOptimized = optimizedModelFile != null && optimizedModelFile.isFile && optimizedModelFile.length() > 0L
    val loadFile = if (useCachedOptimized) optimizedModelFile!! else modelFile
    var optPartFile: File? = null
    try {
        options.setOptimizationLevel(
            if (useCachedOptimized) {
                OrtSession.SessionOptions.OptLevel.BASIC_OPT
            } else {
                OrtSession.SessionOptions.OptLevel.ALL_OPT
            },
        )
        if (!useCachedOptimized && optimizedModelFile != null) {
            optimizedModelFile.parentFile?.mkdirs()
            val part = File(optimizedModelFile.parentFile, "${optimizedModelFile.name}.part")
            part.delete()
            optPartFile = part
            runCatching { options.setOptimizedModelFilePath(part.absolutePath) }
        }
        options.setMemoryPatternOptimization(true)
        options.setCPUArenaAllocator(true)
        options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
        runCatching { options.addConfigEntry("session.set_denormal_as_zero", "1") }
        runCatching { options.addConfigEntry("mlas.enable_gemm_fastmath_arm64_bfloat16", "1") }
        runCatching { options.addConfigEntry("optimization.enable_cast_chain_elimination", "1") }
        if (!useCachedOptimized) {
            runCatching { options.addConfigEntry("session.graph_optimizations_loop_level", "2") }
        }
        if (enableGeluApproximation) {
            runCatching { options.addConfigEntry("optimization.enable_gelu_approximation", "1") }
        }

        val dims = if (fixedBatchSize != null || fixedTileSize != null) {
            symbolicDims ?: readOnnxPrimaryInputSymbolicDims(loadFile, primaryInputFallback)
        } else {
            null
        }
        if (dims != null) {
            if (fixedBatchSize != null && fixedBatchSize > 0 && dims.batchDim != null) {
                if (runCatching { options.setSymbolicDimensionValue(dims.batchDim, fixedBatchSize.toLong()) }.isSuccess) {
                    appliedBatch = fixedBatchSize
                }
            }
            if (fixedTileSize != null && fixedTileSize > 0 && dims.heightDim != null && dims.widthDim != null) {
                val okH = runCatching { options.setSymbolicDimensionValue(dims.heightDim, fixedTileSize.toLong()) }.isSuccess
                val okW = runCatching { options.setSymbolicDimensionValue(dims.widthDim, fixedTileSize.toLong()) }.isSuccess
                if (okH && okW) appliedTile = fixedTileSize
            }
        }

        when (tier) {
            OnnxProviderTier.WEBGPU_VULKAN_FP16,
            OnnxProviderTier.WEBGPU_VULKAN_MAX -> {
                // Keep CPU helper threads quiet (no spin-wait, no competing XNNPACK) so the GPU gets the full SoC thermal/power budget.
                options.setIntraOpNumThreads(gpuHelperThreads)
                options.setInterOpNumThreads(1)
                runCatching { options.addConfigEntry("session.intra_op.allow_spinning", "0") }
                options.addConfigEntry("ep.webgpuexecutionprovider.dawnBackendType", "Vulkan")
                options.addConfigEntry("ep.webgpuexecutionprovider.powerPreference", "high-performance")
                options.addConfigEntry("ep.webgpuexecutionprovider.preferredLayout", if (preferNchw) "NCHW" else "NHWC")
                options.addConfigEntry("ep.webgpuexecutionprovider.enableInt64", "1")
                options.addConfigEntry("ep.webgpuexecutionprovider.storageBufferCacheMode", "bucket")
                options.addConfigEntry("ep.webgpuexecutionprovider.uniformBufferCacheMode", "bucket")
                options.addConfigEntry("ep.webgpuexecutionprovider.defaultBufferCacheMode", "bucket")
                options.addConfigEntry("ep.webgpuexecutionprovider.maxNumPendingDispatches", "128")
                options.addConfigEntry("ep.webgpuexecutionprovider.validationMode", "disabled")
                options.addConfigEntry("ep.webgpuexecutionprovider.enableRobustness", "0")
                options.addConfigEntry("ep.webgpuexecutionprovider.weightLoadAcceleration", "preferred")
                options.addConfigEntry("ep.webgpuexecutionprovider.preserveDevice", "1")
                if (enableGraphCapture && appliedBatch != null && appliedTile != null) {
                    options.addConfigEntry("ep.webgpuexecutionprovider.enableGraphCapture", "1")
                    graphCaptureActive = true
                }
                if (dawnCacheInterfaceAddress != 0L) {
                    options.addConfigEntry("ep.webgpuexecutionprovider.dawnCacheInterface", dawnCacheInterfaceAddress.toString())
                }
                options.addWebGPU(emptyMap())
            }
            OnnxProviderTier.WEBGPU_VULKAN_FP16_COMPAT,
            OnnxProviderTier.WEBGPU_VULKAN_COMPAT -> {
                options.setIntraOpNumThreads(gpuHelperThreads)
                options.setInterOpNumThreads(1)
                runCatching { options.addConfigEntry("session.intra_op.allow_spinning", "0") }
                options.addConfigEntry("ep.webgpuexecutionprovider.dawnBackendType", "Vulkan")
                options.addConfigEntry("ep.webgpuexecutionprovider.powerPreference", "high-performance")
                options.addConfigEntry("ep.webgpuexecutionprovider.storageBufferCacheMode", "bucket")
                options.addConfigEntry("ep.webgpuexecutionprovider.uniformBufferCacheMode", "bucket")
                options.addConfigEntry("ep.webgpuexecutionprovider.defaultBufferCacheMode", "bucket")
                options.addConfigEntry("ep.webgpuexecutionprovider.maxNumPendingDispatches", "64")
                options.addConfigEntry("ep.webgpuexecutionprovider.preserveDevice", "1")
                if (dawnCacheInterfaceAddress != 0L) {
                    options.addConfigEntry("ep.webgpuexecutionprovider.dawnCacheInterface", dawnCacheInterfaceAddress.toString())
                }
                options.addWebGPU(emptyMap())
            }
            OnnxProviderTier.NNAPI_GPU_STRICT -> {
                options.setIntraOpNumThreads(gpuHelperThreads)
                options.setInterOpNumThreads(1)
                runCatching { options.addConfigEntry("session.intra_op.allow_spinning", "0") }
                val flags = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    EnumSet.of(NNAPIFlags.USE_FP16, NNAPIFlags.CPU_DISABLED)
                } else {
                    EnumSet.of(NNAPIFlags.USE_FP16)
                }
                options.addNnapi(flags)
            }
            OnnxProviderTier.NNAPI_COMPAT -> {
                options.setIntraOpNumThreads(gpuHelperThreads)
                options.setInterOpNumThreads(1)
                runCatching { options.addConfigEntry("session.intra_op.allow_spinning", "0") }
                options.addNnapi(EnumSet.of(NNAPIFlags.USE_FP16))
            }
            OnnxProviderTier.CPU_MAX -> {
                options.setIntraOpNumThreads(allCores)
                options.setInterOpNumThreads(1)
                runCatching { options.addConfigEntry("session.intra_op.allow_spinning", "1") }
                runCatching {
                    options.addXnnpack(mapOf("intra_op_num_threads" to allCores.toString()))
                }
            }
            OnnxProviderTier.CPU_STANDARD -> {
                options.setIntraOpNumThreads(stdThreads)
                options.setInterOpNumThreads(1)
                runCatching {
                    options.addXnnpack(mapOf("intra_op_num_threads" to stdThreads.toString()))
                }
            }
        }
        val created = env.createSession(loadFile.absolutePath, options)
        if (optPartFile != null && optimizedModelFile != null && optPartFile.isFile && optPartFile.length() > 0L) {
            optimizedModelFile.delete()
            if (!optPartFile.renameTo(optimizedModelFile)) {
                optPartFile.delete()
            }
        }
        val graphStats = inspectOptimizedOnnxGraph(optimizedModelFile)
        val optFileBytes = if (optimizedModelFile != null && optimizedModelFile.isFile) optimizedModelFile.length() else 0L
        val inputName = created.inputNames.firstOrNull { !it.contains("denoise", ignoreCase = true) }
            ?: created.inputNames.firstOrNull()
            ?: primaryInputFallback
        val info = runCatching { created.inputInfo[inputName]?.info as? TensorInfo }.getOrNull()
        val dynamicBatch = appliedBatch != null || (info != null && info.shape.size == 4 && info.shape[0] <= 0L)
        return LocalOnnxSession(
            session = created,
            tier = tier,
            dynamicBatch = dynamicBatch,
            fixedBatchSize = appliedBatch,
            fixedTileSize = appliedTile,
            graphCaptureEnabled = graphCaptureActive,
            graphStats = graphStats,
            optFileBytes = optFileBytes,
        )
    } catch (t: Throwable) {
        optPartFile?.delete()
        if (useCachedOptimized) {
            optimizedModelFile?.delete()
        }
        throw t
    } finally {
        runCatching { options.close() }
    }
}
