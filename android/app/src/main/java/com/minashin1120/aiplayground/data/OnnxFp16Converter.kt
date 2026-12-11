// On-device FP32 -> FP16 ONNX ModelProto converter for mobile Vulkan/WebGPU ShaderF16 acceleration.
// Preserves FP32 graph I/O by wrapping primary input/output with Cast(FP32->FP16) and Cast(FP16->FP32),
// converts all FLOAT initializers, Constant/ConstantOfShape tensors, and Cast(to=FLOAT) nodes to FLOAT16.
package com.minashin1120.aiplayground.data

import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.charset.StandardCharsets
import kotlin.math.min

internal object OnnxFp16Converter {
    private const val ONNX_DTYPE_FLOAT = 1
    private const val ONNX_DTYPE_INT64 = 7
    private const val ONNX_DTYPE_BOOL = 9
    private const val ONNX_DTYPE_FLOAT16 = 10

    private class ParsedNodeMeta(
        val opType: String,
        val inputs: List<String>,
        val outputs: List<String>,
        val castTo: Int?,
        val constTensorDtype: Int?,
    )

    private class TensorMeta(
        val name: String?,
        val dtype: Int,
        val dims: List<Long>,
    )

    fun ensureFp16Model(srcFile: File, cacheDir: File, cacheKey: String): File {
        val safeKey = cacheKey.replace('/', '_').replace(Regex("[^A-Za-z0-9_.-]"), "_")
        val target = File(cacheDir, "${safeKey}_fp16_v3.onnx")
        if (target.isFile && target.length() > 0L) {
            return target
        }
        cacheDir.mkdirs()
        // Remove legacy v1/v2 FP16 caches so stale models do not linger on disk.
        runCatching { File(cacheDir, "${safeKey}_fp16.onnx").delete() }
        runCatching { File(cacheDir, "${safeKey}_fp16_v2.onnx").delete() }
        val fp32Bytes = srcFile.readBytes()
        val fp16Bytes = convertToFp16(fp32Bytes)
        val part = File(cacheDir, "${safeKey}_fp16_v3.onnx.part")
        part.delete()
        part.writeBytes(fp16Bytes)
        target.delete()
        if (!part.renameTo(target)) {
            part.delete()
            throw IllegalStateException("Failed to save FP16 ONNX model cache: ${target.name}")
        }
        return target
    }

    fun convertToFp16(modelBytes: ByteArray): ByteArray {
        val out = ByteArrayOutputStream(maxOf(1024, (modelBytes.size * 3) / 5))
        var pos = 0
        val end = modelBytes.size
        while (pos < end) {
            val fieldStart = pos
            val (tag, next1) = readVarint(modelBytes, pos, end) ?: break
            pos = next1
            val fieldNum = (tag ushr 3).toInt()
            val wireType = (tag and 7L).toInt()
            when (wireType) {
                0 -> {
                    val (_, next2) = readVarint(modelBytes, pos, end) ?: break
                    out.write(modelBytes, fieldStart, next2 - fieldStart)
                    pos = next2
                }
                1 -> {
                    val next2 = min(end, pos + 8)
                    out.write(modelBytes, fieldStart, next2 - fieldStart)
                    pos = next2
                }
                5 -> {
                    val next2 = min(end, pos + 4)
                    out.write(modelBytes, fieldStart, next2 - fieldStart)
                    pos = next2
                }
                2 -> {
                    val (lenL, next2) = readVarint(modelBytes, pos, end) ?: break
                    val payloadStart = next2
                    val payloadEnd = min(end.toLong(), payloadStart.toLong() + lenL).toInt()
                    if (fieldNum == 7) {
                        val graphBytes = convertGraphToFp16(modelBytes, payloadStart, payloadEnd)
                        writeLenDelimField(out, 7, graphBytes)
                    } else {
                        out.write(modelBytes, fieldStart, payloadEnd - fieldStart)
                    }
                    pos = payloadEnd
                }
                else -> {
                    out.write(modelBytes, fieldStart, end - fieldStart)
                    break
                }
            }
        }
        return out.toByteArray()
    }

    private fun convertGraphToFp16(buf: ByteArray, start: Int, end: Int): ByteArray {
        // Pass 1: find primary FLOAT input/output, initializer dtypes, and node metadata to separate
        // static shape/mask/scale subgraphs (kept FP32 so CPU ConstantFolding collapses them cleanly)
        // from runtime activation nodes (converted to FP16 for WebGPU ShaderF16 execution).
        var primaryInput: String? = null
        var primaryOutput: String? = null
        val initDtypes = HashMap<String, Int>()
        val initDims = HashMap<String, List<Long>>()
        val nodeMetas = ArrayList<ParsedNodeMeta>()
        var scanPos = start
        while (scanPos < end) {
            val (tag, next1) = readVarint(buf, scanPos, end) ?: break
            scanPos = next1
            val fn = (tag ushr 3).toInt()
            val wt = (tag and 7L).toInt()
            when (wt) {
                0 -> {
                    val (_, next2) = readVarint(buf, scanPos, end) ?: break
                    scanPos = next2
                }
                1 -> scanPos += 8
                5 -> scanPos += 4
                2 -> {
                    val (lenL, next2) = readVarint(buf, scanPos, end) ?: break
                    val ps = next2
                    val pe = min(end.toLong(), ps.toLong() + lenL).toInt()
                    when (fn) {
                        1 -> nodeMetas += parseNodeMeta(buf, ps, pe)
                        5 -> {
                            val meta = readTensorMeta(buf, ps, pe)
                            if (meta.name != null) {
                                initDtypes[meta.name] = meta.dtype
                                initDims[meta.name] = meta.dims
                            }
                        }
                        11 -> if (primaryInput == null) {
                            val (nm, dt) = readValueInfoNameAndDtype(buf, ps, pe)
                            if (nm != null && dt == ONNX_DTYPE_FLOAT && !nm.contains("denoise", ignoreCase = true)) {
                                primaryInput = nm
                            }
                        }
                        12 -> if (primaryOutput == null) {
                            val (nm, dt) = readValueInfoNameAndDtype(buf, ps, pe)
                            if (nm != null && dt == ONNX_DTYPE_FLOAT) {
                                primaryOutput = nm
                            }
                        }
                    }
                    scanPos = pe
                }
                else -> break
            }
        }
        val inName = primaryInput ?: "x"
        val outName = primaryOutput ?: "y"
        val fp16InName = "__fp16_in_$inName"
        val fp16OutName = "__fp16_out_$outName"

        val staticValues = HashSet<String>(initDtypes.keys)
        val valueDtype = HashMap<String, Int>(initDtypes)
        valueDtype[inName] = ONNX_DTYPE_FLOAT
        val nodeIsStatic = BooleanArray(nodeMetas.size)

        for (i in nodeMetas.indices) {
            val meta = nodeMetas[i]
            val isStatic = meta.opType == "Constant" ||
                meta.opType == "Shape" ||
                meta.inputs.all { it.isEmpty() || it in staticValues }
            nodeIsStatic[i] = isStatic
            val outDt = when (meta.opType) {
                "Constant" -> meta.constTensorDtype ?: 0
                "ConstantOfShape" -> meta.constTensorDtype ?: ONNX_DTYPE_FLOAT
                "Cast" -> meta.castTo ?: 0
                "Shape", "Range", "Size", "NonZero", "ArgMax", "ArgMin" -> ONNX_DTYPE_INT64
                "Equal", "Less", "Greater", "LessOrEqual", "GreaterOrEqual", "Not", "And", "Or", "Xor" -> ONNX_DTYPE_BOOL
                "Where" -> meta.inputs.getOrNull(1)?.let { valueDtype[it] } ?: 0
                else -> meta.inputs.firstOrNull()?.let { valueDtype[it] } ?: 0
            }
            for (o in meta.outputs) {
                if (o.isNotEmpty()) {
                    valueDtype[o] = outDt
                    if (isStatic) staticValues.add(o)
                }
            }
        }

        val staticUsedValues = HashSet<String>()
        val staticUsedFloatInits = HashSet<String>()
        val dynamicUsedFloatInits = HashSet<String>()
        val boundaryCandidateFloats = HashSet<String>()
        for (i in nodeMetas.indices) {
            val meta = nodeMetas[i]
            if (nodeIsStatic[i]) {
                for (inp in meta.inputs) {
                    if (inp.isNotEmpty()) {
                        staticUsedValues.add(inp)
                        if (initDtypes[inp] == ONNX_DTYPE_FLOAT) {
                            staticUsedFloatInits.add(inp)
                        }
                    }
                }
            } else {
                for (inp in meta.inputs) {
                    if (inp.isEmpty()) continue
                    if (initDtypes[inp] == ONNX_DTYPE_FLOAT) {
                        dynamicUsedFloatInits.add(inp)
                    } else if (inp in staticValues && valueDtype[inp] == ONNX_DTYPE_FLOAT) {
                        boundaryCandidateFloats.add(inp)
                    }
                }
            }
        }

        // Scalar/tensor Constant(FLOAT) nodes used exclusively by dynamic nodes (e.g. GELU constants)
        // are converted directly to FP16 so GeluFusion / BiasGeluFusion match without extra Cast nodes.
        val directFp16ConstIndices = HashSet<Int>()
        val directFp16ConstOutputs = HashSet<String>()
        for (i in nodeMetas.indices) {
            val meta = nodeMetas[i]
            if (meta.opType == "Constant" && meta.constTensorDtype == ONNX_DTYPE_FLOAT && meta.outputs.size == 1) {
                val out0 = meta.outputs[0]
                if (out0 in boundaryCandidateFloats && out0 !in staticUsedValues) {
                    directFp16ConstIndices.add(i)
                    directFp16ConstOutputs.add(out0)
                }
            }
        }

        val sharedStaticFloatInits = HashSet<String>()
        for (initName in staticUsedFloatInits) {
            if (initName in dynamicUsedFloatInits) {
                sharedStaticFloatInits.add(initName)
            }
        }

        val boundaryStaticFloats = HashSet<String>(boundaryCandidateFloats.size + sharedStaticFloatInits.size)
        for (v in boundaryCandidateFloats) {
            if (v !in directFp16ConstOutputs) boundaryStaticFloats.add(v)
        }
        boundaryStaticFloats.addAll(sharedStaticFloatInits)

        // Adjacent MatMul + Add pairs are planned for a single fused 2D Gemm (see OnnxFp16GemmFusion).
        val gemmFusion = OnnxFp16GemmFusion.plan(
            nodes = nodeMetas.map { OnnxFp16GemmNodeInfo(it.opType, it.inputs, it.outputs) },
            nodeIsStatic = nodeIsStatic,
            initDims = initDims,
            initDtypes = initDtypes,
            staticUsedFloatInits = staticUsedFloatInits,
        )
        val fusedGemmByMatMulIdx = gemmFusion.planByMatMulIndex
        val skippedAddIndices = gemmFusion.skippedAddIndices
        val neededKDims = gemmFusion.shapeKDims
        val neededNDims = gemmFusion.shapeNDims

        val out = ByteArrayOutputStream(maxOf(1024, ((end - start) * 3) / 5))
        var emittedInCast = false
        var emittedOutCast = false
        var emittedGemmInits = false
        var boundaryCastSeq = 0
        var fusedGemmSeq = 0

        fun emitGemmShapeInitsIfNeeded() {
            if (!emittedGemmInits && fusedGemmByMatMulIdx.isNotEmpty()) {
                emittedGemmInits = true
                writeLenDelimField(out, 5, buildInt64TensorProto("__fp16_gemm_slice_starts", longArrayOf(0L)))
                writeLenDelimField(out, 5, buildInt64TensorProto("__fp16_gemm_slice_ends", longArrayOf(-1L)))
                for (k in neededKDims) {
                    writeLenDelimField(out, 5, buildInt64TensorProto("__fp16_gemm_shape2d_$k", longArrayOf(-1L, k)))
                }
                for (n in neededNDims) {
                    writeLenDelimField(out, 5, buildInt64TensorProto("__fp16_gemm_shape_n_$n", longArrayOf(n)))
                }
            }
        }

        fun emitInputCastIfNeeded() {
            if (!emittedInCast) {
                emittedInCast = true
                writeLenDelimField(out, 1, buildCastNode(inName, fp16InName, ONNX_DTYPE_FLOAT16, "__fp16_cast_in"))
                for (initName in sharedStaticFloatInits) {
                    writeLenDelimField(
                        out,
                        1,
                        buildCastNode(
                            initName,
                            "__fp16_static_$initName",
                            ONNX_DTYPE_FLOAT16,
                            "__fp16_cast_init_${boundaryCastSeq++}",
                        ),
                    )
                }
            }
        }

        fun emitOutputCastIfNeeded() {
            if (!emittedOutCast) {
                emittedOutCast = true
                writeLenDelimField(out, 1, buildCastNode(fp16OutName, outName, ONNX_DTYPE_FLOAT, "__fp16_cast_out"))
            }
        }

        var nodeIdx = 0
        var pos = start
        while (pos < end) {
            val fieldStart = pos
            val (tag, next1) = readVarint(buf, pos, end) ?: break
            pos = next1
            val fn = (tag ushr 3).toInt()
            val wt = (tag and 7L).toInt()
            when (wt) {
                0 -> {
                    val (_, next2) = readVarint(buf, pos, end) ?: break
                    out.write(buf, fieldStart, next2 - fieldStart)
                    pos = next2
                }
                1 -> {
                    val next2 = min(end, pos + 8)
                    out.write(buf, fieldStart, next2 - fieldStart)
                    pos = next2
                }
                5 -> {
                    val next2 = min(end, pos + 4)
                    out.write(buf, fieldStart, next2 - fieldStart)
                    pos = next2
                }
                2 -> {
                    val (lenL, next2) = readVarint(buf, pos, end) ?: break
                    val ps = next2
                    val pe = min(end.toLong(), ps.toLong() + lenL).toInt()
                    when (fn) {
                        1 -> {
                            emitInputCastIfNeeded()
                            val curIdx = nodeIdx++
                            if (curIdx in skippedAddIndices) {
                                // Consumed by the preceding fused 2D Gemm plan.
                            } else {
                                val gemmPlan = fusedGemmByMatMulIdx[curIdx]
                                val keepFp32Static = curIdx < nodeIsStatic.size &&
                                    nodeIsStatic[curIdx] &&
                                    curIdx !in directFp16ConstIndices
                                if (gemmPlan != null) {
                                    val seq = fusedGemmSeq++
                                    val mappedA = when {
                                        gemmPlan.inputA == inName -> fp16InName
                                        gemmPlan.inputA in boundaryStaticFloats -> "__fp16_static_${gemmPlan.inputA}"
                                        else -> gemmPlan.inputA
                                    }
                                    val mappedOut = if (gemmPlan.finalOut == outName) fp16OutName else gemmPlan.finalOut
                                    val sAll = "__fp16_gemm_sall_$seq"
                                    val sPrefix = "__fp16_gemm_spfx_$seq"
                                    val sOut = "__fp16_gemm_sout_$seq"
                                    val a2d = "__fp16_gemm_a2d_$seq"
                                    val g2d = "__fp16_gemm_y2d_$seq"
                                    writeLenDelimField(out, 1, buildSimpleNode("Shape", listOf(mappedA), listOf(sAll), "__fp16_gemm_shape_$seq"))
                                    writeLenDelimField(
                                        out,
                                        1,
                                        buildSimpleNode(
                                            "Slice",
                                            listOf(sAll, "__fp16_gemm_slice_starts", "__fp16_gemm_slice_ends"),
                                            listOf(sPrefix),
                                            "__fp16_gemm_slice_$seq",
                                        ),
                                    )
                                    writeLenDelimField(
                                        out,
                                        1,
                                        buildConcatNode(
                                            listOf(sPrefix, "__fp16_gemm_shape_n_${gemmPlan.nDim}"),
                                            sOut,
                                            "__fp16_gemm_concat_$seq",
                                        ),
                                    )
                                    writeLenDelimField(
                                        out,
                                        1,
                                        buildSimpleNode(
                                            "Reshape",
                                            listOf(mappedA, "__fp16_gemm_shape2d_${gemmPlan.kDim}"),
                                            listOf(a2d),
                                            "__fp16_gemm_in_reshape_$seq",
                                        ),
                                    )
                                    writeLenDelimField(
                                        out,
                                        1,
                                        buildSimpleNode(
                                            "Gemm",
                                            listOf(a2d, gemmPlan.weightB, gemmPlan.biasC),
                                            listOf(g2d),
                                            "__fp16_gemm_$seq",
                                        ),
                                    )
                                    writeLenDelimField(
                                        out,
                                        1,
                                        buildSimpleNode(
                                            "Reshape",
                                            listOf(g2d, sOut),
                                            listOf(mappedOut),
                                            "__fp16_gemm_out_reshape_$seq",
                                        ),
                                    )
                                } else if (keepFp32Static) {
                                    // Keep static shape/mask/scale subgraph in FP32 so CPU ConstantFolding folds it completely.
                                    out.write(buf, fieldStart, pe - fieldStart)
                                    val meta = nodeMetas[curIdx]
                                    for (o in meta.outputs) {
                                        if (o in boundaryStaticFloats) {
                                            writeLenDelimField(
                                                out,
                                                1,
                                                buildCastNode(
                                                    o,
                                                    "__fp16_static_$o",
                                                    ONNX_DTYPE_FLOAT16,
                                                    "__fp16_cast_static_${boundaryCastSeq++}",
                                                ),
                                            )
                                        }
                                    }
                                } else {
                                    val newNode = convertNodeToFp16(
                                        buf = buf,
                                        start = ps,
                                        end = pe,
                                        inName = inName,
                                        fp16InName = fp16InName,
                                        outName = outName,
                                        fp16OutName = fp16OutName,
                                        boundaryStaticFloats = boundaryStaticFloats,
                                    )
                                    writeLenDelimField(out, 1, newNode)
                                }
                            }
                        }
                        5 -> {
                            if (emittedInCast) emitOutputCastIfNeeded()
                            emitGemmShapeInitsIfNeeded()
                            val (initName, initDt) = readTensorNameAndDtype(buf, ps, pe)
                            if (initDt == ONNX_DTYPE_FLOAT && initName != null && initName in staticUsedFloatInits) {
                                out.write(buf, fieldStart, pe - fieldStart)
                            } else {
                                val newInit = convertTensorProtoToFp16(buf, ps, pe)
                                writeLenDelimField(out, 5, newInit)
                            }
                        }
                        13 -> {
                            // Drop intermediate ValueInfoProto entries so ORT infers FP16 types cleanly.
                        }
                        else -> {
                            if (emittedInCast && fn != 1) emitOutputCastIfNeeded()
                            out.write(buf, fieldStart, pe - fieldStart)
                        }
                    }
                    pos = pe
                }
                else -> {
                    out.write(buf, fieldStart, end - fieldStart)
                    break
                }
            }
        }
        emitInputCastIfNeeded()
        emitOutputCastIfNeeded()
        emitGemmShapeInitsIfNeeded()
        return out.toByteArray()
    }

    private fun parseNodeMeta(buf: ByteArray, start: Int, end: Int): ParsedNodeMeta {
        var opType = ""
        val inputs = ArrayList<String>(4)
        val outputs = ArrayList<String>(2)
        var castTo: Int? = null
        var constTensorDtype: Int? = null
        var pos = start
        while (pos < end) {
            val (tag, next1) = readVarint(buf, pos, end) ?: break
            pos = next1
            val fn = (tag ushr 3).toInt()
            val wt = (tag and 7L).toInt()
            when (wt) {
                0 -> {
                    val (_, next2) = readVarint(buf, pos, end) ?: break
                    pos = next2
                }
                1 -> pos += 8
                5 -> pos += 4
                2 -> {
                    val (lenL, next2) = readVarint(buf, pos, end) ?: break
                    val ps = next2
                    val pe = min(end.toLong(), ps.toLong() + lenL).toInt()
                    when (fn) {
                        1 -> inputs += String(buf, ps, pe - ps, StandardCharsets.UTF_8)
                        2 -> outputs += String(buf, ps, pe - ps, StandardCharsets.UTF_8)
                        4 -> opType = String(buf, ps, pe - ps, StandardCharsets.UTF_8)
                        5 -> {
                            var attrName = ""
                            var attrInt: Int? = null
                            var attrTensorDt: Int? = null
                            var ap = ps
                            while (ap < pe) {
                                val (atag, anext1) = readVarint(buf, ap, pe) ?: break
                                ap = anext1
                                val afn = (atag ushr 3).toInt()
                                val awt = (atag and 7L).toInt()
                                when (awt) {
                                    0 -> {
                                        val (av, anext2) = readVarint(buf, ap, pe) ?: break
                                        if (afn == 3) attrInt = av.toInt()
                                        ap = anext2
                                    }
                                    1 -> ap += 8
                                    5 -> ap += 4
                                    2 -> {
                                        val (alenL, anext2) = readVarint(buf, ap, pe) ?: break
                                        val aps = anext2
                                        val ape = min(pe.toLong(), aps.toLong() + alenL).toInt()
                                        if (afn == 1) {
                                            attrName = String(buf, aps, ape - aps, StandardCharsets.UTF_8)
                                        } else if (afn == 5) {
                                            attrTensorDt = readTensorNameAndDtype(buf, aps, ape).second
                                        }
                                        ap = ape
                                    }
                                    else -> break
                                }
                            }
                            if (attrName == "to" && attrInt != null) castTo = attrInt
                            if (attrName == "value" && attrTensorDt != null) constTensorDtype = attrTensorDt
                        }
                    }
                    pos = pe
                }
                else -> break
            }
        }
        return ParsedNodeMeta(opType, inputs, outputs, castTo, constTensorDtype)
    }

    private fun readTensorMeta(buf: ByteArray, start: Int, end: Int): TensorMeta {
        var name: String? = null
        var dtype = 0
        val dims = ArrayList<Long>(4)
        var pos = start
        while (pos < end) {
            val (tag, next1) = readVarint(buf, pos, end) ?: break
            pos = next1
            val fn = (tag ushr 3).toInt()
            val wt = (tag and 7L).toInt()
            when (wt) {
                0 -> {
                    val (v, next2) = readVarint(buf, pos, end) ?: break
                    if (fn == 1) dims += v
                    else if (fn == 2) dtype = v.toInt()
                    pos = next2
                }
                1 -> pos += 8
                5 -> pos += 4
                2 -> {
                    val (lenL, next2) = readVarint(buf, pos, end) ?: break
                    val ps = next2
                    val pe = min(end.toLong(), ps.toLong() + lenL).toInt()
                    if (fn == 1) {
                        var dp = ps
                        while (dp < pe) {
                            val (dv, dnext) = readVarint(buf, dp, pe) ?: break
                            dims += dv
                            dp = dnext
                        }
                    } else if (fn == 8) {
                        name = String(buf, ps, pe - ps, StandardCharsets.UTF_8)
                    }
                    pos = pe
                }
                else -> break
            }
        }
        return TensorMeta(name, dtype, dims)
    }

    private fun readTensorNameAndDtype(buf: ByteArray, start: Int, end: Int): Pair<String?, Int> {
        val meta = readTensorMeta(buf, start, end)
        return meta.name to meta.dtype
    }

    private fun convertNodeToFp16(
        buf: ByteArray,
        start: Int,
        end: Int,
        inName: String,
        fp16InName: String,
        outName: String,
        fp16OutName: String,
        boundaryStaticFloats: Set<String>,
    ): ByteArray {
        var opType = ""
        var scanPos = start
        while (scanPos < end) {
            val (tag, next1) = readVarint(buf, scanPos, end) ?: break
            scanPos = next1
            val fn = (tag ushr 3).toInt()
            val wt = (tag and 7L).toInt()
            when (wt) {
                0 -> {
                    val (_, next2) = readVarint(buf, scanPos, end) ?: break
                    scanPos = next2
                }
                1 -> scanPos += 8
                5 -> scanPos += 4
                2 -> {
                    val (lenL, next2) = readVarint(buf, scanPos, end) ?: break
                    val ps = next2
                    val pe = min(end.toLong(), ps.toLong() + lenL).toInt()
                    if (fn == 4) opType = String(buf, ps, pe - ps, StandardCharsets.UTF_8)
                    scanPos = pe
                }
                else -> break
            }
        }

        val isCast = opType == "Cast"
        val isConstTensorOp = opType == "Constant" || opType == "ConstantOfShape"
        val out = ByteArrayOutputStream(maxOf(64, end - start))
        var pos = start
        while (pos < end) {
            val fieldStart = pos
            val (tag, next1) = readVarint(buf, pos, end) ?: break
            pos = next1
            val fn = (tag ushr 3).toInt()
            val wt = (tag and 7L).toInt()
            when (wt) {
                0 -> {
                    val (_, next2) = readVarint(buf, pos, end) ?: break
                    out.write(buf, fieldStart, next2 - fieldStart)
                    pos = next2
                }
                1 -> {
                    val next2 = min(end, pos + 8)
                    out.write(buf, fieldStart, next2 - fieldStart)
                    pos = next2
                }
                5 -> {
                    val next2 = min(end, pos + 4)
                    out.write(buf, fieldStart, next2 - fieldStart)
                    pos = next2
                }
                2 -> {
                    val (lenL, next2) = readVarint(buf, pos, end) ?: break
                    val ps = next2
                    val pe = min(end.toLong(), ps.toLong() + lenL).toInt()
                    when (fn) {
                        1 -> {
                            val s = String(buf, ps, pe - ps, StandardCharsets.UTF_8)
                            when {
                                s == inName -> writeStringField(out, 1, fp16InName)
                                s in boundaryStaticFloats -> writeStringField(out, 1, "__fp16_static_$s")
                                else -> out.write(buf, fieldStart, pe - fieldStart)
                            }
                        }
                        2 -> {
                            val s = String(buf, ps, pe - ps, StandardCharsets.UTF_8)
                            if (s == outName) {
                                writeStringField(out, 2, fp16OutName)
                            } else {
                                out.write(buf, fieldStart, pe - fieldStart)
                            }
                        }
                        5 -> {
                            if (isCast || isConstTensorOp) {
                                val newAttr = convertAttributeToFp16(buf, ps, pe, isCast, isConstTensorOp)
                                writeLenDelimField(out, 5, newAttr)
                            } else {
                                out.write(buf, fieldStart, pe - fieldStart)
                            }
                        }
                        else -> out.write(buf, fieldStart, pe - fieldStart)
                    }
                    pos = pe
                }
                else -> {
                    out.write(buf, fieldStart, end - fieldStart)
                    break
                }
            }
        }
        return out.toByteArray()
    }

    private fun convertAttributeToFp16(
        buf: ByteArray,
        start: Int,
        end: Int,
        isCast: Boolean,
        isConstTensorOp: Boolean,
    ): ByteArray {
        var attrName = ""
        var scanPos = start
        while (scanPos < end) {
            val (tag, next1) = readVarint(buf, scanPos, end) ?: break
            scanPos = next1
            val fn = (tag ushr 3).toInt()
            val wt = (tag and 7L).toInt()
            when (wt) {
                0 -> {
                    val (_, next2) = readVarint(buf, scanPos, end) ?: break
                    scanPos = next2
                }
                1 -> scanPos += 8
                5 -> scanPos += 4
                2 -> {
                    val (lenL, next2) = readVarint(buf, scanPos, end) ?: break
                    val ps = next2
                    val pe = min(end.toLong(), ps.toLong() + lenL).toInt()
                    if (fn == 1) attrName = String(buf, ps, pe - ps, StandardCharsets.UTF_8)
                    scanPos = pe
                }
                else -> break
            }
        }

        val rewriteCastTo = isCast && attrName == "to"
        val rewriteTensor = isConstTensorOp && attrName == "value"
        if (!rewriteCastTo && !rewriteTensor) {
            return buf.copyOfRange(start, end)
        }

        val out = ByteArrayOutputStream(maxOf(32, end - start))
        var pos = start
        while (pos < end) {
            val fieldStart = pos
            val (tag, next1) = readVarint(buf, pos, end) ?: break
            pos = next1
            val fn = (tag ushr 3).toInt()
            val wt = (tag and 7L).toInt()
            when (wt) {
                0 -> {
                    val (v, next2) = readVarint(buf, pos, end) ?: break
                    if (rewriteCastTo && fn == 3 && v == ONNX_DTYPE_FLOAT.toLong()) {
                        writeVarintField(out, 3, ONNX_DTYPE_FLOAT16.toLong())
                    } else {
                        out.write(buf, fieldStart, next2 - fieldStart)
                    }
                    pos = next2
                }
                1 -> {
                    val next2 = min(end, pos + 8)
                    out.write(buf, fieldStart, next2 - fieldStart)
                    pos = next2
                }
                5 -> {
                    val next2 = min(end, pos + 4)
                    out.write(buf, fieldStart, next2 - fieldStart)
                    pos = next2
                }
                2 -> {
                    val (lenL, next2) = readVarint(buf, pos, end) ?: break
                    val ps = next2
                    val pe = min(end.toLong(), ps.toLong() + lenL).toInt()
                    if (rewriteTensor && fn == 5) {
                        val newTensor = convertTensorProtoToFp16(buf, ps, pe)
                        writeLenDelimField(out, 5, newTensor)
                    } else {
                        out.write(buf, fieldStart, pe - fieldStart)
                    }
                    pos = pe
                }
                else -> {
                    out.write(buf, fieldStart, end - fieldStart)
                    break
                }
            }
        }
        return out.toByteArray()
    }

    private fun convertTensorProtoToFp16(buf: ByteArray, start: Int, end: Int): ByteArray {
        var dtype = 0
        var scanPos = start
        while (scanPos < end) {
            val (tag, next1) = readVarint(buf, scanPos, end) ?: break
            scanPos = next1
            val fn = (tag ushr 3).toInt()
            val wt = (tag and 7L).toInt()
            when (wt) {
                0 -> {
                    val (v, next2) = readVarint(buf, scanPos, end) ?: break
                    if (fn == 2) dtype = v.toInt()
                    scanPos = next2
                }
                1 -> scanPos += 8
                5 -> scanPos += 4
                2 -> {
                    val (lenL, next2) = readVarint(buf, scanPos, end) ?: break
                    scanPos = min(end.toLong(), next2.toLong() + lenL).toInt()
                }
                else -> break
            }
        }
        if (dtype != ONNX_DTYPE_FLOAT) {
            return buf.copyOfRange(start, end)
        }

        val out = ByteArrayOutputStream(maxOf(32, (end - start) / 2 + 32))
        val unpackedFloats = ByteArrayOutputStream()
        var pos = start
        while (pos < end) {
            val fieldStart = pos
            val (tag, next1) = readVarint(buf, pos, end) ?: break
            pos = next1
            val fn = (tag ushr 3).toInt()
            val wt = (tag and 7L).toInt()
            when (wt) {
                0 -> {
                    val (_, next2) = readVarint(buf, pos, end) ?: break
                    if (fn == 2) {
                        writeVarintField(out, 2, ONNX_DTYPE_FLOAT16.toLong())
                    } else {
                        out.write(buf, fieldStart, next2 - fieldStart)
                    }
                    pos = next2
                }
                1 -> {
                    val next2 = min(end, pos + 8)
                    out.write(buf, fieldStart, next2 - fieldStart)
                    pos = next2
                }
                5 -> {
                    val next2 = min(end, pos + 4)
                    if (fn == 4 && next2 - pos == 4) {
                        val half = floatBitsToHalfBits(readIntLE(buf, pos))
                        unpackedFloats.write(half and 0xFF)
                        unpackedFloats.write((half ushr 8) and 0xFF)
                    } else {
                        out.write(buf, fieldStart, next2 - fieldStart)
                    }
                    pos = next2
                }
                2 -> {
                    val (lenL, next2) = readVarint(buf, pos, end) ?: break
                    val ps = next2
                    val pe = min(end.toLong(), ps.toLong() + lenL).toInt()
                    if ((fn == 9 || fn == 4) && (pe - ps) % 4 == 0) {
                        val count = (pe - ps) / 4
                        val fp16Raw = ByteArray(count * 2)
                        var src = ps
                        var dst = 0
                        while (src < pe) {
                            val half = floatBitsToHalfBits(readIntLE(buf, src))
                            fp16Raw[dst++] = (half and 0xFF).toByte()
                            fp16Raw[dst++] = ((half ushr 8) and 0xFF).toByte()
                            src += 4
                        }
                        if (fn == 9) {
                            writeLenDelimField(out, 9, fp16Raw)
                        } else {
                            unpackedFloats.write(fp16Raw)
                        }
                    } else {
                        out.write(buf, fieldStart, pe - fieldStart)
                    }
                    pos = pe
                }
                else -> {
                    out.write(buf, fieldStart, end - fieldStart)
                    break
                }
            }
        }
        if (unpackedFloats.size() > 0) {
            writeLenDelimField(out, 9, unpackedFloats.toByteArray())
        }
        return out.toByteArray()
    }

    private fun buildCastNode(inputName: String, outputName: String, toDtype: Int, nodeName: String): ByteArray =
        OnnxProtoIo.buildCastNode(inputName, outputName, toDtype, nodeName)

    private fun buildSimpleNode(
        opType: String,
        inputs: List<String>,
        outputs: List<String>,
        nodeName: String,
    ): ByteArray = OnnxProtoIo.buildSimpleNode(opType, inputs, outputs, nodeName)

    private fun buildConcatNode(
        inputs: List<String>,
        outputName: String,
        nodeName: String,
    ): ByteArray = OnnxProtoIo.buildConcatNode(inputs, outputName, nodeName)

    private fun buildInt64TensorProto(name: String, values: LongArray): ByteArray =
        OnnxProtoIo.buildInt64TensorProto(name, values)

    private fun readValueInfoNameAndDtype(buf: ByteArray, start: Int, end: Int): Pair<String?, Int> {
        var name: String? = null
        var dtype = 0
        var pos = start
        while (pos < end) {
            val (tag, next1) = readVarint(buf, pos, end) ?: break
            pos = next1
            val fn = (tag ushr 3).toInt()
            val wt = (tag and 7L).toInt()
            when (wt) {
                0 -> {
                    val (_, next2) = readVarint(buf, pos, end) ?: break
                    pos = next2
                }
                1 -> pos += 8
                5 -> pos += 4
                2 -> {
                    val (lenL, next2) = readVarint(buf, pos, end) ?: break
                    val ps = next2
                    val pe = min(end.toLong(), ps.toLong() + lenL).toInt()
                    if (fn == 1) {
                        name = String(buf, ps, pe - ps, StandardCharsets.UTF_8)
                    } else if (fn == 2) {
                        dtype = readTypeProtoElemType(buf, ps, pe)
                    }
                    pos = pe
                }
                else -> break
            }
        }
        return name to dtype
    }

    private fun readTypeProtoElemType(buf: ByteArray, start: Int, end: Int): Int {
        var pos = start
        while (pos < end) {
            val (tag, next1) = readVarint(buf, pos, end) ?: break
            pos = next1
            val fn = (tag ushr 3).toInt()
            val wt = (tag and 7L).toInt()
            when (wt) {
                0 -> {
                    val (_, next2) = readVarint(buf, pos, end) ?: break
                    pos = next2
                }
                1 -> pos += 8
                5 -> pos += 4
                2 -> {
                    val (lenL, next2) = readVarint(buf, pos, end) ?: break
                    val ps = next2
                    val pe = min(end.toLong(), ps.toLong() + lenL).toInt()
                    if (fn == 1) {
                        var tp = ps
                        while (tp < pe) {
                            val (tt, tnext1) = readVarint(buf, tp, pe) ?: break
                            tp = tnext1
                            val tfn = (tt ushr 3).toInt()
                            val twt = (tt and 7L).toInt()
                            when (twt) {
                                0 -> {
                                    val (tv, tnext2) = readVarint(buf, tp, pe) ?: break
                                    if (tfn == 1) return tv.toInt()
                                    tp = tnext2
                                }
                                1 -> tp += 8
                                5 -> tp += 4
                                2 -> {
                                    val (tl, tnext2) = readVarint(buf, tp, pe) ?: break
                                    tp = min(pe.toLong(), tnext2.toLong() + tl).toInt()
                                }
                                else -> break
                            }
                        }
                    }
                    pos = pe
                }
                else -> break
            }
        }
        return 0
    }

    fun floatToHalfBits(value: Float): Int = floatBitsToHalfBits(java.lang.Float.floatToRawIntBits(value))

    private fun floatBitsToHalfBits(bits: Int): Int {
        val sign = (bits ushr 16) and 0x8000
        val exp = (bits ushr 23) and 0xFF
        val mant = bits and 0x007FFFFF
        if (exp == 0xFF) {
            // NaN or Inf
            return if (mant != 0) sign or 0x7E00 else sign or 0x7C00
        }
        val newExp = exp - 127 + 15
        if (newExp >= 31) {
            // Clamp finite overflow to max finite FP16 (65504.0 = 0x7BFF) instead of Inf.
            return sign or 0x7BFF
        }
        if (newExp <= 0) {
            if (newExp < -10) return sign
            val shifted = (mant or 0x00800000) ushr (1 - newExp)
            val rounded = (shifted + 0x00001000 + ((shifted ushr 13) and 1)) ushr 13
            return sign or rounded
        }
        val roundBit = 0x00001000
        val roundedMant = mant + roundBit - 1 + ((mant ushr 13) and 1)
        if ((roundedMant and 0x00800000) != 0) {
            val incExp = newExp + 1
            return if (incExp >= 31) sign or 0x7BFF else sign or (incExp shl 10)
        }
        return sign or (newExp shl 10) or (roundedMant ushr 13)
    }

    private fun readIntLE(buf: ByteArray, pos: Int): Int =
        (buf[pos].toInt() and 0xFF) or
            ((buf[pos + 1].toInt() and 0xFF) shl 8) or
            ((buf[pos + 2].toInt() and 0xFF) shl 16) or
            ((buf[pos + 3].toInt() and 0xFF) shl 24)

    private fun readVarint(buf: ByteArray, start: Int, limit: Int): Pair<Long, Int>? =
        OnnxProtoIo.readVarint(buf, start, limit)

    private fun writeVarintField(out: ByteArrayOutputStream, fieldNum: Int, value: Long) =
        OnnxProtoIo.writeVarintField(out, fieldNum, value)

    private fun writeLenDelimField(out: ByteArrayOutputStream, fieldNum: Int, payload: ByteArray) =
        OnnxProtoIo.writeLenDelimField(out, fieldNum, payload)

    private fun writeStringField(out: ByteArrayOutputStream, fieldNum: Int, text: String) =
        OnnxProtoIo.writeStringField(out, fieldNum, text)
}
