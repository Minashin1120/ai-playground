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
    private const val ONNX_DTYPE_FLOAT16 = 10

    fun ensureFp16Model(srcFile: File, cacheDir: File, cacheKey: String): File {
        val safeKey = cacheKey.replace('/', '_').replace(Regex("[^A-Za-z0-9_.-]"), "_")
        val target = File(cacheDir, "${safeKey}_fp16.onnx")
        if (target.isFile && target.length() > 0L) {
            return target
        }
        cacheDir.mkdirs()
        val fp32Bytes = srcFile.readBytes()
        val fp16Bytes = convertToFp16(fp32Bytes)
        val part = File(cacheDir, "${safeKey}_fp16.onnx.part")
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
        // Pass 1: find primary FLOAT input and output names.
        var primaryInput: String? = null
        var primaryOutput: String? = null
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
                    if (fn == 11 && primaryInput == null) {
                        val (nm, dt) = readValueInfoNameAndDtype(buf, ps, pe)
                        if (nm != null && dt == ONNX_DTYPE_FLOAT && !nm.contains("denoise", ignoreCase = true)) {
                            primaryInput = nm
                        }
                    } else if (fn == 12 && primaryOutput == null) {
                        val (nm, dt) = readValueInfoNameAndDtype(buf, ps, pe)
                        if (nm != null && dt == ONNX_DTYPE_FLOAT) {
                            primaryOutput = nm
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

        val out = ByteArrayOutputStream(maxOf(1024, ((end - start) * 3) / 5))
        var emittedInCast = false
        var emittedOutCast = false

        fun emitInputCastIfNeeded() {
            if (!emittedInCast) {
                emittedInCast = true
                writeLenDelimField(out, 1, buildCastNode(inName, fp16InName, ONNX_DTYPE_FLOAT16, "__fp16_cast_in"))
            }
        }

        fun emitOutputCastIfNeeded() {
            if (!emittedOutCast) {
                emittedOutCast = true
                writeLenDelimField(out, 1, buildCastNode(fp16OutName, outName, ONNX_DTYPE_FLOAT, "__fp16_cast_out"))
            }
        }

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
                            val newNode = convertNodeToFp16(buf, ps, pe, inName, fp16InName, outName, fp16OutName)
                            writeLenDelimField(out, 1, newNode)
                        }
                        5 -> {
                            if (emittedInCast) emitOutputCastIfNeeded()
                            val newInit = convertTensorProtoToFp16(buf, ps, pe)
                            writeLenDelimField(out, 5, newInit)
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
        return out.toByteArray()
    }

    private fun convertNodeToFp16(
        buf: ByteArray,
        start: Int,
        end: Int,
        inName: String,
        fp16InName: String,
        outName: String,
        fp16OutName: String,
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
                            if (s == inName) {
                                writeStringField(out, 1, fp16InName)
                            } else {
                                out.write(buf, fieldStart, pe - fieldStart)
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

    private fun buildCastNode(inputName: String, outputName: String, toDtype: Int, nodeName: String): ByteArray {
        val attr = ByteArrayOutputStream(24)
        writeStringField(attr, 1, "to")
        writeVarintField(attr, 3, toDtype.toLong())
        writeVarintField(attr, 20, 2L) // AttributeProto.INT

        val node = ByteArrayOutputStream(64)
        writeStringField(node, 1, inputName)
        writeStringField(node, 2, outputName)
        writeStringField(node, 3, nodeName)
        writeStringField(node, 4, "Cast")
        writeLenDelimField(node, 5, attr.toByteArray())
        return node.toByteArray()
    }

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

    private fun readVarint(buf: ByteArray, start: Int, limit: Int): Pair<Long, Int>? {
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

    private fun writeVarint(out: ByteArrayOutputStream, value: Long) {
        var v = value
        while (true) {
            if ((v and 0x7FL.inv()) == 0L) {
                out.write(v.toInt())
                return
            }
            out.write(((v.toInt() and 0x7F) or 0x80))
            v = v ushr 7
        }
    }

    private fun writeVarintField(out: ByteArrayOutputStream, fieldNum: Int, value: Long) {
        writeVarint(out, (fieldNum.toLong() shl 3))
        writeVarint(out, value)
    }

    private fun writeLenDelimField(out: ByteArrayOutputStream, fieldNum: Int, payload: ByteArray) {
        writeVarint(out, (fieldNum.toLong() shl 3) or 2L)
        writeVarint(out, payload.size.toLong())
        out.write(payload)
    }

    private fun writeStringField(out: ByteArrayOutputStream, fieldNum: Int, text: String) {
        writeLenDelimField(out, fieldNum, text.toByteArray(StandardCharsets.UTF_8))
    }
}
