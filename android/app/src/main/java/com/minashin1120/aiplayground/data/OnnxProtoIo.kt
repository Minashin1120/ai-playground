// Low-level protobuf helpers shared by the FP16 ONNX converter.
package com.minashin1120.aiplayground.data

import java.io.ByteArrayOutputStream
import java.nio.charset.StandardCharsets

internal object OnnxProtoIo {
    private const val ONNX_DTYPE_INT64 = 7

    fun readVarint(buf: ByteArray, start: Int, limit: Int): Pair<Long, Int>? {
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

    fun writeVarintField(out: ByteArrayOutputStream, fieldNum: Int, value: Long) {
        writeVarint(out, (fieldNum.toLong() shl 3))
        writeVarint(out, value)
    }

    fun writeLenDelimField(out: ByteArrayOutputStream, fieldNum: Int, payload: ByteArray) {
        writeVarint(out, (fieldNum.toLong() shl 3) or 2L)
        writeVarint(out, payload.size.toLong())
        out.write(payload)
    }

    fun writeStringField(out: ByteArrayOutputStream, fieldNum: Int, text: String) {
        writeLenDelimField(out, fieldNum, text.toByteArray(StandardCharsets.UTF_8))
    }

    fun buildCastNode(inputName: String, outputName: String, toDtype: Int, nodeName: String): ByteArray {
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

    fun buildSimpleNode(
        opType: String,
        inputs: List<String>,
        outputs: List<String>,
        nodeName: String,
    ): ByteArray {
        val node = ByteArrayOutputStream(64)
        for (inp in inputs) writeStringField(node, 1, inp)
        for (outp in outputs) writeStringField(node, 2, outp)
        writeStringField(node, 3, nodeName)
        writeStringField(node, 4, opType)
        return node.toByteArray()
    }

    fun buildConcatNode(
        inputs: List<String>,
        outputName: String,
        nodeName: String,
    ): ByteArray {
        val attr = ByteArrayOutputStream(24)
        writeStringField(attr, 1, "axis")
        writeVarintField(attr, 3, 0L)
        writeVarintField(attr, 20, 2L) // AttributeProto.INT

        val node = ByteArrayOutputStream(64)
        for (inp in inputs) writeStringField(node, 1, inp)
        writeStringField(node, 2, outputName)
        writeStringField(node, 3, nodeName)
        writeStringField(node, 4, "Concat")
        writeLenDelimField(node, 5, attr.toByteArray())
        return node.toByteArray()
    }

    fun buildInt64TensorProto(name: String, values: LongArray): ByteArray {
        val raw = ByteArray(values.size * 8)
        for (i in values.indices) {
            val v = values[i]
            val off = i * 8
            raw[off] = (v and 0xFFL).toByte()
            raw[off + 1] = ((v ushr 8) and 0xFFL).toByte()
            raw[off + 2] = ((v ushr 16) and 0xFFL).toByte()
            raw[off + 3] = ((v ushr 24) and 0xFFL).toByte()
            raw[off + 4] = ((v ushr 32) and 0xFFL).toByte()
            raw[off + 5] = ((v ushr 40) and 0xFFL).toByte()
            raw[off + 6] = ((v ushr 48) and 0xFFL).toByte()
            raw[off + 7] = ((v ushr 56) and 0xFFL).toByte()
        }
        val tensor = ByteArrayOutputStream(32 + raw.size)
        writeVarintField(tensor, 1, values.size.toLong()) // dims = [values.size]
        writeVarintField(tensor, 2, ONNX_DTYPE_INT64.toLong())
        writeStringField(tensor, 8, name)
        writeLenDelimField(tensor, 9, raw)
        return tensor.toByteArray()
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
}
