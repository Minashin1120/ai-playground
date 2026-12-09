// Official Real-ESRGAN ONNX Model Catalog (BSD-3-Clause, Copyright (c) 2021 Xintao Wang)
// Pinned SHA-256 digests match static/js/realesrgan_worker.js on Web.
package com.minashin1120.aiplayground.data

import java.util.Locale
import kotlin.math.roundToInt

data class RealEsrganOptions(
    val model: String = RealEsrganCatalog.DEFAULT_MODEL,
    val outscale: String = RealEsrganCatalog.OUTSCALE_AUTO,
    val denoise: Float = 1.0f,
    val computeMode: String = RealEsrganCatalog.COMPUTE_STANDARD,
)

data class RealEsrganModelSpec(
    val key: String,
    val label: String,
    val url: String,
    val localFileName: String,
    val sizeBytes: Long,
    val sha256: String,
    val netScale: Int,
    val supportsDenoise: Boolean,
    val archTier: String,
)

object RealEsrganCatalog {
    const val DEFAULT_MODEL = "realesr-general-x4v3"
    const val OUTSCALE_AUTO = "auto"
    const val COMPUTE_STANDARD = "standard"
    const val COMPUTE_GPU_MAX = "gpu_max"

    val LICENSE_TEXT: String = listOf(
        "Real-ESRGAN — BSD 3-Clause License",
        "Copyright (c) 2021, Xintao Wang (https://github.com/xinntao/Real-ESRGAN)",
        "",
        "Redistribution and use in source and binary forms, with or without",
        "modification, are permitted provided that the following conditions are met:",
        "1. Redistributions of source code must retain the above copyright notice,",
        "   this list of conditions and the following disclaimer.",
        "2. Redistributions in binary form must reproduce the above copyright notice,",
        "   this list of conditions and the following disclaimer in the documentation",
        "   and/or other materials provided with the distribution.",
        "3. Neither the name of the copyright holder nor the names of its contributors",
        "   may be used to endorse or promote products derived from this software",
        "   without specific prior written permission.",
        "",
        "ONNX Runtime — MIT License",
        "Copyright (c) Microsoft Corporation (https://github.com/microsoft/onnxruntime)",
    ).joinToString("\n")

    val MODELS: List<RealEsrganModelSpec> = listOf(
        RealEsrganModelSpec(
            key = "realesr-general-x4v3",
            label = "General v3",
            url = "https://huggingface.co/universonic/RealESRGAN/resolve/main/realesr-general-x4v3_fp32.onnx",
            localFileName = "realesr-general-x4v3_fp32.onnx",
            sizeBytes = 9740663L,
            sha256 = "a28b28e5746ccdfc37c2f9b72b1a72b99971863c2f478bb3df8ef6c6f28d00d8",
            netScale = 4,
            supportsDenoise = true,
            archTier = "compact",
        ),
        RealEsrganModelSpec(
            key = "RealESRGAN_x4plus",
            label = "x4plus",
            url = "https://huggingface.co/universonic/RealESRGAN/resolve/main/RealESRGAN_x4plus_fp32.onnx",
            localFileName = "RealESRGAN_x4plus_fp32.onnx",
            sizeBytes = 67051997L,
            sha256 = "da8f300d2199427a57821ac34762b4f3fbab8f6df1c6d189422f885b59ff5d23",
            netScale = 4,
            supportsDenoise = false,
            archTier = "heavy",
        ),
        RealEsrganModelSpec(
            key = "RealESRGAN_x2plus",
            label = "x2plus",
            url = "https://huggingface.co/SceneWorks/real-esrgan-onnx/resolve/main/real_esrgan_x2.onnx",
            localFileName = "RealESRGAN_x2plus_fp32.onnx",
            sizeBytes = 67073434L,
            sha256 = "7115ba92e8a1bfa63d68558ef006ef3d91273a068d321b1439f8bb1c9179002c",
            netScale = 2,
            supportsDenoise = false,
            archTier = "heavy",
        ),
        RealEsrganModelSpec(
            key = "RealESRGAN_x4plus_anime_6B",
            label = "x4plus Anime 6B",
            url = "https://huggingface.co/universonic/RealESRGAN/resolve/main/RealESRGAN_x4plus_anime_6B_fp32.onnx",
            localFileName = "RealESRGAN_x4plus_anime_6B_fp32.onnx",
            sizeBytes = 17940340L,
            sha256 = "02dd2b6bf200f50ac95dfd4c2e03210a66c912001fb9639d8081d23519a10f13",
            netScale = 4,
            supportsDenoise = false,
            archTier = "medium",
        ),
        RealEsrganModelSpec(
            key = "realesr-animevideov3",
            label = "AnimeVideo v3",
            url = "https://huggingface.co/universonic/RealESRGAN/resolve/main/realesr-animevideov3_fp32.onnx",
            localFileName = "realesr-animevideov3_fp32.onnx",
            sizeBytes = 2493261L,
            sha256 = "0a25cdd3cdfded5566850fe9d9dcb5e08335fbf2e7bb0da73adbb12b020c7ba2",
            netScale = 4,
            supportsDenoise = false,
            archTier = "compact",
        ),
    )

    val BY_KEY: Map<String, RealEsrganModelSpec> = MODELS.associateBy { it.key }

    fun normalizeOptions(raw: RealEsrganOptions): RealEsrganOptions {
        val model = if (raw.model in BY_KEY) raw.model else DEFAULT_MODEL
        val outRaw = raw.outscale.trim().lowercase(Locale.US)
        val outscale = when (outRaw) {
            "1", "2", "3", "4" -> outRaw
            else -> OUTSCALE_AUTO
        }
        val dn = if (raw.denoise.isFinite()) {
            (raw.denoise.coerceIn(0f, 1f) * 100f).roundToInt() / 100f
        } else {
            1.0f
        }
        val computeMode = if (raw.computeMode == COMPUTE_GPU_MAX) COMPUTE_GPU_MAX else COMPUTE_STANDARD
        return RealEsrganOptions(model = model, outscale = outscale, denoise = dn, computeMode = computeMode)
    }

    fun resolve(raw: RealEsrganOptions): RealEsrganModelSpec {
        val norm = normalizeOptions(raw)
        return BY_KEY[norm.model] ?: MODELS.first()
    }

    fun effectiveScale(raw: RealEsrganOptions): Int {
        val norm = normalizeOptions(raw)
        val spec = resolve(norm)
        return norm.outscale.toIntOrNull() ?: spec.netScale
    }

    fun formatSummary(raw: RealEsrganOptions): String {
        val norm = normalizeOptions(raw)
        val spec = resolve(norm)
        val scale = effectiveScale(norm)
        val parts = mutableListOf(spec.label, "${scale}x")
        if (spec.supportsDenoise) {
            val dnStr = String.format(Locale.US, "%.2f", norm.denoise).removeSuffix("0")
            parts += "dn=$dnStr"
        }
        if (norm.computeMode == COMPUTE_GPU_MAX) {
            parts += "GPU最大"
        }
        return parts.joinToString(" / ")
    }

    fun buildOutputFileName(name: String?, raw: RealEsrganOptions): String {
        val scale = effectiveScale(raw)
        val trimmed = (name ?: "image").substringAfterLast('/').substringAfterLast('\\')
        val base = trimmed.substringBeforeLast('.', trimmed).ifBlank { "image" }
        val clean = base.replace(Regex("_realesrgan(_\\dx)?$", RegexOption.IGNORE_CASE), "")
        return "${clean}_realesrgan_${scale}x.png"
    }
}
