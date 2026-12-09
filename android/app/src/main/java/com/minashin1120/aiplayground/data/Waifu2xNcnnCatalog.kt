// Official waifu2x-ncnn-vulkan CUNet FP16 model catalog (MIT License, nihui/waifu2x-ncnn-vulkan).
package com.minashin1120.aiplayground.data

data class Waifu2xNcnnModelSpec(
    val key: String,
    val scale: Int,
    val prepadding: Int,
    val paramFileName: String,
    val paramSizeBytes: Long,
    val paramSha256: String,
    val binFileName: String,
    val binSizeBytes: Long,
    val binSha256: String,
) {
    val paramUrl: String get() = Waifu2xNcnnCatalog.MODEL_BASE_URL + paramFileName
    val binUrl: String get() = Waifu2xNcnnCatalog.MODEL_BASE_URL + binFileName
    val localParamName: String get() = "cunet_$paramFileName"
    val localBinName: String get() = "cunet_$binFileName"
    val totalSizeBytes: Long get() = paramSizeBytes + binSizeBytes
}

object Waifu2xNcnnCatalog {
    const val MODEL_BASE_URL =
        "https://raw.githubusercontent.com/nihui/waifu2x-ncnn-vulkan/master/models/models-cunet/"

    private const val PARAM_1X_SHA256 = "4513ef004281bd50cdbed325df500df9aec154e8495190f578f09414c75f10f9"
    private const val PARAM_2X_SHA256 = "ccc3b2f1c9fad829ecdda40cac8dc853fcddf14917170efba888b256fbf9074a"

    val MODELS: Map<String, Waifu2xNcnnModelSpec> = linkedMapOf(
        "cunet/art/1x/0" to Waifu2xNcnnModelSpec(
            key = "cunet/art/1x/0", scale = 1, prepadding = 28,
            paramFileName = "noise0_model.param", paramSizeBytes = 7231L, paramSha256 = PARAM_1X_SHA256,
            binFileName = "noise0_model.bin", binSizeBytes = 2767568L,
            binSha256 = "b15c356a36bcbf6fb8c2f1404ca016fd917d4e45426bcf41f7a3867022fdd7b0",
        ),
        "cunet/art/2x/0" to Waifu2xNcnnModelSpec(
            key = "cunet/art/2x/0", scale = 2, prepadding = 18,
            paramFileName = "noise0_scale2.0x_model.param", paramSizeBytes = 7249L, paramSha256 = PARAM_2X_SHA256,
            binFileName = "noise0_scale2.0x_model.bin", binSizeBytes = 2776400L,
            binSha256 = "5329a9375c9cfb64a60a2903fd8ae6e2851d9b069556bf025dbab9d0216fb27c",
        ),
        "cunet/art/1x/1" to Waifu2xNcnnModelSpec(
            key = "cunet/art/1x/1", scale = 1, prepadding = 28,
            paramFileName = "noise1_model.param", paramSizeBytes = 7231L, paramSha256 = PARAM_1X_SHA256,
            binFileName = "noise1_model.bin", binSizeBytes = 2767568L,
            binSha256 = "3407cb87c2503cbd69f8a6703b31bc4949a72080a3e1b1e536dba8bdbfad934f",
        ),
        "cunet/art/2x/1" to Waifu2xNcnnModelSpec(
            key = "cunet/art/2x/1", scale = 2, prepadding = 18,
            paramFileName = "noise1_scale2.0x_model.param", paramSizeBytes = 7249L, paramSha256 = PARAM_2X_SHA256,
            binFileName = "noise1_scale2.0x_model.bin", binSizeBytes = 2776400L,
            binSha256 = "862c0e40f3df956ff57bd4d168c85dea5d375b614077fdddd3ac8cfdb9a686da",
        ),
        "cunet/art/1x/2" to Waifu2xNcnnModelSpec(
            key = "cunet/art/1x/2", scale = 1, prepadding = 28,
            paramFileName = "noise2_model.param", paramSizeBytes = 7231L, paramSha256 = PARAM_1X_SHA256,
            binFileName = "noise2_model.bin", binSizeBytes = 2767568L,
            binSha256 = "b45d5febeb56166b7aff055cb0fbb87647dae528968f97d838dfd7ce0b7117f4",
        ),
        "cunet/art/2x/2" to Waifu2xNcnnModelSpec(
            key = "cunet/art/2x/2", scale = 2, prepadding = 18,
            paramFileName = "noise2_scale2.0x_model.param", paramSizeBytes = 7249L, paramSha256 = PARAM_2X_SHA256,
            binFileName = "noise2_scale2.0x_model.bin", binSizeBytes = 2776400L,
            binSha256 = "5c836e6ae022636cdd5590fbb66dbca2a5fc20bbf8e628884c3612ef72d51858",
        ),
        "cunet/art/1x/3" to Waifu2xNcnnModelSpec(
            key = "cunet/art/1x/3", scale = 1, prepadding = 28,
            paramFileName = "noise3_model.param", paramSizeBytes = 7231L, paramSha256 = PARAM_1X_SHA256,
            binFileName = "noise3_model.bin", binSizeBytes = 2767568L,
            binSha256 = "cd3d2440673d28d7a20aa6428a2a79e1c5e733f21de0a66785958f98d6994926",
        ),
        "cunet/art/2x/3" to Waifu2xNcnnModelSpec(
            key = "cunet/art/2x/3", scale = 2, prepadding = 18,
            paramFileName = "noise3_scale2.0x_model.param", paramSizeBytes = 7249L, paramSha256 = PARAM_2X_SHA256,
            binFileName = "noise3_scale2.0x_model.bin", binSizeBytes = 2776400L,
            binSha256 = "f42c18610fecb14a40f75cca9b9276a6889689d5937a4f75f0c2b21bde7e49ed",
        ),
        "cunet/art/2x/-1" to Waifu2xNcnnModelSpec(
            key = "cunet/art/2x/-1", scale = 2, prepadding = 18,
            paramFileName = "scale2.0x_model.param", paramSizeBytes = 7249L, paramSha256 = PARAM_2X_SHA256,
            binFileName = "scale2.0x_model.bin", binSizeBytes = 2776400L,
            binSha256 = "d82ed30207fd07e1c16726a9ca838ce44e6e25a105b0278c7ca681516ee0e18e",
        ),
    )

    fun resolve(key: String): Waifu2xNcnnModelSpec? = MODELS[key]
}
