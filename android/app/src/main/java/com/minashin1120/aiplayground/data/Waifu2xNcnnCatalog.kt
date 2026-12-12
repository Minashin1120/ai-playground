// Official waifu2x-ncnn-vulkan CUNet / UpConv7 FP16 model catalog (MIT License, nihui/waifu2x-ncnn-vulkan).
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
    // Cache-file prefix and download directory are per model family so CUNet and UpConv7
    // never overwrite each other (both use file names such as noise0_scale2.0x_model.param).
    val filePrefix: String = "cunet",
    val baseUrl: String = Waifu2xNcnnCatalog.MODEL_BASE_URL,
) {
    val paramUrl: String get() = baseUrl + paramFileName
    val binUrl: String get() = baseUrl + binFileName
    val localParamName: String get() = "${filePrefix}_$paramFileName"
    val localBinName: String get() = "${filePrefix}_$binFileName"
    val totalSizeBytes: Long get() = paramSizeBytes + binSizeBytes
}

object Waifu2xNcnnCatalog {
    const val MODEL_BASE_URL =
        "https://raw.githubusercontent.com/nihui/waifu2x-ncnn-vulkan/master/models/models-cunet/"
    const val UPCONV7_BASE_URL =
        "https://raw.githubusercontent.com/nihui/waifu2x-ncnn-vulkan/master/models/"

    private const val PARAM_1X_SHA256 = "4513ef004281bd50cdbed325df500df9aec154e8495190f578f09414c75f10f9"
    private const val PARAM_2X_SHA256 = "ccc3b2f1c9fad829ecdda40cac8dc853fcddf14917170efba888b256fbf9074a"

    // UpConv7 (2017-era fast models). All noise variants share the same param layout; only the
    // weights differ, so the param hash is common. Files are byte-identical to nihui's MIT release.
    private const val UPCONV7_PARAM_SHA256 = "413195ffde05b4d43807792c6c020c916cecdf25dcf002ee83f5e28d5cc246c6"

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
        "upconv7/art/2x/-1" to upconv7("art", -1, "scale2.0x_model", "27d880903ff81390a3b4a900b67af3381c465279e34297546c9a58781855f7ef"),
        "upconv7/art/2x/0" to upconv7("art", 0, "noise0_scale2.0x_model", "e1d2c4d91be98e72c0d48d08626cbe7d879aa2b80f740133dcc0d860eabb4189"),
        "upconv7/art/2x/1" to upconv7("art", 1, "noise1_scale2.0x_model", "536fd7070b023463d30bd105f675acf301760dce539f2fb974bd06906045514f"),
        "upconv7/art/2x/2" to upconv7("art", 2, "noise2_scale2.0x_model", "435f9082425c4520d3586757411ac409b1d67e428ed37ec571feb06f823e245e"),
        "upconv7/art/2x/3" to upconv7("art", 3, "noise3_scale2.0x_model", "3e783a9117d4564fbd0cc376375b29d7eb05bd2e457f748898e82eefb1ace2f1"),
        "upconv7/photo/2x/-1" to upconv7("photo", -1, "scale2.0x_model", "25a2bb25b29e43e63179aac216cd87690791243a436328506d4ef9fca88ee962"),
        "upconv7/photo/2x/0" to upconv7("photo", 0, "noise0_scale2.0x_model", "fbfc8d57e4333748c9c6db2ec4d5454c98cd1c6aa53289f2989c3bdb4e84b673"),
        "upconv7/photo/2x/1" to upconv7("photo", 1, "noise1_scale2.0x_model", "9f8ce2c4df1ed862a7441e3b49ad965b8e34aaa6d87c1cad52a1768210fdfee6"),
        "upconv7/photo/2x/2" to upconv7("photo", 2, "noise2_scale2.0x_model", "432ca8f62ffc4873794a399ded70b17af23aa870b25e5ddba76f029b7ce14c2b"),
        "upconv7/photo/2x/3" to upconv7("photo", 3, "noise3_scale2.0x_model", "a24379eb4e954005da1804223f428e67340e3f0037e4f7b9f568f0d0f20e9f20"),
    )

    private fun upconv7(
        style: String,
        noise: Int,
        stem: String,
        binSha256: String,
    ): Waifu2xNcnnModelSpec {
        val dir = if (style == "photo") {
            "models-upconv_7_photo/"
        } else {
            "models-upconv_7_anime_style_art_rgb/"
        }
        return Waifu2xNcnnModelSpec(
            key = "upconv7/$style/2x/$noise", scale = 2, prepadding = 7,
            paramFileName = "$stem.param", paramSizeBytes = 1047L, paramSha256 = UPCONV7_PARAM_SHA256,
            binFileName = "$stem.bin", binSizeBytes = 1106248L, binSha256 = binSha256,
            filePrefix = "upconv7_$style", baseUrl = UPCONV7_BASE_URL + dir,
        )
    }

    fun resolve(key: String): Waifu2xNcnnModelSpec? = MODELS[key]
}
