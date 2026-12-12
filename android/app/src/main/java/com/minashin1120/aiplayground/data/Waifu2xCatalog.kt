package com.minashin1120.aiplayground.data

data class Waifu2xOptions(
    val arch: String = "swin_unet",
    val style: String = "art",
    val scale: Int = 2,
    val noise: Int = 1,
    val computeMode: String = Waifu2xCatalog.COMPUTE_GPU_MAX,
)

data class Waifu2xModelSpec(
    val key: String,
    val arch: String,
    val style: String,
    val scale: Int,
    val noise: Int,
    val relPath: String,
    val sizeBytes: Long,
    val sha256: String,
    val offset: Int,
    val blendSize: Int,
) {
    val url: String get() = Waifu2xCatalog.MODEL_BASE_URL + relPath
    val localFileName: String get() = relPath.replace('/', '_')
}

object Waifu2xCatalog {
    const val COMPUTE_STANDARD = "standard"
    const val COMPUTE_GPU_MAX = "gpu_max"
    const val ARCH_UP_CONV7 = "upconv7"
    const val MODEL_BASE_URL = "https://huggingface.co/deepghs/waifu2x_onnx/resolve/main/20250502/onnx_models/"

    const val LICENSE_TEXT =
        "waifu2x / nunif — MIT License\n" +
        "Copyright (C) 2019-2023 nagadomi (https://github.com/nagadomi/nunif)\n\n" +
        "Permission is hereby granted, free of charge, to any person obtaining a copy " +
        "of this software and associated documentation files (the \"Software\"), to deal " +
        "in the Software without restriction, including without limitation the rights " +
        "to use, copy, modify, merge, publish, distribute, sublicense, and/or sell " +
        "copies of the Software, and to permit persons to whom the Software is " +
        "furnished to do so, subject to the following conditions:\n" +
        "The above copyright notice and this permission notice shall be included in all " +
        "copies or substantial portions of the Software.\n\n" +
        "ONNX Runtime Android — MIT License\n" +
        "Copyright (c) Microsoft Corporation (https://github.com/microsoft/onnxruntime)\n\n" +
        "ncnn — BSD-3-Clause License\n" +
        "Copyright (C) 2017 THL A29 Limited, a Tencent company (https://github.com/Tencent/ncnn)\n\n" +
        "waifu2x-ncnn-vulkan — MIT License\n" +
        "Copyright (c) 2019 nihui (https://github.com/nihui/waifu2x-ncnn-vulkan)"

    val MODELS: Map<String, Waifu2xModelSpec> = linkedMapOf(
        "cunet/art/1x/0" to Waifu2xModelSpec(key = "cunet/art/1x/0", arch = "cunet", style = "art", scale = 1, noise = 0, relPath = "cunet/art/noise0.onnx", sizeBytes = 5173170L, sha256 = "ae24d1c22a5b8a35fe25e3998fbb1078c317872b6a2eadc58663b7685272896d", offset = 28, blendSize = 0),
        "cunet/art/2x/0" to Waifu2xModelSpec(key = "cunet/art/2x/0", arch = "cunet", style = "art", scale = 2, noise = 0, relPath = "cunet/art/noise0_scale2x.onnx", sizeBytes = 5178591L, sha256 = "d87d5ee80b46e4c25e0236dab789eb57251117a75b81c6a4895b62c00fc5f2a2", offset = 36, blendSize = 0),
        "cunet/art/1x/1" to Waifu2xModelSpec(key = "cunet/art/1x/1", arch = "cunet", style = "art", scale = 1, noise = 1, relPath = "cunet/art/noise1.onnx", sizeBytes = 5173170L, sha256 = "2aa1f3661d3c231d83d28941a5c6d247c446bad6004186d56f0dff32e75e787c", offset = 28, blendSize = 0),
        "cunet/art/2x/1" to Waifu2xModelSpec(key = "cunet/art/2x/1", arch = "cunet", style = "art", scale = 2, noise = 1, relPath = "cunet/art/noise1_scale2x.onnx", sizeBytes = 5178591L, sha256 = "8676098939edfb0fc7d7a40839ec650ba9412229f703a9eb04d8ed521938f824", offset = 36, blendSize = 0),
        "cunet/art/1x/2" to Waifu2xModelSpec(key = "cunet/art/1x/2", arch = "cunet", style = "art", scale = 1, noise = 2, relPath = "cunet/art/noise2.onnx", sizeBytes = 5173170L, sha256 = "f725ac3f49a60775e99fa982d44ff5562585ae7ce8360804616fe5b179516363", offset = 28, blendSize = 0),
        "cunet/art/2x/2" to Waifu2xModelSpec(key = "cunet/art/2x/2", arch = "cunet", style = "art", scale = 2, noise = 2, relPath = "cunet/art/noise2_scale2x.onnx", sizeBytes = 5178591L, sha256 = "599528077558405cc6dd59075a13c10691e7f2eeee3fa2acad7808bca6857d52", offset = 36, blendSize = 0),
        "cunet/art/1x/3" to Waifu2xModelSpec(key = "cunet/art/1x/3", arch = "cunet", style = "art", scale = 1, noise = 3, relPath = "cunet/art/noise3.onnx", sizeBytes = 5173170L, sha256 = "fc8d6b957ef101ef42ee8e2e00f17e78d569f5f8369e54dba76739aab675f94f", offset = 28, blendSize = 0),
        "cunet/art/2x/3" to Waifu2xModelSpec(key = "cunet/art/2x/3", arch = "cunet", style = "art", scale = 2, noise = 3, relPath = "cunet/art/noise3_scale2x.onnx", sizeBytes = 5178591L, sha256 = "b5f75e37f0c04e316d01bf6a141de46e6fb88d8ae459d2fc347853f212ac5ef0", offset = 36, blendSize = 0),
        "cunet/art/2x/-1" to Waifu2xModelSpec(key = "cunet/art/2x/-1", arch = "cunet", style = "art", scale = 2, noise = -1, relPath = "cunet/art/scale2x.onnx", sizeBytes = 5178591L, sha256 = "0966d74dd0739a20de358de88c8fa4eb6cb8c3489bb0e941da9751ad4dcdf495", offset = 36, blendSize = 0),
        "swin_unet/art/1x/0" to Waifu2xModelSpec(key = "swin_unet/art/1x/0", arch = "swin_unet", style = "art", scale = 1, noise = 0, relPath = "swin_unet/art/noise0.onnx", sizeBytes = 16723401L, sha256 = "87dffff8f9e72984bf08060b2a41f71ce45b928fea21b8a1d49f48bcd80b16aa", offset = 8, blendSize = 4),
        "swin_unet/art/2x/0" to Waifu2xModelSpec(key = "swin_unet/art/2x/0", arch = "swin_unet", style = "art", scale = 2, noise = 0, relPath = "swin_unet/art/noise0_scale2x.onnx", sizeBytes = 16727049L, sha256 = "9af63e6436b54db0f6c62a8412fb9bb47bbfc9c456987a27fe723854805f19ef", offset = 16, blendSize = 8),
        "swin_unet/art/4x/0" to Waifu2xModelSpec(key = "swin_unet/art/4x/0", arch = "swin_unet", style = "art", scale = 4, noise = 0, relPath = "swin_unet/art/noise0_scale4x.onnx", sizeBytes = 18905524L, sha256 = "cca11a8c4650dd9a1926262e01da64ea5e7cbd50099f536e1b4fdf9dc53af3a4", offset = 32, blendSize = 16),
        "swin_unet/art/1x/1" to Waifu2xModelSpec(key = "swin_unet/art/1x/1", arch = "swin_unet", style = "art", scale = 1, noise = 1, relPath = "swin_unet/art/noise1.onnx", sizeBytes = 16723401L, sha256 = "089a2c7e3273a1ab667de2a7ee3f15b446691005597fba0f1a3d706b6b721043", offset = 8, blendSize = 4),
        "swin_unet/art/2x/1" to Waifu2xModelSpec(key = "swin_unet/art/2x/1", arch = "swin_unet", style = "art", scale = 2, noise = 1, relPath = "swin_unet/art/noise1_scale2x.onnx", sizeBytes = 16727049L, sha256 = "d56d2317e721772544763ab7c4b2aa845951786ef3fda285a68e772a9e721d4e", offset = 16, blendSize = 8),
        "swin_unet/art/4x/1" to Waifu2xModelSpec(key = "swin_unet/art/4x/1", arch = "swin_unet", style = "art", scale = 4, noise = 1, relPath = "swin_unet/art/noise1_scale4x.onnx", sizeBytes = 18905524L, sha256 = "46493d552457f52bb604316e290c1dfb6427e4e78b5ca5d4e0d3a9b5b5f52794", offset = 32, blendSize = 16),
        "swin_unet/art/1x/2" to Waifu2xModelSpec(key = "swin_unet/art/1x/2", arch = "swin_unet", style = "art", scale = 1, noise = 2, relPath = "swin_unet/art/noise2.onnx", sizeBytes = 16723401L, sha256 = "f42e21169f98a5a20afc30064a80f1c0703ae157cc3e07a8464b170b6d81a477", offset = 8, blendSize = 4),
        "swin_unet/art/2x/2" to Waifu2xModelSpec(key = "swin_unet/art/2x/2", arch = "swin_unet", style = "art", scale = 2, noise = 2, relPath = "swin_unet/art/noise2_scale2x.onnx", sizeBytes = 16727049L, sha256 = "623f6cfcecec48170d8d0d80610a8000311e9c219741801e45163b79c9e69e16", offset = 16, blendSize = 8),
        "swin_unet/art/4x/2" to Waifu2xModelSpec(key = "swin_unet/art/4x/2", arch = "swin_unet", style = "art", scale = 4, noise = 2, relPath = "swin_unet/art/noise2_scale4x.onnx", sizeBytes = 18905524L, sha256 = "4208071a78b033fb4d060ede560f80ee6733c3b5a36b822b3cca250f028ff73f", offset = 32, blendSize = 16),
        "swin_unet/art/1x/3" to Waifu2xModelSpec(key = "swin_unet/art/1x/3", arch = "swin_unet", style = "art", scale = 1, noise = 3, relPath = "swin_unet/art/noise3.onnx", sizeBytes = 16723401L, sha256 = "e9c56d4aa6bbf772edf1497a78ed576a89723026b6b44589fa53b33ffcf762c6", offset = 8, blendSize = 4),
        "swin_unet/art/2x/3" to Waifu2xModelSpec(key = "swin_unet/art/2x/3", arch = "swin_unet", style = "art", scale = 2, noise = 3, relPath = "swin_unet/art/noise3_scale2x.onnx", sizeBytes = 16727049L, sha256 = "9982ff6f75ed7d0ada5ff8e007259e699cb40fb13986fc9858a74defda240cae", offset = 16, blendSize = 8),
        "swin_unet/art/4x/3" to Waifu2xModelSpec(key = "swin_unet/art/4x/3", arch = "swin_unet", style = "art", scale = 4, noise = 3, relPath = "swin_unet/art/noise3_scale4x.onnx", sizeBytes = 18905524L, sha256 = "78208abf4d00a913969c8de30cb45d572a76b43b046c1d48a9c9aff78e69a12a", offset = 32, blendSize = 16),
        "swin_unet/art/2x/-1" to Waifu2xModelSpec(key = "swin_unet/art/2x/-1", arch = "swin_unet", style = "art", scale = 2, noise = -1, relPath = "swin_unet/art/scale2x.onnx", sizeBytes = 16727049L, sha256 = "581a69575295f5e082531b1ce6974dc27977576601b1d15c4c89d69b48c6ebef", offset = 16, blendSize = 8),
        "swin_unet/art/4x/-1" to Waifu2xModelSpec(key = "swin_unet/art/4x/-1", arch = "swin_unet", style = "art", scale = 4, noise = -1, relPath = "swin_unet/art/scale4x.onnx", sizeBytes = 18905524L, sha256 = "b3a03d52fb71c86485f354aa07236c2c8ecdd6615d84cbc446e23c43d056b68a", offset = 32, blendSize = 16),
        "swin_unet/art_scan/1x/0" to Waifu2xModelSpec(key = "swin_unet/art_scan/1x/0", arch = "swin_unet", style = "art_scan", scale = 1, noise = 0, relPath = "swin_unet/art_scan/noise0.onnx", sizeBytes = 18905935L, sha256 = "fcd828e47626d8e11ceaeb0b76b1b2123165a8834fd944dae8d14666fbaff680", offset = 8, blendSize = 16),
        "swin_unet/art_scan/2x/0" to Waifu2xModelSpec(key = "swin_unet/art_scan/2x/0", arch = "swin_unet", style = "art_scan", scale = 2, noise = 0, relPath = "swin_unet/art_scan/noise0_scale2x.onnx", sizeBytes = 18905935L, sha256 = "c0b78f6a169c9e496674d76ff66fdbff5d7e12adb26316637bddbc87348c9a8f", offset = 16, blendSize = 8),
        "swin_unet/art_scan/4x/0" to Waifu2xModelSpec(key = "swin_unet/art_scan/4x/0", arch = "swin_unet", style = "art_scan", scale = 4, noise = 0, relPath = "swin_unet/art_scan/noise0_scale4x.onnx", sizeBytes = 18905524L, sha256 = "4c8db42b8f93237f18b56e71fc177f0d4ec145529dbe0dd144eee64a6f6c280a", offset = 32, blendSize = 16),
        "swin_unet/art_scan/1x/1" to Waifu2xModelSpec(key = "swin_unet/art_scan/1x/1", arch = "swin_unet", style = "art_scan", scale = 1, noise = 1, relPath = "swin_unet/art_scan/noise1.onnx", sizeBytes = 18905935L, sha256 = "99ff79a7c0e3bcd3fa51582b761fb0db26ff293c747de94b14521ac01a6aeb71", offset = 8, blendSize = 16),
        "swin_unet/art_scan/2x/1" to Waifu2xModelSpec(key = "swin_unet/art_scan/2x/1", arch = "swin_unet", style = "art_scan", scale = 2, noise = 1, relPath = "swin_unet/art_scan/noise1_scale2x.onnx", sizeBytes = 18905935L, sha256 = "dd62e340e2ac624249b3e1a726b46c61d08090f4e60c9ee212cd99c600a34d4a", offset = 16, blendSize = 8),
        "swin_unet/art_scan/4x/1" to Waifu2xModelSpec(key = "swin_unet/art_scan/4x/1", arch = "swin_unet", style = "art_scan", scale = 4, noise = 1, relPath = "swin_unet/art_scan/noise1_scale4x.onnx", sizeBytes = 18905524L, sha256 = "86f90962d220e0ff2918c86ec3f72a83af287e37cbc30f276d391119e8a80dae", offset = 32, blendSize = 16),
        "swin_unet/art_scan/1x/2" to Waifu2xModelSpec(key = "swin_unet/art_scan/1x/2", arch = "swin_unet", style = "art_scan", scale = 1, noise = 2, relPath = "swin_unet/art_scan/noise2.onnx", sizeBytes = 18905935L, sha256 = "a3070f2d4b901d1f8c0b4ae6eb1fa9a485afaeb41298f49720200c4b81ab2e75", offset = 8, blendSize = 16),
        "swin_unet/art_scan/2x/2" to Waifu2xModelSpec(key = "swin_unet/art_scan/2x/2", arch = "swin_unet", style = "art_scan", scale = 2, noise = 2, relPath = "swin_unet/art_scan/noise2_scale2x.onnx", sizeBytes = 18905935L, sha256 = "16bc23b871c459a506e1335a4595a841f7a4bd562a26fbab85d3371491035fa2", offset = 16, blendSize = 8),
        "swin_unet/art_scan/4x/2" to Waifu2xModelSpec(key = "swin_unet/art_scan/4x/2", arch = "swin_unet", style = "art_scan", scale = 4, noise = 2, relPath = "swin_unet/art_scan/noise2_scale4x.onnx", sizeBytes = 18905524L, sha256 = "532424408a1fd293c6fbfd54b44cd9077b7a4da8452218fd4d8040c7c9c78747", offset = 32, blendSize = 16),
        "swin_unet/art_scan/1x/3" to Waifu2xModelSpec(key = "swin_unet/art_scan/1x/3", arch = "swin_unet", style = "art_scan", scale = 1, noise = 3, relPath = "swin_unet/art_scan/noise3.onnx", sizeBytes = 18905935L, sha256 = "538a7eb118ffa5f02ccbe3953758c36701473ceaf99ccc53eb6f3c93579547ba", offset = 8, blendSize = 16),
        "swin_unet/art_scan/2x/3" to Waifu2xModelSpec(key = "swin_unet/art_scan/2x/3", arch = "swin_unet", style = "art_scan", scale = 2, noise = 3, relPath = "swin_unet/art_scan/noise3_scale2x.onnx", sizeBytes = 18905935L, sha256 = "d20c7e792b65af8896c81c2873a8ba1761b59e2ff88e5b1c9161ff010b900048", offset = 16, blendSize = 8),
        "swin_unet/art_scan/4x/3" to Waifu2xModelSpec(key = "swin_unet/art_scan/4x/3", arch = "swin_unet", style = "art_scan", scale = 4, noise = 3, relPath = "swin_unet/art_scan/noise3_scale4x.onnx", sizeBytes = 18905524L, sha256 = "8dbda7c4c264bcc1e7bfe7079baf6efaae0a36fa64435942e0a03ecfde4ea55d", offset = 32, blendSize = 16),
        "swin_unet/art_scan/2x/-1" to Waifu2xModelSpec(key = "swin_unet/art_scan/2x/-1", arch = "swin_unet", style = "art_scan", scale = 2, noise = -1, relPath = "swin_unet/art_scan/scale2x.onnx", sizeBytes = 18905935L, sha256 = "a6d617dd2e6453131779542c31cb44d2b5e4463e2bdbcf1b32fd9e7b4001e4e1", offset = 16, blendSize = 8),
        "swin_unet/art_scan/4x/-1" to Waifu2xModelSpec(key = "swin_unet/art_scan/4x/-1", arch = "swin_unet", style = "art_scan", scale = 4, noise = -1, relPath = "swin_unet/art_scan/scale4x.onnx", sizeBytes = 18905524L, sha256 = "9306bad420baf63aa811588057aea71e9ddde820dc6b65b341ddd7c65f21fff5", offset = 32, blendSize = 16),
        "swin_unet/photo/1x/0" to Waifu2xModelSpec(key = "swin_unet/photo/1x/0", arch = "swin_unet", style = "photo", scale = 1, noise = 0, relPath = "swin_unet/photo/noise0.onnx", sizeBytes = 18905935L, sha256 = "b0d3b95dadc029196ed1fc8185f7ca1fdac7f0eff67c23c7a9c251d09b3b4905", offset = 8, blendSize = 16),
        "swin_unet/photo/2x/0" to Waifu2xModelSpec(key = "swin_unet/photo/2x/0", arch = "swin_unet", style = "photo", scale = 2, noise = 0, relPath = "swin_unet/photo/noise0_scale2x.onnx", sizeBytes = 18905935L, sha256 = "1f23f7da7023d2c501672b8fcf206527c2a72b99e83be53aa23a74527f635c4a", offset = 16, blendSize = 8),
        "swin_unet/photo/4x/0" to Waifu2xModelSpec(key = "swin_unet/photo/4x/0", arch = "swin_unet", style = "photo", scale = 4, noise = 0, relPath = "swin_unet/photo/noise0_scale4x.onnx", sizeBytes = 18905524L, sha256 = "9705dac50d090672a4cc02a86107daa142438e3fa842e912a857d7cd31646f26", offset = 32, blendSize = 16),
        "swin_unet/photo/1x/1" to Waifu2xModelSpec(key = "swin_unet/photo/1x/1", arch = "swin_unet", style = "photo", scale = 1, noise = 1, relPath = "swin_unet/photo/noise1.onnx", sizeBytes = 18905935L, sha256 = "5f2203bc8c0e7d2947a60d3f8040d8604a554c5f3a7eb34b7ef6cce62fd24172", offset = 8, blendSize = 16),
        "swin_unet/photo/2x/1" to Waifu2xModelSpec(key = "swin_unet/photo/2x/1", arch = "swin_unet", style = "photo", scale = 2, noise = 1, relPath = "swin_unet/photo/noise1_scale2x.onnx", sizeBytes = 18905935L, sha256 = "f95749e3fed3ad01628d9aad4f3b61ca4b1dc6c0651c43ff69b60ab45d1c9034", offset = 16, blendSize = 8),
        "swin_unet/photo/4x/1" to Waifu2xModelSpec(key = "swin_unet/photo/4x/1", arch = "swin_unet", style = "photo", scale = 4, noise = 1, relPath = "swin_unet/photo/noise1_scale4x.onnx", sizeBytes = 18905524L, sha256 = "e094e18285f33d2936e05c2f7e54e9e5f116b4c51692f74f98cd382a5e4e4855", offset = 32, blendSize = 16),
        "swin_unet/photo/1x/2" to Waifu2xModelSpec(key = "swin_unet/photo/1x/2", arch = "swin_unet", style = "photo", scale = 1, noise = 2, relPath = "swin_unet/photo/noise2.onnx", sizeBytes = 18905935L, sha256 = "ccc046bc05ea6f3f859157d12a904f309665ae0c224c019f06c7e6e60ec57d02", offset = 8, blendSize = 16),
        "swin_unet/photo/2x/2" to Waifu2xModelSpec(key = "swin_unet/photo/2x/2", arch = "swin_unet", style = "photo", scale = 2, noise = 2, relPath = "swin_unet/photo/noise2_scale2x.onnx", sizeBytes = 18905935L, sha256 = "d09aac8734b1a26e60a27e8e66f99824aceefe25c32c3dcf9af8b7fc6269412d", offset = 16, blendSize = 8),
        "swin_unet/photo/4x/2" to Waifu2xModelSpec(key = "swin_unet/photo/4x/2", arch = "swin_unet", style = "photo", scale = 4, noise = 2, relPath = "swin_unet/photo/noise2_scale4x.onnx", sizeBytes = 18905524L, sha256 = "d0fb48e9118add1e822dbc7377f8fc628cfd44161e71cef234060610a5d4d0fc", offset = 32, blendSize = 16),
        "swin_unet/photo/1x/3" to Waifu2xModelSpec(key = "swin_unet/photo/1x/3", arch = "swin_unet", style = "photo", scale = 1, noise = 3, relPath = "swin_unet/photo/noise3.onnx", sizeBytes = 18905935L, sha256 = "99ba71a394e7537c9c0c091fc803a2009487d8b0e2494418efcaebeb78ab9574", offset = 8, blendSize = 16),
        "swin_unet/photo/2x/3" to Waifu2xModelSpec(key = "swin_unet/photo/2x/3", arch = "swin_unet", style = "photo", scale = 2, noise = 3, relPath = "swin_unet/photo/noise3_scale2x.onnx", sizeBytes = 18905935L, sha256 = "d9932b3972873d11eba38cc3fa21423257340dae720248a733aa8d1fddc0e4ed", offset = 16, blendSize = 8),
        "swin_unet/photo/4x/3" to Waifu2xModelSpec(key = "swin_unet/photo/4x/3", arch = "swin_unet", style = "photo", scale = 4, noise = 3, relPath = "swin_unet/photo/noise3_scale4x.onnx", sizeBytes = 18905524L, sha256 = "9f3566a4a5a0dfc50bb69ac46c39fda71639fe4592d9d49f9afb938284b52043", offset = 32, blendSize = 16),
        "swin_unet/photo/2x/-1" to Waifu2xModelSpec(key = "swin_unet/photo/2x/-1", arch = "swin_unet", style = "photo", scale = 2, noise = -1, relPath = "swin_unet/photo/scale2x.onnx", sizeBytes = 18905935L, sha256 = "008cd5c0b36fed6ddcbdb2240fc5e01a98368e929396de76c281d5f4af0c83dd", offset = 16, blendSize = 8),
        "swin_unet/photo/4x/-1" to Waifu2xModelSpec(key = "swin_unet/photo/4x/-1", arch = "swin_unet", style = "photo", scale = 4, noise = -1, relPath = "swin_unet/photo/scale4x.onnx", sizeBytes = 18905524L, sha256 = "2a14056c4e3af262d138e2676333ae522eec3dc22ed34699cbdcf45ffe2a829f", offset = 32, blendSize = 16),
    )

    // Identity metadata for the ncnn-only UpConv7 fast models (2x, artwork/photo). These are not
    // ONNX models: sizeBytes/offset/sha256 stay zero and downloads are handled by
    // Waifu2xNcnnCatalog. The entry exists so logging, summaries and result metadata work uniformly.
    private fun upconv7Spec(style: String, noise: Int): Waifu2xModelSpec = Waifu2xModelSpec(
        key = "$ARCH_UP_CONV7/$style/2x/$noise",
        arch = ARCH_UP_CONV7,
        style = style,
        scale = 2,
        noise = noise,
        relPath = "",
        sizeBytes = 0L,
        sha256 = "",
        offset = 0,
        blendSize = 0,
    )

    val UP_CONV7_MODELS: Map<String, Waifu2xModelSpec> = linkedMapOf<String, Waifu2xModelSpec>().apply {
        for (style in listOf("art", "photo")) {
            for (noise in listOf(-1, 0, 1, 2, 3)) {
                put("$ARCH_UP_CONV7/$style/2x/$noise", upconv7Spec(style, noise))
            }
        }
    }

    fun normalizeOptions(raw: Waifu2xOptions): Waifu2xOptions {
        val arch = when (raw.arch) {
            "cunet" -> "cunet"
            ARCH_UP_CONV7 -> ARCH_UP_CONV7
            else -> "swin_unet"
        }
        val style = when {
            arch == "cunet" -> "art"
            arch == ARCH_UP_CONV7 -> if (raw.style == "photo") "photo" else "art"
            raw.style in setOf("art", "art_scan", "photo") -> raw.style
            else -> "art"
        }
        var scale = if (raw.scale in setOf(1, 2, 4)) raw.scale else 2
        if (arch == "cunet" && scale == 4) scale = 2
        // UpConv7 only ships 2x models.
        if (arch == ARCH_UP_CONV7) scale = 2
        var noise = if (raw.noise in setOf(-1, 0, 1, 2, 3)) raw.noise else 1
        if (scale == 1 && noise < 0) noise = 1
        // UpConv7 runs only on the native ncnn Vulkan path, so CPU mode is not offered.
        val computeMode = if (arch == ARCH_UP_CONV7) {
            COMPUTE_GPU_MAX
        } else if (raw.computeMode == COMPUTE_STANDARD) {
            COMPUTE_STANDARD
        } else {
            COMPUTE_GPU_MAX
        }
        return Waifu2xOptions(
            arch = arch,
            style = style,
            scale = scale,
            noise = noise,
            computeMode = computeMode,
        )
    }

    fun keyOf(options: Waifu2xOptions): String {
        val norm = normalizeOptions(options)
        return "${norm.arch}/${norm.style}/${norm.scale}x/${norm.noise}"
    }

    fun resolve(raw: Waifu2xOptions): Waifu2xModelSpec {
        val norm = normalizeOptions(raw)
        val key = keyOf(norm)
        // UpConv7 is distributed only as ncnn param/bin, not ONNX. The specs below carry
        // identity/scale for logging and result metadata; the engine routes it to Waifu2xNcnnCatalog.
        if (norm.arch == ARCH_UP_CONV7) {
            return UP_CONV7_MODELS[key] ?: throw IllegalArgumentException("未対応のWaifu2xモデル構成です: $key")
        }
        return MODELS[key] ?: throw IllegalArgumentException("未対応のWaifu2xモデル構成です: $key")
    }

    fun formatSummary(raw: Waifu2xOptions): String {
        val o = normalizeOptions(raw)
        val archLabel = when (o.arch) {
            "cunet" -> "CUNet"
            ARCH_UP_CONV7 -> "UpConv7"
            else -> "SwinUNet"
        }
        val styleLabel = when (o.style) {
            "photo" -> "写真"
            "art_scan" -> "スキャン"
            else -> "イラスト"
        }
        val noiseLabel = if (o.noise < 0) "ノイズ除去なし" else "ノイズ${o.noise}"
        val modeSuffix = if (o.computeMode == COMPUTE_GPU_MAX) " / GPU最大" else ""
        return "$archLabel / $styleLabel / ${o.scale}x / $noiseLabel$modeSuffix"
    }

    fun buildOutputFileName(name: String, raw: Waifu2xOptions): String {
        val o = normalizeOptions(raw)
        val base = name.substringAfterLast('/').substringAfterLast('\\')
            .substringBeforeLast('.', name.substringAfterLast('/').ifBlank { "image" })
            .replace(Regex("_waifu2x(_\\dx)?$", RegexOption.IGNORE_CASE), "")
            .ifBlank { "image" }
        return "${base}_waifu2x_${o.scale}x.png"
    }
}
