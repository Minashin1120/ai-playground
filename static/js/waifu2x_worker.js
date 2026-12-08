/*!
 * Client-side Waifu2x ONNX Web Worker (WebGPU + CPU WASM automatic fallback)
 *
 * Models & SeamBlending tiling algorithm:
 * - waifu2x / nunif (https://github.com/nagadomi/nunif)
 *   MIT License, Copyright (C) 2019-2023 nagadomi
 * - ONNX mirror: https://huggingface.co/deepghs/waifu2x_onnx (20250502)
 *
 * Inference runtime:
 * - ONNX Runtime Web (https://github.com/microsoft/onnxruntime)
 *   MIT License, Copyright (c) Microsoft Corporation
 */
(function (rootScope) {
  'use strict';

  const MODEL_CACHE_NAME = 'waifu2x-model-v1';
  const MODEL_BASE_URL = 'https://huggingface.co/deepghs/waifu2x_onnx/resolve/main/20250502/onnx_models/';
  const ORT_CDN_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.24.3/dist/';
  const ORT_SCRIPT_URL = ORT_CDN_BASE + 'ort.webgpu.min.js';
  const MIN_SIDE = 16;
  const MAX_PNG_DIM = 0x7fffffff;

  const MODEL_CATALOG = {
  "cunet/art/1x/0": {
    "arch": "cunet",
    "style": "art",
    "scale": 1,
    "noise": 0,
    "relPath": "cunet/art/noise0.onnx",
    "size": 5173170,
    "sha256": "ae24d1c22a5b8a35fe25e3998fbb1078c317872b6a2eadc58663b7685272896d",
    "offset": 28,
    "blendSize": 0
  },
  "cunet/art/2x/0": {
    "arch": "cunet",
    "style": "art",
    "scale": 2,
    "noise": 0,
    "relPath": "cunet/art/noise0_scale2x.onnx",
    "size": 5178591,
    "sha256": "d87d5ee80b46e4c25e0236dab789eb57251117a75b81c6a4895b62c00fc5f2a2",
    "offset": 36,
    "blendSize": 0
  },
  "cunet/art/1x/1": {
    "arch": "cunet",
    "style": "art",
    "scale": 1,
    "noise": 1,
    "relPath": "cunet/art/noise1.onnx",
    "size": 5173170,
    "sha256": "2aa1f3661d3c231d83d28941a5c6d247c446bad6004186d56f0dff32e75e787c",
    "offset": 28,
    "blendSize": 0
  },
  "cunet/art/2x/1": {
    "arch": "cunet",
    "style": "art",
    "scale": 2,
    "noise": 1,
    "relPath": "cunet/art/noise1_scale2x.onnx",
    "size": 5178591,
    "sha256": "8676098939edfb0fc7d7a40839ec650ba9412229f703a9eb04d8ed521938f824",
    "offset": 36,
    "blendSize": 0
  },
  "cunet/art/1x/2": {
    "arch": "cunet",
    "style": "art",
    "scale": 1,
    "noise": 2,
    "relPath": "cunet/art/noise2.onnx",
    "size": 5173170,
    "sha256": "f725ac3f49a60775e99fa982d44ff5562585ae7ce8360804616fe5b179516363",
    "offset": 28,
    "blendSize": 0
  },
  "cunet/art/2x/2": {
    "arch": "cunet",
    "style": "art",
    "scale": 2,
    "noise": 2,
    "relPath": "cunet/art/noise2_scale2x.onnx",
    "size": 5178591,
    "sha256": "599528077558405cc6dd59075a13c10691e7f2eeee3fa2acad7808bca6857d52",
    "offset": 36,
    "blendSize": 0
  },
  "cunet/art/1x/3": {
    "arch": "cunet",
    "style": "art",
    "scale": 1,
    "noise": 3,
    "relPath": "cunet/art/noise3.onnx",
    "size": 5173170,
    "sha256": "fc8d6b957ef101ef42ee8e2e00f17e78d569f5f8369e54dba76739aab675f94f",
    "offset": 28,
    "blendSize": 0
  },
  "cunet/art/2x/3": {
    "arch": "cunet",
    "style": "art",
    "scale": 2,
    "noise": 3,
    "relPath": "cunet/art/noise3_scale2x.onnx",
    "size": 5178591,
    "sha256": "b5f75e37f0c04e316d01bf6a141de46e6fb88d8ae459d2fc347853f212ac5ef0",
    "offset": 36,
    "blendSize": 0
  },
  "cunet/art/2x/-1": {
    "arch": "cunet",
    "style": "art",
    "scale": 2,
    "noise": -1,
    "relPath": "cunet/art/scale2x.onnx",
    "size": 5178591,
    "sha256": "0966d74dd0739a20de358de88c8fa4eb6cb8c3489bb0e941da9751ad4dcdf495",
    "offset": 36,
    "blendSize": 0
  },
  "swin_unet/art/1x/0": {
    "arch": "swin_unet",
    "style": "art",
    "scale": 1,
    "noise": 0,
    "relPath": "swin_unet/art/noise0.onnx",
    "size": 16723401,
    "sha256": "87dffff8f9e72984bf08060b2a41f71ce45b928fea21b8a1d49f48bcd80b16aa",
    "offset": 8,
    "blendSize": 4
  },
  "swin_unet/art/2x/0": {
    "arch": "swin_unet",
    "style": "art",
    "scale": 2,
    "noise": 0,
    "relPath": "swin_unet/art/noise0_scale2x.onnx",
    "size": 16727049,
    "sha256": "9af63e6436b54db0f6c62a8412fb9bb47bbfc9c456987a27fe723854805f19ef",
    "offset": 16,
    "blendSize": 8
  },
  "swin_unet/art/4x/0": {
    "arch": "swin_unet",
    "style": "art",
    "scale": 4,
    "noise": 0,
    "relPath": "swin_unet/art/noise0_scale4x.onnx",
    "size": 18905524,
    "sha256": "cca11a8c4650dd9a1926262e01da64ea5e7cbd50099f536e1b4fdf9dc53af3a4",
    "offset": 32,
    "blendSize": 16
  },
  "swin_unet/art/1x/1": {
    "arch": "swin_unet",
    "style": "art",
    "scale": 1,
    "noise": 1,
    "relPath": "swin_unet/art/noise1.onnx",
    "size": 16723401,
    "sha256": "089a2c7e3273a1ab667de2a7ee3f15b446691005597fba0f1a3d706b6b721043",
    "offset": 8,
    "blendSize": 4
  },
  "swin_unet/art/2x/1": {
    "arch": "swin_unet",
    "style": "art",
    "scale": 2,
    "noise": 1,
    "relPath": "swin_unet/art/noise1_scale2x.onnx",
    "size": 16727049,
    "sha256": "d56d2317e721772544763ab7c4b2aa845951786ef3fda285a68e772a9e721d4e",
    "offset": 16,
    "blendSize": 8
  },
  "swin_unet/art/4x/1": {
    "arch": "swin_unet",
    "style": "art",
    "scale": 4,
    "noise": 1,
    "relPath": "swin_unet/art/noise1_scale4x.onnx",
    "size": 18905524,
    "sha256": "46493d552457f52bb604316e290c1dfb6427e4e78b5ca5d4e0d3a9b5b5f52794",
    "offset": 32,
    "blendSize": 16
  },
  "swin_unet/art/1x/2": {
    "arch": "swin_unet",
    "style": "art",
    "scale": 1,
    "noise": 2,
    "relPath": "swin_unet/art/noise2.onnx",
    "size": 16723401,
    "sha256": "f42e21169f98a5a20afc30064a80f1c0703ae157cc3e07a8464b170b6d81a477",
    "offset": 8,
    "blendSize": 4
  },
  "swin_unet/art/2x/2": {
    "arch": "swin_unet",
    "style": "art",
    "scale": 2,
    "noise": 2,
    "relPath": "swin_unet/art/noise2_scale2x.onnx",
    "size": 16727049,
    "sha256": "623f6cfcecec48170d8d0d80610a8000311e9c219741801e45163b79c9e69e16",
    "offset": 16,
    "blendSize": 8
  },
  "swin_unet/art/4x/2": {
    "arch": "swin_unet",
    "style": "art",
    "scale": 4,
    "noise": 2,
    "relPath": "swin_unet/art/noise2_scale4x.onnx",
    "size": 18905524,
    "sha256": "4208071a78b033fb4d060ede560f80ee6733c3b5a36b822b3cca250f028ff73f",
    "offset": 32,
    "blendSize": 16
  },
  "swin_unet/art/1x/3": {
    "arch": "swin_unet",
    "style": "art",
    "scale": 1,
    "noise": 3,
    "relPath": "swin_unet/art/noise3.onnx",
    "size": 16723401,
    "sha256": "e9c56d4aa6bbf772edf1497a78ed576a89723026b6b44589fa53b33ffcf762c6",
    "offset": 8,
    "blendSize": 4
  },
  "swin_unet/art/2x/3": {
    "arch": "swin_unet",
    "style": "art",
    "scale": 2,
    "noise": 3,
    "relPath": "swin_unet/art/noise3_scale2x.onnx",
    "size": 16727049,
    "sha256": "9982ff6f75ed7d0ada5ff8e007259e699cb40fb13986fc9858a74defda240cae",
    "offset": 16,
    "blendSize": 8
  },
  "swin_unet/art/4x/3": {
    "arch": "swin_unet",
    "style": "art",
    "scale": 4,
    "noise": 3,
    "relPath": "swin_unet/art/noise3_scale4x.onnx",
    "size": 18905524,
    "sha256": "78208abf4d00a913969c8de30cb45d572a76b43b046c1d48a9c9aff78e69a12a",
    "offset": 32,
    "blendSize": 16
  },
  "swin_unet/art/2x/-1": {
    "arch": "swin_unet",
    "style": "art",
    "scale": 2,
    "noise": -1,
    "relPath": "swin_unet/art/scale2x.onnx",
    "size": 16727049,
    "sha256": "581a69575295f5e082531b1ce6974dc27977576601b1d15c4c89d69b48c6ebef",
    "offset": 16,
    "blendSize": 8
  },
  "swin_unet/art/4x/-1": {
    "arch": "swin_unet",
    "style": "art",
    "scale": 4,
    "noise": -1,
    "relPath": "swin_unet/art/scale4x.onnx",
    "size": 18905524,
    "sha256": "b3a03d52fb71c86485f354aa07236c2c8ecdd6615d84cbc446e23c43d056b68a",
    "offset": 32,
    "blendSize": 16
  },
  "swin_unet/art_scan/1x/0": {
    "arch": "swin_unet",
    "style": "art_scan",
    "scale": 1,
    "noise": 0,
    "relPath": "swin_unet/art_scan/noise0.onnx",
    "size": 18905935,
    "sha256": "fcd828e47626d8e11ceaeb0b76b1b2123165a8834fd944dae8d14666fbaff680",
    "offset": 8,
    "blendSize": 16
  },
  "swin_unet/art_scan/2x/0": {
    "arch": "swin_unet",
    "style": "art_scan",
    "scale": 2,
    "noise": 0,
    "relPath": "swin_unet/art_scan/noise0_scale2x.onnx",
    "size": 18905935,
    "sha256": "c0b78f6a169c9e496674d76ff66fdbff5d7e12adb26316637bddbc87348c9a8f",
    "offset": 16,
    "blendSize": 8
  },
  "swin_unet/art_scan/4x/0": {
    "arch": "swin_unet",
    "style": "art_scan",
    "scale": 4,
    "noise": 0,
    "relPath": "swin_unet/art_scan/noise0_scale4x.onnx",
    "size": 18905524,
    "sha256": "4c8db42b8f93237f18b56e71fc177f0d4ec145529dbe0dd144eee64a6f6c280a",
    "offset": 32,
    "blendSize": 16
  },
  "swin_unet/art_scan/1x/1": {
    "arch": "swin_unet",
    "style": "art_scan",
    "scale": 1,
    "noise": 1,
    "relPath": "swin_unet/art_scan/noise1.onnx",
    "size": 18905935,
    "sha256": "99ff79a7c0e3bcd3fa51582b761fb0db26ff293c747de94b14521ac01a6aeb71",
    "offset": 8,
    "blendSize": 16
  },
  "swin_unet/art_scan/2x/1": {
    "arch": "swin_unet",
    "style": "art_scan",
    "scale": 2,
    "noise": 1,
    "relPath": "swin_unet/art_scan/noise1_scale2x.onnx",
    "size": 18905935,
    "sha256": "dd62e340e2ac624249b3e1a726b46c61d08090f4e60c9ee212cd99c600a34d4a",
    "offset": 16,
    "blendSize": 8
  },
  "swin_unet/art_scan/4x/1": {
    "arch": "swin_unet",
    "style": "art_scan",
    "scale": 4,
    "noise": 1,
    "relPath": "swin_unet/art_scan/noise1_scale4x.onnx",
    "size": 18905524,
    "sha256": "86f90962d220e0ff2918c86ec3f72a83af287e37cbc30f276d391119e8a80dae",
    "offset": 32,
    "blendSize": 16
  },
  "swin_unet/art_scan/1x/2": {
    "arch": "swin_unet",
    "style": "art_scan",
    "scale": 1,
    "noise": 2,
    "relPath": "swin_unet/art_scan/noise2.onnx",
    "size": 18905935,
    "sha256": "a3070f2d4b901d1f8c0b4ae6eb1fa9a485afaeb41298f49720200c4b81ab2e75",
    "offset": 8,
    "blendSize": 16
  },
  "swin_unet/art_scan/2x/2": {
    "arch": "swin_unet",
    "style": "art_scan",
    "scale": 2,
    "noise": 2,
    "relPath": "swin_unet/art_scan/noise2_scale2x.onnx",
    "size": 18905935,
    "sha256": "16bc23b871c459a506e1335a4595a841f7a4bd562a26fbab85d3371491035fa2",
    "offset": 16,
    "blendSize": 8
  },
  "swin_unet/art_scan/4x/2": {
    "arch": "swin_unet",
    "style": "art_scan",
    "scale": 4,
    "noise": 2,
    "relPath": "swin_unet/art_scan/noise2_scale4x.onnx",
    "size": 18905524,
    "sha256": "532424408a1fd293c6fbfd54b44cd9077b7a4da8452218fd4d8040c7c9c78747",
    "offset": 32,
    "blendSize": 16
  },
  "swin_unet/art_scan/1x/3": {
    "arch": "swin_unet",
    "style": "art_scan",
    "scale": 1,
    "noise": 3,
    "relPath": "swin_unet/art_scan/noise3.onnx",
    "size": 18905935,
    "sha256": "538a7eb118ffa5f02ccbe3953758c36701473ceaf99ccc53eb6f3c93579547ba",
    "offset": 8,
    "blendSize": 16
  },
  "swin_unet/art_scan/2x/3": {
    "arch": "swin_unet",
    "style": "art_scan",
    "scale": 2,
    "noise": 3,
    "relPath": "swin_unet/art_scan/noise3_scale2x.onnx",
    "size": 18905935,
    "sha256": "d20c7e792b65af8896c81c2873a8ba1761b59e2ff88e5b1c9161ff010b900048",
    "offset": 16,
    "blendSize": 8
  },
  "swin_unet/art_scan/4x/3": {
    "arch": "swin_unet",
    "style": "art_scan",
    "scale": 4,
    "noise": 3,
    "relPath": "swin_unet/art_scan/noise3_scale4x.onnx",
    "size": 18905524,
    "sha256": "8dbda7c4c264bcc1e7bfe7079baf6efaae0a36fa64435942e0a03ecfde4ea55d",
    "offset": 32,
    "blendSize": 16
  },
  "swin_unet/art_scan/2x/-1": {
    "arch": "swin_unet",
    "style": "art_scan",
    "scale": 2,
    "noise": -1,
    "relPath": "swin_unet/art_scan/scale2x.onnx",
    "size": 18905935,
    "sha256": "a6d617dd2e6453131779542c31cb44d2b5e4463e2bdbcf1b32fd9e7b4001e4e1",
    "offset": 16,
    "blendSize": 8
  },
  "swin_unet/art_scan/4x/-1": {
    "arch": "swin_unet",
    "style": "art_scan",
    "scale": 4,
    "noise": -1,
    "relPath": "swin_unet/art_scan/scale4x.onnx",
    "size": 18905524,
    "sha256": "9306bad420baf63aa811588057aea71e9ddde820dc6b65b341ddd7c65f21fff5",
    "offset": 32,
    "blendSize": 16
  },
  "swin_unet/photo/1x/0": {
    "arch": "swin_unet",
    "style": "photo",
    "scale": 1,
    "noise": 0,
    "relPath": "swin_unet/photo/noise0.onnx",
    "size": 18905935,
    "sha256": "b0d3b95dadc029196ed1fc8185f7ca1fdac7f0eff67c23c7a9c251d09b3b4905",
    "offset": 8,
    "blendSize": 16
  },
  "swin_unet/photo/2x/0": {
    "arch": "swin_unet",
    "style": "photo",
    "scale": 2,
    "noise": 0,
    "relPath": "swin_unet/photo/noise0_scale2x.onnx",
    "size": 18905935,
    "sha256": "1f23f7da7023d2c501672b8fcf206527c2a72b99e83be53aa23a74527f635c4a",
    "offset": 16,
    "blendSize": 8
  },
  "swin_unet/photo/4x/0": {
    "arch": "swin_unet",
    "style": "photo",
    "scale": 4,
    "noise": 0,
    "relPath": "swin_unet/photo/noise0_scale4x.onnx",
    "size": 18905524,
    "sha256": "9705dac50d090672a4cc02a86107daa142438e3fa842e912a857d7cd31646f26",
    "offset": 32,
    "blendSize": 16
  },
  "swin_unet/photo/1x/1": {
    "arch": "swin_unet",
    "style": "photo",
    "scale": 1,
    "noise": 1,
    "relPath": "swin_unet/photo/noise1.onnx",
    "size": 18905935,
    "sha256": "5f2203bc8c0e7d2947a60d3f8040d8604a554c5f3a7eb34b7ef6cce62fd24172",
    "offset": 8,
    "blendSize": 16
  },
  "swin_unet/photo/2x/1": {
    "arch": "swin_unet",
    "style": "photo",
    "scale": 2,
    "noise": 1,
    "relPath": "swin_unet/photo/noise1_scale2x.onnx",
    "size": 18905935,
    "sha256": "f95749e3fed3ad01628d9aad4f3b61ca4b1dc6c0651c43ff69b60ab45d1c9034",
    "offset": 16,
    "blendSize": 8
  },
  "swin_unet/photo/4x/1": {
    "arch": "swin_unet",
    "style": "photo",
    "scale": 4,
    "noise": 1,
    "relPath": "swin_unet/photo/noise1_scale4x.onnx",
    "size": 18905524,
    "sha256": "e094e18285f33d2936e05c2f7e54e9e5f116b4c51692f74f98cd382a5e4e4855",
    "offset": 32,
    "blendSize": 16
  },
  "swin_unet/photo/1x/2": {
    "arch": "swin_unet",
    "style": "photo",
    "scale": 1,
    "noise": 2,
    "relPath": "swin_unet/photo/noise2.onnx",
    "size": 18905935,
    "sha256": "ccc046bc05ea6f3f859157d12a904f309665ae0c224c019f06c7e6e60ec57d02",
    "offset": 8,
    "blendSize": 16
  },
  "swin_unet/photo/2x/2": {
    "arch": "swin_unet",
    "style": "photo",
    "scale": 2,
    "noise": 2,
    "relPath": "swin_unet/photo/noise2_scale2x.onnx",
    "size": 18905935,
    "sha256": "d09aac8734b1a26e60a27e8e66f99824aceefe25c32c3dcf9af8b7fc6269412d",
    "offset": 16,
    "blendSize": 8
  },
  "swin_unet/photo/4x/2": {
    "arch": "swin_unet",
    "style": "photo",
    "scale": 4,
    "noise": 2,
    "relPath": "swin_unet/photo/noise2_scale4x.onnx",
    "size": 18905524,
    "sha256": "d0fb48e9118add1e822dbc7377f8fc628cfd44161e71cef234060610a5d4d0fc",
    "offset": 32,
    "blendSize": 16
  },
  "swin_unet/photo/1x/3": {
    "arch": "swin_unet",
    "style": "photo",
    "scale": 1,
    "noise": 3,
    "relPath": "swin_unet/photo/noise3.onnx",
    "size": 18905935,
    "sha256": "99ba71a394e7537c9c0c091fc803a2009487d8b0e2494418efcaebeb78ab9574",
    "offset": 8,
    "blendSize": 16
  },
  "swin_unet/photo/2x/3": {
    "arch": "swin_unet",
    "style": "photo",
    "scale": 2,
    "noise": 3,
    "relPath": "swin_unet/photo/noise3_scale2x.onnx",
    "size": 18905935,
    "sha256": "d9932b3972873d11eba38cc3fa21423257340dae720248a733aa8d1fddc0e4ed",
    "offset": 16,
    "blendSize": 8
  },
  "swin_unet/photo/4x/3": {
    "arch": "swin_unet",
    "style": "photo",
    "scale": 4,
    "noise": 3,
    "relPath": "swin_unet/photo/noise3_scale4x.onnx",
    "size": 18905524,
    "sha256": "9f3566a4a5a0dfc50bb69ac46c39fda71639fe4592d9d49f9afb938284b52043",
    "offset": 32,
    "blendSize": 16
  },
  "swin_unet/photo/2x/-1": {
    "arch": "swin_unet",
    "style": "photo",
    "scale": 2,
    "noise": -1,
    "relPath": "swin_unet/photo/scale2x.onnx",
    "size": 18905935,
    "sha256": "008cd5c0b36fed6ddcbdb2240fc5e01a98368e929396de76c281d5f4af0c83dd",
    "offset": 16,
    "blendSize": 8
  },
  "swin_unet/photo/4x/-1": {
    "arch": "swin_unet",
    "style": "photo",
    "scale": 4,
    "noise": -1,
    "relPath": "swin_unet/photo/scale4x.onnx",
    "size": 18905524,
    "sha256": "2a14056c4e3af262d138e2676333ae522eec3dc22ed34699cbdcf45ffe2a829f",
    "offset": 32,
    "blendSize": 16
  }
};

  let ortLoaded = false;
  let activeSession = null;
  let activeSessionKey = null;
  let activeSessionBackend = null;
  const cancelledIds = new Set();

  function normalizeOptions(raw) {
    const opts = raw || {};
    const arch = opts.arch === 'cunet' ? 'cunet' : 'swin_unet';
    let style = String(opts.style || 'art');
    if (arch === 'cunet') {
      style = 'art';
    } else if (style !== 'art' && style !== 'art_scan' && style !== 'photo') {
      style = 'art';
    }
    let scale = Number(opts.scale);
    if (scale !== 1 && scale !== 2 && scale !== 4) scale = 2;
    if (arch === 'cunet' && scale === 4) scale = 2;
    let noise = opts.noise === 'none' || opts.noise === '' || opts.noise == null ? -1 : Number(opts.noise);
    if (![-1, 0, 1, 2, 3].includes(noise)) noise = 1;
    if (scale === 1 && noise < 0) noise = 1;
    return { arch, style, scale, noise };
  }

  function resolveModelEntry(rawOpts) {
    const norm = normalizeOptions(rawOpts);
    const key = `${norm.arch}/${norm.style}/${norm.scale}x/${norm.noise}`;
    const entry = MODEL_CATALOG[key];
    if (!entry) {
      throw new Error(`未対応のWaifu2xモデル構成です: ${key}`);
    }
    return Object.assign({ key, url: MODEL_BASE_URL + entry.relPath }, entry);
  }

  function chooseTileSize(arch, backend, w, h) {
    if (arch === 'cunet') {
      const base = backend === 'webgpu' ? 192 : 128;
      // Ensure multiple of 4 and > 2*offset
      return Math.max(96, base - (base % 4));
    }
    // SwinUNet requires size > 16 and (size - 16) % 48 === 0 -> 64, 112, 160, 208, 256
    const maxDim = Math.max(w || 0, h || 0);
    if (backend === 'webgpu') {
      return maxDim <= 256 ? 112 : 160;
    }
    return 112;
  }

  function isValidTileSize(arch, size) {
    if (!Number.isInteger(size) || size <= 16) return false;
    if (arch === 'cunet') return size % 4 === 0 && size >= 64;
    return (size - 16) % 48 === 0;
  }

  function createSeamConfig(w, h, scale, offset, tileSize, blendSize) {
    const inputOffset = Math.ceil(offset / scale);
    const inputBlendSize = Math.ceil(blendSize / scale);
    const inputTileStep = tileSize - (inputOffset * 2 + inputBlendSize);
    if (inputTileStep <= 0) {
      throw new Error(`タイルサイズが小さすぎます (tile=${tileSize}, step=${inputTileStep})`);
    }
    let hBlocks = 0;
    let inputH = 0;
    while (inputH < h + inputOffset * 2) {
      inputH = hBlocks * inputTileStep + tileSize;
      hBlocks += 1;
    }
    let wBlocks = 0;
    let inputW = 0;
    while (inputW < w + inputOffset * 2) {
      inputW = wBlocks * inputTileStep + tileSize;
      wBlocks += 1;
    }
    return {
      yW: Math.floor(w * scale),
      yH: Math.floor(h * scale),
      hBlocks,
      wBlocks,
      padLeft: inputOffset,
      padTop: inputOffset,
      inputTileStep,
      outputTileStep: inputTileStep * scale,
      outTileSize: tileSize * scale - offset * 2
    };
  }

  function createBlendFilter(outTileSize, blendSize) {
    if (blendSize <= 0) return null;
    const filter = new Float32Array(outTileSize * outTileSize);
    const denom = blendSize + 1;
    for (let y = 0; y < outTileSize; y++) {
      const dy = Math.min(y, outTileSize - 1 - y);
      const row = y * outTileSize;
      for (let x = 0; x < outTileSize; x++) {
        const dx = Math.min(x, outTileSize - 1 - x);
        const d = dy < dx ? dy : dx;
        filter[row + x] = d < blendSize ? (d + 1) / denom : 1.0;
      }
    }
    return filter;
  }

  function validateDimensions(w, h, scale) {
    if (
      !Number.isFinite(w) || !Number.isFinite(h) || !Number.isFinite(scale) ||
      w <= 0 || h <= 0 || scale <= 0
    ) {
      throw new Error(`画像サイズが不正です（入力 ${w}×${h}）`);
    }
    if (Math.min(w, h) < MIN_SIDE) {
      throw new Error(
        `画像サイズが小さすぎます（入力 ${w}×${h}。最小 ${MIN_SIDE}×${MIN_SIDE}px 以上にしてください）`
      );
    }
    const outW = Math.floor(w * scale);
    const outH = Math.floor(h * scale);
    if (outW <= 0 || outH <= 0 || outW > MAX_PNG_DIM || outH > MAX_PNG_DIM) {
      throw new Error(`出力サイズが有効範囲を超えています（入力 ${w}×${h} → 出力 ${outW}×${outH}）`);
    }
  }

  const CRC32_TABLE = (function () {
    const t = new Uint32Array(256);
    for (let i = 0; i < 256; i++) {
      let c = i;
      for (let k = 0; k < 8; k++) {
        c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
      }
      t[i] = c >>> 0;
    }
    return t;
  })();

  function crc32Of(typeBytes, dataBytes) {
    let c = 0xffffffff;
    for (let i = 0; i < typeBytes.length; i++) {
      c = CRC32_TABLE[(c ^ typeBytes[i]) & 0xff] ^ (c >>> 8);
    }
    if (dataBytes) {
      for (let i = 0; i < dataBytes.length; i++) {
        c = CRC32_TABLE[(c ^ dataBytes[i]) & 0xff] ^ (c >>> 8);
      }
    }
    return (c ^ 0xffffffff) >>> 0;
  }

  function makePngChunk(typeStr, dataBytes) {
    const len = dataBytes ? dataBytes.length : 0;
    const out = new Uint8Array(12 + len);
    const dv = new DataView(out.buffer);
    dv.setUint32(0, len, false);
    const typeBytes = new Uint8Array(4);
    for (let i = 0; i < 4; i++) {
      const code = typeStr.charCodeAt(i);
      typeBytes[i] = code;
      out[4 + i] = code;
    }
    if (len > 0) out.set(dataBytes, 8);
    dv.setUint32(8 + len, crc32Of(typeBytes, dataBytes), false);
    return out;
  }

  function createStreamingPngEncoder(width, height, hasAlpha) {
    const PNG_SIG = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
    const ihdr = new Uint8Array(13);
    const ihdrDv = new DataView(ihdr.buffer);
    ihdrDv.setUint32(0, width, false);
    ihdrDv.setUint32(4, height, false);
    ihdr[8] = 8; // bit depth
    ihdr[9] = hasAlpha ? 6 : 2; // 6=RGBA, 2=RGB
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;

    const ihdrChunk = makePngChunk('IHDR', ihdr);
    const iendChunk = makePngChunk('IEND', null);

    if (typeof CompressionStream === 'function') {
      const cs = new CompressionStream('deflate');
      const writer = cs.writable.getWriter();
      const reader = cs.readable.getReader();
      const idatChunks = [];
      let pendingBuf = [];
      let pendingBytes = 0;
      const IDAT_TARGET = 131072;

      const flushPending = () => {
        if (pendingBytes === 0) return;
        let payload;
        if (pendingBuf.length === 1) {
          payload = pendingBuf[0];
        } else {
          payload = new Uint8Array(pendingBytes);
          let off = 0;
          for (let i = 0; i < pendingBuf.length; i++) {
            payload.set(pendingBuf[i], off);
            off += pendingBuf[i].length;
          }
        }
        idatChunks.push(makePngChunk('IDAT', payload));
        pendingBuf = [];
        pendingBytes = 0;
      };

      const readPromise = (async () => {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value && value.byteLength > 0) {
            pendingBuf.push(value);
            pendingBytes += value.byteLength;
            if (pendingBytes >= IDAT_TARGET) flushPending();
          }
        }
        flushPending();
      })();

      return {
        async write(bytes) {
          if (!bytes || bytes.byteLength === 0) return;
          await writer.write(bytes);
        },
        async finish() {
          await writer.close();
          await readPromise;
          const parts = [PNG_SIG, ihdrChunk, ...idatChunks, iendChunk];
          if (typeof Blob !== 'undefined') {
            return new Blob(parts, { type: 'image/png' });
          }
          let total = 0;
          for (let i = 0; i < parts.length; i++) total += parts[i].byteLength;
          const merged = new Uint8Array(total);
          let off = 0;
          for (let i = 0; i < parts.length; i++) {
            merged.set(parts[i], off);
            off += parts[i].byteLength;
          }
          return merged;
        },
        async abort() {
          try { await writer.abort(); } catch (_) {}
          try { await reader.cancel(); } catch (_) {}
          try { await readPromise; } catch (_) {}
        }
      };
    }

    // Fallback when CompressionStream is unavailable: uncompressed zlib stored blocks.
    const idatChunks = [makePngChunk('IDAT', new Uint8Array([0x78, 0x01]))];
    let adlerA = 1;
    let adlerB = 0;
    const MOD_ADLER = 65521;
    const MAX_STORED = 65535;
    return {
      async write(bytes) {
        if (!bytes || bytes.byteLength === 0) return;
        for (let i = 0; i < bytes.length; i++) {
          adlerA = (adlerA + bytes[i]) % MOD_ADLER;
          adlerB = (adlerB + adlerA) % MOD_ADLER;
        }
        let off = 0;
        while (off < bytes.length) {
          const chunkLen = Math.min(MAX_STORED, bytes.length - off);
          const nlen = (~chunkLen) & 0xffff;
          const block = new Uint8Array(5 + chunkLen);
          block[0] = 0x00; // non-final stored block
          block[1] = chunkLen & 0xff;
          block[2] = (chunkLen >>> 8) & 0xff;
          block[3] = nlen & 0xff;
          block[4] = (nlen >>> 8) & 0xff;
          block.set(bytes.subarray(off, off + chunkLen), 5);
          idatChunks.push(makePngChunk('IDAT', block));
          off += chunkLen;
        }
      },
      async finish() {
        const trailer = new Uint8Array(9);
        trailer[0] = 0x01; // final empty stored block
        trailer[1] = 0x00;
        trailer[2] = 0x00;
        trailer[3] = 0xff;
        trailer[4] = 0xff;
        const adler = ((adlerB << 16) | adlerA) >>> 0;
        const dv = new DataView(trailer.buffer);
        dv.setUint32(5, adler, false);
        idatChunks.push(makePngChunk('IDAT', trailer));
        const parts = [PNG_SIG, ihdrChunk, ...idatChunks, iendChunk];
        if (typeof Blob !== 'undefined') {
          return new Blob(parts, { type: 'image/png' });
        }
        let total = 0;
        for (let i = 0; i < parts.length; i++) total += parts[i].byteLength;
        const merged = new Uint8Array(total);
        let off = 0;
        for (let i = 0; i < parts.length; i++) {
          merged.set(parts[i], off);
          off += parts[i].byteLength;
        }
        return merged;
      },
      async abort() {}
    };
  }

  function buildAlphaBilinearX(inW, outW, scale) {
    const x0 = new Int32Array(outW);
    const x1 = new Int32Array(outW);
    const fx = new Float32Array(outW);
    const maxX = inW - 1;
    for (let x = 0; x < outW; x++) {
      let sx = (x + 0.5) / scale - 0.5;
      if (sx < 0) sx = 0;
      else if (sx > maxX) sx = maxX;
      const i0 = Math.floor(sx);
      const i1 = i0 + 1 < inW ? i0 + 1 : maxX;
      x0[x] = i0;
      x1[x] = i1;
      fx[x] = sx - i0;
    }
    return { x0, x1, fx };
  }

  function encodeStripRowSubFilter(stripPixels, rowInStrip, yW, dstY, rawRow, scanline, hasAlpha, origData, inW, inH, scale, alphaX) {
    const bpp = hasAlpha ? 4 : 3;
    const srcBase = rowInStrip * yW * 3;
    if (!hasAlpha) {
      for (let x = 0; x < yW; x++) {
        const s3 = srcBase + x * 3;
        const r = Math.round(Math.max(0, Math.min(1, stripPixels[s3])) * 255);
        const g = Math.round(Math.max(0, Math.min(1, stripPixels[s3 + 1])) * 255);
        const b = Math.round(Math.max(0, Math.min(1, stripPixels[s3 + 2])) * 255);
        rawRow[x * 3] = r;
        rawRow[x * 3 + 1] = g;
        rawRow[x * 3 + 2] = b;
      }
    } else if (scale === 1) {
      const aRowBase = dstY * inW * 4;
      for (let x = 0; x < yW; x++) {
        const s3 = srcBase + x * 3;
        const p4 = x * 4;
        rawRow[p4] = Math.round(Math.max(0, Math.min(1, stripPixels[s3])) * 255);
        rawRow[p4 + 1] = Math.round(Math.max(0, Math.min(1, stripPixels[s3 + 1])) * 255);
        rawRow[p4 + 2] = Math.round(Math.max(0, Math.min(1, stripPixels[s3 + 2])) * 255);
        rawRow[p4 + 3] = origData[aRowBase + x * 4 + 3];
      }
    } else {
      let sy = (dstY + 0.5) / scale - 0.5;
      if (sy < 0) sy = 0;
      else if (sy > inH - 1) sy = inH - 1;
      const y0 = Math.floor(sy);
      const y1 = y0 + 1 < inH ? y0 + 1 : inH - 1;
      const fy = sy - y0;
      const row0 = y0 * inW;
      const row1 = y1 * inW;
      const ax0 = alphaX.x0;
      const ax1 = alphaX.x1;
      const afx = alphaX.fx;
      for (let x = 0; x < yW; x++) {
        const s3 = srcBase + x * 3;
        const p4 = x * 4;
        rawRow[p4] = Math.round(Math.max(0, Math.min(1, stripPixels[s3])) * 255);
        rawRow[p4 + 1] = Math.round(Math.max(0, Math.min(1, stripPixels[s3 + 1])) * 255);
        rawRow[p4 + 2] = Math.round(Math.max(0, Math.min(1, stripPixels[s3 + 2])) * 255);
        const ix0 = ax0[x];
        const ix1 = ax1[x];
        const f = afx[x];
        const a00 = origData[(row0 + ix0) * 4 + 3];
        const a10 = origData[(row0 + ix1) * 4 + 3];
        const a01 = origData[(row1 + ix0) * 4 + 3];
        const a11 = origData[(row1 + ix1) * 4 + 3];
        const top = a00 + (a10 - a00) * f;
        const bot = a01 + (a11 - a01) * f;
        rawRow[p4 + 3] = Math.round(top + (bot - top) * fy);
      }
    }
    scanline[0] = 1; // Sub filter
    for (let i = 0; i < bpp; i++) {
      scanline[1 + i] = rawRow[i];
    }
    const rowLen = yW * bpp;
    for (let i = bpp; i < rowLen; i++) {
      scanline[1 + i] = (rawRow[i] - rawRow[i - bpp]) & 0xff;
    }
  }

  function bleedTransparentRgb(rgba, w, h) {
    let hasTransparent = false;
    for (let i = 3; i < rgba.length; i += 4) {
      if (rgba[i] < 255) {
        hasTransparent = true;
        break;
      }
    }
    if (!hasTransparent) return { rgb: rgba, hasAlpha: false };

    const out = new Uint8ClampedArray(rgba);
    let mask = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) {
      mask[i] = out[i * 4 + 3] > 0 ? 1 : 0;
    }
    for (let pass = 0; pass < 4; pass++) {
      const nextMask = new Uint8Array(mask);
      let changed = false;
      for (let y = 0; y < h; y++) {
        const row = y * w;
        for (let x = 0; x < w; x++) {
          const idx = row + x;
          if (mask[idx]) continue;
          let r = 0, g = 0, b = 0, cnt = 0;
          if (x > 0 && mask[idx - 1]) { const p = (idx - 1) * 4; r += out[p]; g += out[p + 1]; b += out[p + 2]; cnt++; }
          if (x + 1 < w && mask[idx + 1]) { const p = (idx + 1) * 4; r += out[p]; g += out[p + 1]; b += out[p + 2]; cnt++; }
          if (y > 0 && mask[idx - w]) { const p = (idx - w) * 4; r += out[p]; g += out[p + 1]; b += out[p + 2]; cnt++; }
          if (y + 1 < h && mask[idx + w]) { const p = (idx + w) * 4; r += out[p]; g += out[p + 1]; b += out[p + 2]; cnt++; }
          if (cnt > 0) {
            const dst = idx * 4;
            out[dst] = Math.round(r / cnt);
            out[dst + 1] = Math.round(g / cnt);
            out[dst + 2] = Math.round(b / cnt);
            nextMask[idx] = 1;
            changed = true;
          }
        }
      }
      mask = nextMask;
      if (!changed) break;
    }
    return { rgb: out, hasAlpha: true };
  }

  async function sha256Hex(buffer) {
    const digest = await crypto.subtle.digest('SHA-256', buffer);
    return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
  }

  function ensureOrtLoaded() {
    if (ortLoaded && rootScope.ort) return rootScope.ort;
    importScripts(ORT_SCRIPT_URL);
    if (!rootScope.ort) throw new Error('ONNX Runtime Web の読み込みに失敗しました');
    rootScope.ort.env.wasm.wasmPaths = ORT_CDN_BASE;
    rootScope.ort.env.wasm.numThreads = 1;
    ortLoaded = true;
    return rootScope.ort;
  }

  async function probeWebGpu() {
    if (typeof navigator === 'undefined' || !navigator.gpu) return false;
    try {
      const adapter = await navigator.gpu.requestAdapter();
      return Boolean(adapter);
    } catch (_) {
      return false;
    }
  }

  async function loadModelBytes(entry, onProgress, checkCancel) {
    let cache = null;
    try {
      if (typeof caches !== 'undefined') cache = await caches.open(MODEL_CACHE_NAME);
    } catch (_) {
      cache = null;
    }

    if (cache) {
      try {
        const cachedResp = await cache.match(entry.url);
        if (cachedResp) {
          const cachedBytes = await cachedResp.arrayBuffer();
          const digest = await sha256Hex(cachedBytes);
          if (digest === entry.sha256) {
            return { bytes: cachedBytes, fromCache: true };
          }
          await cache.delete(entry.url);
        }
      } catch (_) {
        // Ignore broken cache entries and re-fetch cleanly.
      }
    }

    if (checkCancel) checkCancel();
    const resp = await fetch(entry.url, { mode: 'cors', credentials: 'omit' });
    if (!resp.ok) {
      throw new Error(`Waifu2x モデルの取得に失敗しました (HTTP ${resp.status})`);
    }

    const total = Number(resp.headers.get('content-length') || entry.size || 0);
    let bytes;
    if (resp.body && typeof resp.body.getReader === 'function') {
      const reader = resp.body.getReader();
      const chunks = [];
      let loaded = 0;
      while (true) {
        if (checkCancel) {
          try { checkCancel(); } catch (err) {
            try { await reader.cancel(); } catch (_) {}
            throw err;
          }
        }
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        loaded += value.byteLength;
        if (onProgress) onProgress(loaded, total);
      }
      const merged = new Uint8Array(loaded);
      let offset = 0;
      for (const chunk of chunks) {
        merged.set(chunk, offset);
        offset += chunk.byteLength;
      }
      bytes = merged.buffer;
    } else {
      bytes = await resp.arrayBuffer();
      if (onProgress) onProgress(bytes.byteLength, total || bytes.byteLength);
    }

    const digest = await sha256Hex(bytes);
    if (digest !== entry.sha256) {
      throw new Error('Waifu2x モデルのSHA-256検証に失敗しました。再試行してください。');
    }

    if (cache) {
      try {
        await cache.put(
          entry.url,
          new Response(bytes.slice(0), {
            headers: {
              'Content-Type': 'application/octet-stream',
              'X-Content-SHA256': entry.sha256
            }
          })
        );
      } catch (_) {
        // Cache quota exceeded is non-fatal.
      }
    }
    return { bytes, fromCache: false };
  }

  async function ensureSession(entry, preferredBackend, postStage, checkCancel) {
    if (activeSession && activeSessionKey === entry.key && (!preferredBackend || activeSessionBackend === preferredBackend)) {
      return { net: activeSession, backend: activeSessionBackend, fromCache: true };
    }
    if (activeSession) {
      try { await activeSession.release(); } catch (_) {}
      activeSession = null;
      activeSessionKey = null;
      activeSessionBackend = null;
    }

    const ort = ensureOrtLoaded();
    postStage('model_download', `モデルを確認中 (${entry.arch} / ${entry.style})...`, 0.04);
    const { bytes, fromCache } = await loadModelBytes(
      entry,
      (loaded, total) => {
        const mb = (loaded / (1024 * 1024)).toFixed(1);
        const totalMb = ((total || entry.size) / (1024 * 1024)).toFixed(1);
        const frac = total > 0 ? Math.min(1, loaded / total) : 0.5;
        postStage('model_download', `初回モデルを取得中 (${mb} / ${totalMb} MB)...`, 0.04 + frac * 0.18);
      },
      checkCancel
    );
    if (checkCancel) checkCancel();

    const tryWebGpu = preferredBackend !== 'wasm' && (await probeWebGpu());
    if (tryWebGpu) {
      try {
        postStage('model_init', 'WebGPU で Waifu2x モデルを初期化中...', 0.24);
        activeSession = await ort.InferenceSession.create(bytes, {
          executionProviders: ['webgpu'],
          graphOptimizationLevel: 'all'
        });
        activeSessionKey = entry.key;
        activeSessionBackend = 'webgpu';
        return { net: activeSession, backend: 'webgpu', fromCache };
      } catch (_) {
        // Gracefully fall back to CPU (WASM) when WebGPU shader compilation or adapter fails.
        activeSession = null;
      }
    }

    if (checkCancel) checkCancel();
    postStage('model_init', 'CPU (WASM) で Waifu2x モデルを初期化中...', 0.24);
    activeSession = await ort.InferenceSession.create(bytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all'
    });
    activeSessionKey = entry.key;
    activeSessionBackend = 'wasm';
    return { net: activeSession, backend: 'wasm', fromCache };
  }

  function checkCancelled(jobId) {
    if (cancelledIds.has(jobId)) {
      const err = new Error('処理がキャンセルされました');
      err.cancelled = true;
      throw err;
    }
  }

  async function runTilesToPng(net, entry, backend, srcRgb, origData, hasAlpha, w, h, postStage, guard) {
    const ort = rootScope.ort;
    const inputName = (net.inputNames && net.inputNames[0]) || 'x';
    const outputName = (net.outputNames && net.outputNames[0]) || 'y';
    const tileSize = chooseTileSize(entry.arch, backend, w, h);
    const cfg = createSeamConfig(w, h, entry.scale, entry.offset, tileSize, entry.blendSize);
    const blendFilter = createBlendFilter(cfg.outTileSize, entry.blendSize);

    const stripH = cfg.outTileSize;
    const overlapH = Math.max(0, cfg.outTileSize - cfg.outputTileStep);
    const stripPixels = new Float32Array(stripH * cfg.yW * 3);
    const stripWeights = blendFilter ? new Float32Array(stripH * cfg.yW) : null;
    const tilePlane = tileSize * tileSize;
    const tensorBuf = new Float32Array(tilePlane * 3);

    const bpp = hasAlpha ? 4 : 3;
    const stride = 1 + cfg.yW * bpp;
    const rawRow = new Uint8Array(cfg.yW * bpp);
    const alphaX = (hasAlpha && entry.scale > 1) ? buildAlphaBilinearX(w, cfg.yW, entry.scale) : null;
    const pngEncoder = createStreamingPngEncoder(cfg.yW, cfg.yH, hasAlpha);

    const totalTiles = cfg.hBlocks * cfg.wBlocks;
    let doneTiles = 0;
    const backendLabel = backend === 'webgpu' ? 'WebGPU' : 'CPU (WASM)';
    const MAX_CHUNK_BYTES = 1024 * 1024;
    const rowsPerWrite = Math.max(1, Math.floor(MAX_CHUNK_BYTES / stride));

    try {
      for (let hi = 0; hi < cfg.hBlocks; hi++) {
        const inTop = hi * cfg.inputTileStep;
        const outTop = hi * cfg.outputTileStep;
        if (outTop >= cfg.yH) break;

        for (let wi = 0; wi < cfg.wBlocks; wi++) {
          guard();
          doneTiles += 1;
          postStage(
            'infer',
            `${backendLabel} Waifu2x 処理中 (${doneTiles}/${totalTiles} タイル)...`,
            0.26 + ((doneTiles - 1) / totalTiles) * 0.68
          );
          const inLeft = wi * cfg.inputTileStep;
          const outLeft = wi * cfg.outputTileStep;

          for (let ty = 0; ty < tileSize; ty++) {
            let sy = inTop + ty - cfg.padTop;
            if (sy < 0) sy = 0;
            else if (sy >= h) sy = h - 1;
            const srcRow = sy * w;
            const dstRow = ty * tileSize;
            for (let tx = 0; tx < tileSize; tx++) {
              let sx = inLeft + tx - cfg.padLeft;
              if (sx < 0) sx = 0;
              else if (sx >= w) sx = w - 1;
              const pIdx = (srcRow + sx) * 4;
              const tIdx = dstRow + tx;
              tensorBuf[tIdx] = srcRgb[pIdx] / 255.0;
              tensorBuf[tilePlane + tIdx] = srcRgb[pIdx + 1] / 255.0;
              tensorBuf[2 * tilePlane + tIdx] = srcRgb[pIdx + 2] / 255.0;
            }
          }

          const inputTensor = new ort.Tensor('float32', tensorBuf, [1, 3, tileSize, tileSize]);
          let outputs = null;
          try {
            outputs = await net.run({ [inputName]: inputTensor });
            const outTensor = outputs[outputName] || outputs[Object.keys(outputs)[0]];
            const outData = outTensor.data;
            const dims = outTensor.dims;
            const oh = dims[dims.length - 2];
            const ow = dims[dims.length - 1];
            const outPlane = oh * ow;

            const yMax = Math.min(oh, stripH, cfg.yH - outTop);
            const xMax = Math.min(ow, cfg.yW - outLeft);
            for (let oy = 0; oy < yMax; oy++) {
              const dstRow = oy * cfg.yW;
              const srcRow = oy * ow;
              for (let ox = 0; ox < xMax; ox++) {
                const dstX = outLeft + ox;
                const dstIdx = dstRow + dstX;
                const dst3 = dstIdx * 3;
                const sIdx = srcRow + ox;
                let r = outData[sIdx];
                let g = outData[outPlane + sIdx];
                let b = outData[2 * outPlane + sIdx];
                if (r < 0) r = 0; else if (r > 1) r = 1;
                if (g < 0) g = 0; else if (g > 1) g = 1;
                if (b < 0) b = 0; else if (b > 1) b = 1;

                if (blendFilter && stripWeights) {
                  const fw = blendFilter[oy * cfg.outTileSize + ox];
                  const oldW = stripWeights[dstIdx];
                  const nextW = oldW + fw;
                  const prevRatio = oldW / nextW;
                  const curRatio = 1.0 - prevRatio;
                  stripPixels[dst3] = stripPixels[dst3] * prevRatio + r * curRatio;
                  stripPixels[dst3 + 1] = stripPixels[dst3 + 1] * prevRatio + g * curRatio;
                  stripPixels[dst3 + 2] = stripPixels[dst3 + 2] * prevRatio + b * curRatio;
                  stripWeights[dstIdx] = nextW;
                } else {
                  stripPixels[dst3] = r;
                  stripPixels[dst3 + 1] = g;
                  stripPixels[dst3 + 2] = b;
                }
              }
            }
          } finally {
            if (outputs) {
              for (const key of Object.keys(outputs)) {
                try { if (outputs[key] && typeof outputs[key].dispose === 'function') outputs[key].dispose(); } catch (_) {}
              }
            }
            try { if (typeof inputTensor.dispose === 'function') inputTensor.dispose(); } catch (_) {}
          }
        }

        // Flush finalized rows of this tile strip directly into the streaming PNG encoder.
        const isLastBlock = (hi === cfg.hBlocks - 1) || ((hi + 1) * cfg.outputTileStep >= cfg.yH);
        const flushRows = isLastBlock ? (cfg.yH - outTop) : Math.min(cfg.outputTileStep, cfg.yH - outTop);
        let written = 0;
        while (written < flushRows) {
          guard();
          const batch = Math.min(rowsPerWrite, flushRows - written);
          const chunk = new Uint8Array(batch * stride);
          for (let r = 0; r < batch; r++) {
            const sy = written + r;
            const scanlineView = chunk.subarray(r * stride, (r + 1) * stride);
            encodeStripRowSubFilter(
              stripPixels, sy, cfg.yW, outTop + sy, rawRow, scanlineView,
              hasAlpha, origData, w, h, entry.scale, alphaX
            );
          }
          await pngEncoder.write(chunk);
          written += batch;
        }

        // Shift overlap rows to the top of the strip for the next tile row.
        if (!isLastBlock) {
          const shiftStartPx = cfg.outputTileStep * cfg.yW;
          const overlapPx = overlapH * cfg.yW;
          if (overlapH > 0) {
            stripPixels.copyWithin(0, shiftStartPx * 3, (shiftStartPx + overlapPx) * 3);
            stripPixels.fill(0, overlapPx * 3);
            if (stripWeights) {
              stripWeights.copyWithin(0, shiftStartPx, shiftStartPx + overlapPx);
              stripWeights.fill(0, overlapPx);
            }
          } else {
            stripPixels.fill(0);
            if (stripWeights) stripWeights.fill(0);
          }
        }
      }

      guard();
      postStage('encode', 'PNG画像を生成中...', 0.96);
      const blob = await pngEncoder.finish();
      return { blob, outW: cfg.yW, outH: cfg.yH };
    } catch (err) {
      await pngEncoder.abort();
      throw err;
    }
  }

  async function runUpscaleJob(msg) {
    const jobId = msg.id;
    const startedAt = performance.now();
    const entry = resolveModelEntry(msg.options);
    const guard = () => checkCancelled(jobId);
    const postStage = (phase, label, progress) => {
      rootScope.postMessage({ id: jobId, type: 'progress', phase, label, progress });
    };

    const bitmap = await createImageBitmap(msg.blob);
    const w = bitmap.width;
    const h = bitmap.height;
    try {
      validateDimensions(w, h, entry.scale);
    } catch (err) {
      bitmap.close();
      throw err;
    }

    const origCanvas = new OffscreenCanvas(w, h);
    const og = origCanvas.getContext('2d');
    og.drawImage(bitmap, 0, 0);
    bitmap.close();
    const origData = og.getImageData(0, 0, w, h).data;
    origCanvas.width = 1;
    origCanvas.height = 1;
    const { rgb: srcRgb, hasAlpha } = bleedTransparentRgb(origData, w, h);

    let { net, backend } = await ensureSession(entry, msg.backend || null, postStage, guard);
    let result;
    try {
      result = await runTilesToPng(net, entry, backend, srcRgb, origData, hasAlpha, w, h, postStage, guard);
    } catch (err) {
      if (err && err.cancelled) throw err;
      if (backend === 'webgpu') {
        // Automatic fallback to CPU WASM if WebGPU fails mid-inference.
        postStage('model_init', 'WebGPU推論に失敗したため CPU (WASM) へ切替中...', 0.25);
        const fb = await ensureSession(entry, 'wasm', postStage, guard);
        net = fb.net;
        backend = fb.backend;
        result = await runTilesToPng(net, entry, backend, srcRgb, origData, hasAlpha, w, h, postStage, guard);
      } else {
        throw err;
      }
    }

    const elapsed = (performance.now() - startedAt) / 1000;
    rootScope.postMessage({
      id: jobId,
      type: 'done',
      blob: result.blob,
      inputWidth: w,
      inputHeight: h,
      width: result.outW,
      height: result.outH,
      elapsed,
      backend,
      modelKey: entry.key
    });
  }

  if (typeof rootScope.addEventListener === 'function' && typeof module === 'undefined') {
    rootScope.onmessage = function (event) {
      const msg = event && event.data ? event.data : {};
      if (msg.type === 'cancel') {
        if (msg.id) cancelledIds.add(msg.id);
        return;
      }
      if (msg.type === 'upscale') {
        runUpscaleJob(msg).catch((err) => {
          if (err && err.cancelled) {
            rootScope.postMessage({ id: msg.id, type: 'cancelled' });
          } else {
            rootScope.postMessage({
              id: msg.id,
              type: 'error',
              error: (err && err.message) ? err.message : 'Waifu2x 処理に失敗しました。'
            });
          }
        }).finally(() => {
          if (msg.id) cancelledIds.delete(msg.id);
        });
      }
    };
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
      MODEL_CACHE_NAME,
      MODEL_BASE_URL,
      MODEL_CATALOG,
      normalizeOptions,
      resolveModelEntry,
      chooseTileSize,
      isValidTileSize,
      createSeamConfig,
      createBlendFilter,
      validateDimensions,
      bleedTransparentRgb,
      createStreamingPngEncoder,
      buildAlphaBilinearX,
      encodeStripRowSubFilter
    };
  }
})(typeof self !== 'undefined' ? self : globalThis);
