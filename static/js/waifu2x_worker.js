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
  const ORT_CDN_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
  const ORT_SCRIPT_URL = ORT_CDN_BASE + 'ort.webgpu.min.js';
  const MAX_PNG_DIM = 0x7fffffff;
  const BYTE_TO_FLOAT = (function () {
    const t = new Float32Array(256);
    for (let i = 0; i < 256; i++) t[i] = i / 255.0;
    return t;
  })();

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
  let activeSessionPrecision = null;
  let activeSessionFixedBatch = null;
  let activeSessionFixedTile = null;
  let cachedModelKey = null;
  let cachedModelBytes = null;
  let cachedModelSymDims = null;
  let cachedFp16Key = null;
  let cachedFp16Bytes = null;
  let webGpuProbeCache = null;
  const cancelledIds = new Set();
  const helperPorts = [];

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
      const base = backend === 'webgpu' ? 256 : 128;
      // Ensure multiple of 4 and > 2*offset
      return Math.max(96, base - (base % 4));
    }
    // SwinUNet requires size > 16 and (size - 16) % 48 === 0 -> 64, 112, 160, 208, 256, 304
    const maxDim = Math.max(w || 0, h || 0);
    if (backend === 'webgpu') {
      return maxDim <= 256 ? 160 : 208;
    }
    return 112;
  }

  function chooseOptimalTileSize(entry, backend, w, h) {
    if (entry.arch === 'swin_unet' && backend === 'webgpu') {
      const maxDim = Math.max(w || 0, h || 0);
      if (maxDim <= 112) return 112;
      if (maxDim <= 208) return 208;
      if (maxDim <= 304) return 304;
      return 400;
    }
    const candidates = entry.arch === 'cunet'
      ? (backend === 'webgpu' ? [512, 384, 320, 256, 192, 128] : [128, 160])
      : [112, 160];
    const dispatchPenalty = backend === 'webgpu' ? 16384 : 4096;
    let bestTile = candidates[0];
    let bestCost = Infinity;
    for (let i = 0; i < candidates.length; i++) {
      const tile = candidates[i];
      const cfg = createSeamConfig(w, h, entry.scale, entry.offset, tile, entry.blendSize);
      const cost = cfg.hBlocks * cfg.wBlocks * (tile * tile + dispatchPenalty);
      if (cost < bestCost) {
        bestCost = cost;
        bestTile = tile;
      }
    }
    return bestTile;
  }

  const _f32Scratch = new Float32Array(1);
  const _u32Scratch = new Uint32Array(_f32Scratch.buffer);

  function floatBitsToHalfBits(bits) {
    const sign = (bits >>> 16) & 0x8000;
    const exp = (bits >>> 23) & 0xff;
    const mant = bits & 0x007fffff;
    if (exp === 0xff) {
      return mant !== 0 ? (sign | 0x7e00) : (sign | 0x7c00);
    }
    const newExp = exp - 127 + 15;
    if (newExp >= 31) {
      return sign | 0x7bff;
    }
    if (newExp <= 0) {
      if (newExp < -10) return sign;
      const shifted = (mant | 0x00800000) >>> (1 - newExp);
      const rounded = (shifted + 0x00001000 + ((shifted >>> 13) & 1)) >>> 13;
      return sign | rounded;
    }
    const roundedMant = mant + 0x00001000 - 1 + ((mant >>> 13) & 1);
    if ((roundedMant & 0x00800000) !== 0) {
      const incExp = newExp + 1;
      return incExp >= 31 ? (sign | 0x7bff) : (sign | (incExp << 10));
    }
    return sign | (newExp << 10) | (roundedMant >>> 13);
  }

  function floatToHalfBits(val) {
    _f32Scratch[0] = val;
    return floatBitsToHalfBits(_u32Scratch[0]);
  }

  function encodeUtf8String(str) {
    if (typeof TextEncoder === 'function') {
      return new TextEncoder().encode(str);
    }
    const out = new Uint8Array(str.length);
    for (let i = 0; i < str.length; i++) out[i] = str.charCodeAt(i) & 0x7f;
    return out;
  }

  function createProtoWriter(initialCap) {
    let buf = new Uint8Array(Math.max(256, initialCap || 256));
    let len = 0;
    const ensure = (extra) => {
      if (len + extra <= buf.length) return;
      let nextCap = buf.length * 2;
      while (nextCap < len + extra) nextCap *= 2;
      const next = new Uint8Array(nextCap);
      next.set(buf.subarray(0, len), 0);
      buf = next;
    };
    const writeVarint = (v) => {
      ensure(10);
      let n = v;
      while (n >= 0x80) {
        buf[len++] = (n & 0x7f) | 0x80;
        n = Math.floor(n / 128);
      }
      buf[len++] = n & 0x7f;
    };
    const writeSlice = (src, start, end) => {
      const n = end - start;
      if (n <= 0) return;
      ensure(n);
      buf.set(src.subarray(start, end), len);
      len += n;
    };
    const writeBytes = (bytes) => {
      if (!bytes.length) return;
      ensure(bytes.length);
      buf.set(bytes, len);
      len += bytes.length;
    };
    const writeVarintField = (fn, v) => {
      writeVarint(fn * 8);
      writeVarint(v);
    };
    const writeLenDelimField = (fn, bytes) => {
      writeVarint(fn * 8 + 2);
      writeVarint(bytes.length);
      writeBytes(bytes);
    };
    const writeStringField = (fn, str) => {
      writeLenDelimField(fn, encodeUtf8String(str));
    };
    return {
      writeVarint,
      writeSlice,
      writeBytes,
      writeVarintField,
      writeLenDelimField,
      writeStringField,
      toUint8Array: () => buf.slice(0, len)
    };
  }

  function convertOnnxToFp16(bytes) {
    const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const total = u8.length;
    const DTYPE_FLOAT = 1;
    const DTYPE_INT64 = 7;
    const DTYPE_BOOL = 9;
    const DTYPE_FLOAT16 = 10;

    const buildCastNode = (srcName, dstName, toType, nodeName) => {
      const attr = createProtoWriter(32);
      attr.writeStringField(1, 'to');
      attr.writeVarintField(3, toType);
      attr.writeVarintField(20, 2); // INT
      const node = createProtoWriter(64);
      node.writeStringField(1, srcName);
      node.writeStringField(2, dstName);
      node.writeStringField(3, nodeName);
      node.writeStringField(4, 'Cast');
      node.writeLenDelimField(5, attr.toUint8Array());
      return node.toUint8Array();
    };

    const readValueInfoNameAndDtype = (s, e) => {
      let p = s;
      let name = null;
      let dtype = 0;
      const parseType = (ts, te) => {
        let tp = ts;
        while (tp < te) {
          const t = readProtobufVarint(u8, tp, te);
          if (!t) break;
          tp = t.pos;
          const fn = Math.floor(t.val / 8);
          const wt = t.val & 7;
          if (wt === 0) { const v = readProtobufVarint(u8, tp, te); if (!v) break; tp = v.pos; }
          else if (wt === 1) tp += 8;
          else if (wt === 5) tp += 4;
          else if (wt === 2) {
            const l = readProtobufVarint(u8, tp, te); if (!l) break;
            const ns = l.pos; const ne = Math.min(te, ns + l.val);
            if (fn === 1) {
              let cp = ns;
              while (cp < ne) {
                const ct = readProtobufVarint(u8, cp, ne); if (!ct) break;
                cp = ct.pos;
                const cfn = Math.floor(ct.val / 8);
                const cwt = ct.val & 7;
                if (cwt === 0) {
                  const cv = readProtobufVarint(u8, cp, ne); if (!cv) break;
                  if (cfn === 1) dtype = cv.val;
                  cp = cv.pos;
                } else if (cwt === 1) cp += 8;
                else if (cwt === 5) cp += 4;
                else if (cwt === 2) { const cl = readProtobufVarint(u8, cp, ne); if (!cl) break; cp = Math.min(ne, cl.pos + cl.val); }
                else break;
              }
            }
            tp = ne;
          } else break;
        }
      };
      while (p < e) {
        const t = readProtobufVarint(u8, p, e); if (!t) break;
        p = t.pos;
        const fn = Math.floor(t.val / 8);
        const wt = t.val & 7;
        if (wt === 0) { const v = readProtobufVarint(u8, p, e); if (!v) break; p = v.pos; }
        else if (wt === 1) p += 8;
        else if (wt === 5) p += 4;
        else if (wt === 2) {
          const l = readProtobufVarint(u8, p, e); if (!l) break;
          const ns = l.pos; const ne = Math.min(e, ns + l.val);
          if (fn === 1) name = decodeUtf8Slice(u8, ns, ne);
          else if (fn === 2) parseType(ns, ne);
          p = ne;
        } else break;
      }
      return { name, dtype };
    };

    const convertTensorProto = (s, e) => {
      let dataType = 0;
      let p = s;
      while (p < e) {
        const t = readProtobufVarint(u8, p, e); if (!t) break;
        p = t.pos;
        const fn = Math.floor(t.val / 8);
        const wt = t.val & 7;
        if (wt === 0) {
          const v = readProtobufVarint(u8, p, e); if (!v) break;
          if (fn === 2) dataType = v.val;
          p = v.pos;
        } else if (wt === 1) p += 8;
        else if (wt === 5) p += 4;
        else if (wt === 2) { const l = readProtobufVarint(u8, p, e); if (!l) break; p = Math.min(e, l.pos + l.val); }
        else break;
      }
      if (dataType !== DTYPE_FLOAT) return null;

      const w = createProtoWriter(Math.max(64, Math.floor((e - s) / 2) + 32));
      const floatValues = [];
      let hasRawData = false;
      p = s;
      while (p < e) {
        const fs = p;
        const t = readProtobufVarint(u8, p, e); if (!t) break;
        p = t.pos;
        const fn = Math.floor(t.val / 8);
        const wt = t.val & 7;
        if (wt === 0) {
          const v = readProtobufVarint(u8, p, e); if (!v) break;
          if (fn === 2) w.writeVarintField(2, DTYPE_FLOAT16);
          else w.writeSlice(u8, fs, v.pos);
          p = v.pos;
        } else if (wt === 1) {
          const ne = Math.min(e, p + 8);
          w.writeSlice(u8, fs, ne);
          p = ne;
        } else if (wt === 5) {
          const ne = Math.min(e, p + 4);
          if (fn === 4 && ne - p === 4) {
            const bits = (u8[p] | (u8[p + 1] << 8) | (u8[p + 2] << 16) | (u8[p + 3] << 24)) >>> 0;
            floatValues.push(bits);
          } else {
            w.writeSlice(u8, fs, ne);
          }
          p = ne;
        } else if (wt === 2) {
          const l = readProtobufVarint(u8, p, e); if (!l) break;
          const ps = l.pos; const pe = Math.min(e, ps + l.val);
          if (fn === 4) {
            for (let k = ps; k + 4 <= pe; k += 4) {
              floatValues.push((u8[k] | (u8[k + 1] << 8) | (u8[k + 2] << 16) | (u8[k + 3] << 24)) >>> 0);
            }
          } else if (fn === 9) {
            hasRawData = true;
            const cnt = (pe - ps) >>> 2;
            const fp16Raw = new Uint8Array(cnt * 2);
            for (let i = 0; i < cnt; i++) {
              const k = ps + (i << 2);
              const bits = (u8[k] | (u8[k + 1] << 8) | (u8[k + 2] << 16) | (u8[k + 3] << 24)) >>> 0;
              const h = floatBitsToHalfBits(bits);
              fp16Raw[i * 2] = h & 0xff;
              fp16Raw[i * 2 + 1] = (h >>> 8) & 0xff;
            }
            w.writeLenDelimField(9, fp16Raw);
          } else {
            w.writeSlice(u8, fs, pe);
          }
          p = pe;
        } else {
          w.writeSlice(u8, fs, e);
          break;
        }
      }
      if (!hasRawData && floatValues.length > 0) {
        const fp16Raw = new Uint8Array(floatValues.length * 2);
        for (let i = 0; i < floatValues.length; i++) {
          const h = floatBitsToHalfBits(floatValues[i]);
          fp16Raw[i * 2] = h & 0xff;
          fp16Raw[i * 2 + 1] = (h >>> 8) & 0xff;
        }
        w.writeLenDelimField(9, fp16Raw);
      }
      return w.toUint8Array();
    };

    const convertAttributeProto = (s, e, isCastOp) => {
      let attrName = '';
      let p = s;
      let needsRewrite = false;
      while (p < e) {
        const t = readProtobufVarint(u8, p, e); if (!t) break;
        p = t.pos;
        const fn = Math.floor(t.val / 8);
        const wt = t.val & 7;
        if (wt === 0) {
          const v = readProtobufVarint(u8, p, e); if (!v) break;
          if (isCastOp && fn === 3 && v.val === DTYPE_FLOAT) needsRewrite = true;
          p = v.pos;
        } else if (wt === 1) p += 8;
        else if (wt === 5) p += 4;
        else if (wt === 2) {
          const l = readProtobufVarint(u8, p, e); if (!l) break;
          const ps = l.pos; const pe = Math.min(e, ps + l.val);
          if (fn === 1) attrName = decodeUtf8Slice(u8, ps, pe);
          else if (fn === 5 || fn === 10) needsRewrite = true;
          p = pe;
        } else break;
      }
      if (!needsRewrite) return null;
      const rewriteCastTo = isCastOp && attrName === 'to';
      const w = createProtoWriter(e - s);
      let changed = false;
      p = s;
      while (p < e) {
        const fs = p;
        const t = readProtobufVarint(u8, p, e); if (!t) break;
        p = t.pos;
        const fn = Math.floor(t.val / 8);
        const wt = t.val & 7;
        if (wt === 0) {
          const v = readProtobufVarint(u8, p, e); if (!v) break;
          if (rewriteCastTo && fn === 3 && v.val === DTYPE_FLOAT) {
            w.writeVarintField(3, DTYPE_FLOAT16);
            changed = true;
          } else {
            w.writeSlice(u8, fs, v.pos);
          }
          p = v.pos;
        } else if (wt === 1) {
          const ne = Math.min(e, p + 8);
          w.writeSlice(u8, fs, ne);
          p = ne;
        } else if (wt === 5) {
          const ne = Math.min(e, p + 4);
          w.writeSlice(u8, fs, ne);
          p = ne;
        } else if (wt === 2) {
          const l = readProtobufVarint(u8, p, e); if (!l) break;
          const ps = l.pos; const pe = Math.min(e, ps + l.val);
          if (fn === 5 || fn === 10) {
            const conv = convertTensorProto(ps, pe);
            if (conv) {
              w.writeLenDelimField(fn, conv);
              changed = true;
            } else {
              w.writeSlice(u8, fs, pe);
            }
          } else {
            w.writeSlice(u8, fs, pe);
          }
          p = pe;
        } else {
          w.writeSlice(u8, fs, e);
          break;
        }
      }
      return changed ? w.toUint8Array() : null;
    };

    const readTensorNameAndDtype = (s, e) => {
      let name = null;
      let dtype = 0;
      let p = s;
      while (p < e) {
        const t = readProtobufVarint(u8, p, e); if (!t) break;
        p = t.pos;
        const fn = Math.floor(t.val / 8);
        const wt = t.val & 7;
        if (wt === 0) {
          const v = readProtobufVarint(u8, p, e); if (!v) break;
          if (fn === 2) dtype = v.val;
          p = v.pos;
        } else if (wt === 1) p += 8;
        else if (wt === 5) p += 4;
        else if (wt === 2) {
          const l = readProtobufVarint(u8, p, e); if (!l) break;
          const ps = l.pos; const pe = Math.min(e, ps + l.val);
          if (fn === 8) name = decodeUtf8Slice(u8, ps, pe);
          p = pe;
        } else break;
      }
      return { name, dtype };
    };

    const parseNodeMeta = (s, e) => {
      let opType = '';
      const inputs = [];
      const outputs = [];
      let castTo = null;
      let constTensorDtype = null;
      let p = s;
      while (p < e) {
        const t = readProtobufVarint(u8, p, e); if (!t) break;
        p = t.pos;
        const fn = Math.floor(t.val / 8);
        const wt = t.val & 7;
        if (wt === 0) { const v = readProtobufVarint(u8, p, e); if (!v) break; p = v.pos; }
        else if (wt === 1) p += 8;
        else if (wt === 5) p += 4;
        else if (wt === 2) {
          const l = readProtobufVarint(u8, p, e); if (!l) break;
          const ps = l.pos; const pe = Math.min(e, ps + l.val);
          if (fn === 1) inputs.push(decodeUtf8Slice(u8, ps, pe));
          else if (fn === 2) outputs.push(decodeUtf8Slice(u8, ps, pe));
          else if (fn === 4) opType = decodeUtf8Slice(u8, ps, pe);
          else if (fn === 5) {
            let attrName = '';
            let attrInt = null;
            let attrTensorDt = null;
            let ap = ps;
            while (ap < pe) {
              const at = readProtobufVarint(u8, ap, pe); if (!at) break;
              ap = at.pos;
              const afn = Math.floor(at.val / 8);
              const awt = at.val & 7;
              if (awt === 0) {
                const av = readProtobufVarint(u8, ap, pe); if (!av) break;
                if (afn === 3) attrInt = av.val;
                ap = av.pos;
              } else if (awt === 1) ap += 8;
              else if (awt === 5) ap += 4;
              else if (awt === 2) {
                const al = readProtobufVarint(u8, ap, pe); if (!al) break;
                const aps = al.pos; const ape = Math.min(pe, aps + al.val);
                if (afn === 1) attrName = decodeUtf8Slice(u8, aps, ape);
                else if (afn === 5) attrTensorDt = readTensorNameAndDtype(aps, ape).dtype;
                ap = ape;
              } else break;
            }
            if (attrName === 'to' && attrInt !== null) castTo = attrInt;
            if (attrName === 'value' && attrTensorDt !== null) constTensorDtype = attrTensorDt;
          }
          p = pe;
        } else break;
      }
      return { opType, inputs, outputs, castTo, constTensorDtype };
    };

    const convertNodeProto = (s, e, inName, fp16InName, outName, fp16OutName, boundaryStaticFloats) => {
      let opType = '';
      let p = s;
      while (p < e) {
        const t = readProtobufVarint(u8, p, e); if (!t) break;
        p = t.pos;
        const fn = Math.floor(t.val / 8);
        const wt = t.val & 7;
        if (wt === 0) { const v = readProtobufVarint(u8, p, e); if (!v) break; p = v.pos; }
        else if (wt === 1) p += 8;
        else if (wt === 5) p += 4;
        else if (wt === 2) {
          const l = readProtobufVarint(u8, p, e); if (!l) break;
          const ps = l.pos; const pe = Math.min(e, ps + l.val);
          if (fn === 4) opType = decodeUtf8Slice(u8, ps, pe);
          p = pe;
        } else break;
      }
      const isCastOp = opType === 'Cast';
      const w = createProtoWriter(e - s + 32);
      let changed = false;
      p = s;
      while (p < e) {
        const fs = p;
        const t = readProtobufVarint(u8, p, e); if (!t) break;
        p = t.pos;
        const fn = Math.floor(t.val / 8);
        const wt = t.val & 7;
        if (wt === 0) {
          const v = readProtobufVarint(u8, p, e); if (!v) break;
          w.writeSlice(u8, fs, v.pos);
          p = v.pos;
        } else if (wt === 1) {
          const ne = Math.min(e, p + 8);
          w.writeSlice(u8, fs, ne);
          p = ne;
        } else if (wt === 5) {
          const ne = Math.min(e, p + 4);
          w.writeSlice(u8, fs, ne);
          p = ne;
        } else if (wt === 2) {
          const l = readProtobufVarint(u8, p, e); if (!l) break;
          const ps = l.pos; const pe = Math.min(e, ps + l.val);
          if (fn === 1) {
            const nm = decodeUtf8Slice(u8, ps, pe);
            if (nm === inName) {
              w.writeStringField(1, fp16InName);
              changed = true;
            } else if (boundaryStaticFloats && boundaryStaticFloats.has(nm)) {
              w.writeStringField(1, '__fp16_static_' + nm);
              changed = true;
            } else {
              w.writeSlice(u8, fs, pe);
            }
          } else if (fn === 2) {
            const nm = decodeUtf8Slice(u8, ps, pe);
            if (nm === outName) {
              w.writeStringField(2, fp16OutName);
              changed = true;
            } else {
              w.writeSlice(u8, fs, pe);
            }
          } else if (fn === 5) {
            const conv = convertAttributeProto(ps, pe, isCastOp);
            if (conv) {
              w.writeLenDelimField(5, conv);
              changed = true;
            } else {
              w.writeSlice(u8, fs, pe);
            }
          } else {
            w.writeSlice(u8, fs, pe);
          }
          p = pe;
        } else {
          w.writeSlice(u8, fs, e);
          break;
        }
      }
      return changed ? w.toUint8Array() : null;
    };

    const convertGraph = (gs, ge) => {
      let primaryInput = null;
      let primaryOutput = null;
      const initDtypes = new Map();
      const nodeMetas = [];
      let sp = gs;
      while (sp < ge) {
        const t = readProtobufVarint(u8, sp, ge); if (!t) break;
        sp = t.pos;
        const fn = Math.floor(t.val / 8);
        const wt = t.val & 7;
        if (wt === 0) { const v = readProtobufVarint(u8, sp, ge); if (!v) break; sp = v.pos; }
        else if (wt === 1) sp += 8;
        else if (wt === 5) sp += 4;
        else if (wt === 2) {
          const l = readProtobufVarint(u8, sp, ge); if (!l) break;
          const ps = l.pos; const pe = Math.min(ge, ps + l.val);
          if (fn === 1) {
            nodeMetas.push(parseNodeMeta(ps, pe));
          } else if (fn === 5) {
            const ti = readTensorNameAndDtype(ps, pe);
            if (ti.name) initDtypes.set(ti.name, ti.dtype);
          } else if (fn === 11 && primaryInput === null) {
            const vi = readValueInfoNameAndDtype(ps, pe);
            if (vi.name && vi.dtype === DTYPE_FLOAT && !vi.name.toLowerCase().includes('denoise')) {
              primaryInput = vi.name;
            }
          } else if (fn === 12 && primaryOutput === null) {
            const vi = readValueInfoNameAndDtype(ps, pe);
            if (vi.name && vi.dtype === DTYPE_FLOAT) {
              primaryOutput = vi.name;
            }
          }
          sp = pe;
        } else break;
      }
      const inName = primaryInput || 'x';
      const outName = primaryOutput || 'y';
      const fp16InName = '__fp16_in_' + inName;
      const fp16OutName = '__fp16_out_' + outName;

      const staticValues = new Set(initDtypes.keys());
      const valueDtype = new Map(initDtypes);
      valueDtype.set(inName, DTYPE_FLOAT);
      const nodeIsStatic = new Uint8Array(nodeMetas.length);

      for (let i = 0; i < nodeMetas.length; i++) {
        const meta = nodeMetas[i];
        const isStatic = meta.opType === 'Constant' ||
          meta.opType === 'Shape' ||
          meta.inputs.every((inp) => !inp || staticValues.has(inp));
        nodeIsStatic[i] = isStatic ? 1 : 0;
        let outDt = 0;
        if (meta.opType === 'Constant') outDt = meta.constTensorDtype || 0;
        else if (meta.opType === 'ConstantOfShape') outDt = meta.constTensorDtype !== null ? meta.constTensorDtype : DTYPE_FLOAT;
        else if (meta.opType === 'Cast') outDt = meta.castTo || 0;
        else if (meta.opType === 'Shape' || meta.opType === 'Range' || meta.opType === 'Size' || meta.opType === 'NonZero' || meta.opType === 'ArgMax' || meta.opType === 'ArgMin') outDt = DTYPE_INT64;
        else if (meta.opType === 'Equal' || meta.opType === 'Less' || meta.opType === 'Greater' || meta.opType === 'LessOrEqual' || meta.opType === 'GreaterOrEqual' || meta.opType === 'Not' || meta.opType === 'And' || meta.opType === 'Or' || meta.opType === 'Xor') outDt = DTYPE_BOOL;
        else if (meta.opType === 'Where') outDt = meta.inputs.length > 1 ? (valueDtype.get(meta.inputs[1]) || 0) : 0;
        else outDt = meta.inputs.length > 0 ? (valueDtype.get(meta.inputs[0]) || 0) : 0;
        for (let k = 0; k < meta.outputs.length; k++) {
          const o = meta.outputs[k];
          if (o) {
            valueDtype.set(o, outDt);
            if (isStatic) staticValues.add(o);
          }
        }
      }

      const staticUsedValues = new Set();
      const staticUsedFloatInits = new Set();
      const dynamicUsedFloatInits = new Set();
      const boundaryCandidateFloats = new Set();
      for (let i = 0; i < nodeMetas.length; i++) {
        const meta = nodeMetas[i];
        if (nodeIsStatic[i]) {
          for (let k = 0; k < meta.inputs.length; k++) {
            const inp = meta.inputs[k];
            if (inp) {
              staticUsedValues.add(inp);
              if (initDtypes.get(inp) === DTYPE_FLOAT) staticUsedFloatInits.add(inp);
            }
          }
        } else {
          for (let k = 0; k < meta.inputs.length; k++) {
            const inp = meta.inputs[k];
            if (!inp) continue;
            if (initDtypes.get(inp) === DTYPE_FLOAT) {
              dynamicUsedFloatInits.add(inp);
            } else if (staticValues.has(inp) && valueDtype.get(inp) === DTYPE_FLOAT) {
              boundaryCandidateFloats.add(inp);
            }
          }
        }
      }

      const directFp16ConstIndices = new Set();
      const directFp16ConstOutputs = new Set();
      for (let i = 0; i < nodeMetas.length; i++) {
        const meta = nodeMetas[i];
        if (meta.opType === 'Constant' && meta.constTensorDtype === DTYPE_FLOAT && meta.outputs.length === 1) {
          const out0 = meta.outputs[0];
          if (boundaryCandidateFloats.has(out0) && !staticUsedValues.has(out0)) {
            directFp16ConstIndices.add(i);
            directFp16ConstOutputs.add(out0);
          }
        }
      }

      const sharedStaticFloatInits = new Set();
      for (const initName of staticUsedFloatInits) {
        if (dynamicUsedFloatInits.has(initName)) sharedStaticFloatInits.add(initName);
      }

      const boundaryStaticFloats = new Set();
      for (const v of boundaryCandidateFloats) {
        if (!directFp16ConstOutputs.has(v)) boundaryStaticFloats.add(v);
      }
      for (const v of sharedStaticFloatInits) boundaryStaticFloats.add(v);

      const w = createProtoWriter(Math.max(1024, Math.floor(((ge - gs) * 3) / 5)));
      let emittedInCast = false;
      let emittedOutCast = false;
      let boundaryCastSeq = 0;
      const emitInCast = () => {
        if (!emittedInCast) {
          emittedInCast = true;
          w.writeLenDelimField(1, buildCastNode(inName, fp16InName, DTYPE_FLOAT16, '__fp16_cast_in'));
          for (const initName of sharedStaticFloatInits) {
            w.writeLenDelimField(1, buildCastNode(initName, '__fp16_static_' + initName, DTYPE_FLOAT16, '__fp16_cast_init_' + (boundaryCastSeq++)));
          }
        }
      };
      const emitOutCast = () => {
        if (!emittedOutCast) {
          emittedOutCast = true;
          w.writeLenDelimField(1, buildCastNode(fp16OutName, outName, DTYPE_FLOAT, '__fp16_cast_out'));
        }
      };

      let nodeIdx = 0;
      let gp = gs;
      while (gp < ge) {
        const fs = gp;
        const t = readProtobufVarint(u8, gp, ge); if (!t) break;
        gp = t.pos;
        const fn = Math.floor(t.val / 8);
        const wt = t.val & 7;
        if (wt === 0) {
          const v = readProtobufVarint(u8, gp, ge); if (!v) break;
          w.writeSlice(u8, fs, v.pos);
          gp = v.pos;
        } else if (wt === 1) {
          const ne = Math.min(ge, gp + 8);
          w.writeSlice(u8, fs, ne);
          gp = ne;
        } else if (wt === 5) {
          const ne = Math.min(ge, gp + 4);
          w.writeSlice(u8, fs, ne);
          gp = ne;
        } else if (wt === 2) {
          const l = readProtobufVarint(u8, gp, ge); if (!l) break;
          const ps = l.pos; const pe = Math.min(ge, ps + l.val);
          if (fn === 1) {
            emitInCast();
            const curIdx = nodeIdx++;
            const keepFp32Static = curIdx < nodeIsStatic.length &&
              nodeIsStatic[curIdx] === 1 &&
              !directFp16ConstIndices.has(curIdx);
            if (keepFp32Static) {
              w.writeSlice(u8, fs, pe);
              const meta = nodeMetas[curIdx];
              for (let k = 0; k < meta.outputs.length; k++) {
                const o = meta.outputs[k];
                if (boundaryStaticFloats.has(o)) {
                  w.writeLenDelimField(1, buildCastNode(o, '__fp16_static_' + o, DTYPE_FLOAT16, '__fp16_cast_static_' + (boundaryCastSeq++)));
                }
              }
            } else {
              const conv = convertNodeProto(ps, pe, inName, fp16InName, outName, fp16OutName, boundaryStaticFloats);
              if (conv) w.writeLenDelimField(1, conv);
              else w.writeSlice(u8, fs, pe);
            }
          } else if (fn === 5) {
            if (emittedInCast && !emittedOutCast) emitOutCast();
            const ti = readTensorNameAndDtype(ps, pe);
            if (ti.dtype === DTYPE_FLOAT && ti.name && staticUsedFloatInits.has(ti.name)) {
              w.writeSlice(u8, fs, pe);
            } else {
              const conv = convertTensorProto(ps, pe);
              if (conv) w.writeLenDelimField(5, conv);
              else w.writeSlice(u8, fs, pe);
            }
          } else if (fn === 13) {
            // Drop graph.value_info annotations so ORT infers FP16 shapes cleanly.
          } else {
            if (emittedInCast && !emittedOutCast) emitOutCast();
            w.writeSlice(u8, fs, pe);
          }
          gp = pe;
        } else {
          w.writeSlice(u8, fs, ge);
          break;
        }
      }
      if (emittedInCast && !emittedOutCast) emitOutCast();
      return w.toUint8Array();
    };

    const out = createProtoWriter(Math.max(1024, Math.floor((total * 3) / 5)));
    let pos = 0;
    while (pos < total) {
      const fs = pos;
      const t = readProtobufVarint(u8, pos, total); if (!t) break;
      pos = t.pos;
      const fn = Math.floor(t.val / 8);
      const wt = t.val & 7;
      if (wt === 0) {
        const v = readProtobufVarint(u8, pos, total); if (!v) break;
        out.writeSlice(u8, fs, v.pos);
        pos = v.pos;
      } else if (wt === 1) {
        const ne = Math.min(total, pos + 8);
        out.writeSlice(u8, fs, ne);
        pos = ne;
      } else if (wt === 5) {
        const ne = Math.min(total, pos + 4);
        out.writeSlice(u8, fs, ne);
        pos = ne;
      } else if (wt === 2) {
        const l = readProtobufVarint(u8, pos, total); if (!l) break;
        const ps = l.pos; const pe = Math.min(total, ps + l.val);
        if (fn === 7) {
          out.writeLenDelimField(7, convertGraph(ps, pe));
        } else {
          out.writeSlice(u8, fs, pe);
        }
        pos = pe;
      } else {
        out.writeSlice(u8, fs, total);
        break;
      }
    }
    return out.toUint8Array();
  }

  function readProtobufVarint(u8, pos, end) {
    let result = 0;
    let shift = 0;
    while (pos < end && shift < 53) {
      const b = u8[pos++];
      result += (b & 0x7f) * Math.pow(2, shift);
      if ((b & 0x80) === 0) return { val: result, pos };
      shift += 7;
    }
    return null;
  }

  function decodeUtf8Slice(u8, start, end) {
    if (typeof TextDecoder === 'function') {
      return new TextDecoder().decode(u8.subarray(start, end));
    }
    let s = '';
    for (let i = start; i < end; i++) s += String.fromCharCode(u8[i]);
    return s;
  }

  function readOnnxPrimaryInputSymbolicDims(bytes, primaryInputFallback) {
    const fallbackName = primaryInputFallback || 'x';
    try {
      const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
      const total = u8.length;
      const parseDimParam = (s, e) => {
        let p = s;
        let param = null;
        while (p < e) {
          const t = readProtobufVarint(u8, p, e);
          if (!t) break;
          p = t.pos;
          const fn = Math.floor(t.val / 8);
          const wt = t.val & 7;
          if (wt === 0) { const v = readProtobufVarint(u8, p, e); if (!v) break; p = v.pos; }
          else if (wt === 1) p += 8;
          else if (wt === 5) p += 4;
          else if (wt === 2) {
            const l = readProtobufVarint(u8, p, e); if (!l) break;
            const ns = l.pos; const ne = Math.min(e, ns + l.val);
            if (fn === 2) param = decodeUtf8Slice(u8, ns, ne) || null;
            p = ne;
          } else break;
        }
        return param;
      };
      const parseShape = (s, e, out) => {
        let p = s;
        while (p < e) {
          const t = readProtobufVarint(u8, p, e);
          if (!t) break;
          p = t.pos;
          const fn = Math.floor(t.val / 8);
          const wt = t.val & 7;
          if (wt === 0) { const v = readProtobufVarint(u8, p, e); if (!v) break; p = v.pos; }
          else if (wt === 1) p += 8;
          else if (wt === 5) p += 4;
          else if (wt === 2) {
            const l = readProtobufVarint(u8, p, e); if (!l) break;
            const ns = l.pos; const ne = Math.min(e, ns + l.val);
            if (fn === 1) out.push(parseDimParam(ns, ne));
            p = ne;
          } else break;
        }
      };
      const parseTensor = (s, e, out) => {
        let p = s;
        while (p < e) {
          const t = readProtobufVarint(u8, p, e);
          if (!t) break;
          p = t.pos;
          const fn = Math.floor(t.val / 8);
          const wt = t.val & 7;
          if (wt === 0) { const v = readProtobufVarint(u8, p, e); if (!v) break; p = v.pos; }
          else if (wt === 1) p += 8;
          else if (wt === 5) p += 4;
          else if (wt === 2) {
            const l = readProtobufVarint(u8, p, e); if (!l) break;
            const ns = l.pos; const ne = Math.min(e, ns + l.val);
            if (fn === 2) parseShape(ns, ne, out);
            p = ne;
          } else break;
        }
      };
      const parseType = (s, e, out) => {
        let p = s;
        while (p < e) {
          const t = readProtobufVarint(u8, p, e);
          if (!t) break;
          p = t.pos;
          const fn = Math.floor(t.val / 8);
          const wt = t.val & 7;
          if (wt === 0) { const v = readProtobufVarint(u8, p, e); if (!v) break; p = v.pos; }
          else if (wt === 1) p += 8;
          else if (wt === 5) p += 4;
          else if (wt === 2) {
            const l = readProtobufVarint(u8, p, e); if (!l) break;
            const ns = l.pos; const ne = Math.min(e, ns + l.val);
            if (fn === 1) parseTensor(ns, ne, out);
            p = ne;
          } else break;
        }
      };
      const parseValueInfo = (s, e) => {
        let p = s;
        let name = null;
        const dims = [];
        while (p < e) {
          const t = readProtobufVarint(u8, p, e);
          if (!t) break;
          p = t.pos;
          const fn = Math.floor(t.val / 8);
          const wt = t.val & 7;
          if (wt === 0) { const v = readProtobufVarint(u8, p, e); if (!v) break; p = v.pos; }
          else if (wt === 1) p += 8;
          else if (wt === 5) p += 4;
          else if (wt === 2) {
            const l = readProtobufVarint(u8, p, e); if (!l) break;
            const ns = l.pos; const ne = Math.min(e, ns + l.val);
            if (fn === 1) name = decodeUtf8Slice(u8, ns, ne);
            else if (fn === 2) parseType(ns, ne, dims);
            p = ne;
          } else break;
        }
        if (dims.length !== 4) return null;
        return { inputName: name, batchDim: dims[0], heightDim: dims[2], widthDim: dims[3] };
      };
      let pos = 0;
      while (pos < total) {
        const t = readProtobufVarint(u8, pos, total);
        if (!t) break;
        pos = t.pos;
        const fn = Math.floor(t.val / 8);
        const wt = t.val & 7;
        if (wt === 0) { const v = readProtobufVarint(u8, pos, total); if (!v) break; pos = v.pos; }
        else if (wt === 1) pos += 8;
        else if (wt === 5) pos += 4;
        else if (wt === 2) {
          const l = readProtobufVarint(u8, pos, total); if (!l) break;
          const gs = l.pos; const ge = Math.min(total, gs + l.val);
          if (fn === 7) {
            let gp = gs;
            let first = null;
            while (gp < ge) {
              const gt = readProtobufVarint(u8, gp, ge);
              if (!gt) break;
              gp = gt.pos;
              const gfn = Math.floor(gt.val / 8);
              const gwt = gt.val & 7;
              if (gwt === 0) { const v = readProtobufVarint(u8, gp, ge); if (!v) break; gp = v.pos; }
              else if (gwt === 1) gp += 8;
              else if (gwt === 5) gp += 4;
              else if (gwt === 2) {
                const gl = readProtobufVarint(u8, gp, ge); if (!gl) break;
                const vs = gl.pos; const ve = Math.min(ge, vs + gl.val);
                if (gfn === 11 && gl.val > 0 && gl.val <= 4096) {
                  const parsed = parseValueInfo(vs, ve);
                  if (parsed) {
                    const nm = parsed.inputName || '';
                    if (nm === fallbackName || !nm.toLowerCase().includes('denoise')) return parsed;
                    if (!first) first = parsed;
                  }
                }
                gp = ve;
              } else break;
            }
            return first || { inputName: null, batchDim: null, heightDim: null, widthDim: null };
          }
          pos = ge;
        } else break;
      }
    } catch (_) {}
    return { inputName: null, batchDim: null, heightDim: null, widthDim: null };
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
      for (let x = 0, s3 = srcBase, d3 = 0; x < yW; x++, s3 += 3, d3 += 3) {
        const vr = stripPixels[s3];
        const vg = stripPixels[s3 + 1];
        const vb = stripPixels[s3 + 2];
        rawRow[d3] = vr <= 0 ? 0 : (vr >= 1 ? 255 : (vr * 255 + 0.5) | 0);
        rawRow[d3 + 1] = vg <= 0 ? 0 : (vg >= 1 ? 255 : (vg * 255 + 0.5) | 0);
        rawRow[d3 + 2] = vb <= 0 ? 0 : (vb >= 1 ? 255 : (vb * 255 + 0.5) | 0);
      }
    } else if (scale === 1) {
      const aRowBase = dstY * inW * 4;
      for (let x = 0, s3 = srcBase, p4 = 0; x < yW; x++, s3 += 3, p4 += 4) {
        const vr = stripPixels[s3];
        const vg = stripPixels[s3 + 1];
        const vb = stripPixels[s3 + 2];
        rawRow[p4] = vr <= 0 ? 0 : (vr >= 1 ? 255 : (vr * 255 + 0.5) | 0);
        rawRow[p4 + 1] = vg <= 0 ? 0 : (vg >= 1 ? 255 : (vg * 255 + 0.5) | 0);
        rawRow[p4 + 2] = vb <= 0 ? 0 : (vb >= 1 ? 255 : (vb * 255 + 0.5) | 0);
        rawRow[p4 + 3] = origData[aRowBase + p4 + 3];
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
      for (let x = 0, s3 = srcBase, p4 = 0; x < yW; x++, s3 += 3, p4 += 4) {
        const vr = stripPixels[s3];
        const vg = stripPixels[s3 + 1];
        const vb = stripPixels[s3 + 2];
        rawRow[p4] = vr <= 0 ? 0 : (vr >= 1 ? 255 : (vr * 255 + 0.5) | 0);
        rawRow[p4 + 1] = vg <= 0 ? 0 : (vg >= 1 ? 255 : (vg * 255 + 0.5) | 0);
        rawRow[p4 + 2] = vb <= 0 ? 0 : (vb >= 1 ? 255 : (vb * 255 + 0.5) | 0);
        const ix0 = ax0[x];
        const ix1 = ax1[x];
        const f = afx[x];
        const a00 = origData[(row0 + ix0) * 4 + 3];
        const a10 = origData[(row0 + ix1) * 4 + 3];
        const a01 = origData[(row1 + ix0) * 4 + 3];
        const a11 = origData[(row1 + ix1) * 4 + 3];
        const top = a00 + (a10 - a00) * f;
        const bot = a01 + (a11 - a01) * f;
        rawRow[p4 + 3] = (top + (bot - top) * fy + 0.5) | 0;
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
    rootScope.ort.env.wasm.simd = true;
    const canThreads = Boolean(rootScope.crossOriginIsolated && typeof SharedArrayBuffer === 'function');
    const cores = (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) ? navigator.hardwareConcurrency : 4;
    rootScope.ort.env.wasm.numThreads = canThreads ? Math.max(1, cores) : 1;
    if (rootScope.ort.env.webgpu) {
      rootScope.ort.env.webgpu.powerPreference = 'high-performance';
    }
    ortLoaded = true;
    return rootScope.ort;
  }

  async function probeWebGpu() {
    if (webGpuProbeCache) return webGpuProbeCache;
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      webGpuProbeCache = { supported: false, fp16: false };
      return webGpuProbeCache;
    }
    try {
      let adapter = null;
      try {
        adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      } catch (_) {
        adapter = await navigator.gpu.requestAdapter();
      }
      const supported = Boolean(adapter);
      const fp16 = Boolean(adapter && adapter.features && typeof adapter.features.has === 'function' && adapter.features.has('shader-f16'));
      webGpuProbeCache = { supported, fp16 };
      return webGpuProbeCache;
    } catch (_) {
      webGpuProbeCache = { supported: false, fp16: false };
      return webGpuProbeCache;
    }
  }

  async function loadModelBytes(entry, onProgress, checkCancel) {
    if (cachedModelKey === entry.key && cachedModelBytes && cachedModelBytes.byteLength > 0) {
      return { bytes: cachedModelBytes, symDims: cachedModelSymDims, fromCache: true };
    }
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
            cachedModelKey = entry.key;
            cachedModelBytes = cachedBytes;
            cachedModelSymDims = readOnnxPrimaryInputSymbolicDims(cachedBytes, 'x');
            return { bytes: cachedBytes, symDims: cachedModelSymDims, fromCache: true };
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
    cachedModelKey = entry.key;
    cachedModelBytes = bytes;
    cachedModelSymDims = readOnnxPrimaryInputSymbolicDims(bytes, 'x');
    return { bytes, symDims: cachedModelSymDims, fromCache: false };
  }

  function buildFreeDimOverrides(symDims, fixedBatch, fixedTile) {
    if (!symDims) return null;
    const overrides = {};
    let count = 0;
    if (fixedBatch > 0 && symDims.batchDim) {
      overrides[symDims.batchDim] = fixedBatch;
      count++;
    }
    if (fixedTile > 0 && symDims.heightDim && symDims.widthDim) {
      overrides[symDims.heightDim] = fixedTile;
      overrides[symDims.widthDim] = fixedTile;
      count += 2;
    }
    return count > 0 ? overrides : null;
  }

  async function ensureSession(entry, preferredBackend, fixedBatch, fixedTile, postStage, checkCancel, postFallback) {
    const reqBatch = fixedBatch || 1;
    const reqTile = fixedTile || 0;
    const wantKey = `${entry.key}|${preferredBackend || 'auto'}|t=${reqTile}|b=${reqBatch}`;
    if (
      activeSession &&
      activeSessionKey === wantKey &&
      (!preferredBackend || activeSessionBackend === preferredBackend)
    ) {
      return {
        net: activeSession,
        backend: activeSessionBackend,
        precision: activeSessionPrecision || 'fp32',
        fixedBatch: activeSessionFixedBatch,
        fixedTile: activeSessionFixedTile,
        fromCache: true,
        modelMs: 0,
        fp16ConvertMs: 0,
        initMs: 0
      };
    }
    if (activeSession) {
      try { await activeSession.release(); } catch (_) {}
      activeSession = null;
      activeSessionKey = null;
      activeSessionBackend = null;
      activeSessionPrecision = null;
      activeSessionFixedBatch = null;
      activeSessionFixedTile = null;
    }

    const ort = ensureOrtLoaded();
    const modelStart = performance.now();
    if (postStage) postStage('model_download', `モデルを確認中 (${entry.arch} / ${entry.style})...`, 0.04);
    const { bytes, symDims, fromCache } = await loadModelBytes(
      entry,
      (loaded, total) => {
        if (!postStage) return;
        const mb = (loaded / (1024 * 1024)).toFixed(1);
        const totalMb = ((total || entry.size) / (1024 * 1024)).toFixed(1);
        const frac = total > 0 ? Math.min(1, loaded / total) : 0.5;
        postStage('model_download', `初回モデルを取得中 (${mb} / ${totalMb} MB)...`, 0.04 + frac * 0.18);
      },
      checkCancel
    );
    const modelMs = Math.round(performance.now() - modelStart);
    if (checkCancel) checkCancel();

    const freeDimensionOverrides = buildFreeDimOverrides(symDims, reqBatch, reqTile);
    const hasBatchOverride = Boolean(freeDimensionOverrides && symDims && symDims.batchDim);
    const hasTileOverride = Boolean(freeDimensionOverrides && symDims && symDims.heightDim && symDims.widthDim);
    const preferredLayout = entry.arch === 'swin_unet' ? 'NCHW' : 'NHWC';
    let fp16ConvertMs = 0;

    const gpuProbe = preferredBackend !== 'wasm' ? await probeWebGpu() : { supported: false, fp16: false };
    if (gpuProbe.supported) {
      if (gpuProbe.fp16) {
        let fp16Stage = 'fp16_convert';
        try {
          if (cachedFp16Key !== entry.key || !cachedFp16Bytes) {
            if (postStage) postStage('model_init', 'FP16 高速化モデルを準備中...', 0.22);
            const convStart = performance.now();
            cachedFp16Bytes = convertOnnxToFp16(bytes);
            fp16ConvertMs = Math.round(performance.now() - convStart);
            cachedFp16Key = entry.key;
          }
          if (checkCancel) checkCancel();
          fp16Stage = 'session_init';
          if (postStage) postStage('model_init', 'WebGPU (FP16) で Waifu2x モデルを初期化中...', 0.24);
          const initStart = performance.now();
          const fp16Cfg = {
            executionProviders: [{ name: 'webgpu', preferredLayout }],
            graphOptimizationLevel: 'all',
            ...(freeDimensionOverrides ? { freeDimensionOverrides } : {})
          };
          activeSession = await ort.InferenceSession.create(cachedFp16Bytes, fp16Cfg);
          const initMs = Math.round(performance.now() - initStart);
          activeSessionKey = wantKey;
          activeSessionBackend = 'webgpu';
          activeSessionPrecision = 'fp16';
          activeSessionFixedBatch = hasBatchOverride ? reqBatch : null;
          activeSessionFixedTile = hasTileOverride ? reqTile : null;
          return {
            net: activeSession,
            backend: 'webgpu',
            precision: 'fp16',
            fixedBatch: activeSessionFixedBatch,
            fixedTile: activeSessionFixedTile,
            fromCache,
            modelMs,
            fp16ConvertMs,
            initMs
          };
        } catch (err) {
          activeSession = null;
          if (postFallback) postFallback('webgpu_fp16', reqTile, reqBatch, fp16Stage, err);
        }
      }

      const gpuConfigs = [
        {
          executionProviders: [{ name: 'webgpu', preferredLayout }],
          graphOptimizationLevel: 'all',
          ...(freeDimensionOverrides ? { freeDimensionOverrides } : {})
        },
        {
          executionProviders: ['webgpu'],
          graphOptimizationLevel: 'all',
          ...(freeDimensionOverrides ? { freeDimensionOverrides } : {})
        }
      ];
      for (let gi = 0; gi < gpuConfigs.length; gi++) {
        const cfg = gpuConfigs[gi];
        try {
          if (postStage) postStage('model_init', 'WebGPU で Waifu2x モデルを初期化中...', 0.24);
          const initStart = performance.now();
          activeSession = await ort.InferenceSession.create(bytes, cfg);
          const initMs = Math.round(performance.now() - initStart);
          activeSessionKey = wantKey;
          activeSessionBackend = 'webgpu';
          activeSessionPrecision = 'fp32';
          activeSessionFixedBatch = hasBatchOverride ? reqBatch : null;
          activeSessionFixedTile = hasTileOverride ? reqTile : null;
          return {
            net: activeSession,
            backend: 'webgpu',
            precision: 'fp32',
            fixedBatch: activeSessionFixedBatch,
            fixedTile: activeSessionFixedTile,
            fromCache,
            modelMs,
            fp16ConvertMs: 0,
            initMs
          };
        } catch (err) {
          activeSession = null;
          if (postFallback) postFallback(gi === 0 ? 'webgpu_fp32' : 'webgpu_compat', reqTile, reqBatch, 'session_init', err);
        }
      }
    }

    if (checkCancel) checkCancel();
    if (postStage) postStage('model_init', 'CPU (WASM) で Waifu2x モデルを初期化中...', 0.24);
    const initStart = performance.now();
    const wasmOpts = {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
      ...(freeDimensionOverrides ? { freeDimensionOverrides } : {})
    };
    activeSession = await ort.InferenceSession.create(bytes, wasmOpts);
    const initMs = Math.round(performance.now() - initStart);
    activeSessionKey = wantKey;
    activeSessionBackend = 'wasm';
    activeSessionPrecision = 'fp32';
    activeSessionFixedBatch = hasBatchOverride ? reqBatch : null;
    activeSessionFixedTile = hasTileOverride ? reqTile : null;
    return {
      net: activeSession,
      backend: 'wasm',
      precision: 'fp32',
      fixedBatch: activeSessionFixedBatch,
      fixedTile: activeSessionFixedTile,
      fromCache,
      modelMs,
      fp16ConvertMs: 0,
      initMs
    };
  }

  function checkCancelled(jobId) {
    if (cancelledIds.has(jobId)) {
      const err = new Error('処理がキャンセルされました');
      err.cancelled = true;
      throw err;
    }
  }

  function packTileIntoBuffer(tensorBuf, batchOffset, srcRgb, w, h, inTop, inLeft, padTop, padLeft, tileSize, tilePlane) {
    const rBase = batchOffset;
    const gBase = batchOffset + tilePlane;
    const bBase = batchOffset + 2 * tilePlane;
    const xStart = inLeft - padLeft;
    const interiorX = (xStart >= 0) && (xStart + tileSize <= w);
    const lut = BYTE_TO_FLOAT;
    for (let ty = 0; ty < tileSize; ty++) {
      let sy = inTop + ty - padTop;
      if (sy < 0) sy = 0;
      else if (sy >= h) sy = h - 1;
      const srcRow = sy * w;
      const dstRow = ty * tileSize;
      if (interiorX) {
        let pIdx = (srcRow + xStart) * 4;
        for (let tx = 0, tIdx = dstRow; tx < tileSize; tx++, tIdx++, pIdx += 4) {
          tensorBuf[rBase + tIdx] = lut[srcRgb[pIdx]];
          tensorBuf[gBase + tIdx] = lut[srcRgb[pIdx + 1]];
          tensorBuf[bBase + tIdx] = lut[srcRgb[pIdx + 2]];
        }
      } else {
        for (let tx = 0; tx < tileSize; tx++) {
          let sx = xStart + tx;
          if (sx < 0) sx = 0;
          else if (sx >= w) sx = w - 1;
          const pIdx = (srcRow + sx) * 4;
          const tIdx = dstRow + tx;
          tensorBuf[rBase + tIdx] = lut[srcRgb[pIdx]];
          tensorBuf[gBase + tIdx] = lut[srcRgb[pIdx + 1]];
          tensorBuf[bBase + tIdx] = lut[srcRgb[pIdx + 2]];
        }
      }
    }
  }

  function runHelperPortTile(port, payload, transferList) {
    return new Promise((resolve, reject) => {
      const onMsg = (ev) => {
        const d = ev && ev.data ? ev.data : {};
        if (d.reqId !== payload.reqId) return;
        port.removeEventListener('message', onMsg);
        if (d.type === 'helper_tile_done') resolve(d);
        else reject(new Error(d.error || 'Helper worker failed'));
      };
      port.addEventListener('message', onMsg);
      port.start();
      port.postMessage(payload, transferList || []);
    });
  }

  async function initHelperWorkersForWasm(entry, tileSize) {
    if (!helperPorts.length) return [];
    const active = [];
    await Promise.all(helperPorts.map(async (port, idx) => {
      const reqId = `init-${Date.now()}-${idx}`;
      try {
        await runHelperPortTile(port, {
          type: 'helper_init',
          reqId,
          entryKey: entry.key,
          options: { arch: entry.arch, style: entry.style, scale: entry.scale, noise: entry.noise },
          tileSize
        });
        active.push(port);
      } catch (_) {}
    }));
    return active;
  }

  async function runTilesToPng(net, entry, backend, fixedBatch, tileSize, maxBatch, srcRgb, origData, hasAlpha, w, h, postStage, guard) {
    const ort = rootScope.ort;
    const inputName = (net.inputNames && net.inputNames[0]) || 'x';
    const outputName = (net.outputNames && net.outputNames[0]) || 'y';
    const cfg = createSeamConfig(w, h, entry.scale, entry.offset, tileSize, entry.blendSize);
    const blendFilter = createBlendFilter(cfg.outTileSize, entry.blendSize);

    const stripH = cfg.outTileSize;
    const overlapH = Math.max(0, cfg.outTileSize - cfg.outputTileStep);
    const stripPixels = new Float32Array(stripH * cfg.yW * 3);
    const stripWeights = blendFilter ? new Float32Array(stripH * cfg.yW) : null;
    const tilePlane = tileSize * tileSize;
    const tileFloats = tilePlane * 3;
    const runBatchMax = fixedBatch || maxBatch || 1;
    const tensorBuf = new Float32Array(tileFloats * runBatchMax);

    const bpp = hasAlpha ? 4 : 3;
    const stride = 1 + cfg.yW * bpp;
    const rawRow = new Uint8Array(cfg.yW * bpp);
    const alphaX = (hasAlpha && entry.scale > 1) ? buildAlphaBilinearX(w, cfg.yW, entry.scale) : null;
    const pngEncoder = createStreamingPngEncoder(cfg.yW, cfg.yH, hasAlpha);

    const tileCoords = [];
    for (let hi = 0; hi < cfg.hBlocks; hi++) {
      if (hi * cfg.outputTileStep >= cfg.yH) break;
      for (let wi = 0; wi < cfg.wBlocks; wi++) {
        if (wi * cfg.outputTileStep >= cfg.yW) break;
        tileCoords.push({ hi, wi });
      }
    }
    const totalTiles = tileCoords.length;
    const lastValidHi = totalTiles > 0 ? tileCoords[totalTiles - 1].hi : 0;

    // For CPU (WASM) when COOP/COEP threads aren't active, distribute tiles across helper workers.
    let activeHelpers = [];
    if (backend === 'wasm' && helperPorts.length > 0 && totalTiles >= 4 && runBatchMax === 1) {
      postStage('model_init', `CPU並列 (${helperPorts.length + 1}ワーカー) を準備中...`, 0.25);
      activeHelpers = await initHelperWorkersForWasm(entry, tileSize);
    }

    const backendLabel = backend === 'webgpu'
      ? (activeSessionPrecision === 'fp16' ? 'WebGPU (FP16)' : 'WebGPU')
      : (activeHelpers.length > 0 ? `CPU (WASM ×${activeHelpers.length + 1})` : 'CPU (WASM)');
    const MAX_CHUNK_BYTES = 1024 * 1024;
    const rowsPerWrite = Math.max(1, Math.floor(MAX_CHUNK_BYTES / stride));

    let pngWriteChain = Promise.resolve();
    let pendingPngWrites = 0;
    const enqueuePngChunk = async (chunk) => {
      pendingPngWrites += 1;
      const p = pngWriteChain.then(() => pngEncoder.write(chunk)).finally(() => {
        pendingPngWrites -= 1;
      });
      pngWriteChain = p;
      if (pendingPngWrites >= 4) {
        await p;
      }
    };

    let currentStripHi = 0;
    const flushStrip = async (hi) => {
      const outTop = hi * cfg.outputTileStep;
      if (outTop >= cfg.yH) return;
      const isLastBlock = (hi === lastValidHi) || ((hi + 1) * cfg.outputTileStep >= cfg.yH);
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
        await enqueuePngChunk(chunk);
        written += batch;
      }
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
    };

    const blendSingleTile = async (hi, wi, outData, bOff, oh, ow) => {
      while (currentStripHi < hi) {
        await flushStrip(currentStripHi);
        currentStripHi += 1;
      }
      const outTop = hi * cfg.outputTileStep;
      const outLeft = wi * cfg.outputTileStep;
      const outPlane = oh * ow;
      const gOff = bOff + outPlane;
      const blOff = bOff + 2 * outPlane;
      const yMax = Math.min(oh, stripH, cfg.yH - outTop);
      const xMax = Math.min(ow, cfg.yW - outLeft);
      if (blendFilter && stripWeights) {
        const outTileW = cfg.outTileSize;
        for (let oy = 0; oy < yMax; oy++) {
          const dstRow = oy * cfg.yW + outLeft;
          const srcRow = oy * ow;
          const fRow = oy * outTileW;
          for (let ox = 0; ox < xMax; ox++) {
            const dstIdx = dstRow + ox;
            const dst3 = dstIdx * 3;
            const sIdx = srcRow + ox;
            let r = outData[bOff + sIdx];
            let g = outData[gOff + sIdx];
            let b = outData[blOff + sIdx];
            if (r < 0) r = 0; else if (r > 1) r = 1;
            if (g < 0) g = 0; else if (g > 1) g = 1;
            if (b < 0) b = 0; else if (b > 1) b = 1;

            const fw = blendFilter[fRow + ox];
            const oldW = stripWeights[dstIdx];
            if (oldW === 0) {
              stripPixels[dst3] = r;
              stripPixels[dst3 + 1] = g;
              stripPixels[dst3 + 2] = b;
              stripWeights[dstIdx] = fw;
            } else {
              const nextW = oldW + fw;
              const prevRatio = oldW / nextW;
              const curRatio = 1.0 - prevRatio;
              stripPixels[dst3] = stripPixels[dst3] * prevRatio + r * curRatio;
              stripPixels[dst3 + 1] = stripPixels[dst3 + 1] * prevRatio + g * curRatio;
              stripPixels[dst3 + 2] = stripPixels[dst3 + 2] * prevRatio + b * curRatio;
              stripWeights[dstIdx] = nextW;
            }
          }
        }
      } else {
        for (let oy = 0; oy < yMax; oy++) {
          const dstRow = oy * cfg.yW + outLeft;
          const srcRow = oy * ow;
          for (let ox = 0; ox < xMax; ox++) {
            const dst3 = (dstRow + ox) * 3;
            const sIdx = srcRow + ox;
            let r = outData[bOff + sIdx];
            let g = outData[gOff + sIdx];
            let b = outData[blOff + sIdx];
            if (r < 0) r = 0; else if (r > 1) r = 1;
            if (g < 0) g = 0; else if (g > 1) g = 1;
            if (b < 0) b = 0; else if (b > 1) b = 1;
            stripPixels[dst3] = r;
            stripPixels[dst3 + 1] = g;
            stripPixels[dst3 + 2] = b;
          }
        }
      }
    };

    try {
      const inferStart = performance.now();
      let firstTileMs = 0;
      let runMsTotal = 0;
      let packMsTotal = 0;
      let readbackMsTotal = 0;
      let blendMsTotal = 0;
      if (activeHelpers.length > 0) {
        const waveSize = activeHelpers.length + 1;
        let idx = 0;
        let reqSeq = 0;
        while (idx < totalTiles) {
          guard();
          const count = Math.min(waveSize, totalTiles - idx);
          postStage(
            'infer',
            `${backendLabel} Waifu2x 処理中 (${idx + 1}/${totalTiles} タイル)...`,
            0.26 + (idx / totalTiles) * 0.68
          );
          // Dispatch count - 1 tiles to helper workers first, then run 1 tile locally in parallel.
          const packStart = performance.now();
          const helperPromises = [];
          for (let k = 1; k < count; k++) {
            const coord = tileCoords[idx + k];
            const helperBuf = new Float32Array(tileFloats);
            packTileIntoBuffer(
              helperBuf, 0, srcRgb, w, h,
              coord.hi * cfg.inputTileStep, coord.wi * cfg.inputTileStep,
              cfg.padTop, cfg.padLeft, tileSize, tilePlane
            );
            const port = activeHelpers[k - 1];
            const reqId = `t-${++reqSeq}`;
            helperPromises.push(
              runHelperPortTile(
                port,
                { type: 'helper_tile', reqId, tileSize, data: helperBuf },
                [helperBuf.buffer]
              )
            );
          }

          // Local tile 0
          const localCoord = tileCoords[idx];
          packTileIntoBuffer(
            tensorBuf, 0, srcRgb, w, h,
            localCoord.hi * cfg.inputTileStep, localCoord.wi * cfg.inputTileStep,
            cfg.padTop, cfg.padLeft, tileSize, tilePlane
          );
          packMsTotal += performance.now() - packStart;
          const inputTensor = new ort.Tensor('float32', tensorBuf, [1, 3, tileSize, tileSize]);
          let outputs = null;
          let localOut = null;
          let localOh = 0;
          let localOw = 0;
          try {
            const runStart = performance.now();
            outputs = await net.run({ [inputName]: inputTensor });
            const runDur = performance.now() - runStart;
            runMsTotal += runDur;
            if (idx === 0) firstTileMs = Math.round(runDur);
            const readStart = performance.now();
            const outTensor = outputs[outputName] || outputs[Object.keys(outputs)[0]];
            const dims = outTensor.dims;
            localOh = dims[dims.length - 2];
            localOw = dims[dims.length - 1];
            localOut = new Float32Array(outTensor.data);
            readbackMsTotal += performance.now() - readStart;
          } finally {
            if (outputs) {
              for (const key of Object.keys(outputs)) {
                try { if (outputs[key] && typeof outputs[key].dispose === 'function') outputs[key].dispose(); } catch (_) {}
              }
            }
            try { if (typeof inputTensor.dispose === 'function') inputTensor.dispose(); } catch (_) {}
          }

          const helperResults = await Promise.all(helperPromises);
          const blendStart = performance.now();
          await blendSingleTile(localCoord.hi, localCoord.wi, localOut, 0, localOh, localOw);
          for (let k = 1; k < count; k++) {
            const coord = tileCoords[idx + k];
            const hr = helperResults[k - 1];
            await blendSingleTile(coord.hi, coord.wi, hr.outData, 0, hr.oh, hr.ow);
          }
          blendMsTotal += performance.now() - blendStart;
          idx += count;
        }
      } else {
        const effBatch = Math.max(1, maxBatch || 1);
        let idx = 0;
        while (idx < totalTiles) {
          guard();
          const curCount = Math.min(effBatch, totalTiles - idx);
          const curRunBatch = fixedBatch || curCount;
          postStage(
            'infer',
            `${backendLabel} Waifu2x 処理中 (${idx + 1}/${totalTiles} タイル)...`,
            0.26 + (idx / totalTiles) * 0.68
          );
          const packStart = performance.now();
          for (let bi = 0; bi < curCount; bi++) {
            const coord = tileCoords[idx + bi];
            packTileIntoBuffer(
              tensorBuf, bi * tileFloats, srcRgb, w, h,
              coord.hi * cfg.inputTileStep, coord.wi * cfg.inputTileStep,
              cfg.padTop, cfg.padLeft, tileSize, tilePlane
            );
          }
          if (curRunBatch > curCount) {
            tensorBuf.fill(0, curCount * tileFloats, curRunBatch * tileFloats);
          }
          packMsTotal += performance.now() - packStart;
          const view = curRunBatch * tileFloats === tensorBuf.length
            ? tensorBuf
            : tensorBuf.subarray(0, curRunBatch * tileFloats);
          const inputTensor = new ort.Tensor('float32', view, [curRunBatch, 3, tileSize, tileSize]);
          let outputs = null;
          try {
            const runStart = performance.now();
            outputs = await net.run({ [inputName]: inputTensor });
            const runDur = performance.now() - runStart;
            runMsTotal += runDur;
            if (idx === 0) firstTileMs = Math.round(runDur);
            const readStart = performance.now();
            const outTensor = outputs[outputName] || outputs[Object.keys(outputs)[0]];
            const outData = outTensor.data;
            const dims = outTensor.dims;
            const oh = dims[dims.length - 2];
            const ow = dims[dims.length - 1];
            const outStride = oh * ow * 3;
            readbackMsTotal += performance.now() - readStart;
            const blendStart = performance.now();
            for (let bi = 0; bi < curCount; bi++) {
              const coord = tileCoords[idx + bi];
              await blendSingleTile(coord.hi, coord.wi, outData, bi * outStride, oh, ow);
            }
            blendMsTotal += performance.now() - blendStart;
          } finally {
            if (outputs) {
              for (const key of Object.keys(outputs)) {
                try { if (outputs[key] && typeof outputs[key].dispose === 'function') outputs[key].dispose(); } catch (_) {}
              }
            }
            try { if (typeof inputTensor.dispose === 'function') inputTensor.dispose(); } catch (_) {}
          }
          idx += curCount;
        }
      }

      if (totalTiles > 0) {
        const flushStart = performance.now();
        await flushStrip(currentStripHi);
        blendMsTotal += performance.now() - flushStart;
      }
      await pngWriteChain;
      const inferMs = Math.round(performance.now() - inferStart);
      guard();
      postStage('encode', 'PNG画像を生成中...', 0.96);
      const encodeStart = performance.now();
      const blob = await pngEncoder.finish();
      const encodeMs = Math.round(performance.now() - encodeStart);
      return {
        blob,
        outW: cfg.yW,
        outH: cfg.yH,
        tiles: totalTiles,
        inferMs,
        encodeMs,
        firstTileMs,
        runMs: Math.round(runMsTotal),
        packMs: Math.round(packMsTotal),
        readbackMs: Math.round(readbackMsTotal),
        blendMs: Math.round(blendMsTotal)
      };
    } catch (err) {
      try { await pngWriteChain; } catch (_) {}
      await pngEncoder.abort();
      throw err;
    }
  }

  function buildWebGpuPlans(entry, w, h) {
    if (entry.arch === 'swin_unet') {
      const optTile = chooseOptimalTileSize(entry, 'webgpu', w, h);
      const sizes = [optTile, 304, 208, 160, 112].filter((s) => s <= optTile);
      const seen = new Set();
      const out = [];
      for (const s of sizes) {
        if (!seen.has(s)) {
          seen.add(s);
          out.push({ tileSize: s, batch: 1 });
        }
      }
      return out;
    }
    const optTile = chooseOptimalTileSize(entry, 'webgpu', w, h);
    const optCfg = createSeamConfig(w, h, entry.scale, entry.offset, optTile, entry.blendSize);
    const totalTiles = Math.max(1, optCfg.hBlocks * optCfg.wBlocks);
    const maxBatch = optTile <= 256 ? 4 : 2;
    const optBatch = Math.max(1, Math.min(maxBatch, totalTiles));
    const raw = [
      { tileSize: optTile, batch: optBatch },
      { tileSize: optTile, batch: 1 },
      { tileSize: 192, batch: 1 },
      { tileSize: 128, batch: 1 }
    ];
    const seen = new Set();
    const out = [];
    for (const p of raw) {
      const k = `${p.tileSize}:${p.batch}`;
      if (!seen.has(k)) {
        seen.add(k);
        out.push(p);
      }
    }
    return out;
  }

  async function runUpscaleJob(msg) {
    const jobId = msg.id;
    const startedAt = performance.now();
    const entry = resolveModelEntry(msg.options);
    const guard = () => checkCancelled(jobId);
    const postStage = (phase, label, progress) => {
      rootScope.postMessage({ id: jobId, type: 'progress', phase, label, progress });
    };

    const postFallback = (fbBackend, tileSize, batch, stage, err) => {
      const errName = (err && typeof err.name === 'string') ? err.name : 'Error';
      rootScope.postMessage({
        id: jobId,
        type: 'fallback',
        backend: fbBackend,
        tileSize: tileSize || 0,
        batch: batch || 1,
        stage: stage || 'infer',
        errorName: errName
      });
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
    const decodeMs = Math.round(performance.now() - startedAt);

    const gpuProbe = msg.backend !== 'wasm' ? await probeWebGpu() : { supported: false, fp16: false };
    const wantGpu = gpuProbe.supported;
    let backend = wantGpu ? 'webgpu' : 'wasm';
    let logBackend = wantGpu ? (gpuProbe.fp16 ? 'webgpu_fp16' : 'webgpu_fp32') : 'wasm';
    let usedTileSize = 0;
    let usedBatch = 1;
    let usedSession = null;
    let result = null;
    let lastErr = null;

    if (wantGpu) {
      const plans = buildWebGpuPlans(entry, w, h);
      for (const plan of plans) {
        guard();
        try {
          const sess = await ensureSession(entry, 'webgpu', plan.batch, plan.tileSize, postStage, guard, postFallback);
          if (sess.backend !== 'webgpu') {
            backend = sess.backend;
            break;
          }
          result = await runTilesToPng(
            sess.net, entry, 'webgpu', sess.fixedBatch, plan.tileSize, plan.batch,
            srcRgb, origData, hasAlpha, w, h, postStage, guard
          );
          backend = 'webgpu';
          logBackend = sess.precision === 'fp16' ? 'webgpu_fp16' : 'webgpu_fp32';
          usedTileSize = plan.tileSize;
          usedBatch = plan.batch;
          usedSession = sess;
          break;
        } catch (err) {
          if (err && err.cancelled) throw err;
          postFallback(activeSessionPrecision === 'fp16' ? 'webgpu_fp16' : 'webgpu_fp32', plan.tileSize, plan.batch, 'infer', err);
          lastErr = err;
        }
      }
    }

    if (!result) {
      if (wantGpu && lastErr) {
        postStage('model_init', 'WebGPU推論に失敗したため CPU (WASM) へ切替中...', 0.25);
      }
      const wasmTile = chooseOptimalTileSize(entry, 'wasm', w, h);
      const fb = await ensureSession(entry, 'wasm', 1, wasmTile, postStage, guard, postFallback);
      backend = fb.backend;
      logBackend = 'wasm';
      usedTileSize = wasmTile;
      usedBatch = 1;
      usedSession = fb;
      result = await runTilesToPng(
        fb.net, entry, fb.backend, fb.fixedBatch, wasmTile, 1,
        srcRgb, origData, hasAlpha, w, h, postStage, guard
      );
    }

    const elapsedMs = Math.round(performance.now() - startedAt);
    const elapsed = elapsedMs / 1000;
    const totalTiles = result.tiles || 0;
    const inferMs = result.inferMs || 0;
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
      modelKey: entry.key,
      metrics: {
        arch: entry.arch,
        scale: entry.scale,
        backend: logBackend,
        w,
        h,
        alpha: hasAlpha,
        tile_size: usedTileSize,
        applied_tile: (usedSession && usedSession.fixedTile) || 0,
        tiles: totalTiles,
        batch: usedBatch,
        fp16_arith: logBackend === 'webgpu_fp16',
        cache_hit: Boolean(usedSession && usedSession.fromCache),
        decode_ms: decodeMs,
        model_ms: (usedSession && usedSession.modelMs) || 0,
        fp16_convert_ms: (usedSession && usedSession.fp16ConvertMs) || 0,
        init_ms: (usedSession && usedSession.initMs) || 0,
        infer_ms: inferMs,
        first_tile_ms: result.firstTileMs || 0,
        run_ms: result.runMs || 0,
        pack_ms: result.packMs || 0,
        readback_ms: result.readbackMs || 0,
        blend_ms: result.blendMs || 0,
        encode_ms: result.encodeMs || 0,
        tile_avg_ms: totalTiles > 0 ? Math.round(inferMs / totalTiles) : 0,
        output_bytes: result.blob ? result.blob.size : 0,
        ms: elapsedMs
      }
    });
  }

  function attachHelperPortListener(port) {
    port.onmessage = async (event) => {
      const msg = event && event.data ? event.data : {};
      if (msg.type === 'helper_init') {
        try {
          const entry = resolveModelEntry(msg.options);
          await ensureSession(entry, 'wasm', 1, msg.tileSize, null, null);
          port.postMessage({ reqId: msg.reqId, type: 'helper_tile_done' });
        } catch (err) {
          port.postMessage({ reqId: msg.reqId, type: 'helper_error', error: (err && err.message) || 'Helper init failed' });
        }
        return;
      }
      if (msg.type === 'helper_tile') {
        try {
          const ort = ensureOrtLoaded();
          const net = activeSession;
          if (!net) throw new Error('Helper session not initialized');
          const inputName = (net.inputNames && net.inputNames[0]) || 'x';
          const outputName = (net.outputNames && net.outputNames[0]) || 'y';
          const inputTensor = new ort.Tensor('float32', msg.data, [1, 3, msg.tileSize, msg.tileSize]);
          let outputs = null;
          try {
            outputs = await net.run({ [inputName]: inputTensor });
            const outTensor = outputs[outputName] || outputs[Object.keys(outputs)[0]];
            const dims = outTensor.dims;
            const oh = dims[dims.length - 2];
            const ow = dims[dims.length - 1];
            const copy = new Float32Array(outTensor.data);
            port.postMessage(
              { reqId: msg.reqId, type: 'helper_tile_done', outData: copy, oh, ow },
              [copy.buffer]
            );
          } finally {
            if (outputs) {
              for (const key of Object.keys(outputs)) {
                try { if (outputs[key] && typeof outputs[key].dispose === 'function') outputs[key].dispose(); } catch (_) {}
              }
            }
            try { if (typeof inputTensor.dispose === 'function') inputTensor.dispose(); } catch (_) {}
          }
        } catch (err) {
          port.postMessage({ reqId: msg.reqId, type: 'helper_error', error: (err && err.message) || 'Helper tile failed' });
        }
      }
    };
    port.start();
  }

  if (typeof rootScope.addEventListener === 'function' && typeof module === 'undefined') {
    rootScope.onmessage = function (event) {
      const msg = event && event.data ? event.data : {};
      if (msg.type === 'register_helpers') {
        if (Array.isArray(msg.ports)) {
          for (const p of msg.ports) helperPorts.push(p);
        }
        return;
      }
      if (msg.type === 'helper_bind' && msg.port) {
        attachHelperPortListener(msg.port);
        return;
      }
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
      chooseOptimalTileSize,
      floatToHalfBits,
      convertOnnxToFp16,
      readOnnxPrimaryInputSymbolicDims,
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
