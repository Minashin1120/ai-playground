# JavaScript

`chat_core.v*.js` がチャット画面の中心で、モデル定義、送信、ストリーム、履歴、設定、各モーダルを扱います。その他のファイルはPWA、ランディング画面、ローディングスピナー等の独立機能です。

主な構成:

- `chat_core.v*.js`：チャット、モデル、設定、履歴、モーダル（下記の部品から自動生成される結合ソース）
- `chat_core_parts/`：`chat_core` の編集用ソースを順序付き部品に分割したもの
- `activity_log.js`：「ログの収集を強化」の操作ログ（ブラウザーのlocalStorageに直近1時間を記録し、フィードバック送信時に添付）
- `progress_spinner.js`：通信中の共通進捗表示
- `connection_monitor.js`：サーバー接続状態（オフライン・不安定・メンテナンス・復帰）の監視と表示
- `pwa_install.js`：PWAの導入と表示モード連携
- `landing_demo.js`：公開ランディング画面のチャットデモ
- `anime_denoise.js` / `anime_denoise_worker.js`：クライアントサイド二次元イラストノイズ除去（WebGPU優先＋WASM/CPUフォールバック、バックグラウンド継続・チャット同期対応の遅延読込モーダルと専用Web Worker）
- `waifu2x.js` / `waifu2x_worker.js`：クライアントサイド Waifu2x（公式 `nagadomi/nunif` ONNX 51モデル: SwinUNet / CUNet、WebGPU優先＋WASM/CPU自動フォールバック、Hugging Face 直接オンデマンド取得＋SHA-256検証キャッシュ）
- `realesrgan.js` / `realesrgan_worker.js`：クライアントサイド Real-ESRGAN（公式 `xinntao/Real-ESRGAN` 準拠 ONNX 5モデル: General v3 / x4plus / x2plus / Anime 6B / AnimeVideo v3、WebGPU優先＋WASM/CPU自動フォールバック、ストリーミング Lanczos-3 倍率変換・PNG出力）
- `local_image_sync.js`：Waifu2x・Real-ESRGAN・ノイズ除去が共用するチャット履歴保存・IndexedDB オフライン→オンライン自動同期キュー
- `math_calc.js`：筆算・縦書き計算図（`mathcalc`：整式の割り算の筆算・数の四則筆算・組立除法・すだれ算・たすき掛け）を宣言記法からSVG描画する専用アセット

`activity_log.js`、`progress_spinner.js`、`pwa_install.js`、`connection_monitor.js`、`landing_demo.js`、`anime_denoise.js`、`anime_denoise_worker.js`、`waifu2x.js`、`waifu2x_worker.js`、`realesrgan.js`、`realesrgan_worker.js`、`local_image_sync.js`、`math_calc.js` には、配信用の `*.min.js` が隣にあります（`scripts/build_frontend.sh` が生成します）。

チャットコアのファイル名には、ブラウザーキャッシュ更新用のバージョン番号が含まれます。`chat_core.v*.js` は編集・テスト用のソース、`chat_core.min.v*.<n>.js` はブラウザーへ配信する圧縮ファイル（`chat_core_parts/` の `//! @chat-core-bundle-split` 行で分けた複数ファイルを番号順に読み込む）です。単体のスクリプトは、esbuild の補助関数がグローバル変数にならないよう即時関数の形式（`--format=iife`）で圧縮します。

## chat_core の分割について

`chat_core.v*.js` は1ファイルで約2.8万行あるため、編集は `static/js/chat_core_parts/` 配下の順序付き部品（`chat_core.partNN_名前.js`）に対して行います。`scripts/build_frontend.sh` が部品を順に連結して `chat_core.v*.js`（結合ソース）を再生成し、それを圧縮・分割して `chat_core.min.v*.<n>.js` を作ります。

- **編集対象は部品ファイル**。部品を編集したら必ず `scripts/build_frontend.sh` を実行して結合ソースと圧縮ファイルを更新してください（回帰テストと検証は結合ソースを検査します）。
- 部品は連結順に番号が付いており、**結合ソースは部品の連結とバイト単位で一致**します（検証で確認されます）。
- 部品ファイルはバージョン番号を持ちません（バージョン管理されるのは結合ソースと圧縮ファイルのみ）。
