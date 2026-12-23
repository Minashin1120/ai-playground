# PWAアイコン・アプリロゴ

Web App Manifest、ファビコン、Apple touch icon、ランディング／認証画面などで使うアプリ公式ロゴ資産を格納します。

図柄は公式Androidクライアントのランチャーアイコン（`android/app/src/main/res/drawable/ic_playground.xml`・`ic_launcher_foreground.xml`）と同じ108×108ジオメトリ（`#5356D8` の背景、白い吹き出し、`#5356D8` の4点スパークル）を使用しています。

- `logo.svg`：ベクター版の公式ロゴ（角丸・透過背景。SVGファビコンおよびUIロゴ表示に使用）
- `favicon.ico`：マルチサイズ（16/32/48px）ファビコン（`/favicon.ico` で配信）
- `favicon-32.png`：32×32 PNGファビコン
- `icon-192.png` / `icon-512.png`：PWA標準アイコン（`purpose: "any"`、角丸・透過背景）
- `icon-512-maskable.png`：PWA maskableアイコン（全面 `#5356D8`・Androidのadaptive iconと同じ0.78セーフゾーン縮小）
- `apple-touch-icon.png`：180×180 Apple touch icon（全面 `#5356D8`・不透過）

再生成コマンド：

```bash
python3 scripts/generate_web_logo_assets.py
```

アイコンを変更する場合は `static/manifest.webmanifest`、`templates/pwa_meta.html`、`static/offline.html`、`server/routes_pages.py`（`/favicon.ico`）、Service Workerのキャッシュ一覧も確認し、複数サイズと透過表示を検証してください。

追加する画像は、配布・改変・商用利用が許可されたものだけを使用し、第三者素材なら `THIRD_PARTY_NOTICES.md` に出典とライセンスを追記します。
