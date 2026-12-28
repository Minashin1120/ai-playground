# Androidクライアント開発・接続ガイド

この文書は、AI Chat Playgroundの公式Androidクライアントの通信仕様、実装構成、APKの構築・配布、サーバー設定をまとめたものです。Androidプロジェクトは同じリポジトリの `android/` にあり、モジュールは `android/app/` です。GitHub Actionsで署名付きdebug/release APKを構築し、GitHub Releaseへ配布します。Google Playへの登録とAAB配布は対象外です。

既定の接続先は `https://ai.minashin1120.com` です。Android 1.37.0以降は、ログイン画面の「接続先」で本OSSをセルフホストした別のサーバー（httpsのみ）を指定できます（§3.2の `auth_methods` などで対応機能を判定）。接続仕様の版は `api_version: 1` です。標準認証は `native_credentials_v1`（ユーザー名／パスワード、Google IDトークン、TOTP）です。Google／Minashinのブラウザー認証コード引き渡しはPKCEで保護します。確認コードによる旧 `device_pairing_v1` は廃止しました。Webのリリース番号とAndroidのversionCodeは別々に管理します。

## 目次

1. [構成・対応範囲](#1-構成対応範囲)
2. [認証と端末連携](#2-認証と端末連携)
3. [認証APIの詳細](#3-認証apiの詳細)
4. [チャット・ファイルAPI](#4-チャットファイルapi)
5. [ストリーミング・切断復帰](#5-ストリーミング切断復帰)
6. [Androidプロジェクトの作成](#6-androidプロジェクトの作成)
7. [Kotlin通信コード](#7-kotlin通信コード)
8. [端末保存・画面・ライフサイクル](#8-端末保存画面ライフサイクル)
9. [サーバー設定と公開](#9-サーバー設定と公開)
10. [試験・受け入れ条件](#10-試験受け入れ条件)
11. [障害対応・制限・今後の拡張](#11-障害対応制限今後の拡張)
12. [実装ファイル・公式資料](#12-実装ファイル公式資料)

## 1. 構成・対応範囲

```text
Androidのネイティブ画面 ── HTTPS + Bearer ── Apache ── Gunicorn/Flask
                                                       ├─ MariaDB（ユーザー・履歴・端末セッション）
Androidから開くブラウザー ── HTTPS + Cookie ──────────────┤
                                                       └─ Redis ── RQワーカー ── AI事業者
```

AndroidからMariaDB、Redis、RQ、AI事業者の秘密鍵へ直接アクセスしません。Webと同じアカウント、履歴、保存済みのモデルAPIキーを利用します。新規登録・パスワードログイン・パスキー・TOTP／WebAuthn 2FA・2FA／パスキー管理・初回セットアップ（モデル、APIキー、Vertex AI、保存時暗号化、アカウントZIPのチャンク取り込み）はネイティブAPIで行います。設定画面では、APIキー（読み取りはマスクのみ）、ユーザー名・パスワード変更、アカウント削除、ログインセッション、アカウントデータのエクスポート・インポートもネイティブAPIで行います。重要な操作はこの端末での本人確認を求めます。

| 機能 | このAPIでの扱い |
|---|---|
| ユーザー認証 | アプリ内のユーザー名／パスワード新規登録・ログイン、Google（Credential ManagerでIDトークン取得）・パスキー（Credential Manager）、TOTP／WebAuthn 2FA。MinashinはCustom Tabs＋HTTPS App Links。Google／Minashinのブラウザー方式はPKCE付きで利用可能。確認コードによるブラウザー端末連携は廃止 |
| 2FA・パスキー管理 | ネイティブでTOTP登録・有効化・無効化、パスキー登録・削除、既定2FA方式、パスキーのみログイン、Googleログイン時の2FA省略を設定。パスワード変更・アカウント削除はWeb |
| 通常のチャット | スレッド一覧・検索・作成・取得・削除、ブックマーク、タイトル・スレッド指示、送信、ストリーム再接続、停止、メッセージの編集・再生成・分岐切替・削除、ネイティブPDF出力。Web相当のハートビートでオフライン／不安定／メンテナンス／サーバー停止／復帰を表示 |
| 添付 | 通常アップロード、大容量チャンクアップロード、進捗表示・キャンセル、Photo Picker・カメラ、他アプリの共有シート（`ACTION_SEND`／`ACTION_SEND_MULTIPLE`、任意のMIMEタイプ）からの添付受信と、共有したテキストの入力欄への追加、他アプリのテキスト選択メニューの「プロンプトとして添付」（`ACTION_PROCESS_TEXT`。選択元の文字は置き換えない）、共有シートの「メッセージとしてプレビュー」で共有したテキストをAIの回答のメッセージバブルと同じ描画で全画面に確認（送信しない）、画像分割（アップロード画面、カメラ撮影時の「画像を分割」切り替え、共有シートからは分割して添付・端末に保存。クイック設定タイルからは現在のアプリを背後に残して分割・保存・共有。指定枚数・重なり付きで分割し、番号・座標・分割線を描き込む。サーバーの通信仕様は変わらない）、MIME別プレビュー、画像圧縮設定、本人のファイル・サムネイル取得、容量表示、アプリ内プレビュー（画像・テキスト・PDF・音声・動画。未対応形式は外部アプリ） |
| 一時チャット | 作成・heartbeat。自動削除タイマーをクライアント側でも考慮する |
| テキスト選択の翻訳（Android版だけ） | 他アプリのテキスト選択メニューと共有シートの「AIで翻訳」（共有した画像は写っている文字を翻訳する）。設定で選んだモデルへ、一時チャット（`POST /api/threads` の `is_temporary`）と `/chat_stream` で送り、回答を受け取ったら `DELETE /api/threads/<id>` で削除する。画像はプロンプトバーと同じ方法で端末で圧縮し（値は翻訳用に別に設定）、`/upload` で送って `image_urls` に入れ、チャットの削除後に `/api/files/delete` でも削除する。システムプロンプト・検索・ツールは使わない。Thinking・Thinking Level・Thinking Budget・Reasoning Effortは設定の値を、入力欄と同じ規則（`composerRules`）で送る。サーバー不使用モードとアカウントなしでは端末のAPIキーで事業者APIへ直接送り、何も保存しない。新しいAPIはない |
| ファイルライブラリ | 一覧・検索・お気に入り・名前変更・削除・チャットへの再利用、アプリ内プレビュー。所有者ディレクトリのみ対象 |
| Skills | 一覧・作成・編集・削除・チャットへの適用・`@`候補・プロンプトバーのSkillsスイッチ（既定オン・チャットごとに記憶）。オン時はスキル一覧を最初から渡し、モデルは `use_skill` で指示を読み込む。サーバー不使用モードでも端末内のSkillsを使える（BatchとOpenAI Search APIは指示同梱） |
| 一般設定・セッション | 既定モデル／Vision、Thinking／Web検索／URL／Maps／Python／File／SysPrompt／MCP、Thinking level／budget、Reasoning effort、Safety、テーマ色、Enter送信、ライト／Liquid Glass、プロンプトバー、STT既定、システムプロンプト、前回設定継続、リンク自動検索、一時チャット期限、フィードバック、MCP有効切替、この端末のセッション表示と失効 |
| モデル一覧 | `/me` の `models`。提供元、用途、対応能力、廃止状態、選択可否を返す。Android内のWeb由来カタログで正式表示名・説明・価格・タグ・追加順を補完。互換用の `model_ids` も維持 |
| APIキー・プロフィール・アカウント削除 | APIキーは初回セットアップへ対応。プロフィール編集・パスワード変更・アカウント削除はWebで操作 |
| WebのE2EE設定 | 有効なまま連携・履歴取得・添付を利用可能。現在の実装はサーバー管理鍵による保存時暗号化であり、端末だけが復号できるE2EEではない |
| Batch管理 | ネイティブで送信、一覧、状態更新、停止、履歴削除、完了通知に対応 |
| 画像・動画・OCR・TTS・文字起こし | `/chat_stream` と同じ保存・停止・再接続境界でネイティブ対応。GPT／Gemini／Grok画像、Nano Banana 2.1（1K／2K／4K、最大14枚の参照画像、動画入力）、GPT-Imageマスク、Gemini動画（長さ・比率・解像度）、Grok動画、OCR、TTS、Thinking量、xAI詳細を表示・送信 |
| Python・MCP・Coding結果 | Python・MCP・Coding差分のストリームイベントを構造化カードで表示。MCPの秘密設定とCoding対象の高度な編集はWeb導線 |
| リアルタイム音声・Lyria | OpenAI／Grok Realtime、Gemini Live（`gemini-3.8-live`／`gemini-3.8-live-extended-thinking`を含む）とLyriaはBearer認証のネイティブセッション、マイク入力、SSE再生、保存に対応。Extended Thinkingは `interaction_status` を状態表示へ反映。音声スタジオUIが有効な場合、Realtimeモデル選択中は入力欄の位置に音声ドック（開始／停止、文字起こし、Voice・Thinking等の設定チップ、拡大表示）を表示し、拡大表示を閉じてもセッションは継続 |
| アプリ更新検出 | 起動時または設定からGitHub Releasesの `android-vX.Y.Z` だけを確認し、現在のAndroid版より新しい安定版があればGitHubの `app-release.apk` と `.sha256` をアプリ内で取得・検証し、Android標準インストーラーへ渡す。GitHubのReleaseページは開かない |
| アプリ版更新履歴 | `GET /android/release-notes.md` で `android/ci/changelogs/vX.Y.Z.md` を新しい順に取得し（各版の見出し `# Android版更新履歴 - X.Y.Z` はサーバーがファイル名から付ける）、Android内のMarkdown表示で確認する。Web版の `/changelog` とは分離する |
| ブラウザー高速モード | 対象外。APIキーをAndroidへ返すbootstrap APIは許可しない |
| アプリ配布・真正性検証 | APK署名・Play配布は別途。client_idや端末名はアプリ署名の証明ではない |

Android版は通常チャット、メタデータ付きモデル選択、Thinking・Web検索・Prompt Cache、履歴、スレッド設定、一時チャット、添付、ファイルライブラリ、Skills、Web相当の設定タブ、この端末のセッション、編集・再生成・分岐、ネイティブPDF、画像・動画・OCR・TTS・文字起こし、Batchの送信・管理・完了通知、ユーザー操作で現在のチャットを開くAndroidバブル、生成停止、切断後の再接続、端末連携・失効、スラッシュコマンド、OpenAI／Grok／Gemini Native Audio／Gemini Live Realtime、Lyriaに対応します。本文はMarkdown、コード、表、数式近似、アニメーション付きSVG（SMIL・CSS）、添付プレビューに加え、検索・Python・MCP・Coding差分を構造化カードで表示します。ファイルライブラリとチャットの添付はアプリ内で画像・テキスト・PDF・音声・動画を確認でき、未対応形式は外部アプリで開けます。TTS・音楽・Lyriaなどが回答に埋め込む音声（`<audio controls src="/files/...">`）は、回答内のプレーヤーで再生できます（初回の再生操作でファイルを取得）。MCP OAuth秘密と認証付きMCPサーバー、Google／Minashinの新規連携は認証済みWebへの明示的な導線を使います。

暗号化の境界は「HTTPSで通信」「サーバーが保存データを暗号化・復号」「端末トークンをAndroid Keystoreの鍵で暗号化保存」です。既存Webの `enable_e2ee` はサーバー側の `encrypt_val` / `decrypt_val` とファイル暗号化に使われます。そのため、この設定を理由にAndroidを拒否する必要はありません。真の端末間E2EEに変更する場合は、端末鍵の生成・共有・回復とAI処理時の平文の扱いを別途設計する必要があります。

## 2. 認証と端末連携

### 2.1 ログインの流れ

アプリ内のユーザー名／パスワード、パスキー、Googleのネイティブログイン、またはGoogle／MinashinのPKCE付きブラウザーログインで認証します。2FAがあるアカウントは確認後にAndroid専用トークンを発行し、以後は `Authorization: Bearer <access_token>` を使います。

確認コードによる旧 `device_pairing_v1` は廃止しました。`/api/mobile/v1/device` と `/api/mobile/v1/token` は410（`legacy_pairing_disabled`）を返し、以前に発行したコードでも新規承認・トークン取得はできません。`/android/connect` も410で終了案内だけを表示します。既存のログイン済み端末のトークンはそのまま有効です。

### 2.2 認証境界

| 通信 | 認証 | CSRF | Cookie |
|---|---|---|---|
| Google／Minashinのブラウザーログイン | プロバイダー認証とPKCE | 既存のWeb保護を維持 | ブラウザーが管理 |
| 旧device/token | 廃止済み（410） | CookieとOriginを拒否しJSON POSTだけを受理 | 送信禁止 |
| Androidのチャット等 | 有効なAndroid専用Bearer | 専用Bearerを検証したリクエストだけ免除 | 送信禁止 |

通常のWebリクエストのCSRF対策を解除していません。APIというURLだけでCSRF免除になることもありません。Androidは独立したCookieなしHTTPクライアントを使います。`Origin`、`Referer`、`X-CSRF-Token` を追加する必要はありません。

ネイティブHTTP通信はブラウザーのCORS制限を受けません。`Access-Control-Allow-Origin: *` やCookieの `SameSite=None` を設定する必要はありません。

### 2.3 トークンの性質と失効

- トークンは `aip_android_` で始まる不透明な文字列。JWTとして解析しない。
- 有効期限は発行から30日。アクセスのたびに延長しない。refresh_tokenはない。
- DBには `UserSession.session_id = android:<SHA-256>` を保存し、生トークンを保存しない。
- Webの設定 → セッション管理に `Official Android: <端末名>` が表示される。個別失効・他のセッション失効・全失効がAndroidにも適用される。
- アプリからのログアウトは `POST /api/mobile/v1/revoke` 後に端末保存を消す。オフライン時のローカル削除だけではサーバー側失効は成立しない。
- ブラウザーの通常ログアウトはそのブラウザーのセッションを失効する操作。別のAndroidセッションを終了したい場合はセッション管理を使う。
- 失効は次のHTTPリクエストから適用。すでに始まった生成や開いているストリームを途中で自動停止する機能ではない。

## 3. 認証APIの詳細

### 3.1 共通仕様

HTTPS必須。JSONはUTF-8。APIレスポンスと認証ページは `Cache-Control: private, no-store`。アプリはリダイレクトの自動追跡を無効にし、HTTPステータスとContent-Typeを確認します。native APIが返すCookieは保存・再送しません。

以下の相対パスは、ログイン時に選んだ接続先（トークンと一緒に保存）に対して解決してください。サーバーからのパスを使う場合も、scheme・host・portが元の接続先と一致することを検証します。

### 3.2 接続仕様

`GET /api/mobile/v1/config` は認証不要。主なフィールドは次のとおりです。

```json
{
  "api_version": 1,
  "client_id": "official-android",
  "auth_flow": "native_credentials_v1",
  "legacy_auth_flow": null,
  "legacy_auth_enabled": false,
  "legacy_auth_deprecated": true,
  "native_signup_endpoint": "/api/mobile/v1/auth/signup",
  "native_login_endpoint": "/api/mobile/v1/auth/login",
  "native_google_endpoint": "/api/mobile/v1/auth/google",
  "google_server_client_id": "<公開可能なGoogle OAuth WebクライアントID>",
  "play_integrity_cloud_project_number": "<公開可能なGoogle Cloudプロジェクト番号>",
  "play_integrity_enabled": true,
  "native_totp_endpoint": "/api/mobile/v1/auth/totp",
  "native_passkey_options_endpoint": "/api/mobile/v1/auth/passkey/options",
  "native_passkey_verify_endpoint": "/api/mobile/v1/auth/passkey/verify",
  "native_2fa_webauthn_options_endpoint": "/api/mobile/v1/auth/2fa/webauthn/options",
  "native_2fa_webauthn_verify_endpoint": "/api/mobile/v1/auth/2fa/webauthn/verify",
  "security_endpoint": "/api/mobile/v1/security",
  "account_import_endpoints": {
    "start": "/api/account/import/upload/start",
    "chunk": "/api/account/import/upload/<upload_id>/chunk",
    "complete": "/api/account/import/upload/<upload_id>/complete",
    "cancel": "/api/account/import/upload/<upload_id>",
    "import": "/api/account/import"
  },
  "native_setup_endpoint": "/api/mobile/v1/setup",
  "server_name": "<MOBILE_SERVER_NAME またはホスト名>",
  "auth_methods": {"password": true, "passkey": true, "google_native": true, "google_browser": true,
                   "minashin": true, "turnstile": true, "play_integrity": true},
  "auth_callback_modes": ["app_link", "app_scheme"],
  "app_links_configured": true,
  "device_endpoint": "/api/mobile/v1/device",
  "token_endpoint": "/api/mobile/v1/token",
  "verification_uri": "/android/connect",
  "token_expires_in": 2592000,
  "grant_expires_in": 600,
  "poll_interval": 5,
  "stream_format": "application/x-ndjson",
  "e2ee_supported": true,
  "encryption_mode": "server_managed_at_rest"
}
```

実際の応答には `system_version`、`me_endpoint`、`revoke_endpoint`、`allowed_endpoints` も含みます。`allowed_endpoints` の `<thread_id>`、`<path:filename>` はFlaskのパス変数表記です。

#### 接続先の指定（Android 1.37.0以降）

ログイン画面の「接続先」に入力されたドメインは、`https` だけを受け付けます（利用者情報・パス・クエリ付きのURL、ドットを含まないホスト名、IPv6リテラルは拒否）。アプリはそのサーバーの `/api/mobile/v1/config` を取得し、`api_version == 1` かつ `client_id == "official-android"` の場合だけ切り替えます。選んだ接続先はBearerトークンと一緒に暗号化して保存し、端末キャッシュのフォルダーも接続先ごとに分けます（公式ホストは従来のフォルダーを継続）。

- `server_name`：ログイン画面の表示名（`MOBILE_SERVER_NAME`、未設定ならホスト名）。
- `auth_methods`：このサーバーで完了できるログイン方法。`passkey` は `ANDROID_APP_LINK_SHA256` が設定されている場合だけ true です（Credential Managerが接続先の `assetlinks.json` を確認するため。`assetlinks.json` は `handle_all_urls` と `get_login_creds` を宣言します）。
- **公式ホストだけの機能**：Credential ManagerによるGoogleネイティブログインとPlay Integrityは、Android OAuthクライアントとIntegrityの検証アカウントが公式の運営者に固定されているため、公式ホストだけで使います。別のサーバーではGoogleをブラウザー方式で使います。
- `auth_callback_modes` に `app_scheme` があるサーバーでは、ブラウザー方式のログイン（`/android/auth/{google,minashin}/start`）、アカウント連携（`/android/link/<provider>`）、Turnstile確認ページ（`/android/integrity/turnstile`）に `return=app` を付けて開きます。完了後の戻り先はApp Linkではなく `com.minashin1120.aiplayground.auth:/callback?...` になります。ログインの `return=app` はPKCE（`code_challenge`）が必須で、無い場合は `error=pkce_required` で戻ります。アプリは公式ホスト使用中はこのスキームの戻りを無視し、自分で開始していないログインのコードは交換しません。公式ホストの戻り先（App Link）は変わりません。Turnstileの戻り先も、公式ホストの直書きではなく要求されたホストの `/android/auth/callback` になりました。
- TurnstileもPlay Integrityも設定していないサーバーでは、ネイティブログインの安全性確認を通過できません。運営者が `MOBILE_NATIVE_GATE=turnstile_optional` を設定し、かつ `TURNSTILE_SECRET_KEY` が未設定の場合だけ、確認を省略します（IP単位の試行回数制限は残り、超過時は429 `rate_limit`）。
- 自己署名証明書のサーバーには接続できません（システムの認証局だけを信頼）。

`POST /api/mobile/v1/auth/google` はCookie・Origin・Bearerなしで呼び出します。本文は `{"id_token":"<Credential Managerで取得したGoogle IDトークン>","nonce":"<同じログイン要求に設定したNonce>","device_name":"Pixel"}` です。AndroidのGoogleログインボタンはCredential Managerの `GetSignInWithGoogleOption` を使うため、保存済み資格情報がない場合、再認証が必要な場合、端末にGoogleアカウントを追加する場合もGoogleの選択・認証画面へ進めます。`Account reauth failed` を受けた場合はCredential Managerの認証状態を一度消去して、同じボタン方式を新しいNonceで再試行します。失敗が続く場合はログイン画面にコピー可能な診断ログを表示します。診断ログにはアプリ版、端末、Google Play services、例外種別、公開OAuthクライアントID、アプリ署名SHA-1／SHA-256を含めますが、IDトークンとNonceは含めません。サーバーは `GOOGLE_CLIENT_ID` と一致するaudience、署名、発行者、有効期限、Nonce、メール確認済みを検証してから既存のGoogle連携アカウントを解決し、Android用Bearerを発行します。2FAが有効でGoogleログイン時の省略設定が無効なら、通常の `auth/totp` またはWebAuthn 2FAトランザクションを返します。`google_server_client_id` はIDトークン取得用の公開クライアントIDであり、秘密情報ではありません。

Google Cloudの同じプロジェクトには、サーバーで使うWeb OAuthクライアントに加えて、パッケージ名 `com.minashin1120.aiplayground` と配布署名SHA-1を登録したAndroid OAuthクライアントが必要です。診断ログの `package` と `signingSha1` はこの登録値と完全一致させます。不一致の場合、IDトークン取得前にGoogle Play services側で失敗するため、サーバーAPIの再試行では解消しません。

Android 17（API 37）のCredential Manager挙動に合わせ、アプリは `compileSdk` / `targetSdk` 37で構築します。診断ログの `sdk` が37以上の場合は `targetSdk=37` も確認します。Android 17 SDKに対応するため、ビルド環境はAGP 9.1.1とGradle 9.3.1を使用します。

### 3.3 旧端末連携の開始（廃止）

`POST /api/mobile/v1/device` は410と `{"error":"legacy_pairing_disabled"}` を返します。アプリを更新して通常のログインを使ってください。

### 3.4 旧承認の確認・トークン取得（廃止）

`POST /api/mobile/v1/token` は、過去の承認状態に関わらず410と `{"error":"legacy_pairing_disabled"}` を返します。

### 3.5 アカウント確認・ログアウト

`GET /api/mobile/v1/me`：Bearer必須。`id`、`username`、UTC ISO 8601の `expires_at`、`e2ee_enabled`、`encryption_mode`、`default_model`、`model_catalog_version`、`models` を返します。各モデルには `id`、`name`、`provider`、`provider_label`、`mode`、`capabilities`、`deprecated`、`selectable` が含まれます。互換用の `model_ids` も維持します。秘密鍵・APIキー・パスワードは返しません。`e2ee_supported` は既存Web設定との互換性を表す値であり、端末間暗号化の保証ではありません。

`POST /api/mobile/v1/revoke`：Bearer必須、本文 `{}`。成功は `{"status":"revoked"}`。同じトークンでの次の呼び出しは401になります。

Webのログアウトと同様、端末の失効操作はBot確認待ち・ロック・BAN・メンテナンス中でも可能です。Android API自体を無効化している間はこの操作も停止するため、必要に応じてWebのセッション管理を使います。

`GET /api/mobile/v1/ban`：Bearer必須。BAN画面（Webの `/banned`）の内容として、`banned`、`reason`、`banned_at`、`appeal_blocked`、`appeal_block_reason`、`latest_appeal`（`created_at`・`status`・`admin_reply`、未送信なら `null`）を返します。日時と状態はWebのページと同じ表記の文字列です。

`POST /api/mobile/v1/ban/appeal`：Bearer必須、本文 `{"message":"..."}`。Webの異議申し立てフォームと同じ検査（10〜3000文字、申し立てのブロック）を行い、成功は `{"status":"ok", ...上と同じ項目}`。受け付けない場合は400 `appeal_rejected` で、`message` にWebと同じ文言を返します。BANされていない場合は409 `not_banned`、管理者は403です。

この2つとログアウトは、BAN・Bot確認待ち・ロック中でも利用できます。

通常APIの401はローカルトークンを破棄して再連携します。403は再ログインだけで解消するとは限りません。権限外、BAN、Turnstile、ロック等を区別します。

### 3.6 パスキー・2FA・セキュリティ管理・アカウント取り込み

パスキー（WebAuthn）はAndroid Credential Managerで実施し、サーバーはWeb版と同じoptions生成・検証を再利用します。Androidの署名証明書から導出した `android:apk-key-hash:` originだけを追加で許可し、`ANDROID_APP_LINK_SHA256` が未設定ならWeb originだけを受理します。`rp_id` は接続先ホストです。

| メソッド・パス | 認証 | 入力 | 主な応答 |
|---|---|---|---|
| POST `/api/mobile/v1/auth/passkey/options` | なし | `username`, `device_name` | `transaction_id`, `public_key`（WebAuthn request options）, `expires_in` |
| POST `/api/mobile/v1/auth/passkey/verify` | なし | `transaction_id`, `credential` | 通常のトークン応答 |
| POST `/api/mobile/v1/auth/2fa/webauthn/options` | なし | `transaction_id` | `public_key` |
| POST `/api/mobile/v1/auth/2fa/webauthn/verify` | なし | `transaction_id`, `credential` | 通常のトークン応答 |
| GET `/api/mobile/v1/security` | Bearer | なし | `is_2fa_enabled`, `has_totp`, `has_webauthn`, `default_2fa_method`, `passkey_only_login`, `skip_2fa_on_google_login`, `passkeys` |
| POST `/api/mobile/v1/security/totp/setup` | Bearer | `{}` | `secret`, `otpauth_uri`, `expires_in`, `qr_image`（Webと同じQRのPNG data URL） |
| POST `/api/mobile/v1/security/totp/enable` | Bearer | `code` | 更新後のセキュリティ状態 |
| POST `/api/mobile/v1/security/totp/disable` | Bearer | `code` | 更新後のセキュリティ状態 |
| POST `/api/mobile/v1/security/passkeys/options` | Bearer | `{}` | `public_key`（登録options） |
| POST `/api/mobile/v1/security/passkeys/verify` | Bearer | `credential`, `name`（任意） | 更新後のセキュリティ状態 |
| POST `/api/mobile/v1/security/passkeys/remove` | Bearer | `id` | 更新後のセキュリティ状態 |
| POST `/api/mobile/v1/security/preferences` | Bearer | `default_2fa_method`（`totp`／`webauthn`）, `passkey_only_login`, `skip_2fa_on_google_login` | 更新後のセキュリティ状態 |
| POST `/api/mobile/v1/security/turnstile` | Bearer | なし | Bot対策でチャットのTurnstile確認が必要なとき、ブラウザーで開く一回限りの確認ページ（`turnstile_url`、5分）。確認不要なら `skipped`、確認済みなら `already` |
| POST `/api/mobile/v1/security/turnstile/complete` | Bearer | `ticket`（確認ページ完了後にApp Link `turnstile_ticket` で受け取る値） | 発行したアカウントだけが一回限り引き換えられ、Webの `/api/bot/turnstile-verify` 成功時と同じ確認済み状態にする。期限切れ・他アカウント・再利用は410 |

パスキー認証はユーザー検証必須（`user_verification=REQUIRED`）です。パスキーのみログインは事前にパスキー登録が必要で、未登録で要求すると400 `passkey_required` を返します。Webと同じく、パスキー単独でのログインは `passkey_only_login` を有効にしたアカウントだけが利用でき、無効な場合のパスキーは2FAの2要素目としてだけ使います。無効化後は発行済みの開始トランザクションも検証で拒否します。未知アカウント、パスキー未登録、パスキーのみログイン無効の開始要求は、存在確認につながらないよう401 `passkey_unavailable` で統一します。

認証トランザクション、OAuth state、WebAuthnチャレンジ、TOTP一時シークレットはRedisへ短時間だけ保存し、DBスキーマは変更しません（既存の `User` / `UserSession` / TOTP / WebAuthn情報を利用）。

セットアップ未完了（`is_setup_completed=false`）のBearerでもセキュリティ管理と取り込みAPIは利用でき、通常のチャットAPIだけが `setup_required` で拒否されます。セットアップ完了後は、Web `/setup` と同じく `PUT /api/mobile/v1/setup` を409 `setup_already_completed` で拒否します（E2EEの移行処理を経ない切り替えを防ぐため）。完了後のアカウントZIPの取り込みは設定のデータタブから行い、`POST /api/mobile/v1/reauth` による本人確認（10分間有効）がない場合は403 `reauth_required` を返します。

アカウントZIPの取り込みはWebと同じチャンクAPIを再利用します。`start` → `chunk`（既定10MiB）→ `complete` → `import`（`upload_id` と `categories`）。`categories` は `settings,api_credentials,chats,skills,files,feedback,diagnostics`。設定が現在値と異なる場合、Androidクライアントは `settings_changes` を表示して、利用者が確認した後に `confirm_settings=true` で適用します。取り消した場合はアップロードを削除します。中間ファイルはアプリ本体の自動処理だけが作成・削除します。

Androidの認証要求はPlay Integrity Standard APIのtokenをエンドポイントと要求内容のSHA-256 hashへ結び付けて送信します。サーバーはGoogleの`decodeIntegrityToken`で署名済み結果を検証し、パッケージ、署名証明書（`appIntegrity.certificateSha256Digest` が `ANDROID_APP_LINK_SHA256` のいずれかと一致すること）、2分以内の時刻、request hash、`MEETS_DEVICE_INTEGRITY`を確認します。サイドロードを継続できるよう、`PLAY_RECOGNIZED`と`LICENSED`は合格条件にしません。Play Integrity API・Play servicesの利用不能、判定不能、要求の不一致はログイン拒否にせずTurnstileへ誘導します。

`GET /api/mobile/v1/config` は公開可能な `play_integrity_cloud_project_number` と有効状態だけを返します。サーバーは`.env`の`PLAY_INTEGRITY_CLOUD_PROJECT_NUMBER`と`PLAY_INTEGRITY_SERVICE_ACCOUNT_FILE`を使ってtokenを復号し、鍵ファイルやパスは応答しません。Integrity tokenと認証情報はURLやログに含めません。Turnstile確認は短期・一回限りのchallenge/ticketを使い、完了後はHTTPS App Linkでアプリへ戻ります。認証要求には既存のIP・ユーザー単位レート制限も引き続き適用します。Integrity用フィールドを省略した要求も判定不能として扱い、Turnstileへ誘導します（Webのログイン・新規登録がTurnstile必須であることと合わせるため）。Integrity導入前のAndroid版（1.13.67未満）は新規ログイン・登録にアプリの更新が必要です。発行済みトークンは有効期限まで利用できます。

## 4. チャット・ファイルAPI

以下はBearer認証の許可リストです。一覧にないエンドポイントやHTTPメソッドは403 `insufficient_scope`。許可されていても、各ルートの所有者検査・容量制限・モデル認証・Bot判定を通る必要があります。

Bearer認証でHTMLのエラー応答を受けた場合はJSONへ変換します。HTTP 500以上は `server_error`、503は `maintenance` を返し、アカウントの利用制限とは区別します。

| メソッド・パス | 入力 | 主な応答 |
|---|---|---|
| GET `/api/threads` | `page=1&q=検索語`。ページは1始まり | `threads`, `has_next`, `next_page`。1ページ20件 |
| POST `/api/threads` | `{}` または `{"is_temporary":true}` | `id`, `title`, 一時チャットのメタデータ |
| GET `/api/threads/<id>` | `limit=50&before_id=<最古ID>&include_meta=1` | `messages`（各メッセージの `created_at` はUTCのISO形式。ブランチ管理の「作成」に表示）, `has_older_messages`, `oldest_loaded_id`, `pending_job`, `branch_origin`（分岐元の `thread_id`, `message_id`, `available`）等。メッセージの `missing_files` は実体のない参照の配列で、表示位置に「ファイルがありません」と出す。回答には省略可能な `processing_time`（`total_ms`、`first_response_ms`、`source`、非重複の区間 `phases[]`（`key` と `ms`））が付き、旧クライアントは無視できる。Batchの回答には付かない。回答の `thought_data` のJSONには、省略可能な非負整数 `pricing_input_tokens`（APIが返した入力使用量）が含まれる場合がある。費用予想の長文料金判定に優先利用し、表示用の `tokens_in` の意味やトークン合計は変えない。未知のJSON項目を無視する旧クライアントと互換 |
| GET `/api/usage/costs` | `period`（`1d`／`7d`／`14d`／`1m`／`3m`／`1y`。省略・不明は `1m`） | 設定の「費用」タブ用に、本人の全チャット（`[LIBRARY]` を除く）で期間内の回答を集計する。`answers`、`unreadable`（使用量を復号・取得できなかった件数）、`truncated`、`messages[]`（各回答の `model`・`created_at`・`batch`・`flex`・`pricing_calls`。旧回答はサーバーが親履歴から入力トークンを推定し、画像は保存済みの操作・品質・速度を補う）。本文・検索文・URL・添付は返さない。費用は端末の料金表で計算する |
| POST `/api/threads/<id>/branch` | `message_id`, `request_id`（16〜80文字の英数字・`_`・`-`）、`confirm_persist_temporary` | 選択した発言の作成日時・IDまでの全分岐を通常チャットへコピーする。`id`, `title`, `leaf_id` を返す。同じリクエストIDの再送は同じ結果。一時チャットは保存確認がなければ409 `confirmation_required`。実行中の回答を含む場合は409。ファイル実体は共有する |
| DELETE `/api/threads/<id>` | 本文不要 | `{"status":"deleted"}`。履歴を削除し、共有ファイルは残る会話で使われている間保持する（Webと同じ `confirm("Delete?")` 相当の確認後） |
| GET `/api/threads/<id>/settings` | なし | スレッド指示、共通指示の有無、一時チャットの期限情報 |
| PUT `/api/threads/<id>/settings` | `custom_instruction`, `include_global_instruction`, `is_temporary`, `enable_prompt_caching` | 更新後の一時チャット状態。`enable_prompt_caching: false` は保存済みのPromptCacheを解除し、次回有効化では別のキャッシュキーを使う。指示は100,000文字以下 |
| POST `/api/generate_title` | `thread_id`, `model_id` | 自分のチャットの最初の質問からタイトルを自動生成。回答完了後に非同期で実行 |
| PUT `/api/threads/<id>/title` | `title` | 正規化後のタイトル。最大200文字 |
| POST `/api/threads/<id>/bookmark` | `{}` | 切り替え後の `is_bookmarked` |
| DELETE `/api/messages/<id>` | 本文不要（任意クエリ `scope=single\|branch\|following`） | `{"status":"ok","scope":"..."}`（`scope=branch` 時は `deleted_ids` も返す）。`single` は対象メッセージのみ削除し直下の子を親へ付け替え、`branch` は対象とその子孫ブランチのみ削除、`following` は対象以降の履歴を削除する。添付・生成ファイルは他の会話から参照されなくなった場合だけ実体を削除する。本人のスレッドのみ |
| POST `/api/admin/threads/<thread_id>/encryption` | `{"enable": false}`（復号化）または `true`（再暗号化） | チャット画面の鍵マークから、管理者が自分のスレッド全体を変換する（Webの `encryption-status-modal` と同じ）。本人確認が必要。管理者以外は403、本人以外のスレッドは404。ほかの管理者APIはBearerの許可リスト外 |
| POST `/chat_stream` | 下の送信JSON | NDJSONストリーム、またはエラーJSON |
| POST `/api/bot/lock` | `reason` | Bot対策が有効（設定の `bot_detection_active`）なとき、3秒以内に8回送信するとWebと同じ一時ロックを掛け、`status`（`locked`／`skipped`／`disabled`）と `remaining_seconds` を返す。繰り返すと403 `banned` |
| POST `/api/bot-telemetry` | Webと同じ項目（`clicks`, `fast_clicks`, `click_burst`, `avg_click_ms`, `click_cv`, `event_rate` など。タップを `clicks` として数え、キー・ポインター速度は0） | Bot対策が有効で、タップが自動操作らしいときだけ送る。Bearerではアプリ内にTurnstileがないため `turnstile_token` を求めず、`turnstile_failed` も加点しない。点数の基準とBANはWebと同じ |
| POST `/chat_stream_resume` | `{"thread_id":"...","job_id":"..."}` | 蓄積内容と継続ストリーム |
| POST `/api/stop_chat` | `thread_id` と、分かれば `job_id` | `status`, `job_id`, `source`。停止信号の受付であり即時停止完了ではない |
| POST `/api/realtime/start`、GET `/api/realtime/stream`、POST `/api/realtime/audio` | セッション開始のモデル／voice／thinking_level／reasoning_effort（gpt-realtime-2・2.1・2.1-mini）、SSEの `session_id`、音声PCMチャンク | OpenAI／Grok Realtime／GPT-Live（`/v1/live/sessions`、推論は gpt-5.6-luna に委任）／Gemini Liveのサーバーセッション。音声イベントはBase64 PCM、`interaction_status` は `IN_PROGRESS`／`IDLE` を返し、APIキーは返さない。`notice` は継続可能な事業者エラー（セッションは続く）、`error` は終了を伴うエラー。gpt-realtime-translate は `target_lang` を翻訳先に使う。同じセッションの各リクエストは別のサーバープロセスに届いてもよい（Redis経由で中継） |
| POST `/api/realtime/commit`、`/api/realtime/cancel`、`/api/realtime/save` | `session_id`、保存時は任意の `thread_id` | 発話確定、破棄、履歴保存 |
| POST `/api/gemini/music/start`、GET `/api/gemini/music/stream` | `weighted_prompts`、SSEの `session_id` | Lyriaセッション。SSEの最初のイベントは `snapshot: true` と `status`（状態のみ。録音全体は送らず、保存はサーバー側の録音を使う）、以降はBase64音声（`audio`）、`error`、`final`。各リクエストは別のサーバープロセスに届いてもよい（Redis経由で中継） |
| POST `/api/gemini/music/command`、`/cancel`、`/save` | `session_id`、`control`／`action`、保存時は任意の `thread_id` | 一時停止／再開、破棄、履歴保存 |
| POST `/api/token_estimate` | `model`, `message`, `quote_text`, `image_urls`、任意で `gemini_free_tier` | 既存のトークン見積応答（`countable`, `tokens_total`, `tokens_prompt`, `tokens_files` など）。`gemini_free_tier` が真ならGemini無料枠のAPIキーで計測する（有料枠・モデル別キーへは戻さない）。入力欄の下にWebと同じ文言で表示する。`estimate_method` は `provider`（プロバイダーの計測API）または `approximate`（概算）、`estimate_scope` は `draft`（入力欄の本文・引用・添付。履歴・SysPrompt・ツールは含めない）。Gemini・OpenAI・Claudeは添付を含む計測API、Grok・Kimiはテキストの計測APIを優先する。端末内モードも同じ方針で事業者へ直接計測し、計測できない場合は概算へ切り替える。計測だけで回答生成・Files APIへの永続アップロードは行わない。入力が落ち着いて700ms後に計測し、結果だけを最大60秒キャッシュする。大容量・未対応形式・APIエラーでは概算と未計測件数を表示する。詳細画面を開いたときだけ `include_details: true` を追加し、`breakdown`（`message_tokens`, `quote_tokens`, `adjustment_tokens`, `files`）を取得する。`files` の各項目は `reference`, `name`, `tokens`（未計測はnull）, `method`, `reason` を持つ。本文・引用・添付の順の増分で内訳を求め、結合時の差や分割できない分を `adjustment_tokens` に残す。分割計測は30秒を目安に打ち切り、合計の計測値は維持する。詳細は開いた時点の入力を対象にし、取得失敗時は合計を残して再試行できる。請求額の確定値ではない |
| POST `/api/temporary_chat/heartbeat` | `thread_id`, `active` | 一時チャットの状態・期限情報 |
| GET `/c/<thread_id>/pdf` | 任意で `leaf_id` | スレッドのPDF用JSON。AndroidはネイティブA4へ描画して共有する |
| POST `/upload` | multipart/form-data、同名 `file` フィールドを必要数 | `filename`（先頭）, `filenames`（全件） |
| POST `/upload/init` | `{"filename":"...","size":<bytes>}` | `upload_id`, `chunk_size`。チャンクは既定10MiB単位 |
| POST `/upload/chunk` | multipart/form-data。`upload_id`, `index`, `total`, `chunk` | `received`, `total`, `index`, `chunks`。順序どおりのみ受理 |
| POST `/upload/complete` | `{"upload_id":"..."}` | 確定後の `filename`, `filenames` |
| GET/HEAD `/files/<filename>` | uploadの応答を使用 | 本人のファイル。Range対応はファイルの保存状態による |
| GET/HEAD `/files/thumb/<filename>` | 本人の画像 | WebPサムネイル。失敗時は元ファイルを明示的に取得してよい |
| GET `/api/storage` | なし | 現行の容量使用量・制限情報 |
| GET `/api/files` | `limit`, `offset`, `sort`, `q`, `favorites_only` | 本人のファイルライブラリ（`files`, `total`, `has_more`） |
| POST `/api/files/favorite` | `filepath` | お気に入りの切り替え |
| POST `/api/files/rename` | `filepath`, `filename` | 表示名の変更 |
| POST `/api/files/delete` | `filenames`（配列） | 本人のファイルを削除 |
| GET `/api/files/usage` | `filepath` | そのファイルを添付したチャット（最大100件、`chats`, `has_more`） |
| POST `/transcribe` | `file`（録音）、`llm_model` | マイクの文字起こし（設定の方式に従いSTT APIまたはLLM、`transcript` または `error`） |
| POST `/sts` | `file`（録音）、`model`、`thread_id`、`sts_voice`、`sts_speed`、`sts_rate_in`、`sts_rate_out`、`sts_thinking_level`、`sts_include_thoughts`、`sts_reasoning_effort` | gpt-transcribe／gpt-live-transcribe／grok-voice-transcribe-2.0-file／Realtime Whisperの音声ドック（Webと同じく録音してから送る）。スレッドの所有者を検証し、NDJSON（`audio_delta`、`input_delta`、`transcript_delta`、`final`）または同期応答のJSONを返す |
| POST `/api/settings/apply-ai-prompt` | `prompt`, `model`, `conversation` | `/settings` のAI設定変更（`mode`: inspect／更新、`current` または `applied`） |
| GET `/api/skills` | なし | 本人のSkill配列（トップレベルJSON配列）。旧 `/api/gems` も同じ処理で、旧形式の `fixed_prompts` / `default_model` を返す |
| POST `/api/skills` | `name`, `description`, `instruction` | 作成したSkill。旧 `/api/gems` は `fixed_prompts` / `default_model` も受理する |
| GET/PUT/DELETE `/api/skills/<uuid>` | PUTは作成と同じ項目 | 取得・更新・削除。所有者のみ。旧 `/api/gems/<uuid>` も同じ処理 |
| GET `/api/mobile/v1/preferences` | なし | 管理者か（`is_admin`）、Google／Minashinの連携状態（`google_linked`／`minashin_linked`）、E2EE移行状況、既定モデル／Vision、ツール既定値、Gemini無料枠の既定値・前回値（`default_gemini_free_tier`／`last_gemini_free_tier`）、Enter送信、ライト／Liquid Glass、テーマ、プロンプトバー、STT、LLM文字起こしプロンプトと既定文面、システムプロンプト、全体システムプロンプトの実効値と状態、自動注入システムプロンプト（`auto_system_prompt_notices_config`）、デバッグ設定、サーバー調査ログの同意（`enable_server_diagnostic_log`: boolean、既定false、同じアカウントのWeb・Androidで共有）、前回設定、2FA状態、この端末のセッション情報。APIキー（`openai_key` など、`gemini_key`／`gemini_free_key`、`gemini_vertex_credentials_json`、`model_api_keys` の値）はWeb `/api/settings` と同じく設定済みなら `********` だけを返し、平文は返さない。Gemini接続方式、Vertex Project／Location、Google Cloud Projectは平文 |
| PUT `/api/mobile/v1/preferences` | GETと同じフィールド。`enable_server_diagnostic_log` はbooleanだけを受け付け、他の型は400。省略時は変更せず、falseへの変更時は未送信のサーバー調査ログも削除する。`prompt_bar_mode`（normal／compact／minimal）、`system_prompt`、`stt_model`、`mic_transcribe_mode`、`llm_transcribe_prompt`、`auto_system_prompt_notices_config`、`passkey_only_login`、APIキー類など。APIキーは `********` を送ると保存済みの値を保持し、空文字で削除する（Webと同じ）。長さの上限とVertex JSONの検証もWebと同じ。`last_skill_uuid`（null で解除。旧 `last_gem_uuid` も受理）と `thread_id` で、Webの `saveThreadSkillUuid` と同じくそのチャットのSkillを保存する（`thread_id` がなければアカウントの値。他人のSkillは403 `invalid_skill`） | 更新後の設定。パスワード・E2EE切替などの未知キーは無視する |
| GET `/api/feedback`、POST `/api/feedback` | POSTは `title`, `message`。端末の操作ログがオフでも、サーバー調査ログへの同意が有効なら `entries: []` の `client_logs` を送り、本人のサーバー調査ログだけを添付できる。受信時は許可項目を検証し、保存した総件数を追加フィールド `logs_count` で返す（旧クライアントは無視できる）。同意・機密除外・保存期限は [ログの収集と保存](LOGGING.md) を参照。「ログの収集を強化」がオンのときは `client_logs`（`client`、`version`、`window_seconds`、`entries[]`）も送る。「現在開いているチャットのコピーを送信する」を選んだときは `chat_copy`（`client`、`version`、`thread_id`）も送る（1.44.0以降）。1.45.0以降は、端末がチャットを持つとき（サーバー不使用モード）に端末の `GET /api/threads/<id>` の応答を `thread`、端末キャッシュのチャットを `offline_cache`、チャットIDを含む端末の設定を `client_state`、未送信の診断ログのうちチャットIDを含むものを `diagnostics`、端末だけにある添付の件数を `device_files` として加える | 本人のフィードバック一覧と送信。応答に `feedback_id` を含む。サーバーはフィードバックごとに `feedback/<ID>/` を作り、件名・本文・送信者・クライアント・状態を `feedback.json` に保存する。`client_logs` を受け取ると応答に `logs_saved` を含め、`feedback/<ID>/logs/activity.jsonl` に保存する（1行目は受信情報、1件64KB・合計約3.5MBまで、ファイルは新しい500件まで）。`chat_copy` を受け取ると応答に `chat_copy_saved` を含め、チャットIDから辿れる記録（復号したチャットとメッセージ、Batch処理、遅延計測、同期記録、添付のキャッシュ状態、使用したSkill、Redisの状態、一時チャットの状態、サーバーのログ・Android診断ログ・ほかのフィードバックの操作ログの該当行）と端末から届いた内容を `feedback/<公開ID>/chat.jsonl` に、復号した添付ファイルを `feedback/<公開ID>/chat.files/` に保存する（記録は256MB、添付は1件のコピーあたり1GiBまで、ディスクの空きが2GiBを下回る添付は保存しない、コピーは新しい200件・合計3GiBまで。アカウント削除時はフィードバックのディレクトリごと削除）。POSTの応答の `public_id` が公開IDで（`feedback_id` は従来の数値のIDを引き続き返す）、GETの各項目にも `public_id` が付く（1.51.1以降。アプリは「あなたのフィードバック」に表示する）。1.58.0以降のアプリは `GET /api/feedback?all=1` で取得し、応答の `is_admin` が真なら全利用者のフィードバック（`user_id`、`agent_name`、`handled_by`、保存先の `log_file`・`chat_file`・`image_dir` を含む）を「管理者: すべてのフィードバック」に表示する（管理者以外は本人の分だけ） |
| DELETE `/api/feedback/<id>` | なし | `<id>` はフィードバックの公開ID（`public_id`。12桁の小文字16進のランダムな文字列。1.51.1以降。それ以前のアプリが送る従来の数値のIDも受け付ける）。本人のフィードバックを削除し（1.47.0以降）、サーバーの `feedback/<公開ID>/`（情報・操作ログ・チャットのコピー）も削除する。本人以外のフィードバックは404（管理者は全員の分を削除できる。1.58.0以降、Androidのトークンでも同じ） |
| POST `/api/feedback/<id>/update` | `status`（`new`／`in_review`／`replied`／`rejected`／`resolved`／`resolved_unreleased`）、`admin_reply` | 1.58.0以降。管理者だけ（ほかは403）。状態と返信を保存し、状態 `resolved_unreleased` は修正済み・未公開（表示ラベルは `resolved（non-released）`、Android 1.67.3以降で選択可能）を表す。`handled_by` に管理者のユーザー名を記録する。`admin_reply` が前回と異なれば返信の履歴にも追加する（1.65.0以降のアプリは `status` だけを送り（1.66.0以降のボタン名は「状態を保存」）、返信は下の `/replies` で送る）。応答は `status: "ok"` |
| POST `/api/feedback/<id>/replies` | `message`（必須、10万文字まで）、`client`、`version`。返信フォームの「直近1時間の操作ログを一緒に送信する」をチェックしたときだけ `client_logs`（`/api/feedback` と同じ形式） | 1.65.0以降。フィードバックに返信する。本人のフィードバックには本人が、すべてのフィードバックには管理者が返信できる（ほかは404）。管理者の返信は `role: "admin"` として記録し、`admin_reply`（最新の管理者の返信）と `handled_by` も更新する。送信者の返信は `role: "user"` として記録し、状態が `replied`／`resolved`／`resolved_unreleased`／`rejected` なら `new` に戻す。`client_logs` は `feedback/<公開ID>/logs/reply-<返信ID>.jsonl` に保存する（1行目の受信情報に `reply_id`）。応答は `status`、`reply_id`、`feedback_status`、`client_logs` を送ったときは `logs_saved` と `logs_count`（保存件数）。GET `/api/feedback` の各項目には `replies`（古い順。`id`、`role`、`message`、`created_at`、`image_count`。管理者には `author` と保存先の `log_file`・`image_dir` も）が付く。履歴ができる前に保存された `admin_reply` は最初の返信として扱う `chat_copy` を任意に指定すると返信ごとのチャットコピーを保存し、応答の `chat_copy_saved` で成否を返す。保存先は `reply-<返信ID>-chat.jsonl` と `reply-<返信ID>-chat.files/` で、初回のコピーを上書きしない。管理者向け返信情報には保存先の `chat_file` も付く。 |
| POST `/api/feedback/<public_id>/chat_files` | multipartの `file` と `ref`（端末の参照 `local/…`） | 1.45.0以降。`chat_copy` を送ったフィードバックの送信から1時間以内に、端末だけにある添付を1件ずつ送る。チャットのコピーの `.chat.files/` に保存し、`kind: "file"`・`source: "device"` の行を追記する。応答は `saved`、`status`。本人のフィードバックで、コピーがあるときだけ受け付ける（ほかは404、期限切れは409、500件を超えると429）。任意の multipart `reply_id` を付けると、その返信の作成者だけが返信のコピーへ追加でき、期限は返信の作成から1時間。初回・返信のコピーは保存数・総容量の上限を共有する。 |
| POST `/api/feedback/<public_id>/replies/<返信ID>/images` | multipartの `images`（1〜4件。複数可） | 1.66.0以降。返信を送った直後（返信から1時間以内）に、その返信に添付する画像を送る。返信を書いた本人だけ（ほかは404）。制限・形式・エラーは下の `/images` と同じで、返信ごとに4枚まで。`feedback/<公開ID>/images/reply-<返信ID>/` に保存し、`feedback.json` の `replies[].images` に記録する |
| POST `/api/feedback/<public_id>/images` | multipartの `images`（1〜4件。複数可） | 1.52.0以降。フィードバックを送った直後（送信から1時間以内）に、添付する画像を送る。1枚5MBまで、全体で4枚まで。種類はファイルの先頭で判定し、PNG・JPEG・WebP・GIFだけ受け付ける。`feedback/<公開ID>/images/` に `01.png` のように保存し、`feedback.json` の `images` に記録する。応答は `saved`（今回保存した枚数）、`images`（合計）。本人のフィードバックだけ（ほかは404、期限切れは409、枚数超過・画像なしは400、5MB超は413、非対応の形式は415）。GET `/api/feedback` の各項目には `image_count` が付く |
| GET `/api/mcp/servers` | なし | 登録済みMCPサーバーの名前・有効状態・接続状態。秘密は含まない |
| PUT `/api/mcp/servers/<id>` | `{ "enabled": true/false }` のみ | 本人のMCPサーバーの有効切替。Bearer／OAuth秘密の更新は403 |
| POST `/api/mcp/servers` | `name`, `url`, `auth_type: "none"`, `description` | 認証なしのカスタムサーバーを登録し、接続テストの結果を返す。`auth_type` が `none` 以外、または `bearer_token` を含む場合は403 |
| POST `/api/mcp/servers/<id>/test`、GET `/api/mcp/servers/<id>/tools`、DELETE `/api/mcp/servers/<id>` | なし | 接続テスト、ツール一覧（読み取り／変更の分類付き）、カスタムサーバーの削除。本人のサーバーのみ |
| POST `/api/mobile/v1/reauth/options` | `{}` | 使える本人確認の方法（`password`／`totp`／`passkey`）とパスキーのWebAuthnオプション。方法がないアカウントは、発行10分以内のトークンなら確認済みになる |
| POST `/api/mobile/v1/reauth` | `method` と `password`／`code`／`credential` | この端末のトークンを10分間「本人確認済み」にする。失敗は401 `invalid_credentials` |
| POST `/api/mobile/v1/account/credentials` | `new_username`、`new_password` | ユーザー名（3〜80文字、使用中は409）とパスワード（8〜256文字、本人確認が必要。ほかの端末とWebのセッションは失効） |
| POST `/api/mobile/v1/account/easy-login` | `minutes`（1〜120）または `cancel: true` | 一時パスワードの発行（本人確認が必要）または取消し |
| POST `/api/mobile/v1/account/delete` | `{}` | アカウント削除（本人確認が必要。管理者は403） |
| GET `/api/mobile/v1/sessions`、POST `/api/mobile/v1/sessions/revoke`・`revoke_others`・`revoke_all` | `revoke` は `id` | ログインセッションの一覧（`is_current` はこの端末）と失効。`revoke_all` は本人確認が必要 |
| POST `/api/mobile/v1/security/2fa/disable` | `{}` | TOTPとすべてのパスキーを削除（Webの「Disable 2FA」。本人確認が必要） |
| POST `/api/mobile/v1/security/e2ee` | `enabled` | 値が変わる場合に暗号化の移行を開始し、Webと同じメッセージを返す。進捗は設定の `migration_status`／`migration_progress` |
| GET `/api/encryption_scan` | `thread_id`（任意） | Webと同じ暗号化スキャン結果 |
| POST `/api/account/unlink_google`、`/api/account/unlink_minashin` | `{}` | 連携の解除（本人確認が必要） |
| POST `/api/mobile/v1/account/link/<google|minashin>/start` | `{}` | 本人確認のあと、10分間・1回だけ使える `path`（`/android/link/<provider>?grant=…`）を返す。アプリはこれをCustom Tabで開く。開いただけでは連携せず、連携先のユーザー名を示す確認ページ（CSRFトークン付きのPOSTフォーム）が出て、利用者が続行したときに1回限りの `grant` を使ってプロバイダーの認証へ進む。その後、既存のネイティブOAuthコールバックが検証済みのIDをこのユーザーに連携して `/android/auth/callback?linked=<provider>`（失敗時は `error=<provider>_already_linked` など）へ戻す。同じブラウザーで後からネイティブログインを始めると、未完了の連携は破棄される |
| POST `/api/account/export`、GET `/api/account/export/latest`、GET `/api/account/transfer/<job_id>`、POST `/api/account/transfer/<job_id>/cancel`、GET `/api/account/export/<job_id>/download` | Webと同じ | アカウントデータのエクスポート。作成とダウンロードは本人確認が必要 |
| POST `/api/account/import/upload/*`、POST `/api/account/import` | Webと同じ（`categories`、`selected_files`、`restore_inplace`、`confirm_settings`、`job_id`） | 設定画面からのインポート。初回設定の完了後は本人確認が必要 |
| POST `/api/account/dedupe/preview`・`execute` | `{}` | 重複データの確認と修復 |
| GET `/api/gemini/batch/status` | なし | Provider状態を更新し、完了・実行中Batchを返す |
| GET `/api/batch/jobs` | なし | 本人のBatch履歴（最大500件） |
| POST `/api/batch/jobs/<job_id>/cancel` | `{}` | 本人の実行中Batchを停止 |
| DELETE `/api/batch/jobs/<job_id>` | なし | 本人の終了済みBatch履歴を削除 |
| POST `/api/mcp/chat/<job_id>/decision` | `decision`（`allow` / `deny`） | 本人の実行中チャットで要求された変更系MCPツールを今回だけ許可または拒否 |

IDは文字列として扱います。古い履歴の数値IDを受け取る場合もあります。`limit` は最大200。`before_id` を使って古いメッセージをページングし、初期表示で全履歴を要求しないでください。

分岐元情報は同期のチャットメタデータ `branch_origin` でも送受信します。端末だけの分岐元は `thread_client_uuid`・`message_client_uuid` で同期後のIDを解決します。同期メッセージは `prompt_options` を保持します。回答の `search_used: true` は検索実行済みの印として `thought_data` の同名フィールドへ保存し、Web・Androidとも履歴の回答に「Search complete」を表示します。思考本文がない回答でも保存され、省略した旧クライアントは従来どおり扱います。削除済みの本人所有ファイルは `missing_files` に列挙すると参照を残して同期できます。端末だけで欠損したファイルは `missing_local_files: [{reference: "local/...", attached: true/false}]` を送り、サーバーが本人の名前空間の欠損参照へ置き換えます。

### 4.1 送信JSONの最小例

```json
{
  "thread_id":"<作成済みスレッドID>",
  "model":"<通常チャット対応の有効なモデルID>",
  "message":"こんにちは",
  "client_request_id":"<送信操作ごとに生成したUUID>",
  "image_urls":[]
}
```

引用して送るときは `quote_text` に選択した文字列を入れ、引用元が保存済みのメッセージならそのIDを `quote_message_id` に入れます。サーバーはそのメッセージの発言者と、会話の経路上の通し番号を、自動注入システムプロンプトの項目 `quote_source`（Web・Androidの設定で確認・オフ・編集できる）に従って引用の先頭へ付けてモデルへ渡します。IDが不明・別スレッドのときは何も付けません（任意のフィールドで、省略しても従来どおり動作します）。

`model` は省略できません。`/me` の `models` から `selectable: true` のモデルだけを選び、`mode` に応じた入力と `capabilities` に含まれる設定だけを表示します。ネイティブ対象は `chat`、`image`、`video`、`ocr`、`tts`、`transcription`、`agent`、`embedding`、会話型の `realtime_audio` とLyriaの `music` です（Lyria 3とEmbeddingは `/chat_stream`、Lyria RealTimeは音楽セッションAPI）。`realtime_audio` は認証済みサーバーセッションを介してOpenAI／Grok／Gemini Liveを入力欄の音声ドックまたはRealtimeスタジオで利用します。gpt-transcribe／gpt-live-transcribe／Realtime WhisperはWebと同じく、音声ドックで録音してから `/sts` へ送ります。既存のモデル用APIキーがない場合は400と `code: api_key_missing` 等が返るため、Webの設定を案内します。

`skill_uuid`（旧 `gem_uuid` も可）を付けると、そのSkillの指示が回答生成に適用されます。`/api/skills` が返す本人の `uuid` だけを使い、他ユーザーのSkillを指定しないでください。現在のスレッドで利用者が最後に選んだSkillは、スレッド取得応答の `last_skill_uuid`（旧 `last_gem_uuid` も返る）で確認できます。モデルが `use_skill` で読み込んだだけのSkillは、入力欄の選択状態には反映しません。

`enable_skills`（boolean、省略時はtrue）は、そのプロンプトでスキル全体を使うかどうかです。trueなら利用者のSkill一覧（名前と短い説明）を最初から自動注入システムプロンプトへ渡し、ツール対応モデルでは `use_skill` を付与します。falseなら一覧の注入とツールの付与を行いません。Web版・Android版ともプロンプトバーのSkillsスイッチで切り替え、選択状態はプロンプトごとの `prompt_options.enable_skills` に記録します。

対応モデルでは `batch_mode: true` を付けるとProviderのBatch APIへ投入します。Androidは30秒間隔で実行中ジョブを確認し、通知権限がある端末では終了時にシステム通知を表示します。`enable_python` と `enable_mcp` は通常チャットの構造化ツールイベントを有効にしますが、秘密設定は返しません。

Androidでは、履歴ドロワーの「バブルで開く」からバブルを利用できます。Android 17以上は通知バブルではなく、`resizeableActivity` / `allowEmbedded` を備えたアプリをLauncherのアイコン長押しからユーザーがアプリバブルに追加する仕様のため、その手順を表示します。Launcherの入口である `MainActivity` には `documentLaunchMode="always"` を付けません（ホームから開くたびに別タスクが作られるため）。Android 10〜16では現在選択中のチャットを会話通知・バブル通知・会話ショートカットで登録し、バブルを展開すると `documentLaunchMode="always"` を持つバブル専用の `ChatBubbleActivity`（`MainActivity` の派生）を表示します。Android 8・9では通常通知として動作します。Android 13以上で通知権限が未許可の場合は権限要求を行い、Android 10〜16でOSのバブル設定が無効な場合はAI Playgroundの通知設定を開きます。バブルを閉じた状態でのストリーミング継続や常駐Serviceは対象外です。

`thread_id` を省略すると送信時にスレッドを作成できます。ただし再送と画面状態の管理を簡単にするため、初期実装では先にスレッドを作ってIDを保存する方法が扱いやすいです。

`client_request_id` は8〜64文字の英数字・`_`・`-`。UUID文字列を使用できます。利用者の同じ送信操作の再試行では同じIDを維持します。409 `code: request_already_accepted` が返れば応答中の `thread_id` と `job_id` で履歴確認・再接続します。425 `submission_in_progress` なら短く待ちます。冪等情報は永久保存ではないため、長時間後の自動再送はせず履歴を照合してください。

通常の `message` は最大500,000文字。空のメッセージは有効な添付がある場合のみ認められます。通常API全体の本文上限等も別途適用されます。返信は `parent_id` の木構造で分岐します。通常送信は現在の表示経路の末端IDを `parent_id` に渡し、編集・再生成は編集対象メッセージの親IDを `parent_id` に、`parent_id_explicit: true` を付けて送ります（最初のメッセージを編集するときは `parent_id` を `null` にします）。他のスレッドのメッセージIDを送らないでください。

### 4.2 添付

1. AndroidのStorage Access Framework／Photo Picker／カメラで選択・撮影したURIを開く。
2. URIのバイト列を `/upload` の `file` パートとして送る。端末内のパス文字列を送る方式ではない。選択中は端末側で総バイト数から進捗率を計算して表示し、キャンセル操作で転送を中断できる。画像はアップロード前に、一般設定の圧縮設定（有効・最大サイズMB・最大辺px・出力形式・形式のみ変換）に従って端末内で縮小・再エンコードする。GIFはアニメーション維持のため対象外とする。
3. 8MiBを超える添付は `/upload/init` → `/upload/chunk`（応答の `chunk_size` 単位）→ `/upload/complete` の順で送る。チャンクは順序どおりに送り、`409` のときは履歴を照合してやり直す。中断したチャンクセッションはサーバー側で期限切れ回収される。
4. 応答 `filenames` の相対参照をチャットの `image_urls` に入れる。これは画像以外の対応ファイルにも使う既存のフィールド名。
5. 表示時は同一サーバーの `/files/<参照>` にBearerを付ける。パスの各要素をURLエンコードする。
6. 画像は `/files/thumb/<参照>` のWebPサムネイルでメッセージ内にプレビューする。画像以外はMIME・拡張子に応じた種別ラベルを付け、外部アプリで開く。

既定の最大添付数は30、単発アップロードは1ファイル64MiBまで。上限はサーバー設定が優先です。

AIが返した外部画像URL、リダイレクト先、任意リンクにはAndroidトークンを付けません。認証付きHTTPクライアントを全画像ロードのグローバル既定にしないでください。

## 5. ストリーミング・切断復帰

`/chat_stream` と `/chat_stream_resume` の形式は `application/x-ndjson`。UTF-8のJSONオブジェクトを改行で区切ります。SSEの `data:`、`event:`、`[DONE]` を前提にした実装は使用できません。

生成イベントがない間は約15秒ごとに空行を送ります。空行は回答の内容・完了イベントとして扱わず読み飛ばします。配信は通知がなくても開始から600秒で終了し、切断・終了時にはRedisの購読を閉じます。`done`／`error` なしの切断は、既存の履歴照合・再接続の対象です。

```text
{"type":"thread_id","content":"abc123"}
{"type":"job_id","content":"job_..."}
{"type":"status","content":"..."}
{"type":"content","content":"こんにちは"}
{"type":"content","content":"。"}
{"type":"done","content":"..."}
```

これは通常テキストの説明例です。`content` はイベントによって文字列・オブジェクト等が変わる可能性があります。

| type | 処理 |
|---|---|
| `thread_id` / `job_id` | 受信直後に現在の送信操作へ紐付けて保存 |
| `status` | 進行状況表示を更新 |
| `thought` | 思考表示領域に追記。アシスタント本文と分ける |
| `content` | 通常テキストモデルでは本文を追記 |
| `python` | `content` オブジェクトの `id` ごとに `code`・`output` を統合して黄色の実行カードを表示。任意の `images` は保存済み画像参照の配列で、未対応クライアントは無視できる |
| `done` | ストリーム完了。その後GETで保存済み履歴を取得し表示を確定 |
| `error` | 生成エラーとして終了。保存済みのエラーメッセージも履歴から確認 |
| その他 | 未知のtypeだけを理由に落とさない。画像・検索・ツール等は対応UIを追加するまで安全に扱う |

Pythonの実行履歴は保存済み回答の `pyexec` コードフェンス内に `code`・`output`・任意の `images` を持つJSONとして保持します。サーバー経由と直接通信の両方で、回答下の「Python」からコード・出力・途中画像を確認できます。Pythonが生成した画像へのダウンロードリンクは本文内の画像表示に変換し、PDFなどのファイルリンクや外部リンク・コード内の記述は維持します。最後に画像を出力した実行の画像は、本文にリンクがないものをすべて「Pythonの最後の実行画像」として表示します。旧形式の回答も、本文中の実行順に沿って各画像を直前のPython実行に対応付けます。直接通信のOpenAI画像出力は、コンテナ内ファイル・HTTPの画像URL・Base64の画像データURLを扱います。

ネットワークの読み取り1回がJSONの1件とは限りません。複数行がまとめて届くことも、1行や日本語のUTF-8が分割されることもあります。バイトからテキストへの復号と改行バッファを使い、1行が完成してからJSONを解析します。

通常APIは接続15秒・読み取り30秒、生成ストリームは無通信の読み取り待ちを660秒とする例を後述します。ストリームはUIからキャンセル可能にし、`done/error` のないEOFを成功と扱わないでください。現行サーバーに一定周期のheartbeat送信保証はありません。CDNの無通信タイムアウトはApacheの設定だけでは延長できません。

### 5.1 切断した場合

1. 同じpromptを新しいrequest IDで即再送しない。
2. `GET /api/threads/<id>?limit=50` を実行し、保存済みメッセージと `pending_job` を確認する。
3. pendingのjobがあれば `/chat_stream_resume` を呼ぶ。
4. resumeは先に蓄積済み本文・思考を返す。そのため、その生成についての仮表示バッファをクリアしてから再接続内容を取り込む。既存表示にそのまま追記すると重複する。
5. resumeが404 `no pending job` / `job mismatch` なら履歴を再取得して終了状態を確認する。

ストリームには完全なイベント連番・exactly-once保証がありません。競合による重複等があり得るため、完了後のDB履歴を表示の正本にします。アプリ停止中もRQでの生成が続く場合があります。

Android 1.49.0以降、回答の生成・受信中（画面の `streaming` の間）は、接続先やモードに関係なく `GenerationService`（`dataSync` のフォアグラウンドサービス、低重要度の通知「回答を生成中」）と、最長60分の `PARTIAL_WAKE_LOCK` でアプリを動かし続けます。他のアプリへ移る、画面を消すなどでアプリを離れても、受信と端末での生成は止まりません。戻ったときは、離れていたのが30秒以上で、かつ次のどちらかに当たる場合だけ、受付済み（job IDあり）の回答へ `/chat_stream_resume` でつなぎ直します：離れている間にサービスが止まった・拒否された、または最後のイベントから30秒以上なにも届いていない。

Android 1.50.0以降、アプリを離れている間に回答の生成が終わると（送信した回答と、`/chat_stream_resume` でつなぎ直した回答）、`AnswerNotifications.kt` が通知チャンネル「回答の完了」に「回答が完了しました」を出します。`error` イベントで終わった場合や送信に失敗した場合は「回答の生成でエラーが発生しました」です。本文はチャットのタイトルだけで、回答の内容は載せません。利用者が停止した場合、Batchの送信、アプリを開いている間は通知しません。アプリが前面に戻ると通知を消します。

添付の送信・分割送信・完了処理は、通常の取得とは別の接続プールと通信キューを使います。応答の読み取りは最大120秒、通信全体は最大180秒で打ち切り、更新処理を自動再送しません。端末で本文の書き込みが終わっていても、回線やプロキシからサーバーへの転送と保存の完了を待つ場合があります。

DNS失敗時の補助は `data/NetworkDns.kt` で共通化しています。通常は端末のDNSを使い、名前解決が失敗または空の応答だったときだけ、公式サーバー・対応AI API・GitHub配布先をCloudflareのDNS over HTTPSへ問い合わせ、失敗または空の応答の場合はGoogleのDNS over HTTPSへ切り替えます。DNS用HTTPSは認証情報やCookieを持たず、固定のIPv4・IPv6アドレスから接続し、接続先ホスト名と証明書を検証します。各補助先の問い合わせは最大5秒で打ち切ります。補助通信にはHTTP/1.1を使います。画面が前面のときだけ、使用開始を共通のアプリ内トーストで通知します。バックグラウンドでは通知せず、復帰時にもバックグラウンドの通知を再表示しません。並行処理の通知は30秒に1回までで、バックグラウンドの補助通信はこの間隔に影響しません。セルフホスト先や任意の外部サイトは補助対象外です。詳しくは [接続モードの説明](../android/docs/CONNECTION_MODES.md#dns補助) を参照してください。

### 5.2 サーバー不使用モード・アカウントなしで開始（Android 1.38.0以降）

端末だけで回答を生成する2つの使い方があります。どちらも画面はサーバー利用時と同じで、`data/local/LocalChatBackend.kt` が `/api/threads`、`/api/threads/<id>`、`/chat_stream` などの同じパスに、サーバーと同じJSON形で端末から応答します。

- **アカウントなしで開始**：ログイン画面の「サーバーを使わずに始める」。Playgroundサーバーには一切接続しません（接続状態の監視・Batchの確認も行いません）。モデル一覧、自動注入プロンプト、Coding Modeの指示文は、サーバーから生成して同梱した `assets/serverless-defaults.json`（`android/ci/sync-serverless-defaults.py --check` で検査）を使います。
- **サーバー不使用モード**：ログイン中のアカウントのまま、設定の「接続」カードで切り替えます（アカウントとサーバーの組ごとに保存）。チャットの一覧・履歴・操作はサーバーのものを使い、回答の生成だけを端末で行います（1.41.0以降）。生成に使う履歴は、`GET /api/threads/<id>` を新しい順に `before_id` で遡り、親までの祖先が揃った時点で読み込みを止めます。完成した質問と回答は、同期API（`POST /api/mobile/v1/sync/push`、親はサーバーのメッセージID）でアカウントへ保存します。設定・Skill・MCP・アカウント操作などはこれまでどおりサーバーへ送ります。システムプロンプトは、サーバーから取得した設定（`global_system_prompt_effective`、`auto_system_prompt_notices_config` など）を端末に保存して組み立てます。

共通の仕様:

- 事業者APIへの接続は `data/direct/DirectHttp.kt` の専用クライアントで、許可したAPIホスト（Google Generative Language／Vertex、OpenAI、Anthropic、xAI、DeepSeek、Moonshot、Mistral、Z.AI、Ideogram）だけにhttpsで送ります。Cookieなし、リダイレクトなし、ログ出力なしです。Anthropicへは、サーバー以外からの呼び出しで必要な `anthropic-dangerous-direct-browser-access` ヘッダーを付けます。
- 直接通信でSSLエラーが起きた場合は、待機中の接続を破棄し、「安全な通信が中断されました。回答を再生成してください。」と表示します。受信済みの本文・思考は保持します。要求が事業者へ届いている可能性があるため自動再送はせず、手動の再生成で新しい接続を使います。証明書検証は維持します。
- Geminiの直接送信で回答本文が無いまま終了した場合は、事業者が返した `finishReason`（引用・安全・出力上限など）に応じた説明を表示します。引用（`RECITATION`）で音声の書き起こしが中止されたときは、範囲を分けるか音声の文字起こし向けのモデルを使う案内を表示し、同じ要求の自動再送は行いません。
- APIキーは端末のAndroid Keystoreで暗号化して保存し（チャットとは別の鍵）、画面にはサーバーと同じマスク（`********`）だけを返します。モデル別キー → プロバイダ別キーの順に選ぶのはサーバーと同じです。Geminiのプロンプトバーで「無料枠」がオン（`gemini_free_tier`）のときは `gemini_free_key` だけを使い、モデル別キー・有料枠キー・サーバーの管理者用フォールバックキーへは戻しません。サーバーの管理者用フォールバックキーは使いません。
- システムプロンプトはサーバーの組み立て順（Skillの指示と `skills` 通知 → 運営の全体指示または現在時刻 → 利用者の指示 → チャット固有の指示 → Coding Mode → 自動注入）を `data/direct/SystemPromptBuilder.kt` に移植しています。
- サーバー不使用モードのSkillsは、Gemini／OpenAI Responses／Anthropic／Chat Completionsの各直接送信で `use_skill` を使います。BatchとOpenAI Search APIは1回のリクエストでツール結果を返せないため、Skillの指示全文をプロンプトへ同梱します。
- 添付は端末に暗号化して保存し、メッセージには `local/<uuid>.<ext>` の参照を記録します（サーバーの `uid/ファイル名` 参照とは重なりません）。画像・PDFはそのまま、DOCX・XLSX・テキストは端末でテキスト化して送ります。
- 対応するモデル：Gemini（テキスト・画像生成。設定でVertex AIを選び、端末にサービスアカウントJSONがある場合はVertex AIへJWTで認証して送信）、OpenAI（Responses API、検索モデルはChat Completions）、Anthropic、xAI（OpenAI互換Responses）、DeepSeek、Kimi、Mistral、Z.AI GLM（チャット・画像入力対応モデル。DeepSeekはSearch有効時に公式Search API `/v1/tools/search` を使い、検索結果と出典を回答へ反映）。1.40.0以降は、画像生成（GPT Imageは2.5以前が `image_generation` ツール、2.6が `/v1/images/generations|edits`、Grok Imagineは `/v1/images/generations|edits`、Ideogramは `/v2/image/generate/*` と、4.5の画像編集（Precise Edit）に使う `/v2/image/precise-edit/ideogram-4-5`、全Ideogramモデルで選べる背景削除の `/v2/image/remove-background/ideogram-1`）、音声合成（OpenAI `audio/speech`、xAI `/v1/tts`、Google Cloud Text-to-Speech、Gemini TTSはPCMをWAVに変換）、文字起こしモデル（OpenAI `audio/transcriptions`）、動画生成（Veoは `predictLongRunning` を5秒ごと、Grok Imagine videoは2秒ごとに確認）にも対応します。Gemini APIキーでの送信では、動画と20MBを超える添付をサーバーと同じくFiles APIへアップロードし（2秒ごとに最大120秒、`ACTIVE` になるまで確認）、`fileData` で参照します。生成物は端末に保存し、回答の添付として表示します。動画のダウンロードでは、APIキーを最初の事業者ホストにだけ送り、リダイレクト先には送りません。音声入力は、端末のOpenAI APIキーと設定の文字起こしモデルで文字起こしします。この2つのモードでは、音楽（Lyria）、Realtime、Batch、MCP、ファイル作成ツール、Coding Modeを端末から実行できません（Batchは送信時に「使えません」と返し、ほかのモデルは選択できません）。ログイン中のサーバー不使用モードでCoding Modeをオンにした送信は、サーバー側の設定で生成します。端末だけのチャットや未同期の回答がある場合、またはアカウントなしの場合は、接続・同期が必要であることを表示して送信を止めます。Pythonは事業者側の実行環境（Geminiのcode_execution、OpenAIのcode_interpreter）を使います。OpenAIでPythonをオンにして画像を添付したときは、画像をFiles APIへアップロードしてコード実行環境のファイルとして渡し、モデルが作った画像を回答に表示します。
- 回答の生成中は `GenerationService`（`dataSync` のフォアグラウンドサービス、低重要度の通知）でプロセスを保護し、他のアプリへ移ってもOSに終了されにくくします（5.1の末尾）。画像・動画（カタログのmodeが `image`／`video`）の回答は数分かかるため、`LocalChatBackend` が `/chat_stream` の開始から回答の保存・アカウントへの送信までの間も保護を取り、通知は「画像を生成中」「動画を生成中」になります。複数の保護は `GenerationTracker` で数えて最後の1件が終わるとサービスを止めます。Androidがフォアグラウンドサービスを拒否した場合も、アプリが開いている間は生成を続けます。通知権限が未許可でもサービスは動きますが通知は出ません。最近使ったアプリから消した場合は、画面と一緒にViewModelが破棄されるため生成は中断されます。
- 停止は通信の切断で行い、途中までの回答を保存します。生成中は数秒ごとに途中保存します。エラーはサーバーと同じ `chat_error` の囲みで回答として保存します。

##### 費用予想と使用量の保存

回答の `thought_data` のJSONには、従来の `text`・`search_used`・`pricing_input_tokens` に加え、省略可能な `pricing_calls` 配列を保存します。各要素はモデルAPIの1リクエストです。`model`、`created_at`、`input_tokens`、`output_tokens`、`thought_tokens`、`complete` を持ち、画像では `images`・`operation`・`quality`・`resolution` を使用します。本文・APIキー・リクエストIDは含めません。モデルと数量は送信時の記録を使い、現在のモデル選択には依存しません。

同じストリームのusageは累積値として更新し、ツール後の再送・再試行は別の呼び出しとして加算します。Responsesの再取得は生成回数に追加しません。入力・出力が取得できなかった通信は `complete: false` とし、費用は一部未算入として表示します。明示的に拒否された4xxの通信を課金済みと仮定しません。Thinkingは出力に含まれ、`tokens_thought` にも内訳として保存・表示します。出力料金に二重加算しません。

Android直接通信も同じ記録を暗号化チャット内に保存します。`POST /api/mobile/v1/sync/push` の各メッセージは省略可能な `pricing_calls` と `tokens_thought` を送れます。サーバーは列挙値・数値などの許可項目だけを取り込み、配列は最大1,024件まで保存し、超過分は未算入の記録を残します。これらは操作ログ・診断ログではなく、通常のチャット保存・同期の対象です。未知の項目を無視する旧クライアントと互換です。

Ideogramの選択可能な5モデルは、品質・速度・処理ごとの単価を実際の生成枚数へ掛けます。`speed` は `turbo`／`default`／`quality` だけを同期します。背景削除は専用API単価を使います。オブジェクト削除および2a／2.0のQualityは、公式表で確定単価が示されていないため、公表最安値を下限にして「以上・一部未算入」と表示します。既存の回答は保存された親プロンプトのオプションと画像から推定します。未保存の過去のAPI呼び出し回数やThinkingの正確な使用量は復元しません。

費用予想をタップして開くトークン詳細では、USDの概算の下に日本円換算を表示します。換算率は無料・キー不要の公開レート（欧州中央銀行の参考レートを返す `https://api.frankfurter.dev/v2/rates?base=USD&quotes=JPY`、失敗時は `https://cdn.jsdelivr.net/npm/@fawazahmed0/currency-api@latest/v1/currencies/usd.json`）をアプリから直接取得し、12時間端末内へキャッシュします（`data/JpyExchangeRate.kt`）。送るのはレート取得だけで、チャット・使用量・アカウント情報は送りません。取得できないときは「為替レートを取得できませんでした」と表示し、USDの概算はそのまま残します。Web版も同じ換算と文言で、レートは端末内（`localStorage`）に12時間キャッシュします。同じトークン詳細に「リクエスト内訳」を折りたたみで表示し、各API呼び出しのモデル・日付・入出力・キャッシュ読込／書込・ツール回数・画像枚数・USD／日本円・長文／Batch／Flex／履歴推定の別・未算入理由を、`CostEstimate.items` からWebと同じ文言で出します。

## 同期API（サーバー `server/routes_mobile_sync.py`、`sync_api_version: 1`）

サーバー不使用モードで端末に残っている回答（送信待ち）を、アカウントへ保存します（`data/sync/SyncEngine.kt`）。どちらもAndroid用Bearerだけで呼べ、WebのCookieでは使えません。

- `GET /api/mobile/v1/sync/changes?since=<epoch ms>&cursor=<n>`：`since` がなければ全チャット、あればその時刻以降に変わったチャットと、削除されたチャット（`tombstones`）を返します。1ページ200件で、`has_more` と `next_cursor` で続きを取得します。一時チャットとライブラリ用スレッドは含みません。端末は `server_time_ms` の2分前を次回の `since` にします（変更時刻はコミット前に記録されるため、重なりを持たせます）。各チャットの本文は既存の `GET /api/threads/<id>`（`limit=200`、`before_id` で遡る）で取得し、端末側で全件を比較してマージします。Android 1.41.0以降はこのAPIを使いません（1.38.0〜1.40.xの互換のためにサーバーに残しています）。
- `GET /api/threads/<id>` の各メッセージは、同期参照がある場合に `client_uuid`、ない場合に `null` を返します。本人・対象チャット・取得ページに属する参照だけを返します。AndroidはこのUUIDで端末の送信待ちメッセージと照合し、同期の返答より先に履歴へ現れたメッセージも1件として扱います。端末IDからサーバーIDへの対応と子の親参照を更新するため、後から同期応答が届いても重複しません。キャッシュの履歴は新たな送信の受領確認には使いません。
- `POST /api/mobile/v1/sync/push`：`threads[]`（`client_uuid`、公開ID `id`、設定、`meta_changed_at_ms`、`messages[]`）と `deleted_threads[]`（公開ID）、`deleted_messages[]`（メッセージID）を受け取ります。メッセージは `client_uuid` ごとに一度だけ保存され（サーバーのDBで一意）、再送しても重複しません。親はサーバーIDかUUIDで指定し、親から順に保存します。添付は先に `/upload`（大きいファイルは `/upload/init|chunk|complete`）で上げた自分の参照だけを受け付けます。1回あたり100メッセージ・8MBまで、E2EE設定に従って暗号化し、E2EEの切り替え中は409 `e2ee_migration_in_progress` を返します。チャットの設定（タイトル・ブックマーク・チャット固有の指示など）は、後から変更した側が優先されます。
- ユーザー発言の任意項目 `prompt_text` は、引用・時刻・画像名の補助情報を含む送信時テキストです（最大100万文字）。本文・引用との対応を `thought_data` の `prompt_source` / `prompt_quote` と一緒に保存し、E2EE設定に従って暗号化します。Thinking表示には使いません。`prompt_options.turn_time_notice` は送信時の時刻通知です。旧クライアントや既存履歴では省略でき、省略された過去の補助情報は生成し直しません。各ブランチの祖先だけを履歴として選び、本文・引用が変わった発言には保存済みテキストを適用しません。

- 変更の記録は別テーブル（`sync_thread_state`、`sync_message_ref`、`sync_tombstone`）に保存し、`thread`／`message` テーブルの形は変えません。SQLAlchemyの `after_flush` で記録し、ORMを通らない一括削除（メッセージ削除）は明示的に記録します。Webのサイドバー順（`updated_at`）は変えません。
- 端末側の扱い（1.41.0以降）：端末の保存領域は送信待ちだけを置きます。サーバーのチャットへの未送信メッセージ（サーバー上の親は `parent_server_id`）と、サーバーに届かないときに作った端末だけのチャット（`l_` + 32桁の16進数）です。画面には、未送信メッセージを `1900000000` + 端末の番号のIDで、サーバーの `GET /api/threads/<id>` の応答（オフライン時は端末キャッシュ）に重ねて表示します。送信は回答の完了直後（エラー・停止を含む）、アプリが前面に戻ったとき、接続が回復したとき、「今すぐ同期」で行い、サーバーが受け付けたものは端末から削除します。回答の完了直後の送信は最大3秒だけ待ち、終わらなければ回答を完了させて送信を裏で続けます。サーバーに届かないと分かっている間は待たずに完了します。サーバーに届かずに失敗した送信（通信エラー、5xx、408、429、暗号化の切り替え中）は、30秒から倍々に最大10分の間隔で自動的に再試行し、成功すると間隔を戻します。端末だけのチャットがサーバーに作られると、端末のIDをサーバーの公開IDへの別名として記録し、画面もサーバーのIDへ切り替えます。サーバー上の親が削除された未送信メッセージ（`parent_missing`）は破棄し、Webで削除されたチャット（`thread_not_found`）の未送信メッセージは新しいチャットとして送り直します。新しいチャットのタイトル（最初の質問から作る）は、メッセージの保存後に `PUT /api/threads/<id>/title` で設定します。容量超過などで送れなかった添付は本文だけ保存し、件数を「接続」カードに表示します。1.40.x以前に全件を取り込んだ端末は、更新後に送信済みのメッセージと添付を削除し、未送信のものだけを残します。
- 操作ログ（1.43.0以降、「ログの収集を強化」をオンにしたときだけ）：通信（種類・パス・状態・所要時間）、画面と状態の変化、タップの位置、アクティビティの切り替え、例外と診断ログの各段階、「メッセージとしてプレビュー」で受け取ったテキストの形式（1.56.3以降。MIMEタイプ・データの名前・文字数・記号の個数だけ）を、端末のアプリのデータ領域（`noBackupFilesDir/activity_log/events.jsonl`、キャッシュではない）に直近1時間ぶん記録し、フィードバック送信時に `client_logs` として送ります（1.65.0以降、フィードバックへの返信では、返信フォームのチェックを入れたときだけ送ります）。本文・回答・ファイルの中身・入力欄の文字は記録しません。別のアカウントでログインすると、前のアカウントの記録を削除します。Web版は同じ内容をブラウザーのlocalStorageに記録します（`static/js/activity_log.js`）。
- 診断ログ（1.41.33以降、管理者アカウントだけ）：処理の段階・所要時間・サイズ・MIME・状態の表示・例外名・エラー表示（1.41.35以降。サーバーやAI事業者が返した文言で、添付のファイル名を含むことがあります）と、回答・同期・チャットの読み込みが20秒動かないときのアプリのスレッドのスタックを端末のファイルに記録し、10秒ごとに `POST /api/mobile/v1/diagnostics`（`entries[]`、1回500件・1MBまで）で送ります。本文とファイルの中身は記録しません。ファイル名は、エラー表示に含まれる場合を除いて記録しません。利用者向けの説明は `android/docs/DIAGNOSTICS.md` にあります。サーバーは管理者以外を403で拒否し、受け取った1件を1行のJSONとしてアプリのディレクトリの `diagnostics/android-diagnostics.log`（20MBを超えると `.1` へ移す）に追記します。管理者でなくなった端末は記録を削除して送信を止めます。

#### APIキーの取り込み

`POST /api/mobile/v1/secrets/export` は、利用者本人のAPIキー（`openai_key`、`zai_key` など10種と `model_api_keys`）を返します。本人確認（`MOBILE_REAUTH_ENDPOINTS`、10分）が必要で、未確認なら403 `reauth_required` です。管理者用の環境変数キーは含めず、応答は保存されません（`Cache-Control: no-store`）。利用者ごとに1時間10回までです。

## 6. Androidプロジェクトの作成

### 6.1 開発環境

既存の `android/` をAndroid Studioで開きます。新しくEmpty Activityを作り直す必要はありません。固定applicationIdは `com.minashin1120.aiplayground` です。上書きインストールを維持するため変更しません。リポジトリのルートはFlask用、Gradleのルートは `android/` で、Actionsの定義だけはリポジトリ直下の `.github/workflows/` に置きます。

Android 8.0以上（minSdk 26）、compileSdk / targetSdk 36、JDK 17、AGP 8.13.0、Gradle 8.13、Kotlin 2.2.10、Compose BOM 2025.08.00を使用します。版の正本は `android/app/build.gradle.kts` と `android/build.gradle.kts`、Wrapperのpropertiesです。Gradle配布ZIPとWrapper JARはSHA-256を検証します。

主な通信・認可画面用の依存（すでに設定済み）：

```kotlin
dependencies {
    implementation("com.squareup.okhttp3:okhttp:5.3.0")
    implementation("androidx.browser:browser:1.9.0")
}
```

更新時は[OkHttp公式リポジトリ](https://github.com/lysine-dev/okhttp#releases)と[AndroidX Browserの公式リリース情報](https://developer.android.com/jetpack/androidx/releases/browser)で互換性を確認し、Actionsのテスト・lint・両APK構築を通します。動的バージョン指定は使いません。

### 6.2 Manifestとネットワーク

`AndroidManifest.xml` の既存manifest/applicationへ次の属性を統合します。下の断片で既存Activity定義を置き換えないでください。

```xml
<manifest xmlns:android="http://schemas.android.com/apk/res/android">
    <uses-permission android:name="android.permission.INTERNET" />
    <application
        android:usesCleartextTraffic="false"
        android:allowBackup="false"
        android:networkSecurityConfig="@xml/network_security_config">
        <!-- Android Studioが作成したActivity等をここに維持 -->
    </application>
</manifest>
```

`res/xml/network_security_config.xml`：

```xml
<?xml version="1.0" encoding="utf-8"?>
<network-security-config>
    <base-config cleartextTrafficPermitted="false">
        <trust-anchors>
            <certificates src="system" />
        </trust-anchors>
    </base-config>
</network-security-config>
```

証明書やホスト名検証を無効化しません。開発機の独自CAが必要ならdebug用設定に限定し、releaseから除外します。ネットワーク設定の詳細は[Android公式資料](https://developer.android.com/privacy-and-security/security-config)を参照してください。

Googleログインは通常、Android Credential ManagerでGoogle IDトークンを取得してネイティブ認証APIへ送信します。Minashinログインと旧Googleブラウザー方式は、埋め込みWebViewを使わずCustom Tabsで行い、認証後は `https://ai.minashin1120.com/android/auth/callback` のHTTPS App Linkへ一度だけ使える認証コードを返します。アクセストークンはURLへ載せません。認証コードはPKCE（S256）でアプリに結び付けます。アプリは開始時に `code_verifier` を生成して端末内へ一時保存し、`/android/auth/google/start` または `/android/auth/minashin/start` に `code_challenge` と `code_challenge_method=S256` を付けて開きます。`POST /api/mobile/v1/auth/exchange` は `code` と `code_verifier` を受け取り、challengeと一致しなければ401 `invalid_auth_code` を返します。challengeなしで発行されたコードは `code_verifier` を送らないクライアント（1.13.67）だけが交換でき、`code_verifier` を送るクライアントへは差し込めません。アプリは自身で開始していない（または10分を過ぎた）App Linkのコードを交換しません。Web版の `/login/minashin` は、放棄されたAndroid用開始状態を破棄してからWebログインを始めます。`/.well-known/assetlinks.json` は `ANDROID_APP_LINK_SHA256`（カンマ区切り）と `ANDROID_APP_ID` から生成されるため、配布署名のSHA-256を本番環境へ設定します。

### 6.3 実装構成

```text
MainActivity.kt                  ブラウザー・App Links・添付の起動と共有シート受信、画面ライフサイクル
ProcessTextActivity.kt           テキスト選択メニューの「プロンプトとして添付」（選択した文字を入力欄へ追加）
TranslateOverlayActivity.kt      テキスト選択メニュー・共有シートの「AIで翻訳」（選択元・共有元のアプリの上に透過画面で翻訳を表示）
data/SelectionTranslator.kt      「AIで翻訳」の送信（サーバー経由は一時チャットを作り回答後に削除、サーバー不使用モードとアカウントなしは端末から直接）
ChatViewModel.kt                 ネイティブ認証・初回設定・端末連携、履歴、送信、再接続、添付、失効
data/PlaygroundApi.kt            選択中の接続先（data/ServerOrigin.kt）、CookieなしHTTP、JSON/NDJSON、キャンセル
data/TokenStore.kt               Keystoreによるトークン暗号化保存
data/Models.kt                   データ変換、エラー表示、応答サイズ制限
ui/PlaygroundScreen.kt           連携、履歴、モデル選択、チャット画面
ui/ChatComponents.kt             入力、メッセージ、添付、コードブロック
```

これらは `android/app/src/main/java/com/minashin1120/aiplayground/` 配下です。ファイルの地図は [Android README](../android/README.md) にあります。

### 6.4 ビルドと配布

通常はGitHubのActions → **Android CI** → **Run workflow**（main）を使います。`android/**` またはAndroid workflowの変更をmainへ反映したときも自動実行されます。サーバーだけの更新はAndroidビルドを起動しません。

1. 初回だけ、Actionsが `android/ci/debug.keystore` を生成し、同じファイルと `signing-fingerprint.txt` をmainへ記録・送信します。保存に失敗した場合はAPKを作りません。
2. 固定鍵を含む確定コミットをcheckoutし、JDK 17とAndroid SDK 36を準備します。
3. JVM通信テスト、lint、debug APK構築、APK署名検証を行い、`app-debug` artifactを30日保存します。
4. 3と並列に、同じ確定コミットからrelease APKを構築・検証し、`app-release-signed` artifactを90日保存します。
5. 3と4の両方が成功した後、`android/version.properties` のVERSION_NAMEから `android-vX.Y.Z` タグを作り、APK・APK SHA-256・署名証明書SHA-256をGitHub Releaseに掲載します。Webの `v4.8.xxx` タグとは分離しています。VERSION_NAMEのタグが既に前のコミットにある場合（版を上げないテスト・ビルド設定だけの変更）は、検証だけで終え、Releaseを作りません。

PRでは書き込み・鍵生成・Release作成をしません。固定鍵がまだmainに無い場合は、先にmainのAndroid CIを完了します。Actionsの標準 `GITHUB_TOKEN` だけを使用し、署名用のカスタムSecretは不要です。リポジトリのActions書き込み設定やブランチ保護によってmainへの記録が拒否される場合は、管理者がその権限を整備してください。スクリプトは保護を迂回しません。

### 6.5 固定署名鍵の運用

debug/releaseとも `android/ci/debug.keystore` だけを使います。storePassword / keyPasswordは `android`、keyAliasは `androiddebugkey`。鍵が存在する場合は生成しません。空ファイルや履歴上で削除済みの鍵を検出した場合は停止し、正しい既存ファイルを復元します。ローカル鍵へのフォールバック、base64化、署名用Secretsは使いません。

`android/ci/signing-fingerprint.txt` は初回の証明書SHA-256です。CIは `keytool -list -v` のSHA-1/SHA-256をログに出し、`apksigner verify --print-certs` のAPK署名証明書と固定fingerprintを照合します。APK自体の `.sha256` はファイル改ざん検知用であり、証明書fingerprintとは別です。どちらの鍵関連ファイルも更新の都度作り直さないでください。

初回に保存された署名証明書（2026-09-15）：

```text
SHA-1:   0B:69:41:70:FF:D5:23:86:16:82:3D:D6:82:71:FA:DC:15:F9:10:54
SHA-256: 6FA6AD4EAA885046A12123F72D8699300AB6554E22E9AC2D740FC21553B0ECA0
```

**この署名鍵は公開共有鍵です。誰でも同じ署名のAPKを作成できるため、署名一致だけでは公式配布元を証明できません。** APKはこのリポジトリのReleaseから取得し、第三者の再配布APKを信用しないでください。これは指定の再ビルド・上書き互換性を優先した運用で、秘密鍵を非公開にする一般的なストア配布設計とは異なります。Android Keystore内の端末トークン暗号化鍵やサーバーのデータ暗号化鍵を公開するものではありません。

### 6.6 更新・再実行・ローカル構築

アプリ本体（`android/app/src/main/`）を変える変更では `VERSION_CODE` を必ず増やし、`VERSION_NAME` も未使用の値に変更します。記録スクリプトは、これを満たさない変更を記録前に止めます。テストやビルド設定だけの変更では版を上げず、Android CIは検証だけを行って次の版の配布に含めます。同一タグが別コミットを指す場合、Android CIはRelease作成を省き、手動 **Android Release** とタグのpushでは失敗させます。どちらもタグや既存APKを上書きしません。同じコミットの再実行では既存Releaseを保持します。手動 **Android Release** は `source_sha` にmain上の確定コミットを指定でき、任意の `tag_name` を入れる場合もVERSION_NAMEと一致する必要があります。鍵が無い状態でReleaseだけを実行しても生成は行いません。

アプリ内更新は起動時（他のアプリや画面から戻ったとき、画面の回転、バブルを開いたときは除く）または設定の「一般」タブからGitHub APIで安定版と固定名のRelease資産を確認し、一時的な通信失敗時は自動再試行します。実行中アプリのエディション（標準版／組み込みPython版）を自動検知し、標準版は `app-<abi>-release.apk` / `app-release.apk`、組み込みPython版は `app-python-<abi>-release.apk` / `app-python-release.apk` と対応する `.sha256` を選びます（2段階リリース直後で組み込みPython版が未アップロードの間は標準版へ誤フォールバックせず準備中を表示）。設定の「Android」カードから同じ署名・applicationIdのまま標準版↔組み込みPython版を切り替えることもできます。ダウンロード時はHTTP/1.1の並列Range要求（対応しない応答では単一ストリームへ自動フォールバック）でアプリ専用cacheへ取得し、`.sha256` と一致しないAPKはインストーラーへ渡しません。設定からの手動確認では、最新の場合も結果を表示します。ダウンロードには進捗表示・キャンセル・再試行があり、GitHubのページは開きません。Androidの「このアプリからのインストール」が未許可の場合は専用設定へ案内し、戻ると標準インストーラーを再開します。インストール最終確認はAndroidが表示します。

固定鍵の初回CI保存後、任意でローカル構築する場合：

```bash
cd android
./gradlew testDebugUnitTest lintDebug assembleDebug
./gradlew lintRelease assembleRelease
```

出力先はリポジトリから見て `android/app/build/outputs/apk/debug/app-debug.apk` と `android/app/build/outputs/apk/release/app-release.apk` です。ローカルに鍵が無ければ最新mainを取得してください。外部PCで鍵を作る必要はありません。

手動でAPKを取得する場合は、ダウンロード元アプリの「不明なアプリのインストール」を許可して開きます。アプリ内更新でも同じAndroid許可と標準インストーラーを使います。既存アプリのapplicationIdと証明書が同じで、versionCodeが下がらなければ通常は上書きできます。過去の異なる鍵で入れたAPKでは `INSTALL_FAILED_UPDATE_INCOMPATIBLE` になります。その場合だけアンインストールして入れ直します（端末連携・端末内データは消えます）。[公式ビルド手順](https://developer.android.com/build/building-cmdline)と[アプリ署名](https://developer.android.com/studio/publish/app-signing)も参照してください。

## 7. Kotlin通信コード

以下はプロトコル理解用の短い通信例です。実際にビルドされる実装は `android/app/src/main/` が正本です。そこでは画面・永続保存・キャンセル・サイズ制限を含めて実装しています。ActionsのJVMテストとlintは実機試験の代わりではないため、端末確認項目も実施してください。

### 7.1 Cookieを持たない専用クライアント

```kotlin
import okhttp3.CookieJar
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.io.IOException
import java.util.concurrent.TimeUnit

class PlaygroundApi {
    private val origin = "https://ai.minashin1120.com/".toHttpUrl()
    private val jsonType = "application/json; charset=utf-8".toMediaType()
    private val http = OkHttpClient.Builder()
        .cookieJar(CookieJar.NO_COOKIES)
        .followRedirects(false)
        .followSslRedirects(false)
        .retryOnConnectionFailure(false)
        .connectTimeout(15, TimeUnit.SECONDS)
        .readTimeout(30, TimeUnit.SECONDS)
        .writeTimeout(60, TimeUnit.SECONDS)
        .callTimeout(90, TimeUnit.SECONDS)
        .build()
    private val streaming = http.newBuilder()
        .readTimeout(660, TimeUnit.SECONDS)
        .callTimeout(0, TimeUnit.SECONDS)
        .build()

    data class JsonReply(val status: Int, val body: JSONObject, val retryAfter: Long?)

    private fun request(path: String, token: String?): Request.Builder {
        require(path.startsWith("/") && !path.startsWith("//"))
        val url = requireNotNull(origin.resolve(path))
        require(url.scheme == origin.scheme && url.host == origin.host && url.port == origin.port)
        return Request.Builder().url(url)
            .header("User-Agent", "AIPlayground-Android/1.0")
            .apply { if (token != null) header("Authorization", "Bearer $token") }
    }

    // Blocking: call from Dispatchers.IO, never the UI thread.
    fun json(path: String, payload: JSONObject? = null, token: String? = null): JsonReply {
        val builder = request(path, token).header("Accept", "application/json")
        if (payload != null) builder.post(payload.toString().toRequestBody(jsonType))
        http.newCall(builder.build()).execute().use { response ->
            val body = response.body ?: throw IOException("Empty response")
            if (body.contentType()?.subtype != "json") throw IOException("Non-JSON HTTP ${response.code}")
            return JsonReply(response.code, JSONObject(body.string()),
                response.header("Retry-After")?.toLongOrNull())
        }
    }

    // onEvent runs on the calling I/O thread. Dispatch UI updates separately.
    fun stream(path: String, payload: JSONObject, token: String, onEvent: (JSONObject) -> Unit) {
        val req = request(path, token).header("Accept", "application/x-ndjson")
            .post(payload.toString().toRequestBody(jsonType)).build()
        streaming.newCall(req).execute().use { response ->
            val body = response.body ?: throw IOException("Empty response")
            if (!response.isSuccessful || body.contentType()?.subtype != "x-ndjson") {
                // Production: parse bounded JSON errors into status/code/error;
                // retain request_already_accepted's thread_id and job_id.
                throw IOException("Stream HTTP ${response.code}")
            }
            val source = body.source()
            while (!source.exhausted()) {
                // Bound each line. Increase deliberately for supported media events.
                val line = source.readUtf8LineStrict(8L * 1024 * 1024)
                if (line.isBlank()) continue
                val event = JSONObject(line)
                onEvent(event)
                if (event.optString("type") in setOf("done", "error")) return
            }
            throw IOException("Stream interrupted before terminal event")
        }
    }
}
```

本番の実装ではCallを保持し、コルーチンのキャンセル時に `Call.cancel()` を呼んでください。`withContext(Dispatchers.IO)` だけではブロッキング通信が即座に停止する保証はありません。ストリーム用クライアントと通常用クライアントを分けることで、停止・履歴取得を長い読み取り待ちから独立させます。

エラー本文をログへ丸ごと書かず、HTTP status、安定したerror/code、アプリ版など必要最小限の診断情報だけを扱います。実装時には通常JSON本文にもサイズ上限を設け、大きいファイルはメモリーへ一括読み込みしません。

### 7.2 ブラウザーを開く

コードはアプリ画面に表示したまま、メインスレッドから開きます。

```kotlin
import android.net.Uri
import androidx.browser.customtabs.CustomTabsIntent

CustomTabsIntent.Builder().build().launchUrl(
    activity,
    Uri.parse(browserLoginPath) // アプリがPKCEと戻り先を付けて生成したログインURL
)
```

Custom Tabsは既存ブラウザーのログインを利用できます。対応ブラウザーがない場合は通常のブラウザーIntentへフォールバックし、それも使えなければ利用者へ説明します。埋め込みWebViewでパスワードやWeb Cookieを回収する実装は不要です。[Custom Tabsの公式説明](https://developer.android.com/develop/ui/views/layout/webapps/overview-of-android-custom-tabs)を参照してください。

### 7.3 ブラウザーログインからの復帰

ブラウザーの認証後は、アプリが保存したPKCE verifierと受け取った一回限りの認可コードを交換してトークンを保存します。自分で開始していない認証のコードは交換しません。旧確認コードのポーリングは行いません。

## 8. 端末保存・画面・ライフサイクル

### 8.1 トークン保存

Android KeystoreでAES-GCM用の鍵を生成し、アクセストークンはその鍵で暗号化してアプリ内部ストレージへ保存します。Keystoreにトークンそのものを保存するのではなく、暗号化鍵を保存する構成です。

- 保存形式に版番号、ランダムIV、暗号文＋認証タグ、expires_atを含める。
- 暗号化のたびに新しいIVを生成する。同じ鍵でIVを使い回さない。
- GCMの保存済みIVを復号に使用できるよう、Android Keystore鍵では呼び出し側IVを許可し、鍵別名の変更で既存の不適合鍵と混在しないようにする。
- 保存にはバックアップ対象外の `context.noBackupFilesDir` を用いる。クラウド・端末移行のバックアップ設定も確認する。
- メモリーキャッシュはログアウト時に消去する。トークンをSavedStateHandle、Composeの保存状態、クラッシュ報告、分析SDKへ入れない。
- 鍵が利用できない・復号できない場合は保存を消して再連携し、暗号化を迂回しない。
- 401や期限切れ時は再連携。認証を要しない画面までネットワーク再試行を無限に続けない。

### 8.1.1 オフラインキャッシュ

表示済みのスレッド一覧・メッセージ・ファイルライブラリ情報と、実際に表示または開いた添付ファイルは、アカウントIDごとに暗号化して `context.noBackupFilesDir` 配下へ保存します。Androidのシステムキャッシュ削除対象である `cacheDir` には保存しません。暗号化鍵はAndroid Keystoreで管理し、履歴とファイルのキャッシュは設定からカテゴリ単位で削除できます。明示的なログアウトではキャッシュを保持しますが、ログアウト後はアカウントを再連携するまで表示しません。

履歴キャッシュの初期値は「表示済み部分のみ」、通信条件の初期値は「Wi‑Fiのみ」です。「全件同期」を選択した場合は起動・復帰時に自動同期し、設定から手動同期とキャンセルも実行できます。モバイルデータ通信の利用は設定で許可した場合だけキャッシュ同期に使います。未取得の履歴や未表示のファイル本体はオフラインでは利用できません。送信、アップロード、サーバー上の変更、Batch、Realtimeなどの通信依存操作はオフライン中に無効化します。

端末に暗号化して保存するファイル（オフラインキャッシュ、サーバー不使用モードのチャット・添付・設定）は、1.41.34以降、ファイルごとのランダムなデータ鍵をKeystoreの鍵で暗号化してファイルの先頭に置き、本文はそのデータ鍵で1MBずつAES-256-GCMで暗号化します（区切りごとのnonceに番号と最後かどうかを含め、欠けや入れ替えを検出します）。Keystoreの暗号処理は端末のセキュリティ機構を経由して少しずつ進み、復号では全体を受け取るまで返さないため、数十MBの動画を直接暗号化・復号すると数分かかり、メモリも大きく使います。以前の形式（本文全体をKeystoreの鍵で暗号化）のファイルも読み込めます。

鍵の生成・保護の詳細は[Android Keystore公式資料](https://developer.android.com/privacy-and-security/keystore)を参照してください。

### 8.2 画面と状態

ViewModelが送信状態を保持し、Composeはその状態を表示する構成にします。一時チャットのheartbeatは対象スレッドを表示してアプリがフォアグラウンドにある間だけ送信し、離席中は自動削除タイマーを妨げません。回転や再Compositionをきっかけに送信・ポーリングを二重起動しないでください。送信ごとのUUID、thread_id、job_id、仮表示中の本文・思考を区別します。

通信表示は「送信中」「応答待ち」「受信中」など実際に観測した状態から決めます。`finally` で待機表示を解除します。Web側の共通スピナーは `static/js/progress_spinner.js` が管理しており、Androidは自身のViewModelで同じ考え方を実装します。接続状態は `/api/version?heartbeat=...` を5秒間隔（切断系は2秒間隔）で監視し、HTTP 503をメンテナンス、502／504／520〜524をサーバー停止、2秒以上の応答が3回続いた場合を不安定として表示します。ネットワーク復帰時は復帰表示を5秒間出し、送信・アップロード・Realtimeなど長時間処理中は監視を抑制します。

Markdownは原則としてHTML/WebViewへ変換せず、許可したブロックとインライン記法だけをComposeで描画します。アニメーション付きSVGだけは、スクリプトと外部参照を止めたWebViewにWebと同じデータURIの `<img>` として渡し、SMIL・CSSアニメーションを再生します（動きのないSVGはComposeで描画）。リンクはhostを持つHTTP(S)だけを外部ブラウザーで開き、認証付きHTTPクライアントへ渡しません。コードは選択、コピー、長い場合の折り畳みに対応します。数式はアプリに同梱したMathJax 3（Web版と同じTeX入力）を画面に出さないWebViewで実行してSVGへ組版し、Composeで本文のベースラインに合わせて描きます。このWebViewは同梱ファイル以外を読み込まず、ネットワークにも接続しません。MathJaxの読み込み中と組版できない式は、読みやすい近似を表示します。表、画像プレビュー、Web検索とPython実行の状態カードもComposeで描画します。768dp以上の幅では履歴と会話を2ペインで同時表示し、それ未満では履歴Drawerを使います。スマートフォンの設定・ライブラリ等は全画面に近いIME対応モーダルとし、Androidの戻る操作は開いているモーダル、Drawer、入力状態の順に閉じます。音声権限、カメラ権限、通知権限は、その機能を実装して利用者が使用する段階で追加します。

## 9. サーバー設定と公開

### 9.1 アプリ設定

```dotenv
MOBILE_API_ENABLED=1
```

未設定時も有効。停止したい場合は `0` を設定してWebサービスを再起動します。環境変数名とサンプル値は [.env.example](../.env.example) にあります。実際の `.env` を共有・Git追跡しないでください。

今回、DBへのカラム・テーブル追加はありません。既存の `UserSession` を使うため、Android対応を理由に `RUN_SCHEMA_MIGRATIONS=1` に変更する必要はありません。Redisには `mobile:` 名前空間の短期データを追加します。新しいポートや別の認証サービスも不要です。

GunicornとRQは既存の暗号化鍵設定・DB・Redisを共有します。Redisが停止した場合、一回限りの認証コードや確認チケットを使う処理は発行・交換を止めます。既発行トークンの検証自体はDBを参照しますが、チャット生成等のRedis依存機能は影響を受けます。

### 9.2 Apache

HTTPS VirtualHost内から [apache/mobile-api.inc.conf](apache/mobile-api.inc.conf) をIncludeします。配布サンプルは [apache/ai-playground.conf](apache/ai-playground.conf)。配置先を環境に合わせて指定してください。

```apache
ProxyPreserveHost On
ProxyPass / http://127.0.0.1:3111/ connectiontimeout=5 timeout=660 retry=0
ProxyPassReverse / http://127.0.0.1:3111/
ProxyTimeout 660
Include /opt/ai-playground/deploy/apache/mobile-api.inc.conf
```

includeはHTTPSのVirtualHost専用です。HTTP側に入れてHTTP通信をHTTPSと偽装する設定にしないでください。元のホスト名、TLS証明書、静的資産のAlias、既存のProxyPass除外を維持します。[Apache公式のmod_proxy資料](https://httpd.apache.org/docs/2.4/mod/mod_proxy.html)も参照してください。

今回の本番対象は `/etc/apache2/sites-enabled/ai.minashin1120.com.conf`。そのHTTPS VirtualHostのProxyTimeoutを300秒から660秒にし、アプリ配置先の `deploy/apache/mobile-api.inc.conf` を読み込む構成に更新します。上の `/opt/ai-playground` は配布例です。実際に設定された絶対パスは対象VirtualHostのInclude行で確認してください。

共有includeは次を設定します。

- Apacheが `X-Forwarded-Proto: https` と `X-Forwarded-Port: 443` を上書きする。
- API、チャット、アップロード、ファイル、連携画面で `ProxyErrorOverride Off` にし、FlaskのJSONエラーを維持する。
- 端末認証とチャットストリームは共有キャッシュ禁止、参照元送信禁止、Apacheによるgzip圧縮対象外にする。

Gunicornの3111番はloopbackにバインドし、外部へ公開しません。インターネットからGunicornへ直接到達できると、転送ヘッダーを信頼する前提が崩れます。`TRUSTED_HOSTS` は公開ホストに限定します。

反映時はバックアップを保持し、構文確認の成功後にreloadします。

```bash
sudo apache2ctl configtest
sudo systemctl reload apache2
```

includeを利用する構成では、アプリの配置先を移動するときもIncludeパスを更新してください。Android対応前のコードへ戻す際にincludeファイルだけ消すとApacheが再読込できなくなるため、先にvhostのIncludeを外すか、ファイルを保持します。

### 9.3 CDN・WAF・ログ

- `Authorization` ヘッダーをGunicornまで転送する。削除・書き換えしない。
- `/api/mobile/*`、`/android/connect`、`/chat_stream*`、認証付き `/api/*` と `/files/*` を共有キャッシュへ保存しない。
- キャッシュルールで「全ページを強制キャッシュ」してアプリの `no-store` を上書きしない。
- APIのPOSTにJavaScriptチャレンジを要求するとネイティブクライアントがHTMLを受け取る。必要なら対象ホスト・対象APIの該当ルールだけを調整する。
- User-Agentやclient_idだけを根拠にBot対策・WAF全体を無効化しない。
- CDN固有の無通信時間制限はプランや設定にも依存する。長時間生成・再接続を実環境で試験する。
- `Authorization`、Cookie、device_code、token応答、チャット本文をApacheやアプリのログ書式に追加しない。

CDNの管理画面の設定変更はこのリポジトリの設定例だけでは反映されません。まず公開URLで実際のステータス、Content-Type、Cache-Controlを確認し、問題が出たルールを特定して変更します。

### 9.4 リリース手順

この環境では編集完了後、`android/ci/changelogs/vX.Y.Z.md` に版別の公開向け更新履歴を用意して次を実行します。長時間コマンドはバックグラウンドで1回起動して、そのプロセスの完了を確認します。

```bash
scripts/prepare_version.sh --notes "Androidクライアント用の端末連携と通信APIを追加しました。"
scripts/publish_version.sh --message "Add Android pairing and scoped native API access"
# 計画のファイル一覧と現在のSYSTEM_VERSIONを確認してから指定する
scripts/publish_version.sh --message "Add Android pairing and scoped native API access" --confirm V4.8.xxx
```

`V4.8.xxx` は実際の現在版に置き換えます。prepareは同じリリースに複数回実行しません。publishは指定されたパスのみcommit/tag/pushし、サービスを再起動して公開URLを確認します。Apache設定のreloadは別途必要です。

## 10. 試験・受け入れ条件

### 10.1 サーバーの自動試験

`tests/mobile_api_common.py` と `tests/test_mobile_api_*.py` は分離SQLiteとUnixソケットの一時Redisを使って検証します。redis-serverがない環境ではこのテスト群はskipされるため、公開確認ではskipを成功と取り違えないでください。

対象は、旧連携の新規申請・承認・過去のコード交換の拒否・HTTPS・停止スイッチ・Cookie/Origin混在拒否・WebのCSRF維持・失効・BAN・E2EE・Turnstile・ネイティブ登録／ログイン／TOTP・TOTPの登録／有効化／無効化・セキュリティ設定の入力検証とパスキーのみログインガード・パスキー開始時の存在秘匿・Android origin導出・セットアップ未完了時のセキュリティ／取り込み許可と通常API拒否・Android認証許可リストへの取り込みAPI登録・スレッド所有者・タイトル・スレッド指示・ブックマーク・一時チャット・添付所有者・チャンクアップロードの確定と順序検証・ファイルライブラリの所有者境界・Skillの所有者境界とCRUD・一般設定の許可項目と秘密鍵の拒否・PDF出力の所有者境界・モデルメタデータと選択可否です。取り込み本体はアプリの取り込みディレクトリへ書き込むため、自動試験では許可リスト登録と未認証拒否だけを確認します。

既存の全体回帰テストはprepareの内部で実行します。実際のAI事業者への有料生成、Android UI、署名APKのインストールはサーバー単体テストでは検証しません。

### 10.2 秘密情報を使わない公開URL確認

```bash
curl --fail-with-body --silent --show-error \
  https://ai.minashin1120.com/api/mobile/v1/config

curl --silent --show-error --include \
  https://ai.minashin1120.com/api/mobile/v1/me
```

configは200 JSON、未認証meは401 JSONが期待値です。テスト出力を共有するときにSet-Cookie等が混ざる場合は除去します。トークン付きcurlコマンドをシェル履歴やプロセス引数へ残さず、認証付き試験にはテスト専用クライアントを使います。

### 10.3 APKの実機確認

| 試験 | 期待結果 |
|---|---|
| パスワード／SSO／Passkey／2FAで連携 | 元の認証を省略せず、承認画面に戻れる |
| アプリ内パスワード登録・ログイン | Credential Managerを使わず完了し、初回セットアップへ進める |
| アプリ内Googleログイン | ブラウザーへ遷移せずCredential Managerでアカウントを選択し、IDトークン検証後に初回セットアップまたはチャットへ進める |
| パスキーログイン・パスキー登録 | Androidの指紋／画面ロックで完了し、`android:apk-key-hash:` originで検証される |
| TOTP／WebAuthn 2FA | 既定方式に応じてコード入力またはパスキーで完了する |
| TOTP・パスキーの登録／削除／無効化 | 設定タブから実行でき、状態表示が更新される |
| アカウントZIP取り込み | 選択・進捗・キャンセルが動作し、完了後にセットアップを続行できる |
| 拒否・放置・別端末コード | 拒否・期限切れを表示し、誤連携しない |
| 回転・バックグラウンド・プロセス終了 | 二重送信しない。期限とログイン状態を整合させる |
| Wi-Fiからモバイル回線へ切替 | 切断を検知し、job_idから復帰できる |
| 409 / 425 / 429 / 503 | 同じ投稿を重複保存せず、適切に待機する |
| 長い生成とdone前のEOF | 途中終了を成功表示せず、保存済み履歴で照合 |
| 複数添付・大きすぎる添付 | 上限エラーを表示。再送で二重投稿しない |
| 外部画像・リンク | 外部ホストへBearerが送られない |
| モデル選択と設定 | 非チャット・廃止モデルを選べず、対応能力に含まれない設定を送らない |
| Markdown・コード・リンク | 文字選択、コードコピー・折り畳みが動作し、非HTTP(S)リンクを開かない |
| Webから端末失効 | 次のAndroid API呼び出しが401になり再連携を促す |
| WebのE2EE設定 | 有効なまま連携・履歴閲覧・添付ができ、設定が変わらない |
| BAN・Turnstile | BAN応答を受けたらWeb版と同様に専用画面へ切り替え、チャット・設定・アップロード・高度な機能を操作できない状態にする。Web版の `/banned` と同じく理由・日時・最新の申し立て・管理者からの返信を表示し、異議申し立ての送信とログアウトは利用できる |
| アプリ内更新 | GitHubページを開かず、進捗・キャンセル・再試行・SHA-256検証・標準インストールが動作する |
| 更新インストール許可 | Android設定へ案内し、許可後にインストーラーを再開する。拒否時はAPKをインストールしない |
| 署名付きrelease APK | インストール・更新・端末保存・バックアップ除外を確認 |

## 11. 障害対応・制限・今後の拡張

| 現象 | 調べる項目 |
|---|---|
| 200だがHTMLが返る | CDNチャレンジ、ログインページ、リダイレクトの自動追跡 |
| 403/503がHTMLに変わる | ApacheのProxyErrorOverride、CDNのカスタムエラー |
| HTTPS接続なのにhttps_required | HTTPS vhostのInclude、転送ヘッダーの上書き、実際の接続先 |
| tokenがずっとpending | アプリとブラウザーのコード照合、承認操作、Redisを全Webワーカーで共有しているか |
| token取得後401 | 期限、DBセッションの失効、トークン保存破損、誤ったホスト |
| cookies_or_origin_not_allowed | OkHttpのCookieJar、WebView/CookieManagerとの共有、共通Interceptor |
| insufficient_scope | 許可されていないURL・メソッドを呼んでいないか |
| turnstile_required | 同じアカウントでWebの安全性確認を完了して再試行。サーバー側の認証マーカーは既存仕様で15分 |
| 古いサーバーの e2ee_not_supported | サーバーを互換対応版へ更新する。Webの暗号化設定を無効化する必要はない |
| 生成中に切断 | CDN/Gunicorn/Apache/端末の待機時間、回線変更、アプリのライフサイクル |
| 再接続後に本文が重複 | 再接続前の仮表示バッファをクリアしているか、最後にDB履歴へ置き換えているか |

Turnstileの確認は、認証要求でPlay Integrityの判定が高リスクまたは不能の場合にCustom Tabを開く一回限りの確認を用意しています。Play Integrityは補助的な端末信号で、認証拒否には使いません。Bot対策対象アカウントがチャットで `turnstile_required` を受けた場合は、Web版の確認画面と同じ文言を表示し、`/api/mobile/v1/security/turnstile` の確認ページをCustom Tabで開きます。確認後はApp Linkの一回限りのticketをBearerで引き換え、「安全性の確認を完了しました。もう一度送信してください。」と表示します。確認ページの送信先はTurnstileの関門の対象外です。また、`/api/mobile/v1/preferences` の `bot_detection_active`（Webの `isBotDetectionActive` と同じ条件）が真のとき、送信の連打を `/api/bot/lock`、自動操作らしいタップを `/api/bot-telemetry` へ報告します。

今後の拡張候補は、refresh tokenのローテーション、端末間E2EEの新しい設計、Webと説明・価格まで共有するモデルカタログ、イベント連番による再開です。Play IntegrityとTurnstileの認証フォールバックは実装済みですが、Play services搭載端末での実機確認が必要です。認可コード＋PKCEとHTTPS App Linksによるブラウザー認証からの復帰、パスキー、TOTP／WebAuthn 2FA、2FA・パスキー管理、アカウントZIPのチャンク取り込み（設定変更確認を含む）も実装済みです。

数式はWeb版と同じMathJax 3で組版します（Webは画面上のHTML出力、AndroidはSVG出力）。メッセージの編集・再生成・分岐切替とネイティブPDF出力は実装済みです。画像の圧縮設定（最大サイズ・最大辺・形式・形式のみ変換）も実装済みで、GIFは対象外です。PDFは本文をA4へ再構成する簡易出力で、Webの印刷レイアウトとは体裁が異なります。

公開client_idを送るだけでトークンが発行されることはありません。旧確認コードによる連携は終了し、新しいログインではアカウント認証と必要な2FAを完了します。

## 12. 実装ファイル・公式資料

| ファイル | 担当 |
|---|---|
| [server/mobile_auth.py](../server/mobile_auth.py) | Bearer検証、許可リスト、HTTPS・Cookie境界、レスポンス制御 |
| [server/routes_mobile.py](../server/routes_mobile.py) | 接続仕様、device、承認、token、me、revoke |
| [templates/android_connect.html](../templates/android_connect.html) | コード入力・権限確認・承認／拒否 |
| [server/request_security.py](../server/request_security.py) | 既存セッション・BAN・Bot・メンテナンスとの統合 |
| [server/app_settings_schema.py](../server/app_settings_schema.py) | 条件を満たすnative通信だけのCSRF免除 |
| [tests/mobile_api_common.py](../tests/mobile_api_common.py) / [tests/test_mobile_api_config.py](../tests/test_mobile_api_config.py) / [tests/test_mobile_api_threads.py](../tests/test_mobile_api_threads.py) / [tests/test_mobile_api_files.py](../tests/test_mobile_api_files.py) / [tests/test_mobile_api_auth.py](../tests/test_mobile_api_auth.py) / [tests/test_mobile_api_account.py](../tests/test_mobile_api_account.py) | 分離環境での認証・API・競合回帰テスト |
| [apache/mobile-api.inc.conf](apache/mobile-api.inc.conf) | ApacheのHTTPS転送、JSONエラー維持、キャッシュ設定 |

APIの具体的な契約は本書と現行サーバーコードが正本です。Android・HTTPライブラリ・Apacheの一般仕様は各節の公式資料を参照し、依存更新・配布時には情報を再確認してください。

### 調査ログの保存時間

`/api/mobile/v1/preferences` の `server_diagnostic_log_retention_hours` は1〜8760の整数（時間、既定1）で、Web設定とアカウント内で共有します。省略時は現在値を維持します。不正な型・範囲は400で拒否します。端末操作ログの保存時間は端末別に保存し、即時反映します。

##### キャッシュ・ツールの費用内訳

`pricing_calls` は省略可能な数値項目 `cache_read_tokens`、`cache_write_tokens`、TTLごとの `cache_write_5m_tokens`／`cache_write_1h_tokens`／`cache_write_30m_tokens`／`cache_write_12h_tokens`、`web_search_calls`、`file_search_calls`、`grounding_queries`、`code_execution_calls`、`container_sessions`、`container_memory_gb` を持てます。xAIの `cost_in_usd_ticks` は10^10分の1ドル単位の非負整数（最大9×10^15）で、他の料金を含むAPI報告額として優先します。真偽値 `search_preview`、`explicit_cache`、`code_execution_free`、`pricing_incomplete` も許可した意味だけで使います。検索文・URL・ツールID・コンテナID・APIキーは記録しません。

キャッシュ読込・書込は通常入力から差し引き、モデルとTTLの別単価で算出します。ツール料金にはBatchのトークン割引を掛けません。同じ生成内で同じコンテナを再利用した場合はセッション料金を重複加算しません。Batchの結果も使用量・検索内訳を保存します。OpenAIの課金対象は検索アクションで、ページを開く・ページ内で探す操作を別の検索として課金しません。Geminiは3以降では空文字を除いた検索クエリ数、2.5では検索を使ったプロンプト数により標準料金を算出します。無料枠・個別契約は差し引きません。OpenAIのコンテナは分単位課金（1セッション最低5分）のため、料金表の `container_session_minimum`（5分の最低料金）から `container_session`（20分セッション料金）までの範囲で表示し、それ以外のコンテナは標準セッション料金または実行時間の公表下限を表示し、実行時間・保存時間などAPIから取得できない部分は一部未算入にします。キャッシュ割引やツール利用数が未保存の過去分は復元できません。
