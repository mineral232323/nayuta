# アップデート確認 設計書

GitHub Releases で配布している Nayuta の新バージョンを、設定画面から確認できるようにする機能の設計。

アプリが行うのは **「最新リリースの問い合わせ（GET）」と「新バージョンの通知」だけ**で、
APK のダウンロード・署名検証・インストール起動は行わない。

## 1. 方針と制約

1. **入力・変換の完全オフライン原則を維持する**
   - ネットワーク通信は `com.nayuta.ime.update` パッケージ内に厳密に閉じる。
   - `NayutaImeService`（IME 本体・変換エンジン・学習処理）からは通信・更新処理に一切触れない。
   - 送るのはリポジトリの公開リリース情報の取得要求だけで、入力内容は送らない。
2. **アプリは APK を扱わない**
   - 更新版の入手は「GitHub Releases をブラウザで開く」導線に任せる。
   - アプリ内ダウンロード・署名検証・インストーラ起動・`FileProvider` での APK 共有は行わない（[§7](#7-アプリ内更新をやめた理由)）。
3. **外部ライブラリを追加しない**
   - HTTP 通信は `java.net.HttpURLConnection`、JSON パースは `org.json` のみ。
   - `build.gradle.kts` への新規依存追加は不要。
4. **本リポジトリのリリース形式に合わせる**
   - GitHub Releases は `prerelease: true`・タグ名 `v<versionName>-pre`（例: `v0.2.11-pre`）・添付ファイル名 `nayuta-v<versionName>-release.apk` で配布している（[docs/ci-cd.md](ci-cd.md)）。
   - `/releases/latest` は prerelease を返さないため使用せず、`GET https://api.github.com/repos/mineral232323/nayuta/releases?per_page=10` を使う。
5. **`NayutaDebugApplication` と衝突させない**
   - `main` の `Application` は [com.nayuta.ime.NayutaApplication]（プロセス起動時に定期確認ジョブを登録する）。
   - `app/src/debug/AndroidManifest.xml` は `tools:replace="android:name"` で
     `NayutaDebugApplication` に差し替える。こちらは `NayutaApplication` を継承しているので、
     デバッグサーバの起動とジョブ登録の両方が行われる。

### 1.1 同一バージョンでの再ビルドの検知（issue #31）

`release.yml` は master への push（PR マージを含む）で `versionName` から
`v<versionName>-pre` を作り、既にあれば APK を `--clobber` で差し替える。
そのため **`versionName` / `versionCode` を上げない修正も配布物には入る**。
バージョン番号だけを比べていると、そうした再ビルドを端末が「最新です」と
誤判定して受け取れない。

そこで更新判定を [UpdateDecision] に集約し、次の順で決める。

1. バージョン番号（`major.minor.patch`）が上がっていれば更新（従来どおり）
2. 番号が同じでも **APK の中身（SHA-256）が違えば更新**
   - GitHub Releases API のアセットが返す `digest: "sha256:..."` と、
     端末内 APK（`ApplicationInfo.sourceDir`）の SHA-256 を比較する
   - ハッシュ計算は約 100MB の読み込みなので、更新確認のバックグラウンドスレッドでのみ行う
3. どちらかのハッシュが不明（`digest` を持たない古いリリース、分割 APK など）なら
   バージョン番号だけで判定する（誤って再インストールを勧めない）

UI では 2 のケースを「同じバージョン（`v0.2.18-pre`）の新しいビルドがあります」と表示し、
通常の更新と区別する。

---

## 2. 権限とマニフェスト設計

`android/app/src/main/AndroidManifest.xml` が宣言する権限は次の 2 つだけ。

- `android.permission.INTERNET`: 更新確認（GitHub Releases API の GET）専用。入力内容は送信しない。
- `android.permission.POST_NOTIFICATIONS`: 新バージョンの通知用（Android 13+ は実行時許可）。
  拒否しても設定画面からはいつでも確認できる。

追加コンポーネントは `.update.UpdateCheckJobService`（`BIND_JOB_SERVICE` / `exported=false`）
だけで、`FileProvider` は持たない。

**`RECEIVE_BOOT_COMPLETED` は宣言せず、ジョブも `setPersisted(true)` にしない。**
端末再起動でジョブは消えるが、`NayutaApplication.onCreate`（IME の起動・設定画面の表示などで
プロセスが立ち上がったとき）で登録し直す。「再起動後も残る常駐通信」を避けるための意図的な
トレードオフで、通知が遅れるのは再起動後に一度もアプリが起動していない間だけ。

> 以前の版は `REQUEST_INSTALL_PACKAGES`（ダウンロードした APK のインストール画面を開く）と
> `FileProvider`、`RECEIVE_BOOT_COMPLETED` + `setPersisted(true)` も持っていたが、
> [§7](#7-アプリ内更新をやめた理由) の理由で削除した。

---

## 3. パッケージ・クラス構成

すべて `android/app/src/main/java/com/nayuta/ime/update/` に配置する。

```text
com.nayuta.ime.update/
├── UpdateVersion.kt         SemVer パースと比較（純 Kotlin）
├── UpdateDecision.kt        「更新あり」判定（バージョン番号 + APK ハッシュ）
├── LocalApkDigest.kt        端末内 APK の SHA-256
├── UpdateUrls.kt            API URL 定数・HTTPS/許可ホスト検証（純 Kotlin）
├── GitHubReleaseParser.kt   GitHub Releases JSON パースと最新リリース選定
├── UpdateClient.kt          リリース一覧の取得（GET のみ）
├── UpdateNotifier.kt        新バージョン通知（タップで設定画面の「アップデート」へ）
├── UpdateScheduler.kt       24 時間周期の確認ジョブ（永続化しない）
├── UpdateCheckJobService.kt バックグラウンドの確認と通知
└── UpdateManager.kt         UI と共有する状態機械（画面回転対応）
```

`NayutaApplication`（`com.nayuta.ime`）がプロセス起動時に `UpdateScheduler.sync` を呼ぶ。

### 3.1 バージョン比較（`UpdateVersion.kt`）

```kotlin
data class SemVer(
    val major: Int,
    val minor: Int,
    val patch: Int,
    val isPrerelease: Boolean = false,
) : Comparable<SemVer>
```

- パース対象: 先頭の任意 `v` + `major.minor.patch` + 任意の `-suffix`（例: `v0.2.11-pre`, `0.2.11`, `v1.0.0-rc1`）。不正形式は `null`。
- **更新判定 `isNewerThan(current: SemVer): Boolean`**:
  - 数値部分 `(major, minor, patch)` の大小のみで判定する。
  - 理由: 端末内の `versionName` は `"0.2.11"`（サフィックスなし）である一方、GitHub タグは `"v0.2.11-pre"` のため、数値が同じなら「すでに最新」として扱う必要がある。
  - `v0.2.12-pre` > `0.2.11` → `true`、`v0.2.11-pre` vs `0.2.11` → `false`、`v0.2.10-pre` vs `0.2.11` → `false`。
- **リリース一覧の優先順位（`compareTo`）**:
  - まず `(major, minor, patch)` 昇順。数値が同一なら正式版（`isPrerelease == false`）をプレリリース（`isPrerelease == true`）より上位とする。

### 3.2 URL・ホスト検証（`UpdateUrls.kt`）

- API エンドポイント: `https://api.github.com/repos/mineral232323/nayuta/releases?per_page=10`
- `isAllowedDownloadUrl(url: String): Boolean`（API が返すアセット URL の検証）:
  - スキームが `https` であること（`http` は不可）
  - ホスト（小文字正規化）が `github.com` / `api.github.com` / `*.githubusercontent.com` のいずれか
    — 必ず `.githubusercontent.com` 末尾一致で検証し、`github.com.evil.com` などを弾く
- `isAllowedReleasePageUrl(url: String): Boolean`（ブラウザで開く URL の検証）:
  - `https` かつホストが `github.com` であること
- `RELEASES_PAGE_URL`: ブラウザで開く既定のリリース一覧ページ

### 3.3 リリース選定（`GitHubReleaseParser.kt`）

```kotlin
data class ReleaseInfo(
    val tagName: String,
    val version: SemVer,
    val name: String,
    val notes: String,
    val htmlUrl: String,
    val apkName: String,
    val apkDownloadUrl: String,
    val apkSizeBytes: Long,
    val isPrerelease: Boolean,
)
```

- `draft == true` は除外する。
- `tag_name` が `SemVer.parse` できないものは除外する。
- `assets` から APK を選定:
  1. `name` が `-release.apk` で終わるものを最優先
  2. 無ければ `.apk` で終わるもの
  3. 選んだアセットの `browser_download_url` が `UpdateUrls.isAllowedDownloadUrl` を満たさなければ除外する
     （APK を持たないリリースは「更新」として扱わない）
- 残ったリリースから `version` 最大の 1 件を返す（無ければ `null`）。
- `apkSizeBytes` は UI の「（85.3 MB）」表示にだけ使う。アプリはこれをダウンロードしない。

### 3.4 通信（`UpdateClient.kt`）

- **リリース取得 `fetchLatestRelease(currentVersionName: String): ReleaseInfo?`**:
  - `HttpURLConnection` で `GET`（connect 15s / read 20s）。
  - `Accept: application/vnd.github+json`、`User-Agent: Nayuta-IME/$currentVersionName`。
  - HTTP 200 以外は例外（403 / 429 はレート制限の分かりやすいメッセージ）。
  - レスポンス読み取り上限 2MB。
  - **リダイレクトは追跡しない**（`instanceFollowRedirects = false`）。API の JSON は
    `api.github.com` が直接返す。
- ダウンロード用のメソッド・定数は持たない。

### 3.5 状態管理（`UpdateManager.kt`）

```kotlin
sealed class UpdateState {
    data class Idle(val lastCheckedMs: Long) : UpdateState()
    object Checking : UpdateState()
    data class UpToDate(val currentVersion: String) : UpdateState()
    data class Available(val release: ReleaseInfo) : UpdateState()
    data class Error(val message: String, val release: ReleaseInfo? = null) : UpdateState()
}
```

- リスナー通知は `Handler(Looper.getMainLooper())` で必ずメインスレッドへ配信する。
- `checkNow(context, force: Boolean = true)`: `force == false` のときは `NayutaSettings.lastUpdateCheckMs` から 6 時間以内ならスキップする（画面を開き直すたびに通信しないため）。
- 同時に走らないよう `checking` フラグで排他する。
- 失敗しても例外は投げず `Error` 状態にする（画面は落とさない）。

---

## 4. `NayutaSettings` と `SettingsActivity`

### 4.1 `NayutaSettings.kt`

- `KEY_LAST_UPDATE_CHECK_MS = "last_update_check_ms"`（`Long`, 既定 `0L`）だけを持つ。

### 4.2 `SettingsActivity.kt`

「アップデート」画面（トップ → アップデート）:

- **バージョン・状態表示**: 現在のバージョン（例: `現在のバージョン: 0.2.20`）＋ 状態キャプション（最終確認日時 / 最新 / 新バージョンあり + サイズ / エラー）。
- **リリースノート**: 新バージョンを検出したときに表示する。
- **ボタン**:
  - `アップデートを確認`（Outlined）: `UpdateManager.checkNow(force = true)`。確認中だけ無効化する。
  - `GitHub Releases を開く`（Filled）: `Intent.ACTION_VIEW` でブラウザを開く。
    開く URL は「検出したリリースの `htmlUrl`（`isAllowedReleasePageUrl` を通ったもの）」、
    無ければ `UpdateUrls.RELEASES_PAGE_URL`。
- **自動確認スイッチ**: `アップデートを自動確認して通知`（`NayutaSettings.autoUpdateCheckEnabled`）。
  オンにしたときに Android 13+ で通知権限が未許可なら実行時に要求する。
- **トップ画面**: 新バージョンがあるときだけバナーとサマリ（`v0.2.22 が利用可能`）を出す。
- **通知**: 24 時間ごとのバックグラウンド確認で新バージョンを見つけたら
  `UpdateNotifier` が通知を出す（同じタグ + 同じ APK では 1 回だけ）。
  タップすると `SettingsActivity` が `EXTRA_OPEN_UPDATE` 付きで起動し、「アップデート」画面を開く。
- **画面を開いたとき**: `onResume` で、自動確認がオンのときだけ `checkNow(force = false)`
  （6 時間クールダウン）。

---

## 5. テスト計画

1. `SemVerTest`（JVM 単体テスト）
   - 各種バージョン文字列のパース（`v0.2.11-pre`, `0.2.11`, `v1.2.3`, 不正文字列）
   - `isNewerThan`（`v0.2.11-pre` vs `0.2.11` = `false`、`v0.2.12-pre` vs `0.2.11` = `true`、`v0.2.10-pre` vs `0.2.11` = `false`、`v0.10.0-pre` vs `0.2.11` = `true`）
   - `compareTo`（同数値なら正式版 > プレリリース）
2. `UpdateUrlsTest`（JVM 単体テスト）
   - 許可ホスト（`github.com`, `api.github.com`, `objects.githubusercontent.com`, `release-assets.githubusercontent.com`）が通ること
   - 非 HTTPS（`http://...`）・類似ドメイン（`github.com.evil.com`, `evilgithubusercontent.com`）・空文字が弾かれること
3. `GitHubReleaseParserTest`（Robolectric 単体テスト）
   - 実際の GitHub Releases API 互換 JSON から最新リリースを選定できること
   - `draft: true` 除外、APK アセットなし除外、`-release.apk` 優先、不正 URL アセット除外、同数値バージョンでの正式版優先
4. `UpdateDecisionTest` / `LocalApkDigestTest`（JVM 単体テスト）
   - 番号が上がれば更新、同じ番号でハッシュ一致なら更新なし、ハッシュ違いなら更新
   - ハッシュ不明時はバージョン番号だけで判定
   - `GitHubReleaseParser` が `sha256:` の digest を読み、`sha512:` や壊れた値は空にする
5. `SettingsNavigationTest` / `SettingsActivityTest`（Robolectric）
   - トップのサマリ・バナーが 5 状態（Idle / Checking / UpToDate / Available / Error）で正しいこと
   - アップデート画面に「GitHub Releases を開く」と自動確認スイッチがあり、
     アプリ内インストールの導線が無いこと
   - 通知タップ（`EXTRA_OPEN_UPDATE`）でアップデート画面が開くこと
6. `UpdateSchedulerTest`（Robolectric）
   - 登録するジョブが `NETWORK_TYPE_ANY` / 24 時間周期で、**`isPersisted == false`** であること
   - 自動確認をオフにするとジョブが解除されること
7. `ManifestPermissionsTest`（Robolectric, マージ後マニフェスト）
   - `REQUEST_INSTALL_PACKAGES` / `RECEIVE_BOOT_COMPLETED` / `ACCESS_NETWORK_STATE` を持たないこと
   - `POST_NOTIFICATIONS` を持ち、通信系の権限が `INTERNET` だけであること
   - `ai.onnxruntime.TelemetryInitializer` と `FileProvider` が無いこと

---

## 6. 更新の流れ（ユーザー視点）

1. 新バージョンが出ると通知が届く（24 時間ごとのバックグラウンド確認）。
   通知をタップするか、設定 →「アップデート」を開く
2. 「新バージョン v0.2.22-pre があります（85.3 MB）」とリリースノートが出る
3. 「GitHub Releases を開く」→ ブラウザで APK をダウンロード
4. 端末の案内に従って上書きインストール（署名が同じなので上書きできる）

---

## 7. アプリ内更新をやめた理由

v0.2.20 までは「アプリが APK をダウンロード → 署名検証 → インストーラ起動」まで行い、
24 時間ごとの `JobScheduler` で更新を確認して通知していた。しかしこの構成は
**Google Play Protect に「有害なアプリ」と判定され、スキャンでブロックされる**問題が起きた。

判定に効いていたのは、コードの不具合ではなく次のシグナルだった。

| シグナル | 内容 |
|---|---|
| 自己更新（Hostile Downloader 型） | `INTERNET` + `REQUEST_INSTALL_PACKAGES` で APK を取得し、`ACTION_VIEW` + `application/vnd.android.package-archive` でインストールさせる |
| 再起動後も残る常駐通信 | `RECEIVE_BOOT_COMPLETED` + `JobInfo.setPersisted(true)` の 24 時間周期ジョブ（現在は永続化しないジョブに変更） |
| IME × ネットワーク | 全入力を読めるキーボードが通信権限を持つ組み合わせ |
| 署名の評判が無い | Play 配布ではなく証明書の履歴が無いため、クラウド判定が「不明」になりやすい |

前 2 つを消すことで判定の主要因を取り除いた。IME である以上 3 は残るので、
通信は「設定画面を開いたときの GET 1 回」だけに限定し、`INTERNET` 以外の権限を持たない。

今後 Play 配布へ移行する場合は Play App Signing + In-App Updates API を使うのが恒久解
（自己更新を行わないことが Play ポリシー上も前提）。

### 7.1 onnxruntime のテレメトリを外す

`com.microsoft.onnxruntime:onnxruntime-android` は自前の `AndroidManifest.xml` で

- `android.permission.ACCESS_NETWORK_STATE`
- `ai.onnxruntime.TelemetryInitializer`（起動時に走る `ContentProvider`）

を宣言している。この Provider は端末情報（MANUFACTURER / MODEL / ロケール / タイムゾーン /
電池状態）を集めて Microsoft へ送る HTTP クライアントを初期化するもので、
「入力内容を端末外に出さない」キーボードとしては説明が付かない。起動時コンポーネントが
増えることも含めて、アプリ側のマニフェストでマージ後に取り除いている。

```xml
<uses-permission
    android:name="android.permission.ACCESS_NETWORK_STATE"
    tools:node="remove" />

<provider
    android:name="ai.onnxruntime.TelemetryInitializer"
    android:authorities="${applicationId}.onnxruntime_telemetry_initializer"
    tools:node="remove" />
```

推論（`OrtEnvironment` / `OrtSession`）はこの Provider を参照しない（`ai.onnxruntime` の
クラスのうち telemetry を参照するのは `TelemetryInitializer` だけ）ので、外しても変換は動く。
依存ライブラリの更新で復活していないことは `ManifestPermissionsTest` が見張る。
