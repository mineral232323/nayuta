# アップデート通知・アプリ内更新 設計書

GitHub Releases で配布している Nayuta の新バージョンを検知して通知し、`SettingsActivity` からそのままダウンロード・インストールまで完結させる機能の設計。

## 1. 方針と制約

1. **入力・変換の完全オフライン原則を維持する**
   - ネットワーク通信は `com.nayuta.ime.update` パッケージ内に厳密に閉じる。
   - `NayutaImeService`（IME 本体・変換エンジン・学習処理）からは通信・更新処理に一切触れない。
2. **外部ライブラリを追加しない**
   - HTTP 通信は `java.net.HttpURLConnection`、定期実行は Android 標準の `JobScheduler`、JSON パースは `org.json`、ファイル共有は既存の `androidx.core.content.FileProvider`（`material` の推移依存）を使う。
   - `build.gradle.kts` への新規依存追加は不要（APK サイズと CI キャッシュへの影響ゼロ）。
3. **本リポジトリのリリース形式に合わせる**
   - GitHub Releases は現在すべて `prerelease: true`・タグ名 `v<versionName>-pre`（例: `v0.2.11-pre`）・添付ファイル名 `nayuta-v<versionName>-release.apk` で配布している（[docs/ci-cd.md](ci-cd.md)）。
   - `/releases/latest` は prerelease を返さないため使用せず、`GET https://api.github.com/repos/mineral232323/nayuta/releases?per_page=10` を使う。
4. **`NayutaDebugApplication` と衝突させない**
   - `app/src/debug/AndroidManifest.xml` が `android:name=".debug.NayutaDebugApplication"` を差し替えているため、`main` 側には `Application` クラスを追加しない。
   - 定期ジョブ登録は `SettingsActivity` 起動時・設定切替時に `UpdateScheduler.sync(context)` で行う（`setPersisted(true)` により端末再起動後も OS がジョブを維持する）。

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

UI では 2 のケースを「同じバージョン（`v0.2.18-pre`）の新しいビルドがあります」
「作り直されたビルドをインストール」と表示し、通常の更新と区別する。
通知の重複抑止キーも `タグ@ハッシュ` にして、同じタグの再ビルドで通知し直せるようにする。

APK の署名証明書検証（[ApkVerifier]）は「Nayuta 本人の APK か」を見るもので、
内容の同一性判定ではないため、この用途には使えない。

---

## 2. 権限とマニフェスト設計

`android/app/src/main/AndroidManifest.xml` に以下を追加する（コメントで用途を明記）:

- `android.permission.INTERNET`: GitHub Releases の更新確認と APK ダウンロード専用。入力内容は送信しない。
- `android.permission.REQUEST_INSTALL_PACKAGES`: アプリ内からダウンロード済み APK のインストール画面を開くため（Android 8.0+）。
- `android.permission.POST_NOTIFICATIONS`: アップデート通知表示用（Android 13+ で実行時許可を要求。拒否されてもアプリ内更新は利用可能）。
- `android.permission.RECEIVE_BOOT_COMPLETED`: `JobScheduler` の `setPersisted(true)` で端末再起動後も定期チェックを維持するため。

追加コンポーネント:

- `<provider>` `androidx.core.content.FileProvider`
  - `android:authorities="${applicationId}.fileprovider"`
  - `android:exported="false"`
  - `android:grantUriPermissions="true"`
  - `res/xml/file_paths.xml`: `<cache-path name="updates" path="updates/" />`
- `<service>` `.update.UpdateCheckJobService`
  - `android:permission="android.permission.BIND_JOB_SERVICE"`
  - `android:exported="false"`
- `SettingsActivity` に `android:launchMode="singleTop"` を設定（通知タップ時に既存画面を再利用して `onNewIntent` でアップデートセクションへ移動できるようにする）。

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
├── UpdateClient.kt          リリース取得と APK ストリームダウンロード（安全リダイレクト）
├── ApkVerifier.kt           パッケージ名・署名証明書一致・バージョンコード検証
├── ApkInstaller.kt          FileProvider URI 発行・提供元許可遷移・キャッシュ掃除
├── UpdateNotifier.kt        通知チャネル作成・重複抑止付き通知送信
├── UpdateScheduler.kt       JobScheduler による 24 時間周期の定期確認スケジュール
├── UpdateCheckJobService.kt バックグラウンド更新チェック JobService
└── UpdateManager.kt         UI と共有するシングルトン状態機械（画面回転対応）
```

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
- 許可 URL 条件 `isAllowedDownloadUrl(url: String): Boolean`:
  - スキームが `https` であること（`http` は不可）
  - ホスト（小文字正規化）が以下のいずれかであること:
    - `github.com`
    - `api.github.com`
    - `githubusercontent.com` のサブドメイン（例: `objects.githubusercontent.com`, `release-assets.githubusercontent.com`）— 必ず `.githubusercontent.com` 末尾一致で検証し、`github.com.evil.com` などを弾く。
- `isAllowedReleasePageUrl(url: String): Boolean`:
  - `https` かつホストが `github.com` であること。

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

- `draft == true` は除外。
- `tag_name` が `SemVer.parse` できないものは除外。
- `assets` から APK を選定:
  1. `name` が `-release.apk` で終わるものを最優先
  2. 無ければ `.apk` で終わるもの
  3. 選んだアセットの `browser_download_url` が `UpdateUrls.isAllowedDownloadUrl` を満たさなければ除外
- 残ったリリースから `version` 最大の 1 件を返す（無ければ `null`）。

### 3.4 通信とダウンロード（`UpdateClient.kt`）

- **リリース取得 `fetchLatestRelease(currentVersionName: String): ReleaseInfo?`**:
  - `HttpURLConnection` で `GET`（connect 15s / read 20s）。
  - `Accept: application/vnd.github+json`、`User-Agent: Nayuta-IME/$currentVersionName`。
  - HTTP 200 以外は例外（403 / 429 はレート制限の分かりやすいメッセージ）。
  - レスポンス読み取り上限 2MB。
- **APK ダウンロード `downloadApk(release, destDir, cancelFlag, onProgress): File`**:
  - `instanceFollowRedirects = false` とし、301/302/303/307/308 を最大 5 回まで手動追跡。**各リダイレクト先 URL も必ず `UpdateUrls.isAllowedDownloadUrl` で検証する**。
  - 保存先は `destDir`（`context.cacheDir/updates`）内にサニタイズ済みファイル名 + `.tmp` で書き出し、完了後に本ファイルへリネームする。
  - 最大サイズ上限 `300L * 1024 * 1024`（300MB）。超過時は中断し `.tmp` を削除。
  - ループ内で `cancelFlag.get()` を確認し、キャンセル時は `.tmp` を削除して `CancellationException`（または専用例外）を送出。
  - 完了後、`Content-Length`（> 0 のとき）または `release.apkSizeBytes`（> 0 のとき）と実ファイルサイズが一致しなければ壊れたファイルとして削除しエラーにする。

### 3.5 インストール前検証（`ApkVerifier.kt`）

ダウンロード完了後、インストール画面を開く前に必ず以下を検証する:

1. `PackageManager.getPackageArchiveInfo` で APK 情報を読み込む（API 28+ は `GET_SIGNING_CERTIFICATES`、API 26–27 は `GET_SIGNATURES`）。読み込めなければエラー。
2. **パッケージ名一致**: `archiveInfo.packageName == context.packageName`
3. **署名証明書一致**: ダウンロード APK の署名証明書 SHA-256 集合と、現在インストール中の自アプリの署名証明書 SHA-256 集合が一致すること。
   - 不一致時はファイルを削除せず/削除して明確なメッセージで失敗させる（例: `署名が現在のアプリと一致しません（debug ビルドから release 版への直接更新はできません）`）。
4. **バージョンコード検証**: `archiveLongVersionCode >= currentLongVersionCode`（ダウングレード防止）。

### 3.6 インストール起動とキャッシュ掃除（`ApkInstaller.kt`）

- `canRequestPackageInstalls(context)`: `context.packageManager.canRequestPackageInstalls()`
- `buildUnknownSourcesIntent(context)`: `Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES, Uri.parse("package:${context.packageName}"))`
- `launchInstall(context, apkFile)`:
  - `FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", apkFile)`
  - `Intent(Intent.ACTION_VIEW)` + `setDataAndType(uri, "application/vnd.android.package-archive")` + `FLAG_GRANT_READ_URI_PERMISSION | FLAG_ACTIVITY_NEW_TASK`
- `cleanupOldApks(context, keepFileName: String? = null)`: `cacheDir/updates/` 内の不要ファイルを削除（APK は約 85MB あるため重要）。

### 3.7 通知と定期チェック（`UpdateNotifier.kt` / `UpdateScheduler.kt` / `UpdateCheckJobService.kt`）

- 通知チャネル: ID `nayuta_updates` / 名前 `アップデート通知` / `IMPORTANCE_DEFAULT`。
- 通知アイコン: 単色ベクター `res/drawable/ic_update_notification.xml` を新規作成して使う。
- 重複通知抑止: `NayutaSettings.lastNotifiedTag == release.tagName` なら再通知しない。送信成功時に `lastNotifiedTag` を更新。
- 権限チェック: Android 13+（API 33+）で `POST_NOTIFICATIONS` が未許可なら安全にスキップ（SecurityException を出さない）。
- 通知タップ: `SettingsActivity` を `EXTRA_OPEN_UPDATE = true` 付きで開く `PendingIntent`（`FLAG_IMMUTABLE | FLAG_UPDATE_CURRENT`）。
- 定期ジョブ:
  - `JOB_ID = 1001`、周期 24 時間（`24L * 60 * 60 * 1000`）、`NETWORK_TYPE_ANY`、`setPersisted(true)`。
  - `UpdateScheduler.sync(context)`: `NayutaSettings.autoUpdateCheckEnabled` が `true` なら未登録時のみ `schedule`、`false` なら `cancel(JOB_ID)`。
  - `UpdateCheckJobService.onStartJob`: バックグラウンドスレッドで最新リリースを取得し、新バージョンがあれば `UpdateNotifier.notifyIfNeeded` を呼んで `jobFinished(params, false)`。ネットワーク一時失敗は `jobFinished(params, true)`。

### 3.8 状態管理（`UpdateManager.kt`）

シングルトンで状態を保持し、`SettingsActivity` の画面回転や一時離脱でもダウンロードが中断されないようにする。

```kotlin
sealed class UpdateState {
    data class Idle(val lastCheckedMs: Long) : UpdateState()
    object Checking : UpdateState()
    data class UpToDate(val currentVersion: String) : UpdateState()
    data class Available(val release: ReleaseInfo) : UpdateState()
    data class Downloading(
        val release: ReleaseInfo,
        val downloadedBytes: Long,
        val totalBytes: Long,
    ) : UpdateState()
    data class Verifying(val release: ReleaseInfo) : UpdateState()
    data class ReadyToInstall(val release: ReleaseInfo, val apkFile: File) : UpdateState()
    data class Error(val message: String, val release: ReleaseInfo? = null) : UpdateState()
}
```

- リスナー通知は `Handler(Looper.getMainLooper())` で必ずメインスレッドへ配信する。
- `checkNow(context, force: Boolean = true)`: `force == false` のときは `NayutaSettings.lastUpdateCheckMs` から 6 時間以内ならスキップ。最新だった場合は `UpdateNotifier.cancelNotification(context)` も呼ぶ。
- `startDownload(context, release)`: 既存 APK キャッシュ掃除 → ダウンロード → `ApkVerifier.verify` → `ReadyToInstall`（既に同名の検証済み APK がキャッシュにあれば再ダウンロードをスキップしてもよい）。
- `cancelDownload()`: 進行中ダウンロードをキャンセルし、`Available(release)` に戻す。

---

## 4. `NayutaSettings` と `SettingsActivity` の変更

### 4.1 `NayutaSettings.kt`

- `KEY_AUTO_UPDATE_CHECK = "auto_update_check"`（`Boolean`, 既定 `true`）
- `KEY_LAST_NOTIFIED_TAG = "last_notified_tag"`（`String`, 既定 `""`）
- `KEY_LAST_UPDATE_CHECK_MS = "last_update_check_ms"`（`Long`, 既定 `0L`）

（あわせて `app/src/debug/java/com/nayuta/ime/debug/DebugApi.kt` の `/v1/settings` にも `auto_update_check` を追加する。）

### 4.2 `SettingsActivity.kt`

「その他」セクションの直前に **「アップデート」** セクションを新設する:

- **バージョン・状態表示**: 現在バージョン（例: `現在のバージョン: 0.2.11`）＋ 状態キャプション（最終確認日時 / 最新 / 新バージョンあり + サイズ / ダウンロード進捗 / エラーメッセージ）。
- **リリースノート**: 新バージョン検出時・ダウンロード中・インストール準備完了時に `release.notes` を表示。
- **進捗バー**: `LinearProgressIndicator`（ダウンロード中は進捗率、`Verifying` / `Checking` 中は indeterminate 表示、それ以外は `View.GONE`）。
- **ボタン**:
  - `Idle` / `UpToDate` / `Error(release == null)`: `アップデートを確認`（Outlined）
  - `Available` / `Error(release != null)`: `${release.tagName} にアップデート`（Filled）＋ `GitHub で詳細を見る`（Outlined または TextButton）＋ `再確認`
  - `Downloading`: `ダウンロードをキャンセル`（Outlined）
  - `ReadyToInstall`: `インストール画面を開く`（Filled）
- **自動通知スイッチ**: `アップデートを自動確認して通知`
  - オンにした際、Android 13+ で `POST_NOTIFICATIONS` 未許可なら `ActivityResultContracts.RequestPermission()` で許可を求める。許可・拒否いずれでも `UpdateScheduler.sync(applicationContext)` を呼ぶ（拒否時は「通知権限がオフのため通知は表示されません」とトースト案内）。
- **提供元許可フロー**:
  - 「アップデート」または「インストール画面を開く」実行時に `ApkInstaller.canRequestPackageInstalls(this)` が `false` なら、`MaterialAlertDialogBuilder` で理由を説明し、`ActivityResultContracts.StartActivityForResult` で `ACTION_MANAGE_UNKNOWN_APP_SOURCES` を開く。復帰後に許可済みかつ `ReadyToInstall` 状態なら自動で `ApkInstaller.launchInstall` を呼ぶ。
- **通知タップ連携**:
  - `EXTRA_OPEN_UPDATE == true` で起動・`onNewIntent` された場合は、アップデートセクションへ自動スクロールして `UpdateManager.checkNow(applicationContext, force = true)` を呼ぶ。
- **「その他」セクション**:
  - プライバシー文言を事実に合わせて「入力内容は端末外に送信しません（通信はアップデート確認と更新 APK の取得のみ）。」へ更新。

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
5. ビルド・全テスト・lint 確認
   - `bash scripts/android/build.sh testDebugUnitTest assembleDebug lintDebug compileReleaseKotlin` がすべて成功すること
