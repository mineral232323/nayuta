import Foundation

import CNayutaClient

/// デーモン（`nayuta-daemon`）への共有接続。
///
/// `fcitx5` の `Connection` シングルトン、Windows の `keymap_cache.rs` と同じ方針:
///
/// - プロセス全体で 1 本だけ持つ（IMKit は 1 プロセスに複数のコントローラを持つ）。
/// - デーモンが未起動でも、`nayuta_client_new` が同階層の `nayuta-daemon` を自動起動する。
/// - **失敗したら 2 秒間は再接続しない。** キー入力はアプリの UI スレッドで同期的に走るため、
///   毎打鍵でデーモン起動を待つとエディタが固まる。クールダウン中の打鍵はそのまま
///   アプリへ素通しさせる（入力ができなくなるより、日本語にならないほうがまし）。
/// - モード切替キーと除外アプリは起動時にデーモンから取得してキャッシュし、60 秒ごとに
///   背景キューで読み直す。設定アプリの変更を反映しつつ、打鍵パスで IPC を発生させない。
final class DaemonConnection {
    /// プロセス内で共有する唯一の接続。
    static let shared = DaemonConnection()

    /// 接続失敗後、この秒数は再接続を試みない。
    static let failureCooldown: TimeInterval = 2

    /// キーマップ（モード切替キー・除外アプリ）を読み直す間隔。
    static let keymapRefreshInterval: TimeInterval = 60

    /// C ABI に名乗るクライアント名。`nayuta-daemon` のログで送信元を判別するために使う。
    static let clientName = "macos-imkit"

    private let lock = NSLock()

    /// `nayuta_client_new` が返した生ポインタ。解放は `nayuta_client_free` のみ。
    private var client: OpaquePointer?

    /// デーモンが持つキーマップのスナップショット（`NayutaKeymap *`）。
    private var keymap: OpaquePointer?

    /// 直近に接続へ失敗した時刻（クールダウンの起点）。
    private var lastFailureAt: Date?

    private var refreshTimer: DispatchSourceTimer?
    private let refreshQueue = DispatchQueue(
        label: "dev.nayuta.inputmethod.Nayuta.keymap",
        qos: .utility
    )

    private init() {}

    deinit {
        refreshTimer?.cancel()
        if let keymap = keymap {
            nayuta_keymap_free(keymap)
        }
        if let client = client {
            nayuta_client_free(client)
        }
    }

    // MARK: - セッション

    /// セッションを作る。失敗（デーモン不在）なら `0`。
    func createSession() -> UInt64 {
        lock.lock()
        defer { lock.unlock() }

        guard let client = connectedClientLocked() else { return 0 }
        let session = nayuta_session_create(client)
        if session == 0 {
            ImkitLog.info("nayuta_session_create failed; dropping the connection")
            invalidateLocked()
        }
        return session
    }

    /// セッションを破棄する。`deinit` からも呼ぶので失敗しても何もしない。
    func destroySession(_ session: UInt64) {
        lock.lock()
        defer { lock.unlock() }

        guard session != 0, let client = client else { return }
        nayuta_session_destroy(client, session)
    }

    // MARK: - キー入力

    /// 1 打鍵をデーモンへ渡し、返ってきた更新を `consume` で描画する。
    ///
    /// `NayutaUiUpdate` は `consume` の間だけ有効で、戻った直後に必ず
    /// `nayuta_ui_update_free` で解放する（`consume` の中でポインタを保持してはいけない）。
    /// 接続できない／更新が `ok == false` のときは `nil` を返し、呼び出し側はキーを素通しする。
    ///
    /// - Note: `consume` はこのクラスの `lock` を保持したまま呼ばれる。IMKit の描画
    ///   （`insertText` / `setMarkedText`）から再びこのクラスへ入る経路は無い前提だが、
    ///   将来コールバックから戻ってくる処理を足すときはロックの再入に注意すること。
    @discardableResult
    func processKey<Result>(
        session: UInt64,
        event: NayutaKeyEvent,
        surroundingContext: String?,
        surroundingContextAfter: String?,
        consume: (UnsafePointer<NayutaUiUpdate>) -> Result
    ) -> Result? {
        let before = surroundingContext
        let after = surroundingContextAfter
        return withUpdate(
            session: session,
            call: { client, sessionID in
                Self.callWithContext(before: before, after: after) { beforePointer, afterPointer in
                    nayuta_session_process_key(
                        client,
                        sessionID,
                        event,
                        beforePointer,
                        afterPointer
                    )
                }
            },
            consume: consume
        )
    }

    /// ライブ変換タイマーの発火。返る更新は `processKey` と同じ扱い。
    @discardableResult
    func triggerLiveConvert<Result>(
        session: UInt64,
        surroundingContext: String?,
        surroundingContextAfter: String?,
        consume: (UnsafePointer<NayutaUiUpdate>) -> Result
    ) -> Result? {
        let before = surroundingContext
        let after = surroundingContextAfter
        return withUpdate(
            session: session,
            call: { client, sessionID in
                Self.callWithContext(before: before, after: after) { beforePointer, afterPointer in
                    nayuta_session_trigger_live_convert(
                        client,
                        sessionID,
                        beforePointer,
                        afterPointer
                    )
                }
            },
            consume: consume
        )
    }

    /// 候補の直接選択（候補パネルのクリック）。`index` は一覧全体の通し番号。
    @discardableResult
    func selectCandidate<Result>(
        _ index: Int,
        session: UInt64,
        surroundingContext: String?,
        surroundingContextAfter: String?,
        consume: (UnsafePointer<NayutaUiUpdate>) -> Result
    ) -> Result? {
        let before = surroundingContext
        let after = surroundingContextAfter
        return withUpdate(
            session: session,
            call: { client, sessionID in
                Self.callWithContext(before: before, after: after) { beforePointer, afterPointer in
                    nayuta_session_select_candidate(
                        client,
                        sessionID,
                        index,
                        beforePointer,
                        afterPointer
                    )
                }
            },
            consume: consume
        )
    }

    /// アプリがフォーカスを失った。
    @discardableResult
    func focusOut(session: UInt64) -> Bool {
        withUpdate(
            session: session,
            call: { client, sessionID in nayuta_session_focus_out(client, sessionID) },
            consume: { _ in true }
        ) ?? false
    }

    /// セッションを初期状態へ戻す（確定・マウスクリックでアプリ側から確定を要求されたとき）。
    @discardableResult
    func reset(session: UInt64) -> Bool {
        withUpdate(
            session: session,
            call: { client, sessionID in nayuta_session_reset(client, sessionID) },
            consume: { _ in true }
        ) ?? false
    }

    /// 入力モードをデーモンへ伝える（未確定文字列は確定されて `commit_text` で返ることがある）。
    @discardableResult
    func setInputMode<Result>(
        _ mode: NayutaInputMode,
        session: UInt64,
        consume: (UnsafePointer<NayutaUiUpdate>) -> Result
    ) -> Result? {
        withUpdate(
            session: session,
            call: { client, sessionID in nayuta_session_set_input_mode(client, sessionID, mode) },
            consume: consume
        )
    }

    // MARK: - 設定（キーマップ）

    /// このキーがモード切替キーとして何をするか。キーマップ未取得なら `NAYUTA_MODE_NONE`。
    ///
    /// 判定はデーモンが持つキーマップ（`config.toml` 由来）に一本化してあるので、
    /// 設定アプリで割り当てを変えれば Windows / Linux と同じキーで同じ動作になる。
    func resolveModeKey(_ event: NayutaKeyEvent, open: Bool, composing: Bool) -> NayutaModeAction {
        lock.lock()
        defer { lock.unlock() }

        // 起動直後の 1 打鍵目がモード切替キー（英数 / かな / Option+` 等）でも反応するよう、
        // キーマップ未取得時はここで接続を試みる（失敗時は 2 秒クールダウンで即座に戻る）。
        if keymap == nil {
            _ = connectedClientLocked()
        }
        guard let keymap = keymap else { return NAYUTA_MODE_NONE }
        // `nayuta_keymap_resolve` は `const NayutaKeyEvent *` を取るので、ローカルコピーの
        // アドレスを渡す（Swift の `&` は const ポインタ引数へも渡せる）。
        var keyEvent = event
        return nayuta_keymap_resolve(keymap, &keyEvent, open, composing)
    }

    /// 除外アプリかどうか。判定規則は `nayuta_proto::exclusion` が唯一の正。
    ///
    /// `processName` は実行ファイル名（`Terminal`）、`path` はそのフルパス。
    /// どちらか一方しか取れないアプリもあるため、取れたものだけ渡す。
    func isExcludedApp(processName: String?, path: String?) -> Bool {
        lock.lock()
        defer { lock.unlock() }

        guard let processName = processName, !processName.isEmpty else {
            return false
        }
        if keymap == nil {
            _ = connectedClientLocked()
        }
        guard let keymap = keymap else {
            return false
        }
        if let path = path, !path.isEmpty {
            return processName.withCString { namePointer in
                path.withCString { pathPointer in
                    nayuta_keymap_excludes_app(keymap, namePointer, pathPointer)
                }
            }
        }
        return processName.withCString { namePointer in
            nayuta_keymap_excludes_app(keymap, namePointer, nil)
        }
    }

    // MARK: - 状態

    /// `nayuta_client_status_code` の生値。
    ///
    /// 0 = Loading / 1 = Ready / 2 = Degraded / 3 = Failed / それ以外 = 未接続。
    func statusCode() -> UInt32 {
        lock.lock()
        defer { lock.unlock() }

        guard let client = client else { return UInt32.max }
        return nayuta_client_status_code(client)
    }

    /// メニューに出すエンジン状態。`docs/PROTOCOL.md` の `EngineStatus` に対応する。
    var statusLabel: String {
        switch statusCode() {
        case 0:
            return "Loading"
        case 1:
            return "Ready"
        case 2:
            return "Degraded"
        case 3:
            return "Failed"
        default:
            return "Disconnected"
        }
    }

    /// 接続を保持しているか（メニューの状態表示用）。
    var isConnected: Bool {
        lock.lock()
        defer { lock.unlock() }
        return client != nil
    }

    // MARK: - 内部

    /// 更新ポインタの寿命をこの関数の中で閉じる共通処理。
    ///
    /// - 接続できなければ `nil`
    /// - C ABI が `NULL` を返したら接続を捨てて `nil`（次の打鍵からはクールダウン後）
    /// - `ok == false` も同じく接続を捨てて `nil`（フロントエンドはキーを素通しする）
    private func withUpdate<Result>(
        session: UInt64,
        call: (OpaquePointer, UInt64) -> UnsafeMutablePointer<NayutaUiUpdate>?,
        consume: (UnsafePointer<NayutaUiUpdate>) -> Result
    ) -> Result? {
        lock.lock()
        defer { lock.unlock() }

        guard session != 0, let client = connectedClientLocked() else { return nil }

        guard let update = call(client, session) else {
            ImkitLog.info("nayuta-daemon returned no update; reconnecting after a cooldown")
            invalidateLocked()
            return nil
        }
        defer { nayuta_ui_update_free(update) }

        guard update.pointee.ok else {
            ImkitLog.debug("update reported ok = false; dropping the connection")
            invalidateLocked()
            return nil
        }
        return consume(update)
    }

    /// 文脈（`const char *`）を NULL 許容のまま C ABI へ渡す。
    ///
    /// Swift の `String` は自動で `const char *` へ変換されるが `String?` は変換されないため、
    /// `withCString` の寿命を C 呼び出しの内側に閉じ込める。
    private static func callWithContext<T>(
        before: String?,
        after: String?,
        _ body: (UnsafePointer<CChar>?, UnsafePointer<CChar>?) -> T
    ) -> T {
        if let before = before, let after = after {
            return before.withCString { beforePointer in
                after.withCString { afterPointer in
                    body(beforePointer, afterPointer)
                }
            }
        }
        if let before = before {
            return before.withCString { body($0, nil) }
        }
        if let after = after {
            return after.withCString { body(nil, $0) }
        }
        return body(nil, nil)
    }

    /// `lock` 保持中に呼ぶこと。
    private func connectedClientLocked() -> OpaquePointer? {
        if let client = client { return client }

        if let lastFailureAt = lastFailureAt,
           Date().timeIntervalSince(lastFailureAt) < Self.failureCooldown {
            return nil
        }

        guard let newClient = nayuta_client_new(Self.clientName) else {
            lastFailureAt = Date()
            ImkitLog.info("cannot reach nayuta-daemon; passing keys through for "
                + "\(Int(Self.failureCooldown))s")
            return nil
        }

        client = newClient
        lastFailureAt = nil
        ImkitLog.info("connected to nayuta-daemon")
        refreshKeymapLocked()
        startRefreshTimerLocked()
        return newClient
    }

    /// `lock` 保持中に呼ぶこと。
    ///
    /// 直近の `keymap` スナップショットはデーモン切断中も保持し続け、一時的な再起動中に
    /// モード切替や除外アプリ判定が途切れないようにする（再接続時の `refreshKeymapLocked` で更新）。
    private func invalidateLocked() {
        if let client = client {
            nayuta_client_free(client)
            self.client = nil
        }
        lastFailureAt = Date()
    }

    /// `lock` 保持中に呼ぶこと。
    private func refreshKeymapLocked() {
        guard let client = client else { return }
        guard let fetched = nayuta_client_keymap(client) else {
            // デーモンが落ちていても古いキーマップで動かし続ける（打鍵を止めない）。
            return
        }
        if let previous = keymap {
            nayuta_keymap_free(previous)
        }
        keymap = fetched
        ImkitLog.debug("keymap refreshed")
    }

    /// `lock` 保持中に呼ぶこと。
    private func startRefreshTimerLocked() {
        guard refreshTimer == nil else { return }

        let timer = DispatchSource.makeTimerSource(queue: refreshQueue)
        timer.schedule(
            deadline: .now() + Self.keymapRefreshInterval,
            repeating: Self.keymapRefreshInterval,
            leeway: .milliseconds(500)
        )
        timer.setEventHandler { [weak self] in
            self?.refreshKeymapFromBackground()
        }
        refreshTimer = timer
        timer.resume()
    }

    /// 背景キューからキーマップだけを読み直す（接続は復活させない）。
    private func refreshKeymapFromBackground() {
        lock.lock()
        defer { lock.unlock() }
        refreshKeymapLocked()
    }
}
