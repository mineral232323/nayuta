import AppKit
import InputMethodKit
// `kTSMHilite*`（Text Services Manager の下線種別）は Carbon の定数。
// `mark(forStyle:at:)` へ渡すためだけに使う。
import Carbon

import CNayutaClient
import NayutaCore

/// Nayuta の IMKit コントローラ。
///
/// 役割は **キー入力の正規化と、デーモンが返す `NayutaUiUpdate` の描画** だけ
/// （Dumb Frontend 原則）。ローマ字テーブル・文節状態機械・ライブ変換のタイミング・学習は
/// すべて `nayuta-daemon` が持つので、ここには入力規則を書かない。
///
/// IMKit 特有の落とし穴はコメントで残してある:
///
/// - `handleEvent:client:` は非形式プロトコル（`NSObject (IMKServerInput)`）のメソッドで、
///   Swift からは `handle(_:client:)` として見える。Objective-C のセレクタ名を固定するため
///   `@objc(handleEvent:client:)` を明示する（付け忘れるとイベントが一切届かない）。
/// - `setMarkedText(_:selectionRange:replacementRange:)` の範囲は **UTF-16** 単位。
///   デーモンの `preedit_cursor` は Unicode スカラー単位なので変換は `PreeditModel` が行う。
/// - OS からの入力モード変更は `setValue(_:forTag:client:)` にモード ID 文字列で届く。
///   こちらから `selectMode` を呼び戻すと往復するので、`isSyncingSystemMode` で止める。
/// - 候補パネルは自前の `NSPanel`（`CandidatePanel`）。`IMKCandidates` は使わない。
@objc(NayutaInputController)
final class NayutaInputController: IMKInputController {
    /// 日本語（ひらがな）モードの ID。`Info.plist.in` の `tsInputModeListKey` と一致させること。
    private static let japaneseModeID = "dev.nayuta.inputmethod.Nayuta.Japanese"

    /// 直接入力（英数）モードの ID。
    private static let romanModeID = "dev.nayuta.inputmethod.Nayuta.Roman"

    /// デーモンのセッション ID。`0` は未生成。
    private var sessionID: UInt64 = 0

    /// 日本語モードか（フロントエンドが正を持つ。デーモンへは `setInputMode` で都度伝える）。
    private var isJapaneseMode: Bool = true

    /// 直前の描画でマーク済み文字列を出したか。空になったときに確実に消すために持つ。
    private var isPreeditVisible: Bool = false

    /// 直前のプリエディット文字列。`commitComposition(_:)` で確定するために持つ。
    private var currentPreeditText: String = ""

    /// ライブ変換タイマー。`has_live_timer` が来るたびに張り直す。
    private var liveTimer: Timer?

    /// 候補パネル。コントローラごとに 1 つ持つ（アプリを切り替えても再利用する）。
    private var candidatePanel: CandidatePanel?

    /// 自分から `selectMode(_:)` を呼んでいる間だけ真。OS が `setValue` を呼び返すのを無視する。
    private var isSyncingSystemMode: Bool = false

    /// 置換範囲を指定しないときの IMKit 標準値。
    private static let notFoundRange = NSRange(location: NSNotFound, length: NSNotFound)

    /// 直近の描画に使ったクライアント。`IMKTextInput` は class-bound 宣言を持たない
    /// Objective-C プロトコルのため、`weak` 保持できるよう `AnyObject` で持つ。
    private weak var lastClientObject: AnyObject?

    /// `sender` → キャッシュ → `IMKInputController.client()` の順で有効なクライアントを返す。
    private func resolveClient(_ sender: Any? = nil) -> IMKTextInput? {
        if let direct = sender as? IMKTextInput {
            lastClientObject = sender as AnyObject
            return direct
        }
        if let cached = lastClientObject as? IMKTextInput {
            return cached
        }
        return self.client()
    }

    deinit {
        // `deinit` がメインスレッドで走る保証は無い（IMKServer が最後の参照を別スレッドで
        // 手放すことがある）。AppKit のオブジェクトは main 以外から触らない。
        let timer = liveTimer
        let panel = candidatePanel
        liveTimer = nil
        candidatePanel = nil
        if Thread.isMainThread {
            timer?.invalidate()
            panel?.hide()
        } else {
            DispatchQueue.main.async {
                timer?.invalidate()
                panel?.hide()
            }
        }

        // セッションを消さないとデーモン側に未確定文字列が残るため必ず破棄する。
        let session = sessionID
        sessionID = 0
        if session != 0 {
            DaemonConnection.shared.destroySession(session)
        }
    }

    // MARK: - キー入力

    override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let event = event, event.type == .keyDown else { return false }

        let textClient = resolveClient(sender)

        // 除外アプリでは一切のキーを奪わない（候補もプリエディットも出さない）。
        if isExcludedApp(client: textClient) {
            hideCandidates()
            stopLiveTimer()
            return false
        }

        guard let keyEvent = translate(event) else { return false }

        // モード切替キー（JIS 英数/かな、Option+`、Ctrl+Space 等）はデーモンのキーマップが
        // 決める。設定アプリで割り当てを変えれば Windows / Linux と同じキーで同じ動作になる。
        let modeAction = DaemonConnection.shared.resolveModeKey(
            keyEvent,
            open: isJapaneseMode,
            composing: isPreeditVisible
        )
        if modeAction != NAYUTA_MODE_NONE {
            let targetJapanese: Bool
            if modeAction == NAYUTA_MODE_TOGGLE {
                targetJapanese = !isJapaneseMode
            } else if modeAction == NAYUTA_MODE_HIRAGANA {
                targetJapanese = true
            } else {
                // `NAYUTA_MODE_ALPHANUMERIC`
                targetJapanese = false
            }

            if targetJapanese != isJapaneseMode {
                applyMode(japanese: targetJapanese, client: textClient, syncSystemIndicator: true)
            }
            return true
        }

        // Command 併用はアプリの操作（コピー・貼り付け・アプリ切替）なので触らない。
        // キーマップで明示的に割り当てられている場合だけ、上のモード切替で消費される。
        if event.modifierFlags.contains(.command) {
            return false
        }

        guard ensureSession(client: textClient) else { return false }

        let context = SurroundingContext.extract(from: textClient)
        let result = DaemonConnection.shared.processKey(
            session: sessionID,
            event: keyEvent,
            surroundingContext: context.before,
            surroundingContextAfter: context.after
        ) { update in
            RenderState(update: update)
        }

        guard let state = result else {
            // デーモンに届かなかった。このセッション ID はもう使えないので捨て、
            // キーはそのままアプリへ渡す（打てなくなるより、日本語にならないほうがまし）。
            sessionID = 0
            clearClientPreeditIfNeeded(textClient)
            hideCandidates()
            stopLiveTimer()
            return false
        }

        render(state, client: textClient)

        if ImkitLog.isDebugEnabled {
            ImkitLog.debug(
                "keyDown code=\(event.keyCode) handled=\(state.handled) "
                    + "flags=\(event.modifierFlags.rawValue)"
            )
        }
        return state.handled
    }

    // MARK: - IMKStateSetting / ライフサイクル

    override func activateServer(_ sender: Any!) {
        super.activateServer(sender)

        _ = resolveClient(sender)
        ImkitLog.debug("activated (mode: \(isJapaneseMode ? "hiragana" : "alphanumeric"))")
    }

    override func deactivateServer(_ sender: Any!) {
        stopLiveTimer()
        hideCandidates()

        let textClient = resolveClient(sender)
        // 変換途中でアプリを切り替えたとき、画面上の Marked Text を消さないと元のアプリに
        // 下線付き未確定文字が取り残される（PROTOCOL.md §3.2.5 の FocusOut 契約）。
        clearClientPreeditIfNeeded(textClient)

        // 入力途中でアプリを離れたときはデーモン側の状態も畳んでおく
        // （戻ってきたときに古い文節が候補に出ないようにする）。
        if sessionID != 0 {
            DaemonConnection.shared.focusOut(session: sessionID)
        }
        lastClientObject = nil

        super.deactivateServer(sender)
    }

    override func commitComposition(_ sender: Any!) {
        // マウスクリックなどでアプリ側から「今すぐ確定して」と呼ばれる経路。
        // プリエディットを持っていればそのままアプリへ渡してからデーモンを初期化する。
        stopLiveTimer()
        hideCandidates()

        let textClient = resolveClient(sender)
        if !currentPreeditText.isEmpty {
            textClient?.insertText(
                currentPreeditText,
                replacementRange: Self.notFoundRange
            )
        }
        isPreeditVisible = false
        currentPreeditText = ""

        if sessionID != 0 {
            DaemonConnection.shared.reset(session: sessionID)
        }
    }

    override func setValue(_ value: Any!, forTag tag: Int, client sender: Any!) {
        // 自分で `selectMode(_:)` を呼ぶと OS が `setValue` を呼び返してくる。これを処理すると
        // 「OS → こちら → OS …」の往復になるので、同期中は無視する。
        if isSyncingSystemMode { return }

        // OS（メニューバーの入力ソース切替・CapsLock・システムショートカット）からの
        // モード変更はここへモード ID 文字列として届く。タグの数値は OS のバージョンで揺れる
        // うえ文書化もされていないため、値がモード ID かどうかで判定する。
        guard let modeID = value as? String else {
            super.setValue(value, forTag: tag, client: sender)
            return
        }

        let targetJapanese: Bool
        if modeID == Self.japaneseModeID {
            targetJapanese = true
        } else if modeID == Self.romanModeID {
            targetJapanese = false
        } else {
            super.setValue(value, forTag: tag, client: sender)
            return
        }

        if targetJapanese != isJapaneseMode {
            // OS 発の変更なので `selectMode` では返さない（返すと OS と往復する）。
            applyMode(
                japanese: targetJapanese,
                client: resolveClient(sender),
                syncSystemIndicator: false
            )
        }
    }

    // MARK: - メニュー

    override func menu() -> NSMenu! {
        let menu = NSMenu(title: "Nayuta")

        // エンジンの状態を 1 行目に出す（設定アプリを開かずに不調を切り分けられる）。
        let statusItem = NSMenuItem(
            title: "Nayuta: \(DaemonConnection.shared.statusLabel)",
            action: nil,
            keyEquivalent: ""
        )
        statusItem.isEnabled = false
        menu.addItem(statusItem)
        menu.addItem(.separator())

        let settingsItem = NSMenuItem(
            title: "Nayuta 設定…",
            action: #selector(openSettings(_:)),
            keyEquivalent: ""
        )
        settingsItem.target = self
        menu.addItem(settingsItem)

        return menu
    }

    @objc private func openSettings(_ sender: Any?) {
        // 設定アプリ（Tauri 製）はバンドルの `Contents/Helpers/` に同梱されている。
        // `packaging/macos/build-bundle.sh` がこのパスへ配置する。
        let helper = Bundle.main.bundleURL
            .appendingPathComponent("Contents/Helpers/Nayuta Settings.app", isDirectory: true)

        guard FileManager.default.fileExists(atPath: helper.path) else {
            ImkitLog.error("Nayuta Settings.app is not bundled at \(helper.path)")
            return
        }

        let configuration = NSWorkspace.OpenConfiguration()
        configuration.activates = true
        NSWorkspace.shared.openApplication(at: helper, configuration: configuration) { _, error in
            if let error = error {
                ImkitLog.error("cannot open Nayuta Settings: \(error.localizedDescription)")
            }
        }
    }

    // MARK: - キー変換

    private func translate(_ event: NSEvent) -> NayutaKeyEvent? {
        let flags = event.modifierFlags
        let input = KeyTranslatorInput(
            keyCode: event.keyCode,
            characters: event.characters,
            charactersIgnoringModifiers: event.charactersIgnoringModifiers,
            shift: flags.contains(.shift),
            control: flags.contains(.control),
            option: flags.contains(.option),
            command: flags.contains(.command)
        )
        return KeyTranslator.translate(input)
    }

    // MARK: - モード

    /// モードを切り替える。
    ///
    /// - Parameters:
    ///   - syncSystemIndicator: 真なら OS 側の入力ソース表示（メニューバーの「あ / A」）も
    ///     同期する。OS 発の変更を処理するときは偽（往復してループするため）。
    private func applyMode(japanese: Bool, client: IMKTextInput?, syncSystemIndicator: Bool) {
        isJapaneseMode = japanese

        // 変換途中でモードを変えた場合、デーモンは未確定文字列を確定して `commit_text` で
        // 返す。ここで描画しないと入力途中の文字が消えるので、必ず `render` まで通す。
        if sessionID != 0 {
            let result = DaemonConnection.shared.setInputMode(
                japanese ? NAYUTA_INPUT_HIRAGANA : NAYUTA_INPUT_ALPHANUMERIC,
                session: sessionID
            ) { update in
                RenderState(update: update)
            }

            if let state = result {
                render(state, client: client)
            } else {
                // デーモンが落ちた。セッション ID は無効になったので捨てる。
                sessionID = 0
            }
        }

        if syncSystemIndicator {
            syncSystemModeIndicator(client, japanese: japanese)
        }

        ImkitLog.info("input mode: \(japanese ? "hiragana" : "alphanumeric")")
    }

    /// メニューバーの「あ / A」表示を実際のモードへ合わせる。
    ///
    /// `IMKTextInput` のモード指定メソッドは、公開ヘッダと実機のランタイムで名前が揺れる
    /// （`selectMode:` と `selectInputMode:` の両方が観測されている）。ここは表示の同期だけで
    /// 失敗しても入力には影響しないため、コンパイル時のシグネチャに依存せず「応答した
    /// セレクタを呼ぶ」形にしてビルドと実機の両方で壊れないようにする。
    /// どちらも実装していないクライアントでは、メニューバーのアイコンだけが同期されない。
    ///
    /// 呼び出し中は `isSyncingSystemMode` を立てる。OS はこの直後に `setValue(_:forTag:client:)`
    /// を呼び返してくるため、処理すると「OS → こちら → OS …」の往復になる。
    private func syncSystemModeIndicator(_ client: IMKTextInput?, japanese: Bool) {
        guard let client = client as? NSObject else { return }
        let modeID = japanese ? Self.japaneseModeID : Self.romanModeID

        isSyncingSystemMode = true
        defer { isSyncingSystemMode = false }

        for name in ["selectMode:", "selectInputMode:"] {
            let selector = NSSelectorFromString(name)
            guard client.responds(to: selector) else { continue }
            _ = client.perform(selector, with: modeID)
            return
        }
        ImkitLog.debug("client does not accept selectMode:; skipping the menu icon sync")
    }

    // MARK: - セッション

    /// セッションが無ければ作る。作れなければ偽（呼び出し側はキーを素通しする）。
    @discardableResult
    private func ensureSession(client: IMKTextInput?) -> Bool {
        if sessionID != 0 { return true }

        let created = DaemonConnection.shared.createSession()
        guard created != 0 else { return false }
        sessionID = created

        // デーモンのセッションは既定がひらがなモード。英数モードで入力を始めるときは
        // 作った直後に一度だけ伝える（そうしないと最初の 1 打鍵が日本語として解釈される）。
        if !isJapaneseMode {
            let result = DaemonConnection.shared.setInputMode(
                NAYUTA_INPUT_ALPHANUMERIC,
                session: created
            ) { update in
                RenderState(update: update)
            }

            guard let state = result else {
                DaemonConnection.shared.destroySession(created)
                sessionID = 0
                return false
            }
            render(state, client: client)
        }
        return true
    }

    // MARK: - 描画

    /// `NayutaUiUpdate` から取り出した、描画に必要な値だけを持つ軽量な構造体。
    ///
    /// `DaemonConnection.processKey` は自分の `lock` を保持したまま `consume` を呼ぶ。
    /// ここで IMKit の描画（`setMarkedText` / `insertText`）まで行うと、アプリによっては
    /// 同期で `commitComposition` や `setValue` が返ってきて `DaemonConnection` へ再入し、
    /// 再帰ロックではない `NSLock` がデッドロックする。そのため `consume` では値の取り出しだけを
    /// 行い、AppKit / IMKit の更新は `processKey` が戻ってから行う。
    private struct RenderState {
        let preedit: PreeditSnapshot
        let candidates: CandidatePage?
        let commitText: String?
        let handled: Bool
        let hasLiveTimer: Bool
        let liveAfterMilliseconds: UInt32
        let hasMode: Bool
        let mode: NayutaInputMode

        /// `update` はこの初期化の間だけ有効（呼び出し側がすぐ解放する）。
        init(update: UnsafePointer<NayutaUiUpdate>) {
            let value = update.pointee

            preedit = PreeditModel.build(from: update)
            candidates = CandidatePage.from(update: update)

            if let commit = value.commit_text, let text = String(validatingUTF8: commit) {
                commitText = text.isEmpty ? nil : text
            } else {
                commitText = nil
            }

            handled = value.handled
            hasLiveTimer = value.has_live_timer
            liveAfterMilliseconds = value.live_convert_after_ms
            hasMode = value.has_mode
            mode = value.mode
        }
    }

    /// 取り出した状態を画面へ反映する。**`processKey` などが戻ったあとに呼ぶこと。**
    private func render(_ state: RenderState, client: IMKTextInput?) {
        if let client = client {
            lastClientObject = client as AnyObject
        }

        // 1. 確定文字を先に挿入し、そのあとプリエディットを差し替える。逆順にすると
        //    アプリによってはマーク済み文字列の置換範囲がずれる。
        if let commit = state.commitText {
            client?.insertText(commit, replacementRange: Self.notFoundRange)
        }

        // 2. プリエディット（マーク済み文字列）。
        if !state.preedit.isEmpty {
            client?.setMarkedText(
                attributedPreedit(state.preedit),
                selectionRange: state.preedit.selectionRange,
                replacementRange: Self.notFoundRange
            )
            isPreeditVisible = true
            currentPreeditText = state.preedit.fullText
        } else {
            if isPreeditVisible && state.commitText == nil {
                // 空文字列を明示的に渡さないと、下線だけ残るアプリがある。
                client?.setMarkedText(
                    "",
                    selectionRange: NSRange(location: 0, length: 0),
                    replacementRange: Self.notFoundRange
                )
            }
            isPreeditVisible = false
            currentPreeditText = ""
        }

        // 3. デーモン側でモードが変わった場合（設定アプリの変更など）に追従する。
        //    OS 発の扱いなので `selectMode` では返さない（往復してループする）。
        if state.hasMode {
            isJapaneseMode = (state.mode == NAYUTA_INPUT_HIRAGANA)
        }

        // 4. 候補パネル。
        if let page = state.candidates, !page.items.isEmpty {
            showCandidates(page, client: client)
        } else {
            hideCandidates()
        }

        // 5. ライブ変換タイマー。
        if state.hasLiveTimer {
            scheduleLiveConvert(afterMilliseconds: state.liveAfterMilliseconds)
        } else {
            stopLiveTimer()
        }
    }

    /// プリエディットを下線付きの属性文字列にする。
    ///
    /// 文節の区切りは「下線の太さ / 種類 + TSM のヒント属性」で表す（Windows 版
    /// `display_attr.rs` と同じ考え方）。`mark(forStyle:at:)` は IMKInputController が持つ
    /// ユーティリティで、アプリが解釈できる下線属性の辞書を返す。
    private func attributedPreedit(_ snapshot: PreeditSnapshot) -> NSAttributedString {
        let text = NSMutableAttributedString(string: snapshot.fullText)
        let length = text.length

        for segment in snapshot.segments {
            let range = segment.utf16Range
            guard range.location != NSNotFound,
                  range.length > 0,
                  range.location + range.length <= length else { continue }

            var attributes: [NSAttributedString.Key: Any] = [
                .underlineStyle: underlineStyle(for: segment.style),
                .underlineColor: NSColor.labelColor,
            ]
            for (key, value) in markAttributes(style: hiliteStyle(for: segment.style), range: range) {
                attributes[key] = value
            }
            if segment.style == NAYUTA_PREEDIT_SELECTED {
                // 選択中の文節は背景でも示す（アプリによっては下線の太さが見えない）。
                attributes[.backgroundColor] = NSColor.selectedTextBackgroundColor
                    .withAlphaComponent(0.35)
            }
            text.addAttributes(attributes, range: range)
        }
        return text
    }

    private func underlineStyle(for style: NayutaPreeditStyle) -> Int {
        if style == NAYUTA_PREEDIT_SELECTED {
            return NSUnderlineStyle.thick.rawValue
        }
        if style == NAYUTA_PREEDIT_AMBIGUOUS {
            return NSUnderlineStyle.single.rawValue | NSUnderlineStyle.patternDot.rawValue
        }
        // `NAYUTA_PREEDIT_PLAIN` / `NAYUTA_PREEDIT_UNDERLINE`
        return NSUnderlineStyle.single.rawValue
    }

    private func hiliteStyle(for style: NayutaPreeditStyle) -> Int {
        if style == NAYUTA_PREEDIT_SELECTED {
            return Int(kTSMHiliteSelectedConvertedText)
        }
        if style == NAYUTA_PREEDIT_AMBIGUOUS {
            return Int(kTSMHiliteConvertedText)
        }
        // `NAYUTA_PREEDIT_PLAIN` / `NAYUTA_PREEDIT_UNDERLINE`
        return Int(kTSMHiliteSelectedRawText)
    }

    /// `mark(forStyle:at:)` が返す辞書（キーは `NSString`）を `NSAttributedString` 用へ詰め替える。
    private func markAttributes(style: Int, range: NSRange) -> [NSAttributedString.Key: Any] {
        guard let marked = mark(forStyle: style, at: range) else { return [:] }

        var attributes: [NSAttributedString.Key: Any] = [:]
        attributes.reserveCapacity(marked.count)
        for (key, value) in marked {
            guard let name = key as? String else { continue }
            attributes[NSAttributedString.Key(rawValue: name)] = value
        }
        return attributes
    }

    // MARK: - 候補パネル

    private func ensureCandidatePanel() -> CandidatePanel {
        if let panel = candidatePanel { return panel }

        let panel = CandidatePanel()
        // クリックはパネルをアクティブにしないので、選択はここから直接デーモンへ流す。
        panel.onSelect = { [weak self] index in
            self?.selectCandidate(index)
        }
        candidatePanel = panel
        return panel
    }

    private func showCandidates(_ page: CandidatePage, client: IMKTextInput?) {
        let panel = ensureCandidatePanel()

        var caretRect = CGRect(x: 0, y: 0, width: 1, height: 16)
        if let client = client {
            var lineRect = NSRect.zero
            _ = client.attributes(forCharacterIndex: 0, lineHeightRectangle: &lineRect)
            let isOriginDummy = (lineRect.origin == .zero && lineRect.width == 0)
            if lineRect.width.isFinite,
               lineRect.height.isFinite,
               lineRect.height > 0,
               !isOriginDummy {
                caretRect = lineRect
            } else {
                // キャレット矩形を返さない、または原点 (0, 0) ダミーを返すアプリ
                // （ターミナル系・Electron 系の一部）では、左下隅に飛ばないようマウス位置付近へ出す。
                let mouse = NSEvent.mouseLocation
                if mouse.x.isFinite, mouse.y.isFinite {
                    caretRect = CGRect(x: mouse.x, y: mouse.y, width: 1, height: 16)
                }
            }
        }

        if ImkitLog.isDebugEnabled {
            ImkitLog.debug(
                "candidates page=\(page.currentPage)/\(page.totalPages) "
                    + "rows=\(page.items.count) caret=\(caretRect)"
            )
        }

        panel.show(page: page, caretRect: caretRect)
    }

    private func hideCandidates() {
        candidatePanel?.hide()
    }

    /// 画面上に表示中の Marked Text があれば空文字列で消去し、内部フラグを下ろす。
    private func clearClientPreeditIfNeeded(_ client: IMKTextInput?) {
        if isPreeditVisible {
            client?.setMarkedText(
                "",
                selectionRange: NSRange(location: 0, length: 0),
                replacementRange: Self.notFoundRange
            )
        }
        isPreeditVisible = false
        currentPreeditText = ""
    }

    /// 候補の直接選択（パネルのクリック）。`index` は一覧全体の通し番号。
    private func selectCandidate(_ index: Int) {
        guard sessionID != 0, let client = resolveClient() else { return }

        let context = SurroundingContext.extract(from: client)
        let result = DaemonConnection.shared.selectCandidate(
            index,
            session: sessionID,
            surroundingContext: context.before,
            surroundingContextAfter: context.after
        ) { update in
            RenderState(update: update)
        }

        guard let state = result else {
            sessionID = 0
            clearClientPreeditIfNeeded(client)
            hideCandidates()
            stopLiveTimer()
            return
        }
        render(state, client: client)
    }

    // MARK: - ライブ変換

    private func scheduleLiveConvert(afterMilliseconds milliseconds: UInt32) {
        stopLiveTimer()

        // 0ms が来ても RunLoop を塞がないよう下限を置く。
        let interval = max(0.02, TimeInterval(milliseconds) / 1000.0)
        let timer = Timer(timeInterval: interval, repeats: false) { [weak self] _ in
            self?.onLiveTimerFired()
        }
        // アプリがイベント追跡中（メニュー表示・スクロール）でも発火させるため `.common` へ入れる。
        RunLoop.main.add(timer, forMode: .common)
        liveTimer = timer
    }

    private func stopLiveTimer() {
        liveTimer?.invalidate()
        liveTimer = nil
    }

    private func onLiveTimerFired() {
        liveTimer = nil
        guard sessionID != 0, let client = resolveClient() else { return }

        let context = SurroundingContext.extract(from: client)
        let result = DaemonConnection.shared.triggerLiveConvert(
            session: sessionID,
            surroundingContext: context.before,
            surroundingContextAfter: context.after
        ) { update in
            RenderState(update: update)
        }

        guard let state = result else {
            sessionID = 0
            clearClientPreeditIfNeeded(client)
            hideCandidates()
            stopLiveTimer()
            return
        }
        render(state, client: client)
    }

    // MARK: - ホストアプリ

    /// 設定アプリで「除外アプリ」に入っているか。
    ///
    /// 除外対象では IME が一切キーを奪わない。判定（名前・パスの照合規則）は
    /// `nayuta_proto::exclusion` に一本化してあるので、ここでは実行ファイル名とパスを渡すだけ。
    private func isExcludedApp(client: IMKTextInput?) -> Bool {
        var application: NSRunningApplication?
        if let client = client,
           let bundleID = client.bundleIdentifier(),
           !bundleID.isEmpty {
            application = NSRunningApplication
                .runningApplications(withBundleIdentifier: bundleID)
                .first
        }
        if application == nil {
            application = NSWorkspace.shared.frontmostApplication
        }
        guard let application = application else { return false }

        // 実行ファイル名（`Terminal`）とフルパスの両方を渡す。どちらか一方しか取れない
        // アプリもあるため、取れたものだけ渡す。
        let processName = application.executableURL?.lastPathComponent ?? application.localizedName
        let path = application.executableURL?.path ?? application.bundleURL?.path
        guard let processName = processName, !processName.isEmpty else { return false }

        return DaemonConnection.shared.isExcludedApp(processName: processName, path: path)
    }
}
