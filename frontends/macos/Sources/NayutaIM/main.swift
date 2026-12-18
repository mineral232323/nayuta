import AppKit
import InputMethodKit

// `Nayuta.app/Contents/MacOS/Nayuta`（IMKit デーモン）のエントリポイント。
//
// `NSApplicationMain` も nib も使わない素の IMKServer 起動なので、Info.plist の
// `LSUIElement` に加えて明示的に `.accessory`（Dock 非表示・メニューバー表示）にしておく。

ImkitLog.info("Nayuta を起動します (pid: \(ProcessInfo.processInfo.processIdentifier))")

// IME は Dock に出さず、常駐プロセスとしてだけ動かす。
_ = NSApplication.shared.setActivationPolicy(.accessory)

let bundle = Bundle.main
// Info.plist の 2 つのキーは packaging/macos/build-bundle.sh が埋めた値と必ず一致させる。
// ここがずれると IMKServer が mach サービスを公開できず、入力ソースを選んでも何も起きない
//（ログにも何も出ないので、まずここを疑う）。
/// `Info.plist` の文字列を取り出す。空文字と空白だけの値は「無い」と扱う。
private func infoString(_ key: String) -> String? {
    guard let raw = bundle.infoDictionary?[key] as? String else { return nil }
    let value = raw.trimmingCharacters(in: .whitespacesAndNewlines)
    return value.isEmpty ? nil : value
}

let connectionName = infoString("InputMethodConnectionName")
    ?? "dev.nayuta.inputmethod.Nayuta_Connection"
let bundleIdentifier = infoString("CFBundleIdentifier")
    ?? "dev.nayuta.inputmethod.Nayuta"

// IMKServer は接続のたびに Info.plist の `InputMethodServerControllerClass`
//（`NayutaInputController`）のインスタンスを作る。ここで参照を保持しないと即座に解放され、
// 最初のキー入力でクラッシュする。main.swift のトップレベル定数はグローバル変数なので、
// プロセス寿命いっぱい保持される。
let server = IMKServer(name: connectionName, bundleIdentifier: bundleIdentifier)
if server == nil {
    ImkitLog.error(
        "IMKServer を作成できませんでした (connection: \(connectionName), bundle: \(bundleIdentifier))"
    )
    exit(EXIT_FAILURE)
}
ImkitLog.info("IMKServer を公開しました (connection: \(connectionName))")

NSApplication.shared.run()
