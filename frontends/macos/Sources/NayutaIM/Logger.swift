import Foundation
import os

/// IMKit フロントエンドのログ出力。
///
/// - `os.Logger`（subsystem `dev.nayuta.inputmethod.Nayuta` / category `imkit`）:
///   Console.app や `log stream --predicate 'subsystem == "dev.nayuta.inputmethod.Nayuta"'` で見る。
/// - `~/Library/Logs/Nayuta/imkit.log`: ターミナルから `tail -f` で追う。GUI プロセスである
///   IMKit は標準出力を持たないため、実機デバッグの主経路はこちらになる。
///
/// 既定レベルは `info` で、打鍵内容（文字・キーコード）は一切残さない。
/// `NAYUTA_MACOS_LOG=debug` を設定するか、`~/Library/Application Support/nayuta/debug_imkit`
/// ファイルを作ったときだけ `debug` がキーコードや矩形座標を出力する。
enum ImkitLog {
    /// 詳細ログが有効か。重い文字列を組み立てる前に呼び出し側で判定してよい。
    static var isDebugEnabled: Bool { writer.isDebugEnabled }

    /// 起動・モード切替・デーモン接続の成否など、常時残してよい情報。
    static func info(_ message: @autoclosure () -> String) {
        writer.write(level: .info, message())
    }

    /// 打鍵・描画の詳細。無効時は `message` を評価すらしない
    /// （キー文字列がログへ流れる経路を構造的に断つため）。
    static func debug(_ message: @autoclosure () -> String) {
        guard writer.isDebugEnabled else { return }
        writer.write(level: .debug, message())
    }

    /// 復旧できない失敗（デーモン接続断・設定アプリ不在など）。
    static func error(_ message: @autoclosure () -> String) {
        writer.write(level: .error, message())
    }

    private static let writer = Writer()

    /// ログ 1 行の重大度。`os.Logger` のメソッドとファイル出力の接頭辞を 1 箇所で対応させる。
    private enum Level {
        case info
        case debug
        case error

        var prefix: String {
            switch self {
            case .info: return "I"
            case .debug: return "D"
            case .error: return "E"
            }
        }
    }

    /// 実体。`ImkitLog` の static プロパティとしてプロセス寿命いっぱい 1 つだけ持つ。
    private final class Writer {
        private static let subsystem = "dev.nayuta.inputmethod.Nayuta"
        private static let category = "imkit"

        /// ログ追記のタイムスタンプ。`locale` を固定しないと環境によって日付順が変わる。
        private static let formatter: DateFormatter = {
            let formatter = DateFormatter()
            formatter.locale = Locale(identifier: "en_US_POSIX")
            formatter.timeZone = TimeZone.current
            formatter.dateFormat = "yyyy-MM-dd HH:mm:ss.SSS"
            return formatter
        }()

        private let osLogger = os.Logger(subsystem: Writer.subsystem, category: Writer.category)
        private let lock = NSLock()
        private let logURL: URL?

        let isDebugEnabled: Bool

        init() {
            isDebugEnabled = Writer.debugRequested()
            logURL = Writer.prepareLogFile()
        }

        func write(level: Level, _ message: String) {
            lock.lock()
            let line = "\(Writer.formatter.string(from: Date())) [\(level.prefix)] \(message)"
            lock.unlock()

            // `privacy: .public` を付けないと Console.app で伏字になり実機デバッグに使えない。
            // 機微な情報を載せないのは呼び出し側の責務（`info` / `debug` の使い分けで担保する）。
            switch level {
            case .error:
                osLogger.error("\(line, privacy: .public)")
            case .debug:
                osLogger.debug("\(line, privacy: .public)")
            case .info:
                osLogger.info("\(line, privacy: .public)")
            }

            append(line)
        }

        private func append(_ line: String) {
            guard let url = logURL, let data = "\(line)\n".data(using: .utf8) else { return }

            lock.lock()
            defer { lock.unlock() }
            if let handle = try? FileHandle(forWritingTo: url) {
                defer { try? handle.close() }
                _ = try? handle.seekToEnd()
                try? handle.write(contentsOf: data)
            } else {
                // ログファイルが消された（後片付け・ローテーション）ときは作り直して 1 行だけ書く。
                try? data.write(to: url)
            }
        }

        /// 詳細ログの有効条件: 環境変数 `NAYUTA_MACOS_LOG=debug` かマーカーファイルの存在。
        ///
        /// IMKit は Finder やシステム設定から起動されるため環境変数を渡しにくい。
        /// その場合はマーカーファイル 1 つで切り替えられるようにしてある。
        private static func debugRequested() -> Bool {
            if ProcessInfo.processInfo.environment["NAYUTA_MACOS_LOG"] == "debug" { return true }
            let marker = homeDirectory
                .appendingPathComponent("Library/Application Support/nayuta", isDirectory: true)
                .appendingPathComponent("debug_imkit", isDirectory: false)
            return FileManager.default.fileExists(atPath: marker.path)
        }

        /// `~/Library/Logs/Nayuta/imkit.log` を用意する。作れない環境では `os.Logger` だけになる。
        private static func prepareLogFile() -> URL? {
            let fileManager = FileManager.default
            let directory = homeDirectory.appendingPathComponent("Library/Logs/Nayuta", isDirectory: true)
            do {
                try fileManager.createDirectory(at: directory, withIntermediateDirectories: true)
            } catch {
                return nil
            }
            let url = directory.appendingPathComponent("imkit.log", isDirectory: false)
            if !fileManager.fileExists(atPath: url.path) {
                // 失敗しても `os.Logger` 側には出るので、ここでは握り潰す。
                _ = fileManager.createFile(atPath: url.path, contents: nil, attributes: nil)
            }
            return url
        }

        private static var homeDirectory: URL {
            FileManager.default.homeDirectoryForCurrentUser
        }
    }
}
