import Foundation

import Carbon
import InputMethodKit
import NayutaCore

/// フォーカス中のアプリから、カーソル前後の文脈だけを読む。
///
/// 変換品質（同音語の選択）はデーモン側で前後文脈を見て決めるが、そのためには
/// フロントエンドが「今カーソルの前後に何が書かれているか」を渡す必要がある。
/// ただし次の 2 点を守る:
///
/// 1. **セキュア入力中は読まない** — パスワード欄などで `IsSecureEventInputEnabled()` が真の
///    ときは `(nil, nil)` を返す。キーロガーと同じ経路を作らないための必須条件。
/// 2. **ドキュメント全体をコピーしない** — `attributedSubstring(from:)` に渡す範囲は
///    カーソル前 128 / 後 64 UTF-16 に固定する。巨大なファイルを開いているエディタでも
///    打鍵ごとのコピーが走らない。
///
/// 前方は「カーソルで終わる範囲」なので必ず文書内に収まる。後方はカーソルが文書末尾にあると
/// 範囲が文書長を越えるため、要求する長さを 64 UTF-16 単位に抑えてある（越えた分を返さない
/// アプリがほとんどだが、念のため最小限に抑えている）。範囲が取れないアプリでは
/// `nil` を返し、デーモンは前方文脈だけで変換する。
enum SurroundingContext {
    /// デーモンへ渡すカーソル前の最大文字数（書記素クラスタ単位）。
    static let maxBeforeCharacters = 64

    /// デーモンへ渡すカーソル後の最大文字数。
    static let maxAfterCharacters = 32

    /// 実際にエディタから取得するカーソル前の UTF-16 長。
    /// サロゲートペアや結合文字が混ざっても `maxBeforeCharacters` 文字を確保できるよう広めに取る。
    static let fetchBeforeUTF16 = 128

    /// 実際にエディタから取得するカーソル後の UTF-16 長。
    static let fetchAfterUTF16 = 64

    /// カーソル前後の文脈。取れない（または取ってはいけない）ときは `nil`。
    static func extract(from client: IMKTextInput?) -> (before: String?, after: String?) {
        // パスワード入力欄・ロック画面など。ここで読むと OS のセキュリティモデルを破ることになる。
        if IsSecureEventInputEnabled() {
            return (nil, nil)
        }
        guard let client = client else { return (nil, nil) }

        let selection = client.selectedRange()
        // `NSNotFound` は「選択位置が分からない」アプリ（ターミナル系で多い）。
        guard selection.location != NSNotFound else { return (nil, nil) }

        // 変換中（Marked Text 表示中）は `selectedRange()` が未確定プリエディット内部や末尾を
        // 指すため、そのまま読むと未確定文字自身が確定済み文脈としてデーモンへ混入する。
        // Marked Text があるときはその開始位置より前・終了位置より後ろを読む。
        let marked = client.markedRange()
        let beforeEnd: Int
        let afterStart: Int
        if marked.location != NSNotFound && marked.length > 0 {
            beforeEnd = marked.location
            afterStart = marked.location + marked.length
        } else {
            beforeEnd = selection.location
            afterStart = selection.location + selection.length
        }

        // `NSTextView` 系はドキュメント末尾を超える NSRange を `attributedSubstring(from:)` に
        // 渡すと Objective-C の `NSRangeException`（Swift ではキャッチ不能）を投げることがある。
        // `client.length()` が有効なときは必ず総長以内にクランプし、総長不明時は後方取得を行わない。
        let totalLength = client.length()
        let hasKnownLength = (totalLength != NSNotFound && totalLength >= 0)
        let clampedBeforeEnd = hasKnownLength ? min(beforeEnd, totalLength) : beforeEnd

        var before: String?
        if clampedBeforeEnd > 0 {
            let length = min(fetchBeforeUTF16, clampedBeforeEnd)
            let range = NSRange(location: clampedBeforeEnd - length, length: length)
            if let text = substring(of: client, range: range) {
                // 取得した文字列の末尾がプリエディット直前なので、そこから前方へ `maxBeforeCharacters` 文字。
                before = ContextSlice.beforeCursor(
                    in: text,
                    utf16Cursor: text.utf16.count,
                    maxChars: maxBeforeCharacters
                )
            }
        }

        var after: String?
        if hasKnownLength && afterStart < totalLength {
            let length = min(fetchAfterUTF16, totalLength - afterStart)
            if let text = substring(of: client, range: NSRange(location: afterStart, length: length)) {
                // 取得した文字列の先頭がプリエディット直後。
                after = ContextSlice.afterCursor(
                    in: text,
                    utf16Cursor: 0,
                    maxChars: maxAfterCharacters
                )
            }
        }

        if ImkitLog.isDebugEnabled {
            let beforeCount = before?.count ?? 0
            let afterCount = after?.count ?? 0
            ImkitLog.debug("surrounding context: before=\(beforeCount) chars, after=\(afterCount) chars")
        }
        return (before, after)
    }

    // MARK: - Helpers

    private static func substring(of client: IMKTextInput, range: NSRange) -> String? {
        guard range.location != NSNotFound, range.length > 0 else { return nil }
        guard let attributed = client.attributedSubstring(from: range) else { return nil }
        let text = attributed.string
        return text.isEmpty ? nil : text
    }
}
