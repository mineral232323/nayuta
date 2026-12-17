import Foundation

/// カーソル前後の文脈を、エディタから読みすぎない形で切り出す純粋関数群。
///
/// `NayutaIM` 側はこれで得た最小限の範囲だけを `attributedSubstring(from:)` で取得する
/// （巨大なドキュメントでも全文コピーが走らないようにするため）。改行は文脈の区切りとして扱い、
/// 切り出した文字列には含めない。
public enum ContextSlice {
    /// カーソルより前の文脈を最大 `maxChars` 文字返す。空なら `nil`。
    ///
    /// - Parameters:
    ///   - text: 対象テキスト（呼び出し側は近傍だけを渡してよい）。
    ///   - utf16Cursor: カーソルの UTF-16 code unit オフセット。
    ///   - maxChars: 取得する最大文字数（書記素クラスタ単位）。
    public static func beforeCursor(
        in text: String,
        utf16Cursor: Int,
        maxChars: Int = 64
    ) -> String? {
        guard maxChars > 0 else { return nil }

        let end = index(in: text, utf16Offset: utf16Cursor)
        var start = end
        var taken = 0
        while start > text.startIndex, taken < maxChars {
            let previous = text.index(before: start)
            if text[previous..<start].contains(where: { $0.isNewline }) { break }
            start = previous
            taken += 1
        }

        let slice = text[start..<end]
        return slice.isEmpty ? nil : String(slice)
    }

    /// カーソルより後の文脈を最大 `maxChars` 文字返す。空なら `nil`。
    public static func afterCursor(
        in text: String,
        utf16Cursor: Int,
        maxChars: Int = 32
    ) -> String? {
        guard maxChars > 0 else { return nil }

        let start = index(in: text, utf16Offset: utf16Cursor)
        var end = start
        var taken = 0
        while end < text.endIndex, taken < maxChars {
            let next = text.index(after: end)
            if text[end..<next].contains(where: { $0.isNewline }) { break }
            end = next
            taken += 1
        }

        let slice = text[start..<end]
        return slice.isEmpty ? nil : String(slice)
    }

    // MARK: - Helpers

    /// UTF-16 オフセットを `String.Index` へ変換する。範囲外は先頭／末尾へ丸める。
    ///
    /// サロゲートペアの途中や結合文字の途中を指した場合は、その書記素クラスタの先頭へ寄せる
    /// （IMKit からは範囲外のインデックスが来ることがあり、そのまま使うと例外になる）。
    private static func index(in text: String, utf16Offset: Int) -> String.Index {
        let target = max(0, utf16Offset)

        var remaining = target
        var current = text.startIndex
        while current < text.endIndex {
            let next = text.index(after: current)
            let width = text[current..<next].utf16.count
            if remaining < width { return current }
            remaining -= width
            current = next
        }
        return text.endIndex
    }
}
