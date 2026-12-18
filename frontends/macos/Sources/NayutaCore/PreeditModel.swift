import Foundation
import CNayutaClient

/// プリエディット（Marked Text）の 1 区間。
///
/// `utf16Range` は `fullText` 先頭からの **UTF-16 code unit** 単位の範囲で、
/// `NSAttributedString` の属性付与と `setMarkedText` にそのまま渡せる。
public struct PreeditSegment: Equatable, Sendable {
    public let text: String
    public let style: NayutaPreeditStyle
    public let utf16Range: NSRange

    public init(text: String, style: NayutaPreeditStyle, utf16Range: NSRange) {
        self.text = text
        self.style = style
        self.utf16Range = utf16Range
    }

    /// C の enum は Swift 側で `RawRepresentable` な構造体として取り込まれる。
    /// `Equatable` 合成に頼らず生値で比較しておく（ヘッダ生成系が変わっても壊れない）。
    public static func == (lhs: PreeditSegment, rhs: PreeditSegment) -> Bool {
        lhs.text == rhs.text
            && lhs.style.rawValue == rhs.style.rawValue
            && lhs.utf16Range == rhs.utf16Range
    }
}

/// 1 フレーム分のプリエディット。
public struct PreeditSnapshot: Equatable, Sendable {
    /// 区間を連結した全文（`setMarkedText` に渡す文字列）。
    public let fullText: String
    public let segments: [PreeditSegment]
    /// `setMarkedText(_:selectionRange:replacementRange:)` 用のカーソル位置（UTF-16 単位）。
    public let selectionRange: NSRange
    /// 直前フレームで表示していたプリエディットを消すべきかどうかの判定用。
    public let isEmpty: Bool

    public init(fullText: String, segments: [PreeditSegment], selectionRange: NSRange, isEmpty: Bool) {
        self.fullText = fullText
        self.segments = segments
        self.selectionRange = selectionRange
        self.isEmpty = isEmpty
    }
}

/// `NayutaUiUpdate` のプリエディット情報を IMKit が扱える形へ変換する純粋関数群。
public enum PreeditModel {
    /// C ABI の更新から 1 フレーム分のプリエディットを組み立てる。
    public static func build(from update: UnsafePointer<NayutaUiUpdate>) -> PreeditSnapshot {
        let value = update.pointee

        var spans: [(text: String, style: NayutaPreeditStyle)] = []
        if let preedit = value.preedit, value.preedit_len > 0 {
            spans.reserveCapacity(value.preedit_len)
            for index in 0..<value.preedit_len {
                let span = preedit[index]
                spans.append((text: cString(span.text), style: span.style))
            }
        }

        return build(spans: spans, cursorScalarIndex: value.preedit_cursor)
    }

    /// 区間列とカーソル（Unicode スカラー単位）からスナップショットを作る。
    ///
    /// `cursorScalarIndex < 0` は「カーソル位置の指定なし」を意味するため、IMKit が
    /// キャレットを末尾へ置くよう全文の終端に合わせる。
    public static func build(
        spans: [(text: String, style: NayutaPreeditStyle)],
        cursorScalarIndex: Int32
    ) -> PreeditSnapshot {
        var segments: [PreeditSegment] = []
        segments.reserveCapacity(spans.count)

        var location = 0
        var fullText = ""
        for span in spans {
            let length = span.text.utf16.count
            segments.append(
                PreeditSegment(
                    text: span.text,
                    style: span.style,
                    utf16Range: NSRange(location: location, length: length)
                )
            )
            fullText += span.text
            location += length
        }

        let selection: NSRange
        if cursorScalarIndex < 0 {
            selection = NSRange(location: location, length: 0)
        } else {
            selection = NSRange(
                location: utf16Offset(in: fullText, scalarIndex: Int(cursorScalarIndex)),
                length: 0
            )
        }

        return PreeditSnapshot(
            fullText: fullText,
            segments: segments,
            selectionRange: selection,
            isEmpty: fullText.isEmpty
        )
    }

    /// Unicode スカラー単位のインデックスを UTF-16 code unit のオフセットへ変換する。
    ///
    /// Rust 側の `preedit_cursor` は `char`（スカラー）単位、IMKit の `selectionRange` は
    /// UTF-16 code unit 単位なので、サロゲートペア（絵文字など）を 2 と数える必要がある。
    /// 範囲外のインデックスは末尾／先頭へ丸める。
    public static func utf16Offset(in text: String, scalarIndex: Int) -> Int {
        guard scalarIndex > 0 else { return 0 }

        var remaining = scalarIndex
        var offset = 0
        for scalar in text.unicodeScalars {
            if remaining == 0 { break }
            offset += scalar.value > 0xFFFF ? 2 : 1
            remaining -= 1
        }
        return offset
    }

    // MARK: - Helpers

    /// C の NUL 終端 UTF-8 文字列を Swift の `String` にする（NULL は空文字）。
    private static func cString(_ pointer: UnsafePointer<CChar>?) -> String {
        guard let pointer = pointer else { return "" }
        return String(validatingUTF8: pointer) ?? ""
    }
}
