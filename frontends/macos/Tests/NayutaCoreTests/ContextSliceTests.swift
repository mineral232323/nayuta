import XCTest
import NayutaCore

/// `ContextSlice`（カーソル前後の文脈切り出し）の単体テスト。
///
/// 文字数は書記素クラスタ単位、カーソルは UTF-16 code unit 単位。改行は区切りとして扱い、
/// 切り出した文字列には含めない（デーモン側の文脈解析を余計な改行で汚さないため）。
final class ContextSliceTests: XCTestCase {
    // MARK: - カーソル前

    func testBeforeCursorReturnsCurrentLine() {
        let text = "hello world"
        XCTAssertEqual(ContextSlice.beforeCursor(in: text, utf16Cursor: text.utf16.count), "hello world")
    }

    func testBeforeCursorStopsAtNewline() {
        let text = "こんにちは\nきょうはいいてんき"
        let cursor = text.utf16.count
        XCTAssertEqual(ContextSlice.beforeCursor(in: text, utf16Cursor: cursor), "きょうはいいてんき")

        // 空行を挟む場合も直前の行だけを返す。
        let blank = "abc\n\nxyz"
        XCTAssertEqual(ContextSlice.beforeCursor(in: blank, utf16Cursor: blank.utf16.count), "xyz")
    }

    func testBeforeCursorRespectsMaxChars() {
        let text = "abcdefghij"
        XCTAssertEqual(ContextSlice.beforeCursor(in: text, utf16Cursor: 10, maxChars: 3), "hij")
        XCTAssertEqual(ContextSlice.beforeCursor(in: text, utf16Cursor: 10, maxChars: 1), "j")
        XCTAssertEqual(ContextSlice.beforeCursor(in: text, utf16Cursor: 10, maxChars: 64), "abcdefghij")
    }

    func testBeforeCursorAtStartIsNil() {
        XCTAssertNil(ContextSlice.beforeCursor(in: "abc", utf16Cursor: 0))
        XCTAssertNil(ContextSlice.beforeCursor(in: "", utf16Cursor: 0))
    }

    func testBeforeCursorStopsAtCRLF() {
        let text = "1行目\r\n2行目"
        XCTAssertEqual(ContextSlice.beforeCursor(in: text, utf16Cursor: text.utf16.count), "2行目")
    }

    func testBeforeCursorStopsAtBareCarriageReturn() {
        // 旧 Mac の CR 改行。LF を伴わない \r 単独でも区切る。
        let text = "1行目\r2行目"
        XCTAssertEqual(ContextSlice.beforeCursor(in: text, utf16Cursor: text.utf16.count), "2行目")
    }

    func testBeforeCursorMidLine() {
        let text = "きょうはいいてんき"
        // 「きょうは」まで（4 文字 = 4 code unit）。
        XCTAssertEqual(ContextSlice.beforeCursor(in: text, utf16Cursor: 4), "きょうは")
    }

    // MARK: - カーソル後

    func testAfterCursorReturnsRemainderOfLine() {
        let text = "abcdef"
        XCTAssertEqual(ContextSlice.afterCursor(in: text, utf16Cursor: 2), "cdef")
    }

    func testAfterCursorStopsAtNewline() {
        let text = "abc\ndef"
        // カーソルが改行の直前にあるので、後続は空 → nil。
        XCTAssertNil(ContextSlice.afterCursor(in: text, utf16Cursor: 3))
        XCTAssertEqual(ContextSlice.afterCursor(in: text, utf16Cursor: 4), "def")
    }

    func testAfterCursorStopsAtCarriageReturn() {
        let crlf = "abc\r\ndef"
        // \r の直前・\r と \n の間では後続が空（改行は結果に含めない）。
        XCTAssertNil(ContextSlice.afterCursor(in: crlf, utf16Cursor: 3))
        XCTAssertNil(ContextSlice.afterCursor(in: crlf, utf16Cursor: 4))
        XCTAssertEqual(ContextSlice.afterCursor(in: crlf, utf16Cursor: 5), "def")

        // LF を伴わない \r 単独でも区切る。
        let loneCR = "abc\rdef"
        XCTAssertNil(ContextSlice.afterCursor(in: loneCR, utf16Cursor: 3))
        XCTAssertEqual(ContextSlice.afterCursor(in: loneCR, utf16Cursor: 4), "def")
    }

    func testAfterCursorRespectsMaxChars() {
        let text = "abcdef"
        XCTAssertEqual(ContextSlice.afterCursor(in: text, utf16Cursor: 0, maxChars: 2), "ab")
        XCTAssertEqual(ContextSlice.afterCursor(in: text, utf16Cursor: 0, maxChars: 32), "abcdef")
    }

    func testAfterCursorAtEndIsNil() {
        XCTAssertNil(ContextSlice.afterCursor(in: "abc", utf16Cursor: 3))
        XCTAssertNil(ContextSlice.afterCursor(in: "", utf16Cursor: 0))
    }

    // MARK: - 境界・絵文字

    func testClampsOutOfRangeCursor() {
        let text = "abc"
        // 範囲外（末尾より大きい）は末尾として扱う。
        XCTAssertEqual(ContextSlice.beforeCursor(in: text, utf16Cursor: 99), "abc")
        XCTAssertNil(ContextSlice.afterCursor(in: text, utf16Cursor: 99))
        // 負値は先頭として扱う。
        XCTAssertNil(ContextSlice.beforeCursor(in: text, utf16Cursor: -5))
        XCTAssertEqual(ContextSlice.afterCursor(in: text, utf16Cursor: -5), "abc")
    }

    func testEmojiCountsAsOneCharacter() {
        // "a😀b" = UTF-16 で 4 code unit（😀 が 2）。
        let text = "a😀b"
        XCTAssertEqual(ContextSlice.beforeCursor(in: text, utf16Cursor: 3), "a😀")
        XCTAssertEqual(ContextSlice.afterCursor(in: text, utf16Cursor: 3), "b")
        // 絵文字 1 文字を maxChars: 1 で切り出す。
        XCTAssertEqual(ContextSlice.beforeCursor(in: text, utf16Cursor: 3, maxChars: 1), "😀")
    }

    func testSurrogatePairMidOffsetSnapsToCharacterStart() {
        let text = "a😀b"
        // 2 はサロゲートペアの途中。書記素の先頭へ寄せる。
        XCTAssertEqual(ContextSlice.beforeCursor(in: text, utf16Cursor: 2), "a")
        XCTAssertEqual(ContextSlice.afterCursor(in: text, utf16Cursor: 2), "😀b")
    }

    func testJapaneseAndEmojiOffsets() {
        // 「きょう😀はれ」= UTF-16 で 3 + 2（サロゲートペア）+ 2 = 7 code unit。
        let text = "きょう😀はれ"
        XCTAssertEqual(text.utf16.count, 7)
        // カーソルは 😀 の直後（UTF-16 で 5）。
        XCTAssertEqual(ContextSlice.beforeCursor(in: text, utf16Cursor: 5), "きょう😀")
        XCTAssertEqual(ContextSlice.afterCursor(in: text, utf16Cursor: 5), "はれ")
        // maxChars は書記素クラスタ単位なので、絵文字 1 個で 1 文字。
        XCTAssertEqual(ContextSlice.beforeCursor(in: text, utf16Cursor: 5, maxChars: 1), "😀")
    }

    func testAfterCursorMaxCharsDoesNotSplitSurrogatePair() {
        let text = "a😀b"
        // カーソルは 😀 の直前（UTF-16 で 1）。
        XCTAssertEqual(ContextSlice.afterCursor(in: text, utf16Cursor: 1, maxChars: 1), "😀")
        XCTAssertEqual(ContextSlice.afterCursor(in: text, utf16Cursor: 1, maxChars: 2), "😀b")
    }

    func testNonZeroMaxCharsRequired() {
        XCTAssertNil(ContextSlice.beforeCursor(in: "abc", utf16Cursor: 3, maxChars: 0))
        XCTAssertNil(ContextSlice.afterCursor(in: "abc", utf16Cursor: 0, maxChars: 0))
    }

    func testDefaultLimitsAreSane() {
        // 既定は前 64 文字 / 後 32 文字。長い行は切り詰められる。
        let long = String(repeating: "あ", count: 200)
        XCTAssertEqual(ContextSlice.beforeCursor(in: long, utf16Cursor: 200)?.count, 64)
        XCTAssertEqual(ContextSlice.afterCursor(in: long, utf16Cursor: 0)?.count, 32)
    }

    func testSurroundingContextPairAroundCursor() {
        let text = "てんきがいいですね"
        // 「てんきが」の直後（4 文字目）にカーソルがある想定。
        XCTAssertEqual(ContextSlice.beforeCursor(in: text, utf16Cursor: 4), "てんきが")
        XCTAssertEqual(ContextSlice.afterCursor(in: text, utf16Cursor: 4), "いいですね")
    }
}
