import XCTest
import CNayutaClient
import NayutaCore

/// `PreeditModel`（スカラー単位カーソル → UTF-16 `NSRange`）の単体テスト。
///
/// Rust 側の `preedit_cursor` は `char`（Unicode スカラー）単位、IMKit は UTF-16 code unit
/// 単位なので、サロゲートペア（絵文字）と結合文字の扱いを固定しておく。
final class PreeditModelTests: XCTestCase {
    // MARK: - Helpers

    private func snapshot(
        _ spans: [(text: String, style: NayutaPreeditStyle)],
        cursor: Int32
    ) -> PreeditSnapshot {
        PreeditModel.build(spans: spans, cursorScalarIndex: cursor)
    }

    /// NUL 終端 UTF-8 を C 側へ渡すためのバッファ（テスト終了時に `deallocate` する）。
    private func cString(_ text: String) -> UnsafeMutablePointer<CChar> {
        let utf8 = Array(text.utf8)
        let buffer = UnsafeMutablePointer<CChar>.allocate(capacity: utf8.count + 1)
        for (offset, byte) in utf8.enumerated() {
            buffer[offset] = CChar(bitPattern: byte)
        }
        buffer[utf8.count] = 0
        return buffer
    }

    /// C ABI の `NayutaUiUpdate` を組み立てて `build(from:)` を通す。
    private func snapshotFromUpdate(
        _ spans: [(text: String, style: NayutaPreeditStyle)],
        cursor: Int32
    ) -> PreeditSnapshot {
        let pointers = spans.map { cString($0.text) }
        defer { pointers.forEach { $0.deallocate() } }

        var cSpans: [NayutaPreeditSpan] = []
        cSpans.reserveCapacity(spans.count)
        for (index, span) in spans.enumerated() {
            cSpans.append(
                NayutaPreeditSpan(text: UnsafePointer(pointers[index]), style: span.style)
            )
        }

        return cSpans.withUnsafeBufferPointer { buffer in
            var update = NayutaUiUpdate(
                ok: true,
                handled: true,
                commit_text: nil,
                aux_text: nil,
                preedit: buffer.baseAddress,
                preedit_len: buffer.count,
                preedit_cursor: cursor,
                candidates: nil,
                candidates_len: 0,
                candidate_cursor: 0,
                candidate_page_size: 0,
                has_live_timer: false,
                live_convert_after_ms: 0,
                has_mode: false,
                mode: NAYUTA_INPUT_HIRAGANA
            )
            return withUnsafePointer(to: &update) { PreeditModel.build(from: $0) }
        }
    }

    // MARK: - 区間と全文

    func testBuildConcatenatesSpansAndAssignsUTF16Ranges() {
        let snapshot = snapshot(
            [
                (text: "きょう", style: NAYUTA_PREEDIT_UNDERLINE),
                (text: "は", style: NAYUTA_PREEDIT_SELECTED),
            ],
            cursor: 4
        )

        XCTAssertEqual(snapshot.fullText, "きょうは")
        XCTAssertFalse(snapshot.isEmpty)
        XCTAssertEqual(snapshot.segments.count, 2)
        XCTAssertEqual(snapshot.segments[0].text, "きょう")
        XCTAssertEqual(snapshot.segments[0].style.rawValue, NAYUTA_PREEDIT_UNDERLINE.rawValue)
        XCTAssertEqual(snapshot.segments[0].utf16Range, NSRange(location: 0, length: 3))
        XCTAssertEqual(snapshot.segments[1].text, "は")
        XCTAssertEqual(snapshot.segments[1].style.rawValue, NAYUTA_PREEDIT_SELECTED.rawValue)
        XCTAssertEqual(snapshot.segments[1].utf16Range, NSRange(location: 3, length: 1))
        // カーソルは全文の先頭から 4 スカラー = UTF-16 でも 4。
        XCTAssertEqual(snapshot.selectionRange, NSRange(location: 4, length: 0))
    }

    func testEmptySpansProduceEmptySnapshot() {
        let snapshot = snapshot([], cursor: -1)
        XCTAssertEqual(snapshot.fullText, "")
        XCTAssertTrue(snapshot.isEmpty)
        XCTAssertTrue(snapshot.segments.isEmpty)
        XCTAssertEqual(snapshot.selectionRange, NSRange(location: 0, length: 0))
    }

    func testNegativeCursorPlacesSelectionAtEnd() {
        let snapshot = snapshot(
            [
                (text: "あ", style: NAYUTA_PREEDIT_PLAIN),
                (text: "い", style: NAYUTA_PREEDIT_AMBIGUOUS),
            ],
            cursor: -1
        )
        XCTAssertEqual(snapshot.selectionRange, NSRange(location: 2, length: 0))
    }

    // MARK: - UTF-16 変換

    func testCursorIntoSurrogatePairCountsTwoCodeUnits() {
        // 「あ😀い」= スカラー 3 個、UTF-16 は 1 + 2 + 1 = 4。
        let snapshot = snapshot([(text: "あ😀い", style: NAYUTA_PREEDIT_PLAIN)], cursor: 2)
        XCTAssertEqual(snapshot.fullText.utf16.count, 4)
        XCTAssertEqual(snapshot.selectionRange, NSRange(location: 3, length: 0))
    }

    func testEmojiAtStart() {
        let afterEmoji = snapshot([(text: "😀あ", style: NAYUTA_PREEDIT_PLAIN)], cursor: 1)
        XCTAssertEqual(afterEmoji.selectionRange, NSRange(location: 2, length: 0))

        let atStart = snapshot([(text: "😀あ", style: NAYUTA_PREEDIT_PLAIN)], cursor: 0)
        XCTAssertEqual(atStart.selectionRange, NSRange(location: 0, length: 0))
    }

    func testCursorBeyondEndIsClampedToEnd() {
        let snapshot = snapshot([(text: "あい", style: NAYUTA_PREEDIT_PLAIN)], cursor: 10)
        XCTAssertEqual(snapshot.selectionRange, NSRange(location: 2, length: 0))
    }

    func testUTF16OffsetCountsScalarsNotGraphemes() {
        // 結合文字付きの「e + U+0301」は 1 書記素・2 スカラー・UTF-16 は 2 code unit。
        XCTAssertEqual(PreeditModel.utf16Offset(in: "e\u{301}", scalarIndex: 0), 0)
        XCTAssertEqual(PreeditModel.utf16Offset(in: "e\u{301}", scalarIndex: 1), 1)
        XCTAssertEqual(PreeditModel.utf16Offset(in: "e\u{301}", scalarIndex: 2), 2)
        // 負値は先頭へ丸める。
        XCTAssertEqual(PreeditModel.utf16Offset(in: "あい", scalarIndex: -3), 0)
        // 空文字は常に 0。
        XCTAssertEqual(PreeditModel.utf16Offset(in: "", scalarIndex: 5), 0)
    }

    func testUTF16OffsetWithMixedScripts() {
        XCTAssertEqual(PreeditModel.utf16Offset(in: "abc日本", scalarIndex: 3), 3)
        XCTAssertEqual(PreeditModel.utf16Offset(in: "abc日本", scalarIndex: 5), 5)
        XCTAssertEqual(PreeditModel.utf16Offset(in: "a😀b", scalarIndex: 2), 3)
    }

    // MARK: - C ABI

    func testBuildFromUpdateReadsSpansAndCursor() {
        let snapshot = snapshotFromUpdate(
            [
                (text: "きょう", style: NAYUTA_PREEDIT_UNDERLINE),
                (text: "は", style: NAYUTA_PREEDIT_SELECTED),
            ],
            cursor: 1
        )
        XCTAssertEqual(snapshot.fullText, "きょうは")
        XCTAssertEqual(snapshot.segments.count, 2)
        XCTAssertEqual(snapshot.segments[0].text, "きょう")
        XCTAssertEqual(snapshot.segments[1].utf16Range, NSRange(location: 3, length: 1))
        XCTAssertEqual(snapshot.selectionRange, NSRange(location: 1, length: 0))
    }

    func testBuildFromUpdateWithNoPreedit() {
        let snapshot = snapshotFromUpdate([], cursor: -1)
        XCTAssertEqual(snapshot.fullText, "")
        XCTAssertTrue(snapshot.isEmpty)
        XCTAssertEqual(snapshot.selectionRange, NSRange(location: 0, length: 0))
    }

    func testBuildFromUpdateWithEmojiPreedit() {
        let snapshot = snapshotFromUpdate([(text: "😀", style: NAYUTA_PREEDIT_AMBIGUOUS)], cursor: 1)
        XCTAssertEqual(snapshot.selectionRange, NSRange(location: 2, length: 0))
        XCTAssertEqual(snapshot.segments[0].utf16Range, NSRange(location: 0, length: 2))
    }

    // MARK: - 値の同一性

    func testEqualityComparesTextStyleAndRange() {
        let left = PreeditSegment(
            text: "あ",
            style: NAYUTA_PREEDIT_SELECTED,
            utf16Range: NSRange(location: 0, length: 1)
        )
        let right = PreeditSegment(
            text: "あ",
            style: NAYUTA_PREEDIT_SELECTED,
            utf16Range: NSRange(location: 0, length: 1)
        )
        XCTAssertEqual(left, right)

        let differentStyle = PreeditSegment(
            text: "あ",
            style: NAYUTA_PREEDIT_PLAIN,
            utf16Range: NSRange(location: 0, length: 1)
        )
        XCTAssertNotEqual(left, differentStyle)

        let differentRange = PreeditSegment(
            text: "あ",
            style: NAYUTA_PREEDIT_SELECTED,
            utf16Range: NSRange(location: 1, length: 1)
        )
        XCTAssertNotEqual(left, differentRange)
    }
}
