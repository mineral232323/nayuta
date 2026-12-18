import XCTest
import CoreGraphics
import CNayutaClient
import NayutaCore

/// `CandidatePage`（ページ割り）と `CandidateLayout`（画面座標・寸法）の単体テスト。
///
/// 座標系は macOS の **左下原点・Y 上向き**。Windows 版の `layout.rs` と違い、
/// 「画面下端に収まらないときはキャレットの直上へフリップする」ことを検証する。
final class CandidateLayoutTests: XCTestCase {
    // MARK: - Helpers

    private func items(_ count: Int) -> [(surface: String, annotation: String?)] {
        (0..<count).map { index -> (surface: String, annotation: String?) in
            (surface: "候補\(index)", annotation: nil)
        }
    }

    private func cString(_ text: String) -> UnsafeMutablePointer<CChar> {
        let utf8 = Array(text.utf8)
        let buffer = UnsafeMutablePointer<CChar>.allocate(capacity: utf8.count + 1)
        for (offset, byte) in utf8.enumerated() {
            buffer[offset] = CChar(bitPattern: byte)
        }
        buffer[utf8.count] = 0
        return buffer
    }

    /// C ABI の `NayutaUiUpdate` を組み立てて `CandidatePage.from(update:)` を通す。
    private func pageFromUpdate(
        _ surfaces: [(surface: String, annotation: String?)],
        cursor: Int,
        pageSize: Int
    ) -> CandidatePage? {
        let surfacePointers = surfaces.map { cString($0.surface) }
        let annotationPointers = surfaces.map { item -> UnsafeMutablePointer<CChar>? in
            guard let annotation = item.annotation else { return nil }
            return cString(annotation)
        }
        defer {
            surfacePointers.forEach { $0.deallocate() }
            annotationPointers.forEach { $0?.deallocate() }
        }

        var cItems: [NayutaCandidateItem] = []
        cItems.reserveCapacity(surfaces.count)
        for index in surfaces.indices {
            cItems.append(
                NayutaCandidateItem(
                    surface: UnsafePointer(surfacePointers[index]),
                    annotation: annotationPointers[index].map { UnsafePointer($0) }
                )
            )
        }

        return cItems.withUnsafeBufferPointer { buffer in
            var update = NayutaUiUpdate(
                ok: true,
                handled: true,
                commit_text: nil,
                aux_text: nil,
                preedit: nil,
                preedit_len: 0,
                preedit_cursor: -1,
                candidates: buffer.baseAddress,
                candidates_len: buffer.count,
                candidate_cursor: cursor,
                candidate_page_size: pageSize,
                has_live_timer: false,
                live_convert_after_ms: 0,
                has_mode: false,
                mode: NAYUTA_INPUT_HIRAGANA
            )
            return withUnsafePointer(to: &update) { CandidatePage.from(update: $0) }
        }
    }

    // MARK: - ページ割り

    func testFirstPageStartsAtZero() {
        let page = CandidatePage.build(items: items(23), cursor: 0, pageSize: 9)
        XCTAssertNotNil(page)
        guard let page = page else { return }

        XCTAssertEqual(page.pageStartIndex, 0)
        XCTAssertEqual(page.selectedGlobalIndex, 0)
        XCTAssertEqual(page.selectedRowInPage, 0)
        XCTAssertEqual(page.currentPage, 1)
        XCTAssertEqual(page.totalPages, 3)
        XCTAssertEqual(page.totalCount, 23)
        XCTAssertEqual(page.items.count, 9)
        XCTAssertEqual(page.items.first?.index, 0)
        XCTAssertEqual(page.items.last?.index, 8)
        XCTAssertEqual(page.items.first?.surface, "候補0")
    }

    func testSecondPageFollowsCursor() {
        // 通し番号 10 は 2 ページ目（9..17）の 2 行目。
        let page = CandidatePage.build(items: items(23), cursor: 10, pageSize: 9)
        guard let page = page else {
            return XCTFail("ページが組み立てられなかった")
        }

        XCTAssertEqual(page.pageStartIndex, 9)
        XCTAssertEqual(page.selectedGlobalIndex, 10)
        XCTAssertEqual(page.selectedRowInPage, 1)
        XCTAssertEqual(page.currentPage, 2)
        XCTAssertEqual(page.totalPages, 3)
        XCTAssertEqual(page.items.map { $0.index }, Array(9...17))
    }

    func testLastPageIsPartial() {
        let page = CandidatePage.build(items: items(23), cursor: 20, pageSize: 9)
        guard let page = page else {
            return XCTFail("ページが組み立てられなかった")
        }

        XCTAssertEqual(page.pageStartIndex, 18)
        XCTAssertEqual(page.selectedRowInPage, 2)
        XCTAssertEqual(page.currentPage, 3)
        XCTAssertEqual(page.items.map { $0.index }, Array(18...22))
        XCTAssertEqual(page.totalCount, 23)
    }

    func testCursorExactlyOnPageBoundaryStartsNextPage() {
        // 通し番号 9 はちょうど 2 ページ目（9..17）の先頭。
        let page = CandidatePage.build(items: items(23), cursor: 9, pageSize: 9)
        guard let page = page else {
            return XCTFail("ページが組み立てられなかった")
        }

        XCTAssertEqual(page.pageStartIndex, 9)
        XCTAssertEqual(page.selectedGlobalIndex, 9)
        XCTAssertEqual(page.selectedRowInPage, 0)
        XCTAssertEqual(page.currentPage, 2)
        XCTAssertEqual(page.items.first?.index, 9)
    }

    func testExactMultipleHasNoTrailingPartialPage() {
        // 18 件 / 9 件は端数ページを作らない。
        let last = CandidatePage.build(items: items(18), cursor: 17, pageSize: 9)
        XCTAssertEqual(last?.totalPages, 2)
        XCTAssertEqual(last?.currentPage, 2)
        XCTAssertEqual(last?.pageStartIndex, 9)
        XCTAssertEqual(last?.items.map { $0.index }, Array(9...17))
    }

    func testSingleCandidateStaysOnOnePage() {
        let page = CandidatePage.build(items: items(1), cursor: 0, pageSize: 9)
        XCTAssertEqual(page?.totalPages, 1)
        XCTAssertEqual(page?.currentPage, 1)
        XCTAssertEqual(page?.items.count, 1)
        XCTAssertEqual(page?.selectedRowInPage, 0)
    }

    func testCursorOutOfRangeIsClamped() {
        let tooLarge = CandidatePage.build(items: items(5), cursor: 99, pageSize: 9)
        XCTAssertEqual(tooLarge?.selectedGlobalIndex, 4)

        let negative = CandidatePage.build(items: items(5), cursor: -3, pageSize: 9)
        XCTAssertEqual(negative?.selectedGlobalIndex, 0)
    }

    func testPageSizeZeroFallsBackToSingleRow() {
        let page = CandidatePage.build(items: items(3), cursor: 1, pageSize: 0)
        guard let page = page else {
            return XCTFail("ページが組み立てられなかった")
        }

        XCTAssertEqual(page.items.count, 1)
        XCTAssertEqual(page.pageStartIndex, 1)
        XCTAssertEqual(page.currentPage, 2)
        XCTAssertEqual(page.totalPages, 3)
    }

    func testEmptyCandidateListHasNoPage() {
        XCTAssertNil(CandidatePage.build(items: [], cursor: 0, pageSize: 9))
        XCTAssertNil(pageFromUpdate([], cursor: 0, pageSize: 9))
    }

    // MARK: - C ABI

    func testFromUpdateBuildsPageWithAnnotations() {
        let page = pageFromUpdate(
            [
                (surface: "今日", annotation: "きょう"),
                (surface: "京", annotation: nil),
                (surface: "強", annotation: ""),
            ],
            cursor: 1,
            pageSize: 9
        )
        guard let page = page else {
            return XCTFail("ページが組み立てられなかった")
        }

        XCTAssertEqual(page.totalCount, 3)
        XCTAssertEqual(page.selectedRowInPage, 1)
        XCTAssertEqual(page.items[0].surface, "今日")
        XCTAssertEqual(page.items[0].annotation, "きょう")
        XCTAssertNil(page.items[1].annotation)
        // 空文字の注釈は「注釈なし」として扱う。
        XCTAssertNil(page.items[2].annotation)
    }

    // MARK: - パネル位置（キャレット直下 / フリップ / クランプ）

    func testPanelOriginSitsBelowCaretByDefault() {
        let origin = CandidateLayout.panelOrigin(
            caretRect: CGRect(x: 100, y: 500, width: 2, height: 20),
            panelSize: CGSize(width: 300, height: 200),
            visibleFrame: CGRect(x: 0, y: 0, width: 1440, height: 900)
        )
        XCTAssertEqual(origin.x, 100)
        XCTAssertEqual(origin.y, 296)
    }

    func testPanelOriginFlipsAboveNearBottomEdge() {
        let origin = CandidateLayout.panelOrigin(
            caretRect: CGRect(x: 100, y: 40, width: 2, height: 20),
            panelSize: CGSize(width: 300, height: 200),
            visibleFrame: CGRect(x: 0, y: 0, width: 1440, height: 900)
        )
        // 直下だと y = -164 で画面外なので、キャレット上端 + gap へフリップする。
        XCTAssertEqual(origin.x, 100)
        XCTAssertEqual(origin.y, 64)
    }

    func testPanelOriginClampsAtRightEdge() {
        let origin = CandidateLayout.panelOrigin(
            caretRect: CGRect(x: 1400, y: 500, width: 2, height: 20),
            panelSize: CGSize(width: 300, height: 200),
            visibleFrame: CGRect(x: 0, y: 0, width: 1440, height: 900)
        )
        XCTAssertEqual(origin.x, 1140)
    }

    func testPanelOriginClampsAtLeftEdge() {
        let origin = CandidateLayout.panelOrigin(
            caretRect: CGRect(x: -50, y: 500, width: 2, height: 20),
            panelSize: CGSize(width: 300, height: 200),
            visibleFrame: CGRect(x: 0, y: 0, width: 1440, height: 900)
        )
        XCTAssertEqual(origin.x, 0)
    }

    func testPanelOriginKeepsTallPanelInsideVisibleFrame() {
        // フリップしても上下に収まらない極端なケースでは可視領域へ収める。
        let origin = CandidateLayout.panelOrigin(
            caretRect: CGRect(x: 100, y: 880, width: 2, height: 20),
            panelSize: CGSize(width: 300, height: 1000),
            visibleFrame: CGRect(x: 0, y: 0, width: 1440, height: 900)
        )
        XCTAssertEqual(origin.y, 0)
    }

    func testPanelOriginRespectsGap() {
        let origin = CandidateLayout.panelOrigin(
            caretRect: CGRect(x: 0, y: 500, width: 2, height: 20),
            panelSize: CGSize(width: 200, height: 100),
            visibleFrame: CGRect(x: 0, y: 0, width: 1440, height: 900),
            gap: 12
        )
        XCTAssertEqual(origin.y, 388)
    }

    func testPanelOriginWithSecondaryScreenOffset() {
        // 外部ディスプレイ（visibleFrame の原点が 0 でない）でも同じ規則で動く。
        let origin = CandidateLayout.panelOrigin(
            caretRect: CGRect(x: 1510, y: 60, width: 2, height: 20),
            panelSize: CGSize(width: 300, height: 200),
            visibleFrame: CGRect(x: 1000, y: 25, width: 900, height: 900)
        )
        XCTAssertEqual(origin.x, 1510)
        XCTAssertEqual(origin.y, 84)
    }

    // MARK: - パネル寸法

    func testPanelSizeGrowsWithRowCount() {
        let page = CandidatePage.build(items: items(5), cursor: 0, pageSize: 9)
        guard let page = page else {
            return XCTFail("ページが組み立てられなかった")
        }
        let size = CandidateLayout.panelSize(for: page)
        XCTAssertEqual(size.height, 5 * 24 + 22)
        XCTAssertEqual(size.width, 220) // 短い候補は最小幅
    }

    func testPanelSizeClampsToMaxWidth() {
        let long: [(surface: String, annotation: String?)] = [
            (surface: String(repeating: "候補", count: 20), annotation: nil)
        ]
        let page = CandidatePage.build(items: long, cursor: 0, pageSize: 9)
        guard let page = page else {
            return XCTFail("ページが組み立てられなかった")
        }
        XCTAssertEqual(CandidateLayout.panelSize(for: page).width, 420)
    }

    func testPanelSizeWidensForAnnotation() {
        let plain: [(surface: String, annotation: String?)] = [
            (surface: "よみかた", annotation: nil)
        ]
        // 注釈が短いと最小幅に張り付いて差が出ないため、実用上ありうる長さにする。
        let annotated: [(surface: String, annotation: String?)] = [
            (surface: "よみかた", annotation: "補助的な注釈をここに表示する")
        ]
        guard
            let plainPage = CandidatePage.build(items: plain, cursor: 0, pageSize: 9),
            let annotatedPage = CandidatePage.build(items: annotated, cursor: 0, pageSize: 9)
        else {
            return XCTFail("ページが組み立てられなかった")
        }

        let plainWidth = CandidateLayout.panelSize(for: plainPage).width
        let annotatedWidth = CandidateLayout.panelSize(for: annotatedPage).width
        XCTAssertEqual(plainWidth, 220)
        XCTAssertGreaterThan(annotatedWidth, plainWidth)
        XCTAssertLessThanOrEqual(annotatedWidth, 420)
    }

    func testPanelSizeHonoursCustomMetrics() {
        let page = CandidatePage.build(items: items(3), cursor: 0, pageSize: 9)
        guard let page = page else {
            return XCTFail("ページが組み立てられなかった")
        }
        let size = CandidateLayout.panelSize(for: page, rowHeight: 30, footerHeight: 10, minWidth: 100, maxWidth: 200)
        XCTAssertEqual(size.height, 3 * 30 + 10)
        XCTAssertEqual(size.width, 100)
    }

    func testPanelSizeWithEmptyPageShowsFooterOnly() {
        let page = CandidatePage(
            items: [],
            pageStartIndex: 0,
            selectedGlobalIndex: 0,
            selectedRowInPage: 0,
            currentPage: 1,
            totalPages: 1,
            totalCount: 0
        )
        let size = CandidateLayout.panelSize(for: page)
        XCTAssertEqual(size.height, 22)
        XCTAssertEqual(size.width, 220)
    }
}
