import Foundation
import CoreGraphics
import CNayutaClient

/// 候補パネルの 1 行。`index` は一覧全体での通し番号（0 始まり）。
public struct CandidateEntry: Equatable, Sendable {
    public let index: Int
    public let surface: String
    public let annotation: String?

    public init(index: Int, surface: String, annotation: String?) {
        self.index = index
        self.surface = surface
        self.annotation = annotation
    }
}

/// 候補パネルの 1 ページ分。
///
/// ページ割りは Windows 版（`frontends/windows/src/layout.rs`）と同じ規則:
/// `pageStartIndex = (cursor / pageSize) * pageSize`。カーソルはページをまたぐと自動的に
/// そのページへ移る。
public struct CandidatePage: Equatable, Sendable {
    /// このページに表示する候補（通し番号付き）。
    public let items: [CandidateEntry]
    /// このページ先頭の通し番号。
    public let pageStartIndex: Int
    /// 選択中の候補の通し番号。
    public let selectedGlobalIndex: Int
    /// このページ内での選択行（`selectedGlobalIndex - pageStartIndex`）。
    public let selectedRowInPage: Int
    /// 1 始まりの現在ページ番号。
    public let currentPage: Int
    public let totalPages: Int
    /// 一覧全体の候補数。
    public let totalCount: Int

    public init(
        items: [CandidateEntry],
        pageStartIndex: Int,
        selectedGlobalIndex: Int,
        selectedRowInPage: Int,
        currentPage: Int,
        totalPages: Int,
        totalCount: Int
    ) {
        self.items = items
        self.pageStartIndex = pageStartIndex
        self.selectedGlobalIndex = selectedGlobalIndex
        self.selectedRowInPage = selectedRowInPage
        self.currentPage = currentPage
        self.totalPages = totalPages
        self.totalCount = totalCount
    }

    /// C ABI の更新から候補ページを組み立てる。候補が無い（または失敗した）場合は `nil`。
    public static func from(update: UnsafePointer<NayutaUiUpdate>) -> CandidatePage? {
        let value = update.pointee

        guard let candidates = value.candidates, value.candidates_len > 0 else { return nil }

        var items: [(surface: String, annotation: String?)] = []
        items.reserveCapacity(value.candidates_len)
        for index in 0..<value.candidates_len {
            let item = candidates[index]
            items.append((surface: cString(item.surface), annotation: annotation(item.annotation)))
        }

        return build(
            items: items,
            cursor: Int(value.candidate_cursor),
            pageSize: Int(value.candidate_page_size)
        )
    }

    /// 候補列からページを切り出す。カーソルは一覧全体の通し番号。
    public static func build(
        items: [(surface: String, annotation: String?)],
        cursor: Int,
        pageSize: Int
    ) -> CandidatePage? {
        guard !items.isEmpty else { return nil }

        let size = max(1, pageSize)
        let selected = min(max(cursor, 0), items.count - 1)
        let start = (selected / size) * size
        let end = min(start + size, items.count)

        var entries: [CandidateEntry] = []
        entries.reserveCapacity(end - start)
        for index in start..<end {
            entries.append(
                CandidateEntry(
                    index: index,
                    surface: items[index].surface,
                    annotation: items[index].annotation
                )
            )
        }

        let total = items.count
        return CandidatePage(
            items: entries,
            pageStartIndex: start,
            selectedGlobalIndex: selected,
            selectedRowInPage: selected - start,
            currentPage: start / size + 1,
            totalPages: (total + size - 1) / size,
            totalCount: total
        )
    }

    // MARK: - Helpers

    private static func cString(_ pointer: UnsafePointer<CChar>?) -> String {
        guard let pointer = pointer else { return "" }
        return String(validatingUTF8: pointer) ?? ""
    }

    /// 注釈は NULL と空文字のどちらも「注釈なし」として扱う（描画側で空欄を出さない）。
    private static func annotation(_ pointer: UnsafePointer<CChar>?) -> String? {
        let text = cString(pointer)
        return text.isEmpty ? nil : text
    }
}

/// 候補パネルの座標・寸法計算。AppKit を呼ばない純粋関数なので単体テストできる。
///
/// macOS の画面座標は **左下原点・Y 上向き**なので、Windows 版（左上原点）とは上下が反転する。
/// 通常はキャレットの直下、画面下端に収まらないときは直上へフリップする。
public enum CandidateLayout {
    /// キャレット矩形に対するパネル左上（`origin`）を決める。
    ///
    /// - Parameters:
    ///   - caretRect: `attributes(forCharacterIndex:)` で得たキャレット行の矩形（画面座標）。
    ///   - panelSize: 表示するパネルの寸法。
    ///   - visibleFrame: 対象 `NSScreen.visibleFrame`（Dock / メニューバーを除いた領域）。
    ///   - gap: キャレットとパネルの隙間。
    public static func panelOrigin(
        caretRect: CGRect,
        panelSize: CGSize,
        visibleFrame: CGRect,
        gap: CGFloat = 4
    ) -> CGPoint {
        var x = caretRect.minX
        // 既定はキャレットの直下（Y 上向きなのでキャレットの下端から下へずらす）。
        var y = caretRect.minY - gap - panelSize.height

        if y < visibleFrame.minY {
            // 画面下端に収まらないのでキャレットの直上へフリップする。
            y = caretRect.maxY + gap
        }

        // 左右端は可視領域内へクランプする（右端 → 左端の順に見る）。
        if x + panelSize.width > visibleFrame.maxX {
            x = visibleFrame.maxX - panelSize.width
        }
        if x < visibleFrame.minX {
            x = visibleFrame.minX
        }

        // フリップしても収まらない極端に低い画面ではパネルを可視領域へ収める。
        if y + panelSize.height > visibleFrame.maxY {
            y = visibleFrame.maxY - panelSize.height
        }
        if y < visibleFrame.minY {
            y = visibleFrame.minY
        }

        return CGPoint(x: x, y: y)
    }

    /// 表示するページからパネル寸法を求める。
    ///
    /// フォント計測を持ち込まないよう、文字幅は行高（`rowHeight`）に対する比率で近似する。
    /// 実測値との差は `NSPanel` 側の `fittingSize` で吸収する前提の概算。
    public static func panelSize(
        for page: CandidatePage,
        rowHeight: CGFloat = 24,
        footerHeight: CGFloat = 22,
        minWidth: CGFloat = 220,
        maxWidth: CGFloat = 420
    ) -> CGSize {
        let height = CGFloat(page.items.count) * rowHeight + footerHeight
        guard !page.items.isEmpty else {
            return CGSize(width: minWidth, height: height)
        }

        let glyphWidth = rowHeight * 0.62      // 全角 1 文字の概算幅
        let chrome = rowHeight * 1.4           // 番号バッジ + 左右パディング
        let separator = rowHeight * 0.8        // surface と annotation の間隔

        var widest: CGFloat = 0
        for entry in page.items {
            var width = chrome + CGFloat(entry.surface.count) * glyphWidth
            if let annotation = entry.annotation, !annotation.isEmpty {
                width += separator + CGFloat(annotation.count) * glyphWidth * 0.85
            }
            widest = max(widest, width)
        }

        let width = min(max(widest, minWidth), maxWidth)
        return CGSize(width: width, height: height)
    }
}
