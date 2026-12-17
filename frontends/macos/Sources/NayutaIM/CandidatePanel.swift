import AppKit
// 角丸と枠は `CALayer` 側で作る（`NSView` の描画だけでは縁が汚れる）。
import QuartzCore

import NayutaCore

/// 候補を出す自前の非アクティブパネル。
///
/// 標準の `IMKCandidates` はアプリごとに `selectedRange` / `insertText` の実装が違うため、
/// 表示位置がずれたり注釈が崩れたりする。そこで Windows 版と同じ方針で自前の `NSPanel` を持つ:
///
/// - `.nonactivatingPanel` かつキーウィンドウにならない → 入力中のアプリからフォーカスを奪わない。
/// - `NSVisualEffectView(.popover)` → ライト / ダークモードに自動追従し、下の文字が透ける。
/// - 座標計算は `NayutaCore.CandidateLayout` の純粋関数（左下原点・画面下端での上フリップ・
///   左右クランプ）に任せ、ここでは寸法どおりに並べるだけにする。
final class CandidatePanel {
    /// 行がクリックされたときに呼ばれる。引数は一覧全体での候補の通し番号。
    var onSelect: ((Int) -> Void)?

    /// 1 行の高さ。`CandidateLayout.panelSize` へ同じ値を渡すこと。
    static let rowHeight: CGFloat = 24
    /// フッター（ページ表示）の高さ。
    static let footerHeight: CGFloat = 22
    /// 1 ページに出す最大行数（テンキーの `1`〜`9` に対応させる）。
    static let maxRows = 9

    private static let minWidth: CGFloat = 220
    private static let maxWidth: CGFloat = 420
    /// キャレットとパネルの隙間（pt）。
    private static let caretGap: CGFloat = 4
    /// 行の左右パディング。
    private static let rowInset: CGFloat = 8
    /// 画面を特定できなかったときの控え（外部ディスプレイを外した直後など）。
    private static let fallbackVisibleFrame = CGRect(x: 0, y: 0, width: 1440, height: 900)

    private let panel: CandidateWindow
    private let effectView = NSVisualEffectView()
    private let footerLabel = NSTextField(labelWithString: "")
    private var rows: [CandidateRow] = []

    init() {
        panel = CandidateWindow(
            contentRect: NSRect(
                x: 0,
                y: 0,
                width: CandidatePanel.minWidth,
                height: CandidatePanel.rowHeight + CandidatePanel.footerHeight
            ),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )

        // `.popUpMenu` はフルスクリーンアプリの上にも出る。`.ignoresCycle` は `Cmd+`` の
        // ウィンドウ巡回に候補パネルを混ぜないため。
        panel.level = .popUpMenu
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]
        panel.isFloatingPanel = true
        panel.becomesKeyOnlyIfNeeded = true
        panel.hidesOnDeactivate = false
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.isReleasedWhenClosed = false
        panel.animationBehavior = .none
        panel.isMovable = false

        effectView.material = .popover
        // フローティングパネルの背面を透過ブラーさせるため `.behindWindow` を使う。
        effectView.blendingMode = .behindWindow
        effectView.state = .active
        effectView.wantsLayer = true
        // `wantsLayer = true` の直後でも `layer` が生えていないことがあるので、必ず用意する。
        let effectLayer = effectView.layer ?? CALayer()
        effectView.layer = effectLayer
        effectLayer.cornerRadius = 8
        effectLayer.masksToBounds = true
        // 角丸の縁を 1px の枠で締める（枠が無いと明るい背景で輪郭が消える）。
        effectLayer.borderWidth = 1
        effectLayer.borderColor = NSColor.separatorColor.withAlphaComponent(0.35).cgColor
        panel.contentView = effectView

        footerLabel.font = .systemFont(ofSize: 10)
        footerLabel.textColor = .secondaryLabelColor
        footerLabel.alignment = .right
        footerLabel.lineBreakMode = .byTruncatingTail
        effectView.addSubview(footerLabel)
    }

    deinit {
        panel.orderOut(nil)
    }

    /// ページを表示する。`caretRect` は画面座標（左下原点）のキャレット行矩形。
    func show(page: CandidatePage, caretRect: CGRect) {
        guard !page.items.isEmpty else {
            hide()
            return
        }

        buildRows(for: page)

        let estimated = CandidateLayout.panelSize(
            for: page,
            rowHeight: CandidatePanel.rowHeight,
            footerHeight: CandidatePanel.footerHeight,
            minWidth: CandidatePanel.minWidth,
            maxWidth: CandidatePanel.maxWidth
        )
        // `panelSize` は文字幅を行高の比率で近似する概算なので、実測して足りなければ広げる。
        let width = min(max(estimated.width, measuredWidth()), CandidatePanel.maxWidth)
        // ページ設定が 9 件を超えても描画するのは 9 行までなので、高さもそれに合わせる。
        let maxHeight = CGFloat(CandidatePanel.maxRows) * CandidatePanel.rowHeight
            + CandidatePanel.footerHeight
        let size = CGSize(width: width.rounded(.up), height: min(estimated.height, maxHeight))

        let visibleFrame = screen(containing: caretRect.origin)?.visibleFrame
            ?? CandidatePanel.fallbackVisibleFrame
        let origin = CandidateLayout.panelOrigin(
            caretRect: caretRect,
            panelSize: size,
            visibleFrame: visibleFrame,
            gap: CandidatePanel.caretGap
        )

        panel.setFrame(
            NSRect(x: origin.x, y: origin.y, width: size.width, height: size.height),
            display: true
        )
        layoutContent()
        // `orderFront` はアプリをアクティブにしてしまうので `orderFrontRegardless` を使う。
        panel.orderFrontRegardless()
    }

    /// 候補パネルを隠す。表示していないときは何もしない。
    func hide() {
        panel.orderOut(nil)
    }

    /// 表示中か。
    var isVisible: Bool {
        return panel.isVisible
    }

    // MARK: - 行の組み立て

    private func buildRows(for page: CandidatePage) {
        let visibleItems = Array(page.items.prefix(CandidatePanel.maxRows))

        // ページ移動のたびに作り直さず、足りない分だけ足して余りを外す。
        while rows.count < visibleItems.count {
            let row = CandidateRow()
            row.onSelect = { [weak self] index in
                self?.onSelect?(index)
            }
            effectView.addSubview(row)
            rows.append(row)
        }
        while rows.count > visibleItems.count {
            rows.removeLast().removeFromSuperview()
        }

        for (offset, entry) in visibleItems.enumerated() {
            rows[offset].configure(
                entry: entry,
                number: offset + 1,
                selected: offset == page.selectedRowInPage
            )
        }

        // `currentPage` / `totalPages` は 1 始まりなので、そのまま「2 / 3（45件）」で出せる。
        footerLabel.stringValue = "\(page.currentPage) / \(page.totalPages)（\(page.totalCount)件）"
    }

    private func layoutContent() {
        let bounds = effectView.bounds

        let count = rows.count
        for (offset, row) in rows.enumerated() {
            // 座標は左下原点。1 行目（offset 0）が一番上に来るよう下から積む。
            let y = CandidatePanel.footerHeight
                + CGFloat(count - 1 - offset) * CandidatePanel.rowHeight
            row.frame = NSRect(
                x: 0,
                y: y,
                width: bounds.width,
                height: CandidatePanel.rowHeight
            )
            row.needsLayout = true
        }

        footerLabel.frame = NSRect(
            x: CandidatePanel.rowInset,
            y: (CandidatePanel.footerHeight - 13) / 2,
            width: max(0, bounds.width - CandidatePanel.rowInset * 2),
            height: 13
        )
    }

    /// 行とフッターの実測幅。概算より広いときだけ `show` がこちらを採用する。
    private func measuredWidth() -> CGFloat {
        var width = footerLabel.intrinsicContentSize.width + CandidatePanel.rowInset * 2
        for row in rows {
            width = max(width, row.fittingWidth)
        }
        return width
    }

    /// 点を含む `NSScreen`。見つからなければ主画面 → 先頭画面の順に落とす。
    private func screen(containing point: CGPoint) -> NSScreen? {
        if let screen = NSScreen.screens.first(where: { $0.frame.contains(point) }) {
            return screen
        }
        return NSScreen.main ?? NSScreen.screens.first
    }
}

/// 入力中のアプリからフォーカスを奪わないパネル。
///
/// `NSPanel` + `.nonactivatingPanel` でもキーウィンドウになり得るため、明示的に禁止する。
/// キーウィンドウにならないと `mouseDown` は「最初のクリック」で捨てられるので、
/// 行側で `acceptsFirstMouse` を真にしている。
private final class CandidateWindow: NSPanel {
    override var canBecomeKey: Bool {
        return false
    }

    override var canBecomeMain: Bool {
        return false
    }
}

/// 候補 1 行（`1` の番号バッジ + 見出し + 右寄せの注釈）。クリックで選択する。
private final class CandidateRow: NSView {
    var entry: CandidateEntry?
    var onSelect: ((Int) -> Void)?

    private let badge = NSTextField(labelWithString: "")
    private let surfaceLabel = NSTextField(labelWithString: "")
    private let annotationLabel = NSTextField(labelWithString: "")
    private var isSelectedRow = false

    private static let badgeWidth: CGFloat = 16
    private static let gap: CGFloat = 6
    private static let inset: CGFloat = 8

    init() {
        super.init(frame: .zero)
        setUp()
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
        setUp()
    }

    /// 行の内容を差し替える。`number` はページ内の 1 始まりの番号（テンキーに対応）。
    func configure(entry: CandidateEntry, number: Int, selected: Bool) {
        self.entry = entry
        badge.stringValue = String(number)
        surfaceLabel.stringValue = entry.surface

        let annotation = entry.annotation ?? ""
        annotationLabel.stringValue = annotation
        annotationLabel.isHidden = annotation.isEmpty

        isSelectedRow = selected
        applySelectionColors()
        needsLayout = true
        needsDisplay = true
    }

    /// 内容を実測した幅（バッジ + 見出し + 注釈 + 左右の余白）。
    var fittingWidth: CGFloat {
        var width = CandidateRow.inset * 2 + CandidateRow.badgeWidth + CandidateRow.gap
        width += surfaceLabel.intrinsicContentSize.width
        if !annotationLabel.isHidden {
            width += CandidateRow.gap + annotationLabel.intrinsicContentSize.width
        }
        return width
    }

    override func layout() {
        super.layout()

        let textHeight: CGFloat = 15
        let midY = (bounds.height - textHeight) / 2

        badge.frame = NSRect(x: CandidateRow.inset, y: midY, width: CandidateRow.badgeWidth, height: textHeight)

        var annotationWidth: CGFloat = 0
        if !annotationLabel.isHidden {
            let ideal = annotationLabel.intrinsicContentSize.width
            annotationWidth = min(max(ideal, 24), bounds.width * 0.4)
        }
        annotationLabel.frame = NSRect(
            x: bounds.width - CandidateRow.inset - annotationWidth,
            y: midY,
            width: annotationWidth,
            height: textHeight
        )

        let surfaceX = badge.frame.maxX + CandidateRow.gap
        let surfaceRight = annotationLabel.isHidden
            ? bounds.width - CandidateRow.inset
            : annotationLabel.frame.minX - CandidateRow.gap
        surfaceLabel.frame = NSRect(
            x: surfaceX,
            y: midY,
            width: max(0, surfaceRight - surfaceX),
            height: textHeight
        )
    }

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        guard isSelectedRow else { return }
        let highlight = NSBezierPath(
            roundedRect: bounds.insetBy(dx: 3, dy: 1),
            xRadius: 5,
            yRadius: 5
        )
        NSColor.selectedContentBackgroundColor.setFill()
        highlight.fill()
    }

    override func mouseDown(with event: NSEvent) {
        // フォーカスは移さず、選択だけをコントローラへ通知する
        // （`insertText` などの描画はコントローラ側が行う）。
        guard let entry = entry else { return }
        onSelect?(entry.index)
    }

    override func acceptsFirstMouse(for event: NSEvent?) -> Bool {
        return true
    }

    // MARK: - Private

    private func setUp() {
        wantsLayer = true

        badge.font = .monospacedDigitSystemFont(ofSize: 10, weight: .medium)
        badge.alignment = .center
        badge.textColor = .secondaryLabelColor

        surfaceLabel.font = .systemFont(ofSize: 13)
        surfaceLabel.textColor = .labelColor
        surfaceLabel.lineBreakMode = .byTruncatingTail
        surfaceLabel.maximumNumberOfLines = 1

        annotationLabel.font = .systemFont(ofSize: 11)
        annotationLabel.textColor = .secondaryLabelColor
        annotationLabel.alignment = .right
        annotationLabel.lineBreakMode = .byTruncatingTail
        annotationLabel.maximumNumberOfLines = 1

        addSubview(badge)
        addSubview(surfaceLabel)
        addSubview(annotationLabel)
    }

    /// 選択行はアクセントカラーで塗るので、文字色もその上で読める色へ切り替える
    /// （明るい背景に白文字、といった組み合わせを避ける）。
    private func applySelectionColors() {
        if isSelectedRow {
            badge.textColor = .selectedMenuItemTextColor
            surfaceLabel.textColor = .selectedMenuItemTextColor
            annotationLabel.textColor = .selectedMenuItemTextColor.withAlphaComponent(0.7)
        } else {
            badge.textColor = .secondaryLabelColor
            surfaceLabel.textColor = .labelColor
            annotationLabel.textColor = .secondaryLabelColor
        }
    }
}
