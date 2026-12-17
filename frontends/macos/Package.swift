// swift-tools-version: 5.10
// Nayuta macOS 版（InputMethodKit フロントエンド）の SwiftPM 定義。
//
// UI フレームワークに依存しないロジック（キー変換・UTF-16 プリエディット計算・候補パネル座標）を
// `NayutaCore` に閉じ込め、CI（Linux ホストから見た `macos-latest`）で `swift test` を高速に回せる
// ようにしている。C ABI（crates/nayuta-client-ffi）は `CNayutaClient` ブリッジ経由で読む。
import PackageDescription

let package = Package(
    name: "NayutaMac",
    platforms: [.macOS(.v13)],
    products: [
        .executable(name: "NayutaIM", targets: ["NayutaIM"]),
        .library(name: "NayutaCore", targets: ["NayutaCore"]),
    ],
    targets: [
        // cbindgen 生成の nayuta_client.h をそのまま公開する C ターゲット。
        .target(
            name: "CNayutaClient",
            publicHeadersPath: "include"
        ),
        // AppKit / InputMethodKit 非依存の純粋ロジック。単体テストの対象はここだけ。
        .target(
            name: "NayutaCore",
            dependencies: ["CNayutaClient"]
        ),
        // IMKit デーモン本体（Nayuta.app/Contents/MacOS/Nayuta）。
        // `Sources/NayutaIM/main.swift`（`NSApplication` + `IMKServer` の初期化）が唯一の
        // エントリポイントなので、これが無いと実行ファイルのリンク（_main 未定義）で落ちる。
        .executableTarget(
            name: "NayutaIM",
            dependencies: ["CNayutaClient", "NayutaCore"],
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("InputMethodKit"),
                .linkedFramework("Carbon"),
            ]
        ),
        .testTarget(
            name: "NayutaCoreTests",
            // テストは NAYUTA_KEY_* / NAYUTA_PREEDIT_* 定数を直接参照するため、
            // 推移的な依存に頼らず CNayutaClient も明示的に宣言する。
            dependencies: ["NayutaCore", "CNayutaClient"]
        ),
    ]
)
