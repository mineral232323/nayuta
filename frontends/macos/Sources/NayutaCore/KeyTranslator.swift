import Foundation
import CNayutaClient

/// `NSEvent` から取り出したキー入力。
///
/// AppKit に依存させないため、`NSEvent` のプロパティを値として持つだけの構造体にしてある
/// （`NayutaIM` 側が `.keyDown` イベントから詰め替え、`NayutaCoreTests` は直接組み立てる）。
public struct KeyTranslatorInput: Sendable {
    /// `NSEvent.keyCode`（`Carbon.HIToolbox` の `kVK_*`）。
    public let keyCode: UInt16
    /// `NSEvent.characters`（Option 併用時は特殊文字・死音になることがある）。
    public let characters: String?
    /// `NSEvent.charactersIgnoringModifiers`（Shift 以外の修飾を無視した印字文字）。
    public let charactersIgnoringModifiers: String?
    public let shift: Bool
    public let control: Bool
    public let option: Bool
    public let command: Bool

    public init(
        keyCode: UInt16,
        characters: String?,
        charactersIgnoringModifiers: String?,
        shift: Bool,
        control: Bool,
        option: Bool,
        command: Bool
    ) {
        self.keyCode = keyCode
        self.characters = characters
        self.charactersIgnoringModifiers = charactersIgnoringModifiers
        self.shift = shift
        self.control = control
        self.option = option
        self.command = command
    }
}

/// `NSEvent.keyDown` を、デーモンが解釈する `NayutaKeyEvent` へ変換する純粋関数。
///
/// `kVK_*`（キー位置）だけで制御キーを判定し、印字可能キーは `characters` 系の文字から
/// Unicode スカラーを取り出す。これにより JIS / US 配列の差は文字側で吸収され、
/// ローマ字テーブル・キーマップの解釈はすべて `nayuta-daemon` 側に一本化される
/// （Dumb Frontend 原則）。
public enum KeyTranslator {
    /// 印字文字を持たない制御キーの対応表。
    ///
    /// 矢印キーに付く `.numericPad` / `.function` フラグは意味を持たないため参照しない。
    private static let fixedKeys: [UInt16: NayutaKeyCode] = [
        0x31: NAYUTA_KEY_SPACE,          // kVK_Space
        0x24: NAYUTA_KEY_ENTER,          // kVK_Return
        0x4C: NAYUTA_KEY_ENTER,          // kVK_ANSI_KeypadEnter
        0x33: NAYUTA_KEY_BACKSPACE,      // kVK_Delete（Mac の Delete は Backspace）
        0x75: NAYUTA_KEY_DELETE,         // kVK_ForwardDelete（Fn+Delete）
        0x35: NAYUTA_KEY_ESCAPE,         // kVK_Escape
        0x7B: NAYUTA_KEY_LEFT,           // kVK_LeftArrow
        0x7C: NAYUTA_KEY_RIGHT,          // kVK_RightArrow
        0x7D: NAYUTA_KEY_DOWN,           // kVK_DownArrow
        0x7E: NAYUTA_KEY_UP,             // kVK_UpArrow
        0x74: NAYUTA_KEY_PAGE_UP,        // kVK_PageUp
        0x79: NAYUTA_KEY_PAGE_DOWN,      // kVK_PageDown
        0x73: NAYUTA_KEY_HOME,           // kVK_Home
        0x77: NAYUTA_KEY_END,            // kVK_End
        0x61: NAYUTA_KEY_F6,             // kVK_F6（ひらがな）
        0x62: NAYUTA_KEY_F7,             // kVK_F7（全角カタカナ）
        0x64: NAYUTA_KEY_F8,             // kVK_F8（半角カタカナ）
        0x65: NAYUTA_KEY_F9,             // kVK_F9（全角英数）
        0x6D: NAYUTA_KEY_F10,            // kVK_F10（半角英数）
        0x66: NAYUTA_KEY_EISU,           // kVK_JIS_Eisu
        0x68: NAYUTA_KEY_KANA,           // kVK_JIS_Kana
    ]

    /// JIS 配列の ¥ キー。`characters` が空で来る配列があるため `\` へフォールバックする。
    private static let jisYenKeyCode: UInt16 = 0x5D
    /// JIS 配列の ¥ キーの代替文字（`\`, U+005C）。
    private static let backslashScalarValue: UInt32 = 0x5C
    /// Shift+Tab のときに `characters` へ入る backtab 制御文字（U+0019）。
    private static let backtabCharacter = "\u{19}"
    /// kVK_Tab。
    private static let tabKeyCode: UInt16 = 0x30

    /// 仮想キーコードと印字文字から `NayutaKeyEvent` を作る。解釈できないキーは `nil`。
    public static func translate(_ input: KeyTranslatorInput) -> NayutaKeyEvent? {
        if input.keyCode == tabKeyCode {
            // Shift+Tab は `characters` が backtab (0x19) になるので shift を立て直す。
            let isBacktab = input.characters == backtabCharacter
            return event(NAYUTA_KEY_TAB, shift: isBacktab ? true : nil, from: input)
        }

        if let code = fixedKeys[input.keyCode] {
            return event(code, from: input)
        }

        guard let scalar = printableScalar(for: input) else { return nil }
        return event(NAYUTA_KEY_CHAR, unicode: scalar, from: input)
    }

    // MARK: - Helpers

    private static func event(
        _ code: NayutaKeyCode,
        unicode: UInt32 = 0,
        shift: Bool? = nil,
        from input: KeyTranslatorInput
    ) -> NayutaKeyEvent {
        NayutaKeyEvent(
            code: code,
            unicode_char: unicode,
            shift: shift ?? input.shift,
            ctrl: input.control,
            alt: input.option,
            super_key: input.command
        )
    }

    /// 印字可能な Unicode スカラー値。
    ///
    /// `ctrl` / `option` / `command` 押下時は、macOS が `characters` を制御文字や Option 特有の
    /// 合成文字（死音・`å` など）に置き換えるため `charactersIgnoringModifiers` を優先する。
    /// 通常入力時は Shift を反映した `characters` を優先する。
    private static func printableScalar(for input: KeyTranslatorInput) -> UInt32? {
        let preferIgnoringModifiers = input.control || input.option || input.command
        let preferred = preferIgnoringModifiers ? input.charactersIgnoringModifiers : input.characters
        let fallback = preferIgnoringModifiers ? input.characters : input.charactersIgnoringModifiers

        if let value = printableScalar(from: preferred) { return value }
        if let value = printableScalar(from: fallback) { return value }

        // JIS の ¥ キーは配列によって `characters` が空になる。その場合だけ `\` として扱う。
        if input.keyCode == jisYenKeyCode { return backslashScalarValue }
        return nil
    }

    /// 文字列の先頭スカラーが印字可能なら、その値（UTF-32）を返す。
    ///
    /// 制御文字（U+0000..U+001F, U+007F）とファンクションキー由来の私用領域
    /// （U+F700..U+F8FF）は印字文字ではないため弾く。
    private static func printableScalar(from string: String?) -> UInt32? {
        guard let string = string, let scalar = string.unicodeScalars.first else { return nil }
        let value = scalar.value
        if value < 0x20 || value == 0x7F { return nil }
        if (0xF700...0xF8FF).contains(value) { return nil }
        return value
    }
}
