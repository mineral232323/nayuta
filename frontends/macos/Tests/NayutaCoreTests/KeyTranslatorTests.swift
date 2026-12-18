import XCTest
import CNayutaClient
import NayutaCore

/// `KeyTranslator`（NSEvent → NayutaKeyEvent）の単体テスト。
///
/// 仮想キーコードは `Carbon.HIToolbox` の `kVK_*` の生値。C の enum は Swift では
/// `RawRepresentable` な構造体として取り込まれるため、比較は `rawValue` で行う。
final class KeyTranslatorTests: XCTestCase {
    // MARK: - Helpers

    private func input(
        _ keyCode: UInt16,
        characters: String? = nil,
        charactersIgnoringModifiers: String? = nil,
        shift: Bool = false,
        control: Bool = false,
        option: Bool = false,
        command: Bool = false
    ) -> KeyTranslatorInput {
        KeyTranslatorInput(
            keyCode: keyCode,
            characters: characters,
            charactersIgnoringModifiers: charactersIgnoringModifiers,
            shift: shift,
            control: control,
            option: option,
            command: command
        )
    }

    private func assertCode(
        _ event: NayutaKeyEvent?,
        _ expected: NayutaKeyCode,
        _ message: String = "",
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        guard let event = event else {
            XCTFail("translate が nil を返した: \(message)", file: file, line: line)
            return
        }
        XCTAssertEqual(event.code.rawValue, expected.rawValue, message, file: file, line: line)
    }

    private func assertChar(
        _ event: NayutaKeyEvent?,
        _ scalar: UInt32,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        assertCode(event, NAYUTA_KEY_CHAR, file: file, line: line)
        XCTAssertEqual(event?.unicode_char, scalar, file: file, line: line)
    }

    // MARK: - 制御キー

    func testSpaceMapsToSpaceKey() {
        assertCode(KeyTranslator.translate(input(0x31, characters: " ")), NAYUTA_KEY_SPACE)
        // Shift+Space でも Space のまま（修飾はイベント側に残す）。
        let shifted = KeyTranslator.translate(input(0x31, characters: " ", shift: true))
        assertCode(shifted, NAYUTA_KEY_SPACE)
        XCTAssertEqual(shifted?.shift, true)
        XCTAssertEqual(shifted?.unicode_char, 0)
    }

    func testReturnAndKeypadEnterMapToEnter() {
        assertCode(KeyTranslator.translate(input(0x24, characters: "\r")), NAYUTA_KEY_ENTER)
        assertCode(KeyTranslator.translate(input(0x4C, characters: "\r")), NAYUTA_KEY_ENTER)
    }

    func testDeleteAndForwardDelete() {
        // kVK_Delete は Mac の Delete キー = Backspace。
        assertCode(KeyTranslator.translate(input(0x33, characters: "\u{7F}")), NAYUTA_KEY_BACKSPACE)
        // kVK_ForwardDelete は Fn+Delete。
        assertCode(KeyTranslator.translate(input(0x75, characters: "\u{F728}")), NAYUTA_KEY_DELETE)
    }

    func testEscape() {
        assertCode(KeyTranslator.translate(input(0x35, characters: "\u{1B}")), NAYUTA_KEY_ESCAPE)
    }

    func testTabAndBacktab() {
        let tab = KeyTranslator.translate(input(0x30, characters: "\t"))
        assertCode(tab, NAYUTA_KEY_TAB)
        XCTAssertEqual(tab?.shift, false)

        // Shift+Tab は characters が backtab (U+0019) になり、modifierFlags 側に .shift が
        // 立っていないことがあるため、文字から shift を立て直す。
        let backtab = KeyTranslator.translate(input(0x30, characters: "\u{19}"))
        assertCode(backtab, NAYUTA_KEY_TAB)
        XCTAssertEqual(backtab?.shift, true)

        // modifierFlags に .shift があればそのまま維持する。
        let explicit = KeyTranslator.translate(input(0x30, characters: "\t", shift: true))
        XCTAssertEqual(explicit?.shift, true)
    }

    func testArrowKeys() {
        assertCode(KeyTranslator.translate(input(0x7B, characters: "\u{F702}")), NAYUTA_KEY_LEFT)
        assertCode(KeyTranslator.translate(input(0x7C, characters: "\u{F703}")), NAYUTA_KEY_RIGHT)
        assertCode(KeyTranslator.translate(input(0x7E, characters: "\u{F700}")), NAYUTA_KEY_UP)
        assertCode(KeyTranslator.translate(input(0x7D, characters: "\u{F701}")), NAYUTA_KEY_DOWN)
    }

    func testPageHomeEndKeys() {
        assertCode(KeyTranslator.translate(input(0x74)), NAYUTA_KEY_PAGE_UP)
        assertCode(KeyTranslator.translate(input(0x79)), NAYUTA_KEY_PAGE_DOWN)
        assertCode(KeyTranslator.translate(input(0x73)), NAYUTA_KEY_HOME)
        assertCode(KeyTranslator.translate(input(0x77)), NAYUTA_KEY_END)
    }

    func testFunctionKeysMapToTransformKeys() {
        assertCode(KeyTranslator.translate(input(0x61)), NAYUTA_KEY_F6)
        assertCode(KeyTranslator.translate(input(0x62)), NAYUTA_KEY_F7)
        assertCode(KeyTranslator.translate(input(0x64)), NAYUTA_KEY_F8)
        assertCode(KeyTranslator.translate(input(0x65)), NAYUTA_KEY_F9)
        assertCode(KeyTranslator.translate(input(0x6D)), NAYUTA_KEY_F10)
    }

    func testJisEisuAndKanaKeys() {
        assertCode(KeyTranslator.translate(input(0x66)), NAYUTA_KEY_EISU)
        assertCode(KeyTranslator.translate(input(0x68)), NAYUTA_KEY_KANA)
        // モードキーは印字文字を持たない（unicode_char は 0）。
        XCTAssertEqual(KeyTranslator.translate(input(0x68))?.unicode_char, 0)
    }

    // MARK: - 印字可能キー

    func testPrintableKeyUsesCharacters() {
        let event = KeyTranslator.translate(input(0x00, characters: "a", charactersIgnoringModifiers: "a"))
        assertChar(event, 0x61)
        XCTAssertEqual(event?.shift, false)
    }

    func testShiftedPrintableKeyKeepsShiftedCharacter() {
        // US 配列の Shift+1 は "!"（charactersIgnoringModifiers は "1"）。
        let event = KeyTranslator.translate(
            input(0x12, characters: "!", charactersIgnoringModifiers: "1", shift: true)
        )
        assertChar(event, 0x21)
        XCTAssertEqual(event?.shift, true)
    }

    func testControlPrefersCharactersIgnoringModifiers() {
        // Ctrl+K の characters は制御文字 (U+000B)、素の文字は ignoringModifiers 側。
        let event = KeyTranslator.translate(
            input(0x28, characters: "\u{0B}", charactersIgnoringModifiers: "k", control: true)
        )
        assertChar(event, 0x6B)
        XCTAssertEqual(event?.ctrl, true)
    }

    func testOptionPrefersCharactersIgnoringModifiers() {
        // Option+` は mode トグル（characters は合成文字になる）ので素の文字 "`" を送る。
        let event = KeyTranslator.translate(
            input(0x32, characters: "`", charactersIgnoringModifiers: "`", option: true)
        )
        assertChar(event, 0x60)
        XCTAssertEqual(event?.alt, true)

        // Option+a の characters は "å"。ignoringModifiers の "a" を優先する。
        let accented = KeyTranslator.translate(
            input(0x00, characters: "å", charactersIgnoringModifiers: "a", option: true)
        )
        assertChar(accented, 0x61)
        XCTAssertEqual(accented?.alt, true)
    }

    func testCommandPrefersCharactersIgnoringModifiers() {
        let event = KeyTranslator.translate(
            input(0x08, characters: "c", charactersIgnoringModifiers: "c", command: true)
        )
        assertChar(event, 0x63)
        XCTAssertEqual(event?.super_key, true)
    }

    func testAllModifiersArePropagated() {
        let event = KeyTranslator.translate(
            input(0x31, characters: " ", shift: true, control: true, option: true, command: true)
        )
        XCTAssertEqual(event?.shift, true)
        XCTAssertEqual(event?.ctrl, true)
        XCTAssertEqual(event?.alt, true)
        XCTAssertEqual(event?.super_key, true)
    }

    func testSurrogatePairCharacterBecomesSingleScalar() {
        // 絵文字は UTF-16 ではサロゲートペアだが、C ABI には UTF-32 スカラーで渡す。
        assertChar(KeyTranslator.translate(input(0x25, characters: "😀")), 0x1F600)
    }

    func testJapaneseCharacter() {
        assertChar(KeyTranslator.translate(input(0x00, characters: "あ")), 0x3042)
    }

    // MARK: - 弾くべき入力

    func testRejectsControlCharacters() {
        XCTAssertNil(KeyTranslator.translate(input(0x37, characters: "\u{7F}")))
        XCTAssertNil(KeyTranslator.translate(input(0x37, characters: "\u{01}")))
    }

    func testRejectsFunctionKeyPrivateUseScalars() {
        // U+F700..U+F8FF はファンクションキー等の私用領域で印字文字ではない。
        XCTAssertNil(KeyTranslator.translate(input(0x37, characters: "\u{F700}", charactersIgnoringModifiers: "\u{F700}")))
        XCTAssertNil(KeyTranslator.translate(input(0x37, characters: "\u{F8FF}")))
    }

    func testUnknownKeyWithoutCharactersReturnsNil() {
        XCTAssertNil(KeyTranslator.translate(input(0x37)))
        XCTAssertNil(KeyTranslator.translate(input(0x50)))
    }

    // MARK: - JIS 固有キー

    func testJisYenFallsBackToBackslash() {
        // JIS の ¥ キーは配列によって characters が空で来る。
        assertChar(KeyTranslator.translate(input(0x5D)), 0x5C)
        assertChar(KeyTranslator.translate(input(0x5D, characters: "")), 0x5C)
    }

    func testJisYenKeepsYenWhenAvailable() {
        assertChar(KeyTranslator.translate(input(0x5D, characters: "¥")), 0xA5)
    }

    func testJisUnderscoreKey() {
        assertChar(KeyTranslator.translate(input(0x5E, characters: "_")), 0x5F)
    }
}
