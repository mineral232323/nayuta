package com.nayuta.ime.keyboard

import android.text.InputType
import android.view.inputmethod.EditorInfo

/** 入力欄の用途種別。 */
enum class EditorFieldKind {
    TEXT,
    EMAIL,
    URI,
    PASSWORD,
    NUMBER,
}

/**
 * 現在の入力欄から導出した英字・レイアウト向けの文脈情報。
 *
 * [android.view.inputmethod.EditorInfo] をそのまま持ち回らず、必要な情報だけを
 * 純粋データに落とすことで、単体テスト（Robolectric なし）からも扱えるようにする。
 */
data class EditorContext(
    val fieldKind: EditorFieldKind = EditorFieldKind.TEXT,
    val enterAction: EnterActionType = EnterActionType.DONE,
    /**
     * 複数行の入力欄か（Enter を改行として扱う欄か）。
     *
     * `TYPE_TEXT_FLAG_MULTI_LINE` か `IME_FLAG_NO_ENTER_ACTION` のどちらかで判定する。
     * チャットアプリ（Discord 等）は複数行の入力欄に `IME_ACTION_SEND` を宣言するので、
     * エディタアクションの有無だけで送信か改行かを決めると改行できなくなる（#72）。
     */
    val multiline: Boolean = false,
    /** 入力欄が要求する自動大文字化モード（`InputType.TYPE_TEXT_FLAG_CAP_*` のビットマスク）。 */
    val capFlags: Int = 0,
    /** 予測・補完や学習を禁止すべき欄か（パスワード・NO_SUGGESTIONS 等）。 */
    val privateOrNoSuggestions: Boolean = false,
    /**
     * アプリが [EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING] を立てているか。
     *
     * シークレット（インコグニート）モードの入力欄。ユーザー辞書・オンライン学習の
     * どちらにも書いてはいけない。
     */
    val noPersonalizedLearning: Boolean = false,
) {
    companion object {
        /** [info] から文脈情報を組み立てる。null のときは既定値。 */
        fun from(info: EditorInfo?): EditorContext {
            if (info == null) return EditorContext()
            val inputType = info.inputType
            val clazz = inputType and InputType.TYPE_MASK_CLASS
            val variation = inputType and InputType.TYPE_MASK_VARIATION
            val flags = inputType and InputType.TYPE_MASK_FLAGS

            val isPassword = when (clazz) {
                InputType.TYPE_CLASS_TEXT -> variation == InputType.TYPE_TEXT_VARIATION_PASSWORD ||
                    variation == InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD ||
                    variation == InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD

                InputType.TYPE_CLASS_NUMBER -> variation == InputType.TYPE_NUMBER_VARIATION_PASSWORD
                else -> false
            }

            val fieldKind = when {
                isPassword -> EditorFieldKind.PASSWORD
                clazz == InputType.TYPE_CLASS_NUMBER ||
                    clazz == InputType.TYPE_CLASS_PHONE ||
                    clazz == InputType.TYPE_CLASS_DATETIME -> EditorFieldKind.NUMBER

                clazz == InputType.TYPE_CLASS_TEXT && (
                    variation == InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS ||
                        variation == InputType.TYPE_TEXT_VARIATION_WEB_EMAIL_ADDRESS
                    ) -> EditorFieldKind.EMAIL

                clazz == InputType.TYPE_CLASS_TEXT &&
                    variation == InputType.TYPE_TEXT_VARIATION_URI -> EditorFieldKind.URI

                else -> EditorFieldKind.TEXT
            }

            val imeOptions = info.imeOptions
            val noEnterAction = (imeOptions and EditorInfo.IME_FLAG_NO_ENTER_ACTION) != 0
            val multiline = noEnterAction ||
                (inputType and InputType.TYPE_TEXT_FLAG_MULTI_LINE) != 0
            // 複数行の欄はアプリが送信・検索などを宣言していても Enter は改行にする
            val action = imeOptions and EditorInfo.IME_MASK_ACTION
            val enterAction = if (multiline) {
                EnterActionType.NEWLINE
            } else {
                when (action) {
                    EditorInfo.IME_ACTION_SEARCH -> EnterActionType.SEARCH
                    EditorInfo.IME_ACTION_SEND -> EnterActionType.SEND
                    EditorInfo.IME_ACTION_GO -> EnterActionType.GO
                    EditorInfo.IME_ACTION_NEXT -> EnterActionType.NEXT
                    EditorInfo.IME_ACTION_DONE -> EnterActionType.DONE
                    else -> EnterActionType.NEWLINE
                }
            }

            // 自動大文字化は通常のテキスト欄だけが対象（パスワード・URL 等では無効）
            val capFlags = if (clazz == InputType.TYPE_CLASS_TEXT && !isPassword &&
                fieldKind == EditorFieldKind.TEXT
            ) {
                flags and (
                    InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS or
                        InputType.TYPE_TEXT_FLAG_CAP_WORDS or
                        InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
                    )
            } else {
                0
            }

            // アプリが「この欄は学習するな」と言っているか。
            // Chrome のシークレットモード等はパスワード variation ではなくこのフラグで来るので、
            // inputType のフラグだけでなく imeOptions も見る必要がある。
            val noPersonalizedLearning =
                (imeOptions and EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING) != 0

            val noSuggestions = isPassword ||
                fieldKind == EditorFieldKind.URI ||
                fieldKind == EditorFieldKind.EMAIL ||
                (flags and InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS) != 0 ||
                noPersonalizedLearning

            return EditorContext(
                fieldKind = fieldKind,
                enterAction = enterAction,
                multiline = multiline,
                capFlags = capFlags,
                privateOrNoSuggestions = noSuggestions,
                noPersonalizedLearning = noPersonalizedLearning,
            )
        }
    }
}
