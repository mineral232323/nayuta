package com.nayuta.ime.settings

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Typeface
import android.graphics.drawable.RippleDrawable
import android.text.InputType
import android.util.TypedValue
import android.view.Gravity
import android.view.ViewGroup
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.widget.AppCompatEditText
import com.google.android.material.button.MaterialButton
import com.google.android.material.card.MaterialCardView
import com.google.android.material.chip.Chip
import com.google.android.material.chip.ChipGroup
import com.google.android.material.color.MaterialColors
import com.google.android.material.divider.MaterialDivider
import com.google.android.material.materialswitch.MaterialSwitch
import com.google.android.material.slider.Slider
import com.google.android.material.textfield.MaterialAutoCompleteTextView
import com.google.android.material.textfield.TextInputLayout
import com.nayuta.ime.rust.NayutaRustBridge

/**
 * 設定画面で使う Material 3 の共通部品。
 *
 * [com.nayuta.ime.SettingsActivity] の画面ごとの組み立てコードを短く保つために、
 * 「見出し・カード・行・コントロール」だけをここへ集める。色は必ず
 * [MaterialColors] 経由でテーマから引く（ライト / ダーク両対応、ハードコード禁止）。
 *
 * タイトル・説明・選択肢のラベルは Rust の設定カタログ
 * （[NayutaRustBridge.CatalogItem]）から受け取り、日本語文言を Kotlin 側へ
 * 二重管理しない（`docs/rust-unification.md` §5.4）。
 */
class SettingsUiFactory(private val context: Context) {

    private val density: Float get() = context.resources.displayMetrics.density

    /** dp を px に直す。 */
    fun dp(value: Int): Int = (value * density).toInt()

    /** セクション見出し。カードの上に置く。 */
    fun sectionHeader(text: String): TextView = TextView(context).apply {
        this.text = text
        setTextAppearance(STYLE_TITLE_SMALL)
        setTextColor(MaterialColors.getColor(context, ATTR_COLOR_PRIMARY, FALLBACK_PRIMARY))
        setPadding(dp(4), dp(20), 0, dp(8))
    }

    /**
     * アウトラインカード。中身の縦 LinearLayout を受け取って組み立てる。
     * カード自体は幅いっぱい・高さは内容なり。
     */
    fun card(block: LinearLayout.() -> Unit): MaterialCardView {
        val column = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(8), dp(16), dp(8))
            block()
        }
        return MaterialCardView(context).apply {
            radius = dp(16).toFloat()
            strokeWidth = dp(1)
            setStrokeColor(MaterialColors.getColor(context, ATTR_COLOR_OUTLINE_VARIANT, FALLBACK_OUTLINE))
            setCardBackgroundColor(MaterialColors.getColor(context, ATTR_COLOR_SURFACE, FALLBACK_SURFACE))
            elevation = 0f
            addView(column)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { bottomMargin = dp(8) }
        }
    }

    /**
     * トップ画面のカテゴリ行。
     *
     * 左に「タイトル（BodyLarge）＋サマリ（BodySmall / muted）」、右端に `›`。
     * 行全体がタップ領域（最小 56dp）で、押すとリップルが出る。
     *
     * @return 行の [LinearLayout] と、サマリを書き換えるための [TextView]。
     *   サマリは設定値が変わったときに呼び出し側が更新する。
     */
    fun categoryRow(
        title: String,
        summary: String,
        onClick: () -> Unit,
    ): Pair<LinearLayout, TextView> {
        val summaryView = TextView(context).apply {
            text = summary
            setTextAppearance(STYLE_BODY_SMALL)
            setTextColor(
                MaterialColors.getColor(context, ATTR_COLOR_ON_SURFACE_VARIANT, FALLBACK_ON_SURFACE_VARIANT),
            )
            setPadding(0, dp(2), 0, 0)
        }
        val texts = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            addView(
                TextView(context).apply {
                    text = title
                    setTextAppearance(STYLE_BODY_LARGE)
                    setTextColor(
                        MaterialColors.getColor(context, ATTR_COLOR_ON_SURFACE, FALLBACK_ON_SURFACE),
                    )
                },
            )
            addView(summaryView)
        }
        val chevron = TextView(context).apply {
            text = "›"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 22f)
            typeface = Typeface.DEFAULT
            setTextColor(
                MaterialColors.getColor(context, ATTR_COLOR_ON_SURFACE_VARIANT, FALLBACK_ON_SURFACE_VARIANT),
            )
            setPadding(dp(12), 0, 0, 0)
        }
        val rippleColor = MaterialColors.getColor(context, ATTR_COLOR_CONTROL_HIGHLIGHT, FALLBACK_RIPPLE)
        val row = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            minimumHeight = dp(56)
            setPadding(dp(12), dp(12), dp(8), dp(12))
            isClickable = true
            isFocusable = true
            background = RippleDrawable(ColorStateList.valueOf(rippleColor), null, null)
            addView(
                texts,
                LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f),
            )
            addView(chevron)
            setOnClickListener { onClick() }
        }
        return row to summaryView
    }

    /** ラベル（行の見出し）。 */
    fun label(text: String): TextView = TextView(context).apply {
        this.text = text
        setTextAppearance(STYLE_BODY_LARGE)
        setTextColor(MaterialColors.getColor(context, ATTR_COLOR_ON_SURFACE, FALLBACK_ON_SURFACE))
        setPadding(0, dp(16), 0, dp(4))
    }

    /** 補足テキスト（説明・件数表示など）。 */
    fun caption(text: String): TextView = TextView(context).apply {
        this.text = text
        setTextAppearance(STYLE_BODY_SMALL)
        setTextColor(
            MaterialColors.getColor(context, ATTR_COLOR_ON_SURFACE_VARIANT, FALLBACK_ON_SURFACE_VARIANT),
        )
        setPadding(0, dp(10), 0, dp(10))
    }

    /** 項目の説明文（タイトルの下・コントロールの上）。 */
    fun description(text: String): TextView = TextView(context).apply {
        this.text = text
        setTextAppearance(STYLE_BODY_SMALL)
        setTextColor(
            MaterialColors.getColor(context, ATTR_COLOR_ON_SURFACE_VARIANT, FALLBACK_ON_SURFACE_VARIANT),
        )
        setPadding(0, 0, 0, dp(6))
    }

    /** 中身を縦に並べるだけの入れ物（動的に書き換える一覧などに使う）。 */
    fun column(): LinearLayout = LinearLayout(context).apply {
        orientation = LinearLayout.VERTICAL
    }

    /** 横に並べる行（削除ボタン付きの一覧など）。 */
    fun row(): LinearLayout = LinearLayout(context).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
    }

    /** 行の区切り線。 */
    fun divider(): MaterialDivider = MaterialDivider(context).apply {
        setDividerColor(
            MaterialColors.getColor(context, ATTR_COLOR_OUTLINE_VARIANT, FALLBACK_OUTLINE),
        )
        setDividerInsetStart(dp(0))
        setDividerInsetEnd(dp(0))
    }

    /**
     * プルダウン（Material の Exposed Dropdown Menu）。
     *
     * 上にラベル、下に選択フィールドを置く。欄のどこを押しても開くよう、
     * フィールドのフォーカスを外してクリックで開くようにしている。
     */
    fun dropdown(
        title: String,
        items: List<String>,
        selected: Int,
        detail: String? = null,
        onChange: (Int) -> Unit,
    ): LinearLayout = LinearLayout(context).apply {
        orientation = LinearLayout.VERTICAL
        addView(label(title))
        if (!detail.isNullOrEmpty()) addView(description(detail))

        val field = MaterialAutoCompleteTextView(context).apply {
            inputType = InputType.TYPE_NULL
            isCursorVisible = false
            setSimpleItems(items.toTypedArray())
            setText(items[selected.coerceIn(0, items.size - 1)], false)
            setOnItemClickListener { _, _, position, _ -> onChange(position) }
            isFocusable = false
            isClickable = true
            setOnClickListener { showDropDown() }
        }
        val wrap = TextInputLayout(
            context,
            null,
            ATTR_TEXT_INPUT_EXPOSED_DROPDOWN,
        ).apply {
            setEndIconMode(TextInputLayout.END_ICON_DROPDOWN_MENU)
            addView(field)
            setOnClickListener { field.showDropDown() }
        }
        addView(
            wrap,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { bottomMargin = dp(12) },
        )
    }

    /** スイッチ行（ラベル + 右端のスイッチ、行全体で 56dp 以上）。 */
    fun switchRow(text: String, checked: Boolean, onChange: (Boolean) -> Unit): LinearLayout =
        LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            minimumHeight = dp(56)
            addView(
                TextView(context).apply {
                    this.text = text
                    setTextAppearance(STYLE_BODY_LARGE)
                    setTextColor(
                        MaterialColors.getColor(context, ATTR_COLOR_ON_SURFACE, FALLBACK_ON_SURFACE),
                    )
                },
                LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f),
            )
            addView(
                MaterialSwitch(context).apply {
                    isChecked = checked
                    setOnCheckedChangeListener { _, on -> onChange(on) }
                },
            )
        }

    // ------------------------------------------------------------------
    // 設定カタログ（Rust `SettingsCatalog`）をそのまま描く部品
    // ------------------------------------------------------------------

    /**
     * 項目のスイッチ行（タイトル + 説明 + 右端のスイッチ）。
     * 文言はカタログ（[NayutaRustBridge.CatalogItem]）から取る。
     */
    fun switchRow(
        item: NayutaRustBridge.CatalogItem,
        checked: Boolean,
        onChange: (Boolean) -> Unit,
    ): LinearLayout = LinearLayout(context).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        minimumHeight = dp(56)
        val texts = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, dp(8), dp(8), dp(8))
            addView(titleOf(item))
            if (item.description.isNotEmpty()) addView(description(item.description))
        }
        addView(texts, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        addView(
            MaterialSwitch(context).apply {
                isChecked = checked
                setOnCheckedChangeListener { _, on -> onChange(on) }
            },
        )
    }

    /** 項目のプルダウン（選択肢ラベルもカタログから）。 */
    fun dropdown(
        item: NayutaRustBridge.CatalogItem,
        selected: Int,
        onChange: (Int) -> Unit,
    ): LinearLayout = dropdown(
        title = item.title,
        items = choiceLabels(item),
        selected = selected,
        detail = item.description,
        onChange = onChange,
    )

    /**
     * 項目のスライダー（Rust の `SettingControl::Slider` の min / max / step をそのまま使う）。
     *
     * 保存値が刻みに乗っていない（旧バージョンの値など）場合は最寄りへ丸めて表示する。
     * 表示中の値ラベルはドラッグ中に [valueLabel] で書き換える。
     */
    fun slider(
        item: NayutaRustBridge.CatalogItem,
        value: Int,
        valueLabel: (Int) -> String,
        onChange: (Int) -> Unit,
    ): LinearLayout = LinearLayout(context).apply {
        orientation = LinearLayout.VERTICAL
        addView(label(item.title))
        if (item.description.isNotEmpty()) addView(description(item.description))

        val range = item.control as? NayutaRustBridge.CatalogControl.Slider
            ?: NayutaRustBridge.CatalogControl.Slider(0, 100, 1)
        val step = range.step.coerceAtLeast(1)
        val clamped = value.coerceIn(range.min, range.max)
        val snapped = range.min + ((clamped - range.min + step / 2) / step) * step

        val valueView = TextView(context).apply {
            text = valueLabel(clamped)
            setTextAppearance(STYLE_BODY_SMALL)
            setTextColor(
                MaterialColors.getColor(context, ATTR_COLOR_ON_SURFACE_VARIANT, FALLBACK_ON_SURFACE_VARIANT),
            )
            setPadding(0, 0, 0, dp(4))
        }
        addView(valueView)
        addView(
            Slider(context).apply {
                valueFrom = range.min.toFloat()
                valueTo = range.max.toFloat()
                stepSize = step.toFloat()
                this.value = snapped.toFloat()
                addOnChangeListener { _, current, _ ->
                    val intValue = current.toInt()
                    valueView.text = valueLabel(intValue)
                    onChange(intValue)
                }
            },
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { bottomMargin = dp(12) },
        )
    }

    /**
     * 表示専用の行（タイトル + 現在値 + 説明）。
     *
     * @return 行の [LinearLayout] と、値を書き換えるための [TextView]
     *   （エンジンの状態のように、あとから更新する行で使う）。
     */
    fun infoRow(item: NayutaRustBridge.CatalogItem, value: String): Pair<LinearLayout, TextView> {
        val valueView = TextView(context).apply {
            text = value
            setTextAppearance(STYLE_BODY_LARGE)
            setTextColor(
                MaterialColors.getColor(context, ATTR_COLOR_ON_SURFACE_VARIANT, FALLBACK_ON_SURFACE_VARIANT),
            )
            setPadding(0, dp(2), 0, 0)
        }
        val row = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, dp(10), 0, dp(10))
            addView(titleOf(item))
            addView(valueView)
            if (item.description.isNotEmpty()) addView(description(item.description))
        }
        return row to valueView
    }

    /**
     * 複数行の入力欄（`en_words.txt` の編集など）。
     *
     * @return 見出し込みの [LinearLayout] と、本文を読み書きするための [EditText]。
     */
    fun multilineTextInput(
        item: NayutaRustBridge.CatalogItem,
        value: String,
        minLines: Int = 8,
    ): Pair<LinearLayout, EditText> {
        val field = AppCompatEditText(context).apply {
            setText(value)
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE
            gravity = Gravity.TOP or Gravity.START
            this.minLines = minLines
            setPadding(dp(12), dp(12), dp(12), dp(12))
        }
        val group = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            addView(label(item.title))
            if (item.description.isNotEmpty()) addView(description(item.description))
            addView(
                TextInputLayout(context).apply { addView(field) },
                LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ),
            )
        }
        return group to field
    }

    /**
     * 単一行の入力欄（絞り込み・登録フォームなど）。
     *
     * @return 見出し込みの [LinearLayout] と、本文を読み書きするための [EditText]。
     */
    fun textField(
        title: String,
        hint: String,
        detail: String? = null,
        value: String = "",
    ): Pair<LinearLayout, EditText> {
        val field = AppCompatEditText(context).apply {
            this.hint = hint
            setText(value)
            inputType = InputType.TYPE_CLASS_TEXT
            setPadding(dp(12), dp(12), dp(12), dp(12))
        }
        val group = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            addView(label(title))
            if (!detail.isNullOrEmpty()) addView(description(detail))
            addView(
                TextInputLayout(context).apply { addView(field) },
                LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply { bottomMargin = dp(8) },
            )
        }
        return group to field
    }

    /** 選択状態を持つチップ（品詞の選択・一覧のバッジ）。 */
    fun chipButton(text: String, selected: Boolean, onClick: () -> Unit): Chip =
        Chip(context).apply {
            this.text = text
            isCheckable = true
            isChecked = selected
            setOnClickListener { onClick() }
        }

    /**
     * チップを横に並べる入れ物。
     *
     * 選択状態は呼び出し側が持つ（押されるたびに作り直す）ので、
     * [ChipGroup] の単一選択には頼らない。
     */
    fun chipGroup(): ChipGroup = ChipGroup(context).apply {
        isSingleSelection = false
        chipSpacingHorizontal = dp(6)
        chipSpacingVertical = dp(4)
    }

    /** カタログ項目のタイトル（項目が無いときは ID を出す）。 */
    private fun titleOf(item: NayutaRustBridge.CatalogItem): TextView = TextView(context).apply {
        text = item.title.ifEmpty { item.id }
        setTextAppearance(STYLE_BODY_LARGE)
        setTextColor(MaterialColors.getColor(context, ATTR_COLOR_ON_SURFACE, FALLBACK_ON_SURFACE))
    }

    /** 択一項目のラベル一覧（択一でなければ空）。 */
    private fun choiceLabels(item: NayutaRustBridge.CatalogItem): List<String> =
        (item.control as? NayutaRustBridge.CatalogControl.Choice)
            ?.options
            ?.map { it.label }
            .orEmpty()

    /** 塗りつぶしボタン（主要操作）。 */
    fun filledButton(text: String, onClick: () -> Unit): MaterialButton =
        MaterialButton(context).apply {
            this.text = text
            setOnClickListener { onClick() }
        }

    /** アウトラインボタン（副次操作）。 */
    fun outlinedButton(text: String, onClick: () -> Unit): MaterialButton =
        MaterialButton(context, null, ATTR_MATERIAL_BUTTON_OUTLINED).apply {
            this.text = text
            setOnClickListener { onClick() }
        }

    /** カード内にボタンを置くときのレイアウト。 */
    fun buttonParams(): LinearLayout.LayoutParams =
        LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.WRAP_CONTENT,
        ).apply { topMargin = dp(8); bottomMargin = dp(8) }

    private companion object {
        // Material 3 のテキスト外観（数値で持つと可読性が落ちるため定数にする）。
        val STYLE_TITLE_SMALL = com.google.android.material.R.style.TextAppearance_Material3_TitleSmall
        val STYLE_BODY_LARGE = com.google.android.material.R.style.TextAppearance_Material3_BodyLarge
        val STYLE_BODY_SMALL = com.google.android.material.R.style.TextAppearance_Material3_BodySmall

        val ATTR_COLOR_PRIMARY = com.google.android.material.R.attr.colorPrimary
        val ATTR_COLOR_SURFACE = com.google.android.material.R.attr.colorSurface
        val ATTR_COLOR_ON_SURFACE = com.google.android.material.R.attr.colorOnSurface
        val ATTR_COLOR_ON_SURFACE_VARIANT =
            com.google.android.material.R.attr.colorOnSurfaceVariant
        val ATTR_COLOR_OUTLINE_VARIANT = com.google.android.material.R.attr.colorOutlineVariant
        val ATTR_COLOR_CONTROL_HIGHLIGHT =
            com.google.android.material.R.attr.colorControlHighlight
        val ATTR_TEXT_INPUT_EXPOSED_DROPDOWN =
            com.google.android.material.R.attr.textInputOutlinedExposedDropdownMenuStyle
        val ATTR_MATERIAL_BUTTON_OUTLINED =
            com.google.android.material.R.attr.materialButtonOutlinedStyle

        // テーマ属性が欠けている場合の下限（不可視にならないようにする）。
        val FALLBACK_PRIMARY = 0xFF0B57D0.toInt()
        val FALLBACK_SURFACE = 0xFFFFFFFF.toInt()
        val FALLBACK_ON_SURFACE = 0xFF000000.toInt()
        val FALLBACK_ON_SURFACE_VARIANT = 0xFF44474F.toInt()
        val FALLBACK_OUTLINE = 0xFFC4C6D0.toInt()
        const val FALLBACK_RIPPLE = 0x1F000000
    }
}
