package com.nayuta.ime.settings

import com.nayuta.ime.rust.NayutaRustBridge
import com.nayuta.ime.rust.NayutaRustBridge.CatalogCategory
import com.nayuta.ime.rust.NayutaRustBridge.CatalogControl
import com.nayuta.ime.rust.NayutaRustBridge.CatalogItem

/**
 * 設定画面から見た「Rust カタログの読み取り口」。
 *
 * 画面はここからカテゴリのタイトル・説明と、項目のタイトル・説明・選択肢を引く。
 * 日本語文言は `crates/nayuta-proto/src/catalog.rs` が正で、Kotlin 側に
 * 二重管理しない（`docs/rust-unification.md` §5.4）。
 *
 * カタログに項目が無い場合（Rust にまだ無い項目・ネイティブの JSON 破損）でも
 * 描画が止まらないよう、ID をタイトルにした最小の項目を返す。
 */
class SettingsCatalogView(private val categories: List<CatalogCategory>) {

    /** カテゴリ本体（無ければ null）。 */
    fun category(categoryId: String): CatalogCategory? =
        categories.firstOrNull { it.id == categoryId }

    /** カテゴリの日本語タイトル（無ければ [fallback]）。 */
    fun categoryTitle(categoryId: String, fallback: String): String =
        category(categoryId)?.title?.ifEmpty { null } ?: fallback

    /** カテゴリの説明文（無ければ空）。 */
    fun categoryDescription(categoryId: String): String =
        category(categoryId)?.description.orEmpty()

    /**
     * 項目 1 つ。
     *
     * 見つからない場合は ID をタイトルにした [CatalogControl.Unknown] の項目を返す
     * （呼び出し側はそのままスイッチなどを描ける）。
     */
    fun item(categoryId: String, itemId: String): CatalogItem =
        category(categoryId)?.items?.firstOrNull { it.id == itemId }
            ?: CatalogItem(
                id = itemId,
                title = itemId,
                description = "",
                control = CatalogControl.Unknown,
                scope = "common",
                configKey = null,
            )

    companion object {
        /**
         * Rust のカタログを読む（ネイティブが無い環境では同梱フォールバック）。
         *
         * [NayutaRustBridge.settingsCatalog] は 6 カテゴリを必ず返すので、
         * ここが空になることはない。
         */
        fun load(platform: String = NayutaRustBridge.PLATFORM_ANDROID): SettingsCatalogView =
            SettingsCatalogView(NayutaRustBridge.settingsCatalog(platform))
    }
}
