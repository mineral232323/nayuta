# Nayuta IME — R8 / リソース縮小の keep ルール。
#
# release ビルドは `isMinifyEnabled = true` / `isShrinkResources = true` で
# 難読化と縮小を行う。Manifest・XML から参照される Service / Activity / View は
# AGP が自動で keep するので、ここには **JNI とリフレクションでしか触られない
# ものだけ** を書く。

# 変換・辞書・設定・更新判定の JNI 層（crates/nayuta-android-jni）。
# ネイティブ側は `Java_com_nayuta_ime_rust_NayutaRustBridge_nativeXxx` という
# シンボル名で関数を引くため、クラス名とメソッド名を変えてはいけない。
# 難読化すると全 API が UnsatisfiedLinkError になる。
-keep class com.nayuta.ime.rust.NayutaRustBridge { *; }

# ネイティブメソッドはシグネチャが JNI と一致していないと解決できない。
-keepclasseswithmembernames,includedescriptorclasses class * {
    native <methods>;
}

# Parcelable / Serializable で状態を復元するクラス（設定画面・入力状態）
-keepclassmembers class * implements android.os.Parcelable {
    public static final ** CREATOR;
}
