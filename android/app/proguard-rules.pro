# Nayuta IME — R8 / リソース縮小の keep ルール。
#
# release ビルドは `isMinifyEnabled = true` / `isShrinkResources = true` で
# 難読化と縮小を行う。Manifest・XML から参照される Service / Activity / View は
# AGP が自動で keep するので、ここには **JNI とリフレクションでしか触られない
# ものだけ** を書く。

# ONNX Runtime の Java バインディングは JNI 側からクラス名・メソッド名で引かれる。
# 難読化するとセッション生成時に UnsatisfiedLinkError / ClassNotFoundException になる。
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**

# ネイティブメソッドはシグネチャが JNI と一致していないと解決できない。
-keepclasseswithmembernames,includedescriptorclasses class * {
    native <methods>;
}

# Parcelable / Serializable で状態を復元するクラス（設定画面・入力状態）
-keepclassmembers class * implements android.os.Parcelable {
    public static final ** CREATOR;
}
