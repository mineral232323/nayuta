//! Android JNI 層（`com.nayuta.ime.converter.v2.NativeV2Engine`）。
//!
//! 外部クレート（`jni` クレートを含む）には一切依存せず、`jni.h` の
//! `JNINativeInterface` を生の関数ポインタ表として直に叩く。 使用するのは
//! 次の 9 スロットだけで、添字は NDK r28c の `jni.h` の宣言順
//! （`JNINativeInterface` の 0 番から数えた位置）と一致している。
//!
//! | 添字 | 関数 |
//! | --- | --- |
//! | 168 | `GetStringUTFLength` |
//! | 169 | `GetStringUTFChars` |
//! | 170 | `ReleaseStringUTFChars` |
//! | 171 | `GetArrayLength` |
//! | 176 | `NewByteArray` |
//! | 200 | `GetByteArrayRegion` |
//! | 203 | `GetIntArrayRegion` |
//! | 205 | `GetFloatArrayRegion` |
//! | 208 | `SetByteArrayRegion` |
//!
//! 境界越えを 1 回のデコードにつき 1 往復に抑えるため、n-best も候補一覧も
//! 自前のリトルエンディアン形式に詰めて `ByteArray` 1 本で返す
//! （[`pack_nbest`] / [`pack_candidates`]）。 これらの詰め込み処理は
//! `cfg(android)` の外に置いてあるので、ホストの `cargo test` でも検証できる。

use crate::decoder::DecodeOutput;

/// n-best ペイロードのヘッダ（パス数 `u32`）。
pub const NBEST_HEADER_LEN: usize = 4;
/// 1 パスあたりの固定部: `total_score f64` + `base_score f64` + `text_len u32`。
pub const NBEST_PATH_HEADER_LEN: usize = 20;
/// 1 エッジあたりの固定部: `start u32` + `end u32` + `word_cost i32`。
pub const NBEST_EDGE_LEN: usize = 12;
/// 候補ペイロードのヘッダ（候補数 `u32`）。
pub const CANDIDATES_HEADER_LEN: usize = 4;

/// n-best の結果を 1 本の `ByteArray` に詰める。
///
/// 形式（すべてリトルエンディアン）:
///
/// ```text
/// u32 n_paths
/// パスごとに繰り返し:
///   f64 total_score
///   f64 base_score
///   u32 text_len
///   u8[text_len] surface (UTF-8)
///   u32 n_edges
///   n_edges 回: u32 start / u32 end / i32 word_cost
/// ```
pub fn pack_nbest(paths: &[DecodeOutput]) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 * paths.len());
    out.extend_from_slice(&(paths.len() as u32).to_le_bytes());
    for path in paths {
        let bytes = path.text.as_bytes();
        out.extend_from_slice(&path.total_score.to_le_bytes());
        out.extend_from_slice(&path.base_score.to_le_bytes());
        out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(bytes);
        out.extend_from_slice(&(path.path.len() as u32).to_le_bytes());
        for edge in &path.path {
            out.extend_from_slice(&(edge.start as u32).to_le_bytes());
            out.extend_from_slice(&(edge.end as u32).to_le_bytes());
            out.extend_from_slice(&edge.word_cost.to_le_bytes());
        }
    }
    out
}

/// 区間候補（`(surface, word_cost)` の昇順リスト）を 1 本の `ByteArray` に詰める。
///
/// ```text
/// u32 n_cands
/// 候補ごとに繰り返し:
///   u32 surface_len
///   u8[surface_len] surface (UTF-8)
///   i32 word_cost
/// ```
pub fn pack_candidates(candidates: &[(String, i32)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 * candidates.len() + CANDIDATES_HEADER_LEN);
    out.extend_from_slice(&(candidates.len() as u32).to_le_bytes());
    for (surface, cost) in candidates {
        let bytes = surface.as_bytes();
        out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(bytes);
        out.extend_from_slice(&cost.to_le_bytes());
    }
    out
}

/// n-best 1 件（`total_score`, `base_score`, 表記, `(start, end, word_cost)` の弧列）。
pub type NBestRow = (f64, f64, String, Vec<(u32, u32, i32)>);

/// ホスト側でも使えるペイロード読み出し（テストと Python 側の検証用）。
pub fn read_nbest(payload: &[u8]) -> Vec<NBestRow> {
    let mut out = Vec::new();
    if payload.len() < NBEST_HEADER_LEN {
        return out;
    }
    let n_paths = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
    let mut cursor = NBEST_HEADER_LEN;
    for _ in 0..n_paths {
        if payload.len() < cursor + NBEST_PATH_HEADER_LEN {
            break;
        }
        let total = f64::from_le_bytes(payload[cursor..cursor + 8].try_into().unwrap());
        let base = f64::from_le_bytes(payload[cursor + 8..cursor + 16].try_into().unwrap());
        let text_len =
            u32::from_le_bytes(payload[cursor + 16..cursor + 20].try_into().unwrap()) as usize;
        cursor += NBEST_PATH_HEADER_LEN;
        if payload.len() < cursor + text_len + 4 {
            break;
        }
        let surface = String::from_utf8_lossy(&payload[cursor..cursor + text_len]).into_owned();
        cursor += text_len;
        let n_edges =
            u32::from_le_bytes(payload[cursor..cursor + 4].try_into().unwrap()) as usize;
        cursor += 4;
        let mut edges = Vec::with_capacity(n_edges);
        for _ in 0..n_edges {
            if payload.len() < cursor + NBEST_EDGE_LEN {
                return out;
            }
            let start =
                u32::from_le_bytes(payload[cursor..cursor + 4].try_into().unwrap());
            let end =
                u32::from_le_bytes(payload[cursor + 4..cursor + 8].try_into().unwrap());
            let cost = i32::from_le_bytes(payload[cursor + 8..cursor + 12].try_into().unwrap());
            edges.push((start, end, cost));
            cursor += NBEST_EDGE_LEN;
        }
        out.push((total, base, surface, edges));
    }
    out
}

/// [`pack_candidates`] の逆変換。
pub fn read_candidates(payload: &[u8]) -> Vec<(String, i32)> {
    let mut out = Vec::new();
    if payload.len() < CANDIDATES_HEADER_LEN {
        return out;
    }
    let n = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
    let mut cursor = CANDIDATES_HEADER_LEN;
    for _ in 0..n {
        if payload.len() < cursor + 4 {
            break;
        }
        let len = u32::from_le_bytes(payload[cursor..cursor + 4].try_into().unwrap()) as usize;
        cursor += 4;
        if payload.len() < cursor + len + 4 {
            break;
        }
        let surface = String::from_utf8_lossy(&payload[cursor..cursor + len]).into_owned();
        cursor += len;
        let cost = i32::from_le_bytes(payload[cursor..cursor + 4].try_into().unwrap());
        cursor += 4;
        out.push((surface, cost));
    }
    out
}

// --------------------------------------------------------------------------- #
// Android 実装
// --------------------------------------------------------------------------- #
#[cfg(target_os = "android")]
mod android {
    use core::ffi::{c_char, c_void};

    use crate::bundle::Bundle;
    use crate::decoder::{DecodeOutput, DecoderParams, LeftContextInput, NayutaEngine};
    use crate::ffi::{cdparams_from_profile, PROFILE_COUNT};

    use super::{pack_candidates, pack_nbest};

    pub type JBoolean = u8;
    pub type JByte = i8;
    pub type JInt = i32;
    pub type JLong = i64;
    pub type JFloat = f32;
    pub type JSize = i32;
    pub type JObject = *mut c_void;
    pub type JClass = JObject;
    pub type JString = JObject;
    pub type JArray = JObject;

    /// `jni.h` の `JNINativeInterface`（先頭 4 スロットは予約で、以降すべて
    /// 関数ポインタなので、単なる `void*` 配列として扱える）。
    #[repr(C)]
    pub struct JniNativeInterface {
        pub slots: [*const c_void; 233],
    }

    const IDX_GET_STRING_UTF_LENGTH: usize = 168;
    const IDX_GET_STRING_UTF_CHARS: usize = 169;
    const IDX_RELEASE_STRING_UTF_CHARS: usize = 170;
    const IDX_GET_ARRAY_LENGTH: usize = 171;
    const IDX_NEW_BYTE_ARRAY: usize = 176;
    const IDX_GET_BYTE_ARRAY_REGION: usize = 200;
    const IDX_GET_INT_ARRAY_REGION: usize = 203;
    const IDX_GET_FLOAT_ARRAY_REGION: usize = 205;
    const IDX_SET_BYTE_ARRAY_REGION: usize = 208;

    type GetStringUtfLengthFn = unsafe extern "system" fn(*mut *const JniNativeInterface, JString) -> JSize;
    type GetStringUtfCharsFn =
        unsafe extern "system" fn(*mut *const JniNativeInterface, JString, *mut JBoolean) -> *const c_char;
    type ReleaseStringUtfCharsFn =
        unsafe extern "system" fn(*mut *const JniNativeInterface, JString, *const c_char);
    type GetArrayLengthFn = unsafe extern "system" fn(*mut *const JniNativeInterface, JArray) -> JSize;
    type NewByteArrayFn =
        unsafe extern "system" fn(*mut *const JniNativeInterface, JSize) -> JArray;
    type GetByteArrayRegionFn =
        unsafe extern "system" fn(*mut *const JniNativeInterface, JArray, JSize, JSize, *mut JByte);
    type GetIntArrayRegionFn =
        unsafe extern "system" fn(*mut *const JniNativeInterface, JArray, JSize, JSize, *mut JInt);
    type GetFloatArrayRegionFn =
        unsafe extern "system" fn(*mut *const JniNativeInterface, JArray, JSize, JSize, *mut JFloat);
    type SetByteArrayRegionFn =
        unsafe extern "system" fn(*mut *const JniNativeInterface, JArray, JSize, JSize, *const JByte);

    /// 1 つの `JNIEnv*` から取り出した関数ポインタ束。
    struct Jni {
        env: *mut *const JniNativeInterface,
    }

    impl Jni {
        #[inline]
        fn slot(&self, index: usize) -> *const c_void {
            unsafe { (*(*self.env)).slots[index] }
        }

        #[inline]
        unsafe fn string_utf_length(&self) -> GetStringUtfLengthFn {
            std::mem::transmute(self.slot(IDX_GET_STRING_UTF_LENGTH))
        }
        #[inline]
        unsafe fn string_utf_chars(&self) -> GetStringUtfCharsFn {
            std::mem::transmute(self.slot(IDX_GET_STRING_UTF_CHARS))
        }
        #[inline]
        unsafe fn release_string_utf_chars(&self) -> ReleaseStringUtfCharsFn {
            std::mem::transmute(self.slot(IDX_RELEASE_STRING_UTF_CHARS))
        }
        #[inline]
        unsafe fn array_length(&self) -> GetArrayLengthFn {
            std::mem::transmute(self.slot(IDX_GET_ARRAY_LENGTH))
        }
        #[inline]
        unsafe fn new_byte_array(&self) -> NewByteArrayFn {
            std::mem::transmute(self.slot(IDX_NEW_BYTE_ARRAY))
        }
        #[inline]
        unsafe fn get_byte_array_region(&self) -> GetByteArrayRegionFn {
            std::mem::transmute(self.slot(IDX_GET_BYTE_ARRAY_REGION))
        }
        #[inline]
        unsafe fn get_int_array_region(&self) -> GetIntArrayRegionFn {
            std::mem::transmute(self.slot(IDX_GET_INT_ARRAY_REGION))
        }
        #[inline]
        unsafe fn get_float_array_region(&self) -> GetFloatArrayRegionFn {
            std::mem::transmute(self.slot(IDX_GET_FLOAT_ARRAY_REGION))
        }
        #[inline]
        unsafe fn set_byte_array_region(&self) -> SetByteArrayRegionFn {
            std::mem::transmute(self.slot(IDX_SET_BYTE_ARRAY_REGION))
        }

        /// `jstring` を借用した `&str`（不正 UTF-8 は空文字）。
        unsafe fn string(&self, value: JString) -> String {
            if value.is_null() {
                return String::new();
            }
            let get_chars = self.string_utf_chars();
            let release = self.release_string_utf_chars();
            let raw = get_chars(self.env, value, std::ptr::null_mut());
            if raw.is_null() {
                return String::new();
            }
            let len = self.string_utf_length()(self.env, value).max(0) as usize;
            let bytes = std::slice::from_raw_parts(raw as *const u8, len);
            // 修正 UTF-8（NUL 無し）なのでそのまま復号できる。
            let text = String::from_utf8_lossy(bytes).into_owned();
            release(self.env, value, raw);
            text
        }

        /// `jfloatArray` を `Vec<f32>` に落とす（null / 空は空ベクタ）。
        unsafe fn floats(&self, array: JArray) -> Vec<f32> {
            if array.is_null() {
                return Vec::new();
            }
            let len = self.array_length()(self.env, array).max(0) as usize;
            if len == 0 {
                return Vec::new();
            }
            let mut out = vec![0.0f32; len];
            self.get_float_array_region()(self.env, array, 0, len as JSize, out.as_mut_ptr());
            out
        }

        /// `jintArray` を `Vec<i32>` に落とす。
        unsafe fn ints(&self, array: JArray) -> Vec<i32> {
            if array.is_null() {
                return Vec::new();
            }
            let len = self.array_length()(self.env, array).max(0) as usize;
            if len == 0 {
                return Vec::new();
            }
            let mut out = vec![0i32; len];
            self.get_int_array_region()(self.env, array, 0, len as JSize, out.as_mut_ptr());
            out
        }

        /// `jbyteArray`（符号付き）を `Vec<u8>` に落とし、`!= 0` の真偽値にする。
        unsafe fn flags(&self, array: JArray) -> Vec<bool> {
            if array.is_null() {
                return Vec::new();
            }
            let len = self.array_length()(self.env, array).max(0) as usize;
            if len == 0 {
                return Vec::new();
            }
            let mut out = vec![0i8; len];
            self.get_byte_array_region()(self.env, array, 0, len as JSize, out.as_mut_ptr());
            out.iter().map(|&v| v != 0).collect()
        }

        /// ペイロードを `jbyteArray` にして返す。
        unsafe fn byte_array(&self, payload: &[u8]) -> JArray {
            let new_array = self.new_byte_array();
            let array = new_array(self.env, payload.len() as JSize);
            if array.is_null() || payload.is_empty() {
                return array;
            }
            self.set_byte_array_region()(
                self.env,
                array,
                0,
                payload.len() as JSize,
                payload.as_ptr() as *const JByte,
            );
            array
        }

        /// `decode_profile` セクションから、または既定値から `DecoderParams` を作る。
        unsafe fn decoder_params(&self, engine: &NayutaEngine, profile: &[f64]) -> DecoderParams {
            let _ = engine;
            if profile.len() >= PROFILE_COUNT {
                if let Some(params) = cdparams_from_profile(profile) {
                    return (&params).into();
                }
            }
            DecoderParams::default()
        }
    }

    /// `nayuta_engine_open_bundle` 相当のハンドルを包む（`nativeFree` で解放）。
    struct Handle {
        engine: Box<NayutaEngine>,
        profile: Vec<f64>,
    }

    unsafe fn engine_from_handle(handle: JLong) -> Option<&'static mut Handle> {
        if handle == 0 {
            return None;
        }
        Some(&mut *(handle as *mut Handle))
    }

    fn load_profile(bundle: &Bundle) -> Vec<f64> {
        match bundle.raw_section("decode_profile") {
            Ok(bytes) if bytes.len() % 8 == 0 => bytes
                .chunks_exact(8)
                .map(|chunk| {
                    f64::from_le_bytes(chunk.try_into().expect("8 byte chunk"))
                })
                .collect(),
            _ => Vec::new(),
        }
    }

    fn wrap(bundle: Bundle) -> JLong {
        match NayutaEngine::from_bundle(&bundle) {
            Ok(engine) => {
                let profile = load_profile(&bundle);
                let handle = Box::new(Handle {
                    engine: Box::new(engine),
                    profile,
                });
                Box::into_raw(handle) as JLong
            }
            Err(_) => 0,
        }
    }

    #[no_mangle]
    pub unsafe extern "system" fn Java_com_nayuta_ime_converter_v2_NativeV2Engine_nativeOpenBundlePath(
        env: *mut *const JniNativeInterface,
        _class: JClass,
        path: JString,
    ) -> JLong {
        let jni = Jni { env };
        let path = jni.string(path);
        match Bundle::open_path(&path) {
            Ok(bundle) => wrap(bundle),
            Err(_) => 0,
        }
    }

    #[no_mangle]
    pub unsafe extern "system" fn Java_com_nayuta_ime_converter_v2_NativeV2Engine_nativeOpenBundleFd(
        _env: *mut *const JniNativeInterface,
        _class: JClass,
        fd: JInt,
        offset: JLong,
        length: JLong,
    ) -> JLong {
        if fd < 0 || offset < 0 || length <= 0 {
            return 0;
        }
        match Bundle::open_fd(fd, offset as u64, length as u64) {
            Ok(bundle) => wrap(bundle),
            Err(_) => 0,
        }
    }

    #[no_mangle]
    pub unsafe extern "system" fn Java_com_nayuta_ime_converter_v2_NativeV2Engine_nativeFree(
        _env: *mut *const JniNativeInterface,
        _class: JClass,
        handle: JLong,
    ) {
        if handle == 0 {
            return;
        }
        drop(Box::from_raw(handle as *mut Handle));
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "system" fn Java_com_nayuta_ime_converter_v2_NativeV2Engine_nativeDecodeNbest(
        env: *mut *const JniNativeInterface,
        _class: JClass,
        handle: JLong,
        reading: JString,
        boundary_probs: JArray,
        katakana_probs: JArray,
        left_sem_ids: JArray,
        left_is_func: JArray,
        left_right_id: JInt,
        seed_surface: JString,
        seed_lemma: JString,
        seed_particle: JString,
        max_paths: JInt,
    ) -> JArray {
        let jni = Jni { env };
        let Some(state) = engine_from_handle(handle) else {
            return jni.byte_array(&pack_nbest(&[]));
        };
        let reading = jni.string(reading);
        if reading.trim().is_empty() {
            return jni.byte_array(&pack_nbest(&[]));
        }
        let params = jni.decoder_params(&state.engine, &state.profile);
        let boundary_values = jni.floats(boundary_probs);
        let katakana_values = jni.floats(katakana_probs);
        let left_ids = jni.ints(left_sem_ids);
        let left_func = jni.flags(left_is_func);
        let surface = jni.string(seed_surface);
        let lemma = jni.string(seed_lemma);
        let particle = jni.string(seed_particle);

        let mut left = LeftContextInput::new(&left_ids, &left_func);
        left.seed_right_id = left_right_id.clamp(0, u16::MAX as JInt) as u16;
        left.seed_surface = &surface;
        left.seed_lemma = &lemma;
        left.seed_particle = &particle;

        let paths: Vec<DecodeOutput> = state.engine.decode_with_katakana_nbest(
            &reading,
            &boundary_values,
            &katakana_values,
            &params,
            &left,
            max_paths.max(1) as usize,
        );
        jni.byte_array(&pack_nbest(&paths))
    }

    #[no_mangle]
    pub unsafe extern "system" fn Java_com_nayuta_ime_converter_v2_NativeV2Engine_nativeCandidatesFor(
        env: *mut *const JniNativeInterface,
        _class: JClass,
        handle: JLong,
        reading: JString,
        max_cands: JInt,
    ) -> JArray {
        let jni = Jni { env };
        let Some(state) = engine_from_handle(handle) else {
            return jni.byte_array(&pack_candidates(&[]));
        };
        let reading = jni.string(reading);
        let candidates = state
            .engine
            .candidates_for(&reading, max_cands.max(0) as usize);
        jni.byte_array(&pack_candidates(&candidates))
    }

    #[no_mangle]
    pub unsafe extern "system" fn Java_com_nayuta_ime_converter_v2_NativeV2Engine_nativeContainsPair(
        env: *mut *const JniNativeInterface,
        _class: JClass,
        handle: JLong,
        reading: JString,
        surface: JString,
    ) -> JBoolean {
        let jni = Jni { env };
        let Some(state) = engine_from_handle(handle) else {
            return 0;
        };
        let reading = jni.string(reading);
        let surface = jni.string(surface);
        u8::from(state.engine.contains_pair(&reading, &surface))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::DecodedEdgeInfo;

    fn sample_path(text: &str) -> DecodeOutput {
        DecodeOutput {
            text: text.to_string(),
            path: vec![
                DecodedEdgeInfo {
                    start: 0,
                    end: 3,
                    surface_id: 7,
                    left_id: 1,
                    right_id: 1,
                    word_cost: 2500,
                    sem_id: 0,
                    unknown: false,
                },
                DecodedEdgeInfo {
                    start: 3,
                    end: 5,
                    surface_id: 9,
                    left_id: 2,
                    right_id: 2,
                    word_cost: -50,
                    sem_id: -1,
                    unknown: false,
                },
            ],
            total_score: -1234.5,
            base_score: -1000.25,
            semantic_score: 0.0,
            colloc_score: 0.0,
            n_edges: 2,
            n_hypotheses: 4,
            n_collocation_pairs: 0,
            latency_ms: 1.0,
        }
    }

    #[test]
    fn test_pack_nbest_round_trip() {
        let paths = vec![sample_path("税金を納める"), sample_path("税を治める")];
        let payload = pack_nbest(&paths);
        let decoded = read_nbest(&payload);
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0].2, "税金を納める");
        assert_eq!(decoded[0].0, -1234.5);
        assert_eq!(decoded[0].1, -1000.25);
        assert_eq!(
            decoded[0].3,
            vec![(0u32, 3u32, 2500i32), (3, 5, -50)]
        );
        // 全パスが過不足なく詰まっている（末尾の切り詰めも余りも無い）。
        let expected: usize = paths
            .iter()
            .map(|path| {
                NBEST_PATH_HEADER_LEN
                    + path.text.len()
                    + 4
                    + path.path.len() * NBEST_EDGE_LEN
            })
            .sum::<usize>()
            + NBEST_HEADER_LEN;
        assert_eq!(payload.len(), expected);
    }

    #[test]
    fn test_pack_nbest_empty() {
        let payload = pack_nbest(&[]);
        assert_eq!(payload.len(), NBEST_HEADER_LEN);
        assert!(read_nbest(&payload).is_empty());
    }

    #[test]
    fn test_pack_candidates_round_trip() {
        let candidates = vec![
            ("税金".to_string(), 2500i32),
            ("ぜいきん".to_string(), 4200),
        ];
        let payload = pack_candidates(&candidates);
        assert_eq!(read_candidates(&payload), candidates);
        assert!(read_candidates(&pack_candidates(&[])).is_empty());
    }
}
