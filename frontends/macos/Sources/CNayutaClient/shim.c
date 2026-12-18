/*
 * SwiftPM は C ターゲットに最低 1 つの翻訳単位を要求するためだけに存在する空の実装。
 * 実シンボルは libnayuta_client_ffi.a（Rust）側にあり、ヘッダは nayuta_client_bridge.h が
 * crates/nayuta-client-ffi/include/nayuta_client.h を引き込む。
 */

int nayuta_cnayutaclient_shim_unused(void) { return 0; }
