#ifndef NAYUTA_CLIENT_BRIDGE_H
#define NAYUTA_CLIENT_BRIDGE_H

/*
 * SwiftPM から見た Nayuta クライアント C ABI の入り口。
 *
 * 実体は cbindgen が生成する crates/nayuta-client-ffi/include/nayuta_client.h で、ここは
 * リポジトリ相対の #include で引き込むだけの薄いブリッジ。ヘッダを複製すると C ABI の変更に
 * 追随できず型がずれるため、必ず元ヘッダを指すこと。
 */

#include "../../../../../crates/nayuta-client-ffi/include/nayuta_client.h"

#endif /* NAYUTA_CLIENT_BRIDGE_H */
