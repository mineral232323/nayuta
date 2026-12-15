#!/usr/bin/env python3
"""`NV2B` バンドルから「絶対に参照されない意味テーブル行」を削る。

Stage 1 の `nayuta_v2_p6.nv2b` は `SEM_VOCAB` / `HR_VOCAB` が 360,000 行で
書き出されているが、実際に `entry.sem_id` が指すのは `max(sem_id)` までで、
その先の行はデコーダから到達できない（`decoder.rs` は `sem_id` だけで
`sem_int8_rows` / `sem_int8_scales` / `hr_entry_q` / `hr_entry_scales` /
`hr_entry_bias` を引く）。バンドルは APK に非圧縮で入るので、この到達不能な
行はそのまま APK 容量になる。

このスクリプトは 5 つのセクションを `max(sem_id) + 1` 行に切り詰め、
`params` の `SEM_VOCAB` / `HR_VOCAB` を同じ値に書き換える。変換結果は
ビット一致（切り詰めた行は参照されないため）で、デコーダのコード変更は不要。

使い方::

    python3 scripts/assets/slim_nv2b.py android/app/src/main/assets/dict/nayuta_v2_p6.nv2b
    python3 scripts/assets/slim_nv2b.py --dry-run <bundle>
    python3 scripts/assets/slim_nv2b.py --check <bundle>   # 検証のみ

`fetch_assets.sh` / `fetch_assets.py` から取得直後に呼ばれる。既に切り詰め
済みなら何もせず 0 で終わる（冪等）。
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
from dataclasses import dataclass

MAGIC = b"NV2B"
VERSION = 1
HEADER_LEN = 32
DIR_ENTRY_LEN = 40
NAME_LEN = 16
ALIGN = 8
PARAM_COUNT = 20

#: `params` の添字（`crates/nayuta-decoder/src/bundle.rs` の `param` と一致）。
P_N_ENTRIES = 1
P_SEM_VOCAB = 6
P_SEM_DIM = 7
P_HR_RES_DIM = 15
P_HR_VOCAB = 16

#: `params` のうち `SEM_VOCAB` / `HR_VOCAB` だけが変わる（それ以外は不変）。
MUTABLE_PARAMS = frozenset({P_SEM_VOCAB, P_HR_VOCAB})


@dataclass
class Section:
    name: str
    offset: int
    length: int
    elem_size: int
    reserved: int


class Bundle:
    """読み込み済みの `NV2B`（検証付き）。"""

    def __init__(self, data: bytes, source: str) -> None:
        self.data = data
        self.source = source
        if len(data) < HEADER_LEN:
            raise SystemExit(f"error: {source}: ヘッダが短すぎます")
        magic, version, flags, total, dir_off, n_sec, res = struct.unpack_from(
            "<4sHHQQII", data, 0
        )
        if magic != MAGIC:
            raise SystemExit(f"error: {source}: マジックが NV2B ではありません")
        if version != VERSION:
            raise SystemExit(f"error: {source}: 未対応のバージョン {version}")
        if total != len(data):
            raise SystemExit(
                f"error: {source}: 総長が一致しません（ヘッダ {total} / 実長 {len(data)}）"
            )
        self.version = version
        self.flags = flags
        self.reserved = res
        self.sections: list[Section] = []
        for i in range(n_sec):
            base = dir_off + i * DIR_ENTRY_LEN
            if base + DIR_ENTRY_LEN > len(data):
                raise SystemExit(f"error: {source}: セクション表が範囲外です")
            raw_name = data[base : base + NAME_LEN]
            name = raw_name.split(b"\0", 1)[0].decode("ascii")
            offset, length, elem_size, rsv = struct.unpack_from("<QQII", data, base + 16)
            if offset + length > len(data):
                raise SystemExit(f"error: {source}: セクション {name} が範囲外です")
            self.sections.append(Section(name, offset, length, elem_size, rsv))
        self.by_name = {section.name: section for section in self.sections}
        params_section = self.by_name.get("params")
        if params_section is None or params_section.length != PARAM_COUNT * 8:
            raise SystemExit(f"error: {source}: params セクションが不正です")
        self.params = list(
            struct.unpack_from(f"<{PARAM_COUNT}Q", data, params_section.offset)
        )

    def raw(self, name: str) -> bytes:
        section = self.by_name[name]
        return self.data[section.offset : section.offset + section.length]


def max_sem_id(bundle: Bundle) -> int:
    """`entries` が参照する `sem_id` の最大値（`sem_id < 0` は除外）。"""
    entries = bundle.by_name.get("entries")
    if entries is None:
        raise SystemExit(f"error: {bundle.source}: entries セクションがありません")
    if entries.elem_size != 16:
        # CompactEntry は surface_id:u32 / left:u16 / right:u16 / cost:i32 / sem:i32
        raise SystemExit(
            f"error: {bundle.source}: entries の要素サイズが想定外です "
            f"({entries.elem_size} != 16)"
        )
    raw = bundle.raw("entries")
    count = len(raw) // 16
    if count != bundle.params[P_N_ENTRIES]:
        raise SystemExit(
            f"error: {bundle.source}: entries の件数が params と一致しません"
        )
    best = -1
    # struct.iter_unpack でまとめて走査する（110 万件でも一瞬）
    for _sid, _lid, _rid, _cost, sem in struct.iter_unpack("<IHHii", raw):
        if sem > best:
            best = sem
    if best < 0:
        raise SystemExit(f"error: {bundle.source}: 意味 id を持つエントリがありません")
    return best


def plan(bundle: Bundle, needed: int) -> list[tuple[str, int]]:
    """切り詰めるセクションと、その新しいバイト長を返す。"""
    sem_dim = bundle.params[P_SEM_DIM]
    hr_res = bundle.params[P_HR_RES_DIM]
    widths = {
        "sem_int8_rows": (1, sem_dim),
        "sem_int8_scales": (4, 1),
        "sem_float_rows": (4, sem_dim),
        "hr_entry_q": (1, hr_res),
        "hr_entry_scales": (2, 1),
        "hr_entry_bias": (2, 1),
    }
    out: list[tuple[str, int]] = []
    for name, (elem, per_row) in widths.items():
        section = bundle.by_name.get(name)
        if section is None:
            # `sem_float_rows` は任意セクション（KEEP_FLOAT_ROWS=0 なら無い）
            continue
        if section.elem_size != elem:
            raise SystemExit(
                f"error: {bundle.source}: {name} の要素サイズが想定外です "
                f"({section.elem_size} != {elem})"
            )
        expected_rows = bundle.params[P_SEM_VOCAB if name.startswith("sem_") else P_HR_VOCAB]
        if section.length != expected_rows * per_row * elem:
            raise SystemExit(
                f"error: {bundle.source}: {name} の長さが params と一致しません "
                f"({section.length} != {expected_rows * per_row * elem})"
            )
        out.append((name, needed * per_row * elem))
    return out


def rebuild(bundle: Bundle, needed: int, trims: list[tuple[str, int]]) -> bytes:
    """セクションを詰め直した新しいバンドルを組み立てる。"""
    trim = dict(trims)
    n_sec = len(bundle.sections)
    dir_offset = HEADER_LEN
    data_start = (dir_offset + n_sec * DIR_ENTRY_LEN + ALIGN - 1) // ALIGN * ALIGN

    bodies: list[bytes] = []
    offsets: list[int] = []
    lengths: list[int] = []
    cursor = data_start
    for section in bundle.sections:
        raw = bundle.raw(section.name)
        length = trim.get(section.name)
        if length is not None:
            raw = raw[:length]
        lengths.append(len(raw))
        pad = (-len(raw)) % ALIGN
        offsets.append(cursor)
        bodies.append(raw + b"\0" * pad)
        cursor += len(raw) + pad

    params = list(bundle.params)
    params[P_SEM_VOCAB] = needed
    params[P_HR_VOCAB] = needed

    out = bytearray()
    out += MAGIC
    out += struct.pack("<HHQQII", bundle.version, bundle.flags, cursor, dir_offset, n_sec, bundle.reserved)
    for section, offset, length, body in zip(bundle.sections, offsets, lengths, bodies):
        name = section.name.encode("ascii")
        name = name[:NAME_LEN].ljust(NAME_LEN, b"\0")
        out += name
        out += struct.pack("<QQII", offset, length, section.elem_size, section.reserved)
    out += b"\0" * (data_start - len(out))
    for body in bodies:
        out += body
    new_params = struct.pack(f"<{PARAM_COUNT}Q", *params)
    params_offset = offsets[[s.name for s in bundle.sections].index("params")]
    out[params_offset : params_offset + len(new_params)] = new_params
    if len(out) != cursor:
        raise SystemExit("error: 組み立てた長さが合いません")
    return bytes(out)


def verify(before: Bundle, after: Bundle, needed: int) -> None:
    """切り詰め以外はバイト一致であることを確かめる。"""
    if [s.name for s in before.sections] != [s.name for s in after.sections]:
        raise SystemExit("error: セクションの並びが変わりました")
    trims = dict(plan(before, needed))
    for old, new in zip(before.sections, after.sections):
        if old.name in trims:
            if new.length != trims[old.name]:
                raise SystemExit(f"error: {old.name} の長さが想定と違います")
            if after.raw(old.name) != before.raw(old.name)[: new.length]:
                raise SystemExit(f"error: {old.name} の内容が変わりました")
        elif old.name == "params":
            # `params` は SEM_VOCAB / HR_VOCAB だけが変わる（下で個別に検算する）
            if old.length != new.length:
                raise SystemExit("error: params の長さが変わりました")
        else:
            if old.length != new.length or after.raw(old.name) != before.raw(old.name):
                raise SystemExit(f"error: {old.name} が書き換わっています")
    for index, (old, new) in enumerate(zip(before.params, after.params)):
        if old != new and index not in MUTABLE_PARAMS:
            raise SystemExit(f"error: params[{index}] が書き換わっています")
    if after.params[P_SEM_VOCAB] != needed or after.params[P_HR_VOCAB] != needed:
        raise SystemExit("error: SEM_VOCAB / HR_VOCAB が更新されていません")
    if max_sem_id(after) >= needed:
        raise SystemExit("error: 切り詰め後のバンドルに範囲外の sem_id が残っています")
    # 参照側が引く行がすべて残っていること（切り詰めは末尾だけ）
    for name in trims:
        if after.by_name[name].length != trims[name]:
            raise SystemExit(f"error: {name} が切り詰められていません")


def use_utf8_stdio() -> None:
    """日本語のログを Windows（cp1252）でも落とさずに出す。

    `fetch_assets.py` から子プロセスとして呼ばれると stdout がパイプになり、
    Windows ではロケール既定のコードページ（cp1252）で `print` が
    `UnicodeEncodeError` になる。CI の Windows ジョブで実際に落ちたため、
    起動直後に標準出力・標準エラーを UTF-8 に付け替える。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def human(n: int) -> str:
    return f"{n / 1024 / 1024:.2f} MiB"


def main(argv: list[str]) -> int:
    use_utf8_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", help="nayuta_v2_*.nv2b")
    parser.add_argument("--dry-run", action="store_true", help="書き換えずに結果だけ表示")
    parser.add_argument("--check", action="store_true", help="整合性の検証だけ行う")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    with open(args.bundle, "rb") as handle:
        data = handle.read()
    bundle = Bundle(data, args.bundle)
    needed = max_sem_id(bundle) + 1
    current = bundle.params[P_SEM_VOCAB]
    hr_current = bundle.params[P_HR_VOCAB]
    if needed > current or needed > hr_current:
        raise SystemExit(
            f"error: sem_id の最大値がバンドルの語彙を超えています "
            f"(needed={needed} > SEM_VOCAB={current})"
        )

    if current == needed and hr_current == needed:
        if not args.quiet:
            print(f"==> {args.bundle}: 切り詰め済み（SEM_VOCAB={needed}）")
        return 0

    trims = plan(bundle, needed)

    if args.check:
        # 既に切り詰め済みのバンドルを、切り詰め前の語彙数に戻した前提で検算できないため
        # ここでは参照可能な行だけを確認する。
        print(f"ok: {args.bundle} SEM_VOCAB={current} max_sem_id={needed - 1}")
        return 0

    trimmed_bytes = sum(bundle.by_name[name].length - length for name, length in trims)
    if not args.quiet:
        print(
            f"==> {args.bundle}: SEM_VOCAB/HR_VOCAB {current} -> {needed} "
            f"({human(len(data))} -> {human(len(data) - trimmed_bytes)})"
        )

    new_data = rebuild(bundle, needed, trims)
    after = Bundle(new_data, args.bundle + " (new)")
    verify(bundle, after, needed)

    if args.dry_run:
        if not args.quiet:
            print("    --dry-run のため書き換えていません")
        return 0

    tmp = args.bundle + ".slim.tmp"
    with open(tmp, "wb") as handle:
        handle.write(new_data)
    os.replace(tmp, args.bundle)
    if not args.quiet:
        print(f"    書き換え完了: {human(len(new_data))}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
