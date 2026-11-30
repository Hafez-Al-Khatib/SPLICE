#!/usr/bin/env python3
"""Generate a self-contained SPIR-V 1.0 OpenCL compute kernel for Level Zero USM zero-copy testing.

Emits ``benchmarks/l0_verify_spirv.hpp`` defining ``kVerifySpirv[]`` for ``verify_pattern_l0``
(exact 64-bit splitmix64 verification over 2 MiB USM blocks with atomic mismatch counting).
Zero external compiler dependencies are required; ``l0_verify_kernel.cl`` contains the equivalent
OpenCL C source for human inspection.
"""
from __future__ import annotations

import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent


def enc_str(s: str) -> list[int]:
    b = s.encode("utf-8") + b"\x00"
    while len(b) % 4:
        b += b"\x00"
    return list(struct.unpack(f"<{len(b) // 4}I", b))


def op(opcode: int, *words: int) -> list[int]:
    wc = 1 + len(words)
    return [(wc << 16) | opcode, *words]


def build_spirv() -> list[int]:
    nxt = 1

    def nid() -> int:
        nonlocal nxt
        v = nxt
        nxt += 1
        return v

    # IDs
    gl_gid = nid()
    fn = nid()
    p_buf, p_offs, p_bad, p_words, p_seed, p_tpb = nid(), nid(), nid(), nid(), nid(), nid()
    t_void, t_bool, t_u32, t_u64, t_v3u64 = nid(), nid(), nid(), nid(), nid()
    t_ptr_in_v3u64, t_ptr_cw_u64, t_fn = nid(), nid(), nid()
    c0_32, c1_32 = nid(), nid()
    c0, c1, c3, c27, c30, c31, c_gamma, c_m1, c_m2 = (nid() for _ in range(9))
    b_entry, b_hdr, b_body, b_exit, b_atom, b_done = (nid() for _ in range(6))

    # SSA locals
    v_vec, v_gid, v_tpb, v_b, v_tid, v_wbase, v_offp, v_off, v_base = (nid() for _ in range(9))
    v_i, v_acc, v_inext, v_accnext, v_cond = (nid() for _ in range(5))
    v_idx, v_wptr, v_got, v_bi, v_x0, v_x1, v_s30, v_x2, v_x3, v_s27, v_x4, v_x5, v_s31, v_exp = (nid() for _ in range(14))
    v_neq, v_inc, v_nz, v_badp, v_prev = (nid() for _ in range(5))

    insts: list[int] = []
    # Capabilities & memory model
    for cap in (1, 5, 6, 11):  # Addresses, Linkage, Kernel, Int64
        insts += op(17, cap)
    insts += op(14, 2, 3)  # OpMemoryModel Physical64 OpenCL
    insts += op(15, 6, fn, *enc_str("verify_pattern_l0"), gl_gid)  # OpEntryPoint Kernel
    insts += op(5, fn, *enc_str("verify_pattern_l0"))  # OpName
    insts += op(71, gl_gid, 11, 28)  # OpDecorate BuiltIn GlobalInvocationId (28)
    insts += op(71, gl_gid, 22)      # OpDecorate Constant

    # Types & constants
    insts += op(19, t_void)
    insts += op(20, t_bool)
    insts += op(21, t_u32, 32, 0)
    insts += op(21, t_u64, 64, 0)
    insts += op(23, t_v3u64, t_u64, 3)
    insts += op(32, t_ptr_in_v3u64, 1, t_v3u64)   # Input
    insts += op(32, t_ptr_cw_u64, 5, t_u64)       # CrossWorkgroup (__global)
    insts += op(33, t_fn, t_void, t_ptr_cw_u64, t_ptr_cw_u64, t_ptr_cw_u64, t_u64, t_u64, t_u32)

    insts += op(43, t_u32, c0_32, 0)
    insts += op(43, t_u32, c1_32, 1)

    def const64(cid: int, val: int) -> None:
        insts.extend(op(43, t_u64, cid, val & 0xFFFFFFFF, (val >> 32) & 0xFFFFFFFF))

    for cid, val in (
        (c0, 0), (c1, 1), (c3, 3), (c27, 27), (c30, 30), (c31, 31),
        (c_gamma, 0x9E3779B97F4A7C15),
        (c_m1, 0xBF58476D1CE4E5B9),
        (c_m2, 0x94D049BB133111EB),
    ):
        const64(cid, val)

    insts += op(59, t_ptr_in_v3u64, gl_gid, 1)  # OpVariable Input

    # Function
    insts += op(54, t_void, fn, 0, t_fn)
    insts += op(55, t_ptr_cw_u64, p_buf)
    insts += op(55, t_ptr_cw_u64, p_offs)
    insts += op(55, t_ptr_cw_u64, p_bad)
    insts += op(55, t_u64, p_words)
    insts += op(55, t_u64, p_seed)
    insts += op(55, t_u32, p_tpb)

    # %entry
    insts += op(248, b_entry)
    insts += op(61, t_v3u64, v_vec, gl_gid)
    insts += op(81, t_u64, v_gid, v_vec, 0)         # OpCompositeExtract
    insts += op(113, t_u64, v_tpb, p_tpb)           # OpUConvert
    insts += op(134, t_u64, v_b, v_gid, v_tpb)      # OpUDiv
    insts += op(137, t_u64, v_tid, v_gid, v_tpb)    # OpUMod
    insts += op(132, t_u64, v_wbase, v_b, p_words)  # OpIMul
    insts += op(66, t_ptr_cw_u64, v_offp, p_offs, v_b)  # OpInBoundsPtrAccessChain
    insts += op(61, t_u64, v_off, v_offp)
    insts += op(194, t_u64, v_base, v_off, c3)      # OpShiftRightLogical
    insts += op(249, b_hdr)

    # %loop_hdr
    insts += op(248, b_hdr)
    insts += op(245, t_u64, v_i, v_tid, b_entry, v_inext, b_body)
    insts += op(245, t_u64, v_acc, c0, b_entry, v_accnext, b_body)
    insts += op(176, t_bool, v_cond, v_i, p_words)  # OpULessThan
    insts += op(250, v_cond, b_body, b_exit)

    # %loop_body
    insts += op(248, b_body)
    insts += op(128, t_u64, v_idx, v_wbase, v_i)    # OpIAdd
    insts += op(66, t_ptr_cw_u64, v_wptr, p_buf, v_idx)
    insts += op(61, t_u64, v_got, v_wptr)
    insts += op(128, t_u64, v_bi, v_base, v_i)
    insts += op(200, t_u64, v_x0, v_bi, p_seed)     # OpBitwiseXor
    insts += op(128, t_u64, v_x1, v_x0, c_gamma)
    insts += op(194, t_u64, v_s30, v_x1, c30)
    insts += op(200, t_u64, v_x2, v_x1, v_s30)
    insts += op(132, t_u64, v_x3, v_x2, c_m1)
    insts += op(194, t_u64, v_s27, v_x3, c27)
    insts += op(200, t_u64, v_x4, v_x3, v_s27)
    insts += op(132, t_u64, v_x5, v_x4, c_m2)
    insts += op(194, t_u64, v_s31, v_x5, c31)
    insts += op(200, t_u64, v_exp, v_x5, v_s31)
    insts += op(171, t_bool, v_neq, v_got, v_exp)   # OpINotEqual
    insts += op(169, t_u64, v_inc, v_neq, c1, c0)   # OpSelect
    insts += op(128, t_u64, v_accnext, v_acc, v_inc)
    insts += op(128, t_u64, v_inext, v_i, v_tpb)
    insts += op(249, b_hdr)

    # %loop_exit
    insts += op(248, b_exit)
    insts += op(171, t_bool, v_nz, v_acc, c0)
    insts += op(250, v_nz, b_atom, b_done)

    # %do_atomic
    insts += op(248, b_atom)
    insts += op(66, t_ptr_cw_u64, v_badp, p_bad, v_b)
    insts += op(234, t_u64, v_prev, v_badp, c1_32, c0_32, v_acc)  # OpAtomicIAdd
    insts += op(249, b_done)

    # %done
    insts += op(248, b_done)
    insts += op(253)  # OpReturn
    insts += op(56)   # OpFunctionEnd

    header = [0x07230203, 0x00010000, 0, nxt, 0]
    return header + insts


def main() -> None:
    words = build_spirv()
    lines = [
        "// Generated by benchmarks/gen_l0_verify_spirv.py - do not edit by hand.",
        "#pragma once",
        "#include <cstdint>",
        "",
        "namespace splice {",
        f"inline constexpr uint32_t kVerifySpirv[{len(words)}] = {{",
    ]
    for i in range(0, len(words), 8):
        chunk = ", ".join(f"0x{w:08x}u" for w in words[i : i + 8])
        lines.append(f"    {chunk},")
    lines += ["};", "}  // namespace splice", ""]
    out = HERE / "l0_verify_spirv.hpp"
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote {out} ({len(words)} words = {len(words) * 4} bytes)")


if __name__ == "__main__":
    main()
