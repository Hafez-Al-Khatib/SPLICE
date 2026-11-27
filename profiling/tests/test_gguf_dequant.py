"""Known-answer tests for the GGUF block dequantizers (layouts from llama.cpp ggml-quants.c).

End-to-end, profiling/gguf_moe.py reproduces Ollama's Gemma-4 log-probs to 0.01 nats; these tests pin
the bit layouts so refactors cannot silently break them.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gguf_moe as gm  # noqa: E402


def f16(x):
    return np.array([x], np.float16).view(np.uint8)


class DequantTests(unittest.TestCase):
    def test_q8_0(self):
        q = np.arange(-16, 16, dtype=np.int8)
        blk = np.concatenate([f16(0.5), q.view(np.uint8)])
        np.testing.assert_allclose(gm.deq_q8_0(blk, 32), 0.5 * q.astype(np.float32))

    def test_q5_0(self):
        vals = np.arange(32) % 32                       # 5-bit values 0..31
        qs = (vals[:16] & 0xF) | ((vals[16:] & 0xF) << 4)
        qh = 0
        for j in range(16):
            qh |= ((int(vals[j]) >> 4) & 1) << j
            qh |= ((int(vals[j + 16]) >> 4) & 1) << (j + 16)
        blk = np.concatenate([f16(2.0), np.array([qh], np.uint32).view(np.uint8), qs.astype(np.uint8)])
        np.testing.assert_allclose(gm.deq_q5_0(blk, 32), 2.0 * (vals - 16))

    def test_q4_k(self):
        sc = [1, 2, 3, 4, 5, 6, 7, 8]
        scales = np.array([1, 2, 3, 4, 2, 2, 2, 2, 5 | 32, 6 | 32, 7 | 32, 8 | 32], np.uint8)  # all mins = 2
        qs = np.full(128, 0x53, np.uint8)               # low nibble 3 (even sub-blocks), high 5 (odd)
        blk = np.concatenate([f16(1.0), f16(0.5), scales, qs])
        y = gm.deq_q4_k(blk, 256)
        want = np.concatenate([np.full(32, sc[j] * (3 if j % 2 == 0 else 5) - 0.5 * 2) for j in range(8)])
        np.testing.assert_allclose(y, want)

    def test_q6_k(self):
        ql = np.full(128, 0x21, np.uint8)               # low nibble 1, high nibble 2
        qh = np.full(64, 0b11100100, np.uint8)          # 2-bit fields 0,1,2,3
        scales = np.ones(16, np.int8).view(np.uint8)
        blk = np.concatenate([ql, qh, scales, f16(1.0)])
        half = np.concatenate([np.full(32, -31), np.full(32, -15), np.full(32, 2), np.full(32, 18)])
        np.testing.assert_allclose(gm.deq_q6_k(blk, 256), np.concatenate([half, half]))

    def test_bf16_and_f16(self):
        x = np.array([1.5, -2.25, 0.0, 3.0], np.float32)
        np.testing.assert_allclose(gm.deq_f16(x.astype(np.float16).view(np.uint8), 4), x)
        bf = (x.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8)
        np.testing.assert_allclose(gm.deq_bf16(bf, 4), x)


if __name__ == "__main__":
    unittest.main()
