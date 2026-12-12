#!/usr/bin/env python3
"""oracle.py — an independent CPU softmax, in Python, to check a GPU result.

Reads softmax_in.f32 and softmax_out.f32 (float32 little-endian, 64 rows x 256
columns), computes the reference softmax in plain Python, and compares.

This is deliberately a second implementation in a different language from the
Rust reference inside moat_gate: if both were written by the same hand in the
same shape, agreement would prove less.
"""
import struct, sys

ROWS, COLS = 64, 256

def load(path):
    with open(path, "rb") as f:
        raw = f.read()
    n = len(raw) // 4
    return list(struct.unpack("<%df" % n, raw))

def main(inp, outp):
    x = load(inp)
    y = load(outp)
    if len(x) != ROWS * COLS or len(y) != ROWS * COLS:
        print(f"FAIL size: in={len(x)} out={len(y)}")
        return 1
    worst_elem = 0.0
    worst_elem_at = None
    worst_sum = 0.0
    for r in range(ROWS):
        base = r * COLS
        row = x[base:base + COLS]
        m = max(row)
        e = [pow(2.718281828459045, v - m) for v in row]
        s = sum(e)
        if s <= 0.0:
            print(f"FAIL row {r}: sum {s}")
            return 1
        for c in range(COLS):
            want = e[c] / s
            got = y[base + c]
            d = abs(got - want)
            if d > worst_elem:
                worst_elem, worst_elem_at = d, (r, c)
        row_sum = sum(y[base:base + COLS])
        worst_sum = max(worst_sum, abs(row_sum - 1.0))
    print(f"rows {ROWS} cols {COLS}")
    print(f"max element error {worst_elem:.3e} at row/col {worst_elem_at}")
    print(f"worst row-sum error {worst_sum:.3e}")
    ok = worst_elem <= 1e-5 and worst_sum <= 1e-5
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
