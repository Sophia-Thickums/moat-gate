# moat_gate

A shader-level wavefront gate for the cards AMD's MOAT pipeline cannot validate.

AMD's [MOAT](https://github.com/AMD-Ecosystem/moat) pipeline validates CUDA→HIP
ports on MI200/300/350 (wave64) and RX 7000/9000 + MI450 (wave32). The gate
model itself is broader than the hardware it runs on: `config/arches.toml` maps
`wave64 = ["gfx8", "gfx9"]`, so gfx900 — Vega, the MI25, the WX 9100 — is a
wave64 platform on paper. But current ROCm releases ship no gfx900 kernels, so
a Vega card cannot *serve* as a wave64 validator for a HIP port at all: the
wave64 gate is, in practice, satisfied by CDNA hardware only.

This harness takes the other road: Vulkan compute, written in Rust, one static
binary. The same SPIR-V runs on gfx900 and RDNA4 unchanged, and what it gives
is shader-level wavefront evidence from cards that cannot run the HIP validator
— not a replacement for the wave64 gate, and not evidence that a HIP port
builds.

*Correction to the first version of this README (2026-12-12, recorded in
AMD-Ecosystem/moat#78): it said gfx900 "is in no gate". The gate model does
include gfx8/gfx9 as wave64 platforms; the real gap is that those cards cannot
run the HIP validator.*

The rule is AMD's own, taken from the top of their repo: **a compile is not
evidence.** Nothing here is reported as passing without a value compared against
an independently computed expected value — including one kernel that is *built to
fail*, so the gate proves it can fail.

## Build

Requires: Rust, `glslc` (shaderc), a Vulkan 1.3 driver.

```sh
for f in wave_probe saxpy shuffle neg32 neg32_fixed; do
  glslc --target-env=vulkan1.2 -o src/$f.spv src/shaders/$f.comp
done
cargo build --release
```

## Run

```sh
./target/release/moat_gate              # probe + saxpy at each card's default wave
./target/release/moat_gate --caps       # min/max subgroup size, accepting stages, default
./target/release/moat_gate --caps --json
./target/release/moat_gate --list       # AMD's wavefront references -> test, or why not
./target/release/moat_gate --all        # every test x every supported width x every card
./target/release/moat_gate --all --json
```

Exit codes: `0` the gate holds; `1` an unexpected result (including the negative
control passing at a width where it must fail, or a row missing from the matrix);
`2` the harness could not run.

**The gate cannot pass vacuously.** It requires at least `--min-devices N`
(default 2) enumerated devices, and that every width in `--require-widths`
actually ran somewhere in the matrix. When `--require-widths` is omitted the
required set is the **union of widths the cards themselves offer**, so a
machine with no wave32 card is not failed for lacking one — pin `32,64`
explicitly when both must be covered. A machine that lost a
card, or a driver that narrowed its reported range, fails instead of passing on a
smaller world.

**Coverage is pinned independently.** The expected row set — every device × every
width it can be asked for × four tests — is built from `--caps`, not from what
ran. Devices are keyed by index, not name, so two identical cards in one machine
are two devices and not a duplicated row. A device that drops out, a width that is skipped or a test that never
executes changes the presence count and the run exits 1. `MOAT_GATE_SKIP=<test>`
simulates exactly that so the check can be shown to fail.

## Prove it

```sh
./prove.sh
```

Nine injections, each must exit nonzero **and print the line that names the
check which caught it** — so a pass cannot be an unrelated error path wearing a
failure code. Last run: `PROVED: nine injections, each caught by the check that
owns it.`

## Every check, proved by injected fault (2026-12-12)

| injection | why it should fail | exit |
|---|---|---|
| *(none)* | everything matches | **0** |
| `MOAT_GATE_FAKE_SIZE=1` | the kernel's reported subgroup size is shifted, so a driver that ignored the requested width is caught | 1 |
| `MOAT_GATE_NEG=fixed` | the negative control stops failing where it must | 1 |
| `MOAT_GATE_SKIP=saxpy` | a row goes missing | 1 |
| `MOAT_GATE_DUP=probe` | an unexpected extra row appears | 1 |
| `MOAT_GATE_BAD=saxpy` | one SAXPY output is corrupted | 1 |
| `MOAT_GATE_BAD=shuffle` | one subgroup total is corrupted | 1 |
| `--require-widths 32,64,128` | a required width never runs | 1 |
| `--min-devices 9` | too few devices enumerate | 1 |

**Widths are proven, not assumed.** Every width is applied through
`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`, and the probe kernel
reports its own `gl_SubgroupSize`, which is compared against the requested width.
A driver that ignored the request would fail the probe row rather than quietly
pass.

## The tests

| test | what it proves | expected |
|---|---|---|
| `probe` | `gl_SubgroupSize`, `subgroupAdd(1)`, and ballot popcounts match the wave the card reports | PASS at every width |
| `saxpy` | 1M-element `a*x+y` matches the CPU within 1e-2 | PASS at every width |
| `shuffle` | a shuffle-xor reduction over `gl_SubgroupSize` (queried, never assumed) matches **each subgroup's own** CPU sum, not merely the grand total | PASS at every width |
| `softmax` | a real port: the warp-reduction core of ggml/llama.cpp `soft_max_f32` (MIT) in GLSL — row max, exp, row sum, divide, all reductions over `gl_SubgroupSize`, checked against a CPU reference | PASS at every width, max element error ≤6e-8 |
| `neg32` | a deliberately 32-lane-hardcoded ballot read — the fault MOAT found in real CUDA code | **FAIL above 32 lanes, PASS at 32** |

`neg32` failing is the gate working. `MOAT_GATE_NEG=fixed` swaps in a corrected
kernel (`neg32_fixed.spv`) and the whole run must then exit **1**, because the
control no longer fails where it must.

## Reading the matrix

One row per (device × width × test). `result` is what the kernel produced;
`expected` is what it must produce. A healthy run has every row matching —
which means four rows per device read `FAIL / FAIL` on `neg32` above 32 lanes.

## Measured on this box (2026-12-12)

| card | arch | default wave | min | max | required-size stages |
|---|---|---|---|---|---|
| Radeon RX 9070 XT | gfx1201 | 64 | 32 | 64 | compute, fragment |
| Vega Frontier Edition | gfx900 | 64 | 64 | 64 | none |
| Radeon Pro WX 9100 | gfx900 | 64 | 64 | 64 | none |

A second machine (two identical Tahiti cards, a Vega 10, llvmpipe):

| card | arch | default | min | max | control |
|---|---|---|---|---|---|
| R9 200 / HD 7900 (×2) | gfx600-era | 64 | 64 | 64 | no |
| RX Vega | gfx900 | 64 | 64 | 64 | no |
| llvmpipe | CPU | 8 | 8 | 8 | yes |

`GATE: PASS`, 16/16 rows, exit 0 — all three real cards wave64-only, the control
failing at 64 on each, the CPU rasteriser running 8-wide and passing at 8.

Two findings worth keeping:

1. **RADV's compute default is 64 lanes on RDNA4, not 32.** The 9070 XT runs a
   compute dispatch 64 wide unless asked for 32. A port that assumes RX 9000
   means wave32 will be right on paper and wrong on this machine.
2. **The 9070 XT can prove both behaviours; the gfx900 cards cannot.** Asking
   for 32 on Vega is refused (min = max = 64), so a port that must span both
   generations has to treat 64 as the floor, not the exception.

## Layout

```
src/main.rs            the harness: caps, tests, matrix, exit codes
src/shaders/*.comp     GLSL compute shaders (the kernels under test)
src/*.spv              compiled SPIR-V, embedded with include_bytes!
```

## The first real port (`softmax`)

Source: the warp-reduction core of `ggml/src/ggml-cuda/softmax.cu` in
llama.cpp (MIT). **Scoped out, stated in the shader header:** mask, ALiBi slope,
sinks, multiple rows per block, half inputs. **Scoped in:** one row per
workgroup, `ncols == 256 ==` workgroup size, row max → exp → row sum → divide.

The CUDA original reduces across 32-lane warps with `block_reduce`. The port
walks `gl_SubgroupSize` at runtime with `subgroupShuffleXor`, then combines
subgroup partials through shared memory sized to the workgroup (256 slots —
Vulkan permits `minSubgroupSize` down to 1, so anything smaller is an
out-of-bounds write on a legal device).

Two claims were checked against the specification rather than accepted:

- a reviewer (a local model) argued the XOR loop breaks on non-power-of-two
  subgroup sizes. Vulkan requires `subgroupSize`, `minSubgroupSize` and
  `maxSubgroupSize` to be powers of two, so the objection does not hold — but
  the gate now checks the reported size is a power of two and fails loudly if a
  driver ever violates it, rather than computing quietly on a bad assumption.
- the same review flagged the `tid < ncols` guard as leaving lanes out of the
  reduction. With `ncols == 256 == local_size_x` every lane participates; lanes
  beyond `ncols` contribute -FLT_MAX to the max and 0 to the sum, which is what
  makes the scoped case correct.

Test: 64 rows × 256 columns, with the spread varied per row (20 … 279) and row
bases across −100 … 99, chosen so that an implementation which deletes the
row-max step overflows to non-finite. The harness proves that sensitivity rather
than asserting it: it also computes the reference **without** the max step and
fails the row if that lands within tolerance — "the test cannot distinguish a
correct port from a broken one" is itself a failure. Rust CPU reference;
tolerance 1e-5 on elements and row sums.

This test was wrong in its first version and Silo caught it: every row had the
same spread (24.0) and only 832 distinct values, so a max-less implementation
would still have produced a sensible softmax and passed. Fixed by her
objection.

| machine | cards | max element error | worst row-sum error |
|---|---|---|---|
| A | 9070 XT at forced 32 and 64, Vega FE, WX 9100, llvmpipe | 5.2e-8 – 6.0e-8 | 7.2e-7 |
| B | two Tahiti, RX Vega, llvmpipe | 4.5e-8 – 5.2e-8 | 7.2e-7 |

An independent double-precision Python oracle on machine B agrees with the GPU
output to **9.0e-9**. Reviewed by Opus 5.5: verdict SOUND, with the shared-array
defect above found and fixed before this text was written.

## Where this fits MOAT's own model

MOAT does not enumerate hardware: a platform is `<os>-<gfx>` derived from what the
host reports, and `config/arches.toml` maps families to widths —
`wave64 = ["gfx8","gfx9"]`, `wave32 = ["gfx10","gfx11","gfx12"]`. A gfx900 card is
therefore nominally a wave64 platform already. **It cannot serve as one**, because
current ROCm ships no gfx900 kernels, so the card cannot run the HIP build the gate
requires; in practice the wave64 gate is satisfied by CDNA hardware only, and every
gfx8/gfx9 consumer and workstation card — plus gfx6/7 parts like Tahiti — contributes
no validated evidence.

This harness is shader-level evidence from exactly those cards. It is not a
substitute for the wave64 gate and not proof that a HIP port builds; it is proof of
what the wavefront actually does, measured per card and per width, on hardware that
cannot run the HIP validator.

## What this does not cover

The `--list` output names every reference file in AMD's `moat-cuda-to-rocm`
skill and either maps it to a test or says plainly why it cannot be expressed in
Vulkan (HIP API surface, build systems, rocBLAS substitutions). Those remain
HIP-side work; this harness covers the shader-level behaviour where AMD's own
gates and the actual hardware disagree.
