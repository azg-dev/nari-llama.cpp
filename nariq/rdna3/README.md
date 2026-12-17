# NariQ on RDNA3: active port

Status on 2026-12-12: the Vulkan trellis linear path passes deterministic
operator tests on llvmpipe, a software Vulkan driver. The RX 7900 XTX has not
been tested. See [RUNME.md](RUNME.md) for the hardware check.
Branch: `rdna3-vulkan`, based on Nari commit `8e0e016e0cd13f153380bde2bec01add08eae85e`.


## Toolchain (2026-11-28)

The ggml-vulkan backend of this fork builds on a stock Ubuntu 22.04 userland
with a local LunarG Vulkan SDK (no root):

    bash nariq/rdna3/setup-toolchain.sh

Verified on 2026-11-28 with SDK 1.4.363.1 (glslc v2026.4): configure detects
Vulkan + all shader extensions (coopmat/coopmat2, integer dot product,
bfloat16, e2m1/e4m3), all shaders compile, and `libggml-vulkan.so` links.

Low-RAM hosts (<4GB): gcc OOMs on the generated `mul_mm.comp.cpp` (~79MB of
SPIR-V arrays) at any -O. Run `python3 nariq/rdna3/lowmem-build.py` (splits
oversized generated TUs and partial-links them), then re-run the cmake build.
The committed build config uses -O1; tune flags on the real 7900 XTX box.

Backend smoke test (no model needed):

    gcc -O1 -o /tmp/vk_smoke nariq/rdna3/tests/vk_smoke.c \
        -I ggml/include -L build-vk/bin -lggml-vulkan -lggml-base \
        -Wl,-rpath,$PWD/build-vk/bin
    /tmp/vk_smoke    # prints device + capabilities, ends with VK_SMOKE_OK

Verified on lavapipe 2026-11-28 (needs GGML_VK_VISIBLE_DEVICES=0 there;
ggml skips CPU-type devices by default). On the 7900 XTX host run it without
that override if the 7900 XTX is the only GPU, or select the intended device
as described in [RUNME.md](RUNME.md).

The 44 isolated cases in `nariq/rdna3/tests/` test the shader math. The integrated
`test-trellis` additionally exercises the ggml Vulkan backend. Neither software
test establishes RDNA3 compatibility or speed.

## Backend decision

Vulkan first, in a dedicated Nari fork rather than Avalon. This preserves the
existing loader, tensor IDs, metadata validation, CPU reference and regression
suite without a second merge across different llama.cpp bases.

Nari's CUDA GEMV/GEMM use inline PTX `mma.sync.m16n8k16`, NVIDIA atomics and
warp-specific layouts. HIP is not a mechanical source translation. Its Metal
implementation separates input gather/scaling, Hadamard transforms, compressed
product and output transforms/gather. That decomposition can be expressed in
portable Vulkan compute. The first shaders use 32-bit arithmetic, packed half
scale loads and no fixed subgroup size. RDNA3 wave32/wave64 and WMMA tuning come
only after numerical parity. HIP remains a fallback if Vulkan dispatch overhead
or integration limits are material on hardware, not a promised second backend.

## What is verified

- CPU Release build: `test-trellis`, `test-trellis-metadata`, and
  `test-trellis-model` compile successfully with GCC/CMake on Linux x86-64.
- Two registered CPU trellis CTests pass. They include TRL1-6, transforms,
  permutations, embedding bands, batches and CPU scheduler behavior.
- Python suite: 25 tests, 23 pass, 2 skipped because torch/transformers are absent.
  Native dense decoder fixture enabled via `NARIQ_TEST_LIBRARY`.
- New isolated Vulkan decode/product shader compiles with glslang 11.8, passes
  `spirv-val` for Vulkan 1.1 and **runs on Mesa lavapipe software Vulkan**.
  18 cases cover TRL1-6, random/zero/all-one circular code streams, unrotated
  products, three tokens and an odd packed-half scale count. Decoder output is
  exact against an independent bit-string oracle; FP32 products pass
  `rtol=3e-5, atol=2e-4` against FP64 accumulation. Recorded results are in
  `tests/lavapipe-baseline.json`.

### Second checkpoint, Nov 24

Added portable input/output gather-scale and normalized Hadamard shader
prototypes. Software Vulkan checks now also cover identity, block Sylvester,
whole-slice Paley factors 12/20/68, forward/inverse, fused output parts,
multiple shards and non-workgroup-aligned gather tails: 20 additional cases.
Six composed pipelines (TRL1-6) run input gather/pre-scale, forward transform,
compressed product, inverse output transform and output scale/gather. They
match the native CPU dense decoder plus FP64 matmul at `rtol=2e-4, atol=2e-4`.
The composed cases include distinct 192/320 dimensions, non-power-of-two
transforms, output parts and input/output permutations.

These are simple direct-sum transforms for a correctness baseline, not tuned
butterfly implementations. They have quadratic work and must not be mistaken
for production-ready kernels. These prototype shaders are separate from the
integrated backend. The independent transform oracle is a dense FP64
Kronecker matrix; the composed oracle is the existing native CPU
`ggml_trellis_dequantize`.

The one-command check always runs isolated primitives. To enable the extra
native composed check, set `NARIQ_TEST_LIBRARY` to your built
`libggml-base.so` (or matching platform library). A missing native library is
reported as a skipped composed check, not a native parity pass. The checked-in
software baseline includes all 44 cases (18 decode/product, 20 side/gather,
6 composed), with native comparison enabled.

### Integrated Vulkan operator tests, Dec 12

The Vulkan backend implements coded linear operations; coded embeddings stay
on CPU. `test-trellis` passes on CPU and llvmpipe Vulkan for TRL1-6, including
transforms, permutations and batches. The Vulkan run passes both with the
8-lane subgroup reduction and with `GGML_VK_DISABLE_TRELLIS_SUBGROUP=1`.
The subgroup path requires full compute subgroups and shuffle support; the
fallback shader has no subgroup instructions.

### Dec 17 delivery check

The lane-order fix was reconstructed from the recorded edits against
`e32b0cd2ce725779e8fa079edc94e45d1d9b547c` and rechecked. The optimized dispatch
uses the reported default subgroup size with full compute subgroups, rather
than requesting an explicit size override. The two product shader variants for
each of TRL1-6 compiled and passed SPIR-V validation. On llvmpipe (subgroup size
8), 60 standalone dispatches across both paths agreed within tolerance with an
independent CPU oracle (30 paired inputs; worst absolute difference `1.12e-5`).
The tests include partial output bands, odd K chunk counts and token-batch tails.
These checks are on the integrated product shader binaries in isolation, not a
fresh full ggml/Vulkan build or a physical 7900 XTX run.

## What is NOT verified or implemented

- No AMD GPU, NVIDIA GPU or real RDNA3 driver run. Software Vulkan is not a GPU
  benchmark and establishes neither RDNA3 compatibility nor useful speed.
- No model weights downloaded or evaluated yet. No full-model KL, perplexity,
  generation quality or speed result. CPU synthetic checks do not establish
  correctness against the released model.
- Prototype product is deliberately scalar and slow; no performance claim.

## RX 7900 XTX test box

Ash confirmed the target is a 7900 XTX on Nov 24. OS and driver are not yet
confirmed. Current quick-start below targets Linux; do not assume a Windows
shell has the same dependencies or commands. No full-model memory fit is claimed.

## One-command isolated test on the RDNA3 box

Install Vulkan drivers/loader, `glslangValidator`, `spirv-val`, Python 3, and the
Python packages `numpy` and `vulkan` in your own environment. On Ubuntu the
shader tools are provided by `glslang-tools` and `spirv-tools`.

```sh
NARIQ_VULKAN_DEVICE="7900" bash nariq/rdna3/check.sh
```

Return `build-rdna3-shaders/results.json` and the card, OS and driver versions.
The example requires a device name containing 7900 and fails if none matches.
Without `NARIQ_VULKAN_DEVICE`, the runner chooses the first visible device. Set
`VK_ICD_FILENAMES` to the desired AMD driver when multiple ICDs are present.
The JSON captures OS, device, vendor/device IDs, raw Vulkan API/driver versions
and ICD override. Also include `vulkaninfo --summary` output if available, since
vendor driver version encodings differ. Check the device name before interpreting a pass. No weights, network,
root access, server exposure or paid service is needed by this script.

## Four-week plan, target 2026-12-24

1. Nov 24-30: map all operations, CPU/reference fixtures, portable shader
   primitives, establish model fixture and box details.
2. Dec 1-7: Vulkan transforms and compressed products; integrate ggml backend,
   scheduler and support guards. Keep embeddings on CPU initially, as Nari does.
3. Dec 8-14: real RDNA3 operator tests and teacher-forced full-vocabulary KL
   versus CPU for each released bit budget; deterministic prompt/token fixtures,
   batch/tail coverage and perplexity checks. No speed work before parity.
4. Dec 15-24: measure prefill/decode and memory on actual hardware, then tune
   LDS, workgroups and optional matrix instructions. Re-run parity after tuning.

Dates are targets, not evidence of tests. GPU stages require a test box and
returned logs. The existing `test-trellis-model` plus `nariq/compare_logits.py`
provide bounded teacher-forced captures and full-distribution comparison; use
max KL <= 1e-3 and top-1 agreement 1.0 as the initial gate, not a claim that this
threshold has been met. Full-model CPU evaluation can be slow and is separate
from the isolated one-command shader test.

## License and attribution

Preserve the repository MIT license, `nariq/NOTICE`, exllamav3 notice and vendored
libtrellis Apache-2.0 license. The new GLSL prototype follows the documented
NariQ/exllamav3 packing; it does not copy CUDA implementation code. No upstream
PR, issue, release or community post is part of this branch.
