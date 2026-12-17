# Hardware run: NariQ trellis ops on an RDNA3 GPU (7900 XTX)

Nothing here has been run on AMD hardware yet. Software-Vulkan (llvmpipe) results only.
Run these on the real box and keep the full output.

1. Run `vulkaninfo --summary` and note the GPU name and driver. The GPU name must identify your Radeon RX 7900 XTX.
2. Build the test once (Linux x86-64; 16 GB RAM recommended). Keep the same build directory for the run:

       git clone -b rdna3-vulkan https://github.com/azg-dev/nari-llama.cpp && cd nari-llama.cpp
       BUILD_TARGET=test-trellis BUILD_JOBS=2 bash nariq/rdna3/setup-toolchain.sh

3. Run the isolated shader checks (requires Python `numpy` and `vulkan`). The device name filter rejects software Vulkan and other GPUs if their names do not contain `7900`:

       sdk="${VULKAN_SDK_ROOT:-$HOME/.local/vulkansdk}/${VULKAN_SDK_VERSION:-1.4.363.1}/x86_64"
       NARIQ_TEST_LIBRARY="${BUILD_DIR:-build-vk}/bin/libggml-base.so" NARIQ_VULKAN_DEVICE=7900 GLSLANG_VALIDATOR="$sdk/bin/glslangValidator" SPIRV_VAL="$sdk/bin/spirv-val" bash nariq/rdna3/check.sh

4. Run the integrated correctness test. With multiple GPUs, set `GGML_VK_VISIBLE_DEVICES` to the 7900 XTX's zero-based Vulkan enumeration index from step 1, then run `Vulkan0` on the filtered device list:

       "${BUILD_DIR:-build-vk}/bin/test-trellis" Vulkan0
       # expect: TRL1-6: CPU embeddings/bands and backend products/transforms/permutations/batches passed

   Check the test log's device line: `Vulkan0` must identify the 7900 XTX. If the subgroup kernel fails, this second command isolates the workgroup-memory fallback:

       GGML_VK_DISABLE_TRELLIS_SUBGROUP=1 "${BUILD_DIR:-build-vk}/bin/test-trellis" Vulkan0

5. Report back: `vulkaninfo --summary`, `build-rdna3-shaders/results.json`, and the full test output (including the device line), or the first failure. No model download is needed for these steps.

Model perplexity/KL runs come after both isolated and integrated checks pass on the physical GPU. Qwen3.8-27B-NariQ needs VRAM for weights plus context; fit is not yet established.
