# LiteRT → C# (.NET 11) port — plan & backlog

Conventions and layout: see [`CLAUDE.md`](CLAUDE.md). Check items off in the
same commit that lands them; add newly discovered work where it belongs.

Legend: `[x]` done · `[~]` in progress / partial · `[ ]` todo

## Open items (summary, audited 2026-12-27)

Every open `[ ]` item, plus the SDOT tile this audit moved to `[~]`, grouped by what
it needs; the full entries (history, measurements) stay where they are. The older `[~]` entries are phase progress
markers and were not part of this audit. Sizes are rough: S = hours, M = a day or two, L = a week or more.

(a) Needs GPU hardware (CPU timings say nothing about GPU speed) — Phase 5:
- GPU fp16 on real GPUs: the F16 / F32_F16 precisions are ported and validated on Intel's OpenCL CPU runtime
  (2026-12-27, see Phase 5); driver-specific numerics (native math, FMA contraction, denormals, round-to-zero
  devices) and the vendor-specific kernel variants (Adreno native functions, AMD fma) need the hardware.
- GPU performance pass (ConvBuffer1x1, Winograd, ConvPowerVR block sizes, work-group tuning, Texture2D).
- Benchmarks against upstream's GPU delegate on the same device.

(b) Needs real ARM hardware ("ARM64 under emulation"):
- Speed of every Arm64 path (qemu only checks correctness), including a future SDOT tile.
- Real-hardware FPCR / FZ and NaN behaviour beyond qemu, XNNPACK's core-dependent choices (cortex-a55 / a75 asm
  kernels, i8mm, SVE / SME, KleidiAI); recordings so far use Neoverse-N1 features only.

(c) Can be done here:
- Performance leads (each M, measured on this VM's noise, see the entries; the 2026-12-27 23-model table under
  "Performance status" has every model at or below 1.01x XNNPACK by median at T=1 and T=4): mobilenet_v2_int8 at T=4
  (0.98x median there; earlier runs 1.09x; the late 1x1 convolutions scale poorly from T=2 to T=4); FORCE_FP16
  MobileNetV2 at T=1 (1.04x median after the shadow pool); AMX int8 GEMM on small N / low K
  (~1.5x XNNPACK on those layers); int8 depthwise row build store-bound; static splits on unequal vCPUs (~10% at
  T=4); float GEMM at N = 4096 (row-stride aliasing), K blocking for deep products, the 1024-wide dynamic-range
  FULLY_CONNECTED at T=4; in-model depthwise on mobilenet_v2's large layers (~1.02-1.06x) and grouped qd8 conv with
  several channels per group (one GEMM per group); blockwise int4 FULLY_CONNECTED on the AVX2 tier (`PanelC8Avx2`,
  not row-tiled).
- Arm64 SDOT (`Dp`) tile for GemmInt8 (M; correctness under qemu, speed needs (b)).
- rdsum2: squared reductions over non-innermost axes, other mu broadcasts (S-M).
- XNNPACK FTZ / DAZ coverage of the f16 ops (XnnHalfUnary, HalfOps) (M).
- The "Open from 2026-12-26 c" checks: ConvQd8's threaded min / max with NaN inputs, qc2w clamp order, f16 ops
  against XNNPACK's per-op f16 kernels / fp32 fallback (S-M each).
- XNNPACK's FORCE_FP16 flag, the rest (2026-12-27 the default mode reproduces it for every delegated builtin op,
  the odml composites, MediaPipe's deconvolution, float32 variables and the dynamically quantized FULLY_CONNECTED /
  CONV_2D, x86 and Arm64, see the entry under Phase 4): still refused with ErrorUnsupported is an odml composite
  reading an fp32 fallback's output (only some of its nodes would be rewritten) (M). The f16 rminmax of the dynamically
  quantized CONV_2D's convert with NaN inputs is reproduced since 2026-12-27 (see the Phase 4 entry). Arm64 (2026-12-27) checked under qemu only:
  real-hardware FZ16 / NaN behaviour and the other uarchs' kernel choices (Cortex-A55 / A75 / Exynos GEMMs) are open,
  see (b). The default mode's FLOAT16 ops on Arm64 (HalfOps, XnnHalfUnary: x86-form emulations, not the neonfp16arith
  kernels) (M).
  Upstream itself fails on a BATCH_MATMUL with a constant right-hand side, the lowered
  odml.scaled_dot_product_attention (composite or custom op: xnn_define_binary of the f16 query and the fp32 scale),
  MediaPipe's MaxPoolingWithArgmax2D / MaxUnpooling2D (fp32-only nodes) and a dynamically quantized TRANSPOSE_CONV /
  BATCH_MATMUL (int8 weights: no qd8 operator with an f16 output); the port reports those as such.
  Speed: MobileNetV2 T=1 1.04x the wheel by median (2026-12-27, after pooling the f16 shadows), T=4 0.95x (S-M).
- XNNPACK flags the port refuses (S-M each): QS8 / QU8 cleared for models with (u)int8 tensors (needs a per-flag
  split of the default mode's ExactRequantization switch), SLOW_CONSISTENT_ARITHMETIC, DISABLE_SUBGRAPH_RESHAPING,
  DISABLE_DYNAMICALLY_QUANTIZED_OPS.
- LiteRT-LM engine vs the interpreter's AUTO path (YNNPACK registered too): compare text scores (S-M).

(d) Out of scope / optional / not ours to do:
- NPU / vendor dispatch API; the Tensor API (`tensor/`) graph-building port.
- Faster SSE-tier int8 (compatibility fallback only).
- A mode reproducing upstream's aarch64 builtin-kernel build (exact mode targets the x86 build, as CLAUDE.md
  defines it).
- NaN-payload-only differences: ELU on the SSE tier (depends on XNNPACK's thread tiling), the AVX tier's GEMM with
  two or more NaNs per chain (JIT register allocation), SUM / MEAN with two or more NaN inputs.
- FTZ / DAZ on Windows / macOS (`XnnFpu` maps code on Linux x64 / arm64 only; untestable here).
- Watch item: the one-off ".NET TP Worker overflowed sigaltstack" on the AVX tier (2026-12-23; no recurrence
  recorded here since).
- The qemu how-to for CLAUDE.md (the maintainer edits CLAUDE.md) and the Azure DevOps pipeline (the maintainer sets
  it up).

---

## Phase 0 — Foundations

- [x] Write `CLAUDE.md` and this plan
- [x] Install .NET 11 SDK; create `dotnet/` solution, `Directory.Build.props`
- [x] Reference toolchain: Python venv with `tensorflow-cpu` + `ai-edge-litert`
      (upstream runtime) for golden data
- [x] `tools/gen_schema.py`: generate a zero-copy C# reader for every table /
      enum / union in `schema.fbs`
- [x] Golden-data pipeline: `tools/golden/make_golden.py` builds models with TF,
      runs them through upstream LiteRT, writes `.tflite` + `.npz`
- [x] `.npz`/`.npy` reader in tests; golden test runner (xUnit theory over cases)
- [x] CI-style script `dotnet/build.sh` (install SDK if missing, build, test)
- [x] `tools/LiteRT.BenchmarkModel`: port of `benchmark_model` (latency, arena size,
      managed allocations per invoke, per-op-type profile; `--signature=KEY` times one signature, e.g. an LLM's decode)
- [x] BenchmarkDotNet micro-benchmarks (`tools/LiteRT.Benchmarks`): float GEMM (incl. the narrow-N kernel), int8 GEMM,
      exact int16 x int8 dot, and single-thread Invoke of golden models; runs in process (BenchmarkDotNet 0.15 does not
      recognize .NET 11 for out-of-process jobs). Sapphire Rapids, 1 thread: float GEMM 128x1024x256 in 413 us
      (~81 GMAC/s), int8 GEMM same shape 146 us (~230 GMAC/s)

## Phase 1 — Core runtime (port of `tflite/core`)

- [x] `TfLiteType` / element sizes / schema `TensorType` mapping
- [x] `Tensor` (shape, dims_signature, type, quantization (per-tensor & per-axis),
      allocation type: MmapRo / ArenaRw / ArenaRwPersistent / Dynamic / Custom)
- [x] `Model` loading from file/bytes (memory-backed, buffers referenced zero-copy)
- [x] `InterpreterBuilder`: op codes (deprecated_builtin_code handling), tensors,
      buffers, quantization, subgraphs, signature defs
- [x] Builtin options parsing (`flatbuffer_conversions.cc`) — for implemented ops
- [x] `Subgraph`: AllocateTensors / Prepare / Invoke / ResizeInputTensor,
      dynamic tensors, re-prepare on shape change
- [x] `SimpleMemoryArena` + `ArenaPlanner` (greedy-by-size offsets, 64B alignment,
      tensor lifetime analysis, persistent arena)
- [x] `OpResolver` / `BuiltinOpResolver` / custom op registration
- [x] `Interpreter` public surface (inputs/outputs, tensor access, SetNumThreads)
- [x] `SignatureRunner`
- [x] Resource variables (VAR_HANDLE, READ/ASSIGN_VARIABLE; shared per-interpreter `InterpreterResources`)
- [x] Control flow subgraphs (WHILE static/dynamic incl. read-only-input elision, IF static/dynamic, CALL_ONCE)
- [x] STABLEHLO_COMPOSITE (via the generalized IF kernel)
- [x] `InterpreterOptions` (`Interpreter.ApplyOptions`): PreserveAllTensors, EnsureDynamicTensorsAreReleased,
      OptimizeMemoryForLargeTensors (large intermediates dynamic: MayAllocateOpOutput / InitializeTensorReleaseMap /
      MaybeReleaseDynamicTensors), WHILE lazy preparation; results bit-identical to the arena path
- [x] DENSIFY (FormatConverter sparse→dense: CSR / dense levels, block maps; float / fp16 / int8)
- [x] Sparse FULLY_CONNECTED kernels (float random / 1x4, int8 1x16; `FullyConnectedSparse.cs`, bit-exact scalar order)
- [x] String tensors (`string_util`): `StringUtil` / `DynamicBuffer`; string paths of RESHAPE, SQUEEZE, GATHER,
  GATHER_ND, TILE, SLICE, STRIDED_SLICE, FILL, EQUAL / NOT_EQUAL (golden `string_*`)
- [x] External buffers / buffers beyond 2 GB: `Buffer.offset/size`; schema v3d `ExternalBuffer` / `ExternalBufferGroup`
      (the builder records `Subgraph.ExternalTensorBufferIds` like upstream; `CompiledModel` maps each group file
      relative to the model directory and binds the slices as kTfLiteMmapRo before allocation, as
      RestoreExternalWeightsForCpu; slices bounds-checked). `tools/golden/externalize_weights.py`, tests
      `ExternalWeightsAreBound`, `MissingExternalWeightFileIsReported`
- [x] External weight sources in `Options` (litert_options.h): `SetExternalWeightScopedFile(handle, sections)`
      (`ScopedWeightSection` per group name: a region of one file, e.g. a .litertlm TFLiteWeights section) and
      `SetWeightInMemoryMap(group → bytes)`; the CPU weight loader resolves a group like upstream's
      `ResolveWeightSource` (in-memory map, then scoped section, then the group's file path) with upstream's range
      errors, and only for the buffers tensors reference. Ported external_weight_loader_litert_test.cc's CPU cases and
      litert_options_test's SetExternalWeightScopedFileStoresMetadata (`ExternalWeightLoaderTests`). Port note: the
      options take the file's `SafeFileHandle` without owning it (mappings outlive it). Also fixed `LiteRtStatus`:
      `ErrorAlreadyExists` is 10 (was 2000), added `ErrorFailedPrecondition` (11) and `Cancelled` (100)
- [x] Profiler hooks: `Profiler` / `ProfileEventType` (core/api/profiler.h), `SubgraphAwareProfiler`, scoped "Invoke" /
      "AllocateTensors" / per-operator events in `Subgraph`, `Interpreter.SetProfiler`, `ProfileBuffer` + `BufferedProfiler`
      (profiling/), `EventSourceProfiler` ("LiteRT" EventSource); allocation-free while profiling; the benchmark tool's
      `--enable_op_profiling` uses it
- [x] Cancellation (`Interpreter.Cancel`)
- [x] FlatBuffer verifier (generated `Verify` per table + `Verifier` port; `VerifyAndBuildFrom*`; the public
      `LiteRT.Model` API always verifies; fuzz test with corrupted models)
- [x] Zero-copy tensor binding (`SetCustomAllocationForTensor` + verification; CompiledModel binds 64-byte
      aligned buffers, falls back to staging copies for unaligned buffers and across resizes)

## Phase 2 — Kernel infrastructure (port of `tflite/kernels/internal`)

- [x] `RuntimeShape`, broadcast helpers (`NdArrayDesc`, `ProcessBroadcastShapes`)
- [x] `QuantizationUtil`: `QuantizeMultiplier`, `MultiplyByQuantizedMultiplier*`,
      `SaturatingRoundingDoublingHighMul`, `RoundingDivideByPOT`,
      `CalculateActivationRange*`, `PopulateConvolutionQuantizationParams`
- [x] gemmlowp `FixedPoint` (exp_on_negative_values, logistic, tanh, one_over_one_plus_x,
      GetReciprocal, PreprocessSoftmaxScaling) — accuracy + upstream-value tests
- [x] LUT helpers for int8 activations (`LUTPopulate<int8/uint8>`)
- [x] int16 LUT (`LUTPopulateInt16<double>`, `LUTLookup`) for int16 softmax
- [x] CPU backend context: persistent spin-then-block worker pool (pthreadpool-like),
      deterministic task partitioning
- [x] Float GEMM: packed weights, AVX-512 8x32 micro-kernel (masked edges), Vector<T>
      6x16 fallback, cache-aware tile order, multithreaded
- [x] Vectorized erf / tanh (`VectorMath`)
- [x] Int8 GEMM (int8×int8→int32) with AVX-512 VNNI 8×16 micro-kernel + portable fallback;
      accumulators equal the reference kernel's (bit-exact)
- [x] AVX-512 `MultiplyByQuantizedMultiplier` (bit-exact with scalar double rounding)
- [x] Native AVX512-VNNI (`VnniInt8`, vpdpbusd zmm machine code: .NET 11 has no AVX512-VNNI-only class), AVX-512BW (vpmaddwd, for AVX-512 CPUs without VNNI), AVX2-VNNI (256-bit), AVX2 (vpmaddwd) and 128-bit (SSE2 / AdvSimd pairwise-widening) int8 GEMM tiles;
      `SimdTierTests` checks every tile against the scalar one. Float SIMD paths use
      `MultiplyAddEstimate` (no software-emulated FMA on SSE-only CPUs) and Vector256 loops are
      guarded by `IsHardwareAccelerated` with Vector128 fallbacks. Suite passes on AVX-512, AVX2
      (`DOTNET_EnableAVX512=0`) and SSE (`DOTNET_EnableAVX2=0`) tiers. 1-thread min latency (ms),
      AVX-512 / AVX2 / SSE: mobilenet_v2 5.7/14.1/29.2, transformer 8.9/10.5/38.3,
      efficientnet_b0 3.5/5.9/12.5, mobilenet_v2_int8 4.2/16.8/77.1
- [~] uint8 / int16×int8 GEMM; AdvSimd SDOT (`Dp`) int8 tile (correctness can be checked under qemu, see "ARM64 under
      emulation"; its speed needs ARM hardware). Audit 2026-12-27: the uint8 GEMM is done (`UInt8RequantEpilogue` on
      the GemmInt8 tiles: Σ x·(w − 128) on raw uint8 x plus row-sum and per-channel corrections) and int16 × int8 dots
      run exact through `SubByteDot.DotI16I8` (Int16Ops.cs); still open: a `Dp` (SDOT) tile for GemmInt8 (only the
      qd8 FULLY_CONNECTED uses `Dp`; GemmInt8 on Arm64 runs the 128-bit pairwise-widening tile).
- [ ] Faster SSE-tier int8 (pmaddubsw-style tile) — SSE tier is a compatibility fallback only
- [x] Hybrid (float activations × int8 weights) GEMM (`HybridEpilogue` on `GemmInt8`) + quantize helpers
- [x] Float16 / BFloat16 conversion helpers (`HalfUtil`: RNE float <-> half / bfloat16, Eigen's NaN handling)
- [x] Int4 / Int2 packing helpers (`PackedInt`)

## Phase 3 — Builtin kernels (CPU)

Each op: [reference] [optimized] [golden test] [quantized]. Order is by
model coverage (MobileNet/ResNet/Transformers/LLM first).

### 3a. Float32 core set
- [x] ADD, SUB, MUL, DIV (with broadcast + fused activation)
- [x] RELU, RELU6, RELU_N1_TO_1, RELU_0_TO_1, LOGISTIC, TANH, HARD_SWISH, LEAKY_RELU, ELU, GELU, PRELU
- [x] FULLY_CONNECTED (float, keep_num_dims)
- [x] CONV_2D (float; im2col + GEMM; padding/stride/dilation)
- [x] DEPTHWISE_CONV_2D (float)
- [x] AVERAGE_POOL_2D, MAX_POOL_2D
- [x] RESHAPE, SQUEEZE, EXPAND_DIMS
- [x] SOFTMAX (float), LOG_SOFTMAX
- [x] CONCATENATION
- [x] MEAN, SUM, REDUCE_MAX, REDUCE_MIN, REDUCE_PROD
- [x] PAD, PADV2
- [x] TRANSPOSE
- [x] BATCH_MATMUL (float)
- [x] Unary math: ABS, NEG, EXP, LOG, SQRT, RSQRT, SQUARE, SIN, COS, FLOOR, CEIL, ROUND, SIGN
- [x] MAXIMUM, MINIMUM, SQUARED_DIFFERENCE, POW, FLOOR_DIV, FLOOR_MOD
- [x] STRIDED_SLICE, SLICE, GATHER
- [x] SHAPE, CAST, FILL, RANGE, ZEROS_LIKE
- [x] EQUAL, NOT_EQUAL, LESS, LESS_EQUAL, GREATER, GREATER_EQUAL, LOGICAL_AND/OR/NOT, SELECT, SELECT_V2
- [x] SPLIT, SPLIT_V, PACK, UNPACK, TILE
- [x] RESIZE_BILINEAR, RESIZE_NEAREST_NEIGHBOR
- [x] ARG_MAX, ARG_MIN
- [x] L2_NORMALIZATION
- [x] BROADCAST_TO
- [x] TRANSPOSE_CONV (float, int8 per-channel; int16 to do)
- [x] SPACE_TO_DEPTH, DEPTH_TO_SPACE, SPACE_TO_BATCH_ND, BATCH_TO_SPACE_ND
- [x] GATHER_ND, SCATTER_ND, ONE_HOT, CUMSUM, TOPK_V2, WHERE, REVERSE_V2
- [x] DYNAMIC_UPDATE_SLICE, EMBEDDING_LOOKUP (no golden: the converter emits GATHER; hybrid to do), ADD_N, BROADCAST_ARGS
- [x] L2_POOL_2D, LOG, RANK, MIRROR_PAD, REDUCE_ANY/ALL
- [x] LOCAL_RESPONSE_NORMALIZATION, ATAN2
- [x] MATRIX_DIAG, MATRIX_SET_DIAG, REVERSE_SEQUENCE
- [x] CONV_3D (3D im2col + packed GEMM), CONV_3D_TRANSPOSE (reference scatter)
- [x] SEGMENT_SUM, UNSORTED_SEGMENT_*, BUCKETIZE
- [x] UNIQUE, SPARSE_TO_DENSE
- [x] NON_MAX_SUPPRESSION_V4/V5 (libstdc++ heap order for tied scores)
- [x] DETECTION_POSTPROCESS (custom "TFLite_Detection_PostProcess": FlexBuffers options reader, float / uint8 inputs,
      fast NMS with libstdc++ partial_sort tie order, regular NMS; goldens with tied scores)
- [x] Remaining custom ops of the builtin resolver: AudioSpectrogram, Mfcc, NumericVerify, aeq.hadamard_rotation
      (golden `audio_custom_ops`; the spectrogram uses a radix-2 double FFT in place of Ooura's rdft)
- [x] Perception custom ops (`PerceptionOps.AddPerceptionOps`, tflite/kernels/perception): MaxPoolWithArgmax,
      MaxUnpooling2D, DenseImageWarp. `PerceptionOpsTests` runs upstream's unit-test data on hand-built models in
      `tests/golden/perception` (the ai-edge-litert wheel does not register these ops)
- [x] MediaPipe custom ops on the CPU (`MediaPipeOps`, registered by BuiltinOpResolver): Convolution2DTransposeBias,
      MaxPoolingWithArgmax2D, MaxUnpooling2D with XNNPACK's semantics and checks (port note: upstream runs them only
      through the XNNPACK delegate, which the port does not have). Goldens `mp_*` are recorded with OpResolverType.AUTO
      (XNNPACK); `MediaPipeOpsTests` compares the argmax indices bit for bit
- [x] RANDOM_UNIFORM, RANDOM_STANDARD_NORMAL, MULTINOMIAL (Philox4x32-10 port; bit-exact streams across invokes)
- [x] RFFT2D, COMPLEX_ABS, REAL, IMAG
- [x] BITCAST, BITWISE_XOR, RIGHT_SHIFT
- [x] DILATE, REDUCE_WINDOW (goldens from hand-built models: `tools/golden/hand_model.py`)
- [x] FAKE_QUANT (NudgeQuantizationRange / FakeQuantizeArray)

### 3b. Quantized (int8 / uint8 / int16) — bit-exact
- [x] QUANTIZE (float→int8/uint8/int16, requantize), DEQUANTIZE (int8/uint8/int16/fp16)
- [x] per-channel QUANTIZE (float→int8/uint8/int16) & DEQUANTIZE
- [x] int4 / uint4 / int2 DEQUANTIZE (per-tensor, per-channel) and N-D blockwise DEQUANTIZE (BlockwiseQuantizationV2:
      block_shape, broadcast extents, int / float zero points, fp16 / bf16 scales); constant inputs dequantized once
- [x] ADD/SUB/MUL int8, uint8 (broadcast; vectorized same-shape int8 path)
- [x] ADD/SUB/MUL int16 (general scale with left_shift 15; POT fixed-point path incl. broadcast SUB)
- [x] FULLY_CONNECTED int8 (per-tensor and per-channel)
- [x] FULLY_CONNECTED int16x8 (reference float-scale rounding, int32/int64 accumulators)
- [x] int8 *per-channel* FULLY_CONNECTED: reference float-scale requantization (`FloatScaleEpilogue`), golden with biases
- [x] FULLY_CONNECTED uint8 (uint8 / int16 output) on the VNNI GEMM (raw uint8 × (w − 128) + row-sum correction)
- [x] FULLY_CONNECTED int4 / int2 weights: EvalHybridDense4Bit (constant int4, float input), EvalBlockwise4Bit
      (fp16 block scales), N-D blockwise filters (EvalBlockwiseFilter: int2..int16 weights, SRQ int8 → int8 / f32 / f16
      and DRQ f32 / f16, sym / asym), int8 / hybrid FC on unpacked int4 / int2; goldens `*fc_int4*`, `*blockwise*`
- [x] int8 per-tensor FULLY_CONNECTED now rescales in double like FullyConnectedInt8 (kReference); the fixed-point
      multiplier (= upstream optimized kernel) differed on exact ties
- [x] FULLY_CONNECTED non-constant int8 / uint8 weights and biases (repacked each Eval), shuffled 4x16 uint8→int16 weights
- [x] int4 / int2 tensors in the other kernels: CONV_2D / DEPTHWISE_CONV_2D (constant int4 filters unpacked, int8 and
      hybrid), EMBEDDING_LOOKUP (hybrid int8 / uint8 / int4 / int2 tables, per-row scales, f16 output, BlockwiseQuantization
      and N-D blockwise tables), GATHER / SLICE / TRANSPOSE / CONCATENATION / DYNAMIC_UPDATE_SLICE (`PackedDispatch`:
      int8 kernel on unpacked values), CAST (int4 / uint4 / int2 <-> other types), QUANTIZE float -> int4 / uint4,
      BATCH_MATMUL with an N-D blockwise rhs (EvalInt8BlockwiseRhs); goldens `q_int4_data_ops`, `q_conv_int4`,
      `embedding_lookup_quant`, `q_batch_matmul_blockwise`
- [x] BATCH_MATMUL int8 -> float32 / float16 / int32 (EvalInt8Float / EvalInt8Int32), int16 x int8, hybrid float x int8
      (EvalHybrid: per-tensor / per-channel, sym / asym); golden `q_batch_matmul_mixed`
- [x] CONV_2D int8 per-channel (incl. grouped), DEPTHWISE_CONV_2D int8 per-channel
- [x] CONV_2D / DEPTHWISE_CONV_2D int16x8 (reference loops; SIMD to do); int8 depthwise uses paired taps + vpdpwssd
- [x] CONV_2D / DEPTHWISE_CONV_2D uint8 (VNNI GEMM with row-sum correction; paired depthwise, reference for multiplier > 1)
- [x] vectorized int16x8 conv/FC/depthwise: exact `SubByteDot.DotI16I8` (vpmaddwd, int32 lane blocks widened to int64;
      int32-accumulator variants truncate the exact sum), contiguous kx·C runs in CONV_2D, 8-channel depthwise for any
      depth multiplier; int16 ADD / SUB / MUL rows on AVX2 (`QuantArith.Int16Row`); vectorized float -> int16 / uint8
      QUANTIZE and int8 / uint8 / int16 DEQUANTIZE. `Int16x8KernelsMatchReference` (full-range random inputs vs the
      reference loops), `AffineQuantizeVecMatchesScalar`, `DequantizeVecMatchesScalar`
- [x] AVERAGE/MAX_POOL int8/uint8
- [x] pooling int16
- [x] SOFTMAX int8/uint8 (reference gemmlowp path; LUT fallback for tiny scales), LOGISTIC/TANH int8/uint8 (LUT)
- [x] int16 softmax / logistic / tanh
- [x] Quantized RELU / RELU6 / RELU_N1_TO_1 / RELU_0_TO_1 (uint8/int8/int16), HARD_SWISH, LEAKY_RELU, PRELU,
      ELU and GELU (int8 LUTs); goldens for all but ELU (the converter keeps ELU in float)
- [x] CONCATENATION (equal params, as upstream int8), RESHAPE/TRANSPOSE/PAD (type-agnostic), MEAN int8/uint8/int16
- [x] quantized SUM (int8/uint8/int16) and REDUCE_PROD (int8/int16, per-step rescaling)
- [x] uint8 concat with rescaling (ConcatenationWithScaling); int8 equal-params and int16 zero-point checks as upstream
- [x] BATCH_MATMUL int8/int16 (reference loops), SQUARED_DIFFERENCE int8, RSQRT int8
      (GetInvSqrtQuantizedMultiplierExp); int8 attention block golden (LayerNorm + MHA + GELU MLP) is bit-exact
- [x] int16 RSQRT / LOG LUTs (float LUTPopulate<int16_t>), int8 / int16 LOG / SQRT / ABS; golden `q_unary_quant`
- [x] Default-mode int8 BATCH_MATMUL like XNNPACK (2026-12-25): when the delegate takes the node (per-tensor int8
      operands and output, rhs zero point 0) the port requantizes like batch_matrix_multiply_nc_qs8 ((float)acc ·
      (s_a · s_b / s_out in float), round half to even), on the GEMM and the reference loop; other int8 BATCH_MATMULs
      keep the builtin arithmetic. Goldens `xnn_q8_i8_bmm*` (`make_xnn_q8_ops_golden.py`: runtime / constant rhs,
      adj_x, adj_y with broadcast, power-of-two ties, a non-delegated case) bit-exact vs AUTO; GEMM == reference loop
      on three of them (`Int8BatchMatMulGemmMatchesReference`)
- [x] Vectorize int8 BATCH_MATMUL (VNNI GEMM): int8 x int8 -> int8 / int32 / float32 / float16 through `GemmInt8`
      with zero-point corrections (bit-exact; rhs packed once when constant); `Int8BatchMatMulGemmMatchesReference`
- [x] Golden-model latency sweep vs upstream builtin (1 thread, every model in `tests/golden`) found and fixed:
      hybrid LSTM / RNN matrix-vector product was scalar (now 4-row AVX2 / VNNI `SubByteDot.DotI8Biased*`; 106 -> 17 us),
      hybrid depthwise with depth multiplier > 1 (register-blocked, 364 -> ~110 us), float FULLY_CONNECTED repacking
      runtime weights every invoke (small batches now use a direct matrix-vector product; fp16-weight CNN 14 -> 3 us),
      float depthwise multiplier > 1 (AVX2 gather path; 9 -> 3.7 us). Remaining slower-than-builtin cases are
      tiny models dominated by per-op overhead, AudioSpectrogram (complex FFT where upstream uses a real FFT),
      uint8 depthwise with multiplier > 1 (row-accumulated scalar, 35 -> 16 us; `UInt8DepthwiseMatchesReference`), and small-channel int16 conv (scalar dots of < 16 values).
- [x] float TRANSPOSE_CONV and CONV_3D_TRANSPOSE as optimized_ops::TransposeConvV2 / Conv3DTranspose (HWOI-packed
      GEMM + col2im instead of the reference scatter), CONV_3D im2col copies whole in-bounds filter rows, float GEMM
      narrow-N kernel (N <= 8: 16 x 8 Vector256 tile instead of a mostly empty 8 x 32 one; `FloatGemmNarrowMatchesWideAndNaive`).
      Conv3D + Conv3DTranspose model (8x16x16x16): 7.0 -> 1.64 ms at T=1 (builtin 2.0, XNNPACK 2.6), 1.23 ms at T=4;
      transpose-conv decoder (32x32x64 -> 128x128x16): 2.2 ms vs 4.0 builtin / 2.6 XNNPACK at T=1
- [x] int8 TRANSPOSE_CONV as TransposeConvV2: HWOI int8 GEMM (`GemmInt8`, exact int32 tap sums) + integer col2im
      (bit-exact with the reference scatter; `Int8TransposeConvGemmMatchesReference`), 12 -> 5 us on the golden case
- [x] Real uint8 model: upstream's `mobilenet_v1_1.0_224_quant.tflite` is bit-exact with BUILTIN_REF;
      6.6 ms vs 11.7 (builtin) / 11.9 (XNNPACK) at T=1, 1.7 ms vs 12.0 / 2.9 at T=4
- [x] int8 / uint8 SOFTMAX: reference fixed-point exp tabulated per input difference in Prepare (bit-exact,
      16x faster: 4-layer int8 transformer 37 ms -> 7.9 ms at T=1)
- [x] Hybrid FULLY_CONNECTED (EvalHybridDense, sym/asym inputs, per-channel), CONV_2D (EvalHybrid +
      EvalHybridPerChannel) and DEPTHWISE_CONV_2D (EvalHybridPerChannel) on the VNNI int8 GEMM; fp16 weights golden
- [x] Grouped hybrid CONV_2D (reference HybridConvPerChannel)
- [x] Hybrid BATCH_MATMUL, EMBEDDING_LOOKUP, int4 hybrid weights (FC / CONV_2D)
- [x] Sparse hybrid weights (1x16 ledger kernel; port requires int8 1x16 blocks, which is all upstream reads correctly)
- [x] Quantized RESIZE_BILINEAR (2026-12-27; it rejected non-float input): exact mode runs the builtin kernels as
      upstream's x86 build does: uint8 `optimized_ops::ResizeBilinear` (ResizeBilinear888Uint8 for an exact 8x half-pixel
      upsample of a multiple of 8 channels, computed in closed form: its 8.8 accumulators are exact mod 2^16; else
      ResizeBilinearGenericSmallChannel's float weights), int8 / int16 `reference_ops::ResizeBilinearInteger` (Q10
      weights, int64 sums, double rounding). Default mode runs XNNPACK's s8 / u8 ibilinear (Q11 weights from the float
      indirection, exact 32-bit integer lerps: the sse2 / sse41 / neon kernels compute the same integers, so every x86
      tier and Arm64 agree) when the delegate takes the node (VisitResizeBilinearNode: int8 / uint8 per-tensor, constant
      size, same input / output quantization), else the builtin kernels; on Arm64 the builtin uint8 float loop is
      contracted like upstream's aarch64 build (clang fmuladd: fma(v + 0.5, scale, -0.5) and fma(p3, s3, fma(p2, s2,
      fma(p0, s0, p1 · s1)))). Port note: with mismatched input / output quantization upstream's AUTO path fails to
      prepare (XNNPACK's define step rejects it after the delegate claimed the node); the port runs the builtin kernel.
      RESIZE_NEAREST_NEIGHBOR 8-bit without flags now uses optimized_ops' 16.16 fixed-point source indices (the float
      ones differ on some shapes). Goldens `xnn_q8_resize_*` (`make_xnn_q8_resize_golden.py`: align_corners, half-pixel,
      legacy, up / down, 2x and 8x, 1x1, a dynamic size, int8 / uint8 / int16, nearest with each flag) with output_0
      (builtin), output_xnnpack_0 and output_xnnpack_arm64_0, all bit-exact on every tier and on Arm64 (qemu), and
      `resize_q_bilinear_requant_i8` (builtin only). `XnnResizeBilinearQ8MatchesScalarKernel`,
      `ResizeBilinear888Uint8RoundsExactValue`

### 3c. Recurrent & misc
- [x] UNIDIRECTIONAL_SEQUENCE_LSTM float (port of lstm_eval EvalFloat: CIFG, peephole, layer norm, projection,
      diagonal recurrent; goldens cover the plain Keras LSTM; Keras 3 LSTMs lower to WHILE and are covered too)
- [x] LSTM tests for CIFG / peephole / layer-norm / projection / clipping variants (hand-built models)
- [x] LSTM (non-sequence, FULL kernel), BIDIRECTIONAL_SEQUENCE_LSTM (float; merge / aux / non-stacking modes)
- [x] Hybrid LSTM (LstmStepHybrid: per-step BatchQuantizeFloats, row sums, peephole / layer norm / projection)
- [x] Hybrid BIDIRECTIONAL_SEQUENCE_LSTM (EvalHybrid both directions, aux inputs, reversed time, merged outputs);
      golden `hybrid_bidirectional_lstm`
- [x] Full-integer LSTM 8x8 -> 16 (UNIDIRECTIONAL_SEQUENCE_LSTM and LSTM; layer norm, CIFG, peephole, projection, clips);
      gemmlowp FixedPoint<int16> logistic / tanh port (`FixedPoint16`, exhaustively equal to gemmlowp); golden `q_lstm_int8`
- [x] LSTM BASIC kernel (float LstmCell, uint8 / int16 LstmCell<4>); golden `lstm_basic`
- [x] 8x8 -> 8 integer LSTM (LSTM op with 12 intermediates; float layer norm / activations bit-exact; upstream's
  out-of-range `intermediate_scale_a[11]` read reproduced as `intermediate_scale_b[3]`)
- [x] RNN, UNIDIRECTIONAL/BIDIRECTIONAL_SEQUENCE_RNN (incl. aux / non-stacking modes), SVDF (float); hybrid RNN, sequence RNN and SVDF
- [x] Hybrid BIDIRECTIONAL_SEQUENCE_RNN (incl. upstream's repeated time-major loop), integer (int8) SVDF (EvalIntegerSVDF);
      goldens `hybrid_bidirectional_rnn`, `q_svdf_int8` (upstream segfaults on time-major symmetric hybrid bidi RNN)
- [x] HASHTABLE / _FIND / _IMPORT / _SIZE (static hashtable resource), HASHTABLE_LOOKUP, LSH_PROJECTION (farmhash
  Fingerprint64 port), SKIP_GRAM, EMBEDDING_LOOKUP_SPARSE
- [x] StableHLO ops (ADD, MULTIPLY, MAXIMUM, MINIMUM, AND, SHIFT_LEFT, PAD, GATHER, SCATTER, REDUCE_WINDOW, RNG_BIT_GENERATOR, CASE, COMPOSITE). Goldens: `stablehlo_*`. REDUCE_WINDOW/SCATTER follow the reference index-walking kernels (not vectorized).
- [x] Float16 / BFloat16 kernels (`HalfOps.cs`): TANH, LOGISTIC (Eigen scalar_logistic_op rounding), SOFTMAX, GELU,
      ADD, MUL, MAXIMUM / MINIMUM, ATAN2, SIN, COS, FLOOR, ROUND, NEG, comparisons, SUM (float accumulator),
      QUANTIZE from f16, CAST to / from both formats (via float, RNE); data-movement ops (CONCATENATION, GATHER,
      GATHER_ND, PAD / PADV2, REVERSE_V2, UNPACK) run the int16 kernels on the raw bits; int8 FULLY_CONNECTED with
      float32 / float16 output. Goldens `half_ops`, `bf16_ops` (within one 16-bit ulp: upstream's Eigen packet
      exp / tanh can differ from libm by a float ulp), `q_fc_int8_float`

## Phase 4 — LiteRT API & end-to-end CPU validation

- [x] `Environment`, `Model`, `Signature`, `CompiledModel` (CPU accelerator),
      `TensorBuffer` (host memory), `Options` / `CpuOptions` (num threads)
- [x] `Model.Get{Input,Output}TensorType` (by index and by name, read from the flatbuffer without compiling, like
      `litert::Model`; the LiteRT-LM vision executor reads signature shapes with them)
- [x] `TensorBufferRequirements` (Create / CreateWithAlignment / Join), all `TensorBufferType` values,
      `CompiledModel.Get{Input,Output}BufferRequirements` (host memory, tensor size, 64-byte alignment), `Event`
      (managed host events, pollable sync-fence fds), buffer events, `RunAsync` (CPU: waits on input events, runs
      synchronously, reports output events)
- [x] Signature-based run by index, key, and name-keyed maps
- [x] For LiteRT-LM's LoRA (2026-12-24): `TensorBuffer.Duplicate` (reference-counted handles of one underlying buffer:
      memory, tensor type and event; released with the last handle), `TensorBuffer.Get` (the underlying buffer's
      identity), `TensorBuffer.Clear`; `CompiledModel.GetSignatureKeys`, `GetSignatureInputNames` /
      `GetSignatureOutputNames(signature key)`, `GetInputBufferRequirements(signature key, input name)`;
      `FlatBufferModel.BuildFromBuffer` / `VerifyAndBuildFromBuffer(byte*, long)` on caller-owned memory (no copy).
      Tests: `CompiledModelTests.DuplicatedTensorBuffersShareTheUnderlyingBuffer`, `SignatureQueriesByKey`,
      `FlatBufferModelFromCallerOwnedBuffer`
- [x] Environment options and magic numbers (2026-12-24, for LiteRT-LM's MagicNumberConfigsHelper):
      `EnvironmentOptions` (all `LiteRtEnvOptionTag` tags, `GetOption` / `TryGetOption`), `Environment.Create(options)`
      / `GetOptions` (first value per tag, RuntimeAbiVersion refused), `MagicNumberConfig(s)` /
      `MagicNumberVerification(s)` (+ `Create(n)` of litert_magic_number_options.h); port of
      litert/runtime/magic_number_utils.cc (`MagicNumberUtils.ReplaceMagicNumbersIfAny`, run by `CompiledModel.Create`
      like InitializeModel: tensor dims, RESHAPE / FILL / BROADCAST_TO / RANGE / SLICE shape parameters, composite
      decompositions and `odml.cache_update` attributes (minimal FlexBuffers reader / MutateInt), written to the model's
      flatbuffer in place; then the same / superset verifications against the test signatures). Model files are now
      mapped copy-on-write for that. Tests (`MagicNumberUtilsTests`): the ReplaceMagicNumbersIfAny / TargetIsNotReplacedAgain
      / GetMagicNumberReplacements cases of magic_number_utils_test.cc on upstream's `model_magic_test.tflite` (same
      counts, e.g. 3206 values), and upstream's CompiledModel with magic numbers (`tools/golden/make_magic_number_golden.py`
      drives the ai-edge-litert wheel's C API with ctypes): shapes of every signature after the replacement and the
      prefill / decode outputs (XNNPACK, 1e-4) on `model_magic_test.tflite`, shapes on `magic_number_composite.tflite`
      (whose odml.rms_norm XNNPACK runs natively; the output is checked against the decomposition)
- [x] `ComputeMagicNumberOverrides` (2026-12-24, `MagicNumberUtils`: the Record... half of magic_number_utils.cc, on the
      flatbuffer without modifying it: new tensor dims, resized constants and shape parameters, composite attributes
      rejected for replacements not applied to the model, `CompositeDecompositionsHaveMagicNumbers`) and
      `InterpreterBuilder.SetSubgraphSpecializations` (interpreter_builder.cc's SubgraphSpecialization: Add mode clones a
      flatbuffer subgraph as a new SignatureDef, Replace mode edits the source; input_dims, tensor_dims, constant_overrides
      into subgraph-owned memory, external constants). Tests: every ComputeMagicNumberOverrides case of
      magic_number_utils_test.cc (`MagicNumberOverridesTests`; the in-memory LiteRtModelT graphs as small flatbuffers from
      `tools/golden/make_specialization_test_models.py`) and interpreter_builder_specialization_test.cc
      (`InterpreterBuilderSpecializationTests`, 24 cases on upstream's multi_signatures.bin / no_signatures*.bin).
      Not ported: the GetTensorBufferIdentifiers checks (no delegate buffer identifiers in the port).
- [x] The shape specializations of CompiledModel built on them (2026-12-25, `ShapeSpecializationUtils.cs`, port of
      shape_specialization_utils.cc: BuildSubgraphsWithSpecializedShapes / AppendSignaturesWithSpecializedShapes;
      `CompilerOptions.AddShapeSpecialization[InputShape]` on `Options.Compiler` (new public API, upstream's
      `Options::GetCompilerOptions`; entries kept instead of TOML), compiled_model.cc's plumbing: resolved before the
      magic numbers are replaced, `InterpreterBuilder.SetSubgraphSpecializations`, CheckSpecializationsFullyDelegated,
      the new signatures appended with the interpreter's shapes). Tests (`ShapeSpecializationTests`): every case of
      shape_specialization_utils_test.cc but AppendCopiesQuantization (the port's signature types carry no
      quantization), litert_compiled_model_shape_specialization_test.cc but NewSignatureMustBeSelected (ported with
      RuntimeOptions, see below) and RejectsModelCompiledForNpu, and the compiler options' argument checks.
- [x] `Model` / `Signature` fidelity (2026-12-25, model_load.cc UnpackSignatures, flatbuffer_tools.cc AsDynamicShape):
      a signature's inputs / outputs are its subgraph's, in the subgraph's order (not the SignatureDef's), named by their
      SignatureDef alias or, when it does not list them (or gives an empty name), by the tensor's name; its checks
      (subgraph index, more names than subgraph tensors, tensor indices) throw InvalidArgument / InvalidFlatbuffer. A
      ranked tensor (`has_rank`) with a dynamic dimension reports its shape signature (-1), others the flatbuffer shape.
      New `Model.GetSignatureKeys` / `GetSignatureInputNames` / `GetSignatureOutputNames`, `Get{Input,Output}TensorType
      (signature key, name)`; by-name lookups fall back to the graph tensor names, with upstream's messages.
      `SignatureRunner` now follows tflite's: `InputNames` / `OutputNames` are the SignatureDef's sorted names
      (input_names()), `SubgraphInputNames` / `SubgraphOutputNames` (subgraph_input_names()) and the index accessors /
      counts the subgraph's order; CompiledModel's index-based APIs (Create*Buffers, buffer requirements, tensor types,
      Run, ResizeInputTensor) follow it like compiled_model.cc, and its name-based ones resolve names against the model's
      signature (FindInputIndex), then tensor names. Public API behaviour change: index order of signatures whose
      SignatureDef order differs from the subgraph's, `SignatureRunner.InputNames` order, -1 in `Model` layouts.
      Tests (`ModelSignatureTests`): litert_model_test.cc's SimpleModelSignature / CcSignatureTest Basic + Lookup,
      model_file_test.cc's ReverseSignature / RejectsInvalidSignatureTensorIndex, edited models from
      `tools/golden/make_signature_test_models.py` (partial SignatureDef, invalid indices, no has_rank).
      (The remaining deviation, CompiledModel's tensor types, is fixed: see the next item.)
- [x] `CompiledModel` tensor types, layouts and resizes (2026-12-25, litert_compiled_model.h, compiled_model.cc):
      `Get{Input,Output}TensorType` report the model's signature type (FetchSignature*TensorTypeByIndex: -1 for a
      dynamic dimension whatever the input was resized to; outputs by name match the signature's names only, with
      upstream's "Input/Output tensor not found" / "index out of bounds" errors); new `GetInputTensorLayout` /
      `GetOutputTensorLayouts(updateAllocation)` give the interpreter's current shapes; `CreateInputBuffer` /
      `CreateOutputBuffer` by name combine the model's element type with the current layout (CreateInputOutputBuffer,
      allocating first for rank-0 / dynamic outputs); buffer requirements stay the interpreter tensor's.
      `ResizeInputTensor` is strict like ResizeInputTensorImpl (non-empty, nonnegative dims; same-shape fast path; the
      shape signature's rank and static dims; a dynamic dim required) and has the by-name overloads; new
      `ResizeInputTensorNonStrict` (any shape). `Run` auto-resizes a dynamic input to its buffer's layout and rejects a
      mismatching one (RegisterBuffer / InputTensorNeedsResize, with upstream's messages). `FindInputIndex` /
      `FindOutputIndex` errors read "Failed to find input/output: name"; new `GetOutputBufferRequirements(key, name)`,
      `GetOutputTensorType(name)`, `CreateInput/OutputBuffer(name)`. Public API behaviour change: tensor types of
      dynamic models, strict resizes of static inputs (use the non-strict variant), Run with buffers whose layout
      differs from the input's shape. Tests (`CompiledModelShapeTests`, upstream simple_model.tflite /
      dynamic_add_model.tflite): ResizeInputTensorReflectsInCreatedInputBufferForSignature,
      CreateOutputBuffersDoesNotAllocateUnknownOutputLayouts (without the white-box arena check),
      ResizeInputTensorWithDynamicModel, ResizeInputTensorNonStrictAllowsStaticShapes, EmptyInputResizeAndRunTransitions,
      EmptyInputAutomaticResizeTransitions, SignatureAccessorsInvalidContext's type / requirement checks, Basic, plus the
      resize and auto-resize error paths.
- [x] RuntimeOptions and the other CompilerOptions (2026-12-25, litert_runtime_options.h / litert_compiler_options.h with
      the checks of litert/c/options/*.cc; values kept instead of TOML): `Options.Runtime` (`RuntimeOptions`: Set/Get
      EnableProfiling, ErrorReporterMode, CompressQuantizationZeroPoints, DisableDelegateClustering, NotFound when unset;
      `SetSelectedSignatures`: non-empty, unique non-empty keys, copied). compiled_model.cc's selection: shape
      specializations whose new signature is not selected are rejected before the model changes;
      InitializeActiveSubgraphs (unknown keys InvalidArgument; `Model.DefaultSignatureKey` selects the main subgraph of a
      model without SignatureDefs); only the selected signatures' subgraphs are allocated / prepared and delegated (new
      `Interpreter.ModifyGraphWithDelegate(delegate, activeSubgraphIndices)`, port of the interpreter.h overload); every
      CompiledModel API that reaches a runner (buffer requirements, layouts, Create*Buffer(s), resizes, Run / RunAsync)
      throws NotFound "Signature 'k' was not selected when the compiled model was created." (ValidateSignatureIsActive);
      the model's view (keys, names, tensor types) stays. DisableDelegateClustering reaches the subgraphs through the new
      `InterpreterOptions.DisableDelegateClustering`. `CompilerOptions`: Set/Get PartitionStrategy (`CompilerPartitionStrategy`),
      DummyOption, MaxPartitions, RejectPartialCompilation; `AddPositionalInputShape` / `AddTensorInputShape` /
      `AddSignatureInputShape` kept as upstream's encoded entries (they only take effect with compiler plugins, so the port
      ignores them, as upstream does on CPU / GPU). Tests (`SignatureSelectionTests`, `RuntimeOptionsTests`,
      `CompilerOptionsTests`): litert_runtime_options_test.cc (cc and c), litert_compiler_options_test.cc (cc and c, the
      entries instead of the TOML), litert_compiled_model_test.cc's CpuRuntimeSignatureSelectionStillExecutes, the
      selection checks on model_magic_test.tflite, interpreter_test.cc's three ModifyGraphWithDelegate active-subgraph
      cases, and litert_compiled_model_shape_specialization_test.cc's NewSignatureMustBeSelected.
      Not ported (no effect in the port): EnableProfiling (ported 2026-12-27, see below), ErrorReporterMode (errors always go
      in the exceptions), CompressQuantizationZeroPoints (InterpreterBuilder memory optimization; ported 2026-12-27, see
      below), the SHLO composite
      inlining upstream turns on when runtime options are present (no STABLEHLO_COMPOSITE support), the NPU-only parts
      (model pruning, call-graph closure of dispatch subgraphs, expected dispatch function names).
- [x] `CompressQuantizationZeroPoints` (2026-12-27): `InterpreterOptions.CompressQuantizationZeroPoints` and the
      `InterpreterBuilder(model, resolver, reporter, options)` overload (port of `options_experimental`: the builder keeps a
      copy, ParseQuantization stores a per-channel quantization whose zero points are all identical with one zero point,
      Build applies the options to the interpreter, again after the delegates when DynamicAllocationForLargeTensors is
      set); CompiledModel builds with `RuntimeOptions.CompressQuantizationZeroPoints` (false when unset), as
      compiled_model.cc does. The kernels already broadcast a single zero point where upstream's do (QUANTIZE /
      DEQUANTIZE per channel, EMBEDDING_LOOKUP, the XNNPACK-path checks, the GPU model builder). Goldens `compress_zp_*`
      (`tools/golden/make_compress_zero_points_golden.py`: upstream's zero-point counts per tensor and outputs with
      `experimental_compress_quantization_zero_points` on / off, builtin and AUTO), `CompressQuantizationZeroPointsTests`
      (also: every golden with identical per-channel zero points gives the same outputs bit for bit compressed, both
      modes; the CompiledModel switch).
- [x] `RuntimeOptions.EnableProfiling` (2026-12-27): `LiteRT.Profiler` (port of LiteRtProfilerT / litert::Profiler with
      litert_profiler.cc's checks: a ProfileBuffer recording while profiling, handle 0 when not, per-handle event
      sources with upstream's lookup by position, delegate operator events as TFLITE_DELEGATE, Start / Stop / Reset as
      upstream's incl. Reset leaving the buffer disabled, hooks) and its summary (port of LiteRtProfileSummarizer: run
      order, top by computation time, summary by node type, delegate statistics, timings, printf layouts);
      `ProfiledEventData`, `ProfilerEventType`, `ProfiledEventSource`, `ProfilerHookType`. A CompiledModel created with
      EnableProfiling owns one (512 Ki events) attached to its interpreter (`GetProfiler`, null otherwise); Run records
      "LiteRT::Run[buffer registration]" and "LiteRT::Run[Buffer sync]" and fires the RuntimeStart / RuntimeStop hooks
      around the invoke, Dispose StopAndProcess. Operator tags are now upstream's GetTFLiteOpName (the schema names,
      "CONV_2D", via the generated `BuiltinOperatorNames`; a DELEGATE node's custom name), also in error messages and
      BenchmarkModel's op profile. `LiteRtProfilerTests`: profiler_test.cc, profiler_summarizer_test.cc,
      litert_profiler_test.cc and compiled_model_test.cc's WithProfiler / output-shapes cases. Port notes: no memory
      usage in the events (zeros), no profiling_string (no port kernel has one); the CPU path has no XNNPACK delegate
      node, so the default mode reports one OPERATOR_INVOKE_EVENT per node where upstream reports the delegate's node
      and its DELEGATE_PROFILED_OPERATOR_INVOKE_EVENTs.
- [x] XNNPACK's native lowering of the `odml.rms_norm` and `odml.swiglu` composites (2026-12-24,
      `Kernels/Ops/OdmlComposites.cs`, port of xnnpack_delegate.cc's VisitRmsNormCompositeNode / VisitSwigluCompositeNode):
      the default mode runs them as XNNPACK does (rsum2 · 1/n + eps, XNNPACK's rsqrt, x · inv_rms · weight with broadcast
      weights; FP16 tensors with the FP32 reduction and FP16 multiplies, FP32 multiply for eps <= 2.5e-10; even split,
      XNNPACK's sigmoid / approximate GELU / GELU, products), exact mode runs the decomposition like the builtin kernels.
      The delegate's checks run in Init on the model's shapes (rejected composites run the decomposition; the reason is kept
      for tests); `FlexBuffers.VerifyBuffer` (flexbuffers::Verifier) and map keys / type tests for them. Goldens
      `xnn_f32_odml_*` (real decompositions; bit for bit XNNPACK on AVX-512, `tools/golden/make_odml_composite_golden.py`),
      `OdmlCompositeTests` (odml_rms_norm_test.cc and odml_swiglu_test.cc on upstream's models, outputs of the wheel's
      XNNPACK; FP16 bit for bit). `magic_number_composite.tflite` now matches upstream's CompiledModel output directly.
      FORCE_FP16 for the composites: rms_norm / swiglu since 2026-12-27 (XnnFp16Plan); the lowered sdpa fails upstream.
- [x] FP16 odml.swiglu (2026-12-25): XNNPACK's f16 subgraph (`XnnHalfUnary`: the AVX2 f16 sigmoid rr1_p2_rcp with
      vrcpps, the f16 / f32-accumulation tanh GELU rational 6/4 (FMA variant on AVX-512, mul + add on AVX), the scalar f16
      GELU rational 6/4 with every operation rounded to f16, f16 multiplies). Without AVX2 x86 XNNPACK has no f16
      sigmoid, so silu runs the decomposition there. Goldens `odml_composites/swiglu_fp16_*`
      (`tools/golden/make_odml_swiglu_f16_golden.py`: clamp-range, large and special inputs), bit for bit the wheel's.
- [x] XNNPACK delegate flags (2026-12-27): `CpuOptions.SetXNNPackFlags` / `GetXNNPackFlags` (0 when unset, as the cc
      API), `LiteRT.Runtime.XnnPackFlags` (the TFLITE_XNNPACK_DELEGATE_FLAG_* values; `Default` = QS8 | QU8, measured: the
      wheel's CompiledModel without flags equals flags 0x3 on int8, uint8 and dynamic-FC models, and its interpreter's AUTO
      path equals it), `InterpreterOptions.XnnPackFlags` -> `CpuBackendContext.XnnPackFlags`. Setting flags replaces the
      defaults, as upstream's do. Reproduced: DYNAMIC_FULLY_CONNECTED, and the flags without numeric effect
      (VARIABLE_OPERATORS, TRANSIENT_INDIRECTION_BUFFER, ENABLE_LATEST_OPERATORS (read nowhere by this delegate),
      ENABLE_SUBGRAPH_RESHAPING); QS8 / QU8 cleared for models without such tensors. Others are refused
      (`XnnPackFlagsSupport.Check`: CompiledModel ErrorUnsupported, `Interpreter.ApplyOptions` Error) where they matter.
      Mismatch found and fixed: the default mode ran a float FULLY_CONNECTED with runtime weights or bias as XNNPACK's
      dynamic FULLY_CONNECTED, but upstream's default flags lack DYNAMIC_FULLY_CONNECTED, so the delegate leaves such
      nodes to the builtin kernel (9 of 15 values differed, up to 13 ULP, on a 3x64x5 case); now the builtin kernel runs
      them unless the flag is set (also in the clamp merging: such a producer is not XNNPACK's). LiteRT-LM sets the
      defaults | DYNAMIC_FULLY_CONNECTED | ENABLE_LATEST_OPERATORS (SetCpuOptions), which its port now does too, so its
      results do not change. Golden `xnn_flags_dynamic_fc` (`tools/golden/make_xnn_flags_golden.py`: builtin, default
      CompiledModel, LiteRT-LM's flags), `XnnPackFlagsTests`; XnnpackTierKernelsTests' "fcdyn" harness cases now run with
      DYNAMIC_FULLY_CONNECTED (the harness drives XNNPACK's operator directly).
- [x] XNNPACK's FORCE_FP16 flag (2026-12-27; TFLITE_XNNPACK_DELEGATE_FLAG_FORCE_FP16, `CpuOptions::SetXNNPackFlags`,
      `InterpreterOptions.XnnPackFlags`), default mode on x86-64. What upstream does (pinned delegate + XNNPACK source,
      checked against the wheel): every FLOAT32 tensor of a delegate partition becomes an XNNPACK fp16 value; external
      inputs / outputs stay fp32 with convert nodes at the boundary; static weights are defined fp32 with
      XNN_VALUE_FLAG_PACK_TO_FP16 (rounded to nearest even when packed), except the CONV_2D / DEPTHWISE_CONV_2D /
      TRANSPOSE_CONV filter and bias (the delegate's fp16 blocklist: fp32 values the f16 operator rounds when it packs,
      unrounded if the node falls back to fp32). The delegate does not set XNN_FLAG_FORCE_FP16_INFERENCE, so
      xnn_subgraph_fallback_from_fp16_to_fp32 (src/subgraph/rewrites/cvt_to_fp32.cc) always runs: a node whose f16
      micro-kernel configs are missing on the CPU (x86 f16 is never "native", so elementwise / pooling configs also need
      a tile above 1) is rewritten to fp32 with fp32 outputs, transitively for nodes that read them; f32 -> f16 converts
      stay. RESIZE_BILINEAR is always fp32 on x86 (no f16 ibilinear). Without F16C (the port's AVX / SSE tiers) almost
      every node runs fp32 on f16-rounded inputs (abs, cos, sin, rmax / rmin have scalar f16 configs). A BATCH_MATMUL
      with a constant right-hand side fails xnn_define_batch_matrix_multiply (fp16 x fp32 static), which fails the
      delegate and upstream's CompiledModel: the port refuses the flag for such a model. Micro-kernels per tier (gdb
      breakpoints in the wheel's libpywrap_litert_common.so): AMX-FP16 CPUs (CPUID.(7,1):EAX[21]; Linux may not list
      amx_fp16) the avx512amxfp16 16x64c2 / 1x64c2 GEMM / IGEMM (f32 tile accumulation, bias added last), avx512fp16
      dwconv / binary / unary / softmax; AVX512-FP16: the 8x32 / 1x32 f16-accumulating GEMMs; AVX-512 without FP16:
      f32acc avx512skx 5x64 GEMMs, fma3 dwconv, f16c binary, avx512f / avx512skx unary and reductions; AVX2: f32acc avx2
      4x16 GEMMs, fma3 dwconv, f16c binary, avx2 / f16c unary.
      Port: `XnnFp16Plan` (built per subgraph before the first Prepare: delegate partitions, the fallback rewrite, f16
      shadows of the f32 arena tensors (written by f16 nodes, converted to f32 only where a non-f16 node, a graph output
      or a variable reads them), rounding of fp32-fallback inputs), `Kernels/Ops/XnnF16Ops.cs` (CONV_2D: FULLY_CONNECTED
      for 1x1 / one group / no padding like xnn_define_convolution_2d, vmulcaddc, unipass dwconv 3/4/9/25 taps, IGEMM;
      FULLY_CONNECTED; BATCH_MATMUL with a runtime right-hand side; the binary ops incl. PRELU and SQUARED_DIFFERENCE;
      21 unary ops and 1x1 pools as clamps; AVERAGE_POOL_2D (XNNPACK's 9p f16c kernel over the column-major indirection,
      per-pixel f16 multipliers, and the separable decomposition; until 2026-12-27 a managed emulation: MobileNetV2's
      global pool 45.9 -> 5.1 us at T=1, Xeon 2.3 GHz AMX-FP16); MAX_POOL_2D; SOFTMAX; MEAN / SUM / REDUCE_MAX / REDUCE_MIN; PAD; the copy ops), and
      `XnnF16Native` (XNNPACK's own f16 micro-kernels from the pinned source, `tools/f16/gen_f16.py`, 108 entry points:
      .NET 11 has no AVX512-FP16 / F16C intrinsics; `LITERT_DISABLE_AMX=1` drops to the avx512fp16 kernels,
      `LITERT_DISABLE_XNN_F16=1` unmaps them and the flag is then refused). Goldens `xnn_fp16/*` (`tools/golden/make_xnn_fp16_golden.py`: the
      wheel's CompiledModel with flags 7 per tier, the lower tiers through `tools/golden/xnn_arch_mask.gdb`, which masks
      XNNPACK's hardware_config.arch_flags natively; qemu is not usable for this: its VCVTPS2PH honours FTZ, VCVTPH2PS
      DAZ, and RCPPS / RSQRTPS are exact). `XnnFp16Tests`: 12 cases bit for bit on every tier (amx, avx512fp16 and
      avx512skx on this host via `XnnF16Native.TierOverride`, avx2 / avx / sse on the SIMD tiers), T=1 and T=4,
      allocation-free invokes; a float MobileNetV2 (repo testdata) also bit for bit the wheel's on amx / avx512fp16 /
      avx2 / avx / sse. Found along the way (also without the flag): the 1x1 CONV_2D nr2 choice on x86 without AVX
      (see the sse nr2 notes under XNNPACK FTZ / DAZ).
      Speed vs the wheel (CompiledModel, FORCE_FP16, Xeon 2.3 GHz with AMX-FP16, 4 cores, min of 7 interleaved rounds):
      MobileNetV2 T=1 2138 / 2403 us (1.12), T=4 760 / 828 us (1.08); the hand inverted-residual CNN T=1 44 / 53 us,
      T=4 52 / 48 us. Not covered: see the open items.
      Added 2026-12-27 (each checked against the wheel's convert / node choices in the pinned delegate and
      cvt_to_fp32.cc, goldens `xnn_fp16/{cast,quantize,dynamic_fc,transpose_conv,fallback_consumers}` and copies of the
      mp_deconv_* / odml composite goldens, bit for bit on amx / avx512fp16 / avx512skx / avx2 / avx / sse, T=1 and T=4,
      allocation-free): float CASTs (the f32 tensor is an f16 value, so f32 <-> f16 converts are elided or kNone:
      the f16 value; int <-> float casts stay with TFLite); QUANTIZE (kNone: fp16 -> qint8 / quint8 with
      XnnConvert.QuantizeHalf, or after an fp32 fallback XNNPACK's f32 -> qs8 on the fp32 value); DEQUANTIZE of a
      runtime int8 / uint8 tensor (qint8 -> fp16: the AVX2 qs8_f16 kernel, (x - zp) · f16(scale) rounded; uint8 and
      CPUs without AVX2: the reference kernel, (x - zp) · scale rounded); DEQUANTIZE of an int8 constant (unpacked
      statically: PACK_TO_FP16 like other weights); FULLY_CONNECTED with runtime weights / bias under
      DYNAMIC_FULLY_CONNECTED (XNNPACK's dynamic f16 operator: packed every run); TRANSPOSE_CONV and MediaPipe's
      Convolution2DTransposeBias (`Kernels/Ops/XnnF16Deconv.cs`: the f16 GEMM config's IGEMM over XNNPACK's
      sub-convolutions (a stride above 1 and neither above the kernel) or the generic deconvolution indirection; the
      TRANSPOSE_CONV filter and bias are blocklisted FP32 values, so its fp32 fallback reads them unrounded);
      odml.rms_norm (the lowering's FLOAT16 form on the f16 values; without F16C XNNPACK keeps its converts and
      runs the multiplies in fp32, output not rounded: `OdmlComposites.RmsNorm.ForceFp16NoF16C`) and odml.swiglu (the
      f16 sigmoid / GELU / multiply micro-kernels of the tier; without F16C the fp32 lowering on the rounded inputs).
      Also fixed: FULLY_CONNECTED and BATCH_MATMUL after an fp32 fallback node stay f16 (kNeedsXF16Inputs on x86: the
      fp32 input is converted back to f16), not fp32 as before; rejected composites keep their decompositions.
      Arm64 (2026-12-27): `XnnF16Tier.Arm64Fp16` (FEAT_FP16 from AT_HWCAP: FPHP | ASIMDHP) maps XNNPACK's AArch64 f16
      kernels (`tools/f16/gen_f16_arm64.py`: clang --target=aarch64-linux-gnu, freestanding, -march=armv8.2-a+fp16, the
      aarch64 assembly 6x16 cortex_a75 / 1x16 ld64 GEMM / IGEMM of the default uarch case (Cortex-A76 class, Neoverse
      N1 / N2 / V1 / V2), the neonfp16arith dwconv / vmulcaddc / binary / unary / raddstoreexpminusmax / f32acc rsum /
      rdsum / avgpool / ibilinear / f16 <-> qs8 kernels; 58 entries, `XnnF16Native.Arm64.g.cs`), mapped with
      __clear_cache like the FPCR thunk. f16 arithmetic is native there, so the fp32 fallback rewrite keeps every
      covered node in f16: FULLY_CONNECTED / BATCH_MATMUL kTransparent (not kNeedsXF16Inputs), RESIZE_BILINEAR in f16
      (ibilinear + ibilinear_chw exist; `ResizeF16`: xnn_indirection_init_resize_bilinear2d_hwc_f16's pointers and f16
      weights). Found on Arm64: the 1-row and 6-row assembly GEMMs round differently, so the tile is chosen like
      XNNPACK (xnn_get_heuristic_mr_igemm: convolutions on the output size of an image, deconvolution sub-convolutions on
      the batch size, generic deconvolution on the output size; FULLY_CONNECTED / BATCH_MATMUL 1 row iff M = 1), also
      on x86 (where the kernels agree); FPCR.FZ16 flushes subnormal f16 operands and tiny products (before rounding)
      of the rms_norm lowering's managed f16 multiplies (`OdmlComposites.RmsNorm` Fz16; the converts are not
      flushed). The reduced-precision metadata route: "reduced_precision_support" with FP16 inference and FP16
      accumulation (`ReducedPrecision`, port of SetMaskFromReducedPrecisionMetadata, its upstream test cases) enables
      the same f16 plan without FORCE_FP16 where f16 arithmetic is native (Arm64 here), as the delegate's
      Subgraph::Create does; x86 ignores it. Goldens: every xnn_fp16 case's `output_xnnpack_fp16_arm64_*` recorded
      with the aarch64 wheel under qemu-aarch64 (QEMU_CPU=neoverse-n1; `make_xnn_fp16_golden.py --arm64`, and
      `--metadata` / `--arm64-metadata` for `xnn_fp16/reduced_precision`, whose default-flag output there equals the
      wheel's FORCE_FP16 one); the four upstream refusals fail on the aarch64 wheel too. `XnnFp16Tests` bit for bit
      under qemu (116 cases + ReducedPrecisionMetadata). qemu caveats: it emulates FEAT_FP16 with softfloat (IEEE
      results, FZ16 with tininess before rounding, the architected FRECPE / FRSQRTE estimates), which should match
      hardware, but no real Arm CPU checked this, nor timings; the wheel's choice of kernels follows qemu's reported
      CPU part (0xd0c, Neoverse N1).
      Added 2026-12-27 (b), dynamically quantized nodes and variables (pinned XNNPACK source, kernel choices checked with
      gdb breakpoints in the wheel on the amx / avx2 / sse masks; goldens `xnn_fp16/{dynamic_quant_fc,dynamic_quant_conv,
      dynamic_quant_conv_tiny,variables}` and the refusals `dynamic_quant_{tconv,bmm}_refused`, bit for bit on amx /
      avx512fp16 / avx512skx / avx2 / avx / sse and Arm64 under qemu, T=1 and T=4, allocation-free):
      FULLY_CONNECTED with int8 / int4 / blockwise int4 weights (and a 1x1 CONV_2D, which xnn_define_convolution_2d
      makes one): xnn_subgraph_optimize_packed_lhs inlines the fp16 -> qdint8 convert into the node
      (XNN_FLAG_INLINE_LHS_PACKING), and cvt_to_fp32.cc then asks for a pf16 GEMM config (KleidiAI SME2 only), so the
      node is rewritten to fp32 on every CPU here: the fp32 operator (xnn_compute_inline_packed_qp8gemm, f32 rminmax /
      f32 -> qs8, qd8-f32 GEMMs) on the f16-rounded input and the PACK_TO_FP16-rounded bias (unrounded for the 1x1 CONV_2D:
      blocklisted), fp32 output for its consumers (`XnnF16Kind.DynamicFullyConnected`, mode F32). On Arm64 the qdint8
      input is not given the qp8 type (qp8_f16_qc8w is SME2-only and the rewrite does not revisit it), so XNNPACK's own
      qd8-f32 kernels run, not KleidiAI (`FullyConnectedQd8.Data.Kai` off; the qc4w neondot kernels fuse the epilogue
      for every mr, `Data.Qc4w`). CONV_2D (`XnnF16Kind.DynamicConv2D`): the convert stays (xnn_compute_f16_qd8_convert:
      f16 rminmax, xnn_f16_qd8_asymmetric_quantization_params, which rounds the scale to f16 for the f16 -> qs8 kernel
      but keeps the unrounded inverse for the epilogue; avx512skx_u128 on AVX-512 (a NaN product -> 127), scalar_imagic
      on AVX2 (a negative NaN, e.g. 0 · inf when the f16 scale overflows for an input range below 255 / 65504, -> -128),
      Arm64 neonfp16arith: an f16 product, FZ16 on its inputs and the rminmax, vcvtnq NaN -> 0, `Qd8.QuantizeImageHalf`);
      without F16C xnn_init_f16_to_qs8_cvt_config is NULL, so the convert is rewritten to f32 -> qd8 on the rounded input;
      after an fp32 fallback it is f32 -> qd8 too. The convolution is the qd8-f16-qc8w igemm where the f16 GEMM config is
      valid (avx512amx 16x64c4, avx2 3x8c8, Arm64 Linux 4x16c4__asm_aarch64_neondotfp16arith_ld128 / 1x16c4: the qd8-f32 epilogue (Arm64: acc · (kernel_scale · inv_scale) + bias for mr = 4, fma for mr = 1; corrected 2026-12-27, it was fused for every mr)
      with f16-rounded bounds, then cvtps2ph; mode Exact, the port's qd8 kernel with its output rounded), qd8-f32 (fp32
      output) without F16C. DEPTHWISE_CONV_2D with int8 weights has no dynamically quantized path in the delegate (the
      builtin kernel on the partition's fp32 output). TRANSPOSE_CONV / BATCH_MATMUL with int8 weights: the delegate
      defines a qd8 node with an f16 output, which xnn_define_deconvolution_2d / xnn_define_batch_matrix_multiply reject
      (qdint8 -> fp32 only): upstream's CompiledModel fails, the port refuses the flag (XnnPackFlagsSupport.Check).
      NaN inputs of the CONV_2D convert (2026-12-27): `Qd8.MinMaxHalf` ports init_f16_rminmax_config's kernels per tier
      (avx512fp16_u128_acc4 on amx / avx512fp16, avx512skx_u64_acc4, scalar_u2_acc2 on avx2 (int16 order of the
      sign-complemented bits: a positive NaN is the max, a negative one the min), neonfp16arith_u32_acc4 (FMIN / FMAX
      propagate NaN)); vminph / vminps return the second operand on NaN, so the lane structure decides whether a NaN
      survives (images with NaNs reduce single-threaded with it; without NaN every order gives the same min / max).
      The qd8 conv image epilogue now clamps as XNNPACK's x86 kernels do (vmaxps(acc, min), vminps(acc, max): a NaN
      from a NaN scale becomes the lower bound; it propagated before), which also fixes the f32 default-flag path on
      such inputs; on Arm64 math_min_f32 / math_max_f32 are fminf / fmaxf (`Qd8.QuantizationParams`: a NaN operand
      gives the other one), and the f16 conv's mr = 4 epilogue is the ld128 assembly kernel's (above), which the NaN
      golden's scale-1 images exposed (two outputs one f16 ulp off). Golden `xnn_fp16/dynamic_quant_conv_nan` (six images: NaNs in the first block, the tail, the 16 /
      32-value blocks, a negative NaN, none), recorded on amx / avx512fp16 / avx512skx / avx2 / avx / sse and Arm64
      under qemu: bit for bit on every tier, T=1 and T=4.
      READ_VARIABLE / ASSIGN_VARIABLE of float32 variables (`XnnF16Kind.Variable`): copies of the f16 value (the variable
      is one f16 XNNPACK value); an ASSIGN_VARIABLE of an fp32 fallback's output rewrites the variable to fp32
      (kTransparent), and the reads after it copy fp32 values (the AVX / SSE recordings).
- [x] FLOAT16 SUB / DIV / RELU in the default mode (2026-12-24, for LiteRT-LM's LiteRtLogitMaskRunner graphs): the
      builtin kernels have no 16-bit path, XNNPACK runs them (f16 -> f32 op -> f16; fused activations clamp with
      maxps / minps). `HalfDispatch.WithXnnHalf`; exact mode keeps the builtin refusal. Golden `xnn_f16/binary_unary`
      (`tools/golden/make_xnn_f16_golden.py`, the wheel's AUTO path, special values), `XnnFloat16OpsTests` bit for bit.
- [x] XNNPACK's `odml.scaled_dot_product_attention` lowering (2026-12-25, `Kernels/Ops/OdmlSdpa.cs`, port of
      VisitScaledDotAttentionCompositeNode / VisitDotAttentionNode) for the STABLEHLO_COMPOSITE and the custom op of that
      name (`OdmlSdpaCustomKernel`, registered by BuiltinOpResolver like the MediaPipe ops): q · scale ("scale" read
      through XNNPACK's FloatPointer, so a 64-bit double gives its low half; else 1 / sqrt(H)), the MHA / GQA / MQA
      batch matrix multiplies as the packed GEMM's FMA chains per head (decode: probs · v streamed without packing),
      optional logit cap (XNNPACK's tanh), mask + logits, XNNPACK's softmax. The delegate's checks (types, head and
      sequence dimensions, rank 4, heads divisible) and the shapes its subgraph cannot reshape run in Init; rejected nodes
      run the decomposition. Exact mode runs the decomposition, or for the custom op the genai reference kernel
      (`tflite/experimental/genai/sdpa.cc`, ported with its in-place query scaling and its wrong results for several
      query positions). Goldens: `xnn_f32_odml_sdpa_*` (real decompositions, 9 shapes incl. GQA prefill, MQA, logit cap,
      no mask, batch 2, full mask, decode with 256 positions) and `odml_composites/sdpa_*` (upstream's three
      odml_sdpa_composite_*.tflite.bin, ODMLSDPATester's custom-op cases, prefill / no-scale / double-scale custom ops;
      `tools/golden/make_odml_sdpa_golden.py`, reference via the wheel's GenAIOpsRegisterer). Bit for bit XNNPACK on
      AVX-512; the genai reference bit for bit on every tier. Tests: odml_sdpa_test.cc (`OdmlCompositeTests.Sdpa*`).
      Speed vs. XNNPACK ([16 heads, 8 KV groups, 128, 2048 positions], 4 threads): decode 1.7-2.5 vs 2.6-2.8 ms,
      prefill of 64 positions 10.4-11 vs 6.1-14 ms (1 thread: 22 vs 27 ms).
- [x] The genai KV-cache custom ops (2026-12-25, `Kernels/Ops/GenAiKvCache.cs`, port of tflite/experimental/genai/
      kvcache.cc, external_kvcache.cc, genai_ops.cc and resource/cache_buffer.cc): `odml.update_kv_cache` (CacheBuffer
      resources 42 / 43 shared by the interpreter's ops, outputs pointing at the layer's block as kTfLiteCustom, the
      span shift by memmove) and `odml.update_external_kv_cache` (copies unless the input and output share a custom
      allocation, positions until the first decrease), registered like upstream only by `GenAIOps.Register`
      (GenAIOpsRegisterer, with the port's SDPA entry), not by BuiltinOpResolver (XNNPACK does not take them). Port
      notes: no custom options take the defaults (upstream's GetRoot reads before the buffer); writes upstream would
      make past a layer's block (a jump of more than kv_cache_max slots, a layer past the buffer, a negative external
      position) fail. Tests (`GenAiKvCacheTests`): every case of kvcache_test.cc and external_kvcache_test.cc (shared
      and ping-pong custom allocations), goldens `genai/*` (`tools/golden/make_genai_kv_cache_golden.py`: two layers
      sharing the caches through shifts, a resize, a failing position and a kv_cache_max jump, the defaults, layer 2,
      external updates incl. decreasing / repeated / out-of-bounds positions; the wheel with GenAIOpsRegisterer, bit for
      bit, both modes).
- [x] Custom op API (`CustomOpKernel`, `Options.AddCustomOpKernel`, `CustomOpDispatcher`: Init / GetOutputLayouts /
      Run / Destroy over host-memory views of the tensors); upstream's `litert_custom_op_test` models in `tests/testdata`
- [x] Gated delta net custom ops (2026-12-24, `LiteRT/Experimental/GatedDeltaNet`, port of
      litert/experimental/custom_ops/gated_delta_net, registered by LiteRT-LM's compilation options): `gated_delta_update`
      (recurrent; the chunked WY kernel too, used by tests like upstream) and `gdn_tril_inv` as `CustomOpKernel`s,
      `RegisterGatedDeltaNetCustomOps(Options)` and the TFLite registrations (`TfLiteRegisterer`). Tests
      (`GatedDeltaNetTests`): all cases of gated_delta_update_litert_custom_op_test.cc, and upstream's
      gated_delta_update_impl.cc compiled with Eigen (`tools/golden/make_gated_delta_golden.py`): tril_inv bit for bit,
      recurrent / chunked within 1e-5, and a model with both ops through CompiledModel and the TFLite resolver.
- [x] End-to-end golden models: small CNN, MLP, attention block (float / int8); MobileNetV2-style int8 network
      (`q_e2e_mobilenet_v2`: inverted residuals, ReLU6, residual adds, pooling, softmax; bit-exact); decoder LLM block
      (`e2e_decoder` / `hybrid_e2e_decoder`: token + position embeddings, causal multi-head attention, GELU MLP, LM head);
      LSTM sequence model (`e2e_lstm` / `hybrid_e2e_lstm`: embedding, stacked fused LSTMs, softmax). Full-size Keras
      applications (float / dynamic-range / int8) and upstream's uint8 MobileNetV1 are checked via
      `LITERT_EXTRA_GOLDEN_DIR` (too large to commit)
- [~] Performance pass vs. upstream (see table below): float path done, quantized
      path to do; multi-thread scaling on small ops still behind XNNPACK
- [x] Memory pass: `ArenaParityTests` compares the port's arena with the size upstream commits
      (`tools/golden/arena_sizes.py`, LD_PRELOAD malloc shim; `tests/golden/arena_sizes.json`) for 238 golden models:
      never larger; equal for float models (incl. the Keras apps: ConvNeXt, DenseNet, EfficientNet, MobileNetV3,
      NASNet, ResNet50); smaller by < 64 B of tail alignment, or by kernel scratch that upstream keeps in arena
      temporaries (im2col, hybrid quantization) and the port keeps in OpData. Found and fixed: half-type wrappers
      dropping `InplaceOperator` (EfficientNet arena +42%), bidirectional LSTM backward scratch padding
- [x] Zero managed allocations per `Invoke` (`AllocationTests` over every golden model; Keras apps checked
      too): struct-based `CpuBackendContext.ExecuteRanges` instead of closures, cached slice geometry,
      stack-allocated shape scratch, `EnsureMsg` interpolation handler, `ResizeTensorLike`. Exceptions:
      ops whose output shape depends on values (WHERE, segment ops, …) and control flow, which, like
      upstream, re-plans subgraph memory on every invoke
- [x] NuGet packaging: `LiteRT`, `LiteRT.Runtime`, `LiteRT.Schema` packages (Apache-2.0, README, symbol packages;
      `dotnet pack -c Release dotnet/LiteRT.slnx`), `IsAotCompatible`; checked by restoring the packages into a fresh
      console app and publishing it with NativeAOT (no trim / AOT warnings, ~4 MB binary, runs a golden model). Publish
      with `-p:IlcInstructionSet=native` (or an explicit ISA list): the AOT default is baseline x64, which disables the
      AVX2 / AVX-512 kernels. `dotnet/README.md` usage examples are compiled and run by `ReadmeExamplesRun`

## Phase 5 — GPU (after CPU is complete)

CPU status: complete. Every builtin and custom op of the builtin resolver is ported and validated against upstream
(bit-exact for quantized kernels); the port beats upstream's builtin kernels on all benchmarked models. Open CPU
items: the gap to XNNPACK on int8 / dynamic-range models (see "CPU: closing the XNNPACK gap" below), an AdvSimd
SDOT int8 tile (needs ARM hardware to validate) and a faster SSE-only int8 tile.

CPU: closing the XNNPACK gap (in progress)
- [x] Hybrid CONV_2D im2col copies whole in-image filter rows (was one copy per tap: the 7x7x3 stem conv of
      h_resnet50 went from 272 to 101 us) and 1x1 stride-1 convs without K padding read the quantized image directly
- [x] Benchmarks interleave upstream and port runs (`bench_il.sh` in the scratch tools): back-to-back runs of the
      same binary on this machine vary by up to 40%
- [x] AMX int8 GEMM (`Kernels/Internal/Optimized/AmxInt8.cs`). The benchmark machine (Xeon, Sapphire Rapids) has
      AMX-INT8 and upstream's XNNPACK runs AMX kernels on it (`qs8-qc8w-gemm-16x64c4-avx512amx`,
      `qd8-f32-qc8w-gemm-16x64c4-avx512amx`); .NET 11 has no AMX intrinsics, so a native micro-kernel
      (`tools/amx/amx_gemm.s`, 32x32 block: 2 A x 2 B tiles, TDPBUSD; bytes emitted by `tools/amx/gen_amx.py`) is
      mapped executable and called through a function pointer on Linux x64 after arch_prctl(ARCH_REQ_XCOMP_PERM)
      (`LITERT_DISABLE_AMX=1` turns it off). Weights pack with K padded to 64 and an even panel count (the panel
      layout is AMX's B layout); C tiles land in the epilogues' acc layout, so outputs stay bit-exact. Tests:
      `AmxTests` (scalar == AMX on M / N / K tails, threaded), `Int8GemmTilesAgree` with the Amx tile, all
      quantized goldens. Interleaved T=1 vs XNNPACK: h_densenet121 1.82 vs 1.24 ms (was 2.1), h_resnet50 1.99 vs
      1.78 (was 2.5), q_resnet50 2.02 vs 1.66, q_densenet121 1.19 vs 1.09, transformer_int8 7.2 vs 9.8
- [x] Hybrid input quantization (BatchQuantizeFloats): one fused min / max pass and a vector
      round-half-away-from-zero via trunc(x + copysign(0.49999997, x)) (exact; `HybridQuantizeTests` checks .5 ties):
      65k floats 31 -> 12 us. Interleaved T=1 vs XNNPACK: h_resnet50 1.69 vs 1.89 ms, h_densenet121 1.36 vs 1.21,
      h_efficientnet_b0 2.22 vs 1.92, h_mobilenet_v3_small 0.58 vs 0.41
- [x] Hybrid DEPTHWISE_CONV_2D: input pairs (x[ix], x[ix + dw]) built once per image on a zero-padded row (no
      per-output permutes, no edge path), 4 outputs per pass with independent accumulators, channel group outermost
      (L1-resident rows). h_efficientnet_b0 depthwise total 856 -> ~360 us
- [x] Float LOGISTIC (512-bit): vscalefps for pldexp_fast (exact in the unmasked domain), reciprocal estimate + Newton
      step for e / (1 + e), raw vminps; 221k elements 120 -> 75 us
- [x] AMX kernel: several panel pairs per call (one tile configuration), K <= 64 as one partial K block (no padding
      to 64: a 1x1 conv with 16 input channels no longer does 4x the work)
- [x] Float GEMM narrow path for 8 < N <= 16 on 512-bit (the 32-wide panels wasted half of every FMA)
- [x] Multithreaded cache locality: the worker pool assigns tasks statically (participant w runs tasks
      [w·n/P, (w+1)·n/P), then steals unclaimed ones) and the float GEMM sweeps row-block-major when threaded, so an
      op's output rows stay in the L2 of the core that consumes them next (the expand 1x1 conv used to write column
      slices of every row, and the following depthwise read them from other cores). MobileNetV2 T=4 in-order 3.0 ->
      2.26 ms; interleaved T=4 vs XNNPACK: mobilenet_v2 2.49 vs 1.98 (was 3.37 vs 2.13), f_resnet50 3.38 vs 3.32,
      f_densenet121 2.98 vs 2.84, transformer 3.76 vs 3.01
- [x] Grouped hybrid CONV_2D with one input / output channel per group (ConvNeXt's 7x7 depthwise layers) runs on
      the vectorized hybrid depthwise kernel (filter transposed once; the reference's (acc · pcs) · sf float order,
      bit-identical: `HybridGroupedConvDepthwiseMatchesReference`) instead of the serial reference loop; the hybrid
      depthwise kernel splits channel blocks across threads. h_convnext_tiny T=1 18.6 -> 2.9 ms (XNNPACK 37.3)
- [x] CONCATENATION splits outer rows across threads (same static row assignment as the surrounding ops; golden
      `concat_channels_large`); float elementwise / broadcast threading threshold lowered 64K -> 16K elements
      (DenseNet's per-channel BN MUL on 16x16x192 ran single-threaded). f_densenet121 T=4 ~1.0-1.1x XNNPACK
      (within this host's noise; in-order the MULs still cost ~3x their isolated time from cross-core reads)
- [x] Float GEMM narrow paths (N <= 16): row pointers + `la` / `2·la` offsets so every broadcast is one addressing
      mode (indexing by i · lda made the JIT recompute 16 offsets per k: ~35 extra integer µops per 16 FMAs);
      vmaskmovps stores for N < 8. 1024x16x32 87 -> ~120-160 GFLOP/s; MobileNetV2's 112x112 32->16 conv 196 -> 116 us
- [x] Float 3x3 depthwise: rows touching the top / bottom padding run the fast row kernel against a shared zero row
      (`DepthwiseConvKernel.ZeroRow`) instead of the generic loop; edge and remainder outputs use one FMA chain per
      filter row. MobileNetV2 depthwise total 1062 -> 928 us; interleaved: mobilenet_v2 T=1 1.06x (was 1.10x),
      f_densenet121 T=4 0.96x
- [x] Float GEMM tail panel: on AVX-512 the last panel is packed 16 wide when at most 16 columns remain
      (`PackedMatrix.TailWidth`, 8 x 16 `Kernel8x16`), and N <= 8 packs 8 wide (XNNPACK's AVX-512 f32 GEMMs use
      16-wide panels); an N = 40 layer computed 64 columns. `ForceWide` now applies at pack time. Interleaved:
      mobilenet_v2 T=1 0.99x, f_efficientnet_b0 0.96x, transformer 1.04x / T=4 1.10x
- [x] Worker pool: per-participant task ranges on separate cache lines (own range first, then stealing) instead of
      a shared claim-flag array; fork-join with 16 no-op tasks ~3.5 -> ~2.9 us (4 tasks ~1.9 us). No measurable
      end-to-end change on this host
- [x] int8 paired depthwise: remainder outputs (outW % 4) run 3 or 2 at a time, or as two chains (even / odd filter
      rows) for a single one, instead of one dependent vpdpwssd chain each (integer sums: still bit-exact). Small
      images: 3x3x1152 5x5 24.3 -> 13.6 us, 6x6x672 5x5 31.9 -> 27.4 us (best of 3)
- [x] int8 fp32 MUL: when no scaled product can overflow the int32 conversion (65025 · |scale| < 2^30), the float
      clamp becomes saturating packs + an int16 saturating output-offset add + an int8 clamp (same integers: the bounds
      are integers). 48x48x96 swish MUL 21.2 -> 19.0 us. `Int8MulFp32VectorMatchesScalar` checks both forms bit-exact
      against `Requantize.Fp32Scalar`
- [x] XNNPACK's qs8 fp32 AVX-512 epilogue (`Requantize.StoreFp32x4`): float min only, saturating packs, zero point as
      saturating int16, one int8 max, four 16-lane accumulators per pack; used by the int8 GEMM output stage (full
      16-column tiles) and the paired int8 depthwise (four outputs). Same integers as the float clamp. q_efficientnet_b0
      convs 317 -> 260 us (48x48 16->96 expand 48 -> 31 us); interleaved q_efficientnet_b0 T=1 1.19x -> 1.14x,
      mobilenet_v2_int8 T=1 0.92x
- [x] int8 paired depthwise: eight outputs per step (eight vpdpwssd chains; four were latency-bound on 3x3 layers):
      56x56x144 3x3 274 -> ~193 us, 112x112x32 254 -> ~171-235 us (noisy). Processing channel-block groups outermost (to
      keep the ring in L1) made no consistent difference and was dropped
- Spot check after the int8 epilogue / depthwise changes (interleaved, best of 3; this host currently swings 1.05-1.44 ms
  on q_efficientnet_b0 for the same binary): T=1 transformer 1.01x, mobilenet_v2_int8 0.90x, f_mobilenet_v3_small 1.15x,
  q_efficientnet_b0 1.06-1.14x; T=4 f_densenet121 1.00x, f_efficientnet_b0 1.01x, q_efficientnet_b0 1.11x,
  h_mobilenet_v3_small 1.12x, mobilenet_v2_int8 1.17x (faster than XNNPACK at T=1, so its T=4 gap is scaling: isolated
  T=4 layers sum to 0.97 ms, in order 1.31 ms)
- [x] Float stem conv (DirectSmallC) with at most 16 channels left: eight pixels x 16 channels per step instead of
      32-channel blocks half on padding (224x224x3 -> 16: 175 -> 98 us, XNNPACK 114). Float depthwise RowAny: pixels
      without a full four-pixel interior run go one at a time across four 16-channel blocks (independent FMA chains)
      instead of one latency-bound chain per block (6x6x240 5x5 dominated MobileNetV3's depthwise). Interleaved:
      f_mobilenet_v3_small T=1 1.16x -> 0.90x, T=4 0.80x; f_efficientnet_b0 T=1 1.00x, T=4 0.93x; h_mobilenet_v3_small
      T=1 0.92x, T=4 1.07x. Goldens `conv2d_stem_c3to16`, `conv2d_stem_c3to13`; small-map cases in
      FloatDepthwiseMatchesReference
- [x] int8 MUL(x, LOGISTIC(x)) / MUL(x, TANH(x)) as one 256-entry table (`Subgraph.FuseInt8Luts`, port of XNNPACK's
      `rewrite_subgraph_for_unary_lut`, ynnpack/subgraph/fusion_lut.h): found with single-layer int8 models timed against
      XNNPACK (`qlayers`): every depthwise / conv layer of q_efficientnet_b0 was already 0.6-0.86x XNNPACK, but the
      swish pair (LOGISTIC + MUL) was 23 vs 4 us. The table is the MUL kernel run on all 256 x with the activation's own
      table, so outputs are the same bytes (`LutFusionTests`: every q_ golden fused vs unfused, both requantization
      modes). Interleaved q_efficientnet_b0: T=1 1.14x -> 0.99x, T=4 1.16x -> 0.93x
- [x] Worker pool join without shared counters: each worker publishes the generation it finished in its own padded
      slot and the generation flag has its own cache line (idle workers polled it on the line every finishing worker
      decremented); the caller polls with single pauses instead of SpinWait.SpinOnce (which escalates to
      Thread.Yield / Sleep(0)). Empty 4-thread fork-join 1.9-2.7 -> ~1.6 us; mobilenet_v2_int8 T=4 1.29x -> 1.10x
- [x] Float reductions over the innermost axes (layer-norm MEAN) split rows across threads (they ran on the caller
      and pulled the rows the previous row-split op left in the other cores' caches: 1.2 us at T=1, 3.4-7.7 us at
      T=4); TRANSPOSE whose output's second-innermost axis is the input's contiguous one (attention K^T, [B,T,H,D] ->
      [B,H,D,T]) as a blocked batched 2-D transpose instead of a strided gather (17 -> 13 us at T=4; T=1 24 -> 17 us).
      `TransposeTests` checks every rank-3 / rank-4 permutation. transformer T=4 1.11x -> 0.99x
- Full interleaved rerun after these changes (best of 3, ratio C# / XNNPACK; rechecked outliers in parentheses):
  T=1: every model at or below 1.05x (f_efficientnet_b0 1.00x, transformer 1.05x, mobilenet_v2 1.03x; the rest
  0.05-0.98x). T=4: 18 of 23 within 5% before the reduction / transpose change; transformer then 0.99x. Still behind
  at T=4: mobilenet_v2_int8 1.10-1.29x (the port's own time swings 1.20-1.46 ms run to run here, XNNPACK 1.08-1.12),
  h_mobilenet_v3_small 1.08-1.12x, mobilenet_v2 1.07-1.09x, h_nasnet_mobile 1.04-1.07x. Isolated T=4 layers of
  mobilenet_v2_int8 sum to 0.94 ms (below XNNPACK's whole model); the rest is running them in sequence (data moving
  between cores) and fork-join. Two tasks per thread for the channel-split int8 depthwise (to rebalance under VM
  scheduling noise) was slower and dropped
- [x] int8 paired depthwise: channel split only when the map has fewer rows than threads (the pointwise convs around
      it split rows; a channel split made each core read most of its input from the others): T=4 q_mobilenet_v1_u8
      ~1.70 -> ~1.49 ms (0.52x XNNPACK), mobilenet_v2_int8 ~4% (1.16x, still behind), q_efficientnet_b0 /
      q_mobilenet_v3_small unchanged
- [x] Hybrid depthwise: the int16 / pair passes over the input and the taps split by rows across threads (both
      passes ran on the caller and the taps split channel blocks, so every core read rows the others wrote).
      Interleaved T=4: h_nasnet_mobile 1.04-1.07x -> 0.88x, h_efficientnet_b0 0.97x -> 0.83x; h_mobilenet_v3_small
      still 1.10x. HybridDepthwiseVectorMatchesReference also checks 4 threads == 1 thread bit for bit
- [x] Hybrid conv / depthwise input quantization (one QuantizeRow over the whole image, on the caller) split across
      threads for inputs of 64K+ values: per-chunk min / max, then each chunk quantized with the whole range
      (`HybridQuantizeThreadTests`: same bytes, scale and zero point). A/B at T=4: h_resnet50 ~1.14 -> ~1.03 ms;
      h_densenet121 / h_mobilenet_v3_small within noise (a 16K threshold slowed h_mobilenet_v3_small)
- Investigated, not adopted: int8 depthwise on small maps (6x6x672, 3x3x1152 with 5x5 filters): pixel-major across
  eight channel blocks (more vpdpwssd chains), channel-block groups outermost to keep the ring in L1, both no faster
  (~1 ns per vpdpwssd either way); these layers are already faster than XNNPACK's
- Investigated, not adopted: splitting threaded GEMMs by weight panels when W > A + C (f_densenet121 T=4 slightly
  worse), pinning workers to CPUs (inconclusive within noise). Measured: at T=4, MobileNetV2's layers cost ~1.9x their
  isolated time in sequence (isolated sum 1.33 ms, in order 2.5 ms) and DenseNet121's convs 2.3x, from activations /
  weights moving between cores and from L3; f_mobilenet_v3_small T=1 nodes ~2x (cold weights)
- Interleaved T=1 vs XNNPACK after these: h_efficientnet_b0 1.93 vs 1.99 ms, h_densenet121 1.39 vs 1.56,
  f_efficientnet_b0 2.44 vs 2.55, h_resnet50 1.69 vs 1.89; still behind: h_mobilenet_v3_small 0.60 vs 0.30,
  mobilenet_v2_int8 4.4 vs 2.7, q_resnet50 2.0 vs 1.7
- [x] Default int8 requantization switched to XNNPACK's fp32 scheme (decision: match upstream's default CPU path
      rather than the builtin kernels). `Requantize.StageFp32` / `Fp32Scalar`: `cvt_rne(clamp((float)(acc + bias) ·
      scale, min − zp, max − zp)) + zp` with scale = s_in · s_w[c] / s_out computed in float, as XNNPACK does; used
      by the int8 GEMM output stage (CONV_2D incl. AMX, FULLY_CONNECTED per-tensor and per-channel) and every int8
      DEPTHWISE_CONV_2D path (paired, RowsVec, RowsVec256, generic, scalar). Exact mode
      (`InterpreterOptions.ExactRequantization`, `LITERT_EXACT_REQUANTIZATION=1`) keeps the bit-exact
      fixed-point stage. Golden tests: `MatchesUpstream*` run in exact mode (bit-exact, as before);
      `FastRequantizationMatchesUpstream` runs the default mode against the builtin outputs (one step per op) and
      against `output_xnnpack_*` (new, recorded by `tools/golden/add_xnnpack_outputs.py` with OpResolverType.AUTO):
      every case whose quantized ops are only conv / depthwise / FC (incl. q_e2e_mobilenet_v2, where XNNPACK and
      the builtin kernels differ by 7 steps) now matches XNNPACK exactly. `GemmFp32StageMatchesFormula` checks the
      stage on every tile and tier, with .5 ties. mobilenet_v2_int8 T=1 4.2 -> 3.0 ms (XNNPACK 2.75)
- [x] int8 MUL: XNNPACK's `qs8-vmul` minmax-fp32 scheme by default (`QuantArithParams.Fp32`, scale =
      (s1 · s2) / s_out in float; products formed with vpmullw / vpmulhw like XNNPACK's mul16 kernels, 32 per step;
      channel-broadcast rows in one loop). New golden `q_mul_swish_se` (EfficientNet's swish and squeeze-excite MULs,
      int8 output) matches XNNPACK exactly. q_efficientnet_b0 T=1 1.93 -> 1.23 ms (XNNPACK 1.05): MUL 648 -> ~200 us
- [x] int8 ADD / SUB: XNNPACK's `qs8-vadd` integer scheme by default (port of `xnn_init_qs8_add_minmax_scalar_params`:
      21-bit multipliers from the float scale ratios, zero points folded into a rounding bias, one arithmetic shift;
      SUB negates the second scale like XNNPACK's subtract; ratios XNNPACK rejects keep the builtin path). New
      golden `q_add_sub_residual` (residual, ReLU-fused, channel-broadcast ADD and SUB, int8 output) matches XNNPACK
      exactly. On random inputs XNNPACK's and the builtin ADD agree (16k of 16k elements), so the gain is speed:
      mobilenet_v2_int8 ADD 113 -> 34 us
- [x] int8 paired depthwise: tasks split the 16-channel blocks instead of the output rows when that gives the
      shorter critical path (few rows: 14x14 / 7x7 layers, where row tasks were uneven and each rebuilt ring - 1
      input rows). mobilenet_v2_int8 T=4 depthwise node sum 616 -> 511 us
- [x] Float BATCH_MATMUL with many small matrices (attention heads): whole batches per task, each with its own
      packed RHS and a single-threaded GEMM (was: serial RHS pack + a tiny fork-join GEMM per batch, slower at T=4
      than T=1). New golden `batch_matmul_adj_x` (adj_x, 6 batches). transformer T=4 BATCH_MATMUL 644 -> 188 us
- [x] TRANSPOSE threaded over output rows (row-copy and strided paths); `TransposeThreadedMatchesIndexing` checks
      every rank-4 permutation. transformer T=4 TRANSPOSE 173 -> 64 us; transformer T=4 vs XNNPACK 4.11 vs 2.82 ms ->
      3.03 vs 2.81 ms
- [x] AMX GEMM: LDTILECFG once per GEMM call and thread (and when the block row count changes), one TILERELEASE
      at the end (`amx_release` entry in `tools/amx/amx_gemm.s`), instead of both around every 32-row block; block
      epilogues run one block behind the AMX calls. Single 1x1 layers T=1: 56x56 144 -> 24 97 -> 61 us, 56x56
      24 -> 144 130 -> 112 us (XNNPACK 38 / 79)
- [x] AMX kernel called through `delegate* unmanaged[SuppressGCTransition]` (the kernel never blocks or calls back):
      the managed / native transition per 32-row block cost about as much as the block's TDPBUSDs. GEMM T=1:
      3136x24x144 52 -> 35 us, 3136x144x24 157 -> 92 us, 12544x96x16 306 -> 173 us; mobilenet_v2_int8 vs XNNPACK
      1.10x / 1.26x -> 1.02x / 1.07x
- [x] Hybrid CONV_2D (non-1x1) builds its im2col rows inside the GEMM tasks (QuantConv.Im2ColA on the quantized image,
      no flip) instead of serially before the GEMM. h_resnet50 T=4 per node: 7x7 stem 67 -> 29 us, 3x3 64->64
      22 -> 13 us; vs XNNPACK T=4: h_resnet50 1.20x -> 0.94x, h_nasnet_mobile 1.21x -> 1.05x
- [ ] AMX GEMM on small N / low K: still ~1.5x XNNPACK on those layers (and 2.5x at T=4); the kernel reloads A tiles
      for every panel pair and K pads to 64; the epilogue costs ~8 cycles per 16 outputs (XNNPACK packs 4 vectors
      with vpackssdw / vpacksswb)
- [x] Float 3x3 depthwise rows: interior outputs four at a time with independent FMA chains starting from the bias
      (one chain of 9 FMAs was latency-bound), stride 1 / 2 loading each input pixel once per filter row (6 / 9 loads
      per row of 4 outputs instead of 12), clamp with vmaxps / vminps operand order that keeps std::max / std::min
      NaN semantics. New `FloatDepthwiseMatchesReference` (no randomized test covered float depthwise before). Single
      layers T=1 vs XNNPACK: 112x112x32 186 -> 141 us (129), 56x56x144 200 -> 149 us (134), 112x112x96 s2 251 -> 242
      us (184; reads a 4.8 MB input)
- [x] Float GEMM: panel-major tile order only when the packed weights are large (> 256 KB); small-K / small-N layers
      now sweep row-major, writing C sequentially (was: 128-byte column slices of every row, three passes over a
      4.8 MB output). Clamp with vmaxps / vminps (std:: semantics). 12544 x 96 x 16 GEMM 522 -> 330 us; single
      112x112 16 -> 96 1x1 conv 420 -> 234 us (XNNPACK 255-344); mobilenet_v2 T=1 vs XNNPACK 1.13x -> 1.01x
- [x] Float CONV_2D with <= 4 input channels (image stems): direct kernel (`DirectSmallC` in Conv.cs), four output
      pixels x 32 channels per step from weights repacked [tap, oc], no im2col buffer; `DirectSmallChannelConvMatchesReference`
      checks it. 224x224x3 -> 32 3x3 s2 T=1: 309 -> 175 us (XNNPACK 169)
- [x] Float depthwise rows of any filter size (and the partial top / bottom rows of 3x3): `RowAny`, interior outputs four
      at a time with independent FMA chains (was one latency-bound chain per output in the generic loop). 28x28x240
      5x5 T=1: ~400 -> 146 us (XNNPACK 145); f_efficientnet_b0 T=1 1.15x -> 1.06x
- [x] XNNPACK arithmetic for int8 / uint8 MEAN and SUM, LEAKY_RELU and int8 TRANSPOSE_CONV (2026-12-25), each where
      the delegate takes the node: MEAN / SUM (VisitReduceNode, constant axes) = reduce-nd's raw int32 sums through
      the reference int32 -> qs8 / qu8 convert with scale (s_in / s_out) · (1 / N) and y_zp = zp_out − (N · zp_in) ·
      scale, nearbyint (`QuantMean.XnnStage`); LEAKY_RELU = xnn_init_qs8 / qu8_lrelu_scalar_params' Q8 multipliers and
      the vlrelu kernels' (x − zp_in) · m + 128 >> 8, as a 256-entry table, within the delegate's scale-ratio checks;
      TRANSPOSE_CONV = exact int32 sums requantized in fp32 (deconvolution-nhwc's s_in · s_w[c] / s_out,
      `Requantize.Fp32Scalar`). Goldens `xnn_q8_*` (`tools/golden/make_xnn_q8_golden.py`; uint8 ones too, which the
      delegate takes) plus q_mean_spatial / q_add_mul_mean / q_leaky_relu / q_transpose_conv match `output_xnnpack_0`
      bit for bit (`XnnpackQuantizedKernelsAreBitExact`). AVERAGE_POOL_2D needs nothing: the delegate takes it only for
      float tensors (VisitAveragePool2DNode checks CheckTensorFloatType), so upstream runs int8 pooling builtin.
      Exact-mode fixes found on the way (upstream's x86 builds compile the NEON paths through NEON_2_SSE): MEAN of a
      keep_dims 4-D int8 / uint8 tensor over {1, 2} is optimized_integer_ops::Mean (float bias, s_in / (H·W·s_out)
      multiplier, 16-channel NEON blocks per depth task rounding half up: `QuantMean.TryMean4D`, task split by thread
      count like upstream); uint8 SUM is optimized_ops::QuantizedMeanOrSum's float stage; int8 TRANSPOSE_CONV's
      optimized_ops::Quantize rounds the first outC / 8 · 8 channels the NEON way
- [x] XNNPACK arithmetic for uint8 CONV_2D / DEPTHWISE_CONV_2D / FULLY_CONNECTED / ADD / SUB / MUL and the int8 / uint8
      LOGISTIC / TANH / int8 ELU tables (2026-12-25), each checked to be taken by the wheel's delegate (single-op models,
      DELEGATE node; QU8 is enabled in its build):
      - uint8 convolutions / FC: XNNPACK's x86 qu8 GEMM / IGEMM / DWCONV configs are all minmax-fp32
        (xnn_init_qu8_conv_minmax_fp32_scalar_params): exact int32 sums, (float)acc · (s_in · s_w / s_out in float),
        min(·, max − zp), vcvtps2dq, + zp, saturating packs, max(·, min): `Requantize.StageFp32`, as for int8. The port
        sets the fp32 scales for uint8 too (`UInt8RequantEpilogue.ApplyFp32`, the uint8 depthwise paired / reference
        paths); uint8 -> int16 FULLY_CONNECTED is not delegated and keeps the builtin kernel.
      - Output ranges in default mode come from the delegate's float activation bounds quantized like
        xnn_qs8 / qu8_quantize (`lrintf(clamp(v / scale + zp))`: `KernelUtil.XnnActivationRangeQuantized`) for int8 and
        uint8 CONV_2D / DEPTHWISE_CONV_2D / FULLY_CONNECTED / ADD / SUB / MUL (binary ops: the subgraph's separate clamp
        node, xnn_init_qs8 / qu8_clamp_scalar_params). Differs from CalculateActivationRangeQuantized only on ties.
      - uint8 ADD / SUB: xnn_init_qu8_add_minmax_scalar_params is the qs8 formula (`TrySetXnnAdd`), MUL: qu8-vmul fp32
        (product scale in [2^-16, 2^8) like the delegate's CheckTensorsInputProductOutputScale; now also checked for
        int8). New `QuantArith.EvalUInt8Xnn`: 16 / 8 lanes, coalesced broadcasts as rows (each operand a run or a
        repeated value), threads for large tensors. Was the element-by-element reference loop: [1,64,64,64] T=1 ADD
        5405 -> 49 us, ADD with a channel broadcast 5427 -> 78 us, MUL 3594 -> 66 us, MUL broadcast 3570 -> 88 us
        (XNNPACK 67 / 81 / 84 / 95).
      - LOGISTIC / TANH (int8 / uint8) and ELU (int8): no quantized micro-kernel, so the operator builds a table by
        running the reference unary kernel on the 256 values (init_lut_op_with_config / unary_ukernel_quantized):
        x = ((float)q − zp) · s, SigmoidOp (double exp, e / (1 + e), ±100 saturation) / std::tanh (tanhf) / ELUOp
        (expm1f, alpha 1), then nearbyint(y · (1 / s_out) + zp) saturated (`QuantActivations.PopulateXnnLut`). expm1f
        is the C runtime's (`MathUtil.CrtExpm1`, libm / ucrtbase / libSystem export; .NET has no expm1). Checked
        against the wheel on 15360 table entries of random scale configurations (Python with libm via ctypes): 0
        mismatches. LOGISTIC / TANH tables equal the builtin ones on all of them (ties are rare); ELU differs (exp − 1
        and round-half-away in the builtin table).
      - q_uint8_ops was 3 steps off XNNPACK because its uint8 depthwise / convolutions requantized with the builtin
        multiplier; the 251 on output 5 was the builtin uint8 -> int16 FULLY_CONNECTED (not delegated in either
        runtime) amplifying those input differences. Now bit-exact with XNNPACK on every output.
      Goldens `xnn_q8_u8_*` / `xnn_q8_i8_*` (`tools/golden/make_xnn_q8_ops_golden.py`, recorded per the convention:
      output_0 = BUILTIN_REF, output_opt_0 = builtin optimized, output_xnnpack_0 = AUTO) and q_uint8_ops match XNNPACK bit
      for bit on every tier (`XnnpackQuantizedKernelsAreBitExact`). Exact mode is unchanged except where the new goldens
      showed it was not the reference kernel: uint8 FULLY_CONNECTED (uint8 or int16 output) now rescales like
      reference_ops::FullyConnected, round(acc · (double)s_in · s_w / s_out) half away (it used the multiplier, which is
      the optimized kernel's). q_mobilenet_v1_u8 (median of 9 interleaved rounds): T=1 8057 -> 7229 us, T=4 3215 ->
      3061 us (XNNPACK 17708 / 6136).
- [x] int4 / int2 filters on int8 CONV_2D / DEPTHWISE_CONV_2D (2026-12-25): the delegate does not take them (VisitConv2DNode
      / VisitDepthwiseConv2DNode reject input / filter type mismatches; the q_conv_int4 model has no DELEGATE node), so
      upstream's default path is the builtin optimized kernel. The default mode used XNNPACK's fp32 requantization for
      them (q_conv_int4 output 0: 2 elements one step off) and the qd8 CONV_2D for the hybrid int4 convolution; now
      `PackedDispatch.UnpackedFilter` keeps the builtin arithmetic: CONV_2D the exact stage, hybrid CONV_2D the builtin
      hybrid kernel, DEPTHWISE_CONV_2D optimized_integer_ops::DepthwiseConvPerChannel's optimized_ops::Quantize (NEON_2_SSE:
      vqrdmulh then a half-up rounding shift for the first outC / 8 · 8 channels, MultiplyByQuantizedMultiplier for the
      rest; `QuantDepthwise.Data.NeonChannels`, per-lane Requantize.Params without the half-away correction in the paired
      path). Goldens `xnn_q8_i8_dw_int4_*` (dm 1 / 2, 20 / 40 / 6 channels) and q_conv_int4 outputs 0 and 2 now match
      upstream's default path bit for bit.
- [x] int8 CONV_2D with int4 filters (not delegated) requantizes like upstream's builtin optimized kernel (2026-12-25):
      optimized_integer_ops::ConvPerChannel reaches ruy through cpu_backend_gemm, whose x86 kernels
      (kernel_avx512.cc / kernel_avx2_fma.cc at the pinned ruy) compute t = ((acc << ls) · m + 2^30) >> 31 and a
      half-up rounding shift (with an overflow value that the combined shift also gives), where reference_ops rounds
      the second stage half away from zero. `RuyRequantEpilogue` (default mode; exact mode and grouped convolutions,
      which run reference_integer_ops upstream, keep the reference stage), vectorized as one 64-bit shift
      (`Requantize.ApplyRuy`). Goldens `xnn_q8_i8_conv_int4_*` (`make_xnn_q8_ops_golden.py`: 3x3, 1x1, stride 2,
      power-of-two scales for many ties, a grouped one) match upstream's default path bit for bit (dropping the ruy
      stage fails 3 of them); `RuyRequantTests` checks the vector path (wrapping left shifts, right shifts to 31, the
      overflow branch) against the scalar one. [1,56,56,64] -> 64 int4 (us, before / after, upstream builtin): 3x3
      T=1 837 / 829 (2910), T=4 344 / 265 (1193); 1x1 T=1 153 / 144 (355), T=4 46 / 41 (126).
      Not covered: a single output pixel (cpu_backend_gemm's CustomGemv, NEON_2_SSE on x86).
- [x] Hybrid TRANSPOSE_CONV (float input, int8 filter; 2026-12-25; was unsupported). Default mode, where the delegate
      takes it (VisitTransposeConvNode, dynamically_quantized: static output shape / filter / bias, int8 per-tensor or
      dimension-0 scales with zero points 0, an activation it can express, CalculateTransposeConvPaddings: VALID kernel
      within the output, SAME strides no larger than the kernel; `TransposeConvKernel.XnnTakes`, now also applied to the
      int8 node's fp32 path): XNNPACK's qd8-f32-qc8w deconvolution, i.e. one qdint8 parameter set per batch image
      (`Qd8.QuantizeImage`), exact int32 sums Σ (q − zp)·w through the int8 TransposeConvV2 GEMM + scatter, and
      fma(float(Σ) · inv_scale, filter_scale[c], bias[c]) clamped. Otherwise (and in exact mode) transpose_conv.cc
      EvalHybrid: AsymmetricQuantizeFloats per image and reference_ops::HybridTransposeConv's float scatter. Goldens
      `xnn_qd8_tconv_*` (`tools/golden/make_xnn_qd8_tconv_golden.py`: SAME / VALID, strides 1-3, batches, per-tensor,
      no bias, activations) match `output_xnnpack_0` bit for bit on the AVX-512 / AVX2 tiers (AVX / SSE: mul + add like
      XNNPACK's sse41 kernels, float tolerance); `*_builtin` (SAME, stride 3 > kernel 2,
      checked not delegated) matches upstream's builtin kernel bit for bit on every tier since EvalHybrid quantizes
      like NeonAsymmetricQuantizeFloats (see below). `RawInt32Epilogue` stores full
      16-column int32 panels with one vector add (the per-element switch was most of the int8 TransposeConvV2's time).
      [1,32,32,64] -> 32 channels, 3x3 stride 2, T=1: 388 us (XNNPACK 336-348), T=4: 357 us (XNNPACK 130: the port's
      scatter and epilogue are single-threaded).
- [x] TRANSPOSE_CONV col2im threaded (2026-12-25, `Kernels/Ops/TransposeConvScatter.cs`; float, int8 and the
      delegated hybrid path): each output row gathers the col taps that land in it (input rows ascending, then input
      columns ascending: every output element receives its taps in upstream's Col2im order, so float sums are
      unchanged) and runs its epilogue (bias + clamp, fp32 / fixed-point requantization, qd8) in the same task; rows run
      in parallel (2 tasks per thread). The int8 epilogue no longer divides a 64-bit index per element and requantizes
      16 / 8 lanes at a time (`Requantize.StageFp32`); int8 accumulators are one image of native scratch. Reference:
      `ForceReference` runs the input-order scatter on one thread and the scalar epilogue;
      `TransposeConvThreadedScatterMatchesReference` checks every TRANSPOSE_CONV golden at T=4 with the threaded path
      forced, bit for bit (reversing the input-row order fails the float cases). [1,32,32,64] -> 32, 3x3 stride 2
      (medians, interleaved, XNNPACK in brackets): T=1 float 848 -> 577 us (936), int8 2480 -> 378 (331), hybrid
      411 -> 414 (333); T=4 float 623 -> 197 (365), int8 3001 -> 149 (138), hybrid 379 -> 160 (218).
- [x] Not delegated hybrid TRANSPOSE_CONV bit-exact with the builtin kernel (2026-12-25): the last-bit differences
      (570 / 3456 values, up to 2.4e-6) were not the accumulation order (the wheel's
      reference_ops::HybridTransposeConv disassembles to cvtsi2ss, mulss scale[c], mulss scaling_factor, addss, i.e.
      the repository's order) but the input quantization: x86 builds define USE_NEON (neon_check.h, SSE4.1 +
      NEON_2_SSE), so tensor_utils::AsymmetricQuantizeFloats is NeonAsymmetricQuantizeFloats, whose range
      rmax − rmin is a float subtraction (a scaling factor one ulp off the portable one), whose reciprocal is
      (float)(1.0 / scale) and which rounds the first size / 8 · 8 values as trunc(v · inv ± 0.5) in float before
      adding the offset. Ported as `HybridUtil.QuantizeRowNeonAsymmetric` (now `HybridUtil.QuantizeRow`, see below),
      used by TRANSPOSE_CONV EvalHybrid (exact mode and not delegated nodes); `xnn_qd8_tconv_s3_same_k2_c20_oc16_builtin` is now in the bit-exact set (the portable
      quantizer fails it).
- [x] Every hybrid op quantizes its inputs like upstream's x86 builds (2026-12-25): sse_tensor_utils.h dispatches
      SymmetricQuantizeFloats (both overloads) and AsymmetricQuantizeFloats with NEON_OR_PORTABLE, so every
      tensor_utils:: / BatchQuantizeFloats caller runs NeonSymmetricQuantizeFloats / NeonAsymmetricQuantizeFloats:
      hybrid CONV_2D (EvalHybrid: symmetric per image; EvalHybridPerChannel incl. grouped: asymmetric), DEPTHWISE_CONV_2D
      (EvalHybridPerChannel), FULLY_CONNECTED (EvalHybridDense incl. its threaded helper, sparse EvalHybrid,
      EvalBlockwise4Bit), BATCH_MATMUL, TRANSPOSE_CONV, LSTM / bidirectional LSTM (lstm_eval), RNN / sequence RNN /
      bidirectional RNN (kernel_utils RnnBatchStep) and SVDF. EMBEDDING_LOOKUP quantizes nothing. The one Portable
      caller, FULLY_CONNECTED's EvalBlockwiseFilter (PortableAsymmetricQuantizeFloats / QuantizeRowsSymmetric), keeps
      `HybridUtil.QuantizeRowPortable`. `HybridUtil.QuantizeRow` (all callers, single and threaded) now is the NEON
      form: the first size / 8 · 8 values round as trunc(v · inv ± 0.5) in float (the symmetric one differs from
      TfLiteRound only at v · inv = ±0.49999997), asymmetric adds the zero point after rounding, float range, inv =
      (float)(1.0 / scale); vectorized on AVX-512 and (new) AVX2, as is its min / max pass (AVX). Also found: the
      hybrid depthwise kernel (DepthwiseConvHybridGeneral, USE_NEON on x86) computes (acc · pcs) · sf for the first
      outC / 4 · 4 channels and (acc · sf) · pcs for the rest (the port used the latter everywhere;
      `HybridDepthwise.ChannelScaleFirstEnd`, now in the vector and the generic kernels, which are bit-identical:
      `HybridDepthwiseVectorMatchesReference`), and SVDF's time-weight dot products / rank sums are
      NeonVectorVectorDotProduct / NeonReductionSumVector (4 lane sums, mulps + addps; the port used
      TensorPrimitives.Dot; also the float weights_feature product, NeonMatrixBatchVectorMultiplyAccumulate).
      Goldens `exact_f32_hybrid_{fully_connected,conv,depthwise,batch_matmul,rnn_svdf}` and `hybrid_quant_lstm`
      (`tools/golden/make_hybrid_quant_golden.py`: rows with scale exactly 2^-6 and .5 ties, symmetric rows with
      ±0.49999997 · 2^-6, random rows; rows of 40 / 43 values) are bit-exact in exact mode on every tier at 1 and 4
      threads (the old quantizer: up to 306 values per output off, by up to 0.32; 27 of 28 outputs differ), as are now `hybrid_fc`,
      `hybrid_fc_zero_row`, `hybrid_conv`, `sparse_fc_hybrid`, `fc_int4_hybrid`, `fc_int4_blockwise`,
      `fc_blockwise_v2_drq`, `q_batch_matmul_mixed`, `embedding_lookup_quant`, `hybrid_svdf` and `svdf`
      (`GoldenTests.ExactBitExactCases`). `NeonQuantizeFloatsTests` checks QuantizeRow against a scalar
      transcription of the NEON functions (ties, ±0.49999997, NaN, tails, threaded). Extra goldens: hybrid ResNet50,
      DenseNet121, ConvNeXt and EfficientNet are now bit-exact in exact mode (the first two used to fail); hybrid
      NASNet still differed (its float CONV_2D / DEPTHWISE_CONV_2D layers were not bit-exact; fixed below).
      QuantizeRow speed (median ns, AVX-512): 1024 values 340 -> 288 (sym), 377 -> 335 (asym); 150528: 44.9 -> 44.1 us; AVX2 tier 4096 values 15.2 -> 1.4 us.
- [x] Float and hybrid RNN / LSTM families, float FULLY_CONNECTED, TANH bit-exact in exact mode (2026-12-25):
      * tensor_utils::ApplyTanhToVector / ApplySigmoidToVector are Eigen maps (`.tanh()` / `.logistic()`). The wheel is
        built for baseline SSE without FMA (its Eigen code is non-VEX movaps / mulps; the clamp constant in the binary is
        ptanh_float's non-FMA ±7.90738964): `EigenMath.TanhAssign` / `PTanh` port ptanh_float (Eigen's [9/8] rational,
        x + x³·p(x²) over q(x²); numext::tanh is the same function, so no head / tail split), checked bit for bit on
        65536 values against the wheel's TANH; LstmEvalFloat.ApplyActivationToVector now uses it and
        `EigenMath.LogisticAssign` (packetOp on the destination's 16-byte aligned packets) for every caller (LSTM,
        RNN, SVDF, hybrid FC, sparse / blockwise FC). Float TANH in exact mode: optimized_ops::Tanh (was .NET's tanh).
      * The hybrid LSTM gates live in a 64-byte aligned buffer laid out like EvalHybrid's scratch_buffer ([input,]
        cell, forget, output gate; batch-major steps at + b · n_cell; CalculateLstmOutputHybrid's scratch0 is the cell
        gate): the gates were a managed array, so the logistic's packet / scalar split moved with the GC's alignment
        (`hybrid_quant_lstm` passed at 1 thread and failed at 4).
      * Float RnnBatchStep: bias, then each MatrixBatchVectorMultiplyAccumulate is NeonMatrixBatchVectorMultiplyAccumulate
        (`RnnUtil.NeonMatVecAccumulate`: result += four lane sums added in order, then each tail product; eight rows
        side by side) — x86 builds have no __AVX2__, so not the Avx2 variant. Used in both modes (XNNPACK does not
        take RNNs).
      * Float lstm_eval MatrixBatchVectorMultiplyAccumulate and FULLY_CONNECTED (exact mode) run optimized_ops::
        FullyConnected as x86 builds do: cpu_backend_gemm without TFLITE_WITH_RUY is Eigen (the float custom GEMV is
        ruy-only), `Internal/Optimized/EigenGemm.cs`: one batch = general_matrix_vector_product<RowMajor> (one packet
        accumulator per row, predux (a0 + a2) + (a1 + a3), tail products, 0 + cc), a 1x1 result = dot (redux: two
        packet accumulators), one unit = the transposed GEMV, k + m + n < 20 = the coefficient-based product (redux per
        output, assigned), otherwise gebp (mr 8, nr 4 without FMA: rows in 8-groups, one 4-group, singles; a 4-row
        group × 4 columns splits even / odd depths below depth & ~7, a single row × 4 columns splits depth mod 4 below
        depth & ~3, everything else sums in depth order; depth blocks from evaluateProductBlockingSizesHeuristic with
        the L1 size Eigen reads from cpuid leaf 4: no split up to k = 680 with a 32 KiB L1, 1016 with 48 KiB), then
        BiasAndClamp / cwiseMin/Max. Rows / columns are split across threads (sums unchanged). The basic LSTM kernel
        (optimized_ops::LstmCell): the same FC, then its Eigen gate expressions, whose slice-vectorized assignment
        takes the logistic packetOp from each column's first 16-byte boundary of the destination (both modes).
      * Goldens `exact_f32_{tanh,fully_connected,rnn_act,hybrid_rnn_act,lstm_act,hybrid_lstm_act}`
        (`tools/golden/make_exact_rnn_lstm_golden.py`: tanh RNN / sequence RNN / bidirectional RNN with aux inputs,
        LSTM with peephole / projection / layer norm / CIFG / clips at 1-5 batches, sequence and bidirectional LSTM,
        basic LSTM; FC shapes for every GEMV / gebp / lazy-product case; the schema has no sigmoid fused activation,
        so sigmoid is the gates') are bit-exact on every tier at 1 and 4 threads, and so are now `rnn`,
        `sequence_rnn`, `bidirectional_rnn`, `hybrid_rnn`, `hybrid_bidirectional_rnn`, `lstm_batch1`, `lstm_last`,
        `lstm_seq`, `lstm_variants`, `lstm_basic`, `bidirectional_lstm`, `e2e_lstm`, `lstm_hybrid_batch1`,
        `hybrid_lstm_last`, `hybrid_lstm_seq`, `hybrid_bidirectional_lstm`, `hybrid_e2e_lstm`, `hybrid_quant_lstm`
        (was off by 2.4e-7), `while_keras_lstm_{last,relu,seq}`, `tanh`, `logistic`, `gelu_approx`
        (`GoldenTests.ExactBitExactCases`).
      * Approximate GELU in exact mode: reference_ops::Gelu's Eigen expression (`GeluApproxEigenOp`: ptanh_float, the
        expression's order); the erfc form is not ported (its Eigen erfc; ported since, see "HARD_SWISH and exact GELU"). With it and the float FC, LiteRT-LM's
        executor goldens (fake_gemma4 and test_lm prefill / decode, 12 greedy steps, top-20 logits) match upstream's
        builtin kernels exactly in exact mode (that test allows 5e-3 / 2e-2; the FC change alone moved fake_gemma4's
        step 11 from within 5e-3 to 6e-3, the GELU change fixed it).
        `EigenOrderTests` checks EigenGemm, PTanh and NeonMatVecAccumulate against scalar transcriptions (mutating
        a gebp pattern, the lazy-product threshold or predux fails the goldens). Of the 503 float goldens, 430 are now
        bit-exact in exact mode (the rest: convolutions, depthwise, transpose conv, GELU / ELU / hard-swish,
        resize, string ops and a few others not checked).
      * Speed (Sapphire Rapids host, medians): ApplyActivationToVector tanh 1024 values 4.4 -> 0.5 us, logistic
        5.1 -> 1.0 us (8192: 4.0 -> 7.1 us); float RnnBatchStep 64x64 17 -> 1.0 us, 256x128 x4 batches 60-160 -> 35
        us, 1024x512 240 -> 280 us. Exact-mode EigenGemm vs the port's GEMM: GEMV 4096x4096 2.8 ms (same), 1024x1024x64
        3.1 ms vs 1.2 ms, 64x576x3136 4.1 vs 2.0 ms (T=1). Default-mode FC / LSTM GEMMs are unchanged.
- [x] Float CONV_2D / DEPTHWISE_CONV_2D in exact mode as upstream's builtin kernels run with one thread (2026-12-25):
      * conv.cc: recommended_num_threads == 1 (and any dilation) disables the multithreaded Eigen kernel, so it runs
        kGenericOptimized: optimized_ops::Conv = im2col over the whole batch (zeros in the padding; DilatedIm2col) and
        cpu_backend_gemm of the filter [out_c, k] with the patches [k, pixels], i.e. Eigen's GEMM on x86 (`EigenGemm`,
        rows = output channels, columns = pixels of all images), then BiasAndClamp; grouped convolutions run kReference
        (reference_ops::Conv: per output, the in-image taps from 0 in (ky, kx, ic) order, + bias, clamp).
        `Conv.EvalFloatExact`; its own whole-batch im2col buffer.
      * depthwise_conv.cc: optimized_ops::DepthwiseConv (depthwiseconv_float.h DepthwiseConvImpl): the accumulator
        starts at the bias, each in-image filter row adds its in-image taps in filter_x order (vmlaq_f32 = mulps +
        addps), then max(min, min(max, acc)); threads only split rows. The exact-mode kernel (FMA chains, bias last)
        is replaced (`DepthwiseConvKernel.Rows`, four outputs side by side where all taps are inside).
      * With more threads upstream runs multithreaded_ops::Conv (Eigen's SpatialConvolution / tensor contraction on
        its thread pool: depth blocks of at most 320, block sizes and inner-dimension sharding from the thread count
        and Eigen's cost model). Not reproduced (port note): exact mode keeps the one-thread order for any thread
        count. make_golden.py records with the default thread count, so its conv goldens stay at the float
        tolerance.
      * Host dependence: gebp's depth block comes from the L1 size (cpuid), so upstream's own outputs differ between
        hosts for k > 680 (32 KiB L1, Cascade Lake) vs > 1016 (48 KiB, Sapphire Rapids): re-recorded on this
        Sapphire Rapids host, f_nasnet_mobile differs from the Cascade Lake recording in 546 / 1056 values,
        f_resnet50 1791 / 2048, f_densenet121 640 / 1024, f_convnext_tiny 709 / 768. Against the same-host
        recordings exact mode is bit-exact on f_nasnet_mobile, f_resnet50 and f_densenet121 at 1 and 4 threads
        (f_convnext_tiny: 1 value, its erfc GELU; f_mobilenet_v3_small: hard-swish; both fixed since). With the old
        recordings, h_nasnet_mobile now passes (MatchesUpstream and MultiThreaded): extra-golden failures 5 -> 3
        (only the int8 transformer).
      * Goldens `exact_f32_conv` / `exact_f32_depthwise` (`tools/golden/make_exact_conv_golden.py`, recorded with
        num_threads=1: 1x1, batches, stride 2, dilation, 5x5, groups, the coefficient-based product, k = 576;
        depthwise multipliers 1-4, dilation, stride 2, 7x7) are bit-exact on every tier at 1 and 4 threads.
      * `EigenGemm` speed: constant lhs panels are packed once (`EigenGemm.Workspace`), tiles of 16 rows × 64 columns
        in parallel, eight independent chains per panel, the tail rows (4-row group, singles) as 4-lane panels.
        Exact mode only (default mode unchanged), Sapphire Rapids, median us, before (FMA kernels, not faithful) ->
        after: f_nasnet_mobile T=1 23130 -> 45575, T=4 9625 -> 24933; f_resnet50 15852 -> 20916, 3484 -> 7745;
        f_densenet121 6226 -> 14765, 3495 -> 7369.
- [x] Integer TRANSPOSE_CONV as subconvolutions (2026-12-25, `Kernels/Ops/TransposeConvSubConv.cs`; int8 in both modes
      and the dynamically quantized hybrid path of default mode): output pixels with the same (y + pad) mod stride_h,
      (x + pad) mod stride_w take their taps from one sub-kernel (ky ≡ (y + pad) mod stride_h, kx likewise), so each
      phase is one GemmInt8 of its output pixels × (ky, kx descending, ic) against the packed sub-kernel, its epilogue
      (`SubConvEpilogue`: the fp32 / fixed-point int8 requantizations and qd8's fma) writing the output directly; no
      [in_pixels, taps · oc] int32 col buffer, no scatter. A rows are copies of input rows: the images are padded once
      per call with the zero point ((x + 128) form, margins from the taps' reach), so a tap row of nx taps is nx
      adjacent input pixels; phases without taps (stride > kernel) get the epilogue of zero sums. Integer sums, so
      bit-identical to the reference kernel (exact mode) and to XNNPACK (default): the int8 / qd8 goldens and
      `SimdTierTests.Int8TransposeConvGemmMatchesReference` / `TransposeConvThreadedScatterMatchesReference` (the
      reference scatter vs the subconvolutions at 4 threads) pass on every tier. All phases share one dispatch of
      bands of output rows (by phase, threads wrote the same cache lines: T=4 int8 76 -> 98 us), and the padded copy
      is built in parallel (serially it cost ~20 us at T=4). Port note: with AMX at one thread the old input-pixel
      GEMM (N = taps · oc: wide AMX tiles) plus scatter stays faster for int8 (185 vs 202 us) and is kept there; the
      hybrid path keeps it for ForceReference. [1,32,32,64] -> 32, 3x3 stride 2, Sapphire Rapids host, medians of 5
      interleaved runs (XNNPACK in brackets, it does not use AMX here): T=1 int8 197 -> 191 (639, same path), hybrid
      268 -> 213 (643); T=4 int8 76 -> 70 (236), hybrid 86 -> 86 (251); without AMX (LITERT_DISABLE_AMX=1, the VNNI
      kernels a Cascade Lake host runs): T=1 int8 239 -> 226, hybrid 284 -> 236; T=4 int8 73 -> 70, hybrid 95 -> 82.
      On this host the port is ~3x ahead of XNNPACK at both thread counts (the 15-25% gap was measured on Cascade
      Lake, not re-measurable here).
- [x] Extra goldens re-recorded on this host (2026-12-25): 4-core Intel Xeon Sapphire Rapids @ 2.1 GHz (AMX, 48 KiB
      L1d per core, lscpu), `tools/golden/record_extra_golden.py` over the models and inputs of the previous set (output_*
      = BUILTIN_WITHOUT_DEFAULT_DELEGATES / BUILTIN_REF for quantized models, output_opt_* = builtin optimized,
      output_xnnpack_* = AUTO for quantized and h_ models; BUILTIN_REF aborts on mobilenet_v2_int8 again). Before the
      HARD_SWISH / GELU work below, exact mode at 1 and 4 threads was bit-exact with it on 18 of 22 models: all q_ / int8
      ones, all h_ but h_mobilenet_v3_small (260 / 576 values off, hard-swish), f_densenet121, f_efficientnet_b0,
      f_nasnet_mobile, f_resnet50 and mobilenet_v2, not f_convnext_tiny (1 / 768, GELU), f_mobilenet_v3_small (528 / 576,
      hard-swish) or the float benchmark transformer (30654 / 32768, GELU); after it, all 22 are bit-exact at 1 and 4
      threads. The Golden filter passes except the known 3 int8 transformer failures (±1-step checks against
      upstream's optimized kernels, see "Validation status") on both this set and the Cascade Lake one, against
      which the f_ convolution models (L1-dependent gebp depth blocks) stay at the float tolerance.
- [x] HARD_SWISH and exact GELU bit-exact in exact mode (2026-12-25; op-by-op comparison of f_mobilenet_v3_small and
      f_convnext_tiny with upstream's builtin kernels, every intermediate tensor kept on both sides):
      * HARD_SWISH: optimized_ops::HardSwish's NEON loop (x86 builds: USE_NEON through NEON_2_SSE) rounds
        (x · 1/6) · min(6, max(0, x + 3)) for the first size / 4 · 4 values and the scalar tail's x · min(..) · 1/6 for
        the rest (`HardSwishNeonOp`; the port used the tail's order everywhere: 12624 / 36864 values off in the first
        layer).
      * GELU (approximate = false): reference_ops::Gelu's Eigen expression 0.5 · x · (x · -M_SQRT1_2).erfc() with
        generic_fast_erfc (clamp ±11, odd [11/0] polynomial for |x| ≤ 1, exp(-x²) · P(1/x²) / (x · Q(1/x²)) with
        twoprod_low by Veltkamp splitting and pexp_float otherwise, no FMA), packetOp on the aligned packets and the
        scalar operator (the same function with std::exp) on the head / tail (`EigenMath.GeluErfcAssign`; the port used
        a .NET erf). Checked on 2^21 values (uniform ±20 and log-uniform magnitudes) against the wheel: identical.
      * The layer-norm ops (MEAN, SQUARED_DIFFERENCE, SUB / SQUARE, ADD, RSQRT, MUL) already matched; with these two
        f_mobilenet_v3_small, h_mobilenet_v3_small, f_convnext_tiny and the float benchmark transformer are bit-exact.
      * Goldens `exact_f32_{hard_swish,gelu,layer_norm}` (`tools/golden/make_exact_act_golden.py`: tails of 0-3
        values, sizes below one packet, both erfc branches and whole small packets, the clamp; Keras-style layer
        norms over last axes of 96, 37, 768 and 3) and the existing `gelu`, `hard_swish`, `mean`, `mean_keepdims`,
        `squared_difference`, `rsqrt`, `sqrt`, `square`, `add`, `sub_broadcast`, `mul`, `div`, `softmax`,
        `softmax_3d` are in the exact bit-exact set (`GoldenTests.ExactBitExactCases`), passing on every tier at 1
        and 4 threads. Default mode is unchanged (XNNPACK's kernels).
- [x] Exact-mode float CONV_2D / FULLY_CONNECTED / DEPTHWISE_CONV_2D speed (2026-12-25, same Sapphire Rapids host;
      outputs unchanged bit for bit: every extra-golden model and `exact_f32_*` golden as before, `EigenOrderTests`
      scalar transcriptions incl. new shapes for every kernel path below and the fused epilogue):
      * `EigenGemm` packs gebp's rows in groups of 16 ([k][16], the last 8-row group [k][8]): on AVX-512 a 16-row group
        is one zmm per column, twelve then eight columns side by side (independent depth-ordered chains, mulps + addps
        as before), fewer than eight columns as two 256-bit halves (eight chains); a software prefetch on the 256-bit
        path (one 64-byte line per depth: with one interleaved stream instead of two, the hardware prefetcher fell
        behind on lhs panels from L3).
      * The tail rows (the 4-row group and single rows) run as one more tile of each column chunk, right after its
        16-row groups (as a separate pass their partial-line stores missed L1: 2x slower), their packed panels are kept
        for a constant lhs, and on AVX-512 eight columns at a time with lanes [rows × even / odd depth × two columns]
        (4-row group) and [rows × depth mod 4] (single rows, a new [k / 4][4][4] panel; Eigen's (c0 + c1) + (c2 + c3)
        by in-lane permutes).
      * Column chunks narrow (multiples of 4, at least 12) when 64-column chunks leave threads idle.
      * BiasAndClamp (conv / FC exact mode) was a scalar pass (19% of f_nasnet_mobile's exact-mode time): now the
        same per-element formula vectorized (maxps / minps with the clamp first equal ActivationFunctionWithMinMax incl.
        NaN and -0) and applied per gebp tile (`EigenGemm.Run(..., bias, min, max)`; other product shapes: a
        threaded pass).
      * Exact-mode depthwise: 16-channel vectors on AVX-512 (four outputs side by side and the edge pixels), the
        channel tail as one more vector overlapping the previous one (the same per-channel sums stored again) instead
        of scalar code (channel counts 11, 22, 44 in f_nasnet_mobile).
      * `EigenGemm` alone, T=1, median us old -> new: 88x88x196 50 -> 44, 176x1056x49 294 -> 229, 44x44x784 71 -> 54,
        44x264x784 353 -> 283, 11x32x3136 97 -> 57, 128x1152x64 292 -> 238, 512x4608x4 398 -> 375, 13x300x21 12 -> 5.6
        (21 conv / FC shapes: 4375 -> 3664 us; T=4 1374 -> 1108). Whole models, exact mode, best of 2 medians, before ->
        after (default mode unchanged): f_nasnet_mobile T=1 45.6 -> 30.3 ms, T=4 26.1 -> 12.5 (default 26.5 / 10.5);
        f_resnet50 20.1 -> 16.3-19.1, 7.8 -> 4.7; f_densenet121 14.6 -> 11.6, 7.3 -> 4.0; f_efficientnet_b0 6.4 -> 5.3,
        4.6 -> 3.4. Without FMA the 512-bit kernels can gain at most ~1.33x over 256-bit ones on this core (two
        512-bit FP ports vs three 256-bit), which the 16-row groups now reach; the 8-row group stays 256-bit (two columns
        per zmm would need a shuffle per product).
      * Left: the 8-row group.
      * (2026-12-25, Sapphire Rapids) Exact-mode float pooling: the channel tail is one more vector overlapping the
        previous one (was scalar: 11 / 22 / 44 / 88 / 176 channels), 16-channel vectors on AVX-512. Exact-mode
        depthwise (multiplier 1, AVX-512): up to four outputs at the image's left / right edge run side by side
        (`DwEdge512`: each skips its out-of-row taps, the taps inside the row for all four unchecked), no longer one
        output at a time. Same per-output operations in the same order: all 565 tensors of f_nasnet_mobile identical
        (exact and default mode, 1 and 4 threads), new `ExactFloatDepthwiseMatchesUpstreamOrder` (bit-exact vs a
        scalar loop in upstream's order). f_nasnet_mobile exact mode T=1, op time per invoke (median of 3):
        AVERAGE_POOL_2D 2220 -> 1290 us, MAX_POOL_2D 800 -> 180, DEPTHWISE_CONV_2D 6750 -> 6060; whole model 32.7 ->
        30.4 ms (T=4 within noise, 13.5-15.4 ms both; single layers at T=4: 7x7x176 5x5 9.7-11.5 -> 8.0-8.8 us,
        14x14x88 5x5 17-20 -> 14-15 us). Single layers T=1: 7x7x176 5x5 19.3 -> 12.5 us, 14x14x88 5x5 34 -> 27,
        28x28x44 5x5 59 -> 54; 3x3 kernels within ±5% (14x14x88 3x3 12.4 -> 13.1).
- [x] XNNPACK's requantizing QUANTIZE (2026-12-25): int8 -> int8 and uint8 -> uint8 with per-tensor quantization and
      s_in / s_out (float) in [2^-8, 2^7] (VisitUnaryNode; mixed int8 <-> uint8 and other ratios stay builtin, checked not
      delegated) run by default as xnn_unary_convert's qs8 / qu8 vcvt micro-kernel: xnn_init_qs8_cvt_scalar_params'
      16-bit multiplier with a pre-shift of up to 7 bits, out = clamp(asr((zp_out << 15) − M·zp_in + 2^14 + x·M, 15))
      (`QuantizeKernel.XnnCvtParams` / `XnnRequantize`: the AVX2 kernel's int16 vpmulhrsw form on AVX-512BW / AVX2,
      threaded in 64-element chunks; scalar elsewhere). It differs from reference_ops::Requantize on ties (rounds half
      up). Two QUANTIZE in a row (which XNNPACK fuses into one lookup table) give the same integers as two vcvt passes.
      Goldens `xnn_q8_*requant*` (`make_xnn_q8_ops_golden.py`: every input value, ratios 2^-8, 1/3, 0.17, 0.5, 1, 2.5,
      75, 100, 128, a chain, six not delegated) match `output_xnnpack_0` bit for bit; `XnnRequantizeTests` checks the
      SIMD / threaded loops against the scalar kernel. [1,128,128,64] int8: T=1 12.5 ms -> 96 us (XNNPACK 85), T=4
      12.5 ms -> 33 us (XNNPACK 24-34).
      Not delegated int8 / uint8 -> int8 / uint8 requantizations (mixed types, other ratios) run optimized_ops::Requantize
      by default: its NEON loop (NEON_2_SSE: vqrdmulh, rounding shift half up) for the first size / 16 · 16 values, then
      MultiplyByQuantizedMultiplier (`xnn_q8_*_nodel*` goldens, incl. ties: i8_u8_requant_third_nodel_all).
- [x] QUANTIZE's integer requantization (exact mode's reference_ops::Requantize and the NEON-rounded default path for
      not delegated nodes) runs 16 lanes at a time on AVX-512 (`QuantizeKernel.RequantizeVec`: Requantize.Apply, or for
      the NEON loop vqrdmulh = SRDHM then (h >> rs) + bit rs − 1 of h; int8 / uint8 / int16 in and out; the scalar loop
      does the rest and other ISAs). `QuantizeRequantizeVecTests` checks it against the scalar loop, both roundings,
      ties, every type pair. 2^20 int8 values (ratio 1/3): 6.5 -> 0.46 ms (reference), 7.4 -> 0.43 ms (NEON).
- [x] Float MobileNetV2 at 4 threads (3.4 vs 2.4 ms). Superseded: the 1.4x gap closed in the 2026-12-26 (b) / (f)
      rounds (see "Performance status": 20 interleaved rounds, per-round median ratio 1.000). Rechecked 2026-12-27
      (9 interleaved rounds at 177f8cc, median / min us): port 2462 / 2230 vs XNNPACK 2338 / 2174 (1.05x / 1.03x);
      what remains is the in-model depthwise item under "Performance status".

Decision: ML Drift (the current upstream GPU kernel library) is not in this repository, only its delegate glue
(`ml_drift_delegate/`). Its open-source predecessor `tflite/delegates/gpu` is here in full, with the same
architecture (GraphFloat32 model builder, transformations, kernel-generating tasks, OpenCL runtime), so the port
follows `tflite/delegates/gpu` with the OpenCL backend (`cl/`). OpenCL is reached by P/Invoke to the system
`libOpenCL` (no extra dependency). Kernels are validated in CI-less containers with pocl (portable OpenCL on the
CPU: `apt-get install pocl-opencl-icd`); GPU tests skip when no OpenCL device is present. The half precisions need
a device with cl_khr_fp16, which pocl 5.0 lacks: Intel's OpenCL CPU runtime reports it. Install (2026-12-27, no apt
source needed): from https://apt.repos.intel.com/oneapi/pool/main/ download
`intel-oneapi-runtime-dpcpp-sycl-opencl-cpu-2026.3.0-625_amd64.deb`, `intel-oneapi-runtime-tbb-2023.3.0-376_amd64.deb`
and `intel-oneapi-runtime-compilers-2026.3.0-625_amd64.deb` (libimf / libsvml / libirng / libintlc), `dpkg -x` each
into one directory, copy its `opt/intel` to `/opt/intel` and write `/opt/intel/oneapi/redist/lib/libintelocl.so` into
`/etc/OpenCL/vendors/intel-cpu.icd`. With both ICDs installed the F32 tests keep running on the first device (pocl)
and the half-precision rows pick the cl_khr_fp16 device (`GpuDelegateOptions.DeviceFilter`); without one they are
reported as skipped. `OCL_ICD_VENDORS=/etc/OpenCL/vendors/intel-cpu.icd` runs everything on Intel's runtime.
Also tried: Mesa rusticl on llvmpipe (`mesa-opencl-icd` 25.2.8, `RUSTICL_ENABLE=llvmpipe`) reports cl_khr_fp16
but crashes (SIGSEGV in the compiler) on any kernel calling sin / cos / tan, float or half, so it was removed. Performance work needs
a real GPU and is out of reach in this container.

- [x] Delegate API in the runtime (prerequisite; `InterpreterBuilder.Build` fails when a delegate fails, like upstream): `TfLiteDelegate` (Prepare, buffer-handle copy / free, flags),
      `TfLiteDelegateParams`, `Interpreter.ModifyGraphWithDelegate` / `RemoveAllDelegates`, `InterpreterBuilder.AddDelegate`,
      `Subgraph.ReplaceNodeSubsetsWithDelegateKernels`, undo / redo (resize of an immutable delegated graph),
      `PreviewDelegatePartitioning`, delegate-only context functions, stale tensor copy-back
      (`EnsureTensorDataIsReadable`), `GraphPartitioning.PartitionGraphIntoIndependentNodeSubsets` (port of
      graph_info.cc). Tests: `GraphPartitionTests` (graph_info_test.cc cases), `DelegateTests` (CPU test delegate
      with and without buffer handles on `delegate_chain`)
- [x] OpenCL bindings + wrappers (`src/LiteRT.Gpu/Cl`, port of `delegates/gpu/cl`): `LibraryImport` bindings to the
      system ICD loader (Linux / Android / Windows / macOS names), `ClDevice` (CreateDefaultGPUDevice; non-GPU
      devices only when allowed), `ClContext`, `ClCommandQueue` (Dispatch with work-group counts, read / write),
      `ClBuffer`, `ClProgram` (build log in errors), `ClKernel` (indexed / auto argument binding), `GpuEnvironment`.
      Tests `GpuClTests` (pocl)
- [~] GPU graph (`LiteRT.Gpu/Common`): BHWC + ExtractTensorShape, GraphFloat32 / Value / Node, ObjectReader (constants
      read as float from f32 / f16 / int8 / uint8, sparse constants densified with sparsity::FormatConverter;
      blockwise / int4 / int2 constants rejected), model builder with upstream's parsers for the elementwise set
      (ABS ... TANH, ADD / SUB / MUL / DIV / MAXIMUM / MINIMUM / POW / SQUARED_DIFFERENCE incl. broadcast, scalar and
      per-channel constants, MUL(A, A) -> SQUARE, ADD(A, A) -> MUL 2, fused activations as following nodes), RELU /
      RELU6 / RELU_N1_TO_1 / RELU_0_TO_1 / LEAKY_RELU, HARD_SWISH, GELU, and the core ops (`CoreParsers.cs`):
      CONV_2D, DEPTHWISE_CONV_2D (any multiplier), FULLY_CONNECTED (constant weights), AVERAGE / MAX_POOL_2D,
      SOFTMAX, CONCATENATION (any axis), RESHAPE, TRANSPOSE, PAD / PADV2, MEAN / SUM / REDUCE_PROD / MAX / MIN,
      RESIZE_BILINEAR / NEAREST_NEIGHBOR (align_corners, half_pixel_centers), BATCH_MATMUL (rank 3 / 4);
      IsNodeSupported (float32 runtime tensors, rank <= 4).
      Also (`MoreParsers.cs`): SLICE, STRIDED_SLICE (no ellipsis / new-axis masks, like upstream; geometry from
      the CPU kernel), SPLIT / SPLIT_V / UNPACK (port note: one SLICE node per output), PACK, TILE, MIRROR_PAD,
      SPACE_TO_DEPTH / DEPTH_TO_SPACE, CUMSUM, GATHER (constant indices), ADD_N, PRELU, TRANSPOSE_CONV, grouped
      CONV_2D, CEIL / FLOOR_DIV / FLOOR_MOD, DEQUANTIZE of constants (outputs become constant values so fp16 /
      int8 weights feed conv / FC directly: GetOpsToReplace's quant_conversion_map), lower-rank broadcast
      operands (RESHAPE inserted before the node).
      Comparisons (EQUAL ... LESS_EQUAL), LOGICAL_AND, CAST, SELECT / SELECT_V2, ONE_HOT, GATHER with runtime
      indices, with GetOpsToReplace's per-op allowed tensor types (float32 / float16 everywhere, bool / int32 only
      where upstream allows them); bool / int32 / float16 partition inputs and outputs are converted on the host
      (port note: the device keeps them as floats, exact for integers up to 2^24; the type check covers every
      non-constant tensor, not just arena ones, so string tensors never reach the GPU).
      To do: QUANTIZE (fake quant), LSTM, upstream's custom GPU ops
- [x] Tensor layout: BUFFER storage of FLT4 channel slices, index ((s*H + y)*W + x)*B + b (upstream's BUFFER order);
      host-side BHWC <-> slice conversion (`InferenceContext.ToDevice` / `FromDevice`). Port note: kernels store
      zero in the padding lanes of the last slice, so reductions over slices stay exact
- [~] Tasks (`LiteRT.Gpu/Tasks`): `GpuOperation` (complete OpenCL C program + ordered kernel arguments + grid),
      elementwise (upstream's GetOneInputCode / GetTwoInputCode / relu.cc expressions, broadcast of either operand),
      `CoreOps.cs` (one direct kernel per core op: conv / depthwise / FC with weights packed in upstream's 4x4
      slice groups, pooling, softmax, channel-remapping concat / reshape / transpose / pad, reduce, resize,
      matmul), operation selector. Upstream's alternative generators (ConvBuffer1x1, Winograd, ConcatZ, ...) and
      tuning come with the performance pass
- [~] `InferenceContext` (device buffers per value, intermediates shared, constants uploaded once, programs cached by
      source, arguments bound at build time, host conversion of partition inputs / outputs) and `GpuDelegate`
      (GetOpsToReplace: supported nodes -> PreviewDelegatePartitioning -> largest MaxDelegatedPartitions partitions;
      a delegate kernel per partition). To do: OpenCL `TensorBuffer` type (zero-copy device buffers), GPU-side layout
      conversion (both since done, below)
- [x] Device memory sharing (`Common/MemoryManagement.cs`, port of `memory_management`: NAIVE, EQUALITY,
      GREEDY_IN_ORDER, GREEDY_BY_BREADTH, GREEDY_BY_SIZE (objects and aligned offsets), GREEDY_BEST): intermediate
      values share buffers by usage interval with GREEDY_BEST, as `cl/inference_context.cc` does for buffers;
      constants and partition inputs / outputs keep their own. Tests: `GpuMemoryManagementTests` (ports of
      memory_management_test.cc cases, identical assignments), `IntermediateBuffersAreShared`
- [x] `CompiledModel` GPU accelerator: `HardwareAccelerator.Gpu` applies the GPU delegate (CPU kernels run the rest);
      `Gpu | Cpu` falls back to the CPU without a GPU or when the static-shape delegate refuses the graph, `Gpu`
      alone throws; `Options.Gpu` (port of `GpuOptions`: Precision, BufferStorageType (Texture2D rejected),
      AllowNonGpuDevices port extension); `Environment.SupportedAccelerators` reports Gpu when an OpenCL GPU exists;
      `CompiledModel.IsGpuAccelerated`. Tests: `GpuAcceleratorRunMatchesUpstream` (e2e cnn / mlp / attention /
      decoder), `GpuOnlyWithoutDeviceOrSupportFails`
- [~] Golden validation on pocl: `GpuDelegateTests` (delegate_chain fully delegated; every float golden model with
      delegated nodes matches upstream's outputs within 2e-4 relative, 2e-3 with float16 runtime tensors, which the CPU rounds between ops:
      112 of 186 have nodes on the GPU (e2e_decoder 88 of 91 nodes),
      e2e_cnn / e2e_mlp / e2e_attention / fp16_weights_cnn included; hybrid models are excluded, the GPU runs their
      weights dequantized). Real networks (`ExtraFloatModelsMatchUpstreamWhereDelegated`, LITERT_EXTRA_GOLDEN_DIR):
      float ResNet50, DenseNet121, NASNet-Mobile and MobileNetV3-Small run fully on the GPU and match. ConvNeXt-Tiny
      and EfficientNet-B0 are refused like upstream: their SHAPE -> STRIDED_SLICE -> PACK -> RESHAPE chains leave a
      dynamic tensor (pack.cc does not constant-fold), and the delegate only supports static shapes

### Remaining GPU work

Correctness work that can be validated here (pocl):
- [x] LSTM, full kernel (lstm_parser.cc `ParseLSTMAttributes`: gates as FULLY_CONNECTED + elementwise nodes, CIFG,
      peephole, layer norm via a new MEAN_STDDEV_NORMALIZATION task, projection, cell / projection clipping) with
      variable state written back after every run (`IVariableInputParser` = GetNewValueIdsForVariableInputNodes,
      `CopyVariableTensorOutputs` / AddUpdate -> `GraphFloat32.VariableUpdates`). Batch 1 only, like upstream. Golden
      `lstm_batch1` (3 stateful invokes) + `LstmRunsOnTheGpuWithState`; GPU golden runs now honour `invokes`
- [x] BASIC-kernel LSTM (ParseBasic: CONCAT + FULLY_CONNECTED + the tasks/lstm.cc cell, split into
      `LstmCellState` / `LstmCellActivation`). Port note: like the CPU kernel, the port writes activation / state back
      into the prev_activation / prev_state inputs after each run (upstream's GPU delegate does not, and so diverges
      from the CPU kernel from the second invoke); `lstm_basic` (3 invokes) matches upstream
- [x] LSTM with int8 weights (upstream FULLY_CONNECTED_INT8, scale · (q − zp) in float; the port dequantizes the
      per-tensor weights once with the same float arithmetic and runs the float FC task). Golden `lstm_hybrid_batch1`
      (3 stateful invokes) runs on the GPU within 3e-2 of the CPU's hybrid kernel (which quantizes inputs on the fly)
- [x] Quantized-model mode (upstream `allow_quant_ops`, on by default as TFLITE_GPU_EXPERIMENTAL_FLAGS_ENABLE_QUANT):
      `GpuDelegateOptions.EnableQuantizedInference`. int8 / uint8 runtime tensors become float values with
      `PopulateQuantParams` ranges; QUANTIZE and runtime DEQUANTIZE parse to QUANTIZE_AND_DEQUANTIZE (elementwise
      task, quantize_and_dequantize.cc code); `AddQuantAdjustments` inserts it after every quantized output; int32
      constants (quantized biases) are dequantized like CreateVectorCopyData<float>; partition inputs are dequantized
      and outputs quantized at the host copy (port note: upstream adds float twin tensors to the TfLite graph, the
      port converts in InferenceContext with the same arithmetic). `QuantizedGoldenModelsRunOnTheGpu`: 39 quantized
      goldens delegate (q_e2e_mobilenet_v2 and q_e2e_attention fully), within 1-3 quantization steps of the
      reference kernels (7 on q_e2e_mobilenet_v2, as XNNPACK). New float goldens for configurations that came up:
      `conv2d_valid_stride2_c6to5`, `depthwise_conv2d_stride2_same_odd`, `depthwise_conv2d_mult2_c8`
- [x] Upstream's custom GPU ops (model_builder.cc kTfLiteBuiltinCustom parsers, `Common/CustomParsers.cs`):
      Convolution2DTransposeBias, MaxPoolingWithArgmax2D (pooling with an INT32 index output, `Value.Int32Data`:
      written as int bits into the float32-declared tensor), MaxUnpooling2D, Resampler (new tasks
      `MaxUnpoolingOperation`, `ResamplerOperation`). `NewCustomOperationParser` is upstream's default (none): the
      landmarks ops live in MediaPipe, not in this repository. Tests `GpuCustomOpsTests`: XNNPACK goldens `mp_*`;
      upstream's GPU numbers argmax windows row-major, XNNPACK column-major (each pairs with its own unpooling, both
      kept); a Convolution2DTransposeBias whose GPU SAME padding disagrees with the model's output shape stays on the
      CPU (port note: upstream would compute shifted results); Resampler checked against a bilinear reference
- [x] BATCH_MATMUL of a runtime tensor and a constant 2-D matrix becomes a 1x1 CONVOLUTION_2D (upstream's
      BatchedMatMulOperationParser; the port also honours adj_y, which upstream ignores there). Golden
      `batch_matmul_const_rhs` (hand-built: the converter lowers this to FULLY_CONNECTED)
- [x] Parser gaps checked against upstream: STRIDED_SLICE with ellipsis / new-axis masks, GATHER with batch_dims or
      non-1-D indices and SELECT (v1) with a lower-rank condition are not delegated by upstream either
      (gpu_compatibility.cc), so they stay on the CPU in the port too
- [x] BATCH_MATMUL of two rank-2 runtime operands (`MatMulAttributes.Rank2`: rows on the batch axis, adj_x / adj_y
      honoured). Golden `batch_matmul_rank2` (hand-built) runs fully on the GPU. Port note: upstream lowers BATCHED_MATMUL
      to a convolution with runtime weights; the port keeps its direct matmul task
- [x] Graph transformations (numerically neutral ones of ApplyGeneralTransformations): remove_identity_reshape and
      merge_padding_with_convolution / _depthwise_convolution (zero PAD on H / W folded into the convolution's
      padding). Golden `pad_then_valid_conv` + `ZeroPaddingMergesIntoConvolutions` (2 GPU operations remain)
- [x] remove_degenerate_upsampling, remove_single_input_add / _concat, remove_identity_strided_slice and
      make_padding_from_concat (`GraphTransformations`). Golden `gpu_noop_transforms` + `NoopRemovalAndPaddingFromConcat`
      (same-size RESIZE dropped, two zero CONCATs become PADs)
- [x] merge_convolution_with_mul / _add, merge_add_with_convolution, merge_mul_with_convolution (fuse_mul_to_conv.cc,
      fuse_add_to_conv.cc) for CONVOLUTION_2D, DEPTHWISE_CONVOLUTION and FULLY_CONNECTED, in upstream's order and
      conditions (ADD before a convolution only when it reads no out-of-image element). Port notes: not for
      CONVOLUTION_TRANSPOSED; MUL before a grouped convolution is skipped (upstream indexes the multiplier by the
      per-group channel). Hand-built golden `gpu_conv_fusions` + `ConvolutionsAbsorbMulAndAdd` (11 nodes -> 5 GPU ops)
- [x] merge_padding_with_pooling: not applied. Upstream's GPU pooling skips out-of-image taps, so merging an explicit
      zero PAD changes results against TfLite's PAD + pooling (average pooling, or max pooling of negative values);
      the port keeps the PAD (results match the CPU). Audit 2026-12-27: a decision, not open work (Port note in
      `LiteRT.Gpu/Common/ModelBuilder.cs`, next to the transformations that are applied).
- [x] GPU-side layout conversion (BHWC <-> slices; upstream's converter kernels in cl/api.cc): the host copies flat
      BHWC floats into a device buffer and `bhwc_to_slices` / `slices_to_bhwc` kernels reorder them
      (`InferenceContext.ConverterSource`); non-float32 tensors are still widened / quantized on the host
- [x] OpenCL `TensorBuffer` for `CompiledModel`: `TensorBuffer.CreateManaged(env, OpenClBuffer, type)` allocates in the
      `Environment`'s OpenCL context, which the GPU accelerator now shares. float32 tensors that only the GPU partition
      reads, or that it produces, are bound through GPU-delegate buffer handles (`GpuDelegate.RegisterBuffer`,
      `Interpreter.SetBufferHandle`; the converter kernels read / write the device buffer, outputs stay stale on the
      CPU); other tensors are copied. Requirements list HostMemory first, then OpenClBuffer.
      `OpenClBuffersRunOnTheDevice`, `OpenClBufferReadWrite`. Port note: upstream binds external buffers via
      cl/api.h InferenceRunner objects; Lock / map of OpenCL buffers is not implemented (Read / Write)
- [x] `max_delegated_partitions` > 1: golden `two_gpu_regions` (two GPU regions split by REVERSE_V2);
      `SeveralPartitionsAreDelegated` checks 1 -> the larger region only, 2 -> two delegate kernels, outputs match

- [x] fp16 precisions (2026-12-27, validated on Intel's OpenCL CPU runtime 2026.3, see the install note above):
      `CalculationsPrecision` F32 / F32_F16 / F16 (`Tasks/Precision.cs`): cl/api.cc GetPrecision after
      ResolveAutoPriority (MAX_PRECISION first -> F32, second -> F32_F16, else F16; raised to F32_F16 / F32 without
      cl_khr_fp16), delegate.cc's is_precision_loss_allowed / inference_priority1..3 (`GpuDelegateOptions`, defaults
      of TfLiteGpuDelegateOptionsV2Default: F32), `GpuDelegate.Precision`. LiteRT `GpuOptions.Precision`: Fp32 ->
      is_precision_loss_allowed 0, Fp16 -> 1 (F16), Fp16WithFp32Accum -> MIN_LATENCY, MAX_PRECISION (F32_F16),
      Default -> F32 (port note: upstream hands it to ML Drift, not in this repository). Every program starts with
      GetCommonOpenCLDefines for its precision (FLT / FLT4 / ACCUM_FLT4 / TO_FLT4 / TO_ACCUM_TYPE / INIT_FLT ...);
      tensors are stored as half (DeduceDataTypeFromPrecision), constants and weights rounded to half on the host
      (round to nearest even, as upstream's half(float)), partition inputs rounded by the converter kernels
      (`bhwc_to_slices_f16`). Per task, as upstream: conv / depthwise / FC / transposed conv accumulate in
      ACCUM_FLT4 from zero and add the bias after TO_FLT4 (conv_generic's F32_F16 `r += TO_ACCUM_TYPE(S.x * F0 +
      ...)` and F16 `r += F * S.c`, depthwise `TO_ACCUM_TYPE(src * w)`, FC's half `partial`); average pooling,
      softmax, reduce, cumsum and bilinear / nearest resize coordinates in float; QUANTIZE_AND_DEQUANTIZE raises scales
      below 2^-14 to 0.000062 and rounds its parameters to half. The F32 code is unchanged (its bias-first sums kept;
      pocl results identical). Port notes: integer values (non-constant int32 tensors, argmax indices) keep float
      storage when only CAST / ONE_HOT / GATHER indices / MAX_UNPOOLING indices / the host touch them (upstream: INT32
      tensors), constant GATHER indices stay float; matmul and grouped convolution (scalar loops) accumulate in a
      port-added ACCUM_FLT; the Adreno native-function and AMD fma variants are not generated; FC sums its input slices
      in one work item (upstream splits them over WG_Y threads). Tests (`GpuFp16Tests.cs`): `GpuTaskPrecisionTests`
      (ports of common/tasks/*_test_util.cc for conv_generic, depthwise, fully_connected incl. FullyConnectedExtraLarge
      with eps 2.45e-3 / 1.38 / 39 (F32_F16 lands exactly on upstream's 1.38), convolution_transposed, pooling,
      softmax, reduce, resize, quantize_and_dequantize, 30 elementwise cases, cumsum, plus large-integer GATHER / CAST)
      in each precision with upstream's eps; `GpuPrecisionTests.FloatGoldenModelsMatchTheCpuInHalfPrecision`: the
      341 golden models of GpuDelegateTests.FloatGoldens with delegated nodes, in F32_F16 / F16 against the CPU kernels on the same half-rounded inputs (models
      with inputs beyond the half range left out, output values beyond it not compared), scaled error max |gpu - cpu| / max(1, max |cpu|) within 1e-2 / 2e-2 (worst
      2.4e-3 / 1.0e-2; median 3e-5), two GPU runs bit for bit equal; `GpuAcceleratorPrecisionTests` (CompiledModel,
      F32 fallback on pocl). The golden runners now fail when a delegate kernel's OpenCL program fails to build (it
      was counted as "not delegated", which hid a compile error during this work); refusals still count as such. Remaining hardware-only: real-GPU numerics (driver half math, FMA contraction, denormal
      flushing), the vendor kernel variants, fp16 speed.

Needs a real GPU (CPU timings say nothing about GPU speed):
- [ ] Performance pass: upstream's specialized generators (ConvBuffer1x1, Winograd 4x4-to-6x6, ConvPowerVR
      block sizes, ConcatZ / ConcatXY, depthwise 3x3), work-group tuning, texture storage (Texture2D)
- [ ] Benchmarks against upstream's GPU delegate on the same device

## Phase 6 — Beyond the core

- [ ] NPU / vendor dispatch API (likely out of scope; evaluate)
- [ ] Tensor API (`tensor/`) graph-building port (optional)
- [x] Model metadata (2026-12-27): `Model.Metadata(key)` (litert_model.h; NotFound "Metadata key not found"),
      `TryGetMetadata`, `MetadataKeys` (sorted bytewise like the Python API's `metadata_keys`) and `AddMetadata`
      (LiteRtAddModelMetadata / PushMetadata: a copy, AlreadyExists for a present key). Loading follows model_load.cc:
      every entry's buffer (appended data when `offset != 0`, else inline) under its name ("" without one), the first of
      a repeated name kept, a buffer index out of range refuses the model (InvalidArgument), an appended range outside it
      InvalidFlatbuffer; keys end at their first NUL (upstream passes `c_str()`). `Model.Create*` now report verifier
      failures as `LiteRtException(ErrorInvalidFlatbuffer)` like upstream (was `InvalidDataException`). Golden
      `tests/golden/metadata` (`tools/golden/make_metadata_golden.py`: hand-built models plus converter-made goldens, what
      the wheel's `litert_model` reports), `ModelMetadataTests` (also litert_model_test.cc's GetMetadata / AddMetadata*
      and model_test.cc's MetadataDNE). Port note: loaded values are views of the model's memory (upstream copies them).
- [ ] Signature tooling beyond the runtime (`SignatureRunner`, `Model` / `Signature` are ported); none planned.
- [x] Models stored in a byte range of a larger file (`FlatBufferModel.BuildFromFile(path, offset, length)`,
      `Model.CreateFromFile(path, offset, length)`): port of `BuildFromAllocation(MMAPAllocation(path, offset, length))`,
      used by the LiteRT-LM port (curiosity-ai/LiteRT-LM) for the sections of a `.litertlm` file
- [x] XNNPACK's dynamically quantized FULLY_CONNECTED as the default for float inputs with constant int8 / int4 / int2
      per-channel or per-tensor weights (`Kernels/Ops/FullyConnectedQd8.cs`): per-row qd8 activation quantization
      (`xnn_f32_qd8_asymmetric_quantization_params`, lrintf conversion) and the qd8-f32-qcNw epilogue
      `fma(float(acc)·inv_scale, w_scale, bias)`. LiteRT-LM's CPU engine runs these through XNNPACK; the builtin hybrid
      kernels round differently (up to 2e-2 in fake_gemma4's logits), the port now matches XNNPACK's logits to 1e-7.
      Exact mode keeps the builtin hybrid kernels. Checked against `output_xnnpack_*` of the dynamic-range goldens
      (`GoldenTests.DynamicQuantizationMatchesXnnpack`) and a scalar reference of the quantizer (`Qd8QuantizationTests`).
- [x] Float SUM / MEAN over rows: default = XNNPACK's f32 rsum micro-kernels (avx512f_u32_acc2 with AVX-512F, else
      avx_u32_acc4; bit-exact, `XnnpackRsumTests` vs. the compiled kernels), exact mode SUM = upstream's left-to-right
      order. (Dynamic quantization amplifies a 1-ULP sum difference into ~1e-3 logit differences in LLMs.)
- [x] Float AVERAGE_POOL_2D: default = XNNPACK's operator (9-tap `avgpool_minmax_9p` passes over the column-major
      indirection order, TF SAME pixelwise `1/valid_taps` multipliers, and the subgraph's separable decomposition into a
      horizontal and a vertical pass for large windows, `should_decompose_separable_pooling`); bit-exact against
      `output_xnnpack_0` of the 13 `avg_pool_xnn_*` goldens (`tools/golden/make_xnn_avgpool_golden.py`,
      `GoldenTests.XnnpackAveragePoolIsBitExact`, 1 and 4 threads). Exact mode keeps the builtin kernel. This is the
      vision encoder's pooling in LiteRT-LM's multimodal golden.
- [x] XNNPACK's blockwise int4 FULLY_CONNECTED (2026-12-25, `Kernels/Ops/FullyConnectedQb4w.cs`): float32 input with a
      constant int4 filter in BlockwiseQuantization or symmetric last-dimension BlockwiseQuantizationV2 form (fp16 block
      scales, block size a multiple of 32; the delegate's GetBlockwiseQuantization / ValidateBlockwiseQuantization /
      CheckFp16Scale checks) runs by default as XNNPACK's qd8 / qdu8-f32-qb4w: per-row qd8 activations, fp16 -> bf16
      scales, the packed float ksum (-Σ over 16-value chunks of Σ w · bf16 scale, in k order), and the three x86
      micro-kernel families' float steps: avx512vnni (unsigned activations, fma per block), avx2 (four float lanes per
      channel, hadd, fma(·, inv_scale, bias)), sse / avx (mul + add per block). Variant from CPUID like XNNPACK.
      Port note: .NET cannot emit vpdpbusd zmm without AVX-VNNI, so the avx512vnni arithmetic's exact block sums come
      from AVX-512BW vpmaddubsw on offset-binary nibbles. Exact mode keeps the builtin 4-bit / blockwise kernels.
      Goldens `xnn_qb4w_*` (`tools/golden/make_xnn_qb4w_golden.py`) and `fc_int4_blockwise` match `output_xnnpack_0`
      bit for bit on AVX512-VNNI (`XnnpackFloatKernelsAreBitExact`; other tiers: float tolerance), `FullyConnectedQb4wTests`
      checks every runnable variant's kernel against a scalar reference. Speed (median, interleaved with the wheel):
      M=1 2048x2048 bs 32: T=1 ~82-105 us vs XNNPACK 81-94 (builtin path before: 6.5 ms), T=4 24 vs 26; M=1 2048x8192
      bs 128: T=1 432 vs 409, T=4 154 vs 203; M=64 2048x2048: T=1 4.1 ms vs 2.2 (before: 411 ms), T=4 1.7 vs 0.8-1.1
- [x] Native AVX512-VNNI panels for the blockwise int4 FULLY_CONNECTED (2026-12-25): `vnni_qb4w_r1` .. `r8`
      (`tools/vnni/gen_vnni.py`, `VnniInt8.RunQb4w`) compute up to 8 rows x 16 channels per call of the Avx512Vnni
      variant: per 8 k values one 64-byte weight load split into the w + 8 nibbles (vpsrlw / vpandd), two vpdpbusd per
      row with the signed activations as a dword broadcast (u8 x s8, exact), the block accumulators starting at
      128 · Σ w − 8 · Σ q like the managed kernel, then fma(float(acc), scale, v) per block; managed code finishes
      v · inv_scale + bias. Used from two rows on where VnniInt8 is available (decode rows keep the managed prefetching
      kernel); row tasks are 8-row tiles. Bit-exact with the managed panels: `FullyConnectedQb4wTests` runs the
      Avx512Vnni variant with and without it against the scalar reference (rows 1..40, every kernel row count; dropping
      one vpdpbusd of the 3-row kernel fails 4 tests), plus the `xnn_qb4w_*` / fc_int4_blockwise goldens.
      Medians of 7 interleaved rounds, us (XNNPACK / before / after): M=64 2048x2048 bs 32 T=1 2271 / 4181 / 2466,
      T=4 1037 / 1678 / 936; M=8 1024x4096 bs 64 T=1 207 / 441 / 241, T=4 107 / 193 / 111; M=1 2048x2048 unchanged
      (94 / 111 / 107, T=4 34 / 31 / 30). The remaining T=1 gap is the per-block work (per row: vpsubd, vcvtdq2ps,
      vfmadd per 8 vpdpbusd at block size 32).
- [x] `vnni_qb4w_r<R>` per-block overhead (2026-12-25): the block accumulators start with one vpsubd per row whose
      qsum operand is a memory broadcast (was a vpbroadcastd + vpsubd), and the inner loop takes 4 groups of 8 k values
      per iteration (block sizes are multiples of 32), so the loop counter, pointer updates and branch run once per 256
      weight bytes. Same integers (bit-exact tests unchanged). T=1 min of interleaved runs, us (before / after /
      XNNPACK min): M=64 2048x2048 bs 32 2359-2457 / 2170-2217 / ~2140; M=8 1024x4096 bs 64 239 / 225 / 197; T=4
      medians M=64 780 / ~535 / 721, M=8 86 / 77 / 83 (this VM's timings drifted by up to 50% during the runs; tried and
      dropped: a 2 KiB weight prefetch in the kernel, no clear gain).
- [x] Blockwise int4 FULLY_CONNECTED M=8 at block size 64, T=1: ~14% behind XNNPACK (225 vs 197 us). Closed
      2026-12-27 by the weight prefetch below (8 rows 1024x4096 bs 64 T=1: median 172 vs XNNPACK 178 us, min 138 vs 145).
- [x] `vnni_qb4w_r<R>` weight prefetch (2026-12-27; Sapphire Rapids with AMX / AVX-VNNI / AVX512-VNNI / GFNI). Kernel
      choice checked in the pinned XNNPACK's gemm-config.c (init_qdu8_f32_qb4w_gemm_config): on this host XNNPACK runs
      `qd8_f32_qb4w_gemm_minmax_ukernel_8x16c8__avx512vnnigfni_prfm` when built with XNN_ENABLE_AVX512VNNIGFNI, else
      `..._8x16c8__avx512vnni_prfm` (mr 8, nr 16, kr 8; the same arithmetic, GFNI only unpacks the nibbles), for tiles of
      2-8 rows and the 1x16c8 kernel for one row; there is no AMX or AVX-VNNI qb4w kernel.
      Its integer sums equal the port's (u8 activations x 16·nibble vs the port's s8 activations x (w + 8) nibbles, both
      exact), so the float steps decide bit-exactness and are unchanged. .NET 11 still exposes no 512-bit vpdpbusd
      (only `AvxVnni` 128 / 256-bit and `AvxVnniInt8` / `AvxVnniInt16`, which this CPU lacks), so the native panels
      stay. A C harness (`vnni_qb4w_r*` old / new and XNNPACK's kernel built with clang -O2, same data, interleaved,
      FTZ + DAZ) put the panels at ~0.8-1.0 vpdpbusd per cycle, port-0 bound, with block size 32 already faster than
      XNNPACK and block sizes 64 / 128 at 8 rows 2-16% behind. Tried there: two accumulators per row (16 chains like
      XNNPACK: no change), high nibble kept in place (vpandd 0xF0 from memory, `>> 4` per block: 9% slower at block
      size 32), GFNI unpacking like XNNPACK (vgf2p8affineqb, ~1-2%: not worth a second code path), separate activation
      broadcasts (worse). What helped: `prefetcht0` of the weight stream like XNNPACK's -prfm kernels (each panel is
      streamed from L2 / L3 once per row tile), distances 512 / 896 / 1536 / 2048 / 3072 -> 2048 best (new / old
      0.76-0.90 at 4-8 rows, ~1.0 at 64 rows). (The 2026-12-25 attempt at 2 KiB was judged within that day's noise; the
      harness separates it.) Same integers: `FullyConnectedQb4wTests`, the `xnn_qb4w_*` / fc_int4_blockwise goldens
      against `output_xnnpack_0` and the per-tier tests pass unchanged. Interleaved with the wheel's XNNPACK, 7 rounds,
      tools/LiteRT.BenchmarkModel (one FULLY_CONNECTED, bias, fp16 block scales), median / min us, XNNPACK / before /
      after:
      ```
      T=1  M=4    2048x2048 bs32    227/166    160/153    123/118     T=4    72/63     38/32     38/32
           M=4    2048x8192 bs128   688/525    608/499    471/380           239/218   160/151   143/116
           M=4    4096x4096 bs64    778/698    512/463    433/416           291/255   173/154   155/132
           M=8    1024x4096 bs64    178/145    192/173    172/138            60/53     56/50     61/53
           M=8    2048x2048 bs32    227/169    201/164    189/148            78/76     61/56     63/56
           M=8    2048x8192 bs128   679/524    733/607    616/515           248/230   213/192   183/168
           M=8    4096x4096 bs64    765/685    782/741    624/545           285/278   210/198   197/188
           M=64   2048x2048 bs32   1867/1494  1662/1374  1590/1210          633/592   505/494   497/428
           M=64   2048x8192 bs128  5906/3704  5431/4312  4620/4059        1496/1377 1670/1384 1515/1326
           M=64   4096x4096 bs64   5014/4379  5839/4632  5580/4183        1685/1553 1708/1494 1708/1552
           M=128  2048x2048 bs32   3707/2805  2707/2590  3146/2432        1112/1082 1093/891  1063/849
           M=128  2048x8192 bs128 10333/9864 11052/8571 10640/8400        2803/2332 2880/2692 2919/2695
           M=128  4096x4096 bs64  11577/9474 10965/8505  8936/8192        3073/2914 2915/2884 2865/2856
           M=1    2048x2048 bs32     90/70      97/83     101/78            17/17     20/18     19/18
           M=1    2048x8192 bs128   362/304    398/314    383/346          124/117    79/74     81/77
           M=1    4096x4096 bs64    400/348    434/375    430/340          128/117    95/85     89/84
      ```
      (M = 1 runs the managed prefetching kernel, unchanged; this VM's timings move by 10-30% between rounds, so single
      cells such as M=128 2048x2048 T=1 before / after are noise.) Running decode rows on the native r1 kernel too
      (NativeMinRows 1) was not faster at T=1 (7 rounds: 101 / 404 / 408 vs 96 / 380 / 415 us median): kept at 2.
- [x] XNNPACK's dynamically quantized CONV_2D (2026-12-25, `Kernels/Ops/ConvQd8.cs`): float32 input with a constant
      int8 filter (per-tensor or per-channel on dimension 0, zero points 0) and a constant float32 bias runs by default as
      the delegate's qd8 convolution (VisitConv2DNode): one set of qd8 parameters per batch image (num_nonbatch_dims 3),
      padding taps at the image's zero point (XNNPACK's zero buffer), exact int32 sums, fma(float(Σ)·inv_scale, scale,
      bias); 1x1 / stride 1 / ungrouped convolutions become XNNPACK's fully connected node and are quantized per pixel
      (xnn_define_convolution_2d's rewrite). Nodes the delegate leaves out (no bias, int4 filters) and DEPTHWISE_CONV_2D
      (not taken dynamically quantized) keep the builtin hybrid kernels, as does exact mode. Goldens `xnn_qd8_conv_*`
      (`tools/golden/make_xnn_qd8_conv_golden.py`: SAME / VALID, strides, dilation, groups, per-tensor, the 1x1 rewrite
      and its ic + oc = 2 exception) match `output_xnnpack_0` bit for bit on the AVX-512 / AVX2 tiers (since
      2026-12-25 the AVX / SSE tiers multiply and add like XNNPACK's sse41 kernels, float tolerance); `ConvQd8Tests` checks the
      im2col / GEMM path against a direct scalar loop; `hybrid_conv` now matches XNNPACK to float tolerance. The qd8 row
      quantizer (also the FULLY_CONNECTED path's) now uses one vminps / vmaxps pass and vcvtps2dq (65k values: min / max
      53 -> 4 us, quantize 34 -> 10 us), and the qd8 epilogues store masked last panels in SIMD. Interleaved vs the
      previous builtin-arithmetic default (T=1): h_resnet50 4.74 vs 5.25 ms (XNNPACK 4.51), h_efficientnet_b0 4.24 vs
      4.27 (4.47), h_mobilenet_v3_small 0.54 vs 0.51 (0.66): per-pixel quantization of the 1x1 layers costs ~35 ns a row
- [x] Blockwise int4 FULLY_CONNECTED prefill (M >= 4) at ~1.8-2x XNNPACK: vpmaddubsw + vpaddw per 64 weight bytes and
      row vs one vpdpbusd (port 0 bound); a native vpdpbusd kernel like VnniInt8 (tools/vnni) would close it.
      Superseded (checked 2026-12-27): the native `vnni_qb4w_r1` .. `r8` panels of 2026-12-25 are that kernel, and with
      the 2026-12-27 prefetch every M >= 4 shape of the table above is at or below XNNPACK by median at T=1 and T=4
      (worst: M=64 4096x4096 T=1 1.11x median / 0.96x min, M=128 2048x8192 T=4 1.04x / 1.16x).
- [ ] Blockwise int4 FULLY_CONNECTED on CPUs without AVX512-VNNI: the AVX2 tier's c8 kernel (XNNPACK's avx2 layout,
      one row at a time, `PanelC8Avx2`) is not tuned (no row tiling); not measured against XNNPACK's avx2 kernel, which
      needs a CPU (or a tier-masked XNNPACK build) that picks it.
- [x] Float FULLY_CONNECTED / CONV_2D GEMM: default = XNNPACK's f32 GEMM / IGEMM order (one FMA chain per output over
      k in order, starting at the bias; im2col's (ky, kx, ic) order is IGEMM's indirection order). Bit-exact against
      `output_xnnpack_0` of the 10 `xnn_f32_*` goldens with FMA (`tools/golden/make_xnn_f32_gemm_golden.py`,
      `GoldenTests.XnnpackFloatKernelsAreBitExact`); exact mode adds the bias after the chain like the builtin kernels.
- [x] Float DEPTHWISE_CONV_2D (and depthwise-shaped grouped CONV_2D): default = XNNPACK's micro-kernel choice and
      chains (bias first; unipass dwconv taps column-major for depth multiplier 1 and <= 25 taps, grouped IGEMM
      row-major taps otherwise; padded taps skipped). Bit-exact against the 8 `xnn_f32_dw*` goldens with FMA.
      `XnnDepthwise` blocks 4 interior pixels (3x3 stride 1 shares a 3 x 6 input window); on float MobileNetV2 T=1 its
      depthwise layers take ~1.7-1.9 ms vs ~1.5-1.6 ms for the exact-mode kernels (sliding-window, per-row partial
      sums). Since then: 3x3 / stride 1 rows keep the nine weights in registers and load each 3 x 6 input window once,
      and edge pixels run four channel blocks at a time (on f_efficientnet_b0 the depthwise layers now take the same
      time as the exact-mode kernels). Possible follow-up: a stride-2 3x3 interior block.
- [x] Denormal stalls in the XNNPACK-order kernels: without FTZ / DAZ (which .NET cannot set) the sigmoid and softmax
      exp kernels produced subnormal intermediates for very negative inputs and hit the CPU's slow microcode path
      (LOGISTIC up to 5x slower on an untrained EfficientNet). Lanes that XNNPACK flushes to 0 now compute on a clamped
      input and are selected at the end (same results). XnnUnary's parallel threshold matches Elementwise.Unary (16K
      elements), so the following op finds its rows in the same core's cache.
- [x] Float TANH: default = XNNPACK's `rational_9_8_div` kernel (FMA variant on AVX-512 / FMA3, separate multiply-add
      and the smaller clamp otherwise); bit-exact against the `xnn_f32_tanh_*` goldens. Exact mode keeps .NET's tanh.
      (Now part of `XnnUnary`: vectorized avx / sse2 / neon tiers, multithreaded, FTZ / DAZ emulated.)
- [x] Float unary ops and SOFTMAX in XNNPACK's arithmetic by default (`XnnUnary`; exact mode keeps the builtin ports):
      GELU (`vgelu` rational 12/10) and approximate GELU (`vapproxgelu`), EXP (rational 3/2), LOG (rational 3/3),
      SIN / COS (rational 5/4), HARD_SWISH (`x * clamp(x/6 + 1/2, 0, 1)` with FMA), RSQRT / SQRT (rsqrt estimate + one
      Newton step: `vrsqrt14ps` on AVX-512, `vrsqrtps` otherwise; XNNPACK's default SQRT is not correctly rounded),
      LOGISTIC (avx512f `rr2_lut32_p2_perm2_scalef_div`, avx2 `rr1_p5_div`), ELU (avx512f `rr1_p6`, avx2
      `rr1_lut4_p4_perm`), LEAKY_RELU (only for a normal, non-zero alpha, as the delegate), SOFTMAX with beta = 1 (rmax,
      `raddstoreexpminusmax` avx512f `rr2_p5_u64_acc2` / avx2 `rr2_p5_u32_acc2` with their accumulation and reduction
      order, then `* (1 / sum)`). The rational templates are written once over an `xnn_simd`-like ISA abstraction
      (avx512f, fma3, avx, sse2, aarch64 neon: FMA vs. separate multiply-add, FMA-dependent clamps). Bit-exact against
      the 28 `xnn_f32_{gelu,gelu_approx,logistic,softmax,exp,rsqrt,sqrt,log,sin,cos,elu,hard_swish,leaky_relu}_*`
      goldens (`tools/golden/make_xnn_f32_unary_golden.py`, inputs incl. clamp thresholds, overflow / underflow,
      subnormals) at 1 and 4 threads on AVX-512, and on the FMA3 tier (`DOTNET_EnableAVX512=0`) for the kernels whose
      AVX-512 variant computes the same lanes (tanh, gelu, exp, sin, cos, hard_swish; not logistic, elu, rsqrt, sqrt,
      softmax, log, leaky_relu, see `GoldenTests.Avx512OnlyXnnCases`). Other tiers are checked within tolerance only:
      the goldens are AVX-512 outputs, and the AVX `vrsqrtps` estimate is implementation-specific (Intel vs AMD).
      SOFTMAX on ARM (raddstoreexpminusmax neonfma_rr1_p5_u16_acc2) is not ported and keeps the builtin port there;
      LOG / LOGISTIC / ELU / SQRT / RSQRT have their aarch64 kernels since 2026-12-26 (see "ARM64 under emulation";
      LOGISTIC / SOFTMAX / ELU on AVX / SSE: see the 2026-12-25 entries below).
      XNNPACK runs every operator with denormals disabled (`PTHREADPOOL_FLAG_DISABLE_DENORMALS`: FTZ + DAZ).
      `XnnUnary` flushes subnormal inputs / outputs and the intermediates where it matters itself (the rsqrt Newton
      step's `y*y` for x > 2^126, `t*s` in the avx2 sigmoid and the softmax exp), so it needs no MXCSR change; the other
      XNNPACK-order kernels set FTZ + DAZ like XNNPACK (`XnnFpu`, see the 2026-12-25 FTZ / DAZ entry below).
      Speed vs. the previous default path (single thread, AVX-512, best of 3 on a noisy VM): 256K floats in cache:
      0.3-0.8x the time for all except SQRT 1.5x (estimate + Newton step + masks instead of `vsqrtps`) and HARD_SWISH
      0.94x; 16M floats (memory-bound): 0.1-0.9x except RSQRT 1.2x and LOGISTIC 1.14x (XNNPACK divides where the old
      path used a reciprocal estimate).
- [x] XNNPACK's lower-tier kernels (2026-12-25), found by checking every op of a real 28-layer int8 dynamic-range LLM
      (prefill + 2 decode steps, default mode, PreserveAllTensors) against the pinned XNNPACK micro-kernels that each
      tier's CPU would get (src/configs/*.c), compiled per ISA and run on the port's own inputs of each node:
      - qd8-f32-qc8w / qc4w epilogue (FULLY_CONNECTED, CONV_2D, TRANSPOSE_CONV): XNNPACK's sse2 / sse41 kernels, which
        x86 CPUs without AVX2 get, compute `(acc · inv_scale) · filter_scale + bias` with separate roundings; the port
        fused it on every tier (with a bias, 1 ULP off in 15-20% of the outputs on the AVX / SSE tiers). Now
        `Qd8.Epilogue` / `Qd8.FusedEpilogue` (fma on AVX2+, AVX-512 and ARM). Test:
        `Qd8QuantizationTests.FullyConnectedEpilogueMatchesThisIsasXnnpackKernel`.
      - f32 rsum / rsum2 (MEAN / SUM rows, odml.rms_norm): x86 without AVX uses `sse2_u16_acc4` (4-lane accumulators,
        scalar addss tail); the port used the AVX order there (`ReduceKernel.XnnRsumSse2`).
      - LOGISTIC: `avx_rr2_p5_div` (AVX without AVX2) and `sse41_rr2_lut64_p2_div` (x86 without AVX; the sse2 variant
        only differs in the blend) were not ported (builtin logistic there); SOFTMAX: `sse2_rr2_p5_u16_acc2` on both
        tiers (builtin softmax there).
      Golden: `tools/golden/xnnpack_f32_tier_golden.c` -> `xnnpack_f32_tiers.json` (rsum / rsum2 on every x86 variant,
      LOGISTIC / SOFTMAX per tier incl. the denormal cutoff, subnormals, +-inf, masked rows), `XnnpackTierKernelsTests`.
      With these, every op of that LLM (FC qd8 K = 1024 / 2048 / 3072, BATCH_MATMUL f32, SOFTMAX, LOGISTIC, COS / SIN,
      ADD / MUL, rms_norm C = 1024 / 128) is bit-exact against XNNPACK's kernel for the tier on all four tiers (AVX-512:
      avx512skx / avx512f kernels; AVX2: avx2 / fma3; AVX: sse41 qd8, avx gemm / sigmoid / sin / cos / rsum2, sse2
      softmax; SSE: sse41 qd8, sse gemm, sse41 sigmoid, sse2 softmax / rsum2 / sin / cos).
- [x] Per-ISA check of the int4 FULLY_CONNECTED and every XNNPACK float unary op (2026-12-25). The pinned XNNPACK
      (3d9b1d60) built as a library (CMake, static, -ffp-contract=off) and driven through its subgraph API the way the
      delegate builds the nodes, with the x86 tier emulated by masking the hardware config's arch flags (AVX2 + FMA3,
      AVX, SSE4.1; the host is Sapphire Rapids: AVX-512 + VNNI + GFNI + AMX):
      - FULLY_CONNECTED qd8 / qdu8-f32-qc4w (per-channel int4): XNNPACK picks qd8 avx512amx 16x64c4 on this host (its
        arch ranks above the qdu8 configs), qdu8 avx512vnnigfni / avx512vnni / avx512skx_madd without AMX / GFNI /
        VNNI, qdu8 avx2_madd, avx_madd, ssse3_madd below; all fuse `fma(acc * inv_scale, scale, bias)` from AVX2 up and
        multiply and add on AVX / SSE, so they equal each other within those two groups (checked: AMX, vnnigfni, vnni
        and skx_madd give the same bits). qd8 / qdu8-f32-qb4w: qdu8 avx512vnnigfni (= avx512vnni bits), qd8 avx2,
        avx_ld128, sse41_ld128. The port matched both on all four tiers: every int4 node of fake_gemma4 / test_lm
        (prefill + 2 decode steps, K = 144 / 256 / 512 / 864, decode and prefill rows), the `xnn_qb4w_*` /
        `fc_int4_blockwise` goldens, and 18 synthetic shapes (rows across every kernel's mr, channels across nr, bias,
        relu / relu6 / relu_n1_to_1, per-tensor scales, zero block scales). No change needed. (Odd K: the delegate
        rejects int4 FULLY_CONNECTED with an odd input size, like the port.)
      - Float unary ops, every one of the 2^32 inputs on each tier against the XNNPACK operator (LOGISTIC, TANH, GELU,
        approximate GELU, EXP, LOG, SIN, COS, HARD_SWISH, RSQRT, SQRT, ELU alpha 1, LEAKY_RELU 0.2). Found and fixed:
        * LOGISTIC avx512f (`rr2_lut32_p2_perm2_scalef_div`): below z = -2^23 the range reduction breaks and XNNPACK's
          polynomial overflows for |x| from ~4.3e26 on, so it returns NaN for a bit pattern dependent subset of those
          (626,770,728 inputs) and 0 / 1 for the rest; the port clamped and always returned 0 / 1. Lanes below -2^23 now
          run the unclamped arithmetic (`SigmoidK.Avx512Huge`, a rare branch; scalef then gives 0 or inf, never a
          subnormal). The other tiers' kernels give 0 / 1 there, as the port did.
        * GELU, approximate GELU, HARD_SWISH: for x = ±0x00FFFFFF, x / 2 rounds up to FLT_MIN, but the x86 FTZ flushes
          results that are tiny when rounded to 24 bits with an unbounded exponent (here (2 - 2^-23) * 2^-127), so
          XNNPACK returns ±0; the port's output flush, which tests the rounded subnormal result, missed it
          (`HalfTinyToZero`). All tiers.
        * ELU on AVX (`avx_rr2_lut4_p4_perm`) and SSE (`sse2_rr2_lut16_p3`): not ported before (builtin ELU there,
          52,954,499 / 82,821,778 mismatches); now in `EluK`. All ELU kernels multiply the pass-through lanes by beta,
          which quiets signaling NaNs; the port now sets the quiet bit (the JIT folds x * 1).
        After the fixes all 13 ops are bit-exact on all four tiers for every input, except the SSE ELU on 10,241
        negative NaN inputs, whose NaN payload differs (the JIT may swap the operands of a commutative SSE op, which
        changes which NaN propagates).
      - fake_gemma4 / test_lm op by op on every tier (the harness of the entry above plus the int4 FC, GELU, SUB and
        MEAN): every float op bit-exact on all four tiers.
      Golden: `xnnpack_f32_tier_golden.c` now links the XNNPACK library and records the 13 unary ops (515 inputs:
      the op's range, values around 2^-125, subnormals, |x| up to FLT_MAX, ±0, ±inf) and 18 int4 FULLY_CONNECTED cases
      per tier (a forked process per tier: XNNPACK's gemm configs are initialized once, and re-initializing on a lower
      tier keeps the previous tier's kernels where no branch is taken); `XnnpackTierKernelsTests`
      `UnaryOperatorMatchesThisTiersXnnpack` / `Int4FullyConnectedMatchesThisTiersXnnpack` (1 and 4 threads) pass on
      all four tiers and fail with the LOGISTIC, GELU, ELU or qd8 epilogue changes reverted.
- [x] FTZ / DAZ in the default mode's XNNPACK-order float ops (2026-12-25).
      What XNNPACK does: `xnn_run_operator` (src/operator-run.c) passes `PTHREADPOOL_FLAG_DISABLE_DENORMALS` to every
      `pthreadpool_parallelize_*` call; pthreadpool then saves the FPU state, sets MXCSR |= 0x8040 (FTZ + DAZ; AArch64:
      FPCR.FZ + FZ16) and restores it afterwards, on the calling thread (inline path, `range <= 1` or no pool) and on
      every worker (`run_thread_function` in src/pthreads.c). Confirmed with the harness: an XNNPACK runtime invoked
      without the caller setting MXCSR, at 1 and 4 pool threads, flushes `subnormal * 2^100` to 0 (IEEE: 0x2b118000).
      x86 semantics, measured on this host: DAZ reads subnormal operands of arithmetic, compare, min / max (maxps then
      returns its second operand: two zeros), roundps / roundscale, getexp, rcp14, cvtps2pd as signed zeros; blends and
      bitwise ops are unaffected, as is vcvtph2ps (f16 subnormals stay exact); FTZ flushes a result that is tiny after
      rounding to 24 bits with an unbounded exponent, i.e. also exact tiny products (2^-65 * 2^-65) and products that
      round up to FLT_MIN in the subnormal format ((4095 * 2^-75) * (4097 * 2^-75) -> 0; FMA alike); vcvtps2ph ignores
      FTZ.
      Port: `XnnFpu` (XnnDenormals.cs) maps two 27 / 10-byte machine-code functions (stmxcsr / ldmxcsr; .NET exposes no
      MXCSR access; Linux x64 like the AMX / VNNI blobs) and sets FTZ + DAZ around the default mode's XNNPACK-order
      kernels (`using var ftz = XnnFpu.Enter()`, nested scopes are no-ops): Gemm.Run / RunBatched for packs made in the
      default mode (FULLY_CONNECTED, CONV_2D 1x1 / im2col, BATCH_MATMUL incl. the small-M path, the lowered SDPA),
      XnnDepthwise, the small-C direct conv, the qd8 / qb4w FULLY_CONNECTED and CONV_2D, the dynamic-range
      TRANSPOSE_CONV, XNNPACK average pool, MEAN / SUM rsum rows, the lowered composites (rms_norm, SDPA), float ADD / SUB /
      MUL / DIV / SQUARED_DIFFERENCE / MAXIMUM / MINIMUM and PRELU. The worker pool sets the same bits on its workers for
      the tasks of a scope (`WorkerPool.Run(..., ftz)`) and clears them when a worker starts (threads inherit MXCSR from
      their creator, which can be inside a scope: found by `FlushToZeroReachesPoolWorkersOnlyInsideAScope`).
      Emulating FTZ / DAZ instead (written first, then replaced): the GEMM / depthwise kernels cannot tell cheaply when
      a chain could see a subnormal (a sufficient test needs the smallest nonzero |activation| of every row, a pass over
      the input), and that pass cost 8% (GEMM) and 3.5% (depthwise) of float MobileNetV2 T=1 here; setting MXCSR costs a
      few ns per op.
      Fixes found along the way (the subnormal-rich cases exposed them; some are not about subnormals):
      * x86 without AVX: XNNPACK's f32 GEMM config is sse 4x8 load1 (nr 8) but FULLY_CONNECTED switches to the nr2
        config, `xnn_f32_gemm_minmax_ukernel_4x2c4__sse`, when `xnn_use_nr2(8, 2, N)` (N < 8, or N % 8 leaves more than
        1% overcompute and N % 2 less: N = 5, 70, 300 ...), and CONV_2D does for fewer than 8 output channels (IGEMM
        4x2c4: the k loop restarts per tap). The c4 kernels keep four k-lane partial sums per output (bias in lane 0),
        add (l0 + l2) + (l1 + l3), mask the activations where the packed weight is zero in a tap's last block, and clamp
        minps(max) then maxps(min). The port ran its 4x8 order there: 2899 / 23556 FC outputs and 230 / 11592 conv
        outputs differed on normal data on the SSE tier. Now `Gemm.XnnC4` (scalar, through XnnDenormals) for those
        shapes, and the sse gemm / igemm clamp order (min then max) elsewhere on that tier.
        2026-12-27: a 1x1 CONV_2D with one group, unit stride and no padding (more than 2 input + output channels) is
        XNNPACK's FULLY_CONNECTED (xnn_define_convolution_2d), so it takes FULLY_CONNECTED's xnn_use_nr2 choice, not
        the convolution's (`Conv.XnnKind`): a Keras-applications float model of the extra check set and its hybrid
        variant had 593 and 724 of 1056 outputs off the wheel's on the SSE tier (gdb arch mask), now 0; every other
        hashed model unchanged on every tier.
      * The XNNPACK delegate's activation range is [-inf, +inf] without an activation and [0, +inf] for RELU
        (ConvertActivationToOutputRange); the port clamped to ±FLT_MAX, turning inf outputs into FLT_MAX (DIV with
        RELU: 216 / 162 outputs of the cases). Default mode: `CalculateActivationRange(act, xnn: true, ...)` for FC, conv,
        depthwise, qd8 / qb4w FC, conv, transpose conv, average / max pool, binary ops; BATCH_MATMUL passes ±inf.
      * The GEMM epilogue added +0 for "no bias" (and bias-first chains), which turns a -0 result (possible under FTZ)
        into +0; it adds -0 now (the identity).
      * Depthwise edge pixels and the small-C direct conv skipped padded taps; XNNPACK multiplies its zero buffer there,
        which turns a flushed -0 accumulator into +0 when the weight is positive (the chains can then only differ in the
        sign of a zero result: a later nonzero product resynchronizes them). Depthwise edge pixels whose chain ends at
        ±0 are recomputed with a zero buffer for the padded taps (always reading it cost ~25% of the depthwise time of
        f_efficientnet_b0, whose 5x5 layers on 7x7 / 14x14 maps are mostly edge pixels); the small-C conv multiplies
        zeros for its edge pixels and vertically padded rows. The depthwise clamp is XNNPACK's dwconv order
        (vmaxps(min, acc), vminps(max, ·); sse: maxps(acc, min), minps(·, max)).
      * MAXIMUM / MINIMUM: maxps / minps return the DAZ-flushed zero (the port returned the raw subnormal); XNNPACK
        runs b op a ("ropc") when input 1 is broadcast along the innermost output dimension (`XnnFlipsOperands`).
      * Ops XNNPACK takes that the port runs as builtin kernels (default mode now XNNPACK's): NEG is 0 - x (+0 for ±0
        and subnormals, NaN quieted), ROUND is roundps (ties to even, -0 for -0.5 <= x < 0: 506 / 4099 normal values
        differed, the builtin RoundToNearest gives +0), FLOOR / CEIL of subnormals (DAZ: ±0, not -1 / 1), SQUARE
        (FTZ), RELU / RELU6 / RELU_N1_TO_1 (vmaxps(min, x) / vminps(max, ·) on the flushed input: -0 and NaN pass), PRELU
        (avx512f multiplies the lanes with x < 0 under DAZ, so negative subnormals pass unchanged; the avx / sse2 kernels
        select by the sign bit), MAX_POOL_2D inputs (DAZ, no initial -FLT_MAX).
      Checked with a single-op harness (port vs the pinned XNNPACK through its subgraph API, tier emulated, FTZ + DAZ;
      three input profiles: normal, tiny (subnormals, 2^-126..2^-107, ±0, ±FLT_MIN, moderate values) and mixed (values
      near 2^-63 so products land near FLT_MIN, subnormals, biases ~1e-30)), mismatching elements tiny / mixed per
      tier (avx512 / avx2 / avx / sse; normal-profile mismatches noted), before -> after:
      FC f32 1050/4, 1050/4, 1043/4, 1234/1326 (+2899 normal on sse) -> 0; CONV_2D 540/10, 540/10, 526/10,
      544/158 (+230 normal on sse) -> 0; DEPTHWISE 3175/122, 3175/122, 3174/132, 3172/132 -> 0; BATCH_MATMUL 296/0,
      296/0, 295/0, 295/0 -> 0; qd8 FC 0/16 -> 0; AVERAGE_POOL 346/1 -> 0; MEAN 1/0 -> 0; SUM, SOFTMAX 0 -> 0;
      ADD 917/118, SUB 843/158, MUL 387/332, DIV 1554/693, SQUARED_DIFFERENCE 0/201, MAXIMUM 448/174, MINIMUM 409/228,
      PRELU 253/139 (avx512) and 122/97 -> 0; NEG 1684/1003, SQUARE 0/674, FLOOR 745/291, CEIL 737/324, ROUND
      1605/1322 (+506 normal), RELU 1450/636, RELU6 1410/571, RELU_N1_TO_1 1470/637 -> 0 (all tiers alike); ABS 0;
      MAX_POOL 163/56 -> 52/21, all of them the sign of a zero result (see the open item below). Also at 4 port / 4
      XNNPACK threads with cases large enough for the pools.
      Golden: `xnnpack_f32_tier_golden.c` "denormals" (47 cases: FC incl. the nr2 shapes, conv 1x1 / im2col / IGEMM
      with C % 4 != 0 / small-C, depthwise incl. depth multiplier 2 and 5x5, average pool, the binary ops incl. the
      flipped broadcast and DIV + RELU, the unary ops, PRELU, MEAN / SUM, qd8 FC, BATCH_MATMUL incl. small-M, SOFTMAX;
      hashes for cases with more than 400 outputs); `XnnpackTierKernelsTests.SubnormalRichOpsMatchThisTiersXnnpack`
      (1 and 4 threads) and `FlushToZeroReachesPoolWorkersOnlyInsideAScope` pass on all four tiers; they fail with
      FTZ off (most FC / conv / depthwise / binary / PRELU / BATCH_MATMUL cases), without the worker propagation (4
      threads), without the sse nr2 kernel (sse tier) or without the depthwise zero-result recomputation.
      Cost (Sapphire Rapids 4 cores @ 2.1 GHz, a noisy shared host; tools/LiteRT.BenchmarkModel, 0.5 s warm-up, 1.5 s
      timed, base and new alternating, median of the per-run medians, new / base): final code, 9 rounds:
      mobilenet_v2 T=1 1.001, T=4 1.020; transformer T=1 1.023, T=4 0.948; f_efficientnet_b0 T=1 0.985, T=4 0.980
      (an earlier 9-round run: 1.028 / 1.014, 0.998 / 0.992, 0.993 / 1.014). Per op type (op profiling, 6-8 rounds,
      fastest run): mobilenet_v2 CONV_2D 1.014, DEPTHWISE 0.96-0.99, FC 1.03; transformer FC 1.01, SOFTMAX 1.01, MEAN
      1.07-1.18 (~25 us of ~10 ms), total 1.02. A scope costs ~9 ns. Recomputing every depthwise edge pixel with the
      zero buffer instead cost f_efficientnet_b0 5-8% (DEPTHWISE +28%), hence the -0 check.
- [x] MAX_POOL_2D under DAZ (zero signs of zero maxima): fixed 2026-12-26, see the next entry.
- [x] XNNPACK's MAX_POOL_2D, the rest of the pooling paths, dynamic-weight FULLY_CONNECTED, float TRANSPOSE_CONV and
      SUM / MEAN / REDUCE_MAX / REDUCE_MIN over any axes in the default mode (2026-12-26), each checked per x86 tier
      against the pinned XNNPACK (the single-op harness of the entry above: XNNPACK's subgraph API the way the delegate
      builds the node, tier emulated, FTZ + DAZ; inputs: normal, tiny and mixed profiles, plus NaN variants), 1 and 4
      threads on both sides:
      * MAX_POOL_2D (`XnnMaxPool`, port of `f32-maxpool/maxpool.c.in`, avx_u8 from AVX up, sse2_u4 below, same tree):
        per output pixel the taps are listed column-major (tap px · KH + py, `xnn_indirection_init_maxpool2d`) with
        their coordinates clamped into the image (edge pixels repeat, no padding value), consumed 9 per pass:
        pass 1 max(max(max(i0, i1), i8), max(i2, i3), ...) with unused taps = i0, then maxps(acc, min), minps(acc,
        max); each later pass maxps(previous output, its tree), minps(·, max) only (the activation's lower bound is
        applied in pass 1 only); an all-ones mask ORed in when any tap (or the previous output) is unordered, so a
        window with a NaN gives 0xFFFFFFFF. maxps returns its second operand unless the first is greater, DAZ reads
        subnormals as zeros. The port ran a raster-order max of the DAZ'd inputs: the zero sign of zero maxima and NaN
        windows differed. Also from the delegate / subgraph: 1x1 pools are a clamp (`VisitMaxPool2DNode` /
        `VisitAveragePool2DNode`), which XNNPACK elides to a copy without an activation (the port flushed subnormals
        and, for average pools, turned -0 into +0 with the builtin sum); max pools are split into a horizontal and a
        vertical pass like average pools (`decompose_separable_pooling_node` applies to both, now shared); pools whose
        stride exceeds the window are not delegated (`CheckPoolingParams`): builtin kernels. With MXCSR DAZ available
        (`XnnFpu`) the vector paths use maxps / minps directly (they flush their operands), and the channel tail is an
        overlapping vector (a pass is idempotent per lane). AVERAGE_POOL_2D: the clamp is maxps(acc, min), minps(·,
        max), which drops a NaN sum to min (-inf without an activation); the port used IEEE max / min (Vector.Max
        propagates NaN).
      * FULLY_CONNECTED with runtime weights (the delegate's DYNAMIC_FULLY_CONNECTED, which LiteRT-LM sets): XNNPACK
        packs the weights on every run and runs its f32 GEMM; the port's small-M shortcut (TensorPrimitives.Dot per
        output, M <= 4) is gone, runtime weights are packed per invoke for the XNNPACK-order GEMM, except tensors
        that are the output of a DEQUANTIZE / DENSIFY of a constant (`TfLiteTensor.QuasiStatic`; the delegate's
        `quasi_static_tensors`, unpacked once and packed as static weights), which are packed once.
      * TRANSPOSE_CONV (float; `TransposeConvXnnF32.cs`, was optimized_ops::TransposeConvV2 in both modes): XNNPACK's
        deconvolution: is_subconv2d (a stride above 1, neither stride above the kernel) splits the outputs into
        stride_h · stride_w phases, each output's chain is bias, then for its sub-kernel's taps (ky ≡ (oy + pad_top)
        mod stride_h ascending, kx likewise) × input channels one FMA (mul + add on AVX / SSE) each, taps outside the
        image multiplying the zero buffer; otherwise every tap in ky, kx order. Per phase the port builds cache-sized
        im2col chunks and runs the XNNPACK-order GEMM (`XnnGemmKind.Convolution`: the nr2 4x2c4 kernel on SSE below 8
        output channels, like `xnn_create_deconvolution2d_nhwc_f32`); with at most 16 output channels the GEMM runs
        transposed (channels × pixels, rows packed straight from a zero-padded planar copy of the input, the bias a
        leading k term after a -0 start: the same chains) because a GEMM 8 or 16 outputs wide wastes most of each
        vector; all (phase, batch, chunk) items in one parallel dispatch.
      * SUM / MEAN (any axes; `XnnReduce`, was XNNPACK's rsum for the last axis only): XNNPACK normalizes the shape
        (size-1 dimensions dropped, adjacent reduced / kept dimensions merged, padded to six alternating dimensions);
        innermost reduced: every output +0, then += rsum(row) · scale for each row of the outer reduced dimensions;
        otherwise (rdsum 7p7x) each channel +0 + ((((+0 + x0) + x1) ...) · scale) per outer reduced index, scale =
        1 / count (MEAN; the port divided) or 1. REDUCE_MAX / REDUCE_MIN (the port: TensorPrimitives.Max / Min, IEEE):
        rmax / rmin avx512f_u64_acc4, avx_u32_acc4, sse_u16_acc4 (four accumulators from the identity ∓inf, merged
        (0, 1), (2, 3), (0, 2), the tail into every lane, on SSE into lane 0 only, then GCC's _mm512_reduce_max_ps
        tree or the avx / sse2 movehl tree), rdmax / rdmin 2p2x sequential per channel; maxps / minps semantics, DAZ.
      Mismatching elements tiny / mixed / normal profile per tier (avx512 / avx2 / avx / sse) before -> after (new
      harness cases: max / average pools with relu, NaNs, 5x4 and 6x6 windows, 1x1, the 5x5 decomposition; dynamic
      FC M 1..9 with none / static / dynamic bias; 13 TRANSPOSE_CONV shapes incl. stride 1 and stride 3 > kernel 2,
      1 .. 32 output channels; 18 reduction shapes × 4 ops): MAX_POOL 393/586/448 of 16398 on every tier (the
      original four cases 0/52/21) -> 0; AVERAGE_POOL 393/485/427 -> 0; FC dynamic 4461/1324/3523, 4522/1336/3503,
      4537/815/3232, 3929/590/1915 of 25272 -> 0; TRANSPOSE_CONV 11435/5219/5067, 11435/5219/5067, 11187/4638/3993,
      11340/4640/4035 of 87432 -> 0 (0 of 305808 with three larger cases); SUM 30/212/33 (sse 33/211/33), MEAN
      157/322/164 (sse 155/323/164), REDUCE_MAX 0/139/76 (avx2 / avx / sse 0/140/77), REDUCE_MIN 0/147/54 of 2715
      -> 0. Left: the NaN payload of a SUM / MEAN with two or more NaNs in one output (24 / 12 of 6162 in the NaN
      variants): it depends on which operand of each add the compilers put first.
      Golden: 34 more "denormals" cases in `xnnpack_f32_tier_golden.c` (81 in all; hashes for the large ones)
      run by `SubnormalRichOpsMatchThisTiersXnnpack` at 1 and 4 threads on all four tiers; reverting Pooling.cs,
      XnnAvgPool.cs, FullyConnected.cs or ReduceOps.cs to the previous commit or turning the XNNPACK TRANSPOSE_CONV
      off fails 8, 1, 4, 7 and 9 of them. `ParallelReduceTests`' float reference follows the default mode's rdsum
      formula.
      Cost (Sapphire Rapids 4 cores @ 2.1 GHz, tools/LiteRT.BenchmarkModel, base and new alternating, 9 rounds, median
      of the per-run medians, new / base; noise about ±3 %, more on the T=4 runs): T=1 f_nasnet_mobile 0.986,
      f_resnet50 0.997, f_convnext_tiny 1.005, f_efficientnet_b0 1.016, transformer 1.004, a three-layer
      TRANSPOSE_CONV decoder (32x32x64 -> 32 / 16 / 8 channels, k3 s2, k4 s2, k3 s1) 0.739; T=4 0.996, 0.992, 0.950,
      0.995, 1.034, decoder 1.083 (a 7-round run: 0.998; a 9-round run on a quiet host: 1.067, base 780 us steady:
      the first layer, 32 output channels on the direct path, is ~30 % slower at 4 threads, the im2col traffic; the
      transposed path is slower still there). MAX_POOL_2D of f_nasnet_mobile 330 -> 210-320 us.
      Dynamic FC (runtime weights, M <= 4, in-process): 1.6-4.5x faster than the Dot shortcut. One slower case:
      fp16_weights_cnn's FULLY_CONNECTED (M 1, K 1024, N 10, weights from a DEQUANTIZE) 0.85 -> 1.8 us: XNNPACK's
      single FMA chain per output over K = 1024 is latency bound (the Dot shortcut used several partial sums).
- [ ] Platforms without `XnnFpu` (Windows, macOS, ARM, x86 without the mapped code; audit 2026-12-27: Linux arm64
      has it since 2026-12-26 e, `NativeCode` maps code on Linux x64 / arm64 only): the kernels run without FTZ /
      DAZ, so subnormal inputs or results can differ from XNNPACK there (XnnUnary, the qd8 / c4 scalar paths and the
      DAZ emulations of MAXIMUM / MINIMUM / clamp / NEG / ROUND / FLOOR / CEIL / SQUARE / MAX_POOL / REDUCE_MAX /
      REDUCE_MIN still match; SUM / MEAN and TRANSPOSE_CONV rely on the MXCSR bits).
      Windows x64 could use the same code with the Microsoft x64 ABI (no red zone) or `_controlfp_s(_DN_FLUSH)`; untested.
- [ ] ELU on the SSE tier: the NaN payload of negative NaN inputs depends on the element's position in XNNPACK too.
      Its `sse2_rr2_lut16_p3_u12` kernel is unrolled 3x and GCC commutes the third stream's addps / mulps differently:
      for x = 0xff800804 elements 8..11 of every 12 give 0x7fd837f0 (the quieted table-derived NaN), the others
      0xffc00804 (x quieted), and the tail loop the latter (checked with the harness); its thread tiles shift that
      phase. Not reproduced (10,241 of 2^32 inputs in the exhaustive check, NaN payloads only). Rechecked 2026-12-26:
      the payload depends on the element's offset within XNNPACK's tile of the unary operator's parallelization (the
      tile size follows the thread count and block size), so matching it needs that tiling on the port's side, plus a
      position-dependent select on the SSE ELU path for negative NaNs; left as is.
- [ ] XNNPACK-order float ops not covered by the FTZ / DAZ work: f16 ops (XnnHalfUnary, HalfOps; f32 arithmetic of
      f16 values is rarely subnormal). (TRANSPOSE_CONV, SUM / MEAN over any axes and the dynamic-weight FC: done
      2026-12-26.)
- [x] Float ops the XNNPACK delegate takes that the default mode still ran as builtin kernels, and XNNPACK's clamp
      rewrites (2026-12-26 b; checked per x86 tier with the harness — pinned XNNPACK through the subgraph API like the
      delegate, FTZ + DAZ, normal / subnormal-rich / mixed inputs, each also with NaNs — at 1 and 4 threads on both
      sides). Mismatching elements before -> after, per tier avx512 / avx2 / avx / sse:
      * RESIZE_BILINEAR (`XnnResizeBilinear`, was reference_ops::ResizeBilinear; a constant size tensor, like
        VisitResizeBilinearNode): xnn_indirection_init_resize_bilinear2d_hwc_f32's source pixels and weights (align
        corners: scale (in - 1) / (out - 1); legacy: in / out, y · scale capped at in - 1; half pixel: y · scale +
        (0.5 · scale - 0.5) clamped to [0, in - 1]) and the ibilinear sse kernel every x86 tier uses (top = tl + (tr -
        tl) · αx, bottom likewise, out = top + (bottom - top) · αy, multiplies and adds, no FMA). 30 shapes × legacy /
        align_corners / half_pixel_centers (up- and downscale, 1x1 in or out, 33 channels): 114993/104355/173877/
        155539/106625/97410 of 1687644 (normal / +NaN, tiny / +NaN, mixed / +NaN) on every tier -> 0.
      * QUANTIZE float -> int8 / uint8, per tensor (`XnnConvert`, was AffineQuantize: round half away of x / scale):
        the f32-qs8 / qu8 vcvt kernels of every tier: x · (1 / scale) (DAZ), minps(·, 32767) (NaN -> 32767),
        cvtps2dq (round to nearest even, INT_MIN below range), packssdw, paddsw zero point, packsswb / packuswb. 5
        scale / zero point cases with ties and out-of-range inputs: 134/285/181/308/149/261 of 30930 on every tier ->
        0. Not for a Float16 input (HalfDispatch widens it; XNNPACK would run its f16 -> qs8 convert, not ported).
      * MAXIMUM / MINIMUM with a static scalar operand (`XnnClamps.StaticScalarClamp`):
        optimize_common_subgraphs_min_max_to_clamp makes it the clamp node [c, +inf] / [-inf, c] (either operand
        order; not when the scalar has the higher rank), and a zero constant is read back as +0 (IS_ZERO): MAXIMUM(x,
        -0) gives +0 for negative x, NaN passes the clamp where vmaxps(x, c) returned c. maxc 531/677/965/1096/725/801
        of 24744, minc 0/108/254/302/71/184 of 18558 on every tier -> 0.
      * Clamp merging (`Subgraph.FuseXnnClamps`, optimize_common_subgraphs_merge_clamps): a clamp node (RELU / RELU6 /
        RELU_N1_TO_1, a 1x1 pool, MAXIMUM / MINIMUM with a static scalar) whose input has no other reader and is not a
        graph output folds into the bounds of its producer when that has them (CONV_2D, DEPTHWISE_CONV_2D,
        FULLY_CONNECTED incl. dynamic weights / qd8 / qb4w, TRANSPOSE_CONV, AVERAGE_POOL_2D, MAX_POOL_2D: has_clamp),
        chains of clamps into the same producer (bounds min(max(bound, lo), hi)); the producer applies them through
        `KernelUtil.XnnActivationRange` and the elided node copies its input (nothing when it was in place). The pools
        and the sse GEMMs clamp with maxps(acc, min), so a -0 against a zero bound becomes +0 there; the clamp node
        kept -0. Producer + tail pairs (none / relu / relu6 / relu_n1_to_1 / max(x, 0) / max(0, x) / max(x, -0) /
        min(x, 6) / min(-1, x) / relu then relu6, producers with no / relu / relu6 activation), mismatches from the
        tails before: pools (2x2 s2, 3x3 s1, avg and max) with a clamp tail 29 + 8 + 220 + 243 on every tier, the sse
        tier's conv / FC / TRANSPOSE_CONV with a max(0, x) tail 1 (-0 outputs are rare in the data), all producers
        with a MAXIMUM / MINIMUM tail 1.4k-29k per producer -> 0, except two producer-only NaN issues that are there
        without any tail too (below). A clamp merged into a clamp gives the same bits as both nodes (checked: relu /
        relu6 / 1x1 pools after clamps, binary ops with an activation), so those stay separate.
      Golden: 27 more "denormals" cases (108): 8 RESIZE_BILINEAR, 4 MAXIMUM / MINIMUM with a scalar, 10 ops with a
      "tail" (the generator's add_tail), 5 QUANTIZE; turning each fix off fails 8, 3, 5 (+3 on the sse tier) and 5 of
      them on every tier. `XnnClampFusionTests`: merge, chains, scalar clamps, exact mode, graph-output and two-reader
      inputs. LiteRT suite 4059 / 4059 on every tier, extra goldens 2414 / 2414. Golden models whose default-mode
      outputs changed (hashes over normal / subnormal / NaN inputs, 518 models, 1 and 4 threads): RESIZE_BILINEAR
      (resize_bilinear, resize_bilinear_align, gpu_noop_transforms) and float-input int8 models (QUANTIZE: q_float_io,
      q_sum_prod, q_broadcast_binary, q_broadcast_long_rows, q_e2e_attention, q_e2e_cnn) only.
      (CAST f32 <-> f16, DEQUANTIZE, the odml composites and the MediaPipe custom ops: checked 2026-12-26 c, below.)
- [x] The remaining delegate ops per x86 tier (2026-12-26 c; Sapphire Rapids, 4 cores @ 2.1 GHz). Harness: the pinned
      XNNPACK driven like the delegate (FTZ + DAZ, tier emulated by masking the hardware config), the odml composites
      lowered by the delegate's own Visit*CompositeNode / VisitDotAttentionNode code (compiled from
      xnnpack_delegate.cc with its check helpers stubbed); inputs normal, subnormal-rich, NaN / inf, at 1 and 4
      threads on both sides. Mismatching outputs before -> after, per tier avx512 / avx2 / avx / sse:
      * CAST f32 -> f16 of a dynamic input (xnn_unary_convert): XNNPACK's kernels without F16C (avx / sse41 / sse2:
        integer and scaled-float tricks) give every NaN 0x7E00 with its sign; F16C / AVX-512 (vcvtps2ph) keep the
        payload like `(Half)x`. 0/0/3295/3295 of 24576 -> 0 (`CastKernel`, keyed on x86 without AVX2: .NET exposes F16C
        only with AVX2). Then every one of the 2^32 float32 inputs on every tier: 0. CAST f16 -> f32 (every f16):
        0 before and after. Subnormal float32 inputs round to ±0 either way.
      * DEQUANTIZE int8 / uint8 (dynamic, per tensor; every input value, 9 scale / zero point cases incl. scales near
        FLT_MIN and 1e38): 0 before and after (the double product rounded once equals XNNPACK's float product; a normal
        scale cannot give a subnormal output). Constant DEQUANTIZE (int8 / f16 weights) is unpacked by the delegate with
        TFLite's own reference code, which the port runs too.
      * QUANTIZE f16 -> int8 / uint8 (was the float path on the widened input: round(x / scale)): XNNPACK has an
        f16 -> qs8 micro-kernel only with F16C (xnn_is_f16_compatible_config): avx512skx (x · f16(1 / scale) like the
        float kernel) on AVX-512, scalar_imagic elsewhere (x · f16(1 / scale) + 12582912, int32 clamp; -NaN / -inf give
        -128); no f16 -> quint8 kernel and no f16 kernel without F16C: the reference (x · (1 / scale) + zp in float,
        NaN -> 0, nearbyint). Every f16 value with 10 scale / zero point cases (incl. 1 / scale beyond f16 range):
        int8 10729/10729/10638/10638, uint8 10639 on every tier, of 393216 -> 0 of 655360 (`XnnConvert.QuantizeHalf`).
      * odml composites (the odml_composites / xnn_f32_odml_* golden models' shapes and attributes), outputs other
        than NaN payloads: rms_norm 0/0/84/84, sdpa 0/0/0/6330, swiglu 447/0/2530/2522 (of 106980 / 30272 / 28480) -> 0:
        - FP16 composites without F16C (avx / sse tiers): XNNPACK has no f16 kernels there, and its subgraph rewrite
          (cvt_to_fp32.cc, xnn_subgraph_fallback_from_fp16_to_fp32) runs the f16 ops in fp32 with converts only where
          an f16 value is needed: swiglu = the fp32 subgraph on the widened inputs, one f16 rounding at the output (so
          the FP16 silu swiglu is lowered there too, no longer the decomposition);
          rms_norm keeps x · inv_rms in fp32 (inv_rms rounded to f16 by its convert node). The port ran the
          decomposition (silu: "no f16 sigmoid", wrongly assumed to fail the delegate) or the f16 kernels.
        - FP16 approximate GELU on AVX512-FP16 CPUs (Sapphire Rapids): XNNPACK picks
          xnn_f16_vapproxgelu_ukernel__avx512fp16_rational_6_4_div (native f16 arithmetic, p · vrcpph(q)), not the
          f32-accumulating avx512f kernel. Ported (`XnnHalfUnary.ApproxGeluFp16`, vectorized: each f16 operation as
          the f32 / f64 result rounded to f16 with the 1.5 · 2^(e + 13) trick; vrcpph from a 1024-entry significand
          table read on this CPU). Every f16 input: 40119 -> 0 of 65536. The ai-edge-litert wheel (clang build, AUTO
          resolver) on this CPU agrees: its FP16 swiglu / rms_norm golden models give the port's output bit for bit
          (golden inputs and random f16 bit patterns, 1 and 4 threads; NaN payloads aside). The models'
          `output_xnnpack_0` arrays were recorded on an AVX-512 CPU without FP16, so OdmlCompositeTests compares the
          tanh GELU bit for bit only there (and not at all on the fp32 fallback tiers: XnnpackTierKernelsTests' "odml"
          cases cover both).
        - MQA attention on the sse tier: XNNPACK lowers it to dynamic fully connected layers, which take the nr2
          (4x2c4) kernel for narrow outputs (xnn_use_nr2); the port packed them as batch matmuls. NaN accumulators of
          the direct probs · v path became +inf in XNNPACK's sse GEMM clamp (minps(acc, +inf)) and NaN in the port.
        - Remaining: NaN payloads only (NaN / inf inputs: rms_norm 15441/14443/19135/19163, sdpa 3329/3384/4277/0,
          swiglu 31/0/0/31): which of several NaNs a reduction, softmax or GEMM keeps (compiler-chosen operand order,
          see the SUM / MEAN item).
      * f16 multiply (the swiglu products): both operands NaN -> the first operand's NaN quieted (vmulps), made
        explicit (the JIT may commute the product): 10 -> 0 of 65536 on avx2; on avx512 XNNPACK's vmulph returns the
        other NaN in 30 such cases (not reproduced).
      * MediaPipe ops: MaxPoolingWithArgmax2D (xnn_f32_argmaxpool_ukernel_9p8x__sse2_c4 on every x86 tier): compares
        and maxps under DAZ, 9 taps per pass (missing ones repeat the first), so a subnormal maximum comes out as ±0
        and ties between subnormals keep the first: values 130, indices 58 of 2720 (subnormal profile) on every tier ->
        0 of 3152. Convolution2DTransposeBias ran a scatter with TensorPrimitives.Dot, not XNNPACK's deconvolution:
        17776/17748/16471/19194 of 51008 -> 0 (now TRANSPOSE_CONV's XNNPACK-order kernel, `XnnF32Deconvolution`; the
        avx tier keeps 1281 NaN payloads, the GEMM item below). MaxUnpooling2D: 0 before and after.
      * Dynamically quantized FULLY_CONNECTED with NaN / inf in input rows (one NaN per row, NaN / ±inf at every 13th,
        NaN at row ends; int8 and int4 filters): the row's min / max (xnn_f32_rminmax: four accumulators, the tail
        broadcast (avx512f / avx) or in lane 0 (sse), the horizontal reduction in XNNPACK's operand order: which NaN
        survives), xnn_qd8_asymmetric_quantization_params with math_min_f32 / math_max_f32 (b < a ? b : a: a NaN
        maximum gives scale NaN and zero point -128), the convert's minps(x · scale, 32767) (NaN -> 127), and the
        output clamp: the C kernels compute max_ps(acc, min) first (NaN -> min), the amd64 avx512vnni assembly qc8w
        kernel vminps / vmaxps with the accumulator second (NaN kept). int8: 2050/2149/2189/2191 of 2964 -> 0 (int4:
        0 of 2640) at 1 and 4 threads. (The previous round's 2611/2599/2064/5400 came from a different harness.)
      Golden: 35 more "denormals" cases in `xnnpack_f32_tier_golden.c` (143): cast16, q16, f16un (approximate GELU,
      sigmoid, multiply over every f16), mpargmax, mpdeconv, qd8 with NaN modes and int4 filters, and "odml" (eight
      composite golden models, lowered by `tools/golden/xnnpack_odml_lowering.cc`, the delegate's functions extracted
      from xnnpack_delegate.cc). `SubnormalRichOpsMatchThisTiersXnnpack` (1 and 4 threads) passes on all four tiers;
      reverting each fix fails it: CAST (avx, sse), f16 QUANTIZE (every tier), avx512fp16 approximate GELU (avx512),
      fp32 fallback (avx, sse), MQA nr2 / NaN clamp (sse), argmax DAZ (every tier), MediaPipe deconvolution (every
      tier), qd8 row quantization (every tier), qd8 output clamp (avx512, avx2). The f16 multiply's NaN order passes
      either way there (the JIT happened to keep the order in the test; the harness showed 10 mismatches).
      Cost (benchmark_model port, base = the previous commit, alternating, 9 rounds, medians of per-run medians, us,
      T=1 / T=4; noise ±3 %, more at T=4 and for runs of a few us): resnet50 2093 -> 2072 / 1333 -> 1305,
      efficientnet_b0 2862 -> 2822 / 2116 -> 2113, mobilenet_v3_small 450 -> 458 / 521 -> 531, mobilenet_v2
      8252 -> 8468 / 2864 -> 2753 (an earlier T=1 run: 8856 -> 8843), MediaPipe deconvolution (same) 4 -> 2 / 4 -> 2,
      fp16 swiglu (approximate GELU) 2 -> 1 / 2 -> 1, MQA sdpa 12 -> 11 / 12 -> 11, sdpa decode 46 -> 46 / 20 -> 22
      (an earlier run: 22 -> 21). A first version of the rminmax tail (one broadcast min / max per leftover element)
      cost efficientnet_b0's qd8 convolutions 30 %; folding the tail first (`TailFold`) removed it. The scalar
      avx512fp16 GELU emulation cost 5x on its op; vectorized it is faster than the f32-accumulating path was.
- [ ] AVX tier (no AVX2) FULLY_CONNECTED / CONV_2D / TRANSPOSE_CONV with two or more NaNs in one output's chain: the
      NaN payload differs (XNNPACK's avx kernels keep the accumulator's NaN, the port the product's: 264 of 672 conv,
      60 of 60 FC outputs of the NaN-injected harness cases). Swapping the add operands in Gemm's non-FMA
      MultiplyAddEstimate path (Avx.Add / Sse.Add either order) changed nothing: the JIT picks the order itself.
      Rechecked 2026-12-26 c with DOTNET_JitDisasm: on that tier Vector<float> is 128-bit and Kernel6 emits
      `vaddps acc, prod, acc` for rows 0-2 and `vaddps acc, acc, prod` for rows 3-5 (register allocation). No
      cost-free deterministic form: acc - (-prod) flips the sign of NaN operands, negated packed weights flip NaN
      weights, and fixing NaN outputs afterwards needs a per-tile NaN test plus a scalar recompute in every GEMM /
      IGEMM / deconvolution path. Also whether XNNPACK keeps the accumulator's NaN is GCC's register choice in the
      harness build (upstream builds with clang). Left open.
- [ ] Open from 2026-12-26 c: ConvQd8 splits a large image's min / max across threads (combined with MathF.Min /
      Max), so with NaNs in a conv input at 4 threads the row parameters can differ from XNNPACK's single rminmax;
      the qc2w (int2) GEMM's output clamp order is assumed to be the C kernels'; vrcpph's table was read on Sapphire
      Rapids (other AVX512-FP16 CPUs not checked); f16 ops other than the odml composites' (HalfOps, XnnHalfUnary
      elsewhere) are not checked against XNNPACK's per-op f16 kernels or its fp32 fallback (which also applies on
      AVX2 CPUs to unary f16 ops whose kernel is scalar with element tile 1); the f16 GELU's NaN payloads (2044 of
      65536 on avx512 / avx2: the reference build's soft-float conversions give 0x7E00); the harness XNNPACK is built
      with GCC while upstream builds with clang, so NaN-payload choices that depend on the compiler's operand order
      may differ from the shipped binaries.
- [x] Float TRANSPOSE_CONV in the default mode at 4 threads (2026-12-26 b): the regression of the XNNPACK-order path
      was the work split (every task took every Tasks-th chunk, so the planar rows a task read came from other cores'
      BuildPlanar shares and the outputs of a band went to four cores) and the transposed path's scalar scatter.
      Items are now ordered by their position in the phase (phase row for the planar blocks) and split into
      contiguous shares (`BuildOrder`), and the [out_c, pixels] blocks go back to NHWC through 8x8 register transposes
      (`Scatter`). Same chains, bit-identical outputs (hashes of the decoder, its three layers and the TRANSPOSE_CONV
      goldens on all four tiers at 1 and 4 threads). Decoder per node at T=4 vs the commit before the XNNPACK-order
      path: layer 1 (32 channels, direct) 139 -> 108 us, layer 2 (16 channels, planar) 345 -> 262 us, layer 3 (8
      channels) 354 -> 208 us, the RELU 10 -> 8 us; whole model 0.69x that commit. The FULLY_CONNECTED of
      fp16_weights_cnn (M 1, K 1024, N 10, DEQUANTIZE weights) packs once (checked: one PackRowMajorNK per session);
      its 1.7 us is one dependent FMA chain of 1024 per output (XNNPACK's 1x16 kernel; a bare 1024-FMA chain takes
      1.44 us on this host), so it cannot get faster bit-identically.
      Cost of this round (Sapphire Rapids, 4 cores @ 2.1 GHz, tools/LiteRT.BenchmarkModel, previous commit and new
      alternating, 9 rounds, median of the per-run medians, new / previous; noise about ±3 %, more at T=4): T=1
      TRANSPOSE_CONV decoder 0.880, RESIZE_BILINEAR 80x80x64 -> 160x160 0.186 (2.90 -> 0.54 ms), conv / pools /
      RESIZE_BILINEAR model 0.789, fp16_weights_cnn 1.00 (3 us), q_mobilenet_v3_small 1.045 (QUANTIZE 12.7 -> 12.6 us
      in an op profile; whole model min 0.966 / median 1.010 in a 7-round rerun), q_efficientnet_b0 1.012, f_resnet50
      0.998, mobilenet_v2 1.006; T=4 0.743, 0.072, 0.581, 0.75 (3 vs 4 us), 1.039, 1.007, 0.975, 0.983.
- [ ] NaN payloads of SUM / MEAN outputs with two or more NaN inputs (x86 addps returns its first operand's NaN; which
      operand comes first is the compiler's choice in both XNNPACK and the JIT).
- [x] Other float kernels in XNNPACK's exact order where dynamic quantization downstream makes 1-ULP differences
      visible (BATCH_MATMUL). XNNPACK's choice is ISA-specific (AVX-512 vs AVX vs NEON), so this can only match per
      ISA. Note: the `ai-edge-litert` wheel's builtin float GEMM is built without FMA (separate multiply and add), the
      port uses FMA like XNNPACK. Audit 2026-12-27: float BATCH_MATMUL runs XNNPACK's batch matrix multiply in the
      default mode (`MatMulAndResize.cs`: `XnnGemmKind.BatchMatMul` packing, FTZ + DAZ; exact mode keeps the builtin
      order), and the LLM prefill check below matched XNNPACK op by op. 2026-12-27: the float `batch_matmul*` and
      `exact_f32_batch_matmul{,_adj_y}` goldens now carry `output_xnnpack_*` (the wheel's AUTO path, AVX-512 host) and
      `output_xnnpack_arm64_*` (aarch64 wheel under qemu, identical to the x86 arrays); `XnnpackFloatKernelsAreBitExact`
      holds them bit for bit on the AVX-512 / FMA3 tiers (XNNPACK's avx512f and fma3 kernels give the same chains) and
      `XnnpackArm64OutputsAreBitExact` on Arm64; the AVX / SSE tiers get the float tolerance there (XNNPACK's avx / sse
      kernels multiply and add separately: 13-4266 values per case differ from the recording). Checked against the pinned
      XNNPACK with its tiers masked (the delegate's subgraph: transpose for adj_x, TRANSPOSE_B, static B for a constant
      rhs): the port is bit-exact on all four tiers, no mismatch found.
- [x] Testing note: in .NET 11 `DOTNET_EnableAVX512F=0` no longer disables AVX-512 (`Avx512F.IsSupported` stays true);
      use `DOTNET_EnableAVX512=0` for the FMA3 tier (`DOTNET_EnableAVX2=0`: AVX tier, `DOTNET_EnableAVX=0`: SSE tier).
      (Audit 2026-12-27: a note, not a task; CLAUDE.md's Build & test section states it.)

---

## CPU benchmark vs XNNPACK (2026-12-23, after the XNNPACK-order float kernels)

Interleaved min-of-3 rounds, min latency in us, `--num_runs=50`; upstream = ai-edge-litert 2.5.0 `OpResolverType.AUTO`
(XNNPACK), port = default mode. 4-core Xeon @ 2.1 GHz (AVX-512, AMX) VM; timings vary by 10-15% between runs.

| Model | XNNPACK T=1 | port T=1 | ratio | XNNPACK T=4 | port T=4 | ratio |
|---|---|---|---|---|---|---|
| mobilenet_v2 | 7368 | 6111 | 0.82 | 2395 | 2304 | 0.96 |
| mobilenet_v2_int8 | 3564 | 2725 | 0.76 | 1222 | 1450 | 1.18 |
| transformer | 8887 | 7231 | 0.81 | 3202 | 3143 | 0.98 |
| transformer_int8 | 12324 | 4981 | 0.40 | 13295 | 4023 | 0.30 |
| f_convnext_tiny | 30535 | 18054 | 0.59 | 9360 | 5451 | 0.58 |
| f_densenet121 | 6753 | 6028 | 0.89 | 2940 | 3130 | 1.06 |
| f_efficientnet_b0 | 2556 | 2522 | 0.98 | 1705 | 1588 | 0.93 |
| f_mobilenet_v3_small | 395 | 378 | 0.95 | 394 | 339 | 0.86 |
| f_nasnet_mobile | 30714 | 20194 | 0.65 | 15316 | 10758 | 0.70 |
| f_resnet50 | 19829 | 15940 | 0.80 | 3836 | 3288 | 0.85 |
| h_convnext_tiny | 40552 | 3274 | 0.08 | 13227 | 2796 | 0.21 |
| h_densenet121 | 1481 | 1262 | 0.85 | 1873 | 1706 | 0.91 |
| h_efficientnet_b0 | 2129 | 2285 | 1.07 | 2177 | 1950 | 0.89 |
| h_mobilenet_v3_small | 405 | 287 | 0.70 | 402 | 373 | 0.92 |
| h_nasnet_mobile | 24301 | 22081 | 0.90 | 17307 | 13522 | 0.78 |
| h_resnet50 | 1875 | 1632 | 0.87 | 1280 | 1148 | 0.89 |
| q_convnext_tiny | 43237 | 2758 | 0.06 | 18969 | 2012 | 0.10 |
| q_densenet121 | 1262 | 996 | 0.78 | 1366 | 918 | 0.67 |
| q_efficientnet_b0 | 1006 | 1171 | 1.16 | 942 | 839 | 0.89 |
| q_mobilenet_v3_small | 980 | 249 | 0.25 | 1355 | 281 | 0.20 |
| q_nasnet_mobile | 90720 | 13030 | 0.14 | 41611 | 8822 | 0.21 |
| q_resnet50 | 1857 | 1445 | 0.77 | 883 | 806 | 0.91 |

Faster or within 5%: 20 of 22 at T=1 (behind: h_efficientnet_b0 1.07, q_efficientnet_b0 1.16) and 20 of 22 at
T=4 (behind: mobilenet_v2_int8 1.18, f_densenet121 1.06). Rechecked with 8 rounds: q_efficientnet_b0 T=1 1.00,
h_efficientnet_b0 T=1 0.94, f_densenet121 T=4 1.05, mobilenet_v2_int8 T=4 1.14. The int8 MobileNetV2 gap is thread
scaling: the port is 1.3x faster than XNNPACK at T=1 but scales 2.1x to T=4 (XNNPACK 2.9x); the 7x7 / 14x14 AMX
convolutions and small-map depthwise layers barely speed up with threads. Raising the AMX parallel threshold
(1<<18 MACs) to 4M-64M made every int8 model slower; restricting AMX to M >= 16 / 32 rows was inconclusive (noise).
Follow-up (2026-12-23): int8 ADD now splits across threads from 8K elements (was 32K). Its inputs come from
convolutions whose rows were spread over the cores, so a single thread read most of them from other cores' caches:
the 28x28x32 adds went from 10 to 5 us at T=4, and int8 MobileNetV2 T=4 is now 1.09x XNNPACK (8 interleaved rounds).
Tried and reverted, all slower or within noise: (a) choosing the AMX block shape (16/32 rows x 1..4 panel pairs) by
a greedy-schedule cost model; (b) column-major AMX block order for small M, so each thread owns whole weight panels
(every thread then flips all of A: +20% on the 14x14 / 7x7 convs); (c) a row x channel grid for depthwise layers
whose rows do not divide by the thread count (cross-core reads made the depthwise and the next pointwise
conv slower). Single-op timings (perf available via linux-tools: `perf record` with `DOTNET_PerfMapEnabled=1
DOTNET_EnableWriteXorExecute=0`) put the 1x1 convs at parity with XNNPACK at T=1; the per-op epilogue
(fp32 requantization, already XNNPACK's instruction sequence) is ~45% of a K=64 conv.
Follow-up (2026-12-24): MEAN / SUM split across threads. int8 means over a contiguous block of leading axes (global
pooling, squeeze-excite) of at least 64K elements sum row ranges per thread into int32 partials (AVX-512 only;
integer sums, so bit-identical); float means / sums over non-last axes split their output columns into 16-wide blocks
(same per-element addition order as before, register accumulation instead of a store and reload per row). In-process
A/B at T=4 (40 rounds x 20 invokes, toggled), the 17 Mean ops of q/h/f_efficientnet_b0 took 76 -> 65, 111-139 ->
99-127 and 105-115 -> 90-108 us per invoke; whole-model medians moved by under 1% (below this host's noise).
Tried and reverted (2026-12-24): fusing a DEPTHWISE_CONV_2D with the 1x1 stride-1 CONV_2D that is the only reader of
its output into one parallel dispatch per row band (each task ran its depthwise rows, then the pointwise GEMM of the
same pixels; bit-identical to unfused, the pointwise output kept off the depthwise input in the arena plan). On the
Sapphire Rapids host (AMX) in-process A/B medians had improved ~3% (int8 MobileNetV2 T=4 1394 -> 1349 and 1462 ->
1407 us, T=2 ~2%, float ~1-2%), but on the Cascade Lake host below nearly every fused pair was slower than its two nodes
unfused (int8 T=4 per-op sums 9588 -> 9719 us, float 7460 -> 7572; whole-model medians within +-1%): each band
reads all of the pointwise weights while the unfused GEMM splits them, and without AMX that costs more than the
saved fork-join. Not worth ~600 lines that only pay off on one host.

### Cascade Lake host (2026-12-24)

The VM moved to a 4-core Xeon @ 2.8 GHz, Cascade Lake (AVX-512F/BW/VNNI, no AMX, no AVX-VNNI). 16 interleaved
rounds, median of per-run medians, us (XNNPACK = ai-edge-litert `OpResolverType.AUTO`):

| Model | XNNPACK T=1 | port T=1 | XNNPACK T=2 | port T=2 | XNNPACK T=4 | port T=4 |
|---|---|---|---|---|---|---|
| mobilenet_v2 | 9673 | 16052 | 8807 | 13278 | 4471 | 7288 |
| mobilenet_v2_int8 | 6226 | 20462 | 3399 | 11461 | 2762 | 9616 |

Fixed on this host: float LEAKY_RELU used the fma3 (blend) variant where .NET does not accelerate Vector512, which
differs from XNNPACK's avx512f (compare) variant for negative subnormals (`xnn_f32_leaky_relu_1003`: 3 of 1003 values);
it now declares `Avx512SameAsFma3 = false` like the other kernels whose variants differ.

Two host-specific causes, both fixed (2026-12-24):
- [x] .NET reports `Vector512.IsHardwareAccelerated = false` on Skylake-X / Cascade Lake (it only reports the
  preferred vector width; AVX-512 frequency licences), so `Gemm.Use512` and every `Vector512.IsHardwareAccelerated`
  path fell back to 256-bit kernels while XNNPACK uses AVX-512. `Vector512<T>` operations still compile to zmm code
  there (checked in the JIT disassembly), and only the `DOTNET_PreferredVectorBitWidth` environment variable changes
  the preference (no runtimeconfig / AppContext knob a library could set: tried `PreferredVectorBitWidth`,
  `System.Runtime.PreferredVectorBitWidth`, `System.Runtime.Intrinsics.PreferredVectorBitWidth`). All 512-bit gates
  now go through `Simd512.IsSupported` (Vector512 accelerated, or AVX-512 F/BW/DQ/VL), like XNNPACK's CPUID-based
  avx512f / avx512skx selection; `XnnUnary` takes the avx512f variant on every AVX-512 CPU (the
  `Avx512SameAsFma3` switch is gone). Outputs are bit-identical to `DOTNET_PreferredVectorBitWidth=512` on all 632
  golden outputs except two that sum through `Vector<T>` / TensorPrimitives width (densify_fc, fp16_weights_cnn:
  1-ulp float differences, not XNNPACK-matched paths), and identical to before on the 22 benchmark models; the 146
  goldens with `output_xnnpack_*` reproduce bit for bit with this host's XNNPACK.
- [x] `AvxVnni.V512.IsSupported` is false without AVX-VNNI, and .NET 11 has no class for AVX512-VNNI alone (checked
  every `System.Runtime.Intrinsics.X86` class: `Avx10v1`, `AvxVnni(+V512)`, `AvxVnniInt8/16` all false here), so
  `vpdpbusd zmm` is unreachable. New `TileKind.Bw512` int8 GEMM tile (AVX-512BW): A row blocks widened once to int16
  (`WidenRows`), weights sign-extended per k-group, `vpmaddwd` + `vpaddd` (exact; `vpmaddubsw` would saturate), 8 / 4 / 1
  row variants; `Int8GemmTileMatchesScalar` checks every tile's raw int32 accumulators against a scalar loop on
  random shapes and on 255 / -128 extremes. It runs at ~40% of int8 MobileNetV2's time (perf); the rest of the gap to
  XNNPACK is VNNI (4x the MACs per instruction).

After (16 interleaved rounds, median of per-run medians, us; `base` = before this change):

| Model | XNNPACK T=1 | base T=1 | port T=1 | XNNPACK T=2 | base T=2 | port T=2 | XNNPACK T=4 | base T=4 | port T=4 |
|---|---|---|---|---|---|---|---|---|---|
| mobilenet_v2 | 9797 | 16565 | 9714 | 8971 | 14742 | 8602 | 3848 | 7385 | 4442 |
| mobilenet_v2_int8 | 6173 | 21728 | 11056 | 5335 | 19118 | 9986 | 2850 | 8935 | 5304 |
| f_resnet50 | 17913 | 23703 | 17388 | 14589 | 18901 | 12732 | 5733 | 8151 | 6752 |
| q_resnet50 | 4510 | 18043 | 7806 | 4134 | 14414 | 5734 | 2140 | 7963 | 3597 |
| f_efficientnet_b0 | 5380 | 7919 | 5648 | 4327 | 5535 | 4571 | 2695 | 3989 | 2918 |
| q_efficientnet_b0 | 3011 | 7374 | 4794 | 1658 | 3990 | 2713 | 1381 | 3827 | 2779 |
| transformer | 15436 | 26620 | 16556 | 6416 | 11310 | 6864 | 4989 | 9315 | 5520 |

Same 4-core Cascade Lake Xeon @ 2.8 GHz. Float is at parity with XNNPACK (0.87-1.18x); int8 went 2.4-4.0x -> 1.4-2.0x.
- [x] int8 on AVX-512 without a usable VNNI class (2026-12-24): native AVX512-VNNI GEMM kernels
  (`Kernels/Internal/Optimized/VnniInt8.cs`, `TileKind.Avx512Vnni`), the same scheme as the AMX kernel: EVEX
  `vpdpbusd zmm` micro-kernels generated by `tools/vnni/gen_vnni.py` (source `tools/vnni/vnni_gemm.s`, GNU as),
  embedded as bytes, mapped executable (`NativeCode.MapExecutable`, now shared with `AmxInt8`) and called through
  `delegate* unmanaged[SuppressGCTransition]`. Picked on Linux x64 when CPUID.(7,0):ECX[11] is set and
  `Avx512BW.IsSupported` (OS zmm state), after AMX and the managed `AvxVnni.V512` tile; `LITERT_DISABLE_AVX512VNNI=1`
  turns it off. One call computes 8 A rows (row pointers, tail rows aliased; 4 / 2 / 1-row entries for small M) x up
  to 8 panels into an on-stack accumulator block (panel groups of 2 for 8 rows, 4 for 4 rows, 8 / 4 for 1-2 rows,
  then single panels; <= 16 zmm accumulators), so the managed / native transition is paid per 8 x 128 block. A is
  already (x + 128) u8 and the weights s8, vpdpbusd's convention, so the int32 accumulators equal the scalar tile's
  (no saturation). Tests: `Int8GemmTileMatchesScalar` (new shapes for every row entry, panel group and K / N tail,
  255 / -128 extremes), `Avx512VnniGemmMatchesScalar` (threaded), `Avx512VnniIsUsedWhereAvailable`,
  `Int8GemmTilesAgree`; dropping one row's vpdpbusd in the 2-row single-panel path fails 3 of them. Panel chunks of 4
  instead of 8 were within noise. 16 interleaved rounds, median of per-run medians, us, same 4-core Cascade Lake Xeon
  @ 2.8 GHz (`base` = c919e79, the AVX-512BW tile):

| Model | XNNPACK T=1 | base T=1 | port T=1 | XNNPACK T=2 | base T=2 | port T=2 | XNNPACK T=4 | base T=4 | port T=4 |
|---|---|---|---|---|---|---|---|---|---|
| mobilenet_v2 (float) | 9630 | 9704 | 9635 | 5029 | 5024 | 4924 | 3467 | 3513 | 4064 |
| mobilenet_v2_int8 | 6148 | 10989 | 6704 | 3245 | 5922 | 3705 | 1874 | 3243 | 2022 |
| q_resnet50 | 4333 | 7527 | 3921 | 2627 | 4385 | 3055 | 1697 | 3092 | 1811 |
| q_efficientnet_b0 | 2181 | 3968 | 3055 | 2092 | 2849 | 2459 | 1407 | 2804 | 2230 |

  (float T=4 is noise: the float path is unchanged, mins 2732 / 2634 / 2588.) int8 went 1.4-2.0x -> 0.9-1.6x XNNPACK.
- [x] int8 DEPTHWISE_CONV_2D / MUL / im2col / MEAN on this host (2026-12-24; profiles with perf + jitdump and XNNPACK's
  own perf profile: XNNPACK spends 44% of mobilenet_v2_int8 T=1 in `qs8_qc8w_dwconv_9p32c__avx512skx_mul32`, i.e.
  ~2.7 ms, more than the port's 2.3 ms once the row building was fixed; the remaining T=1 gap was elsewhere):
  - Paired depthwise rows were not 64-byte aligned (managed `int[]` scratch and filter), so every zmm load of a paired
    row split a cache line: rows are now aligned inside the scratch (16 spare ints) and the paired filter is copied to
    a pinned, aligned array. This alone took mobilenet_v2_int8 T=1 from ~6.5 to ~5.75 ms.
  - Row building: the input offset is folded into the bias (offset · Σw per channel, exact in wrapping int32) and the
    padding holds the input zero point, so rows hold the raw input; 32 channels per step (vpmovsxbw zmm, vpermq to a
    lane order where vpunpck{l,h}wd give channels 0-15 / 16-31; was 2 x vpmovsxbw ymm + 2 adds + vpermt2w per 16),
    each widened pixel reused as the next pair's low tap when the pair step equals the dilation (stride 1), rows above /
    below the image share one padding row per task (no fill per row). It is now bound by its stores (~11 elements per
    cycle).
  - Native accumulation: `vpdpwssd zmm` (AVX512-VNNI) is 1 uop vs vpmaddwd + vpaddd (measured 0.6 vs 1.2 cycles per
    product here), but .NET exposes it only through `AvxVnni.V512` (false here). `tools/vnni/gen_vnni.py` now also
    emits `vnni_dw` (outputs in groups of 8 / 4 / 2 independent chains, a last single output as two chains), called
    once per output row and 16-channel block (`VnniInt8.RunDepthwise`); managed code requantizes the row from the
    accumulators (XNNPACK fp32 or exact). Used when `VnniInt8.IsSupported && !AvxVnni.V512.IsSupported`.
  - int8 MUL: the profile's MUL time was the fused swish table (MUL(x, LOGISTIC(x)) -> LUT): ApplyLut only had a VBMI
    path (absent on Cascade Lake) and fell back to a scalar byte loop, 24% of q_efficientnet_b0 T=1. Ported XNNPACK's
    x8-lut avx512skx / avx2 vpshufb kernels (16 XOR-telescoped 16-entry pshufb tables). The remaining int8 MUL (the
    squeeze-excite channel broadcast) was already 512-bit (32 elements per step).
  - im2col (first MobileNet conv, 9-byte tap rows): a 64-bit idiv per row, zmm masked load + masked store per filter
    row; now incremental (oy, ox), interior pixels take fh plain 16-byte copies (spill lands in the row's padding / the
    next row / 64 spare bytes of the GEMM scratch). 6.8% -> 4.5% of mobilenet_v2_int8 T=1. Also `RunVnniBlocks` did a
    64-bit idiv per 8 x 128 block (~10% of its samples).
  - int8 MEAN over contiguous axes (single-threaded squeeze-excite means): register-blocked column sums (`SumColumns`)
    instead of a load / add / store of the int32 sums per input row: 17 means of q_efficientnet_b0 64-75 -> 42-46 us.
  Outputs: the 38 extra-golden / benchmark model files (int8, hybrid, float), default and exact mode, T=1 and T=4, give the
  same bytes as before (SHA-256 of the outputs), also with `DOTNET_EnableAVX512=0` for the int8 ones. Tests:
  `Int8DepthwisePairedMatchesReference` (32-channel blocks + 16 remainder, split channel blocks, uint8, inputs -128 / 127 with
  weights ±127; native and managed accumulation; a dropped vpdpwssd fails 16 of 19), `Int8Im2ColMatchesScalar` (new:
  9 / 15 / 48 / 65-byte tap rows, dilation, channel groups, uint8), `LutFusionTests.TableLookupMatchesScalar` (new:
  every byte value, tails), `ParallelReduceTests` (column sums == row-by-row sums). 16 interleaved rounds, median of
  per-run medians, us, 4-core Cascade Lake Xeon @ 2.8 GHz (`base` = cbde97e):

| Model | XNNPACK T=1 | base T=1 | port T=1 | XNNPACK T=2 | base T=2 | port T=2 | XNNPACK T=4 | base T=4 | port T=4 |
|---|---|---|---|---|---|---|---|---|---|
| mobilenet_v2 (float) | 9716 | 9706 | 9653 | 5139 | 4997 | 5030 | 3965 / 3565 | 4255 / 3890 | 4448 / 3644 |
| mobilenet_v2_int8 | 6143 | 6631 | 5443 | 3269 | 3798 | 3131 | 2485 / 2274 | 3189 / 3386 | 2605 / 2740 |
| q_resnet50 | 4330 | 3982 | 3969 | 3885 | 2745 | 2542 | 1910 / 1745 | 1980 / 1754 | 1813 / 1699 |
| q_efficientnet_b0 | 2217 | 3176 | 2010 | 1604 | 2132 | 1306 | 1481 / 1361 | 2409 / 2101 | 1549 / 1349 |

  (T=4: two 16-round runs; this VM was very noisy at T=4 during both, e.g. single runs up to 86 ms and float
  mobilenet_v2, whose code did not change, 4448 vs 4255 in one and 3644 vs 3890 in the other; mins mobilenet_v2_int8
  1747 / 1699 vs XNNPACK 1827 / 1838, q_efficientnet_b0 1098 / 946 vs 1342 / 1070.) int8 at T=1 / T=2 is now
  0.65-0.96x XNNPACK on all three models.
- [x] Fused fp32 requantization in the native AVX512-VNNI GEMM (2026-12-24). New `vnni_q_r8 / r4 / r2 / r1`
  kernels (`tools/vnni/gen_vnni.py`, `VnniInt8.RunRequant`, `GemmInt8.RunVnniRequantBlocks`) for int8 output with the
  default (XNNPACK fp32) requantization, like XNNPACK's qs8-qc8w-gemm avx512vnni kernels: the accumulators start at
  the effective bias, the epilogue converts, scales by the per-channel scale, clamps to [actMin − zp, actMax − zp] in
  float, rounds (vcvtps2dq, half to even), adds the zero point and stores int8 with vpmovsdb (masked on the last
  panel), so the int32 accumulators never go through memory. One call loops over the 8-row blocks of a batch (A rows
  for up to 64 rows / ~32 KB built at once), which mattered as much as the fusion itself: fused alone, with one call
  per 8 rows, was ~3% on mobilenet_v2_int8 T=1 (small 1x1 layers: K = 16-32 and one or two panels per call, so the
  managed / native transition and the kernel prologue cost about as much as the dot products); batched it is ~13%.
  Exact mode, uint8 and the hybrid / int32 epilogues keep the accumulator kernels. Outputs: the 46 extra-golden /
  benchmark model files, default and exact mode, T=1 and T=4, give the same bytes as before (SHA-256 of the outputs).
  Test: `Fp32RequantizationTests.Avx512VnniFusedRequantMatchesManaged` (fused == accumulator kernels + managed
  `OutputStageFp32` == the formula; per-channel scales with .5 ties / tiny / saturating values, ReLU6-style and
  full-range clamps, zero points -128 / 0 / 127, column tails, several 8-panel chunks, row tails, row batches, ldc > N,
  `FlipA` sources, threads; test hook `GemmInt8.UnfusedRequant`); dropping vmaxps for one row of the 4-row kernel fails
  3 tests. Interleaved rounds (16 at T=1 / T=2, 24 at T=4), median of per-run medians / min of per-run mins, us,
  4-core Cascade Lake Xeon @ 2.8 GHz (`base` = f903fe8):

| Model | XNNPACK T=1 | base T=1 | port T=1 | XNNPACK T=2 | base T=2 | port T=2 | XNNPACK T=4 | base T=4 | port T=4 |
|---|---|---|---|---|---|---|---|---|---|
| mobilenet_v2_int8 | 6099 / 5675 | 5492 / 5075 | 4746 / 4424 | 5312 / 3029 | 5230 / 2959 | 4586 / 2639 | 1977 / 1636 | 2580 / 1512 | 2268 / 1346 |
| q_resnet50 | 4338 / 3975 | 3968 / 3475 | 3816 / 3460 | 4034 / 2202 | 3598 / 2277 | 2808 / 2144 | 1623 / 1275 | 1642 / 1045 | 1666 / 1018 |
| q_efficientnet_b0 | 2277 / 1910 | 2095 / 1644 | 1870 / 1496 | 2177 / 1295 | 1606 / 1202 | 1651 / 1141 | 1350 / 979 | 1346 / 828 | 1276 / 778 |
| mobilenet_v2 (float) | 9929 / 8933 | 9878 / 8845 | 10206 / 8920 | 5197 / 4568 | 5186 / 4533 | 5208 / 4621 | 3128 / 2550 | 3753 / 2476 | 3704 / 2477 |

  (Float code is unchanged: its spread is this VM's noise. T=2 / T=4 medians were very noisy, e.g. XNNPACK's T=2 median
  1.75x its min; the mins improve 1-11% on all three int8 models at every thread count.)
  Tried and reverted:
  - Folding `ToUnsignedPadded` (int8 -> u8 A rows of 1x1 convolutions) into the fused kernel as XNNPACK does
    (`vpxord zmm, sign, dword bcst [a]` instead of the broadcast, A read in place when K is a multiple of 4): slower
    than the copy (mobilenet_v2_int8 T=1 medians 5154 vs 5058 us, q_resnet50 3940 vs 3854, q_efficientnet_b0 2039 vs
    2019, 12 rounds): the xor is one more vector ALU uop per broadcast in the 8 x 2-panel loop, which is ALU bound;
    the copy (~4-5%) is a streaming load / xor / store. Untried alternative: pack the weights as u8 (w + 128) and use
    the raw s8 rows as vpdpbusd's broadcast memory operand, correcting with −128·Σ_k a per row (row sums are one
    vpsadbw pass per row, no copy), at the cost of a second packed weight copy.
  - Batch sizes of 8 / 16 / 64 KB of A rows and 16-block batches: within noise of 32 KB / 8 blocks.
- [ ] Remaining int8 leads on this host: the depthwise row build is store-bound (pairs duplicate every input value as
  int32 lanes). Subgraph::InvokeImpl's self time (~3% of q_efficientnet_b0 T=1, ~380 nodes) is almost all two cache
  misses per node (perf annotate: `node.Inputs.Length` and `tensor.Delegate` loads of the input-staleness check):
  the kernels evict the node / tensor objects from L2, and the kernel's own Eval would take the same misses if the
  check were skipped, so there is nothing cheap to gain there. The accumulator path (exact mode, uint8, hybrid) still
  calls the native kernel per 8-row block.
- [x] T=4 latency distribution and worker pool robustness (2026-12-24). Per-invoke times (new
  `LITERT_BENCH_TIMES=<file>` in the benchmark tool; XNNPACK timed the same way through ai-edge-litert), 8 interleaved
  rounds on a quiet host, median / p90 / min us: mobilenet_v2_int8 port 1440 / 1552 / 1332 vs XNNPACK 1742 / 1867 /
  1592; mobilenet_v2 2605 / 2771 / 2336 vs 2900 / 3398 / 2538. The port was not slower in the typical invoke; its
  medians lose in the runs where this VM is loaded. What differs:
  - Tail at startup: 20-140 ms invokes about 0.7 s after start (benchmark index ~45-90), T=4 only: tiered PGO's
    final-tier installs while four threads spin on four vCPUs. Gone with a 3 s warm-up or `DOTNET_TieredPGO=0`.
  - Another process's CPU bursts (test generator: one thread busy 2 ms of every ~10 ms): 12-15% of the port's invokes
    lost the whole burst (+2.0-2.5 ms), XNNPACK's lost 0.3-1.0 ms. `perf sched`: XNNPACK's workers block ~1100 times a
    second each and the burst starts on a CPU whose worker just blocked; the port's workers never block, so the burst
    preempts a running worker at a scheduler tick, mostly in the middle of a task, and the job waits for it.
  - Heavily loaded host (all of the below runs): the old pool's p99 reached 10-93 ms (lost wake-ups and starved JIT
    threads, below), XNNPACK's 4-13 ms.
  - Unequal vCPUs: a pinned probe per vCPU ran 25-50% faster on some vCPUs than others (L2-resident loop 18.8k vs
    26-28k passes per 300 ms; L3-sized 0.8k vs 1.4k; shifts over minutes; steal time ~0). Pool instrumentation (per job:
    busiest participant's task time vs the mean) at T=4: int8 depthwise (one task per thread) 1220 vs 1015 us per
    invoke, int8 GEMM 955 vs 852, float GEMM 2958 vs 2664, float depthwise 833 vs 669.
  Changes (outputs unchanged: SHA-256 of the 46 extra-golden / benchmark model outputs, default and exact mode, T=1 and
  T=4, identical to before, also the int8 models with `DOTNET_EnableAVX512=0`):
  - Lost wake-up fixed: the caller published the generation with a plain store and then read the sleeper count, a
    store-load pair x86 may reorder, so a worker going to sleep could miss the job until its 10 ms wait timed out.
  - Jobs complete when their tasks are done, not when every worker has checked in (a worker off its CPU without a
    task no longer holds up every op). Claims are a compare-and-swap on (generation, front, back) per participant, so a
    worker that wakes up after its job claims nothing; owners run their share front to back, others take single tasks
    from the back (pthreadpool's order). `WorkerPoolTests.BackToBackJobsNeverRunStaleTasks` (20000 short jobs; fails
    when the generation check is dropped).
  - Idle workers `sched_yield` every 5 us while they spin, so other runnable threads (another process, the JIT's
    background thread) run while a worker has nothing to do instead of at a tick in the middle of a task.
  - `CpuBackendContext.ExecuteParticipantRanges` (tasks get the participant index) and the int8 paired depthwise row
    split as one task per output row with a ring of paired rows per participant (keyed by input row, so stolen rows
    reuse it). Depthwise busiest-vs-mean 926 vs 856 us (was 20% apart, now 8%).
  In-process A/B (one binary, configurations alternated every 20 invokes; T=4, median / mean us):
  - Yield on vs off, loaded host: mobilenet_v2_int8 2141 / 2161, mobilenet_v2 4391 / 4443, q_efficientnet_b0
    1209 / 1228, q_resnet50 2079 / 2081, transformer 5668 / 5640 (+0-1.6%); with the burst generator, mobilenet_v2_int8
    median 1517 -> 1516, p90 3611 -> 2397, p99 4596 -> 3691, mean 1962 -> 1764.
  - New vs old pool (both in one test build, the inactive one disposed): mobilenet_v2_int8 2104 -> 2075 without
    yield, 2101 -> 2108 with; transformer 4246 -> 4259.
  - Depthwise row tasks vs one task per thread: mobilenet_v2_int8 medians 2865 -> 2781, 2599 -> 2611; means 2849 ->
    2774, 2761 -> 2741.
  Interleaved runs (XNNPACK / before / after; median of per-run medians / median of per-run p90 / min / mean of all
  invokes, us; T=4; 24 rounds for the MobileNets, 12 for the rest). The host was heavily loaded throughout (quiet
  mobilenet_v2_int8 is ~1440), so medians swing 20-40% between consecutive runs:

| Model | XNNPACK | before | after |
|---|---|---|---|
| mobilenet_v2_int8 | 2865 / 3020 / 1666 / 2920 | 2798 / 3344 / 1396 / 3699 | 2842 / 3203 / 1905 / 2889 |
| mobilenet_v2 | 4934 / 6500 / 3739 / 5501 | 4723 / 6170 / 3269 / 7178 | 4746 / 5910 / 3581 / 5155 |
| q_resnet50 | 2248 / 2532 / 1548 / 2328 | 2076 / 2400 / 1228 / 2586 | 2083 / 2251 / 1181 / 2116 |
| q_efficientnet_b0 | 1475 / 1599 / 1035 / 1445 | 1514 / 1727 / 1069 / 2000 | 1519 / 1963 / 1045 / 1611 |
| f_resnet50 | 6214 / 7036 / 4468 / 6075 | 6795 / 8444 / 4565 / 7690 | 6775 / 7280 / 4555 / 7144 |
| transformer | 4820 / 5212 / 3393 / 4937 | 5491 / 6584 / 3761 / 6369 | 6128 / 6482 / 3867 / 5873 |

  (transformer rerun, 16 rounds without XNNPACK: before 4867, after 4900.) T=1: mobilenet_v2_int8 4844 -> 4905
  (XNNPACK 6154), mobilenet_v2 9661 -> 9599 (9647). T=2 interleaved was
  noise-bound (per-run medians bimodal); in-process new vs old pool at T=2: mobilenet_v2_int8 4532 -> 4549, mobilenet_v2
  6531 -> 6540.
  Tried and reverted: shorter spin budgets before blocking (50-500 us instead of 2 ms: p99 30-40 ms, slow wake-ups on
  a loaded host); 2 or 3 tasks per thread for the int8 depthwise row split (+8% / +15%: ring rebuilt per task); 8 or
  16 tasks per thread for the VNNI GEMM (+0.3-1%); float depthwise one row per task (no change).
- [ ] Unequal vCPUs still cost the static splits ~10% at T=4 (GEMM tasks are 4 per thread and per-task A-row batching
  makes finer tasks slower; XNNPACK balances with small tiles and per-tile stealing). Partitioning by measured
  per-participant speed is untried.

## Real LLM check (2026-12-23)

Qwen3-0.6B from HuggingFace (`litert-community/Qwen3-0.6B`, 28 layers, int8 dynamic-range weights, 4096-token
float KV cache, odml.rms_norm composites) through the LiteRT-LM C# port: coherent replies, prefill 63 / decode 7
tok/s at 4 threads vs. upstream's engine 65 / 7.5 tok/s. Its greedy text diverged from upstream's after 10-60 tokens
at 0.06-0.57-logit gaps: the dynamic-range FULLY_CONNECTED layers quantize their float inputs per row, so a 1-ulp
difference upstream of them flips an int8 rounding and grows through 28 layers (upstream's own XNNPACK and builtin
paths disagree by 2.5 on the top logit).
- [x] Exact mode vs. the builtin kernels (ai-edge-litert interpreter): op-by-op over the whole prefill_128 subgraph
      and the final logits (151,936) are now bit-identical. Fixed: MEAN, SOFTMAX, LOGISTIC, EXP / LOG / SIN / COS,
      float BATCH_MATMUL (above). Goldens `exact_f32_*`, `GoldenTests.ExactModeFloatKernelsAreBitExact`.
- [x] Default mode vs. XNNPACK (`OpResolverType.AUTO`): every prefill_128 op output (intermediates promoted to
      signature outputs with tensorflow.lite.tools.flatbuffer_utils, compared in three chunks) and the final logits
      are bit-identical. The one difference was XNNPACK's subgraph rewrite of reduce_mean(mul(x, x)) to
      reduce_mean_squared(x) (f32 rsum2: Σ fma(x, x, acc)), in the odml.rms_norm composites: InterpreterBuilder links x
      to such MEAN / SUM nodes (`LinkSquaredReduceInput`) and the default-mode kernel runs rsum2 (`XnnRsum2`).
      Goldens `xnn_f32_mean_squared_*`, `sum_squared_*`, `rms_norm_*`, `mean_7x1003`.
- [x] XNNPACK's reduce_mean(squared_difference(x, mu)) -> reduce_mean_squared(sub(x, mu)) rewrite (layer norm; only
      when the graph has sub(x, mu), which the converter places after the variance): the MEAN gets x and mu as
      inputs 3 and 4 and squares its own x − mu (`SquaredDifferenceSources`). Goldens `xnn_f32_layer_norm_5x768`,
      `xnn_f32_variance_no_sub_4x101`.
- [ ] rdsum2 (squared reductions over non-innermost axes) and mu broadcasts other than one value per row. (Audit
      2026-12-27: still open; ReduceOps.cs's squared path is last-axis rows only.)
- [ ] Seen once (2026-12-23, `DOTNET_EnableAVX2=0` tier): the test host stopped after 53 tests, the kernel log showing
      ".NET TP Worker overflowed sigaltstack"; three reruns of that tier passed (2519). Watch for a recurrence.
- [x] Speed (LiteRT-LM `tools/benchmark`, 64 prefill / 32 decode tokens, 4 threads, alternating with upstream's
      `litert_lm.Benchmark`; this host swings ±25%): decode 13-15 tok/s vs upstream 9-12, prefill 78-81 vs upstream
      94-140. Earlier decode was 7 (attention BATCH_MATMUL repacked the 4096-position KV cache for 2 rows): fixed by
      the small-M adj_y path, register-transposed packing, parallel packing + one batched dispatch, panel-major tiles.
- [x] Prefill: the masked attention rows (-0.7·FLT_MAX) made the XNNPACK-order softmax 10x slower than XNNPACK
      (12 vs 1.1 ms for [8, 256, 4096]): lanes below the exp cutoff were clamped to the cutoff, where vt · vs is
      subnormal (denormal stalls; XNNPACK runs with FTZ). They are now computed on x = 0 (zeroed anyway; same
      results), also in the AVX2 sigmoid. Interleaved after the fix: prefill 87-94 tok/s vs upstream 93-105,
      decode 13-15 vs 9.4-10.2.
- [x] XNNPACK-order softmax: the DAZ emulation (flush every input) is skipped for rows without subnormal inputs
      (detected in the max pass): [8, 256, 4096] 2.4 -> 1.3-1.8 ms vs XNNPACK 1.1-1.4.
- [x] Dynamic-range FULLY_CONNECTED: the per-row qd8 input quantization ran on one thread before the GEMM; now split
      across threads (128 x 3072 down projection 0.53 -> 0.31-0.39 ms vs XNNPACK 0.35). Qwen3 interleaved after it:
      prefill 92-104 tok/s vs upstream 91-104 (parity), decode 13-14 vs 9.9-10.6.
- [x] Model table at T=4 after these changes (min us, port vs XNNPACK, 2026-12-23): faster or equal on 17 of 21
      (e.g. f_resnet50 4779 vs 6121, h_efficientnet_b0 1820 vs 2356, q_densenet121 1094 vs 1401, transformer 3454 vs
      3572); behind: mobilenet_v2_int8 1.2-1.27x (parity at T=2: 1834 vs 1902, so 2 -> 4 thread scaling),
      mobilenet_v2 1.08-1.16x, q_resnet50 1.07x, h_densenet121 1.04x. Gemm.Run's tile order was restored (the
      panel-major change for > 1 MB packed weights only helped the batched attention path, which has its own).
- [ ] mobilenet_v2_int8 T=2 -> T=4 per node (2026-12-23 profile): the large depthwise layers scale 1.4-1.5x (XNNPACK's
      whole model scales 1.46x over the same step); the late 1x1 convolutions (7x7 / 14x14 outputs, 12-35 us each)
      scale 1.0-1.3x and node 26 (14x14x384 -> 64, 7 AMX row blocks of one channel chunk) gets slower, 15.7 -> 27.8
      us. Tried (reverted): halving the AMX column chunk until there are 2 blocks per thread. The late 1x1 convs got
      slower in total (312 -> 374 us per invoke, each block reloads its A rows for less work); whole-model timings
      swung 1.37-2.09 ms for one build, too noisy to rank it. Also tried (reverted): capping these GEMMs (fewer
      blocks than 2x threads) at 2 or 3 tasks: late convs 361-402 us vs 328-377 uncapped. The 4-thread loss on
      these layers is not the split; remaining suspects are wake-up latency and cross-core reads of the previous
      layer's output, which need a quiet machine to measure.
- [x] AMX GEMM (2026-12-24): `RunAmxBlocks` zero-initialized its 32 KB stackalloc accumulator buffer on every call (the
      assembly has no SkipLocalsInit), i.e. once per task, ~1 us each, four or more per thread on every multithreaded
      AMX convolution; now `[SkipLocalsInit]` (the buffer is written by TILESTORED before it is read). Isolated 1x1
      convs at T=4 (median / min us): 28x28x192->32 10/8 -> 7/5, 7x7x160->960 14/11 -> 10/8, 14x14x64->384 9/8 -> 8/6.
      mobilenet_v2_int8 T=4, 16 interleaved rounds, median: 1351 -> 1300 us (XNNPACK 1203: 1.12x -> 1.08x); per node
      (median of 3 profiles) the convolutions 753 -> 717 us, late 1x1 convs ~10% faster. T=1 / T=2 within noise
      (T=2 2026 -> 1998 us, XNNPACK 1864, 12 rounds). Model table (T=1 / T=4, 22 models, min of 3 interleaved rounds):
      no regression beyond this host's swings (T=1 readings of one binary vary 20-30% between rounds now).
- [ ] mobilenet_v2_int8 T=4 analysis (2026-12-24), for the remaining 1.05-1.10x. Audit 2026-12-27: still open; the
      23-model rerun at e353fce (2026-12-26 f) measured 1.03x min / 1.01x median, and 9 interleaved rounds at 177f8cc
      (median / min us): port 1494 / 1314 vs XNNPACK 1372 / 1320 (1.09x / 1.00x).
      - perf task-clock with fixed invoke counts: the port's kernels use less CPU than XNNPACK's at T=1 (GEMM 1458 vs
        2064, depthwise 1544 vs 1930 core-us per invoke) but inflate more at T=4 (GEMM 2350 vs 2333, depthwise 2136 vs
        2067: x1.61 / x1.38 against XNNPACK's x1.13 / x1.07); pool spinning 1850 vs XNNPACK's 1298 core-us.
      - Pool instrumentation (per-dispatch timestamps of every participant): wake-up 0.3-0.5 us, join slack ~0.3 us,
        caller work between parallel ops ~1.2 us per op (~110 us per invoke with MEAN ~10 us and SOFTMAX ~5 us, both
        serial), finish-time spread (max - mean) ~2 us per op (~650 core-us per invoke). An empty 4-task dispatch
        costs 1.5 us; a chain of 60 int8 ADDs (16K elements) costs the same per op as XNNPACK (~3 us at T=4).
      - This VM: a register-only FMA loop runs 0.65-0.75x per core when all 4 vCPUs are busy (threads of one run spread
        up to 1.7x); after >= 1 us without AMX instructions the first AMX block on a core costs ~0.5 us extra (TMUL
        warm-up; XNNPACK pays it too); scalar code after AMX runs ~18% slower (frequency license). Compute-dense
        kernels (the port's) lose more to the 4-thread slowdown than XNNPACK's.
      - Tried and reverted (in-process A/B harness alternating configurations every 20 invokes, and interleaved
        runs; nothing beyond noise): (a) work-stealing rows for the int8 paired depthwise (one output row per claim,
        ring buffer and tags per participant, thieves take rows from the back like pthreadpool): the 14x14 / 7x7
        layers' finish times evened out but per row cost rose, depthwise total 628 -> 637 us, end to end -1%..+2%;
        (b) a pool rewrite after pthreadpool (job descriptor and generation on one 128-byte line, slots initialized
        by their owner instead of the caller, owner-front / thief-back claims for every job, Done on its own line):
        empty dispatch still 1.5-1.6 us, models within +-5% both ways; (c) AMX tasks per op 1, 2, 8 or 16 per thread
        (now 4), dynamic single-block units (mobilenet_v2_int8 +5%, q_resnet50 -2%), participant-contiguous row
        ranges with all column chunks (aligned with the depthwise rows); (d) no TILERELEASE between tasks; (e)
        pinning workers to CPUs; (f) float depthwise one row per task (now 2 tasks per thread).
      - Remaining leads: running depthwise + projection per row band in one dispatch (beyond XNNPACK; it would cut the
        cross-core reads and one join per block); parallel int8 MEAN (~7 us); the per-op caller path (~1.2 us).
- [x] `CompiledModel.Run` (positional and name-keyed) no longer allocates once warm (Stopwatch object, boxed
      IReadOnlyList enumerators, LINQ in the name-keyed overload, per-access InputNames / OutputNames lists, the
      FindIndex closure); test `CompiledModelTests.WarmRunDoesNotAllocate`. LLM decode calls it once per token.
- [ ] Remaining leads (prefill is at parity now): float GEMM at N = 4096 (16 KB row stride
      aliasing: N = 4000 runs ~10-20% faster per flop); K blocking for deep products (P·V, K = 4096); the 1024-wide
      dynamic-range FULLY_CONNECTED at 4 threads (0.53 vs 0.35 ms).
- [ ] The LiteRT-LM engine itself may differ from the interpreter's AUTO path (YNNPACK is registered too); compare its
      text scores against the interpreter once default mode matches XNNPACK.

## Validation status

- Golden suite (`dotnet/tests/golden`, generated by `tools/golden/make_golden.py`):
  204 cases covering every implemented op (float, int8, 16x8, hybrid, fp16 weights, control flow,
  resource variables, LSTM) plus small end-to-end models (CNN, MLP, attention; float and int8),
  run at 1 and 4 threads. All pass. Integer/bool outputs are compared bit-exactly.
- Extra (uncommitted) goldens via `LITERT_EXTRA_GOLDEN_DIR`: Keras applications with random
  weights (MobileNetV3Small, EfficientNetB0, ResNet50, DenseNet121, NASNetMobile, ConvNeXtTiny)
  in float, dynamic-range and int8 form, plus generated benchmark MobileNetV2 / transformer models (float and int8);
  the current set was recorded on a Sapphire Rapids host (see Phase 4: in exact mode every model is bit-exact with it
  at 1 and 4 threads). All float and int8 variants pass (int8 bit-exact);
  all hybrid variants pass (ResNet50, DenseNet121, ConvNeXt, EfficientNet bit-exact in exact mode since the hybrid
  ops quantize like upstream's x86 builds; NASNet since exact mode reproduces the float CONV_2D / DEPTHWISE_CONV_2D,
  2026-12-25).
  Record such a set with `tools/golden/record_extra_golden.py <models> <new dir>`, which uses the resolvers
  GoldenTests expects (quantized: `output_*` = BUILTIN_REF, `output_opt_*` = builtin optimized; others: `output_*` =
  builtin; quantized and `h_`: `output_xnnpack_*` = AUTO). A set recorded with `output_0` from `OpResolverType.AUTO`
  (XNNPACK) and nothing else fails 24 golden tests (int8 ResNet50 / DenseNet121 / NASNet / ConvNeXt and the int8
  transformer in all three modes, plus the three hybrid models above), although the port is unchanged: re-recorded
  per the convention on the same host, every int8 model passes, the port's exact mode is bit-exact with BUILTIN_REF
  at 1 and 4 threads (also on the transformer), and exact-mode outputs are byte-identical to the port of Dec 18
  (when the note above was written). The int8 benchmark transformer (int8 MEAN / RSQRT / SOFTMAX / GELU layer norms and
  attention) passes since 2026-12-25: exact mode was already bit-exact with BUILTIN_REF; its ±1-step checks failed
  because upstream's own optimized builtin kernels and XNNPACK differ from BUILTIN_REF by 7 and 8 steps on it (ruy /
  fp32 requantization ties compounding over 8 layers), so the golden test now allows, against the optimized kernels,
  their own deviation from BUILTIN_REF (exact mode) and, against BUILTIN_REF, XNNPACK's (default mode). This is the
  rule the hand-set tolerances of q_depthwise_odd_channels / q_e2e_mobilenet_v2 / q_uint8_ops already encoded. Op by
  op against AUTO with preserved tensors, the default mode's first difference (2 steps at the output) was the one
  int8 BATCH_MATMUL whose rhs zero point is 0: the delegate takes it (batch_matrix_multiply_nc_qs8, fp32
  requantization) and the port requantized it like the builtin kernel; now the default mode reproduces XNNPACK there
  and matches AUTO bit for bit on the whole model. BUILTIN_REF aborts on the int8 benchmark MobileNetV2 (builtin == XNNPACK there; the port matches both).
- Ported upstream unit tests: `simple_memory_arena_test`, `quantization_util_test`
  (QuantizeMultiplier*, MultiplyByQuantizedMultiplier*, CalculateInputRadius).
- `CompiledModel` API tests (run, resize, error paths).
- Quantized golden cases (prefix `q_`, 14 cases incl. an int8 CNN): outputs are compared
  **bit-exactly** against upstream's reference kernels (`BUILTIN_REF`) and within ±1 LSB of
  upstream's optimized kernels (which themselves differ from reference by 1 LSB in places).
- Allocation tests: after warm-up, `Invoke` allocates 0 managed bytes for every golden model except
  value-dependent-shape ops and control flow.
- `dotnet test` → 4233 passing (1 skipped: the Arm64-only theory) on each of the AVX-512, AVX2, AVX and SSE tiers
  (2026-12-27); extra goldens (`LITERT_EXTRA_GOLDEN_DIR`, Sapphire Rapids set, golden filter) 2506 passing, 1 skipped.
  Arm64 under qemu: 4457 passing, 0 skipped (see "ARM64 under emulation").

## ARM64 under emulation (2026-12-26)

The Arm64 paths (AdvSimd kernels, the `Tier.Neon` XNNPACK unary kernels, the 128-bit int8 GEMM tile, the FMA
choices) had never run. They now run under qemu-user on the x86 host.
- [ ] How-to (for CLAUDE.md's Build & test section; not added there yet — CLAUDE.md is the maintainer's to edit):
  ```bash
  apt-get install -y qemu-user-static libc6-arm64-cross libstdc++6-arm64-cross libgcc-s1-arm64-cross
  bash dotnet-install.sh --channel 11.0 --quality preview --architecture arm64 --install-dir $HOME/.dotnet-arm64
  # sysroot: /usr/aarch64-linux-gnu/lib -> $R/lib, plus libssl3t64 / libicu74 / zlib1g arm64 debs from
  # ports.ubuntu.com unpacked into $R (dotnet test's SDK needs libssl; the runtime alone runs with invariant globalization)
  mount -t binfmt_misc binfmt_misc /proc/sys/fs/binfmt_misc   # if not mounted; register qemu-aarch64 with the F flag
  dotnet build -c Release -r linux-arm64 --self-contained false -o $OUT dotnet/tests/LiteRT.Tests   # x64 SDK
  QEMU_LD_PREFIX=$R DOTNET_ROOT=$HOME/.dotnet-arm64 DOTNET_EnableWriteXorExecute=0 DOTNET_TieredCompilation=0 \
    DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1 $HOME/.dotnet-arm64/dotnet <in-process xunit runner> $OUT/LiteRT.Tests.dll
  ```
  qemu artefacts: (a) vstest's testhost crashes (SIGSEGV) right after start under qemu, so the suite runs through a
  20-line in-process runner on `Xunit.Runners.AssemblyRunner` (xunit.runner.utility 2.9.3, scratch tool);
  (b) with tiered compilation on, the process dies at random points (NullReferenceException inside xunit, different
  test each run); `DOTNET_TieredCompilation=0` or `DOTNET_TC_CallCounting=0` avoids it (tier-up / call-counting stub
  patching under qemu's translation cache; the full suite passes with either). `DOTNET_EnableHWIntrinsic=0` does not
  start on arm64 (AdvSimd is the arm64 baseline). qemu's `max` CPU: .NET reports AdvSimd, AdvSimd.Arm64, Dp, Rdm, Crc32,
  Aes, Sha256; no Sve (Vector<float>.Count = 4, Vector256 / Vector512 not accelerated). The full suite takes ~5 min.
- [x] Results: 4243 pass, 1 skipped on Arm64 (also with `DOTNET_TC_CallCounting=0`, i.e. tier-0 code). The first run
  had 15 failures, all in tests that assumed x86: `XnnChainOrderTests.DepthwiseChainsMatch` wrote the expected
  chains without FMA on Arm64 (XNNPACK's aarch64 dwconv kernels are neonfma, as the port computes: fixed in the
  test), and `XnnFloat16OpsTests` expected the x86 default NaN (0xfe00) where Arm64 generates 0x7e00 (accepted there).
  No AdvSimd kernel computed anything different from its reference / scalar path; exact mode is bit-exact with the
  (x86) goldens on Arm64 as on x86, the int8 GEMM's Vector128 tile included.
- [x] Upstream's own aarch64 outputs: the ai-edge-litert 2.5.0 manylinux aarch64 wheel runs under qemu
  (Ubuntu ports python3.12, QEMU_CPU=neoverse-n1). Every golden case was run with AUTO and with
  BUILTIN_WITHOUT_DEFAULT_DELEGATES on aarch64 and on x86 and compared with the port on each (scratch tools):
  default mode on Arm64 matched upstream's aarch64 AUTO bit for bit on 575 of 872 outputs before the fixes below, 597
  after (567 of them identical on x86 too). New goldens: `output_xnnpack_arm64_*` in the 199 xnn_* / avg_pool_xnn_*
  cases (`tools/golden/add_arm64_xnnpack_outputs.py`, run with the aarch64 wheel); `GoldenTests.
  XnnpackArm64OutputsAreBitExact` checks the 150 that the port matches at 1 and 4 threads, on Arm64 only, and
  `XnnpackQuantizedKernelsAreBitExact` uses them on Arm64.
- [x] Fixed (default mode, Arm64 only; x86 output hashes of 47 models x 4 tiers unchanged):
  - LEAKY_RELU's Neon kernel compared x < 0 like XNNPACK's avx512f kernel; XNNPACK's neon kernel blends on the sign
    bit (vcltq_s32), so FPCR.FZ makes negative subnormals -0 (`XnnUnary.LeakyReluK.Neon`; it was in
    `NeonSameAsX86XnnCases`, which compared it with the AVX-512 recording, and is no longer).
  - LOG, LOGISTIC, ELU, SQRT, RSQRT ran the builtin kernels on Arm64. Now XNNPACK's aarch64 kernels: neon
    rational_3_3_div (the fma3 template), aarch64_neonfma_rr1_p5_div, neonfma_rr1_p6 (separate s - 1 and
    (p + s) · alpha), aarch64_neon_sqrt (vsqrtq) and scalar_sqrt (1 / sqrtf: aarch64 has no rsqrt kernel in the default
    configuration), with the FTZ emulation (`XnnUnary.*K.Neon`). The odml.swiglu sigmoid follows.
  - int8 ELU's table: upstream's aarch64 build (clang, contraction on) fuses `y · (1 / s_out) + zp` in
    xnnpack::quantize; `QuantActivations.PopulateXnnLut` now does on Arm64 (the LOGISTIC / TANH tables still match).
- [x] Arm64 default mode follows upstream's aarch64 path (2026-12-26 e; `GoldenTests.Arm64Gaps` 49 -> 1 case; kernel
  choice for a Neoverse-N1-class CPU read from XNNPACK's src/configs: cpuinfo sees CPU part 0xd0c under
  QEMU_CPU=neoverse-n1, i.e. the cortex_a75_prfm f32 GEMMs, neondot qd8 kernels, rndnu qu8 kernels; x86 output hashes
  of 47 models x 4 tiers unchanged):
  - SOFTMAX and odml SDPA's softmax: raddstoreexpminusmax neonfma_rr1_p5_u16_acc2 (one-step -ln2 reduction, two
    accumulators over 16, vaddvq pairwise, the tail's pair then lane 2), neon rmax (`XnnUnary.SoftmaxRow`; 13 cases).
  - f32 GEMM (`Gemm.Arm64.cs`): FULLY_CONNECTED with xnn_use_nr2(8, 2, N) runs the nr2 config's
    4x2__asm_aarch64_neonfma_ld128 (four k lanes, faddp (l0 + l1) + (l2 + l3), then one chain over k % 4); batch 1
    (FC, BATCH_MATMUL, output size 1 convolutions) runs 1x8__asm_aarch64_neonfma_cortex_a75_prfm (even / odd k
    chains, the even one from the bias); CONV_2D with fewer than 8 output channels per group the nr2 igemm
    4x2__cortex_a75_prfm (even / odd per tap). The 4x8 / 6x8 kernels are one chain like the shared tiles. SDPA passes
    XNNPACK's batch (T per head; N · T for MQA's fully connected layers) and skips its direct p·v loop where the
    order differs (2 FC + 3 SDPA cases).
  - f32 rsum / rsum2: neon_u16_acc4 with its load_tail_reduce_add (MEAN, SUM, variance, layer / rms norm; 10 cases).
  - qd8-f32-qc8w (CONV_2D, its FC rewrite, TRANSPOSE_CONV): the 4x16c4__asm_aarch64_neondot_ld128 epilogue
    acc · (filter_scale · inv_scale) + bias, unfused, wherever XNNPACK picks mr 4 (batch / output pixels > 1; the
    sub-convolution path picks mr by the batch size), the C 1x16c4 kernels' fma for mr 1 (`Qd8.ArmMr4`; 12 cases).
    The not-delegated hybrid TRANSPOSE_CONV: upstream's aarch64 build fuses `out += acc * scale * sf` (clang
    contraction), default mode only (1 case).
  - qu8 CONV_2D / FULLY_CONNECTED / DEPTHWISE_CONV_2D / MUL: rndnu requantization (vqshl, vqdmulh, vrshl, saturating
    narrow + zero point; `Requantize.Qu8Scalar`; 5 cases). int8 CONV_2D with int4 filters (builtin, ruy):
    ruy's kernel_arm64.cc stage (sshl, truncating sqdmulh, srshl; `RuyRequantEpilogue.MultiplyArm64`; 5 cases).
  - 5x5 (10-25 tap) depthwise: 25p8c__neonfma_acc2, 25 tap slots alternating between two chains (`XnnDepthwise.
    Acc2Rows`; 1 case; `XnnChainOrderTests.Depthwise5x5ChainsMatch` runs on Arm64 with that order).
  - `output_xnnpack_arm64_*` also recorded for q_mean_spatial, q_add_mul_mean, q_leaky_relu, q_transpose_conv and
    q_uint8_ops (its qu8 depthwise differs from x86 by one rounding, which its uint8 -> int16 FC amplifies to 61 LSB);
    the default-mode golden checks use them on Arm64.
  - qemu / JIT artefact: `XnnDepthwise.ZeroBuffer` returned null on its first call under arm64 tier-0 code (a plain
    static read right after the Volatile.Write); it now reads with Volatile.Read.
- [x] KleidiAI on Arm64 (2026-12-26 f; `GoldenTests.Arm64Gaps` is empty now). Routing read from XNNPACK 3d9b1d60
  (the wheel's build: same fingerprint ids, `Fully Connected (NC, QP8, F32, QB4W)` strings in libpywrap_litert_common.so)
  and confirmed with new aarch64 recordings: src/subgraph.c xnn_subgraph_optimize_packed_lhs marks a fully connected
  (or batch matrix multiply) node with a qdint8 input and fp32 output qpint8 + XNN_FLAG_INLINE_LHS_PACKING whenever
  `xnn_init_qp8_f32_<w>_gemm_config()` has a kernel (src/configs/gemm-config.c, XNN_ENABLE_KLEIDIAI on aarch64). With
  dot products and no i8mm / SME (Neoverse-N1, the recordings) that is:
  - qb4w (kernel zero point 0 or 8; macOS: 8 only): kai_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4x4_1x4_neon_dotprod
    (batch 1) / qai8dxp4x4_qsi4c32p4x4_16x4 (mr 4, its opt32 entry for bl = 32), all the same float steps:
    v = fma(float(Σ q·w), bf16 scale, v) per block from 0, v = fma(rsum, -zp, v), v · (1 / scale) + bias, fmax / fmin.
    Ported as `FullyConnectedQb4w.Variant.Kai` (selected on Arm64 with `Dp`): kai_lhs_quant_pack_qai8dxp_f32's row
    quantization (vcvta: x · scale rounded half away, then + rintf(zp), saturating), the RHS rsum of
    kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0 after XNNPACK's XOR 0x88 of signed nibbles (8-value partials · scale, exact
    products), sdot on the nibbles << 4. `xnn_qb4w_m2_k2048_n96_b128` now matches; the other 8 qb4w goldens already did
    (their few blocks per output round the same either way: upstream's aarch64 and x86 outputs are identical on 7 of
    them). New golden `xnn_qb4w_cancel_m4_k1024_n64_b32` (non-negative rows, zero point -128: the block sums and the
    zero-point term nearly cancel; aarch64 and x86 differ in 109 of 256 outputs).
  - qc8w (int8 per-channel weights; also 1x1 CONV_2D, which xnn_define_convolution_2d turns into a fully connected
    node): kai qai8dxp1x4_qsi8cxp4x4_1x4 / qai8dxp4x4_qsi8cxp4x4_16x4 (mstep 4); qc4w: qai8dxp1x4_qsi4cxp4x4_1x4 /
    qai8dxp4x8_qsi4cxp4x4_16x4x32. Integer sum + rsum · -zp, float · (rhs_scale · lhs_scale), + bias, unfused for every
    batch size. `FullyConnectedQd8.UsesKai` (Arm64 + `Dp`, int8 / int4 filters): the kai row quantization and the
    unfused epilogue also for one row (was the C 1x16c4 fma). Not covered by any golden before: new
    `xnn_qd8_fc_*` (`tools/golden/make_xnn_qd8_fc_golden.py`, 6 cases, int8 / int4, batch 1 and more, rows with
    half-integer ties) differ from upstream's aarch64 recording in 5 of 6 before, match after; x86 bit-exact like the
    xnn_qd8_conv cases.
  - SME / SME2 only (not on the recording CPU, not ported): qp8_f32_qc2w, qp8_f16_qc8w, pf32 / pf16 GEMM and IGEMM,
    pqs8_qc8w / qc4w (int8 FC and conv), kai f32 depthwise 9pvc. i8mm (Neoverse-N2 / V1, Apple M2+): qb4w 1x4c16s2 /
    16x4c16s2, qc8w 1x4c8 / 16x4c8, qc4w 1x8c16s2 / 8x8c16s2 (kr 16 / 8; per-output arithmetic likely the same, not
    checked), not ported: the port follows the dotprod kernels there.
- [x] Dynamic-range (float x int8) BATCH_MATMUL in default mode like XNNPACK (2026-12-27, `BatchMatMulQd8.cs`). What
  the delegate takes (VisitBatchMatMulNode): a float32 lhs and an int8 rhs with zero zero points, per-tensor (a
  normal positive scale) or per-channel on N (rank − 1, or rank − 2 with adj_y), float32 output; not int4 (no int4
  case in CheckTensorFloat32OrQCInt8Type; the builtin kernel has none either). How: adj_x becomes a static transpose
  of the float lhs, then a qdint8 convert (one scale / zero point per row of K values), the rhs a static qcint8 value
  (a per-tensor scale expanded to every channel and rhs batch), XNN_FLAG_TRANSPOSE_B for adj_y, batch dimensions
  broadcast by the operator; batch_matrix_multiply_nc_qd8_f32_qc8w with const weights (one packed matrix per rhs
  batch) on the qd8 / qdu8 qc8w GEMM configs of fully connected layers, no bias, clamp to ±infinity, mr = 1 for
  one-row batches; on AArch64 xnn_subgraph_optimize_packed_lhs gives it qpint8 (KleidiAI qai8dxp x qsi8cxp, as for
  FULLY_CONNECTED). It is never lowered to a fully connected node. The port runs FullyConnectedQd8's row
  quantization, GEMM and epilogue (KleidiAI rows and unfused epilogue on Arm64 with dot products), one GEMM over all
  rows when the rhs has one batch, else whole batches per task. Port note: a runtime (non-constant) int8 rhs keeps
  the builtin kernel (the delegate would define it as static data at delegation time). New goldens `xnn_qd8_bmm_*`
  (`tools/golden/make_xnn_qd8_bmm_golden.py`, 11 cases: per-tensor / per-channel, adj_x / adj_y, rhs batches, lhs and
  4-D batch broadcast, m = 1, half-integer tie rows, a 128 x 256 x 96 case), plus `output_xnnpack_arm64_*` for them and
  for `exact_f32_hybrid_batch_matmul` / `q_batch_matmul_mixed`: bit-exact with the x86 recording on all four x86
  tiers (no bias, so the sse kernels' x · s + 0 equals the fused fma(x, s, 0); checked against the pinned XNNPACK with
  its tiers masked, tiers 0-3 all equal to the wheel) and with the aarch64 recording under qemu, 1 and 4 threads;
  exact mode is unchanged (EvalHybrid, bit-exact with the builtin kernel). The older `xnn_qd8_fc_*` goldens are now
  in XnnpackFloatKernelsAreBitExact too (on Arm64 against their aarch64 recording). Before, the default mode was off by
  up to 6.6 on the tie rows (the builtin kernel's rounding) and ~1e-6 elsewhere. Sapphire Rapids (AMX), interleaved
  min-of-mins, us, XNNPACK / port before (EvalHybrid) / port now: T=1 128x256x96 10 / 1703 / 13, 128x1024x1024
  122 / 122498 / 167, 1x1024x4096 158 / 67461 / 99, adj_y 64x512x512 17 / 8761 / 21, 8 batches of 128x64x128
  44-53 / 5825 / 63; T=4 9 / 1686 / 6, 53 / 122747 / 50, 12 / 64891 / 12, 15 / 8856 / 12, 15 / 5508 / 20. The real
  LLM in the LiteRT-LM tests has no hybrid BATCH_MATMUL (all its BATCH_MATMULs are float x float).
- [x] Exact mode's hybrid BATCH_MATMUL (2026-12-27; EvalHybrid was a scalar loop, 4-100x slower than upstream's
  builtin kernel): `EvalHybridGemm` (BatchMatMulHybrid.cs) quantizes the lhs rows as before, packs each rhs batch
  once when constant and runs Σ w·(q + 128) on GemmInt8 (VNNI / AMX / AVX2 / NEON tiles, threaded); its epilogue
  subtracts 128 · Σw and performs the reference's float steps per element (total − (float)Σw · offset back to int32,
  0 + scale · total), so it is bit-exact with EvalHybrid, which stays the reference (`ForceReference`).
  `SimdTierTests.HybridBatchMatMulGemmMatchesReference` (10 models, random inputs, 1-4 threads); the `xnn_qd8_bmm_*`
  goldens are now in ExactModeFloatKernelsAreBitExact (their output_0 is the builtin kernel) besides
  `exact_f32_hybrid_batch_matmul` / `q_batch_matmul_mixed`. Sapphire Rapids (AMX), interleaved min-of-mins, us,
  upstream builtin / port before / port now: T=1 128x256x96 400 / 1700 / 27, 128x1024x1024 15198 / 123956 / 237,
  1x1024x4096 727 / 70255 / 119, adj_y 64x512x512 1916 / 10579 / 38, 8 batches of 128x64x128 1235 / 5540 / 158;
  T=4 402 / 1685 / 23, 15114 / 123859 / 82, 734 / 71592 / 13, 1913 / 8790 / 24, 1303 / 5557 / 147 (upstream's
  builtin is single-threaded; the batched case runs one small GEMM per batch).
- [x] int8 / uint8 / int16 RESIZE_BILINEAR (2026-12-27): see Phase 3b, "Quantized RESIZE_BILINEAR".
- [x] f16 kernels (neonfp16arith) on Arm64 (2026-12-27): FORCE_FP16 and the reduced-precision metadata route, see the
  FORCE_FP16 entry under Phase 4 ("Arm64"); the default mode's FLOAT16 ops (HalfOps, XnnHalfUnary) still run their
  managed / x86-form emulations there, checked only where the x86 recordings agree.
- [x] FTZ on Linux arm64 (2026-12-26 e): `XnnFpu` maps a second thunk there (mrs / msr FPCR, FZ | FZ16, as
  pthreadpool's disable_fpu_denormals), with `__clear_cache` from libgcc_s after mapping (`NativeCode.MapExecutable`
  takes the code's architecture; null elsewhere, then the emulation stays). The default mode's XNNPACK scopes and the
  pool workers of a scope now run with FZ on Arm64 like upstream (`FlushToZeroReachesPoolWorkersOnlyInsideAScope`
  runs there and passes under qemu). Not checked on real hardware: AArch64 FZ flushes results that are tiny before
  rounding (x86 FTZ: after), which only the emulated paths (XnnUnary's Ftz) model the x86 way.
- [ ] Upstream's builtin kernels differ between its aarch64 and x86 builds (33 of 229 integer golden outputs: ruy's
  aarch64 requantization in CONV_2D (int4 filters), int8 LSTM (NEON vs NEON_2_SSE), uint8 -> int16 FULLY_CONNECTED,
  int4 data ops; 308 of 636 float outputs: Eigen / ruy with FMA). Exact mode reproduces the x86 build on every
  architecture, as CLAUDE.md defines it; reproducing the aarch64 build there would be a separate mode.
- [ ] Not verifiable here: speed (qemu), real-hardware FPCR / NaN behaviour beyond qemu's emulation, XNNPACK's
  choices that depend on the core (cortex-a55 / a75 asm kernels, i8mm, SVE / SME, KleidiAI); the recordings used
  Neoverse-N1 features only.

## Performance status (CPU)

Re-measured 2026-12-27 at adc29a3 (host: 4-core Intel Xeon @ 2.3 GHz, Sapphire Rapids with AVX512-FP16, AMX-INT8 /
BF16 / FP16, 48 KiB L1d and 2 MiB L2 per core; `lscpu`), 5 interleaved rounds per thread count of XNNPACK (ai-edge-litert
2.5.0 AUTO) and the port's default mode (`full23.sh` / `summ23.py`, scratch), port / XNNPACK as min-of-mins /
median-of-medians:

| model | T=1 XNNPACK us | T=1 port us | T=1 ratio | T=4 XNNPACK us | T=4 port us | T=4 ratio |
|---|---|---|---|---|---|---|
| f_convnext_tiny | 22096 / 23777 | 12256 / 13623 | 0.55 / 0.57 | 5728 / 6435 | 2659 / 3074 | 0.46 / 0.48 |
| f_densenet121 | 4363 / 4704 | 3946 / 4339 | 0.90 / 0.92 | 2100 / 2289 | 2063 / 2238 | 0.98 / 0.98 |
| f_efficientnet_b0 | 2215 / 2306 | 1924 / 2084 | 0.87 / 0.90 | 1124 / 1232 | 997 / 1087 | 0.89 / 0.88 |
| f_mobilenet_v3_small | 315 / 334 | 309 / 336 | 0.98 / 1.01 | 252 / 278 | 235 / 260 | 0.93 / 0.94 |
| f_nasnet_mobile | 27155 / 29018 | 19739 / 20255 | 0.73 / 0.70 | 9786 / 10465 | 6957 / 7295 | 0.71 / 0.70 |
| f_resnet50 | 13669 / 14928 | 9258 / 10345 | 0.68 / 0.69 | 2374 / 2858 | 1975 / 2259 | 0.83 / 0.79 |
| h_convnext_tiny | 34632 / 37458 | 2485 / 2693 | 0.07 / 0.07 | 9276 / 9900 | 1353 / 1450 | 0.15 / 0.15 |
| h_densenet121 | 1174 / 1277 | 1164 / 1278 | 0.99 / 1.00 | 1227 / 1394 | 1134 / 1193 | 0.92 / 0.86 |
| h_efficientnet_b0 | 1970 / 2092 | 1533 / 1638 | 0.78 / 0.78 | 1602 / 1928 | 1172 / 1264 | 0.73 / 0.66 |
| h_mobilenet_v3_small | 315 / 335 | 257 / 309 | 0.82 / 0.92 | 301 / 493 | 247 / 263 | 0.82 / 0.53 |
| h_nasnet_mobile | 20720 / 21471 | 15562 / 16639 | 0.75 / 0.77 | 11054 / 11527 | 7661 / 8069 | 0.69 / 0.70 |
| h_resnet50 | 1695 / 1824 | 1476 / 1572 | 0.87 / 0.86 | 873 / 1010 | 814 / 918 | 0.93 / 0.91 |
| mobilenet_v2 | 5081 / 5364 | 4834 / 5202 | 0.95 / 0.97 | 1520 / 1694 | 1546 / 1685 | 1.02 / 0.99 |
| mobilenet_v2_int8 | 2784 / 3045 | 2165 / 2351 | 0.78 / 0.77 | 913 / 1019 | 901 / 1002 | 0.99 / 0.98 |
| q_convnext_tiny | 38713 / 40153 | 2066 / 2233 | 0.05 / 0.06 | 13480 / 14171 | 1294 / 1446 | 0.10 / 0.10 |
| q_densenet121 | 1043 / 1082 | 854 / 970 | 0.82 / 0.90 | 1038 / 1209 | 668 / 734 | 0.64 / 0.61 |
| q_efficientnet_b0 | 994 / 1052 | 765 / 865 | 0.77 / 0.82 | 602 / 681 | 497 / 574 | 0.83 / 0.84 |
| q_mobilenet_v1_u8 | 9324 / 9967 | 2718 / 2903 | 0.29 / 0.29 | 2481 / 2677 | 1027 / 1175 | 0.41 / 0.44 |
| q_mobilenet_v3_small | 747 / 830 | 196 / 210 | 0.26 / 0.25 | 1098 / 1316 | 177 / 189 | 0.16 / 0.14 |
| q_nasnet_mobile | 70586 / 74104 | 8838 / 9152 | 0.13 / 0.12 | 32737 / 33859 | 6147 / 6511 | 0.19 / 0.19 |
| q_resnet50 | 1562 / 1660 | 1231 / 1290 | 0.79 / 0.78 | 588 / 754 | 553 / 640 | 0.94 / 0.85 |
| transformer | 6446 / 6759 | 6294 / 6746 | 0.98 / 1.00 | 2158 / 2344 | 2032 / 2194 | 0.94 / 0.94 |
| transformer_int8 | 10145 / 10522 | 3996 / 4249 | 0.39 / 0.40 | 10270 / 10841 | 3749 / 3936 | 0.37 / 0.36 |

No model is above 1.01x XNNPACK by median at either thread count (mobilenet_v2_int8 at T=4, an open lead before, is
0.99 / 0.98 here; the highest are f_mobilenet_v3_small T=1 1.01 median and mobilenet_v2 T=4 1.02 min). The one lead
above 1.05x was FORCE_FP16 MobileNetV2 at T=1 (CompiledModel, flags 7, 7 interleaved rounds against the wheel: 1.06 min /
1.08 median, T=4 0.97 / 0.96). Kept: the f16 shadows of runtime tensors share one pool planned by lifetime
(`XnnFp16Plan.PlanPool`, first-fit by size, like XNNPACK's workspace) when the context runs one thread: port A/B over 9
interleaved rounds T=1 2103 / 2248 -> 2047 / 2159 us (0.97 / 0.96), T=4 unchanged (the pool is not used there: pooling
at T=4 was 5-6% slower in two 9-round A/Bs, 757 / 858 -> 806 / 912 us, a slot last written by another core's part of an
earlier node); after it the wheel vs port is T=1 1907 / 2065 vs 2019 / 2163 us (1.05 / 1.04), T=4 771 / 879 vs
732 / 833 (0.94 / 0.95); the hand inverted-residual CNN T=1 45 / 48 vs 47 / 51 us, T=4 51 / 59 vs 46 / 60. Outputs
unchanged (hashes on all four tiers, the FORCE_FP16 goldens bit for bit). The remaining T=1 gap is not located: the
wheel's per-operator f16 times could not be read here (no perf for this kernel; its kernels are local symbols).

Re-measured 2026-12-26 (c) after the depthwise / AVX2 GEMM changes below. Host: 4-core Intel Xeon @ 2.1 GHz
(Sapphire Rapids: AVX-512 VNNI / BF16 / FP16, AMX-INT8, AVX-VNNI; 48 KiB L1d and 2 MiB L2 per core, 260 MiB L3;
`lscpu`). 7 interleaved rounds (XNNPACK, port before this round, port, one after another per model; builtin columns
from the earlier pass of 2026-12-26 on the same host type), min of the per-run minimum latencies in us; every run
warms up for at least 0.5 s (the port also >= 100 invokes) and times at least 1 s / 50 invokes. XNNPACK =
ai-edge-litert 2.5.0 `OpResolverType.AUTO`, builtin = `BUILTIN_WITHOUT_DEFAULT_DELEGATES`, port = default mode
(`tools/LiteRT.BenchmarkModel`). "before" = port/XNNPACK of b46c4a3 in the same rounds. Scripts: `full23.sh` /
`summ23.py` (scratch).

| Model | XNNPACK T=1 | port T=1 | port/XNN | before | builtin T=1 | port/builtin | XNNPACK T=4 | port T=4 | port/XNN | before | builtin T=4 | port/builtin |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mobilenet_v2 | 7261 | 7507 | 1.03 | 1.02 | 29780 | 0.25 | 2070 | 2120 | 1.02 | 1.06 | 21100 | 0.10 |
| mobilenet_v2_int8 | 3634 | 2755 | 0.76 | 0.76 | 17442 | 0.16 | 1078 | 1205 | 1.12 | 1.06 | 17848 | 0.07 |
| transformer | 9206 | 9303 | 1.01 | 1.01 | 45378 | 0.21 | 2781 | 2668 | 0.96 | 1.02 | 44848 | 0.06 |
| transformer_int8 | 12649 | 4956 | 0.39 | 0.39 | 25485 | 0.19 | 12420 | 3808 | 0.31 | 0.32 | 21403 | 0.18 |
| q_mobilenet_v1_u8 | 12181 | 3413 | 0.28 | 0.28 | 15640 | 0.22 | 2727 | 1231 | 0.45 | 0.48 | 12255 | 0.10 |
| f_convnext_tiny | 31167 | 17137 | 0.55 | 0.54 | 53568 | 0.32 | 6109 | 3505 | 0.57 | 0.67 | 52574 | 0.07 |
| f_densenet121 | 8254 | 7154 | 0.87 | 0.86 | 21387 | 0.33 | 3063 | 3141 | 1.03 | 1.04 | 15311 | 0.21 |
| f_efficientnet_b0 | 2988 | 2687 | 0.90 | 0.90 | 10187 | 0.26 | 1700 | 1397 | 0.82 | 0.89 | 8996 | 0.16 |
| f_mobilenet_v3_small | 401 | 389 | 0.97 | 0.98 | 1135 | 0.34 | 388 | 353 | 0.91 | 0.90 | 1284 | 0.27 |
| f_nasnet_mobile | 37034 | 25542 | 0.69 | 0.69 | 61637 | 0.41 | 12070 | 9521 | 0.79 | 0.88 | 50423 | 0.19 |
| f_resnet50 | 18726 | 13585 | 0.73 | 0.75 | 36534 | 0.37 | 3427 | 3161 | 0.92 | 0.84 | 19731 | 0.16 |
| h_convnext_tiny | 45608 | 3420 | 0.07 | 0.07 | 36354 | 0.09 | 11375 | 1854 | 0.16 | 0.17 | 36765 | 0.05 |
| h_densenet121 | 1505 | 1481 | 0.98 | 0.99 | 7324 | 0.20 | 1875 | 1420 | 0.76 | 0.83 | 6120 | 0.23 |
| h_efficientnet_b0 | 2530 | 2027 | 0.80 | 0.80 | 6518 | 0.31 | 2317 | 1668 | 0.72 | 0.73 | 15317 | 0.11 |
| h_mobilenet_v3_small | 399 | 334 | 0.84 | 0.85 | 835 | 0.40 | 352 | 398 | 1.13 | 1.04 | 10481 | 0.04 |
| h_nasnet_mobile | 26579 | 20888 | 0.79 | 0.79 | 42567 | 0.49 | 16723 | 10035 | 0.60 | 0.73 | 146630 | 0.07 |
| h_resnet50 | 2156 | 1754 | 0.81 | 0.83 | 13326 | 0.13 | 1128 | 1114 | 0.99 | 0.87 | 6135 | 0.18 |
| q_convnext_tiny | 48070 | 2595 | 0.05 | 0.06 | 33003 | 0.08 | 16416 | 1619 | 0.10 | 0.10 | 24685 | 0.07 |
| q_densenet121 | 1273 | 1146 | 0.90 | 0.90 | 6867 | 0.17 | 1240 | 799 | 0.64 | 0.61 | 5385 | 0.15 |
| q_efficientnet_b0 | 1237 | 1020 | 0.82 | 0.81 | 9968 | 0.10 | 852 | 666 | 0.78 | 0.83 | 28678 | 0.02 |
| q_mobilenet_v3_small | 995 | 252 | 0.25 | 0.24 | 1597 | 0.16 | 1103 | 208 | 0.19 | 0.22 | 13223 | 0.02 |
| q_nasnet_mobile | 88471 | 11342 | 0.13 | 0.13 | 60042 | 0.19 | 37824 | 8361 | 0.22 | 0.19 | 163793 | 0.05 |
| q_resnet50 | 1897 | 1427 | 0.75 | 0.75 | 13291 | 0.11 | 787 | 708 | 0.90 | 0.92 | 5864 | 0.12 |

The host is noisy: in this run the per-model port / before ratios of models whose code did not change (int8 and
resnet models on AVX-512) range 0.82-1.19 by min at T=4 and 0.94-1.07 at T=1, so the whole-model table cannot resolve
the ~1% gains below; targeted A/B runs (`abbm.sh`, BenchmarkModel, 9-15 rounds) gave port / before mobilenet_v2 T=1
0.989 (min) / 0.974 (median), f_efficientnet_b0 T=1 1.003 / 0.991, f_mobilenet_v3_small T=1 0.970 / 0.956, T=4 1.003 /
1.023, h_mobilenet_v3_small T=4 0.959 / 1.014: no regression beyond noise. Against XNNPACK the port is faster or within
5% on all 23 models at T=1 (closest: mobilenet_v2 1.03, transformer 1.01, h_densenet121 0.98) and on 21 at T=4
(mobilenet_v2_int8 1.12 and h_mobilenet_v3_small 1.13 by min, 1.06 / 1.04 in the "before" column of the same
rounds). Against the builtin kernels the port is 2-50x faster on all 23 models at both thread counts.
Recheck of the two T=4 outliers (2026-12-26 d, same host type, 20 interleaved rounds of XNNPACK and the port,
`full23.sh`; port / XNNPACK): mobilenet_v2_int8 min-of-min 1034 / 1052 us = 0.98, median of medians 1458 / 1462 =
1.00 (per-round min ratios 0.86-1.20): the 1.12 above was noise. h_mobilenet_v3_small min-of-min 350 / 321 = 1.09
(per-round median 1.13), median of medians 472 / 746 = 0.63: the gap is real at the minimum, while the port's typical
invoke is faster.
- [x] h_mobilenet_v3_small at T=4 (2026-12-26 e; 4-core Sapphire Rapids VM, 2.1 GHz, AMX, `lscpu`): the port no
      longer slows down with threads: 15 interleaved rounds (`abbm.sh`, BenchmarkModel min / median of medians) T=4
      340 / 470 us -> 276 / 386 (0.81 / 0.82), T=1 261 / 258 unchanged; XNNPACK in the same session T=1 304, T=4 345
      (it also gets slower with threads here). Findings: (a) with every kernel forced serial inside a 4-thread context
      the model runs in 266 us (= T=1), with the pool's workers spinning but given no work in 280: spinning costs the
      serial ops ~5%, and neither shorter spins (300 / 100 us, `LITERT_SPIN_US` A/B, 7 rounds on three models) nor
      parking the workers helped the whole model, so the 2 ms spin stays; (b) an empty 4-thread job costs ~2 us on
      average (0.7 min) and data written by one core reads at ~12-15 GB/s from another (vs ~60 GB/s from its own
      cache, a 2-thread microbenchmark), so a split op's output costs the next op ~5 us per 64 KiB: that is why serial
      HARD_SWISH / MEAN / MUL after threaded ops got slower, and why small threaded kernels lost even in isolation
      (per node, 1 vs 4 threads, `calib.sh` over 8 models). Changes (outputs unchanged; per-node thread decisions of
      the other models' kernels are the same): AMX GEMMs with fewer than 2^20 multiply-adds and 2^15 outputs stay on
      one thread (was 2^18 multiply-adds; their tiles finish in 1-7 us); the hybrid depthwise kernel splits from 2^16
      input values, or 2^19 multiply-adds with three output rows per thread (was 2^16 multiply-adds; on 6x6 / 12x12
      maps the split was 1.2-2x slower); int8 flat ADD / SUB / MUL from 2^15 elements (was 2^13). Tried and dropped:
      splitting the hybrid depthwise by channel blocks with each task building its own pairs (still slower than one
      thread below ~10 us). 23-model table at T=4 (5 rounds, before -> after, port / XNNPACK by min): h_mobilenet_v3_small
      1.11 -> 0.85, q_mobilenet_v3_small 0.23 -> 0.21, q_convnext_tiny 0.12 -> 0.11, mobilenet_v2_int8 0.99 -> 0.92,
      h_efficientnet_b0 0.83 -> 0.82; the rest within the host's noise (identical code at T=1 differed by up to 25% between
      columns in the same rounds; h_resnet50, whose per-node thread decisions are unchanged, read 0.84 -> 0.89).
Exact mode was not re-timed (its outputs are unchanged, below).
Invoke allocates nothing once warm on all 23 models at T=1 and T=4 (BenchmarkModel, before and after), and every
arena is the same size as b46c4a3's (MiB): mobilenet_v2 6.32, mobilenet_v2_int8 1.58, transformer 1.38,
transformer_int8 0.34, q_mobilenet_v1_u8 1.29, f_ / h_convnext_tiny 1.17 / 1.17, f_ / h_densenet121 1.61 / 0.67,
f_ / h_efficientnet_b0 1.79 / 1.79, f_ / h_mobilenet_v3_small 0.39 / 0.39, f_ / h_nasnet_mobile 4.47 / 4.47,
f_ / h_resnet50 1.17 / 0.61, q_convnext_tiny 0.33, q_densenet121 0.20, q_efficientnet_b0 0.53, q_mobilenet_v3_small
0.18, q_nasnet_mobile 1.55, q_resnet50 0.19.

Regressions found on 2026-12-26 (A/B against ccc4dac, the build of the 2026-12-23 table, in the same rounds; the
float models' ratios vs that table moved with the host, not the code):
- [x] h_convnext_tiny 0.08x -> 0.82x (T=1), 0.21x -> 2.65x (T=4): since 7469e02 its 7x7 grouped convolutions with
  one input / output channel per group (dynamic-range CONV_2D, filter [C, 7, 7, 1]) ran the qd8 path as C separate
  N = 1 GEMMs (4.4 ms per 16x16x96 layer). `ConvQd8` now runs that shape as a channel-vectorized depthwise loop
  (int32 weights [taps][C], Σ (q − zp)·w over the in-image taps, the same `Qd8ImageEpilogue` with zero row sums),
  split over output rows: exact integer sums, so the same bytes. 36.2 -> 3.2 ms (T=1), 34.7 -> 1.9 ms (T=4).
  `ConvQd8Tests` covers it (one channel per group, 1-100 channels, 1-7 taps, strides, dilations, threads).
- [x] Small-K dynamic-range 1x1 convolutions / FCs (h_mobilenet_v3_small nodes 9 / 11 / 14: 25 -> 34 us, 12 -> 19 us
  since the qd8 per-row quantization): `Qd8.MinMax` reproduces XNNPACK's rminmax order (4 accumulators, scalar tail
  fold, shuffle tree) because it decides which NaN survives, ~40 cycles per K = 16 row. New `Qd8.QuantizeRowFast`
  (qd8 FC / conv rows and the qb4w rows): one pass in any order plus a NaN check, the exact-order path only for rows
  with a NaN; without NaN every order yields a value of the same ±0 / DAZ-subnormal class, which QuantizationParams
  maps to the same scale and zero point. Last partial vector by an overlapping load / store. Test
  `FastRowQuantizerMatchesExactOrder` (6000 rows of ±0, subnormals, inf, NaN, ordinary values, with and without FTZ).
- [x] HARD_SWISH: 9b33108's HalfTinyToZero made the output flush redundant (y is tiny only where |x| < 2^-125, the
  lanes it already zeroes); `FlushOutput = false`.
Gaps to XNNPACK closed (same bytes; hashes of all outputs below):
- [x] `XnnUnary`: the kernels' Avx512 / Fma3 / Avx / Sse2 bodies were not always inlined (SigmoidK.Avx512 was a call
  per vector, with the rare huge-|x| path a second call that spilled every register; static readonly table fields
  cost a class-init check per vector in the AggressiveOptimization loops). All are AggressiveInlining, the sigmoid
  table is a folded constant and its huge-|x| lanes are blended. Where MXCSR can be set (Linux x64) the unary
  kernels now run inside an `XnnFpu` scope like XNNPACK's operators: the output flush is skipped, the input flush kept
  (some kernels pass lanes through bitwise ops where XNNPACK multiplies), and SIGMOID / GELU run XNNPACK's avx512f
  instructions as such (`Avx512Ftz`). LOGISTIC 1x48x48x96 T=1: 125 -> 54 us (XNNPACK 54); GELU 1x128x1024 45 -> 35
  (34). Test hook `XnnUnary.SoftwareFtz`: `UnaryOperatorMatchesThisTiersXnnpack` checks both paths per tier.
- [x] SOFTMAX (default mode) runs in an `XnnFpu` scope; its AVX-512 row (`SoftmaxRow512Hw`) drops the emulated
  flushes, the subnormal-detection pass and the cutoff clamp. 4x128x128 T=1: 39 -> 28 us (XNNPACK 23).
  `SoftmaxMatchesThisTiersKernel` checks the hardware path against the recorded XNNPACK rows.
- [x] MEAN / SUM over the last axis (layer norms): the avx512f rsum / rsum2 tail and lane tree in registers instead of
  a stack array, rows without a per-row call. 1x128x1024 T=1: 6.4 -> 5.5 us (XNNPACK 4).
Output check: SHA-256 of the outputs of 47 model files (the 23 benchmark models, conv3d_big, transpose_conv_big, the
22 xchk_conv models), default and exact mode, T=1 and T=4, identical before / after on all four tiers (no switch =
AVX-512, `DOTNET_EnableAVX512=0`, `DOTNET_EnableAVX2=0`, `DOTNET_EnableAVX=0`).
- [x] (2026-12-26 b) float mobilenet_v2 is at 1.00x XNNPACK at T=1 and T=4 in the run above (was 1.02-1.05x).

Round of 2026-12-26 (b): per-op profile of float mobilenet_v2 against XNNPACK's own per-operator profile (LiteRT
`CompiledModel` on CPU with `enable_profiling`, XNNPACK's per-operator events through `LiteRtGetProfilerEvents`;
harness `xprof.c` in scratch, linked against the wheel's libLiteRt.so), plus XNNPACK operators timed in isolation
(operator API, same shapes). Findings (T=1, us; in-model minima over 300 invokes):
- Stem conv (224x224x3 -> 32, 3x3 s2): 260 vs XNNPACK 198 isolated. The 4-pixel blocks carried the pixel stride in a
  register (an `imul` and three `lea` per tap) and every pixel with a padded tap (4 per row plus the whole last row)
  ran one pixel at a time on two FMA chains (latency bound, ~13% of the layer).
- 1x1 convolutions with a partial row block (14x14 = 196 rows, 7x7 = 49) ran the leftover rows one at a time on two
  chains; with small K the per-tile epilogue's `+ -0` (bias first) cost 3-4%.
- Depthwise 3x3: the stride-2 layers went through the generic 4-pixel loop (index and offset loads per tap); stride-1
  layers whose three input rows exceed L1 (112x112x32: a 42 KiB band) read them channel block by channel block.
- In the model, depthwise is still 1.11x (T=1) / 1.25x (T=4) XNNPACK's in-model time while it is at or below it in
  isolation: its output buffers are cold (arena offsets last touched several ops earlier). Writing the outputs
  beforehand (experiment) brings depthwise from 1150 to 1085 us (XNNPACK 1082) and the convolutions from 5438 to
  5378 (XNNPACK 5420), so ~125 us of the remaining gap is buffer placement, not kernels. Software prefetch of the next
  output row did not help.
- MEAN over the last axis (default mode) went through `XnnReduce`'s general contiguous loop: three 64-bit divisions
  and a call per row. SOFTMAX rows: one rmax accumulator and the lane fold through the stack.
Changes (all default mode; outputs unchanged, hashes below):
- [x] `DirectSmallC`: eight- and four-pixel blocks with the pixel stride a generic constant (stride · C = 6 or 3; 16
  accumulators for 32 channels, 8 for 16), two pointers per tap loop; padded-tap pixels in groups of four through
  per-tap pointers (zeros for padding, the same chains). Stem 3x3 s2: mobilenet_v2 251 -> 189 us (XNNPACK 198),
  f_efficientnet_b0 52 -> 38, f_mobilenet_v3_small (16 channels) 35 -> 27.
- [x] Float GEMM: partial row blocks (AVX-512) four rows at a time against one panel (a last group of one to three
  repeating its last row, not stored: eight chains per pass, the panel read once as one stream, prefetched 16 k steps
  ahead); the 16-wide tail panel's partial blocks as eight rows the same way. f_convnext_tiny (FCs / convolutions
  with 4 rows) T=1: FULLY_CONNECTED 16.7 -> 15.9 ms, CONV_2D 1.46 -> 1.38 ms (per-op profile, min of 4 runs). The
  bias-first epilogue skips the `+ -0` (an identity: accumulators are never subnormal under FTZ): 28x28x32 -> 192
  73.5 -> 70.4 us (XNNPACK 70), 14x14x64 -> 384 72.5 -> 69.5 (69.8). (Tried and dropped: single rows against four
  panels at once: 1x1280 -> 1000 174 -> 140 us with the weights cached, but 434 -> 682 us in the model, where the
  weights stream from memory and four interleaved panel streams prefetch worse; panel-major order in groups of four
  panels: no measurable gain.)
- [x] `XnnDepthwise`: `Interior4K3S2` (3x3 stride 2: the 3 x 9 window of four pixels swept column by column, each
  input vector loaded once; 56x56x144 70 -> 58 us, 28x28x192 15.9 -> 13.0, 48x48x96 25.5 -> 21.2); 3x3 stride-1 rows
  whose three input rows take 42 KiB or more run `Interior4K3S1` (pixel blocks outside) instead of `RowK3S1`
  (112x112x32 in-model 179 -> 144 us, 28x28x192 60 -> 52; 48x48x32 and 24x24x144 stay by rows, 5-20% faster there).
  Depthwise in-order totals: mobilenet_v2 T=1 1197 -> 1094 us, T=4 512 -> 477. (Tried and dropped: edge pixels in
  pointer groups of four with the zero buffer, no gain over the per-pixel path.)
- [x] MEAN / SUM over whole rows (`XnnReduce`, normalized S1 = S3 = 1): +0 + rsum(row) · scale per row without the
  index arithmetic: 512x128 6.9 -> 1.9 us (XNNPACK ~3.2), 128x1024 4.6 -> 3.3 (~3.9).
- [x] SOFTMAX (AVX-512, FTZ scope): rmax with XNNPACK's four accumulators (avx512f_u64_acc4) and the lanes folded in
  registers: 4x128x128 27.1 -> 22.0 us (XNNPACK ~23.4), 8x1000 3.1 -> 2.8 (~2.7).
- [x] Tests: `XnnChainOrderTests` (bit-exact against the XNNPACK chains written out as scalar FMAs): GEMM partial row
  blocks / tail panels / panel-major sweeps, stem convolutions (constant-stride blocks, groups, 16/32/48 channels),
  depthwise (row and pixel-block 3x3 stride 1, 3x3 stride 2, 5x5, channel tails), T=1 and T=4.
Output check: SHA-256 of the outputs of the same 47 model files, default and exact mode, T=1 and T=4, identical to
e87d18d's on all four tiers (no switch = AVX-512, `DOTNET_EnableAVX512=0`, `DOTNET_EnableAVX2=0`, `DOTNET_EnableAVX=0`).
- [x] (2026-12-26 c) "Depthwise outputs land in cold arena memory": not a placement difference. What upstream does when
  XNNPACK runs the graph: the delegate defines one xnn value per TFLite tensor (sorted tensor ids; partition inputs /
  outputs external, so they stay in TFLite's arena), and `xnn_create_runtime_v4` / `xnn_plan_memory`
  (src/runtime.c, src/memory-planner.c) places every internal value in one workspace: sizes rounded up to 16
  (XNN_EXTRA_BYTES) then 64 (XNN_ALLOCATION_ALIGNMENT) bytes, sorted by size descending (glibc 2.39 `qsort` is a
  stable merge sort: ties by value id), each placed in the smallest gap between the live blocks whose [first, last
  node] overlaps (else at the end), operator workspaces planned as values of their node, in-place reuse only for
  unary / binary / copy / softmax / static-reshape nodes whose input and output each have one consumer; the
  workspace is `size + 2 * XNN_EXTRA_BYTES`, zeroed at allocation. Simulated for float mobilenet_v2 this gives
  6,021,152 bytes, exactly the workspace allocation seen through an `LD_PRELOAD` shim on the wheel's libLiteRt.so;
  the port's ArenaPlanner arena is 6,623,232 bytes (it also holds the 602,112-byte input and 4,000-byte output, which
  XNNPACK's TFLite arena holds: 6,627,264 in all). Both are greedy best-fit by size and place outputs the same way:
  every depthwise output region was last touched by the same earlier node in both plans (just as cold). Running the
  port with XNNPACK's offsets (test hook, not committed): depthwise in-model 1123.2 vs 1121.6 us, all ops 7000 vs
  6998 (7 interleaved rounds; XNNPACK 1047 in the same rounds), whole invoke 0.98-0.99x with A/A 1.00-1.01x: no
  effect. Page faults: none in steady state (port 5527 / 5551 faults for 100 / 1000 invokes, XNNPACK 2060 / 2087:
  start-up only), so pre-faulting would change nothing. Cache-miss counters are not available (the VM exposes no
  PMU to perf). Measured cause instead: XNNPACK's kernels tolerate the cold outputs better (pre-writing the outputs
  brings the port's nodes 1 / 4 / 14 to XNNPACK's in-model 173 / 251 / 48 us) and node 7 (56x56x144, stride 1) is
  slower in isolation too (port 161-219 us, XNNPACK 161-163); its padded pixels (7% of the pixels, one at a time
  with two loads per multiply-add) took 13% of the node's samples (perf).
- [x] `XnnDepthwise`, 3x3 stride 1 / 2 (AVX-512): rows cut by the top / bottom padding run the pixel-block kernels
  with the padded input rows pointing at a zero row, and the four-pixel blocks at either end of a row that reach one
  column into the padding run them with zero vectors for that column (`Interior4K3S1` / `Interior4K3S2` specialized
  over `IFlag` structs), like XNNPACK's indirection buffer pointing padded taps at its zero buffer: the chains are
  XNNPACK's with the zero products, so the outputs are the same (the per-pixel `Edge` path, which skips padded taps
  and repairs a -0, now only runs the remaining corner / leftover pixels). mobilenet_v2 depthwise in-model T=1
  1146.7 -> 1113.4 (zero rows) -> 1063.0 us (rows and columns; 7 rounds), T=4 491 / 486 -> 467 / 465 (two pairs of 5
  rounds). `DepthwiseChainsMatch` gains odd / even stride-2 widths and 7x7 / 6x9 inputs (left / right blocks).
- [x] Float GEMM, AVX2 / AVX / SSE tiers (`Kernel6`, MR = 6): partial row blocks of two to five rows run `Edge4V`,
  four rows against the panel at a time (a last group of two or three repeating its last row, not stored: eight
  chains instead of two); a single row stays on `KernelEdge` (running it as four rows made the 1x1280 -> 1000
  FULLY_CONNECTED, a weight stream, 392 -> 653 us in the model). The bias-first / no-bias epilogue skips the `+ -0`
  (an identity, as in `Kernel8x32`). `DOTNET_EnableAVX512=0`, mobilenet_v2 CONV_2D in-model T=1 9574 -> 9390 us;
  f_resnet50 T=1 whole model 0.80x / 0.79x (min / median, two 7-round A/B runs), h_resnet50 1.02 / 1.01, mobilenet_v2
  1.02 / 0.95 and f_efficientnet_b0 0.92 / 1.13 (noise).
- [x] Tried and dropped: MEAN over 7x7x1280 swept row by row (partial sums kept in the output, the same bytes,
  test written): isolated 2.7 -> 2.4 us and in the model (T=1, AVX-512) 8.7 -> 8.3, but T=4 7.4 -> 9.2 and AVX2 8.5
  -> 9.8 (64-channel thread chunks lose the register accumulators). Most of the in-model MEAN cost is not its data:
  reading the input just before the node saves only ~1 us (8.7-10.0 -> 7.4-7.7), and SOFTMAX shows the same pattern
  (0.3 us isolated, 3.5 in the model; XNNPACK ~2), so it looks like code / object metadata gone cold after the large
  convolutions (not verified without PMU counters). (Audit 2026-12-27: checked off as the record of a dropped
  experiment; it was never open work.)
Output check: SHA-256 of the outputs of the same 47 model files, default and exact mode, T=1 and T=4, identical to
b46c4a3's on all four tiers (no switch = AVX-512, `DOTNET_EnableAVX512=0`, `DOTNET_EnableAVX2=0`,
`DOTNET_EnableAVX=0`). Arena sizes are unchanged (no planner change); the depthwise zero row is the existing shared
zero buffer, grown to one input row (43 KiB for mobilenet_v2's 112x112x96 layer), outside the arena. Tests: 4095 / 4095 on each
of the four tiers, extra goldens (`LITERT_EXTRA_GOLDEN_DIR`, Sapphire Rapids set) 2414 / 2414.
- [ ] Open: in-model depthwise is still ~1.02-1.06x XNNPACK's on mobilenet_v2's large layers (nodes 4 / 7: cold
  4.8 MB / 1.8 MB inputs streaming from L3); the grouped qd8 conv with more than one channel per group still runs
  one GEMM per group (none of the 23 models has such a layer).
- [x] Float mobilenet_v2 at T=4 (2026-12-26 f): the 1.14-1.18x of the last 23-model tables is the minimum's noise,
  not a regression. 20 interleaved rounds (XNNPACK, b46c4a3, HEAD; one process each, 50+ invokes, >= 1 s): per-round
  median ratio 1.000 (b46c4a3 1.014); per-round ratio of the minima median 1.07 (quartiles 1.03 / 1.11; b46c4a3 1.09);
  min of all minima 0.97 (b46c4a3 1.11). XNNPACK's minima scatter more (1764-2223 us, 10-20% below its median; the
  port's 5-9%), so a 5-7-round min-of-mins swings by +-10%. HEAD's per-node in-order minima are 5% below b46c4a3's.
  Per-op profile (XNNPACK's per-operator events vs the port's in-order nodes, T=4, two runs): CONV_2D min 1.10x /
  avg 0.95x, DEPTHWISE_CONV_2D min 1.26-1.32x / avg 1.25-1.32x (100-150 us), the rest small. Depthwise in the model
  runs at ~2x its isolated time at T=4 only (node 7 56x56x144: 28.8 us repeated, 41 after its producer conv, 66-76
  after nodes 0-6; T=1: no difference). Checked causes: the partitions do line up (a scratch trace of the pool:
  each participant ran 88-98% of its own share of the conv's 16 tasks and 98-99% of the depthwise's 8, the rows
  match), so it is not threads reading other cores' rows; writing into output lines that another core holds dirty
  is (filling node 7's output from the caller before the node: 28.8 -> 68 us, 41 -> 84 us after its conv). That
  ownership transfer (the arena region of node 7's output was last written by node 3 and read by nodes 1 / 2 / 4)
  is the same in XNNPACK's plan (see above). Tried: prefetching the next pixel block's output lines (prefetcht0) in
  Interior4K3S1 / Interior4K3S2: nodes 0-7 chained 72-80 -> 57-62 us, but the whole model's in-order depthwise sum
  unchanged (416 / 470 / 424 vs 424 / 447 / 423 us) and the isolated node 3 us slower: dropped.
  23-model rerun at e353fce (same Sapphire Rapids host type, 5 interleaved rounds, XNNPACK and port, min-of-mins /
  median-of-medians): every model at or below XNNPACK by median at T=4 (0.13-1.01; mobilenet_v2 1.22 / 1.01 with
  XNNPACK's minimum 1664 against its median 2226, mobilenet_v2_int8 1.03 / 1.01, transformer 1.05 / 0.94) and at
  T=1 (0.06-0.99; f_mobilenet_v3_small 1.01 / 1.14 is the one median above, 314 vs 318 us by min).

Recent int8 work: requantization folded into one 64-bit rounding shift (`Requantize.Params`), masked partial-panel
epilogue, 8x32 VNNI tile, A rows (flip / im2col) built inside the GEMM tiles, paired-tap int8 depthwise
(`QuantDepthwisePaired.cs`), threaded int8 elementwise, PAD row merging, and a worker pool that spins on a 2 ms
budget (blocking after a few microseconds cost ~50 us per parallel kernel that followed a serial one).

int8 depthwise paired rows are now built in one pass (int8 -> int16 + offset -> pair interleave, no int16 stage
buffer): mobilenet_v2_int8 depthwise total ~1.8 -> ~1.6 ms. Measured there: requantization ~25% of the depthwise
time, row building ~20%, the multiply loop the rest (not latency-bound: 8 accumulators instead of 4 changed nothing).

Next perf items: low-K / small-N int8 1x1 GEMM (K padding on the AMX path, epilogue cost, 4-thread split); float
transformer thread scaling. Benchmarks need warm-up (tiered JIT): the tool now warms up for 0.5 s and times at least
1 s of runs, like upstream's benchmark_model.

## Known deviations from upstream

(record every intentional deviation here)

- Quantized BASIC LstmCell: upstream's GEMM goes through ruy on x86, which requantizes with
  SaturatingRoundingDoublingHighMul + a round-half-up right shift (gemmlowp / TFLite's RoundingDivideByPOT rounds
  ties away from zero); the port reproduces ruy's rounding there so outputs match.
- Hybrid batch-major LSTM with merged outputs: upstream offsets the per-batch states by the output width
  (`output_batch_leading_dim`, 2 · n_output when merged) and so reads / writes past the state tensors (undefined,
  arena-dependent results); the port offsets them by n_output. Goldens avoid that configuration.
- int4 GATHER: upstream copies `inner_size / 2` bytes (DCHECKs an even inner size; an odd one copies nothing);
  the port moves the unpacked values, which agrees whenever upstream's result is defined.
- QUANTIZE to int4 / uint4 reproduces x86 `static_cast<int32_t>` of NaN / out-of-range values (INT_MIN).
- Blockwise FULLY_CONNECTED / BATCH_MATMUL read the (constant) block parameters once and keep scratch in OpData;
  upstream re-reads and re-allocates them on every invocation.
- String paths of the element-moving kernels (GATHER, GATHER_ND, TILE, SLICE, STRIDED_SLICE) run the numeric int32
  kernel on an index map and then gather the strings in output order (upstream walks the indices with a
  `DynamicBuffer` per kernel); string EQUAL / NOT_EQUAL intern strings to int32 ids. Same outputs, shared validation.
- DETECTION_POSTPROCESS regular NMS runs single-threaded (upstream splits classes across threads and merges
  the per-thread top lists with a total order, so the result is the same).
- Hashtable resources live in their own map (`InterpreterResources.Hashtables`) instead of sharing the typed
  `ResourceMap` with resource variables; ids from VAR_HANDLE and HASHTABLE options therefore cannot collide.

- Optimized kernels are written against .NET SIMD rather than ported from
  ruy/Eigen/XNNPACK; results equal reference within tolerance (float) and
  bit-exact (integer).
- XNNPACK delegate is not ported; the port's built-in optimized kernels play
  its role.
- Kernel errors are thrown as `TfLiteException` and converted to `TfLiteStatus` at the
  op boundary (upstream returns statuses through `TF_LITE_ENSURE*`).
- The op resolver registers each implemented op for versions 1..16; kernels validate
  types/options themselves.
- Read-only tensors are never copied for alignment (model bytes are 64-byte aligned
  or memory-mapped); kernels use unaligned-safe loads.
- DIV int32 rejects zero denominators (upstream: undefined behaviour).
- Exact mode reproduces the builtin float kernels bit for bit where an LLM showed it matters (see "Real LLM
  check"): last-axis MEAN (Eigen's 4-lane redux order; MeanGeneral's left-to-right sum otherwise), SOFTMAX (Eigen
  pexp_float, Eigen sums, `1/sum` multiply, upstream's thread split), LOGISTIC (scalar_logistic_op packetOp /
  scalar op by alignment), EXP / LOG / SIN / COS (libm, no `Vector.*`), float BATCH_MATMUL (non-FMA left-to-right
  sum). This is upstream's x86-64 build (Eigen for baseline SSE, no FMA); upstream's Arm builds fuse `pmadd` and use
  ruy for float GEMM, which the port does not reproduce. TANH, both GELU forms and HARD_SWISH follow the builtin
  kernels too (see Phase 4); other float transcendental ops (ELU's expm1, ...) still use .NET/SIMD implementations
  within the golden tolerance.
- The LiteRT C# API throws `LiteRtException` instead of returning `Expected<T>`;
  `CompiledModel.Run` binds 64-byte aligned buffers zero-copy and copies the others.
- RFFT2D uses a radix-2 double-precision FFT instead of Ooura's `rdft2d` (third_party/fft2d, not in this
  repository); both compute in double and cast to float.
- Model files are memory-mapped copy-on-write (pages stay shared with the page cache until the magic number
  replacement writes to them); upstream's Windows path additionally keeps the unwritten pages of GPU / NPU models
  read-only to save commit charge (`KeepModelBufferReadOnlyUntilWritten`), which the port does not do.
- Unseeded random ops (seed = seed2 = 0) draw their seeds from .NET's `Random` rather than `std::mt19937_64`.
- UNIQUE uses a hash map instead of `std::map` (only lookups are needed; identical results).
- Hybrid input quantization follows upstream's x86 builds (NeonSymmetricQuantizeFloats /
  NeonAsymmetricQuantizeFloats through NEON_2_SSE), not the portable functions an ARMv8 or a non-SSE build would
  use for the same calls (`HybridUtil.QuantizeRow`; ARM builds of upstream round with vcvtaq instead).

## CI

- [x] Upstream GitHub Actions workflows disabled (renamed to `*.yml.disabled`); CI will move to Azure DevOps
- [ ] Azure DevOps pipeline: install the .NET 11 SDK, `dotnet/build.sh` (build + tests on the SIMD tiers)
