# LiteRT → C# (.NET 11) port — plan & backlog

Conventions and layout: see [`CLAUDE.md`](CLAUDE.md). Check items off in the
same commit that lands them; add newly discovered work where it belongs.

Legend: `[x]` done · `[~]` in progress / partial · `[ ]` todo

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
      managed allocations per invoke, per-op-type profile)
- [ ] BenchmarkDotNet micro-benchmarks per kernel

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
- [ ] STABLEHLO_COMPOSITE; WHILE lazy preparation (`ShouldOptimizeMemoryForLargeTensors`)
- [ ] Sparse tensors (DENSIFY, sparse FC)
- [ ] String tensors (`string_util`)
- [~] External buffers / buffers beyond 2 GB (`Buffer.offset/size` handled; `external_buffer` not)
- [ ] Profiler hooks (`tflite/profiling`) → `IProfiler` + EventSource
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
- [ ] uint8 / int16×int8 GEMM; AVX2-VNNI (256-bit) and AdvSimd dot-product paths
- [x] Hybrid (float activations × int8 weights) GEMM (`HybridEpilogue` on `GemmInt8`) + quantize helpers
- [ ] Float16 / BFloat16 conversion helpers (`Half`, `BFloat16`)
- [ ] Int4 / Int2 packing helpers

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
- [ ] CONV_3D, CONV_3D_TRANSPOSE
- [x] SEGMENT_SUM, UNSORTED_SEGMENT_*, BUCKETIZE
- [ ] UNIQUE, SPARSE_TO_DENSE
- [ ] NON_MAX_SUPPRESSION_V4/V5, DETECTION_POSTPROCESS (custom)
- [ ] RANDOM_UNIFORM, RANDOM_STANDARD_NORMAL, MULTINOMIAL (Philox — match upstream)
- [ ] RFFT2D, COMPLEX_ABS, REAL, IMAG
- [ ] BITCAST, BITWISE_XOR, RIGHT_SHIFT, DILATE, REDUCE_WINDOW

### 3b. Quantized (int8 / uint8 / int16) — bit-exact
- [x] QUANTIZE (float→int8/uint8/int16, requantize), DEQUANTIZE (int8/uint8/int16/fp16)
- [ ] per-channel / blockwise QUANTIZE & DEQUANTIZE
- [x] ADD/SUB/MUL int8, uint8 (broadcast; vectorized same-shape int8 path)
- [ ] ADD/SUB/MUL int16 (POT and general scale)
- [x] FULLY_CONNECTED int8 (per-tensor and per-channel)
- [x] FULLY_CONNECTED int16x8 (reference float-scale rounding, int32/int64 accumulators)
- [x] int8 *per-channel* FULLY_CONNECTED: reference float-scale requantization (`FloatScaleEpilogue`), golden with biases
- [ ] FULLY_CONNECTED uint8, int4/int2 weights, non-constant int8 weights
- [x] CONV_2D int8 per-channel (incl. grouped), DEPTHWISE_CONV_2D int8 per-channel
- [x] CONV_2D / DEPTHWISE_CONV_2D int16x8 (reference loops; SIMD to do); int8 depthwise uses vpmaddwd
- [ ] CONV_2D / DEPTHWISE_CONV_2D uint8; vectorized int16x8 conv/FC
- [x] AVERAGE/MAX_POOL int8/uint8
- [x] pooling int16
- [x] SOFTMAX int8/uint8 (reference gemmlowp path; LUT fallback for tiny scales), LOGISTIC/TANH int8/uint8 (LUT)
- [x] int16 softmax / logistic / tanh
- [x] Quantized RELU / RELU6 / RELU_N1_TO_1 / RELU_0_TO_1 (uint8/int8/int16), HARD_SWISH, LEAKY_RELU, PRELU,
      ELU and GELU (int8 LUTs); goldens for all but ELU (the converter keeps ELU in float)
- [x] CONCATENATION (equal params, as upstream int8), RESHAPE/TRANSPOSE/PAD (type-agnostic), MEAN int8/uint8/int16
- [ ] quantized SUM / REDUCE_PROD, uint8 concat with rescaling
- [x] BATCH_MATMUL int8/int16 (reference loops), SQUARED_DIFFERENCE int8, RSQRT int8
      (GetInvSqrtQuantizedMultiplierExp); int8 attention block golden (LayerNorm + MHA + GELU MLP) is bit-exact
- [ ] Vectorize int8 BATCH_MATMUL (VNNI GEMM); int16 RSQRT / LOG LUTs, int8 LOG / SQRT / ABS
- [x] Hybrid FULLY_CONNECTED (EvalHybridDense, sym/asym inputs, per-channel), CONV_2D (EvalHybrid +
      EvalHybridPerChannel) and DEPTHWISE_CONV_2D (EvalHybridPerChannel) on the VNNI int8 GEMM; fp16 weights golden
- [x] Grouped hybrid CONV_2D (reference HybridConvPerChannel)
- [ ] Hybrid BATCH_MATMUL, LSTM, SVDF, EMBEDDING_LOOKUP; int4 / sparse hybrid weights

### 3c. Recurrent & misc
- [x] UNIDIRECTIONAL_SEQUENCE_LSTM float (port of lstm_eval EvalFloat: CIFG, peephole, layer norm, projection,
      diagonal recurrent; goldens cover the plain Keras LSTM; Keras 3 LSTMs lower to WHILE and are covered too)
- [ ] LSTM tests for CIFG / peephole / layer-norm / projection variants (needs hand-built models)
- [ ] LSTM (non-sequence), BIDIRECTIONAL_SEQUENCE_LSTM, hybrid and int8x8_16 LSTM
- [ ] RNN, UNIDIRECTIONAL/BIDIRECTIONAL_SEQUENCE_RNN, SVDF
- [ ] HASHTABLE*, LSH_PROJECTION, SKIP_GRAM, EMBEDDING_LOOKUP_SPARSE
- [ ] StableHLO ops (ADD, MULTIPLY, MAXIMUM, MINIMUM, AND, SHIFT_LEFT, PAD, GATHER, SCATTER, REDUCE_WINDOW, RNG_BIT_GENERATOR, CASE, COMPOSITE)
- [ ] Float16 / BFloat16 tensor support where upstream supports it

## Phase 4 — LiteRT API & end-to-end CPU validation

- [x] `Environment`, `Model`, `Signature`, `CompiledModel` (CPU accelerator),
      `TensorBuffer` (host memory), `Options` / `CpuOptions` (num threads)
- [ ] `TensorBufferRequirements`, buffer types, `Event`
- [x] Signature-based run by index, key, and name-keyed maps
- [ ] Custom op API (`litert_custom_op_kernel.h`)
- [~] End-to-end golden models: small CNN, MLP, attention block (float) done;
      MobileNetV2 int8, decoder LLM block, LSTM model to do
- [~] Performance pass vs. upstream (see table below): float path done, quantized
      path to do; multi-thread scaling on small ops still behind XNNPACK
- [ ] Memory pass: arena size within 5% of upstream (`ArenaPlanner` parity)
- [x] Zero managed allocations per `Invoke` (`AllocationTests` over every golden model; Keras apps checked
      too): struct-based `CpuBackendContext.ExecuteRanges` instead of closures, cached slice geometry,
      stack-allocated shape scratch, `EnsureMsg` interpolation handler, `ResizeTensorLike`. Exceptions:
      ops whose output shape depends on values (WHERE, segment ops, …) and control flow, which, like
      upstream, re-plans subgraph memory on every invoke
- [ ] NuGet packaging, AOT/trimming compatibility (`IsAotCompatible`)

## Phase 5 — GPU (after CPU is complete)

Upstream GPU path is ML Drift (`ml_drift_delegate/`, OpenCL / Metal / WebGPU /
Vulkan). Plan:

- [ ] Survey `ml_drift_delegate` op set and kernel-generation model
- [ ] Choose backend: candidates are Vulkan compute via Silk.NET (cross-vendor),
      OpenCL via Silk.NET.OpenCL (closest to ML Drift's CL path), ILGPU
      (C#-authored kernels, CUDA/OpenCL); decision doc in `dotnet/docs/gpu.md`
- [ ] GPU `TensorBuffer` types + host↔device copies
- [ ] Graph partitioning (delegate model: supported-node subsets → GPU, rest CPU)
- [ ] Ops: elementwise, FC/BatchMatMul, Conv2D/DWConv, pooling, softmax,
      reshape/transpose/concat, then the transformer set
- [ ] Golden validation against CPU path (float tolerances) and upstream GPU where available
- [ ] Performance pass

## Phase 6 — Beyond the core

- [ ] NPU / vendor dispatch API (likely out of scope; evaluate)
- [ ] Tensor API (`tensor/`) graph-building port (optional)
- [ ] Model metadata / signature tooling

---

## Validation status

- Golden suite (`dotnet/tests/golden`, generated by `tools/golden/make_golden.py`):
  168 cases covering every implemented op (float, int8, 16x8, hybrid, fp16 weights, control flow,
  resource variables, LSTM) plus small end-to-end models (CNN, MLP, attention; float and int8),
  run at 1 and 4 threads. All pass. Integer/bool outputs are compared bit-exactly.
- Extra (uncommitted) goldens via `LITERT_EXTRA_GOLDEN_DIR`: Keras applications with random
  weights (MobileNetV3Small, EfficientNetB0, ResNet50, DenseNet121, NASNetMobile, ConvNeXtTiny)
  in float, dynamic-range and int8 form. All float and int8 variants pass (int8 bit-exact);
  hybrid MobileNetV3 / EfficientNet / ConvNeXt pass; hybrid ResNet50 / DenseNet121 / NASNet differ
  by up to ~3% because (a) of the rounding-tie difference below and (b) ULP-level float differences
  from earlier float layers flip individual input quantizations in later hybrid layers.
- Ported upstream unit tests: `simple_memory_arena_test`, `quantization_util_test`
  (QuantizeMultiplier*, MultiplyByQuantizedMultiplier*, CalculateInputRadius).
- `CompiledModel` API tests (run, resize, error paths).
- Quantized golden cases (prefix `q_`, 14 cases incl. an int8 CNN): outputs are compared
  **bit-exactly** against upstream's reference kernels (`BUILTIN_REF`) and within ±1 LSB of
  upstream's optimized kernels (which themselves differ from reference by 1 LSB in places).
- Allocation tests: after warm-up, `Invoke` allocates 0 managed bytes for every golden model except
  value-dependent-shape ops and control flow.
- `dotnet test` → 734 passing.

## Performance status (CPU, float32)

Median latency, Intel Xeon (Sapphire Rapids, 4 vCPU, AVX-512), `tools/LiteRT.BenchmarkModel`
vs. `ai-edge-litert` 2.5 (same machine, interleaved runs):

| Model | Threads | Upstream builtin kernels | Upstream + XNNPACK | C# port |
|---|---|---|---|---|
| MobileNetV2 224 | 1 | 31.2 ms | 8.2–8.5 ms | 9.4–9.9 ms |
| MobileNetV2 224 | 4 | 26.4 ms | 2.7–3.0 ms | 4.0–4.1 ms |
| Transformer (4 layers, 128x256) | 1 | 47.0 ms | 10.1 ms | 10.1 ms |
| Transformer (4 layers, 128x256) | 4 | 49.6 ms | 4.0–4.4 ms | 4.5–5.4 ms |

Int8 (full-integer MobileNetV2, same machine):

| Model | Threads | Upstream builtin kernels | Upstream + XNNPACK | C# port |
|---|---|---|---|---|
| MobileNetV2 int8 | 1 | 18.0 ms | 4.0 ms | 12.1 ms |
| MobileNetV2 int8 | 4 | 18–39 ms | 1.9 ms | 5.1 ms |

Next int8 perf items: depthwise via `vpmaddwd` instead of `vpmulld`, 8×32 int8 GEMM tiles,
cheaper output stage for small-K GEMMs, vectorized int8 pooling and mean.

Next perf items: multi-thread efficiency of medium GEMMs and depthwise conv, fused
softmax, BatchMatMul without per-batch repacking, im2col-free 3x3 conv, NUMA-agnostic
thread pinning. Benchmarks need warm-up (tiered JIT): the tool runs 100 warm-up
invocations by default.

## Known deviations from upstream

(record every intentional deviation here)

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
- Float transcendental ops use .NET/SIMD implementations (`Vector.Exp`, minimax erf,
  `TensorPrimitives`) instead of Eigen; results stay within the golden tolerance.
- The LiteRT C# API throws `LiteRtException` instead of returning `Expected<T>`;
  `CompiledModel.Run` binds 64-byte aligned buffers zero-copy and copies the others.
- Hybrid input quantization follows the repository source, `TfLiteRound(offset + v * inv)`
  (PortableAsymmetricQuantizeFloats). The ai-edge-litert 2.5 wheel used to record goldens behaves
  like `TfLiteRound(v * inv) + offset`; the two differ only when `offset + v * inv` rounds to an exact
  .5 in float. (Switching the formula made hybrid ResNet50 / DenseNet121 match the wheel exactly.)
