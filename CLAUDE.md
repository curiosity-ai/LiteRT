# CLAUDE.md — LiteRT C# / .NET 11 port

This branch hosts a **faithful, high-performance C# port of LiteRT** (the
TFLite runtime plus the LiteRT `CompiledModel` API) targeting **.NET 11**.
The upstream C++ sources in this repository are the specification; the port
lives entirely under `dotnet/`. The task backlog and phase plan are in
[`to-do.md`](to-do.md) — keep it current as work lands.

## Goals (in priority order)

1. **Correctness / fidelity** — numerically match upstream LiteRT on CPU.
   Float kernels: within a few ULP / `1e-5` relative of the reference runtime.
   Quantized kernels: **bit-exact** (same fixed-point math, same rounding) in exact mode
   (`InterpreterOptions.ExactRequantization = true`, or `LITERT_EXACT_REQUANTIZATION=1`). By default
   int8 CONV_2D / DEPTHWISE_CONV_2D / FULLY_CONNECTED / ADD / SUB / MUL requantize like XNNPACK (upstream's default CPU
   path): `(float)acc · scale`, round half to even. That matches XNNPACK exactly and stays within one
   quantization step per op of the builtin kernels. Other quantized kernels are bit-exact in both modes.
   Likewise by default float-input FULLY_CONNECTED with constant int8/int4/int2 weights (dynamic range) quantizes its
   activations per row like XNNPACK (qd8), and float SUM/MEAN over rows adds in XNNPACK's rsum order; exact mode runs
   the builtin hybrid kernels and upstream's summation order.
2. **Performance** — comparable to upstream CPU kernels. Use `Vector128/256/512<T>`,
   `System.Numerics.Tensors.TensorPrimitives`, hardware intrinsics (AVX2/AVX-512/
   AdvSimd) and multithreading; avoid allocations on the `Invoke` hot path.
3. **API parity** — `Environment`, `Model`, `CompiledModel`, `TensorBuffer`,
   `Options` mirroring `litert/cc/*.h`, plus an `Interpreter` mirroring
   `tflite/core/interpreter.h` for lower-level use.
4. **GPU** — only after the CPU port is complete and validated (Phase 5+).

## Layout

```
dotnet/
  LiteRT.slnx                  solution
  build.sh                     installs the SDK if needed, builds, runs tests
  Directory.Build.props        net11.0, LangVersion preview, unsafe, nullable, warnings-as-errors
  src/LiteRT.Schema/           zero-copy FlatBuffer reader for .tflite (Generated/ is GENERATED)
  src/LiteRT.Runtime/          port of tflite/: tensors, Subgraph, ArenaPlanner (Memory/),
                               Interpreter, InterpreterBuilder, op resolver, builtin options
    Kernels/Ops/               builtin kernels, grouped like tflite/kernels/*.cc
    Kernels/Internal/          ports of tflite/kernels/internal (shapes, padding,
                               quantization utils, math helpers)
    Kernels/Internal/Optimized/  SIMD GEMM, broadcasting elementwise engine
  src/LiteRT.Gpu/              GPU delegate (port of tflite/delegates/gpu, OpenCL backend; Cl/ = cl/)
  src/LiteRT/                  public LiteRT API (port of litert/cc): Environment, Model,
                               Signature, CompiledModel, TensorBuffer, Options
  tests/LiteRT.Tests/          xUnit: golden tests vs. upstream, ported upstream unit tests, API tests
  tests/golden/                generated golden models + I/O (committed, small)
  tools/gen_schema.py          schema.fbs -> C# reader generator
  tools/golden/make_golden.py  builds test models (TF) and records upstream outputs (ai-edge-litert)
  tools/LiteRT.BenchmarkModel/ port of benchmark_model (latency, arena, allocations, per-op profile)
  tools/LiteRT.Benchmarks/     BenchmarkDotNet kernel micro-benchmarks (in-process)
```

Upstream ↔ port mapping (keep names recognisable so diffs are reviewable):

| Upstream (C++)                                   | Port (C#)                                   |
|--------------------------------------------------|---------------------------------------------|
| `tflite/converter/schema/schema.fbs`             | `LiteRT.Schema/Generated/Schema.g.cs`        |
| `tflite/core/c/common.h` (`TfLiteTensor`, …)     | `LiteRT.Runtime/Tensor.cs`, `Types.cs`       |
| `tflite/core/subgraph.cc`                        | `LiteRT.Runtime/Subgraph.cs`                 |
| `tflite/arena_planner.cc`, `simple_memory_arena.cc` | `LiteRT.Runtime/Memory/*.cs`              |
| `tflite/core/interpreter{,_builder}.cc`          | `LiteRT.Runtime/Interpreter*.cs`             |
| `tflite/core/api/flatbuffer_conversions.cc`      | `LiteRT.Runtime/BuiltinOptionsParser.cs`, `BuiltinData.cs` |
| `tflite/kernels/<op>.cc`                         | `LiteRT.Runtime/Kernels/Ops/*.cs`            |
| `tflite/kernels/internal/optimized/*.h`          | `LiteRT.Runtime/Kernels/Internal/Optimized/` |
| `tflite/kernels/internal/quantization_util.cc`, `common.h` | `Kernels/Internal/QuantizationUtil.cs` |
| `litert/cc/litert_*.h`                           | `LiteRT/*.cs`                               |
| `tflite/delegates/gpu/cl/*`                      | `LiteRT.Gpu/Cl/*.cs`                        |

## Build & test

The .NET 11 SDK is not preinstalled in cloud containers:

```bash
curl -sSL https://dot.net/v1/dotnet-install.sh | bash -s -- --channel 11.0 --quality preview --install-dir $HOME/.dotnet
export PATH=$HOME/.dotnet:$PATH DOTNET_CLI_TELEMETRY_OPTOUT=1
cd dotnet && dotnet build -c Release LiteRT.slnx && dotnet test -c Release tests/LiteRT.Tests
# or simply: dotnet/build.sh
```

SIMD tiers: run the suite with no switch (AVX-512 here), `DOTNET_EnableAVX512=0` (AVX2 / FMA3), `DOTNET_EnableAVX2=0`
(AVX) and `DOTNET_EnableAVX=0` (SSE). In .NET 11 `DOTNET_EnableAVX512F=0` does not disable AVX-512.

Benchmarking (always warm up: tiered JIT makes the first ~100 invokes slower):

```bash
dotnet run -c Release --project dotnet/tools/LiteRT.BenchmarkModel -- --graph=model.tflite --num_threads=4 --enable_op_profiling=true
```

Compare against upstream with the same venv used for golden data (`OpResolverType.AUTO`
= XNNPACK, `BUILTIN_WITHOUT_DEFAULT_DELEGATES` = the builtin kernels being ported).

Regenerating the schema reader (only when `schema.fbs` changes):

```bash
python3 dotnet/tools/gen_schema.py tflite/converter/schema/schema.fbs dotnet/src/LiteRT.Schema/Generated/Schema.g.cs
```

Golden data (needs a venv with `tensorflow-cpu ai-edge-litert numpy`):

```bash
python3 -m venv /tmp/venv && /tmp/venv/bin/pip install tensorflow-cpu ai-edge-litert numpy
/tmp/venv/bin/python dotnet/tools/golden/make_golden.py dotnet/tests/golden
```

Each golden case is `<name>.tflite` + `<name>.npz` (numpy archive with
`input_<i>` / `output_<i>` arrays) holding inputs and the outputs the
**upstream** runtime produced. Golden tests load the model with the C#
runtime, run it, and compare. Never edit golden outputs by hand.

## Conventions

- **Port, don't redesign.** Follow upstream control flow (Prepare/Eval split,
  OpData, `kReference`/`kGenericOptimized` kernel variants, error checks). When
  deviating for .NET reasons, leave a `// Port note:` comment explaining why.
- Each ported file starts with a header naming the upstream file(s) it ports.
- Hot loops must not read captured closure variables: copy kernel arguments into a
  struct / locals and call a static worker (closure fields defeat register allocation).
  Mark inner kernels `[MethodImpl(MethodImplOptions.AggressiveOptimization)]`.
- Golden models must be generated with default delegates disabled
  (`BUILTIN_WITHOUT_DEFAULT_DELEGATES`) so outputs come from the kernels being ported.
  Exception: ops that upstream runs only through XNNPACK (the MediaPipe custom ops, goldens `mp_*`) are recorded
  with `OpResolverType.AUTO` (`RESOLVERS` in `make_golden.py`).
- Keep a reference implementation for every optimized kernel; tests must check
  optimized == reference (bit-exact for integer paths, in exact mode; fp32-requantized paths are
  checked bit-exact against XNNPACK's formula and against `output_xnnpack_*` golden arrays, which
  `tools/golden/add_xnnpack_outputs.py` records).
- Tensor storage is unmanaged, 64-byte aligned arena memory (like TFLite);
  expose it as `Span<T>`. No per-invoke heap allocations in kernels — scratch
  goes in OpData (allocated in Prepare) or in arena temporaries.
- Integer/quantized arithmetic must reproduce upstream rounding exactly
  (`SaturatingRoundingDoublingHighMul`, `RoundingDivideByPOT`,
  `MultiplyByQuantizedMultiplier`, `TfLiteRound` = round-half-away-from-zero).
- Float math: prefer the same evaluation order as upstream reference kernels
  where it affects results (e.g. accumulation order in conv/FC is free to vary,
  tolerance covers it; activation clamping order is not).
- `unsafe` code is allowed in kernels and memory code; keep public API safe.
- Warnings are errors. Nullable enabled.
- Tests: every kernel gets (a) a golden test vs. upstream runtime and (b) for
  optimized paths, a randomized reference-vs-optimized test.
- Do not modify upstream C++ sources on this branch.
- Update `to-do.md` (check items, add discovered work) in the same commit as
  the work.
