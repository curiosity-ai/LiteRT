// Ports of tflite/kernels/{unique,sparse_to_dense,bitwise_xor,right_shift,bitcast,complex_support}.cc.
using System.Numerics;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

// ------------------------------------------------------------------- UNIQUE
public static unsafe class UniqueKernel
{
    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), 2);
            var input = GetInput(c, n, 0);
            var unique = GetOutput(c, n, 0);
            var index = GetOutput(c, n, 1);
            var p = (TfLiteUniqueParams)n.BuiltinData!;
            EnsureMsg(p.IndexOutType is TfLiteType.Int32 or TfLiteType.Int64,
                $"Unique index output array can only be Int32 or Int64, requested: {p.IndexOutType.GetName()}");
            EnsureTypesEq(unique.Type, input.Type);
            EnsureTypesEq(index.Type, p.IndexOutType);
            EnsureEq(NumDimensions(input), 1);
            // The unique values are determined during evaluation.
            SetTensorToDynamic(unique);
            return c.ResizeTensor(index, CopyDims(input));
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var index = GetOutput(c, n, 1);
            EnsureEq(index.NumElements, input.NumElements);
            bool i64 = ((TfLiteUniqueParams)n.BuiltinData!).IndexOutType == TfLiteType.Int64;
            return input.Type switch
            {
                TfLiteType.Int8 => Eval<sbyte>(c, n, input, i64),
                TfLiteType.Int16 => Eval<short>(c, n, input, i64),
                TfLiteType.Int32 => Eval<int>(c, n, input, i64),
                TfLiteType.Int64 => Eval<long>(c, n, input, i64),
                TfLiteType.Float32 => Eval<float>(c, n, input, i64),
                TfLiteType.UInt8 => Eval<byte>(c, n, input, i64),
                _ => UnsupportedType(input.Type, "UNIQUE"),
            };
        },
    };

    /// <summary>unique.cc EvalImpl: first-occurrence order, index = position in the unique list.</summary>
    private static TfLiteStatus Eval<T>(TfLiteContext c, TfLiteNode n, TfLiteTensor input, bool i64) where T : unmanaged, INumber<T>
    {
        // Port note: std::map is replaced by a hash map; only lookups are needed, so the result is identical.
        var map = new Dictionary<T, int>();
        var values = new List<T>();
        var index = GetOutput(c, n, 1);
        T* data = (T*)input.Data;
        long count = input.NumElements;
        for (long i = 0; i < count; i++)
        {
            if (!map.TryGetValue(data[i], out int u))
            {
                u = map.Count;
                map[data[i]] = u;
                values.Add(data[i]);
            }
            if (i64) ((long*)index.Data)[i] = u; else ((int*)index.Data)[i] = u;
        }
        var unique = GetOutput(c, n, 0);
        var s = c.ResizeTensor(unique, [values.Count]);
        if (s != TfLiteStatus.Ok) return s;
        T* o = (T*)unique.Data;
        for (int i = 0; i < values.Count; i++) o[i] = values[i];
        return TfLiteStatus.Ok;
    }
}

// ------------------------------------------------------------------- SPARSE_TO_DENSE
public static unsafe class SparseToDenseKernel
{
    private const int MaxDimensions = 4;

    private static TfLiteStatus ResizeOutputShape(TfLiteContext c, TfLiteTensor outputShape, TfLiteTensor output) =>
        c.ResizeTensor(output, ShapeHelpers.ReadInts(outputShape));

    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 4);
            EnsureEq(NumOutputs(n), 1);
            var indices = GetInput(c, n, 0);
            var outputShape = GetInput(c, n, 1);
            var values = GetInput(c, n, 2);
            var defaultValue = GetInput(c, n, 3);
            Ensure(NumDimensions(indices) < 3);
            EnsureEq(NumDimensions(outputShape), 1);
            Ensure(NumDimensions(values) < 2);
            EnsureEq(defaultValue.NumElements, 1L);
            Ensure(indices.Type is TfLiteType.Int32 or TfLiteType.Int64);
            Ensure(outputShape.Type is TfLiteType.Int32 or TfLiteType.Int64);
            Ensure(values.Type is TfLiteType.Int32 or TfLiteType.Int64 or TfLiteType.Int8 or TfLiteType.UInt8 or TfLiteType.Float32);
            EnsureTypesEq(values.Type, defaultValue.Type);
            // CheckDimensionsMatch
            switch (NumDimensions(indices))
            {
                case 0:
                case 1:
                    if (NumDimensions(values) != 0) EnsureEq(indices.NumElements, values.NumElements);
                    EnsureEq(outputShape.NumElements, 1L);
                    break;
                default:
                    EnsureEq((long)indices.Dims[1], outputShape.NumElements);
                    if (NumDimensions(values) != 0) EnsureEq((long)indices.Dims[0], values.NumElements);
                    break;
            }
            var output = GetOutput(c, n, 0);
            output.Type = values.Type;
            if (!IsConstantOrPersistentTensor(outputShape))
            {
                SetTensorToDynamic(output);
                return TfLiteStatus.Ok;
            }
            return ResizeOutputShape(c, outputShape, output);
        },
        Invoke = (c, n) =>
        {
            var indices = GetInput(c, n, 0);
            var outputShape = GetInput(c, n, 1);
            var values = GetInput(c, n, 2);
            var defaultValue = GetInput(c, n, 3);
            var output = GetOutput(c, n, 0);
            if (IsDynamicTensor(output))
            {
                var s = ResizeOutputShape(c, outputShape, output);
                if (s != TfLiteStatus.Ok) return s;
            }
            return values.Type switch
            {
                TfLiteType.Float32 => Eval<float>(indices, values, defaultValue, output),
                TfLiteType.Int32 => Eval<int>(indices, values, defaultValue, output),
                TfLiteType.Int64 => Eval<long>(indices, values, defaultValue, output),
                TfLiteType.Int8 => Eval<sbyte>(indices, values, defaultValue, output),
                TfLiteType.UInt8 => Eval<byte>(indices, values, defaultValue, output),
                _ => UnsupportedType(values.Type, "SPARSE_TO_DENSE"),
            };
        },
    };

    /// <summary>reference_ops::SparseToDense on indices extended to 4-D (GetIndicesVector).</summary>
    private static TfLiteStatus Eval<T>(TfLiteTensor indices, TfLiteTensor values, TfLiteTensor defaultValue, TfLiteTensor output)
        where T : unmanaged
    {
        EnsureMsg(output.Dims.Length <= MaxDimensions, "SPARSE_TO_DENSE supports up to 4-D outputs.");
        Span<int> shape = stackalloc int[MaxDimensions];
        shape.Fill(1);
        output.Dims.CopyTo(shape[(MaxDimensions - output.Dims.Length)..]);
        int numIndices = NumDimensions(indices) < 2 ? (int)indices.NumElements : indices.Dims[0];
        int trueDims = NumDimensions(indices) < 2 ? 1 : indices.Dims[1];
        Ensure(trueDims <= MaxDimensions);
        bool scalar = NumDimensions(values) == 0;
        T* o = (T*)output.Data;
        T def = *(T*)defaultValue.Data;
        new Span<T>(o, (int)output.NumElements).Fill(def);
        T* v = (T*)values.Data;
        Span<long> idx = stackalloc long[MaxDimensions];
        for (int i = 0; i < numIndices; i++)
        {
            idx.Clear();
            for (int j = 0; j < trueDims; j++)
            {
                long k = (long)i * trueDims + j;
                idx[MaxDimensions - trueDims + j] = indices.Type == TfLiteType.Int64 ? ((long*)indices.Data)[k] : ((int*)indices.Data)[k];
            }
            long offset = 0;
            for (int d = 0; d < MaxDimensions; d++)
            {
                // IsValidIndex
                if (idx[d] < 0 || idx[d] >= shape[d]) return TfLiteStatus.Error;
                offset = offset * shape[d] + idx[d];
            }
            o[offset] = scalar ? v[0] : v[i];
        }
        return TfLiteStatus.Ok;
    }
}

// ------------------------------------------------------------------- BITWISE_XOR / RIGHT_SHIFT
public static unsafe class BitwiseKernels
{
    private static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode n)
    {
        EnsureEq(NumInputs(n), 2);
        EnsureEq(NumOutputs(n), 1);
        var a = GetInput(c, n, 0); var b = GetInput(c, n, 1); var o = GetOutput(c, n, 0);
        EnsureTypesEq(a.Type, b.Type);
        o.Type = a.Type;
        return c.ResizeTensor(o, HaveSameShapes(a, b) ? CopyDims(a) : CalculateShapeForBroadcast(a, b));
    }

    private struct Body<T> : IBroadcastBody2 where T : unmanaged, IBinaryInteger<T>
    {
        public T* A, B, O;
        public bool Shift;

        public readonly void Invoke(long i, long i1, long i2)
        {
            T x = A[i1], y = B[i2];
            if (!Shift) { O[i] = x ^ y; return; }
            // right_shift.cc RightShift: clamp the shift to [0, bits - 1]; arithmetic for signed types.
            int bits = sizeof(T) * 8;
            int s = y < T.Zero ? 0 : (y > T.CreateTruncating(bits - 1) ? bits - 1 : int.CreateTruncating(y));
            O[i] = x >> s;
        }
    }

    private static TfLiteStatus Eval(TfLiteContext c, TfLiteNode n, bool shift)
    {
        var a = GetInput(c, n, 0); var b = GetInput(c, n, 1); var o = GetOutput(c, n, 0);
        switch (o.Type)
        {
            case TfLiteType.Int8: Run<sbyte>(a, b, o, shift); break;
            case TfLiteType.UInt8: Run<byte>(a, b, o, shift); break;
            case TfLiteType.Int16: Run<short>(a, b, o, shift); break;
            case TfLiteType.UInt16: Run<ushort>(a, b, o, shift); break;
            case TfLiteType.Int32: Run<int>(a, b, o, shift); break;
            case TfLiteType.UInt32: Run<uint>(a, b, o, shift); break;
            default: return UnsupportedType(o.Type, shift ? "RIGHT_SHIFT" : "BITWISE_XOR");
        }
        return TfLiteStatus.Ok;
    }

    private static void Run<T>(TfLiteTensor a, TfLiteTensor b, TfLiteTensor o, bool shift) where T : unmanaged, IBinaryInteger<T>
    {
        var body = new Body<T> { A = (T*)a.Data, B = (T*)b.Data, O = (T*)o.Data, Shift = shift };
        BroadcastIter.ForEach2(o.Dims, a.Dims, b.Dims, ref body);
    }

    public static TfLiteRegistration RegisterBitwiseXor() => new() { Prepare = Prepare, Invoke = (c, n) => Eval(c, n, false) };
    public static TfLiteRegistration RegisterRightShift() => new() { Prepare = Prepare, Invoke = (c, n) => Eval(c, n, true) };
}

// ------------------------------------------------------------------- BITCAST
public static unsafe class BitcastKernel
{
    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            int dims = input.Dims.Length;
            int inSize = input.Type.SizeOf(), outSize = output.Type.SizeOf();
            int[] shape;
            if (inSize > outSize)
            {
                // [...] -> [..., sizeof(T)/sizeof(type)]
                shape = new int[dims + 1];
                input.Dims.CopyTo(shape, 0);
                shape[dims] = inSize / outSize;
            }
            else if (inSize < outSize)
            {
                // [..., sizeof(type)/sizeof(T)] -> [...]
                EnsureEq(input.Dims[dims - 1], outSize / inSize);
                shape = input.Dims[..(dims - 1)];
            }
            else shape = CopyDims(input);
            return c.ResizeTensor(output, shape);
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            if (output.Data != input.Data) Buffer.MemoryCopy(input.Data, output.Data, output.Bytes, input.Bytes);
            return TfLiteStatus.Ok;
        },
    };
}

// ------------------------------------------------------------------- REAL / IMAG / COMPLEX_ABS
public static unsafe class ComplexKernels
{
    private enum Kind { Real, Imag, Abs }

    private static TfLiteRegistration Register(Kind kind) => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            EnsureMsg(input.Type is TfLiteType.Complex64 or TfLiteType.Complex128,
                $"Types other than complex64 and complex128 are not supported: {input.Type.GetName()}");
            EnsureTypesEq(output.Type, input.Type == TfLiteType.Complex64 ? TfLiteType.Float32 : TfLiteType.Float64);
            return c.ResizeTensor(output, CopyDims(input));
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            long count = input.NumElements;
            if (input.Type == TfLiteType.Complex64)
            {
                float* x = (float*)input.Data; float* o = (float*)output.Data;
                for (long i = 0; i < count; i++)
                {
                    float re = x[2 * i], im = x[2 * i + 1];
                    o[i] = kind switch { Kind.Real => re, Kind.Imag => im, _ => float.Hypot(re, im) };
                }
            }
            else
            {
                double* x = (double*)input.Data; double* o = (double*)output.Data;
                for (long i = 0; i < count; i++)
                {
                    double re = x[2 * i], im = x[2 * i + 1];
                    o[i] = kind switch { Kind.Real => re, Kind.Imag => im, _ => double.Hypot(re, im) };
                }
            }
            return TfLiteStatus.Ok;
        },
    };

    public static TfLiteRegistration RegisterReal() => Register(Kind.Real);
    public static TfLiteRegistration RegisterImag() => Register(Kind.Imag);
    public static TfLiteRegistration RegisterComplexAbs() => Register(Kind.Abs);
}

// ------------------------------------------------------------------- RFFT2D
/// <summary>
/// Port of rfft2d.cc. Port note: upstream calls Ooura's <c>rdft2d</c> (third_party/fft2d) in double precision and
/// reorders its packed output; the port computes the same transform with a radix-2 double FFT (rows, then
/// columns), so results agree to double rounding before the final cast to float.
/// </summary>
public static unsafe class Rfft2dKernel
{
    private sealed class OpData
    {
        public double[] Re = [], Im = [];   // [fftHeight, fftWidth/2 + 1]
        public double[] RowRe = [], RowIm = [];
        public double[] Cos = [], Sin = [];
    }

    private static bool IsPowerOfTwo(int v) => v > 0 && (v & (v - 1)) == 0;

    private static TfLiteStatus ResizeOutput(TfLiteContext c, TfLiteNode n)
    {
        var input = GetInput(c, n, 0);
        var len = GetInput(c, n, 1);
        int* l = (int*)len.Data;
        Ensure(IsPowerOfTwo(l[0]));
        Ensure(IsPowerOfTwo(l[1]));
        var shape = CopyDims(input);
        shape[^2] = l[0];
        shape[^1] = l[1] / 2 + 1;
        return c.ResizeTensor(GetOutput(c, n, 0), shape);
    }

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new OpData(),
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            Ensure(NumDimensions(input) >= 2);
            EnsureMsg(input.Type == TfLiteType.Float32, $"Type '{input.Type.GetName()}' for input is not supported by rfft2d.");
            var len = GetInput(c, n, 1);
            EnsureEq(NumDimensions(len), 1);
            EnsureEq(len.Dims[0], 2);
            EnsureMsg(len.Type == TfLiteType.Int32, $"Type '{len.Type.GetName()}' for fft_length is not supported by rfft2d.");
            var output = GetOutput(c, n, 0);
            output.Type = TfLiteType.Complex64;
            if (!IsConstantOrPersistentTensor(len))
            {
                SetTensorToDynamic(output);
                return TfLiteStatus.Ok;
            }
            return ResizeOutput(c, n);
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var len = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            EnsureMsg(output.Type == TfLiteType.Complex64, $"Type '{output.Type.GetName()}' for output is not supported by rfft2d.");
            int h = ((int*)len.Data)[0], w = ((int*)len.Data)[1];
            if (!IsConstantTensor(len))
            {
                var s = ResizeOutput(c, n);
                if (s != TfLiteStatus.Ok) return s;
            }
            else
            {
                int nd = NumDimensions(output);
                EnsureEq(nd, NumDimensions(input));
                EnsureEq(output.Dims[nd - 2], h);
                EnsureEq(output.Dims[nd - 1], w / 2 + 1);
            }
            Eval((OpData)n.UserData!, input, output, h, w);
            return TfLiteStatus.Ok;
        },
    };

    private static void Eval(OpData d, TfLiteTensor input, TfLiteTensor output, int h, int w)
    {
        int rank = input.Dims.Length;
        int inH = input.Dims[rank - 2], inW = input.Dims[rank - 1];
        int slices = 1;
        for (int i = 0; i < rank - 2; i++) slices *= input.Dims[i];
        int ow = w / 2 + 1;
        int maxLen = Math.Max(h, w);
        if (d.Re.Length != h * ow) { d.Re = new double[h * ow]; d.Im = new double[h * ow]; }
        if (d.RowRe.Length < maxLen) { d.RowRe = new double[maxLen]; d.RowIm = new double[maxLen]; }
        if (d.Cos.Length != maxLen / 2)
        {
            d.Cos = new double[Math.Max(maxLen / 2, 1)]; d.Sin = new double[Math.Max(maxLen / 2, 1)];
            for (int k = 0; k < maxLen / 2; k++)
            {
                d.Cos[k] = Math.Cos(2 * Math.PI * k / maxLen);
                d.Sin[k] = -Math.Sin(2 * Math.PI * k / maxLen);
            }
        }
        float* src = (float*)input.Data;
        float* dst = (float*)output.Data;
        int vh = Math.Min(inH, h), vw = Math.Min(inW, w);
        for (int sl = 0; sl < slices; sl++)
        {
            float* x = src + (long)sl * inH * inW;
            // Row transforms (zero-padded / cropped to fft_width).
            for (int i = 0; i < h; i++)
            {
                for (int j = 0; j < w; j++)
                {
                    d.RowRe[j] = i < vh && j < vw ? x[(long)i * inW + j] : 0.0;
                    d.RowIm[j] = 0.0;
                }
                Fft(d.RowRe, d.RowIm, w, d.Cos, d.Sin, maxLen);
                for (int j = 0; j < ow; j++) { d.Re[i * ow + j] = d.RowRe[j]; d.Im[i * ow + j] = d.RowIm[j]; }
            }
            // Column transforms.
            for (int j = 0; j < ow; j++)
            {
                for (int i = 0; i < h; i++) { d.RowRe[i] = d.Re[i * ow + j]; d.RowIm[i] = d.Im[i * ow + j]; }
                Fft(d.RowRe, d.RowIm, h, d.Cos, d.Sin, maxLen);
                for (int i = 0; i < h; i++) { d.Re[i * ow + j] = d.RowRe[i]; d.Im[i * ow + j] = d.RowIm[i]; }
            }
            float* o = dst + (long)sl * h * ow * 2;
            for (int k = 0; k < h * ow; k++) { o[2 * k] = (float)d.Re[k]; o[2 * k + 1] = (float)d.Im[k]; }
        }
    }

    /// <summary>In-place iterative radix-2 forward DFT of length <paramref name="n"/> (twiddles tabulated for <paramref name="tableLen"/>).</summary>
    internal static void Fft(double[] re, double[] im, int n, double[] cos, double[] sin, int tableLen)
    {
        if (n <= 1) return;
        for (int i = 1, j = 0; i < n; i++)
        {
            int bit = n >> 1;
            for (; (j & bit) != 0; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) { (re[i], re[j]) = (re[j], re[i]); (im[i], im[j]) = (im[j], im[i]); }
        }
        for (int size = 2; size <= n; size <<= 1)
        {
            int half = size >> 1, step = tableLen / size;
            for (int start = 0; start < n; start += size)
                for (int k = 0; k < half; k++)
                {
                    double wr = cos[k * step], wi = sin[k * step];
                    int a = start + k, b = a + half;
                    double tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr; im[b] = im[a] - ti;
                    re[a] += tr; im[a] += ti;
                }
        }
    }
}

// ------------------------------------------------------------------- NON_MAX_SUPPRESSION_V4 / V5
/// <summary>Port of non_max_suppression.cc and reference_ops::NonMaxSuppression.</summary>
public static unsafe class NonMaxSuppressionKernel
{
    private struct Candidate { public int Index; public float Score; public int SuppressBeginIndex; }

    private sealed class OpData { public Candidate[] Heap = []; }

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new OpData(),
        Prepare = (c, n) =>
        {
            int numInputs = NumInputs(n);
            EnsureMsg(numInputs is 5 or 6, $"Found NMS op with invalid num inputs: {numInputs}");
            bool soft = numInputs == 6;
            var boxes = GetInput(c, n, 0);
            EnsureTypesEq(boxes.Type, TfLiteType.Float32);
            EnsureEq(NumDimensions(boxes), 2);
            EnsureEq(boxes.Dims[1], 4);
            var scores = GetInput(c, n, 1);
            EnsureTypesEq(scores.Type, TfLiteType.Float32);
            EnsureEq(NumDimensions(scores), 1);
            EnsureEq(boxes.Dims[0], scores.Dims[0]);
            var maxOut = GetInput(c, n, 2);
            EnsureTypesEq(maxOut.Type, TfLiteType.Int32);
            EnsureEq(NumDimensions(maxOut), 0);
            bool maxConst = IsConstantOrPersistentTensor(maxOut);
            int maxOutValue = 0;
            if (maxConst)
            {
                maxOutValue = *(int*)maxOut.Data;
                Ensure(maxOutValue >= 0);
            }
            for (int i = 3; i < numInputs; i++)
            {
                var t = GetInput(c, n, i);
                EnsureTypesEq(t.Type, TfLiteType.Float32);
                EnsureEq(NumDimensions(t), 0);
            }
            EnsureEq(NumOutputs(n), soft ? 3 : 2);
            var selected = GetOutput(c, n, 0);
            selected.Type = TfLiteType.Int32;
            var num = GetOutput(c, n, soft ? 2 : 1);
            num.Type = TfLiteType.Int32;
            var s = c.ResizeTensor(num, []);
            if (s != TfLiteStatus.Ok) return s;
            TfLiteTensor? selScores = null;
            if (soft)
            {
                selScores = GetOutput(c, n, 1);
                selScores.Type = TfLiteType.Float32;
            }
            if (maxConst)
            {
                s = c.ResizeTensor(selected, [maxOutValue]);
                if (s == TfLiteStatus.Ok && selScores != null) s = c.ResizeTensor(selScores, [maxOutValue]);
                return s;
            }
            SetTensorToDynamic(selected);
            if (selScores != null) SetTensorToDynamic(selScores);
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            bool soft = NumInputs(n) == 6;
            var boxes = GetInput(c, n, 0);
            var scores = GetInput(c, n, 1);
            var maxOut = GetInput(c, n, 2);
            int maxOutValue = *(int*)maxOut.Data;
            Ensure(maxOutValue >= 0);
            bool maxConst = IsConstantOrPersistentTensor(maxOut);
            float iou = *(float*)GetInput(c, n, 3).Data;
            float scoreThreshold = *(float*)GetInput(c, n, 4).Data;
            float sigma = 0f;
            if (soft)
            {
                sigma = *(float*)GetInput(c, n, 5).Data;
                EnsureMsg(sigma >= 0, $"Invalid sigma value for soft NMS: {sigma}");
            }
            var selected = GetOutput(c, n, 0);
            var selScores = soft ? GetOutput(c, n, 1) : null;
            var num = GetOutput(c, n, soft ? 2 : 1);
            if (!maxConst)
            {
                var s = c.ResizeTensorLike(selected, [maxOutValue]);
                if (s == TfLiteStatus.Ok && selScores != null) s = c.ResizeTensorLike(selScores, [maxOutValue]);
                if (s != TfLiteStatus.Ok) return s;
            }
            int* sel = (int*)selected.Data;
            float* selS = selScores != null ? (float*)selScores.Data : null;
            int* numSel = (int*)num.Data;
            Nms((OpData)n.UserData!, (float*)boxes.Data, boxes.Dims[0], (float*)scores.Data, maxOutValue, iou, scoreThreshold, sigma,
                sel, selS, numSel);
            // ResetUnusedElementsToZeroes
            for (int i = *numSel; i < maxOutValue; i++) sel[i] = 0;
            if (selS != null) for (int i = *numSel; i < maxOutValue; i++) selS[i] = 0f;
            return TfLiteStatus.Ok;
        },
    };

    private static float Iou(float* boxes, int i, int j)
    {
        float* bi = boxes + 4 * i, bj = boxes + 4 * j;
        float iyMin = MathF.Min(bi[0], bi[2]), iyMax = MathF.Max(bi[0], bi[2]);
        float ixMin = MathF.Min(bi[1], bi[3]), ixMax = MathF.Max(bi[1], bi[3]);
        float jyMin = MathF.Min(bj[0], bj[2]), jyMax = MathF.Max(bj[0], bj[2]);
        float jxMin = MathF.Min(bj[1], bj[3]), jxMax = MathF.Max(bj[1], bj[3]);
        float areaI = (iyMax - iyMin) * (ixMax - ixMin);
        float areaJ = (jyMax - jyMin) * (jxMax - jxMin);
        if (areaI <= 0 || areaJ <= 0) return 0f;
        float inter = MathF.Max(MathF.Min(iyMax, jyMax) - MathF.Max(iyMin, jyMin), 0f) *
                      MathF.Max(MathF.Min(ixMax, jxMax) - MathF.Max(ixMin, jxMin), 0f);
        return inter / (areaI + areaJ - inter);
    }

    private static void Nms(OpData d, float* boxes, int numBoxes, float* scores, int maxOutputSize, float iouThreshold,
        float scoreThreshold, float sigma, int* selected, float* selectedScores, int* numSelected)
    {
        if (d.Heap.Length < numBoxes + 1) d.Heap = new Candidate[numBoxes + 1];
        var heap = d.Heap;
        int size = 0;
        for (int i = 0; i < numBoxes; i++)
            if (scores[i] > scoreThreshold) Push(heap, ref size, new Candidate { Index = i, Score = scores[i] });
        *numSelected = 0;
        int numOutputs = Math.Min(size, maxOutputSize);
        if (numOutputs == 0) return;
        float scale = sigma > 0f ? -0.5f / sigma : 0f;
        while (*numSelected < numOutputs && size > 0)
        {
            var next = Pop(heap, ref size);
            float original = next.Score;
            bool hard = false;
            for (int j = *numSelected - 1; j >= next.SuppressBeginIndex; --j)
            {
                float iou = Iou(boxes, next.Index, selected[j]);
                if (iou >= iouThreshold) { hard = true; break; }
                if (sigma > 0f) next.Score *= MathF.Exp(scale * iou * iou);
                if (next.Score <= scoreThreshold) break;
            }
            next.SuppressBeginIndex = *numSelected;
            if (!hard)
            {
                if (next.Score == original)
                {
                    selected[*numSelected] = next.Index;
                    if (selectedScores != null) selectedScores[*numSelected] = next.Score;
                    ++*numSelected;
                }
                if (next.Score > scoreThreshold) Push(heap, ref size, next);
            }
        }
    }

    // Port note: std::priority_queue's order for equal scores depends on the heap algorithm; these are
    // libstdc++'s __push_heap / __adjust_heap so ties resolve as in upstream builds.
    private static bool Less(in Candidate a, in Candidate b) => a.Score < b.Score;

    private static void Push(Candidate[] h, ref int size, Candidate value)
    {
        int hole = size++;
        SiftUp(h, hole, 0, value);
    }

    private static void SiftUp(Candidate[] h, int hole, int top, Candidate value)
    {
        int parent = (hole - 1) / 2;
        while (hole > top && Less(h[parent], value))
        {
            h[hole] = h[parent];
            hole = parent;
            parent = (hole - 1) / 2;
        }
        h[hole] = value;
    }

    private static Candidate Pop(Candidate[] h, ref int size)
    {
        var result = h[0];
        int len = --size;
        var value = h[len];
        h[len] = result;
        // __adjust_heap(first, 0, len, value)
        int hole = 0, second = 0;
        while (second < (len - 1) / 2)
        {
            second = 2 * (second + 1);
            if (Less(h[second], h[second - 1])) second--;
            h[hole] = h[second];
            hole = second;
        }
        if ((len & 1) == 0 && second == (len - 2) / 2)
        {
            second = 2 * (second + 1);
            h[hole] = h[second - 1];
            hole = second - 1;
        }
        SiftUp(h, hole, 0, value);
        return result;
    }
}

// ------------------------------------------------------------------- RANDOM_UNIFORM / RANDOM_STANDARD_NORMAL / MULTINOMIAL
/// <summary>Port of tsl::random::PhiloxRandom (Philox4x32-10) and random_distributions_utils.h.</summary>
public struct PhiloxRandom
{
    private uint _c0, _c1, _c2, _c3, _k0, _k1;

    public PhiloxRandom(ulong seedLo, ulong seedHi)
    {
        _k0 = (uint)seedLo; _k1 = (uint)(seedLo >> 32);
        _c0 = 0; _c1 = 0; _c2 = (uint)seedHi; _c3 = (uint)(seedHi >> 32);
    }

    public void Skip(ulong count)
    {
        uint lo = (uint)count, hi = (uint)(count >> 32);
        _c0 += lo;
        if (_c0 < lo) ++hi;
        _c1 += hi;
        if (_c1 < hi && ++_c2 == 0) ++_c3;
    }

    /// <summary>Next 4 x uint32 (10 rounds), then advances the counter by one.</summary>
    public (uint, uint, uint, uint) Next()
    {
        uint c0 = _c0, c1 = _c1, c2 = _c2, c3 = _c3, k0 = _k0, k1 = _k1;
        for (int r = 0; r < 10; r++)
        {
            ulong p0 = 0xD2511F53UL * c0, p1 = 0xCD9E8D57UL * c2;
            uint n0 = (uint)(p1 >> 32) ^ c1 ^ k0, n1 = (uint)p1, n2 = (uint)(p0 >> 32) ^ c3 ^ k1, n3 = (uint)p0;
            c0 = n0; c1 = n1; c2 = n2; c3 = n3;
            if (r < 9) { k0 += 0x9E3779B9; k1 += 0xBB67AE85; }
        }
        if (++_c0 == 0 && ++_c1 == 0 && ++_c2 == 0) ++_c3;
        return (c0, c1, c2, c3);
    }

    public static float Uint32ToFloat(uint x) => BitConverter.UInt32BitsToSingle((127u << 23) | (x & 0x7fffffu)) - 1.0f;

    public static double Uint64ToDouble(uint x0, uint x1) =>
        BitConverter.UInt64BitsToDouble((1023UL << 52) | ((ulong)(x0 & 0xfffffu) << 32) | x1) - 1.0;

    public static void BoxMullerFloat(uint x0, uint x1, out float f0, out float f1)
    {
        const float epsilon = 1.0e-7f;
        float u1 = Uint32ToFloat(x0);
        if (u1 < epsilon) u1 = epsilon;
        float v1 = (float)(2.0f * Math.PI * Uint32ToFloat(x1)); // M_PI is a double: computed in double
        float u2 = MathF.Sqrt(-2.0f * MathF.Log(u1));
        f0 = MathF.Sin(v1) * u2;
        f1 = MathF.Cos(v1) * u2;
    }
}

/// <summary>Port of random_ops.cc.</summary>
public static unsafe class RandomKernels
{
    private enum Kind { Uniform, Normal, Multinomial }

    private sealed class OpData { public PhiloxRandom Rng; public double[] Cdf = []; }

    private static readonly object SeedLock = new();
    private static Random? _seedGenerator;

    private static void InitializeOpData(TfLiteNode n)
    {
        var p = (TfLiteRandomParams)n.BuiltinData!;
        long seed = p.Seed, seed2 = p.Seed2;
        if (seed == 0 && seed2 == 0)
        {
            // Port note: upstream draws both seeds from a process-wide std::mt19937_64 seeded by /dev/urandom.
            lock (SeedLock)
            {
                _seedGenerator ??= new Random(System.Security.Cryptography.RandomNumberGenerator.GetInt32(int.MaxValue));
                seed = _seedGenerator.NextInt64(); seed2 = _seedGenerator.NextInt64();
            }
        }
        ((OpData)n.UserData!).Rng = new PhiloxRandom((ulong)seed, (ulong)seed2);
    }

    private static TfLiteRegistration Register(Kind kind) => new()
    {
        Init = (c, n, b) => new OpData(),
        Prepare = (c, n) =>
        {
            var output = GetOutput(c, n, 0);
            if (kind == Kind.Multinomial)
            {
                EnsureEq(NumInputs(n), 2);
                EnsureEq(NumOutputs(n), 1);
                var logits = GetInput(c, n, 0);
                Ensure(logits.Type == TfLiteType.Float32);
                var ns = GetInput(c, n, 1);
                EnsureTypesEq(ns.Type, TfLiteType.Int32);
                InitializeOpData(n);
                if (!IsConstantOrPersistentTensor(logits) || !IsConstantOrPersistentTensor(ns))
                {
                    SetTensorToDynamic(output);
                    return TfLiteStatus.Ok;
                }
                return c.ResizeTensor(output, [logits.Dims[0], *(int*)ns.Data]);
            }
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), 1);
            var shape = GetInput(c, n, 0);
            EnsureTypesEq(shape.Type, TfLiteType.Int32);
            EnsureEq(NumDimensions(shape), 1);
            InitializeOpData(n);
            if (!IsConstantOrPersistentTensor(shape))
            {
                SetTensorToDynamic(output);
                return TfLiteStatus.Ok;
            }
            return c.ResizeTensor(output, ShapeHelpers.ReadInts(shape));
        },
        Invoke = (c, n) =>
        {
            var d = (OpData)n.UserData!;
            var output = GetOutput(c, n, 0);
            if (kind == Kind.Multinomial) return EvalMultinomial(c, n, d, output);
            if (IsDynamicTensor(output))
            {
                var s = c.ResizeTensor(output, ShapeHelpers.ReadInts(GetInput(c, n, 0)));
                if (s != TfLiteStatus.Ok) return s;
            }
            if (output.Type != TfLiteType.Float32)
                return UnsupportedType(output.Type, kind == Kind.Uniform ? "RandomUniform" : "RandomStandardNormal");
            float* buf = (float*)output.Data;
            long size = output.NumElements;
            uint* sm = stackalloc uint[4];
            for (long cur = 0; cur < size;)
            {
                var (s0, s1, s2, s3) = d.Rng.Next();
                long net = Math.Min(4, size - cur);
                if (kind == Kind.Uniform)
                {
                    sm[0] = s0; sm[1] = s1; sm[2] = s2; sm[3] = s3;
                    for (int i = 0; i < net; i++) buf[cur + i] = PhiloxRandom.Uint32ToFloat(sm[i]);
                }
                else
                {
                    // Upstream writes pairs; an odd tail writes one element past the logical size, which the
                    // port avoids by keeping the pair in locals.
                    PhiloxRandom.BoxMullerFloat(s0, s1, out float a, out float b);
                    buf[cur] = a;
                    if (net > 1) buf[cur + 1] = b;
                    if (net > 2)
                    {
                        PhiloxRandom.BoxMullerFloat(s2, s3, out a, out b);
                        buf[cur + 2] = a;
                        if (net > 3) buf[cur + 3] = b;
                    }
                }
                cur += net;
            }
            return TfLiteStatus.Ok;
        },
    };

    private static TfLiteStatus EvalMultinomial(TfLiteContext c, TfLiteNode n, OpData d, TfLiteTensor output)
    {
        var logitsT = GetInput(c, n, 0);
        EnsureEq(NumDimensions(logitsT), 2);
        int batch = logitsT.Dims[0], classes = logitsT.Dims[1];
        Ensure(classes > 0);
        var nsT = GetInput(c, n, 1);
        EnsureEq(NumDimensions(nsT), 0);
        int numSamples = *(int*)nsT.Data;
        Ensure(numSamples >= 0);
        if (IsDynamicTensor(output))
        {
            var s = c.ResizeTensorLike(output, [batch, numSamples]);
            if (s != TfLiteStatus.Ok) return s;
        }
        if (output.Type is not (TfLiteType.Int32 or TfLiteType.Int64)) return UnsupportedType(output.Type, "Multinomial");
        bool i64 = output.Type == TfLiteType.Int64;
        // GenerateMultinomialNumbers
        var rngCopy = d.Rng;
        d.Rng.Skip((ulong)batch * (ulong)((numSamples + 3) / 4 * 4) * 2 * 256);
        if (d.Cdf.Length < classes) d.Cdf = new double[classes];
        var cdf = d.Cdf;
        float* logits = (float*)logitsT.Data;
        Span<uint> results = stackalloc uint[4];
        int used = 4;
        for (int b = 0; b < batch; b++)
        {
            float* row = logits + (long)b * classes;
            float max = float.MinValue;
            for (int i = 0; i < classes; i++) if (float.IsFinite(row[i])) max = Math.Max(max, row[i]);
            double maxLogit = max;
            double total = 0.0;
            for (int i = 0; i < classes; i++)
            {
                if (float.IsFinite(row[i])) total += Math.Exp(row[i] - maxLogit);
                cdf[i] = total;
            }
            for (int j = 0; j < numSamples; j++)
            {
                if (used == 4)
                {
                    var (r0, r1, r2, r3) = rngCopy.Next();
                    results[0] = r0; results[1] = r1; results[2] = r2; results[3] = r3;
                    used = 0;
                }
                double toFind = PhiloxRandom.Uint64ToDouble(results[used], results[used + 1]) * total;
                used += 2;
                // std::upper_bound: first element > toFind
                int lo = 0, hi = classes;
                while (lo < hi)
                {
                    int mid = (lo + hi) >> 1;
                    if (toFind < cdf[mid]) hi = mid; else lo = mid + 1;
                }
                long oi = (long)b * numSamples + j;
                if (i64) ((long*)output.Data)[oi] = lo; else ((int*)output.Data)[oi] = lo;
            }
        }
        return TfLiteStatus.Ok;
    }

    public static TfLiteRegistration RegisterRandomUniform() => Register(Kind.Uniform);
    public static TfLiteRegistration RegisterRandomStandardNormal() => Register(Kind.Normal);
    public static TfLiteRegistration RegisterMultinomial() => Register(Kind.Multinomial);
}

// ------------------------------------------------------------------- DILATE
/// <summary>
/// Port of dilate.cc. Port note: upstream's DilationRunner interleaves row copies with padding fills; the port
/// fills the output with the padding value and then scatters input rows to their dilated positions (same bytes).
/// </summary>
public static unsafe class DilateKernel
{
    private static TfLiteStatus SetupOutput(TfLiteContext c, TfLiteTensor input, TfLiteTensor dilations, TfLiteTensor output)
    {
        int rank = input.Dims.Length;
        Span<int> shape = stackalloc int[rank];
        for (int i = 0; i < rank; i++) shape[i] = (input.Dims[i] - 1) * ((int*)dilations.Data)[i] + 1;
        return c.ResizeTensorLike(output, shape);
    }

    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 3);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0); var dil = GetInput(c, n, 1); var pad = GetInput(c, n, 2); var output = GetOutput(c, n, 0);
            Ensure(input.Dims.Length > 0);
            EnsureTypesEq(input.Type, output.Type);
            EnsureTypesEq(input.Type, pad.Type);
            if (!IsConstantTensor(dil))
            {
                SetTensorToDynamic(output);
                return TfLiteStatus.Ok;
            }
            return SetupOutput(c, input, dil, output);
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0); var dil = GetInput(c, n, 1); var pad = GetInput(c, n, 2); var output = GetOutput(c, n, 0);
            EnsureTypesEq(dil.Type, TfLiteType.Int32);
            EnsureEq(dil.Dims.Length, 1);
            int rank = input.Dims.Length;
            EnsureEq(dil.Dims[0], rank);
            int* d = (int*)dil.Data;
            for (int i = 0; i < rank; i++) Ensure(d[i] >= 1);
            if (!IsConstantTensor(dil))
            {
                var s = SetupOutput(c, input, dil, output);
                if (s != TfLiteStatus.Ok) return s;
            }
            int es = input.Type.SizeOf();
            long total = output.NumElements;
            byte* o = output.Data;
            for (long i = 0; i < total; i++) Buffer.MemoryCopy(pad.Data, o + i * es, es, es);
            if (input.NumElements == 0) return TfLiteStatus.Ok;
            Span<long> outStride = stackalloc long[rank];
            long acc = 1;
            for (int i = rank - 1; i >= 0; i--) { outStride[i] = acc; acc *= output.Dims[i]; }
            int last = rank - 1;
            int inner = input.Dims[last];
            long rows = input.NumElements / inner;
            Span<int> idx = stackalloc int[rank];
            byte* src = input.Data;
            for (long r = 0; r < rows; r++)
            {
                long off = 0;
                for (int k = 0; k < last; k++) off += (long)idx[k] * d[k] * outStride[k];
                if (d[last] == 1) Buffer.MemoryCopy(src, o + off * es, (long)inner * es, (long)inner * es);
                else
                    for (int j = 0; j < inner; j++) Buffer.MemoryCopy(src + (long)j * es, o + (off + (long)j * d[last]) * es, es, es);
                src += (long)inner * es;
                for (int k = last - 1; k >= 0; k--)
                {
                    if (++idx[k] < input.Dims[k]) break;
                    idx[k] = 0;
                }
            }
            return TfLiteStatus.Ok;
        },
    };
}

// ------------------------------------------------------------------- REDUCE_WINDOW
/// <summary>Port of the REDUCE_WINDOW (TFLiteData) path of stablehlo_reduce_window.cc: no base dilation, no padding.</summary>
public static unsafe class ReduceWindowKernel
{
    private const int MaxRank = 6; // kMaxReduceWindowRank

    private sealed class OpData
    {
        public long[] InStrides = new long[MaxRank], ReduceStrides = new long[MaxRank], OffsetStrides = new long[MaxRank];
        public long[] OutShape = new long[MaxRank], OutStrides = new long[MaxRank], Window = new long[MaxRank];
        public int Rank;
    }

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new OpData(),
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 5);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0); var init = GetInput(c, n, 1);
            var shapeT = GetInput(c, n, 2); var stridesT = GetInput(c, n, 3); var dilT = GetInput(c, n, 4);
            var output = GetOutput(c, n, 0);
            Ensure(IsConstantTensor(shapeT));
            Ensure(IsConstantTensor(stridesT));
            Ensure(IsConstantTensor(dilT));
            EnsureTypesEq(input.Type, output.Type);
            EnsureTypesEq(input.Type, init.Type);
            EnsureTypesEq(shapeT.Type, TfLiteType.Int64);
            EnsureTypesEq(stridesT.Type, TfLiteType.Int64);
            EnsureTypesEq(dilT.Type, TfLiteType.Int64);
            int rank = input.Dims.Length;
            Ensure(rank > 0 && rank <= MaxRank);
            var d = (OpData)n.UserData!;
            d.Rank = rank;
            long* win = (long*)shapeT.Data, str = (long*)stridesT.Data, dil = (long*)dilT.Data;
            // ReduceWindowData
            d.InStrides[rank - 1] = 1;
            for (int i = rank - 2; i >= 0; i--) d.InStrides[i] = input.Dims[i + 1] * d.InStrides[i + 1];
            var outShape = new int[rank];
            for (int i = 0; i < rank; i++)
            {
                d.Window[i] = win[i];
                d.ReduceStrides[i] = dil[i] * d.InStrides[i];
                d.OffsetStrides[i] = str[i] * d.InStrides[i];
                long dilated = (win[i] - 1) * dil[i] + 1;
                d.OutShape[i] = input.Dims[i] < dilated ? 0 : (input.Dims[i] - dilated) / str[i] + 1;
                outShape[i] = checked((int)d.OutShape[i]);
            }
            d.OutStrides[rank - 1] = 1;
            for (int i = rank - 2; i >= 0; i--) d.OutStrides[i] = d.OutShape[i + 1] * d.OutStrides[i + 1];
            return c.ResizeTensor(output, outShape);
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteReduceWindowParams)n.BuiltinData!;
            var input = GetInput(c, n, 0); var init = GetInput(c, n, 1); var output = GetOutput(c, n, 0);
            var d = (OpData)n.UserData!;
            int fn = p.ReduceFunction;
            if (fn is < 1 or > 6) { c.ReportError("unsupported reduction body."); return TfLiteStatus.Error; }
            switch (input.Type)
            {
                case TfLiteType.Bool:
                case TfLiteType.Int8: Run<sbyte>(d, input, init, output, fn); break;
                case TfLiteType.Int16: Run<short>(d, input, init, output, fn); break;
                case TfLiteType.Int32: Run<int>(d, input, init, output, fn); break;
                case TfLiteType.Int64: Run<long>(d, input, init, output, fn); break;
                case TfLiteType.UInt8: Run<byte>(d, input, init, output, fn); break;
                case TfLiteType.Float32: Run<float>(d, input, init, output, fn); break;
                case TfLiteType.Float64: Run<double>(d, input, init, output, fn); break;
                default: return UnsupportedType(input.Type, "REDUCE_WINDOW");
            }
            return TfLiteStatus.Ok;
        },
    };

    private static T Apply<T>(int fn, T a, T b) where T : unmanaged, INumber<T> => fn switch
    {
        1 => a + b,
        2 => a * b,
        3 => a <= b ? a : b,
        4 => a >= b ? a : b,
        5 => (a != T.Zero && b != T.Zero) ? T.One : T.Zero, // std::logical_and, stored back into T
        _ => (a != T.Zero || b != T.Zero) ? T.One : T.Zero,
    };

    private static void Run<T>(OpData d, TfLiteTensor input, TfLiteTensor init, TfLiteTensor output, int fn) where T : unmanaged, INumber<T>
    {
        T* x = (T*)input.Data;
        T* o = (T*)output.Data;
        T iv = *(T*)init.Data;
        int rank = d.Rank;
        long total = output.NumElements;
        Span<long> oi = stackalloc long[rank];
        Span<long> wi = stackalloc long[rank];
        long windowSize = 1;
        for (int i = 0; i < rank; i++) windowSize *= d.Window[i];
        for (long e = 0; e < total; e++)
        {
            long baseOff = 0;
            for (int i = 0; i < rank; i++) baseOff += oi[i] * d.OffsetStrides[i];
            // StridedReduce: window elements in row-major order.
            T acc = iv;
            wi.Clear();
            for (long w = 0; w < windowSize; w++)
            {
                long off = baseOff;
                for (int i = 0; i < rank; i++) off += wi[i] * d.ReduceStrides[i];
                acc = Apply(fn, acc, x[off]);
                for (int i = rank - 1; i >= 0; i--)
                {
                    if (++wi[i] < d.Window[i]) break;
                    wi[i] = 0;
                }
            }
            o[e] = acc;
            for (int i = rank - 1; i >= 0; i--)
            {
                if (++oi[i] < d.OutShape[i]) break;
                oi[i] = 0;
            }
        }
    }
}
