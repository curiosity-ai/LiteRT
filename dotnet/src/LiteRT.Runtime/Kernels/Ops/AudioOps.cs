// Ports of the custom ops registered by tflite/core/kernels/register.cc:
//   AudioSpectrogram      tflite/kernels/audio_spectrogram.cc + internal/spectrogram.cc
//   Mfcc                  tflite/kernels/mfcc.cc + internal/mfcc.cc, mfcc_dct.cc, mfcc_mel_filterbank.cc
//   NumericVerify         tflite/kernels/numeric_verify.cc
//   aeq.hadamard_rotation tflite/kernels/hadamard_rotation.cc
using LiteRT.Runtime.Kernels.Internal;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe class AudioSpectrogramKernel
{
    public const string CustomName = "AudioSpectrogram";

    private sealed class OpData
    {
        public int WindowSize, Stride, OutputHeight, FftLength;
        public bool MagnitudeSquared;
        public double[] Window = [], Re = [], Im = [], Cos = [], Sin = [];
        public float[] Channel = [];
    }

    private static int NextPowerOfTwo(int v)
    {
        int p = 1;
        while (p < v) p <<= 1;
        return p;
    }

    public static TfLiteRegistration Register() => new()
    {
        CustomName = CustomName,
        Init = (c, n, buffer) =>
        {
            var m = FlexBuffers.GetRoot(buffer.ToArray()).AsMap();
            return new OpData
            {
                WindowSize = (int)m["window_size"].AsInt64(),
                Stride = (int)m["stride"].AsInt64(),
                MagnitudeSquared = m["magnitude_squared"].AsBool(),
            };
        },
        Prepare = (c, n) =>
        {
            var d = (OpData)n.UserData!;
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            EnsureEq(NumDimensions(input), 2);
            EnsureTypesEq(output.Type, TfLiteType.Float32);
            EnsureTypesEq(input.Type, output.Type);
            // Spectrogram::Initialize: periodic Hann window, FFT length = next power of two.
            Ensure(d.WindowSize >= 2 && d.Stride >= 1);
            d.FftLength = NextPowerOfTwo(d.WindowSize);
            d.Window = new double[d.WindowSize];
            double pi = Math.Atan(1.0) * 4.0;
            for (int i = 0; i < d.WindowSize; i++) d.Window[i] = 0.5 - 0.5 * Math.Cos(2.0 * pi * i / d.WindowSize);
            d.Re = new double[d.FftLength];
            d.Im = new double[d.FftLength];
            d.Cos = new double[Math.Max(d.FftLength / 2, 1)];
            d.Sin = new double[Math.Max(d.FftLength / 2, 1)];
            for (int k = 0; k < d.FftLength / 2; k++)
            {
                d.Cos[k] = Math.Cos(2 * Math.PI * k / d.FftLength);
                d.Sin[k] = -Math.Sin(2 * Math.PI * k / d.FftLength);
            }
            long samples = input.Dims[0];
            long lengthMinusWindow = samples - d.WindowSize;
            d.OutputHeight = lengthMinusWindow < 0 ? 0 : (int)(1 + lengthMinusWindow / d.Stride);
            d.Channel = new float[samples];
            return c.ResizeTensor(output, [input.Dims[1], d.OutputHeight, 1 + d.FftLength / 2]);
        },
        Invoke = (c, n) =>
        {
            var d = (OpData)n.UserData!;
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            int samples = input.Dims[0], channels = input.Dims[1];
            int width = 1 + d.FftLength / 2;
            float* x = (float*)input.Data, o = (float*)output.Data;
            for (int ch = 0; ch < channels; ch++)
            {
                float* slice = o + (long)ch * d.OutputHeight * width;
                for (int i = 0; i < samples; i++) d.Channel[i] = x[(long)i * channels + ch];
                // ComputeSquaredMagnitudeSpectrogram: windows start at 0, stride apart, in double precision.
                // Port note: upstream uses Ooura's rdft; the port uses a radix-2 complex FFT of the real frame.
                for (int row = 0; row < d.OutputHeight; row++)
                {
                    int start = row * d.Stride;
                    for (int j = 0; j < d.FftLength; j++)
                    {
                        d.Re[j] = j < d.WindowSize ? d.Channel[start + j] * d.Window[j] : 0.0;
                        d.Im[j] = 0.0;
                    }
                    Rfft2dKernel.Fft(d.Re, d.Im, d.FftLength, d.Cos, d.Sin, d.FftLength);
                    float* r = slice + (long)row * width;
                    for (int i = 0; i < width; i++)
                    {
                        double re = d.Re[i], im = d.Im[i];
                        float sq = (float)(re * re + im * im);
                        r[i] = d.MagnitudeSquared ? sq : MathF.Sqrt(sq);
                    }
                }
            }
            return TfLiteStatus.Ok;
        },
    };
}

public static unsafe class MfccKernel
{
    public const string CustomName = "Mfcc";

    private sealed class OpData
    {
        public float UpperFrequencyLimit, LowerFrequencyLimit;
        public int FilterbankChannelCount, DctCoefficientCount;
        // Mfcc state for the last (channels, sample rate) seen; rebuilt when they change.
        public int InitChannels = -1, InitRate = -1;
        public bool Initialized;
        public int StartIndex, EndIndex;
        public int[] BandMapper = [];
        public double[] Weights = [], Working = [], Input = [];
        public double[][] Cosines = [];
    }

    private static double FreqToMel(double freq) => 1127.0 * Math.Log(1.0 + freq / 700.0);

    public static TfLiteRegistration Register() => new()
    {
        CustomName = CustomName,
        Init = (c, n, buffer) =>
        {
            var m = FlexBuffers.GetRoot(buffer.ToArray()).AsMap();
            // The frequency limits are read with AsInt64, as upstream.
            return new OpData
            {
                UpperFrequencyLimit = m["upper_frequency_limit"].AsInt64(),
                LowerFrequencyLimit = m["lower_frequency_limit"].AsInt64(),
                FilterbankChannelCount = (int)m["filterbank_channel_count"].AsInt64(),
                DctCoefficientCount = (int)m["dct_coefficient_count"].AsInt64(),
            };
        },
        Prepare = (c, n) =>
        {
            var d = (OpData)n.UserData!;
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), 1);
            var wav = GetInput(c, n, 0);
            var rate = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            EnsureEq(NumDimensions(wav), 3);
            EnsureEq(rate.NumElements, 1L);
            EnsureTypesEq(output.Type, TfLiteType.Float32);
            EnsureTypesEq(wav.Type, output.Type);
            EnsureTypesEq(rate.Type, TfLiteType.Int32);
            return c.ResizeTensor(output, [wav.Dims[0], wav.Dims[1], d.DctCoefficientCount]);
        },
        Invoke = (c, n) =>
        {
            var d = (OpData)n.UserData!;
            var wav = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            int sampleRate = *(int*)GetInput(c, n, 1).Data;
            int channels = wav.Dims[2], samples = wav.Dims[1], audioChannels = wav.Dims[0];
            // Port note: upstream builds the Mfcc (filterbank + DCT tables) on every invocation; it is cached
            // here per (spectrogram channels, sample rate).
            if (d.InitChannels != channels || d.InitRate != sampleRate) Initialize(d, channels, sampleRate);
            float* src = (float*)wav.Data, dst = (float*)output.Data;
            int k = d.DctCoefficientCount;
            for (int a = 0; a < audioChannels; a++)
                for (int s = 0; s < samples; s++)
                {
                    float* frame = src + (long)a * samples * channels + (long)s * channels;
                    float* o = dst + (long)a * samples * k + (long)s * k;
                    for (int i = 0; i < channels; i++) d.Input[i] = frame[i];
                    Compute(d, o);
                }
            return TfLiteStatus.Ok;
        },
    };

    private static void Initialize(OpData d, int inputLength, double sampleRate)
    {
        d.InitChannels = inputLength;
        d.InitRate = (int)sampleRate;
        d.Input = new double[inputLength];
        int numChannels = d.FilterbankChannelCount;
        double lower = d.LowerFrequencyLimit, upper = d.UpperFrequencyLimit;
        // MfccMelFilterbank::Initialize
        bool ok = numChannels >= 1 && sampleRate > 0 && inputLength >= 2 && lower >= 0 && upper > lower;
        if (ok)
        {
            var center = new double[numChannels + 1];
            double melLow = FreqToMel(lower), melHi = FreqToMel(upper);
            double melSpacing = (melHi - melLow) / (numChannels + 1);
            for (int i = 0; i < numChannels + 1; i++) center[i] = melLow + melSpacing * (i + 1);
            double hzPerSbin = 0.5 * sampleRate / (inputLength - 1);
            d.StartIndex = (int)(1.5 + lower / hzPerSbin);
            d.EndIndex = (int)(upper / hzPerSbin);
            d.BandMapper = new int[inputLength];
            int channel = 0;
            for (int i = 0; i < inputLength; i++)
            {
                double melf = FreqToMel(i * hzPerSbin);
                if (i < d.StartIndex || i > d.EndIndex) d.BandMapper[i] = -2;
                else
                {
                    while (channel < numChannels && center[channel] < melf) channel++;
                    d.BandMapper[i] = channel - 1;
                }
            }
            d.Weights = new double[inputLength];
            for (int i = 0; i < inputLength; i++)
            {
                channel = d.BandMapper[i];
                if (i < d.StartIndex || i > d.EndIndex) d.Weights[i] = 0.0;
                else if (channel >= 0)
                    d.Weights[i] = (center[channel + 1] - FreqToMel(i * hzPerSbin)) / (center[channel + 1] - center[channel]);
                else d.Weights[i] = (center[0] - FreqToMel(i * hzPerSbin)) / (center[0] - melLow);
            }
        }
        // MfccDct::Initialize
        int coeffs = d.DctCoefficientCount;
        bool dctOk = coeffs >= 1 && numChannels >= 1 && coeffs <= numChannels;
        if (dctOk)
        {
            d.Cosines = new double[coeffs][];
            double fnorm = Math.Sqrt(2.0 / numChannels);
            double pi = Math.Atan(1.0) * 4.0;
            double arg = pi / numChannels;
            for (int i = 0; i < coeffs; i++)
            {
                d.Cosines[i] = new double[numChannels];
                for (int j = 0; j < numChannels; j++) d.Cosines[i][j] = fnorm * Math.Cos(i * arg * (j + 0.5));
            }
        }
        d.Working = new double[Math.Max(numChannels, 1)];
        d.Initialized = ok && dctOk;
    }

    /// <summary>Mfcc::Compute: mel filterbank, floor + log, DCT.</summary>
    private static void Compute(OpData d, float* output)
    {
        // An uninitialized Mfcc (or a too-short frame) leaves the output vector empty; upstream then fails its
        // size check.
        EnsureMsg(d.Initialized && d.Input.Length > d.EndIndex, "Mfcc: dct_coefficient_count does not match the output size.");
        int numChannels = d.FilterbankChannelCount;
        var w = d.Working;
        Array.Clear(w);
        for (int i = d.StartIndex; i <= d.EndIndex; i++)
        {
            double specVal = Math.Sqrt(d.Input[i]);
            double weighted = specVal * d.Weights[i];
            int channel = d.BandMapper[i];
            if (channel >= 0) w[channel] += weighted;
            channel++;
            if (channel < numChannels) w[channel] += specVal - weighted;
        }
        for (int i = 0; i < numChannels; i++)
        {
            double v = w[i];
            if (v < 1e-12) v = 1e-12; // kFilterbankFloor
            w[i] = Math.Log(v);
        }
        for (int i = 0; i < d.DctCoefficientCount; i++)
        {
            double sum = 0.0;
            var cos = d.Cosines[i];
            for (int j = 0; j < numChannels; j++) sum += cos[j] * w[j];
            output[i] = (float)sum;
        }
    }
}

public static unsafe class NumericVerifyKernel
{
    public const string CustomName = "NumericVerify";

    private sealed class OpData
    {
        public float Tolerance;
        public bool LogIfFailed, FloatInputInitialized;
        public float[] Dequantized = [];
        public double[] Diffs = [];
        public readonly TfLiteTensor Temp = new() { Type = TfLiteType.Float32 };
    }

    public static TfLiteRegistration Register() => new()
    {
        CustomName = CustomName,
        Init = (c, n, buffer) =>
        {
            var m = FlexBuffers.GetRoot(buffer.ToArray()).AsMap();
            return new OpData { Tolerance = m["tolerance"].AsFloat(), LogIfFailed = m["log_if_failed"].AsBool() };
        },
        Prepare = (c, n) =>
        {
            var d = (OpData)n.UserData!;
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var refT = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            Ensure(input.Type is TfLiteType.UInt8 or TfLiteType.Int8 or TfLiteType.Int16 or TfLiteType.Float16);
            EnsureTypesEq(refT.Type, TfLiteType.Float32);
            // Port note: the dequantized temporary is kept in OpData instead of a dynamic temporary tensor.
            d.Dequantized = new float[input.NumElements];
            d.Diffs = new double[input.NumElements];
            output.Type = TfLiteType.Float32;
            output.AllocationType = TfLiteAllocationType.ArenaRwPersistent;
            return c.ResizeTensor(output, CopyDims(input));
        },
        Invoke = (c, n) =>
        {
            var d = (OpData)n.UserData!;
            var input = GetInput(c, n, 0);
            var refT = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            if (IsConstantTensor(input) && d.FloatInputInitialized) return TfLiteStatus.Ok;
            fixed (float* dq = d.Dequantized)
            {
                var tmp = d.Temp;
                tmp.Dims = input.Dims;
                tmp.Data = (byte*)dq;
                tmp.Bytes = d.Dequantized.Length * 4L;
                DequantizeKernel.DequantizeImpl(c, input, tmp, null);
            }
            if (IsConstantTensor(input)) d.FloatInputInitialized = true;
            float* o = (float*)output.Data, r = (float*)refT.Data;
            int count = d.Dequantized.Length;
            if (d.LogIfFailed && d.Tolerance >= 0.1)
            {
                float maxDiff = d.Tolerance * input.Params.Scale;
                for (int i = 0; i < count; i++)
                {
                    o[i] = d.Dequantized[i] - r[i];
                    float diff = Math.Abs(o[i]);
                    if (diff > maxDiff)
                    {
                        c.ReportError($"Mismatch: {r[i]} is quantized to {QuantizeKernel.Load(input, i)} with ({input.Params.Scale}, " +
                                      $"{input.Params.ZeroPoint}). abs({r[i]} - {d.Dequantized[i]}) = {diff} > {maxDiff} (tolerance) " +
                                      $"range percentage {d.Tolerance}.");
                        return TfLiteStatus.Error;
                    }
                }
            }
            else
            {
                double sum = 0;
                for (int i = 0; i < count; i++)
                {
                    o[i] = d.Dequantized[i] - r[i];
                    d.Diffs[i] = d.Dequantized[i] - r[i];
                    sum += d.Diffs[i];
                }
                double mean = sum / count, maxDiff = 0, sq = 0;
                for (int i = 0; i < count; i++)
                {
                    maxDiff = Math.Max(maxDiff, Math.Abs(d.Diffs[i]));
                    double t = d.Diffs[i] - mean;
                    sq += t * t;
                }
                double std = Math.Sqrt(sq / count);
                c.ReportError($"std: {std:F6}, mean: {mean:F6}, max_diff: {maxDiff:F6} (scale: {input.Params.Scale:F6}, " +
                              $"zero_point: {input.Params.ZeroPoint}).");
            }
            return TfLiteStatus.Ok;
        },
    };
}

public static unsafe class HadamardRotationKernel
{
    public const string CustomName = "aeq.hadamard_rotation";

    private sealed class OpData { public bool Initialized; public int HadamardSize; }

    public static TfLiteRegistration Register() => new()
    {
        CustomName = CustomName,
        Init = (c, n, buffer) => new OpData(),
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), 1);
            var d = (OpData)n.UserData!;
            if (!d.Initialized)
            {
                var m = FlexBuffers.GetRoot(n.CustomInitialData.ToArray()).AsMap();
                d.HadamardSize = m["hadamard_size"].AsInt32();
                // random_binary_vector is parsed but unused upstream.
                d.Initialized = true;
            }
            Ensure(GetInput(c, n, 0).Type is TfLiteType.Float32 or TfLiteType.Int32);
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            var d = (OpData)n.UserData!;
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            int h = d.HadamardSize;
            int batch = 1, features = input.Dims[0], featureSize = input.Dims[1];
            if (input.Dims.Length == 3) { batch = input.Dims[0]; features = input.Dims[1]; featureSize = input.Dims[2]; }
            Buffer.MemoryCopy(input.Data, output.Data, output.Bytes, input.Bytes);
            int perFeature = featureSize / h;
            int total = batch * features * perFeature;
            float* o = (float*)output.Data;
            for (int i = 0; i < total; i++) Fwht(o + (long)i * h, h);
            return TfLiteStatus.Ok;
        },
    };

    /// <summary>FWHTFast: the same butterflies (the unrolled variant pairs the same elements), then 1/sqrt(n).</summary>
    private static void Fwht(float* data, int n)
    {
        if ((n & (n - 1)) != 0) return; // upstream prints an error and leaves the data untransformed
        for (int h = 1; h < n; h *= 2)
            for (int i = 0; i < n; i += 2 * h)
                for (int j = i; j < i + h; j++)
                {
                    float x = data[j], y = data[j + h];
                    data[j] = x + y;
                    data[j + h] = x - y;
                }
        float norm = 1.0f / MathF.Sqrt(n);
        for (int i = 0; i < n; i++) data[i] *= norm;
    }
}
