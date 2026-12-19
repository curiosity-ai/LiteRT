// Port of tflite/kernels/detection_postprocess.cc (custom op "TFLite_Detection_PostProcess"):
// SSD box decoding (center-size encodings + anchors) and fast or regular multi-class NMS.
using LiteRT.Runtime.Kernels.Internal;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe class DetectionPostprocessKernel
{
    public const string CustomName = "TFLite_Detection_PostProcess";
    private const int NumCoordBox = 4;
    private const int BatchSize = 1;
    private const int NumDetectionsPerClass = 100;

    private sealed class OpData
    {
        public int MaxDetections, MaxClassesPerDetection, DetectionsPerClass, NumClasses;
        public float NmsScoreThreshold, IouThreshold;
        public bool UseRegularNms;
        public float ScaleY, ScaleX, ScaleH, ScaleW;
        public int DecodedBoxesIndex, ScoresIndex;
        // Per-invoke working storage, grown once (no allocations on the Invoke path).
        public int[] KeepIdx = [], Sorted = [], SortedClass = [];
        public float[] KeepScores = [], ClassScores = [], MaxScores = [];
        public bool[] Active = [];
        public readonly List<int> Selected = [];
        public BoxInfo[] Info = [], MergeTmp = [];
    }

    private static T[] Grow<T>(ref T[] a, int n)
    {
        if (a.Length < n) a = new T[n];
        return a;
    }

    private readonly struct DescendingScore(float[] scores) : IComparer<int>
    {
        public int Compare(int a, int b) => scores[a] != scores[b] ? scores[b].CompareTo(scores[a]) : a.CompareTo(b);
    }

    internal struct BoxInfo
    {
        public int Index;
        public float Score;
    }

    public static TfLiteRegistration Register() => new()
    {
        CustomName = CustomName,
        Init = (c, n, buffer) =>
        {
            var m = FlexBuffers.GetRoot(buffer.ToArray()).AsMap();
            var d = new OpData
            {
                MaxDetections = m["max_detections"].AsInt32(),
                MaxClassesPerDetection = m["max_classes_per_detection"].AsInt32(),
                DetectionsPerClass = m["detections_per_class"].IsNull ? NumDetectionsPerClass : m["detections_per_class"].AsInt32(),
                UseRegularNms = !m["use_regular_nms"].IsNull && m["use_regular_nms"].AsBool(),
                NmsScoreThreshold = m["nms_score_threshold"].AsFloat(),
                IouThreshold = m["nms_iou_threshold"].AsFloat(),
                NumClasses = m["num_classes"].AsInt32(),
                ScaleY = m["y_scale"].AsFloat(),
                ScaleX = m["x_scale"].AsFloat(),
                ScaleH = m["h_scale"].AsFloat(),
                ScaleW = m["w_scale"].AsFloat(),
            };
            c.AddTensors(1, out d.DecodedBoxesIndex);
            c.AddTensors(1, out d.ScoresIndex);
            return d;
        },
        Prepare = Prepare,
        Invoke = Eval,
    };

    private static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode n)
    {
        var d = (OpData)n.UserData!;
        EnsureEq(NumInputs(n), 3);
        var boxes = GetInput(c, n, 0);
        var classes = GetInput(c, n, 1);
        var anchors = GetInput(c, n, 2);
        EnsureEq(NumDimensions(boxes), 3);
        EnsureEq(NumDimensions(classes), 3);
        EnsureEq(NumDimensions(anchors), 2);
        int numDetected = d.MaxDetections * d.MaxClassesPerDetection;
        EnsureEq(NumOutputs(n), 4);
        var outBoxes = GetOutput(c, n, 0);
        outBoxes.Type = TfLiteType.Float32;
        var s = c.ResizeTensor(outBoxes, [BatchSize, numDetected, NumCoordBox]);
        if (s != TfLiteStatus.Ok) return s;
        var outClasses = GetOutput(c, n, 1);
        outClasses.Type = TfLiteType.Float32;
        if ((s = c.ResizeTensor(outClasses, [BatchSize, numDetected])) != TfLiteStatus.Ok) return s;
        var outScores = GetOutput(c, n, 2);
        outScores.Type = TfLiteType.Float32;
        if ((s = c.ResizeTensor(outScores, [BatchSize, numDetected])) != TfLiteStatus.Ok) return s;
        var numDet = GetOutput(c, n, 3);
        numDet.Type = TfLiteType.Float32;
        if ((s = c.ResizeTensor(numDet, [1])) != TfLiteStatus.Ok) return s;
        n.Temporaries = [d.DecodedBoxesIndex, d.ScoresIndex];
        var decoded = c.GetTensor(d.DecodedBoxesIndex);
        decoded.Type = TfLiteType.Float32;
        decoded.AllocationType = TfLiteAllocationType.ArenaRw;
        if ((s = c.ResizeTensor(decoded, [boxes.Dims[1], NumCoordBox])) != TfLiteStatus.Ok) return s;
        var scores = c.GetTensor(d.ScoresIndex);
        scores.Type = TfLiteType.Float32;
        scores.AllocationType = TfLiteAllocationType.ArenaRw;
        return c.ResizeTensor(scores, [classes.Dims[1], classes.Dims[2]]);
    }

    private static TfLiteStatus Eval(TfLiteContext c, TfLiteNode n)
    {
        var d = (OpData)n.UserData!;
        DecodeCenterSizeBoxes(c, n, d);
        NonMaxSuppressionMultiClass(c, n, d);
        return TfLiteStatus.Ok;
    }

    private static void Dequantize4(byte* p, float zp, float scale, float* dst)
    {
        // Dequantizer(int zero_point, float scale): the float zero point is truncated to int.
        int z = (int)zp;
        for (int i = 0; i < 4; i++) dst[i] = ((float)p[i] - z) * scale;
    }

    private static void DecodeCenterSizeBoxes(TfLiteContext c, TfLiteNode n, OpData d)
    {
        var boxes = GetInput(c, n, 0);
        EnsureEq(boxes.Dims[0], BatchSize);
        int numBoxes = boxes.Dims[1];
        int enc = boxes.Dims[2];
        Ensure(enc >= NumCoordBox);
        var anchors = GetInput(c, n, 2);
        var decoded = (float*)c.GetTensor(d.DecodedBoxesIndex).Data;
        float* box = stackalloc float[4];
        float* anchor = stackalloc float[4];
        for (int idx = 0; idx < numBoxes; idx++)
        {
            switch (boxes.Type)
            {
                case TfLiteType.UInt8:
                    Dequantize4(boxes.Data + (long)enc * idx, boxes.Params.ZeroPoint, boxes.Params.Scale, box);
                    Dequantize4(anchors.Data + (long)NumCoordBox * idx, anchors.Params.ZeroPoint, anchors.Params.Scale, anchor);
                    break;
                case TfLiteType.Float32:
                    new ReadOnlySpan<float>((float*)boxes.Data + (long)idx * enc, 4).CopyTo(new Span<float>(box, 4));
                    EnsureTypesEq(anchors.Type, TfLiteType.Float32);
                    new ReadOnlySpan<float>((float*)anchors.Data + (long)idx * 4, 4).CopyTo(new Span<float>(anchor, 4));
                    break;
                default:
                    Fail($"DETECTION_POSTPROCESS: {boxes.Type.GetName()} box encodings are not supported.");
                    break;
            }
            // CenterSizeEncoding {y, x, h, w}; double-precision decoding as upstream.
            float ycenter = (float)((double)box[0] / d.ScaleY * anchor[2] + anchor[0]);
            float xcenter = (float)((double)box[1] / d.ScaleX * anchor[3] + anchor[1]);
            float halfH = (float)(0.5 * Math.Exp((double)box[2] / d.ScaleH) * anchor[2]);
            float halfW = (float)(0.5 * Math.Exp((double)box[3] / d.ScaleW) * anchor[3]);
            float* o = decoded + idx * 4;
            o[0] = ycenter - halfH;
            o[1] = xcenter - halfW;
            o[2] = ycenter + halfH;
            o[3] = xcenter + halfW;
        }
    }

    private static float Iou(float* boxes, int i, int j)
    {
        float* a = boxes + i * 4, b = boxes + j * 4;
        float areaI = (a[2] - a[0]) * (a[3] - a[1]);
        float areaJ = (b[2] - b[0]) * (b[3] - b[1]);
        if (areaI <= 0 || areaJ <= 0) return 0.0f;
        float iymin = Math.Max(a[0], b[0]), ixmin = Math.Max(a[1], b[1]);
        float iymax = Math.Min(a[2], b[2]), ixmax = Math.Min(a[3], b[3]);
        float inter = Math.Max(iymax - iymin, 0.0f) * Math.Max(ixmax - ixmin, 0.0f);
        return inter / (areaI + areaJ - inter);
    }

    /// <summary>NonMaxSuppressionSingleClassHelper: greedy NMS over scores above the threshold.</summary>
    private static void NmsSingleClass(float* decoded, int numBoxes, OpData d, ReadOnlySpan<float> scores, int maxDetections, List<int> selected)
    {
        Ensure(maxDetections >= 0);
        Ensure(d.IouThreshold > 0.0f && d.IouThreshold <= 1.0f);
        for (int i = 0; i < numBoxes; i++)
        {
            float* b = decoded + i * 4;
            EnsureMsg(!(b[0] > b[2] || b[1] > b[3]), "DETECTION_POSTPROCESS: invalid decoded boxes");
        }
        int count = scores.Length;
        var keepIdx = Grow(ref d.KeepIdx, count);
        var keepScores = Grow(ref d.KeepScores, count);
        int kept = 0;
        for (int i = 0; i < count; i++)
            if (scores[i] >= d.NmsScoreThreshold) { keepScores[kept] = scores[i]; keepIdx[kept++] = i; }
        // DecreasingArgSort: std::stable_sort of iota by descending score (index tie-break = stable).
        var sorted = Grow(ref d.Sorted, count);
        for (int i = 0; i < kept; i++) sorted[i] = i;
        sorted.AsSpan(0, kept).Sort(new DescendingScore(keepScores));
        int outputSize = Math.Min(kept, maxDetections);
        selected.Clear();
        int active = kept;
        var activeBox = Grow(ref d.Active, count);
        activeBox.AsSpan(0, kept).Fill(true);
        for (int i = 0; i < kept; i++)
        {
            if (active == 0 || selected.Count >= outputSize) break;
            if (!activeBox[i]) continue;
            selected.Add(keepIdx[sorted[i]]);
            activeBox[i] = false;
            active--;
            for (int j = i + 1; j < kept; j++)
            {
                if (!activeBox[j]) continue;
                if (Iou(decoded, keepIdx[sorted[i]], keepIdx[sorted[j]]) > d.IouThreshold)
                {
                    activeBox[j] = false;
                    active--;
                }
            }
        }
    }

    private static void NonMaxSuppressionMultiClass(TfLiteContext c, TfLiteNode n, OpData d)
    {
        var boxes = GetInput(c, n, 0);
        var classPred = GetInput(c, n, 1);
        int numBoxes = boxes.Dims[1];
        EnsureEq(classPred.Dims[0], BatchSize);
        EnsureEq(classPred.Dims[1], numBoxes);
        int withBg = classPred.Dims[2];
        Ensure(withBg - d.NumClasses <= 1);
        Ensure(withBg >= d.NumClasses);
        float* scores;
        switch (classPred.Type)
        {
            case TfLiteType.UInt8:
            {
                var tmp = c.GetTensor(d.ScoresIndex);
                scores = (float*)tmp.Data;
                int zp = classPred.Params.ZeroPoint;
                float scale = classPred.Params.Scale;
                long count = (long)numBoxes * withBg;
                for (long i = 0; i < count; i++) scores[i] = scale * (classPred.Data[i] - zp);
                break;
            }
            case TfLiteType.Float32:
                scores = (float*)classPred.Data;
                break;
            default:
                Fail($"DETECTION_POSTPROCESS: {classPred.Type.GetName()} class predictions are not supported.");
                return;
        }
        if (d.UseRegularNms) RegularNms(c, n, d, scores, numBoxes, withBg);
        else FastNms(c, n, d, scores, numBoxes, withBg);
    }

    /// <summary>NonMaxSuppressionMultiClassRegularHelper.</summary>
    /// <remarks>
    /// Port note: upstream splits the classes across threads and merges the per-thread top lists; the merge
    /// comparator is a total order on distinct boxes, so the result equals this single-threaded pass.
    /// </remarks>
    private static void RegularNms(TfLiteContext c, TfLiteNode n, OpData d, float* scores, int numBoxes, int withBg)
    {
        var decoded = (float*)c.GetTensor(d.DecodedBoxesIndex).Data;
        int numClasses = d.NumClasses;
        int perClass = Math.Min(d.DetectionsPerClass, d.MaxDetections);
        int maxDet = d.MaxDetections;
        int labelOffset = withBg - numClasses;
        Ensure(perClass > 0);
        int sortedSize = 0;
        var info = Grow(ref d.Info, perClass + maxDet);
        var classScores = Grow(ref d.ClassScores, numBoxes);
        var selected = d.Selected;
        var mergeTmp = Grow(ref d.MergeTmp, perClass + maxDet);
        for (int col = 0; col < numClasses; col++)
        {
            float* sb = scores + col + labelOffset;
            for (int row = 0; row < numBoxes; row++, sb += withBg) classScores[row] = *sb;
            NmsSingleClass(decoded, numBoxes, d, classScores.AsSpan(0, numBoxes), perClass, selected);
            if (selected.Count == 0) continue;
            for (int i = 0; i < selected.Count; i++)
            {
                info[sortedSize + i].Score = classScores[selected[i]];
                info[sortedSize + i].Index = selected[i] * withBg + col + labelOffset;
            }
            InplaceMerge(info, sortedSize, sortedSize + selected.Count, withBg, mergeTmp);
            sortedSize = Math.Min(sortedSize + selected.Count, maxDet);
        }
        var outBoxes = (float*)GetOutput(c, n, 0).Data;
        var outClasses = (float*)GetOutput(c, n, 1).Data;
        var outScores = (float*)GetOutput(c, n, 2).Data;
        for (int k = 0; k < maxDet; k++)
        {
            if (k < sortedSize)
            {
                int anchorIndex = info[k].Index / withBg;
                int classIndex = info[k].Index - anchorIndex * withBg - labelOffset;
                new ReadOnlySpan<float>(decoded + anchorIndex * 4, 4).CopyTo(new Span<float>(outBoxes + k * 4, 4));
                outClasses[k] = classIndex;
                outScores[k] = info[k].Score;
            }
            else
            {
                new Span<float>(outBoxes + k * 4, 4).Clear();
                outClasses[k] = 0.0f;
                outScores[k] = 0.0f;
            }
        }
        *(float*)GetOutput(c, n, 3).Data = sortedSize;
    }

    private static bool Before(in BoxInfo a, in BoxInfo b, int withBg)
    {
        if (a.Score != b.Score) return a.Score > b.Score;
        int ac = a.Index % withBg, bc = b.Index % withBg;
        if (ac != bc) return ac < bc;
        return a.Index < b.Index;
    }

    /// <summary>std::inplace_merge of [0, mid) and [mid, end) (stable; ties take the first run).</summary>
    private static void InplaceMerge(BoxInfo[] a, int mid, int end, int withBg, BoxInfo[] tmp)
    {
        int i = 0, j = mid, k = 0;
        while (i < mid && j < end) tmp[k++] = Before(a[j], a[i], withBg) ? a[j++] : a[i++];
        while (i < mid) tmp[k++] = a[i++];
        while (j < end) tmp[k++] = a[j++];
        Array.Copy(tmp, a, end);
    }

    /// <summary>NonMaxSuppressionMultiClassFastHelper.</summary>
    private static void FastNms(TfLiteContext c, TfLiteNode n, OpData d, float* scores, int numBoxes, int withBg)
    {
        var decoded = (float*)c.GetTensor(d.DecodedBoxesIndex).Data;
        int numClasses = d.NumClasses;
        int maxCat = d.MaxClassesPerDetection;
        int labelOffset = withBg - numClasses;
        Ensure(maxCat > 0);
        int perAnchor = Math.Min(maxCat, numClasses);
        var maxScores = Grow(ref d.MaxScores, numBoxes);
        var sortedClass = Grow(ref d.SortedClass, numBoxes * numClasses);
        for (int row = 0; row < numBoxes; row++)
        {
            float* bs = scores + row * withBg + labelOffset;
            var idx = new Span<int>(sortedClass, row * numClasses, numClasses);
            DecreasingPartialArgSort(bs, numClasses, perAnchor, idx);
            maxScores[row] = bs[idx[0]];
        }
        var selected = d.Selected;
        NmsSingleClass(decoded, numBoxes, d, maxScores.AsSpan(0, numBoxes), d.MaxDetections, selected);
        var outBoxes = (float*)GetOutput(c, n, 0).Data;
        var outClasses = (float*)GetOutput(c, n, 1).Data;
        var outScores = (float*)GetOutput(c, n, 2).Data;
        int outIndex = 0;
        foreach (int sel in selected)
        {
            float* bs = scores + sel * withBg + labelOffset;
            for (int col = 0; col < perAnchor; col++)
            {
                int off = maxCat * outIndex + col;
                new ReadOnlySpan<float>(decoded + sel * 4, 4).CopyTo(new Span<float>(outBoxes + off * 4, 4));
                int ci = sortedClass[sel * numClasses + col];
                outClasses[off] = ci;
                outScores[off] = bs[ci];
            }
            outIndex++;
        }
        *(float*)GetOutput(c, n, 3).Data = outIndex;
    }

    /// <summary>
    /// DecreasingPartialArgSort: ArgMaxVector (first maximum) for one element, otherwise std::partial_sort of
    /// iota by descending value. Port note: libstdc++'s __heap_select / __sort_heap, so ties order as upstream.
    /// </summary>
    private static void DecreasingPartialArgSort(float* values, int numValues, int numToSort, Span<int> indices)
    {
        if (numToSort == 1)
        {
            float best = values[0];
            int bi = 0;
            for (int i = 1; i < numValues; i++) if (values[i] > best) { best = values[i]; bi = i; }
            indices[0] = bi;
            return;
        }
        for (int i = 0; i < numValues; i++) indices[i] = i;
        // comp(i, j) = values[i] > values[j]
        int middle = numToSort;
        MakeHeap(indices, middle, values);
        for (int i = middle; i < numValues; i++)
            if (values[indices[i]] > values[indices[0]]) PopHeap(indices, middle, i, values);
        for (int m = middle; m > 1;)
        {
            m--;
            PopHeap(indices, m, m, values);
        }
    }

    private static void MakeHeap(Span<int> a, int len, float* v)
    {
        if (len < 2) return;
        for (int parent = (len - 2) / 2; ; parent--)
        {
            AdjustHeap(a, parent, len, a[parent], v);
            if (parent == 0) return;
        }
    }

    private static void PopHeap(Span<int> a, int last, int result, float* v)
    {
        int value = a[result];
        a[result] = a[0];
        AdjustHeap(a, 0, last, value, v);
    }

    private static void AdjustHeap(Span<int> a, int hole, int len, int value, float* v)
    {
        int top = hole, second = hole;
        while (second < (len - 1) / 2)
        {
            second = 2 * (second + 1);
            if (v[a[second]] > v[a[second - 1]]) second--;
            a[hole] = a[second];
            hole = second;
        }
        if ((len & 1) == 0 && second == (len - 2) / 2)
        {
            second = 2 * (second + 1);
            a[hole] = a[second - 1];
            hole = second - 1;
        }
        int parent = (hole - 1) / 2;
        while (hole > top && v[a[parent]] > v[value])
        {
            a[hole] = a[parent];
            hole = parent;
            parent = (hole - 1) / 2;
        }
        a[hole] = value;
    }
}
