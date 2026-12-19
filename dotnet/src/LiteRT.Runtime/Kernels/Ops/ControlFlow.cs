// Ports of tflite/kernels/{control_flow_common.{h,cc},if.cc,while.cc,call_once.cc,
// var_handle.cc,read_variable.cc,assign_variable.cc}.
using LiteRT.Runtime.Resource;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

/// <summary>Port of control_flow_common.h.</summary>
internal static unsafe class ControlFlowCommon
{
    private const int Optional = TfLiteConstants.OptionalTensor;

    public static bool IsResourceOrVariant(TfLiteTensor t) => t.Type is TfLiteType.Resource or TfLiteType.Variant;

    public static void CopyTensorsShapeAndType(TfLiteContext c, Subgraph src, IReadOnlyList<int> srcIdx,
        Subgraph dst, IReadOnlyList<int> dstIdx, bool resizeSubgraphInputs)
    {
        EnsureEq(srcIdx.Count, dstIdx.Count);
        for (int i = 0; i < srcIdx.Count; i++)
        {
            if (dstIdx[i] == Optional) continue;
            var s = src.Tensor(srcIdx[i]);
            var d = dst.Tensor(dstIdx[i]);
            if (resizeSubgraphInputs) dst.ResizeInputTensor(dstIdx[i], s.Dims);
            else EnsureOk(c.ResizeTensorLike(d, s.Dims));
            d.Type = s.Type;
        }
    }

    public static void CopyTensorsData(Subgraph src, IReadOnlyList<int> srcIdx, Subgraph dst, IReadOnlyList<int> dstIdx)
    {
        EnsureEq(srcIdx.Count, dstIdx.Count);
        for (int i = 0; i < srcIdx.Count; i++)
        {
            if (dstIdx[i] == Optional) continue;
            var s = src.Tensor(srcIdx[i]);
            var d = dst.Tensor(dstIdx[i]);
            if (IsDynamicTensor(d)) d.Realloc(s.Bytes);
            EnsureOk(TfLiteTensor.Copy(s, d));
        }
    }

    public static void DeepCopyTensorsShapeTypeData(TfLiteContext c, Subgraph src, IReadOnlyList<int> srcIdx,
        Subgraph dst, IReadOnlyList<int> dstIdx, bool bodyHasDynamicOutputTensors)
    {
        if (bodyHasDynamicOutputTensors)
        {
            bool resizeSubgraphInputs = !ReferenceEquals(dst, c.Subgraph);
            CopyTensorsShapeAndType(c, src, srcIdx, dst, dstIdx, resizeSubgraphInputs);
            if (resizeSubgraphInputs) EnsureOk(dst.AllocateTensors());
        }
        CopyTensorsData(src, srcIdx, dst, dstIdx);
    }

    public static void DeepOrShallowCopyTensorsShapeTypeData(Subgraph src, IReadOnlyList<int> srcIdx,
        Subgraph dst, IReadOnlyList<int> dstIdx)
    {
        for (int i = 0; i < srcIdx.Count; i++)
        {
            if (dstIdx[i] == Optional || srcIdx[i] == Optional) continue;
            var s = src.Tensor(srcIdx[i]);
            var d = dst.Tensor(dstIdx[i]);
            dst.ResizeInputTensor(dstIdx[i], s.Dims);
            d.Type = s.Type;
            if (!IsResourceOrVariant(s))
            {
                d.Bytes = 0; // don't allocate memory with AllocateTensors()
                d.BorrowData(null);
            }
        }
        EnsureOk(dst.AllocateTensors());
        for (int i = 0; i < srcIdx.Count; i++)
        {
            if (dstIdx[i] == Optional || srcIdx[i] == Optional) continue;
            var s = src.Tensor(srcIdx[i]);
            var d = dst.Tensor(dstIdx[i]);
            if (IsResourceOrVariant(s))
            {
                d.Realloc(s.Bytes);
                EnsureOk(TfLiteTensor.Copy(s, d));
            }
            else
            {
                // Shallow copy: only safe because dst was set to kTfLiteCustom by the caller.
                EnsureEq((int)d.AllocationType, (int)TfLiteAllocationType.Custom);
                d.Bytes = s.Bytes;
                d.BorrowData(s.Data);
            }
        }
    }

    public static int OutputIsInput(int outputIdx, IReadOnlyList<int> subgraphInputs)
    {
        for (int i = 0; i < subgraphInputs.Count; i++) if (subgraphInputs[i] == outputIdx) return i;
        return -1;
    }

    public static void EnsureOk(TfLiteStatus s)
    {
        if (s != TfLiteStatus.Ok) throw new TfLiteException("Subgraph operation failed", s);
    }
}

// ------------------------------------------------------------------- IF
public static unsafe class IfKernel
{
    private sealed class OpData
    {
        public int Then, Else;
        public bool SubgraphHasDynamicOutputTensors;
        public int[]? NodeInputs; // node inputs minus the condition, cached so Eval does not slice per invoke

        public int[] Inputs(TfLiteNode n)
        {
            if (NodeInputs == null || NodeInputs.Length != n.Inputs.Length - 1 || !n.Inputs.AsSpan(1).SequenceEqual(NodeInputs))
                NodeInputs = n.Inputs[1..];
            return NodeInputs;
        }
    }

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) =>
        {
            var p = (TfLiteIfParams)n.BuiltinData!;
            return new OpData { Then = p.ThenSubgraphIndex, Else = p.ElseSubgraphIndex };
        },
        Prepare = Prepare,
        Invoke = Eval,
    };

    private static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode n)
    {
        var d = (OpData)n.UserData!;
        Ensure(n.Inputs.Length > 0);
        var cond = GetInput(c, n, 0);
        EnsureTypesEq(cond.Type, TfLiteType.Bool);
        EnsureEq(cond.NumElements, 1L);
        int numInputs = n.Inputs.Length - 1, numOutputs = n.Outputs.Length;
        var self = c.Subgraph;
        var subgraphs = self.Subgraphs;
        Ensure(d.Then < subgraphs.Count && d.Else < subgraphs.Count);
        var thenSg = subgraphs[d.Then]; var elseSg = subgraphs[d.Else];
        foreach (var sg in new[] { thenSg, elseSg })
        {
            EnsureEq(numInputs, sg.Inputs.Count);
            EnsureEq(numOutputs, sg.Outputs.Count);
        }
        thenSg.RemoveUnusedInputs();
        elseSg.RemoveUnusedInputs();
        var nodeInputs = n.Inputs[1..];
        foreach (var sg in new[] { thenSg, elseSg })
            ControlFlowCommon.CopyTensorsShapeAndType(c, self, nodeInputs, sg, sg.Inputs, true);
        foreach (var sg in new[] { thenSg, elseSg })
        {
            for (int i = 0; i < numInputs; i++)
            {
                int idx = sg.Inputs[i];
                if (idx == TfLiteConstants.OptionalTensor) continue;
                var t = sg.Tensor(idx);
                if (!ControlFlowCommon.IsResourceOrVariant(t)) t.AllocationType = TfLiteAllocationType.Custom;
            }
            ControlFlowCommon.EnsureOk(sg.AllocateTensors());
            d.SubgraphHasDynamicOutputTensors |= sg.HasDynamicTensors;
        }
        if (!d.SubgraphHasDynamicOutputTensors)
        {
            for (int i = 0; i < numOutputs; i++)
                if (!thenSg.Tensor(thenSg.Outputs[i]).Dims.AsSpan().SequenceEqual(elseSg.Tensor(elseSg.Outputs[i]).Dims))
                {
                    d.SubgraphHasDynamicOutputTensors = true;
                    break;
                }
        }
        for (int i = 0; i < numOutputs; i++)
        {
            if (n.Outputs[i] == TfLiteConstants.OptionalTensor) continue;
            var output = GetOutput(c, n, i);
            if (d.SubgraphHasDynamicOutputTensors) SetTensorToDynamic(output);
            else ControlFlowCommon.EnsureOk(c.ResizeTensorLike(output, thenSg.Tensor(thenSg.Outputs[i]).Dims));
        }
        return TfLiteStatus.Ok;
    }

    private static TfLiteStatus Eval(TfLiteContext c, TfLiteNode n)
    {
        var d = (OpData)n.UserData!;
        var self = c.Subgraph;
        var active = self.Subgraphs[GetInput(c, n, 0).Data[0] != 0 ? d.Then : d.Else];
        if (d.SubgraphHasDynamicOutputTensors) EvalDynamic(c, n, active);
        else EvalStatic(c, n, active);
        if (!self.PreserveAllTensors) ControlFlowCommon.EnsureOk(active.ReleaseMemory());
        return TfLiteStatus.Ok;
    }

    private static void EvalDynamic(TfLiteContext c, TfLiteNode n, Subgraph active)
    {
        var self = c.Subgraph;
        ControlFlowCommon.EnsureOk(active.AllocateTensors());
        var nodeInputs = ((OpData)n.UserData!).Inputs(n);
        ControlFlowCommon.DeepOrShallowCopyTensorsShapeTypeData(self, nodeInputs, active, active.Inputs);
        ControlFlowCommon.EnsureOk(active.Invoke());
        ControlFlowCommon.DeepCopyTensorsShapeTypeData(c, active, active.Outputs, self, n.Outputs, true);
        for (int i = 0; i < n.Outputs.Length; i++)
        {
            int pos = ControlFlowCommon.OutputIsInput(active.Outputs[i], active.Inputs);
            if (pos != -1) TfLiteTensor.Copy(self.Tensor(n.Inputs[pos + 1]), self.Tensor(n.Outputs[i]));
        }
    }

    private static void EvalStatic(TfLiteContext c, TfLiteNode n, Subgraph active)
    {
        var self = c.Subgraph;
        int numOutputs = n.Outputs.Length;
        for (int i = 0; i < numOutputs; i++)
        {
            int oi = active.Outputs[i];
            if (oi == TfLiteConstants.OptionalTensor) continue;
            var so = active.Tensor(oi);
            if (!ControlFlowCommon.IsResourceOrVariant(so) && !IsConstantTensor(so)) so.AllocationType = TfLiteAllocationType.Custom;
        }
        var nodeInputs = ((OpData)n.UserData!).Inputs(n);
        ControlFlowCommon.DeepOrShallowCopyTensorsShapeTypeData(self, nodeInputs, active, active.Inputs);
        ControlFlowCommon.CopyTensorsShapeAndType(c, active, active.Outputs, self, n.Outputs, false);
        for (int i = 0; i < numOutputs; i++)
        {
            var thisOutput = self.Tensor(n.Outputs[i]);
            if (active.Outputs[i] == TfLiteConstants.OptionalTensor)
            {
                var thisInput = self.Tensor(n.Inputs[i + 1]);
                thisOutput.ResizeMaybeCopy(thisInput.Bytes);
                TfLiteTensor.Copy(thisInput, thisOutput);
                continue;
            }
            var so = active.Tensor(active.Outputs[i]);
            int pos = ControlFlowCommon.OutputIsInput(active.Outputs[i], active.Inputs);
            if (pos != -1)
            {
                var thisInput = self.Tensor(n.Inputs[pos + 1]);
                thisOutput.ResizeMaybeCopy(thisInput.Bytes);
                TfLiteTensor.Copy(thisInput, thisOutput);
            }
            else if (IsConstantTensor(so)) TfLiteTensor.Copy(so, thisOutput);
            else so.BorrowData(thisOutput.Data);
        }
        ControlFlowCommon.EnsureOk(active.Invoke());
    }
}

// ------------------------------------------------------------------- WHILE
public static unsafe class WhileKernel
{
    private sealed class OpData
    {
        public int Cond, Body;
        public bool CondHasDynamicOutputTensors, BodyHasDynamicOutputTensors, SubgraphsPrepared;
    }

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) =>
        {
            var p = (TfLiteWhileParams)n.BuiltinData!;
            return new OpData { Cond = p.CondSubgraphIndex, Body = p.BodySubgraphIndex };
        },
        // Port note: ShouldOptimizeMemoryForLargeTensors (lazy WHILE preparation) is not ported.
        Prepare = PrepareImpl,
        Invoke = Eval,
    };

    private static void CheckCondOutput(TfLiteTensor t)
    {
        EnsureTypesEq(t.Type, TfLiteType.Bool);
        if (t.Dims.Length == 0) return;
        EnsureEq(t.Dims.Length, 1);
        EnsureEq(t.Dims[0], 1);
    }

    private static TfLiteStatus PrepareImpl(TfLiteContext c, TfLiteNode n)
    {
        var d = (OpData)n.UserData!;
        int numInputs = n.Inputs.Length;
        EnsureEq(n.Outputs.Length, numInputs);
        var self = c.Subgraph;
        var subgraphs = self.Subgraphs;
        Ensure(d.Cond < subgraphs.Count && d.Body < subgraphs.Count && d.Cond != d.Body);
        var cond = subgraphs[d.Cond]; var body = subgraphs[d.Body];
        EnsureEq(cond.Inputs.Count, numInputs);
        EnsureEq(cond.Outputs.Count, 1);
        EnsureEq(body.Inputs.Count, numInputs);
        EnsureEq(body.Outputs.Count, numInputs);

        cond.RemoveUnusedInputs();
        ControlFlowCommon.CopyTensorsShapeAndType(c, self, n.Inputs, cond, cond.Inputs, true);
        ControlFlowCommon.EnsureOk(cond.AllocateTensors());
        var condOutput = cond.Tensor(cond.Outputs[0]);
        if (IsDynamicTensor(condOutput)) d.CondHasDynamicOutputTensors = true;
        else CheckCondOutput(condOutput);

        ControlFlowCommon.CopyTensorsShapeAndType(c, self, n.Inputs, body, body.Inputs, true);

        // Detect when a WHILE input is read only (passed through the body unchanged, output unused).
        var inputCount = self.GetInputTensorsCount();
        for (int i = 0; i < numInputs; i++)
        {
            if (body.Inputs[i] != body.Outputs[i]) continue;
            int outIdx = n.Outputs[i];
            if (outIdx == TfLiteConstants.OptionalTensor) continue;
            if (inputCount[outIdx] != 0) continue;
            var bodyInput = body.Tensor(body.Inputs[i]);
            if (bodyInput.Type == TfLiteType.String || ControlFlowCommon.IsResourceOrVariant(bodyInput)) continue;
            self.Tensor(outIdx).FreeData();
            n.Outputs[i] = TfLiteConstants.OptionalTensor;
            bodyInput.AllocationType = TfLiteAllocationType.Custom;
        }
        for (int i = 0; i < numInputs; i++)
        {
            var bi = body.Tensor(body.Inputs[i]);
            if (!ControlFlowCommon.IsResourceOrVariant(bi)) bi.AllocationType = TfLiteAllocationType.Custom;
        }

        ControlFlowCommon.EnsureOk(body.AllocateTensors());
        if (body.HasDynamicTensors) d.BodyHasDynamicOutputTensors = true;
        else
        {
            for (int i = 0; i < numInputs; i++)
            {
                var bi = body.Tensor(body.Inputs[i]);
                var bo = body.Tensor(body.Outputs[i]);
                EnsureTypesEq(bi.Type, bo.Type);
                Ensure(!IsDynamicTensor(bo));
                if (!bi.Dims.AsSpan().SequenceEqual(bo.Dims))
                {
                    // A scalar vs. a [1] tensor is not considered a shape change.
                    int total = (bi.Dims.Length > 0 ? bi.Dims[0] : 0) + (bo.Dims.Length > 0 ? bo.Dims[0] : 0);
                    if (total == 1) continue;
                    d.BodyHasDynamicOutputTensors = true;
                    break;
                }
            }
        }
        for (int i = 0; i < numInputs; i++)
        {
            if (n.Outputs[i] == TfLiteConstants.OptionalTensor) continue;
            var output = GetOutput(c, n, i);
            if (d.BodyHasDynamicOutputTensors) SetTensorToDynamic(output);
            else ControlFlowCommon.EnsureOk(c.ResizeTensorLike(output, body.Tensor(body.Outputs[i]).Dims));
        }
        d.SubgraphsPrepared = true;
        return TfLiteStatus.Ok;
    }

    private static bool EvalCond(Subgraph cond, bool dynamicOutput)
    {
        ControlFlowCommon.EnsureOk(cond.Invoke());
        var t = cond.Tensor(cond.Outputs[0]);
        if (dynamicOutput) CheckCondOutput(t);
        return t.Data[0] != 0;
    }

    private static void SetupUnconsumedOutputs(TfLiteNode n, Subgraph self, Subgraph body)
    {
        for (int i = 0; i < n.Inputs.Length; i++)
            if (n.Outputs[i] == TfLiteConstants.OptionalTensor)
                body.Tensor(body.Inputs[i]).BorrowData(self.Tensor(n.Inputs[i]).Data);
    }

    private static void EvalDynamic(TfLiteContext c, TfLiteNode n, OpData d, Subgraph cond, Subgraph body)
    {
        var self = c.Subgraph;
        // (1) node inputs -> cond inputs, (2) node inputs -> node outputs.
        ControlFlowCommon.DeepCopyTensorsShapeTypeData(c, self, n.Inputs, cond, cond.Inputs, d.BodyHasDynamicOutputTensors);
        ControlFlowCommon.DeepCopyTensorsShapeTypeData(c, self, n.Inputs, self, n.Outputs, d.BodyHasDynamicOutputTensors);
        SetupUnconsumedOutputs(n, self, body);
        while (EvalCond(cond, d.CondHasDynamicOutputTensors))
        {
            // (4) node outputs -> body inputs, (5) invoke body, (6) body outputs -> cond inputs,
            // (7) body outputs -> node outputs.
            ControlFlowCommon.DeepOrShallowCopyTensorsShapeTypeData(self, n.Outputs, body, body.Inputs);
            ControlFlowCommon.EnsureOk(body.Invoke());
            ControlFlowCommon.DeepCopyTensorsShapeTypeData(c, body, body.Outputs, cond, cond.Inputs, d.BodyHasDynamicOutputTensors);
            ControlFlowCommon.DeepCopyTensorsShapeTypeData(c, body, body.Outputs, self, n.Outputs, d.BodyHasDynamicOutputTensors);
        }
    }

    private static void EvalStatic(TfLiteContext c, TfLiteNode n, Subgraph cond, Subgraph body, OpData d)
    {
        var self = c.Subgraph;
        ControlFlowCommon.CopyTensorsData(self, n.Inputs, cond, cond.Inputs);
        ControlFlowCommon.CopyTensorsData(self, n.Inputs, self, n.Outputs);
        for (int i = 0; i < n.Inputs.Length; i++)
        {
            if (n.Outputs[i] == TfLiteConstants.OptionalTensor) continue;
            body.Tensor(body.Inputs[i]).BorrowData(self.Tensor(n.Outputs[i]).Data);
        }
        SetupUnconsumedOutputs(n, self, body);
        while (EvalCond(cond, d.CondHasDynamicOutputTensors))
        {
            ControlFlowCommon.EnsureOk(body.Invoke());
            ControlFlowCommon.CopyTensorsData(body, body.Outputs, cond, cond.Inputs);
            ControlFlowCommon.CopyTensorsData(body, body.Outputs, self, n.Outputs);
        }
    }

    private static TfLiteStatus Eval(TfLiteContext c, TfLiteNode n)
    {
        var d = (OpData)n.UserData!;
        var self = c.Subgraph;
        var cond = self.Subgraphs[d.Cond]; var body = self.Subgraphs[d.Body];
        if (!d.SubgraphsPrepared)
        {
            var s = PrepareImpl(c, n);
            if (s != TfLiteStatus.Ok) return s;
        }
        else
        {
            ControlFlowCommon.EnsureOk(cond.AllocateTensors());
            ControlFlowCommon.EnsureOk(body.AllocateTensors());
        }
        if (d.BodyHasDynamicOutputTensors) EvalDynamic(c, n, d, cond, body);
        else EvalStatic(c, n, cond, body, d);
        if (!self.PreserveAllTensors)
        {
            ControlFlowCommon.EnsureOk(cond.ReleaseMemory());
            ControlFlowCommon.EnsureOk(body.ReleaseMemory());
        }
        return TfLiteStatus.Ok;
    }
}

// ------------------------------------------------------------------- CALL_ONCE
public static class CallOnceKernel
{
    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            int init = ((TfLiteCallOnceParams)n.BuiltinData!).InitSubgraphIndex;
            var self = c.Subgraph;
            Ensure(init != self.SubgraphIndex);
            if (self.Resources.InitializedSubgraphs.Contains(init)) return TfLiteStatus.Ok;
            EnsureEq(n.Inputs.Length, 0);
            EnsureEq(n.Outputs.Length, 0);
            Ensure(init < self.Subgraphs.Count);
            var sg = self.Subgraphs[init];
            EnsureEq(sg.Inputs.Count, 0);
            EnsureEq(sg.Outputs.Count, 0);
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            int init = ((TfLiteCallOnceParams)n.BuiltinData!).InitSubgraphIndex;
            var self = c.Subgraph;
            if (self.Resources.InitializedSubgraphs.Contains(init)) return TfLiteStatus.Ok;
            var sg = self.Subgraphs[init];
            ControlFlowCommon.EnsureOk(sg.AllocateTensors());
            ControlFlowCommon.EnsureOk(sg.Invoke());
            ControlFlowCommon.EnsureOk(sg.ReleaseNonPersistentMemory());
            self.Resources.InitializedSubgraphs.Add(init);
            return TfLiteStatus.Ok;
        },
    };
}

// ------------------------------------------------------------------- VAR_HANDLE / READ_VARIABLE / ASSIGN_VARIABLE
public static unsafe class ResourceVariableKernels
{
    private sealed class VarParams { public int ResourceId; }

    public static TfLiteRegistration RegisterVarHandle() => new()
    {
        Init = (c, n, b) =>
        {
            var p = (TfLiteVarHandleParams)n.BuiltinData!;
            var ids = c.Subgraph.Resources.ResourceIds;
            var key = (p.Container ?? "", p.SharedName ?? "");
            if (!ids.TryGetValue(key, out int id)) ids[key] = id = ids.Count;
            return new VarParams { ResourceId = id };
        },
        Prepare = (c, n) =>
        {
            var output = GetOutput(c, n, 0);
            output.AllocationType = TfLiteAllocationType.ArenaRwPersistent;
            output.Bytes = sizeof(int);
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            *(int*)GetOutput(c, n, 0).Data = ((VarParams)n.UserData!).ResourceId;
            return TfLiteStatus.Ok;
        },
    };

    private static void CheckResourceInput(TfLiteTensor t)
    {
        Ensure(t.Type is TfLiteType.Resource or TfLiteType.Int32);
        EnsureEq(t.NumElements, 1L);
    }

    public static TfLiteRegistration RegisterReadVariable() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(n.Inputs.Length, 1);
            EnsureEq(n.Outputs.Length, 1);
            CheckResourceInput(GetInput(c, n, 0));
            var output = GetOutput(c, n, 0);
            // There is no way to tell a scalar from an unranked tensor, so both become dynamic.
            if (output.Dims.Length == 0) SetTensorToDynamic(output);
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            int id = *(int*)GetInput(c, n, 0).Data;
            var variable = c.Subgraph.Resources.GetVariable(id);
            EnsureMsg(variable != null, "Resource variable not found");
            var vt = variable!.Tensor;
            var output = GetOutput(c, n, 0);
            EnsureTypesEq(vt.Type, output.Type);
            if (IsDynamicTensor(output)) ControlFlowCommon.EnsureOk(c.ResizeTensorLike(output, vt.Dims));
            Buffer.MemoryCopy(vt.Data, output.Data, output.Bytes, output.Bytes);
            return TfLiteStatus.Ok;
        },
    };

    public static TfLiteRegistration RegisterAssignVariable() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(n.Inputs.Length, 2);
            EnsureEq(n.Outputs.Length, 0);
            CheckResourceInput(GetInput(c, n, 0));
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            int id = *(int*)GetInput(c, n, 0).Data;
            c.Subgraph.Resources.GetOrCreateVariable(id).AssignFrom(GetInput(c, n, 1));
            return TfLiteStatus.Ok;
        },
    };
}
