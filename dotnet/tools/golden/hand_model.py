"""Builds small .tflite models directly with the schema object API, for ops the TF converter
does not emit (StableHLO-legalization builtins, RNN/SVDF/LSTM variants, ...).

    m = HandModel()
    x = m.input("x", [2, 3], np.float32)
    w = m.const("w", np.ones((3,), np.float32))
    y = m.tensor("y", [2, 3], np.float32)
    m.op("MUL", [x, w], [y], "MulOptions", fb.MulOptionsT())
    m.output(y)
    model_bytes = m.build()
"""
import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as fb

_TYPES = {
    np.float32: fb.TensorType.FLOAT32, np.float16: fb.TensorType.FLOAT16, np.int32: fb.TensorType.INT32,
    np.int64: fb.TensorType.INT64, np.int8: fb.TensorType.INT8, np.uint8: fb.TensorType.UINT8,
    np.int16: fb.TensorType.INT16, np.uint64: fb.TensorType.UINT64, np.uint32: fb.TensorType.UINT32, np.bool_: fb.TensorType.BOOL, np.float64: fb.TensorType.FLOAT64,
}


STRING = "string"


def string_buffer(strings):
    """TFLite string tensor layout: int32 count, int32 offsets[count + 1], bytes."""
    strings = [x if isinstance(x, bytes) else x.encode() for x in strings]
    n = len(strings)
    header = 4 * (n + 2)
    offsets, pos = [], header
    for x in strings:
        offsets.append(pos)
        pos += len(x)
    offsets.append(pos)
    return np.array([n] + offsets, np.int32).tobytes() + b"".join(strings)


class HandModel:
    def __init__(self):
        self.tensors, self.buffers, self.ops, self.codes = [], [fb.BufferT()], [], []
        self.inputs, self.outputs = [], []
        self.subs = []

    def sub(self):
        """A further subgraph (branch / body / decomposition) sharing buffers and opcodes.
        Returns (subgraph_index, builder)."""
        s = HandModel.__new__(HandModel)
        s.tensors, s.ops, s.inputs, s.outputs, s.subs = [], [], [], [], None
        s.buffers, s.codes = self.buffers, self.codes
        self.subs.append(s)
        return len(self.subs), s

    def _tensor(self, name, shape, dtype, data=None, quant=None, variable=False):
        t = fb.TensorT()
        t.name = name
        t.shape = list(shape)
        t.type = fb.TensorType.STRING if dtype is STRING else _TYPES[np.dtype(dtype).type]
        t.isVariable = variable
        if data is not None:
            b = fb.BufferT()
            b.data = string_buffer(list(np.ravel(data))) if dtype is STRING else np.ascontiguousarray(data, dtype=dtype).tobytes()
            self.buffers.append(b)
            t.buffer = len(self.buffers) - 1
        else:
            t.buffer = 0
        if quant is not None:
            q = fb.QuantizationParametersT()
            scale, zero_point = quant[:2]
            q.scale = list(np.atleast_1d(scale).astype(np.float32))
            q.zeroPoint = list(np.atleast_1d(zero_point).astype(np.int64))
            if len(quant) > 2:
                q.quantizedDimension = quant[2]
            t.quantization = q
        self.tensors.append(t)
        return len(self.tensors) - 1

    def input(self, name, shape, dtype, quant=None):
        i = self._tensor(name, shape, dtype, quant=quant)
        self.inputs.append(i)
        return i

    def const(self, name, value, dtype=None, quant=None):
        if dtype is STRING:
            arr = np.asarray(value, dtype=object)
            return self._tensor(name, arr.shape, STRING, data=arr)
        value = np.asarray(value, dtype=dtype)
        return self._tensor(name, value.shape, value.dtype, data=value, quant=quant)

    def packed_const(self, name, values, ttype, quant=None):
        """Constant of a sub-byte type ("INT4", "UINT4", "INT2"), packed low bits first. `quant` is
        (scale, zero_point[, dim]) or a ready QuantizationParametersT."""
        values = np.asarray(values)
        bits = 2 if ttype == "INT2" else 4
        per = 8 // bits
        flat = (values.astype(np.int64).ravel() & ((1 << bits) - 1)).astype(np.uint8)
        flat = np.concatenate([flat, np.zeros((-len(flat)) % per, np.uint8)])
        packed = np.zeros(len(flat) // per, np.uint8)
        for j in range(per):
            packed |= flat[j::per] << (bits * j)
        t = self._tensor(name, values.shape, np.uint8, data=packed,
                         quant=quant if isinstance(quant, tuple) else None)
        self.tensors[t].type = getattr(fb.TensorType, ttype)
        if quant is not None and not isinstance(quant, tuple):
            self.tensors[t].quantization = quant
        return t

    def sparse_const(self, name, dense, block=1, dtype=None, quant=None):
        """Constant 2-D weights stored in the CSR form the sparse FULLY_CONNECTED kernels read: rows dense,
        column blocks of `block` (1 = random sparse) CSR, keeping the blocks that hold a non-zero."""
        dense = np.asarray(dense, dtype=dtype)
        n, k = dense.shape
        assert k % block == 0
        blocks = dense.reshape(n, k // block, block)
        segments, indices, values = [0], [], []
        for r in range(n):
            for c in range(k // block):
                if np.any(blocks[r, c] != 0):
                    indices.append(c)
                    values.append(blocks[r, c])
            segments.append(len(indices))
        data = np.concatenate(values) if values else np.zeros(0, dense.dtype)
        t = self._tensor(name, dense.shape, dense.dtype, data=data.astype(dense.dtype), quant=quant)

        def vec(v):
            iv = fb.Int32VectorT()
            iv.values = list(v)
            return iv
        sp = fb.SparsityParametersT()
        d0 = fb.DimensionMetadataT()
        d0.format, d0.denseSize = fb.DimensionType.DENSE, n
        d1 = fb.DimensionMetadataT()
        d1.format, d1.denseSize = fb.DimensionType.SPARSE_CSR, k // block
        d1.arraySegmentsType, d1.arraySegments = fb.SparseIndexVector.Int32Vector, vec(segments)
        d1.arrayIndicesType, d1.arrayIndices = fb.SparseIndexVector.Int32Vector, vec(indices)
        sp.dimMetadata = [d0, d1]
        sp.traversalOrder = [0, 1]
        if block > 1:
            d2 = fb.DimensionMetadataT()
            d2.format, d2.denseSize = fb.DimensionType.DENSE, block
            sp.dimMetadata.append(d2)
            sp.traversalOrder = [0, 1, 2]
            sp.blockMap = [1]
        self.tensors[t].sparsity = sp
        return t

    @staticmethod
    def blockwise(scales, zero_points=-1, block_size=0, block_shape=None):
        """QuantizationParametersT with BlockwiseQuantization details (block_shape -> the N-D form)."""
        q = fb.QuantizationParametersT()
        q.detailsType = fb.QuantizationDetails.BlockwiseQuantization
        d = fb.BlockwiseQuantizationT()
        d.scales, d.zeroPoints, d.blockSize = scales, zero_points, block_size
        if block_shape is not None:
            d.blockShape = list(block_shape)
        q.details = d
        return q

    def tensor(self, name, shape, dtype, quant=None, variable=False, data=None):
        return self._tensor(name, shape, dtype, quant=quant, variable=variable, data=data)

    def output(self, *idx):
        self.outputs.extend(idx)

    def custom_op(self, custom_code, inputs, outputs, options=None):
        """Custom operator; `options` is a dict written as a FlexBuffers map (custom_options)."""
        from flatbuffers import flexbuffers
        key = ("CUSTOM", custom_code)
        if key not in self.codes:
            self.codes.append(key)
        o = fb.OperatorT()
        o.opcodeIndex = self.codes.index(key)
        o.inputs, o.outputs = list(inputs), list(outputs)
        if isinstance(options, (bytes, bytearray)):
            # Raw custom options (e.g. a C struct such as TfLitePoolParams, as some upstream custom ops expect).
            o.customOptions = list(options)
            o.customOptionsFormat = fb.CustomOptionsFormat.FLEXBUFFERS
        elif options is not None:
            o.customOptions = list(flexbuffers.Dumps(options))
            o.customOptionsFormat = fb.CustomOptionsFormat.FLEXBUFFERS
        self.ops.append(o)

    def op(self, name, inputs, outputs, options_type=None, options=None, options2_type=None, options2=None,
           intermediates=None):
        code = getattr(fb.BuiltinOperator, name)
        if code not in self.codes:
            self.codes.append(code)
        o = fb.OperatorT()
        o.opcodeIndex = self.codes.index(code)
        o.inputs = list(inputs)
        o.outputs = list(outputs)
        if options_type is not None:
            o.builtinOptionsType = getattr(fb.BuiltinOptions, options_type)
            o.builtinOptions = options
        if options2_type is not None:
            o.builtinOptions2Type = getattr(fb.BuiltinOptions2, options2_type)
            o.builtinOptions2 = options2
        if intermediates:
            o.intermediates = list(intermediates)
        self.ops.append(o)

    def _subgraph(self, name):
        sg = fb.SubGraphT()
        sg.tensors, sg.inputs, sg.outputs, sg.operators = self.tensors, self.inputs, self.outputs, self.ops
        sg.name = name
        return sg

    def build(self):
        sg = self._subgraph("main")
        m = fb.ModelT()
        m.version = 3
        m.description = "hand-built golden model"
        codes = []
        for c in self.codes:
            oc = fb.OperatorCodeT()
            if isinstance(c, tuple):
                oc.builtinCode = oc.deprecatedBuiltinCode = fb.BuiltinOperator.CUSTOM
                oc.customCode = c[1]
            else:
                oc.builtinCode = c
                oc.deprecatedBuiltinCode = min(c, 127)
            oc.version = 1
            codes.append(oc)
        m.operatorCodes, m.subgraphs, m.buffers = codes, [sg] + [x._subgraph(f"sub{i + 1}") for i, x in enumerate(self.subs)], self.buffers
        b = flatbuffers.Builder(1024)
        b.Finish(m.Pack(b), file_identifier=b"TFL3")
        return bytes(b.Output())
