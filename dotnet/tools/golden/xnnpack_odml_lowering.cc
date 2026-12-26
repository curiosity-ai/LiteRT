// The XNNPACK delegate's own lowering of the odml composites (tflite/delegates/xnnpack/xnnpack_delegate.cc:
// VisitRmsNormCompositeNode, VisitSwigluCompositeNode, VisitScaledDotAttentionCompositeNode / VisitDotAttentionNode),
// compiled from the delegate source for xnnpack_f32_tier_golden.c ("odml" cases). The functions are extracted
// verbatim into odml_visit.inc (not committed):
//   awk '/static TfLiteStatus (VisitRmsNormCompositeNode|VisitSwigluCompositeNode|VisitScaledDotAttentionCompositeNode|VisitDotAttentionNode)\(/{p=1}
//        p{print} p&&/^  }$/{p=0}' tflite/delegates/xnnpack/xnnpack_delegate.cc > odml_visit.inc
// and the delegate's check helpers are stubbed (the generator only lowers composites the delegate takes). Build (F:
// a flatbuffers checkout, for flexbuffers.h and src/util.cpp; R: this repository's root):
//   g++ -O2 -std=c++17 -ffp-contract=off -I$X/include -I$B/pthreadpool-source/include -I$R -I$F/include -c
//     xnnpack_odml_lowering.cc
//   g++ -O2 -std=c++17 -I$F/include -c $F/src/util.cpp
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>
#include <xnnpack.h>
#include "tflite/core/c/common.h"
#include "tflite/delegates/xnnpack/flexbuffers_util.h"
using tflite::xnnpack::FloatPointer;
enum BuiltinOperator { BuiltinOperator_STABLEHLO_COMPOSITE = 0 };
struct Delegate {};
const float kConstantClampData = 0.f;
#define TFLITE_DCHECK(x) do {} while (0)
#undef TF_LITE_MAYBE_KERNEL_LOG
#define TF_LITE_MAYBE_KERNEL_LOG(...) do {} while (0)
#undef TF_LITE_KERNEL_LOG
#define TF_LITE_KERNEL_LOG(...) do {} while (0)
static TfLiteStatus CheckNumInputsAndOutputs(TfLiteContext*, TfLiteNode*, int, int, int, BuiltinOperator, int) { return kTfLiteOk; }
static TfLiteStatus CheckTensorFloatType(TfLiteContext*, const TfLiteTensor&, int, int) { return kTfLiteOk; }
static TfLiteStatus CheckTensorFloat32Type(TfLiteContext*, const TfLiteTensor&, int, int) { return kTfLiteOk; }
static TfLiteStatus CheckTensorShape(TfLiteContext*, const TfLiteTensor&, int, int, int, BuiltinOperator, int) { return kTfLiteOk; }
static bool HaveSameShapes(const TfLiteTensor*, const TfLiteTensor*) { return true; }
static int NumDimensions(const TfLiteTensor* t) { return t->dims->size; }
static int SizeOfDimension(const TfLiteTensor* t, int d) { return t->dims->data[d]; }
struct Visit {
#include "odml_visit.inc"
};

// Defines the node's tensors (inputs, then the output) as external values 0, 1, ... in that order and lowers the
// composite into sg. kind: 0 odml.rms_norm, 1 odml.swiglu, 2 odml.scaled_dot_product_attention (composite or custom
// op: the same visit). types: TfLiteType (1 float32, 10 float16); dims: the ranks' dimensions back to back.
extern "C" int odml_lower(xnn_subgraph_t sg, int kind, int ni, const int* types, const int* ranks, const int* dims,
                          const uint8_t* attrs, size_t attrs_size) {
  const int nt = ni + 1;
  std::vector<TfLiteTensor> t(nt);
  std::vector<std::vector<int>> da(nt);
  const int* dp = dims;
  for (int i = 0; i < nt; i++) {
    memset(&t[i], 0, sizeof(TfLiteTensor));
    da[i].assign(1 + 8, 0);
    da[i][0] = ranks[i];
    for (int r = 0; r < ranks[i]; r++) da[i][1 + r] = dp[r];
    dp += ranks[i];
    t[i].dims = reinterpret_cast<TfLiteIntArray*>(da[i].data());
    t[i].type = static_cast<TfLiteType>(types[i]);
  }
  std::vector<int> ins(1 + ni), outs = {1, ni};
  ins[0] = ni;
  for (int i = 0; i < ni; i++) ins[1 + i] = i;
  TfLiteNode node;
  memset(&node, 0, sizeof node);
  node.inputs = reinterpret_cast<TfLiteIntArray*>(ins.data());
  node.outputs = reinterpret_cast<TfLiteIntArray*>(outs.data());
  std::unordered_map<int, uint32_t> io;
  for (int i = 0; i < nt; i++) {
    std::vector<size_t> d(da[i].begin() + 1, da[i].begin() + 1 + ranks[i]);
    uint32_t id;
    if (xnn_define_tensor_value(sg, types[i] == kTfLiteFloat16 ? xnn_datatype_fp16 : xnn_datatype_fp32, d.size(), d.data(),
                                nullptr, (uint32_t)i, i < ni ? XNN_VALUE_FLAG_EXTERNAL_INPUT : XNN_VALUE_FLAG_EXTERNAL_OUTPUT,
                                &id) != xnn_status_success)
      return -1;
    io[i] = id;
  }
  TfLiteStatus st;
  if (kind == 0) st = Visit::VisitRmsNormCompositeNode(sg, nullptr, 0, &node, t.data(), nt, attrs, attrs_size, io, false);
  else if (kind == 1) st = Visit::VisitSwigluCompositeNode(sg, nullptr, 0, &node, t.data(), nt, attrs, attrs_size, io, false);
  else { Delegate dl; st = Visit::VisitScaledDotAttentionCompositeNode(sg, dl, nullptr, 0, &node, t.data(), attrs, attrs_size, io); }
  return st == kTfLiteOk ? 0 : -2;
}
