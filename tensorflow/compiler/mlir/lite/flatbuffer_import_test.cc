/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensorflow/compiler/mlir/lite/flatbuffer_import.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/Attributes.h"  // from @llvm-project
#include "mlir/IR/Builders.h"  // from @llvm-project
#include "mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/IR/BuiltinOps.h"  // from @llvm-project
#include "mlir/IR/Diagnostics.h"  // from @llvm-project
#include "mlir/IR/Location.h"  // from @llvm-project
#include "mlir/IR/MLIRContext.h"  // from @llvm-project
#include "mlir/IR/OwningOpRef.h"  // from @llvm-project
#include "mlir/Support/LLVM.h"  // from @llvm-project
#include "stablehlo/dialect/StablehloOps.h"  // from @stablehlo
#include "stablehlo/dialect/VhloOps.h"  // from @stablehlo
#include "tensorflow/compiler/mlir/lite/experimental/remat/metadata_util.h"
#include "tensorflow/compiler/mlir/lite/flatbuffer_operator.h"
#include "tensorflow/compiler/mlir/lite/ir/tfl_ops.h"
#include "tensorflow/compiler/mlir/lite/schema/mutable/debug_metadata_generated.h"
#include "tensorflow/compiler/mlir/lite/schema/mutable/schema_generated.h"
#include "tensorflow/compiler/mlir/lite/schema/schema_generated.h"
#include "tensorflow/compiler/mlir/lite/utils/control_edges.h"

namespace tflite {
namespace {

std::string SerializeModel(const ModelT& model) {
  flatbuffers::FlatBufferBuilder fbb;
  auto root = Model::Pack(fbb, &model);
  FinishModelBuffer(fbb, root);
  return std::string(reinterpret_cast<const char*>(fbb.GetBufferPointer()),
                     fbb.GetSize());
}

std::unique_ptr<TensorT> MakeFloatTensor(const std::string& name,
                                         std::vector<int32_t> shape,
                                         uint32_t buffer_idx = 0) {
  auto tensor = std::make_unique<TensorT>();
  tensor->name = name;
  tensor->shape = std::move(shape);
  tensor->type = TensorType_FLOAT32;
  tensor->buffer = buffer_idx;
  return tensor;
}

std::unique_ptr<OperatorCodeT> MakeBuiltinOpCode(BuiltinOperator code) {
  auto op_code = std::make_unique<OperatorCodeT>();
  op_code->builtin_code = code;
  op_code->deprecated_builtin_code = static_cast<int8_t>(
      code < BuiltinOperator_PLACEHOLDER_FOR_GREATER_OP_CODES
          ? code
          : BuiltinOperator_PLACEHOLDER_FOR_GREATER_OP_CODES);
  return op_code;
}

std::unique_ptr<OperatorCodeT> MakeCustomOpCode(const std::string& name) {
  auto op_code = MakeBuiltinOpCode(BuiltinOperator_CUSTOM);
  op_code->custom_code = name;
  return op_code;
}

ModelT MakeBaseModel() {
  ModelT model;
  model.version = 3;
  // Buffer 0 is the empty sentinel buffer.
  model.buffers.push_back(std::make_unique<BufferT>());
  auto subgraph = std::make_unique<SubGraphT>();
  subgraph->name = "main";
  model.subgraphs.push_back(std::move(subgraph));
  return model;
}

mlir::OwningOpRef<mlir::ModuleOp> ImportModel(
    const ModelT& model, mlir::MLIRContext& context,
    bool disable_vhlo_to_stablehlo = true,
    const std::string& trailing_bytes = "") {
  std::string serialized = SerializeModel(model);
  serialized.append(trailing_bytes);
  // Suppress expected diagnostic output during negative tests.
  mlir::ScopedDiagnosticHandler diag_handler(
      &context, [](mlir::Diagnostic&) { return mlir::success(); });
  return FlatBufferToMlir(
      serialized, &context, mlir::UnknownLoc::get(&context),
      /*use_external_constant=*/false, /*ordered_input_arrays=*/{},
      /*ordered_output_arrays=*/{},
      /*experimental_prune_unreachable_nodes_unconditionally=*/false,
      disable_vhlo_to_stablehlo);
}

TEST(FlatBufferImportTest, ImportsValidModelWithInlineAndExternalBuffers) {
  ModelT model = MakeBaseModel();
  // Buffer 1: 4 bytes of float32 (1.0f) inline.
  auto inline_buf = std::make_unique<BufferT>();
  float one = 1.0f;
  inline_buf->data.resize(sizeof(float));
  std::memcpy(inline_buf->data.data(), &one, sizeof(float));
  model.buffers.push_back(std::move(inline_buf));

  model.operator_codes.push_back(MakeCustomOpCode("my_custom"));
  auto& sg = *model.subgraphs[0];
  sg.tensors.push_back(MakeFloatTensor("const_in", {1}, /*buffer_idx=*/1));
  sg.tensors.push_back(MakeFloatTensor("out", {1}, /*buffer_idx=*/0));
  auto op = std::make_unique<OperatorT>();
  op->opcode_index = 0;
  op->inputs = {0};
  op->outputs = {1};
  sg.operators.push_back(std::move(op));
  sg.outputs = {1};

  mlir::MLIRContext context;
  auto module = ImportModel(model, context);
  EXPECT_NE(module.get(), nullptr);
}

TEST(FlatBufferImportTest, ImportsValidExternalBufferOffsetInBounds) {
  // First serialize once to determine the FlatBuffer byte length, then place
  // a valid 4-byte float payload appended right after the FlatBuffer.
  ModelT model = MakeBaseModel();
  auto ext_buf = std::make_unique<BufferT>();
  ext_buf->offset = 1024;
  ext_buf->size = sizeof(float);
  model.buffers.push_back(std::move(ext_buf));

  model.operator_codes.push_back(MakeCustomOpCode("my_custom"));
  auto& sg = *model.subgraphs[0];
  sg.tensors.push_back(MakeFloatTensor("const_in", {1}, /*buffer_idx=*/1));
  sg.tensors.push_back(MakeFloatTensor("out", {1}, /*buffer_idx=*/0));
  auto op = std::make_unique<OperatorT>();
  op->opcode_index = 0;
  op->inputs = {0};
  op->outputs = {1};
  sg.operators.push_back(std::move(op));
  sg.outputs = {1};

  const std::string base = SerializeModel(model);
  model.buffers[1]->offset = base.size();
  model.buffers[1]->size = sizeof(float);
  std::string payload(sizeof(float), '\0');
  float val = 2.0f;
  std::memcpy(payload.data(), &val, sizeof(float));

  mlir::MLIRContext context;
  auto module =
      ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true, payload);
  EXPECT_NE(module.get(), nullptr);
}

TEST(FlatBufferImportTest, RejectsOutOfRangeAndNegativeOpOutputIndices) {
  for (int32_t bad_output : {20, -1, -5}) {
    ModelT model = MakeBaseModel();
    model.operator_codes.push_back(MakeBuiltinOpCode(BuiltinOperator_ADD));
    auto op = std::make_unique<OperatorT>();
    op->opcode_index = 0;
    op->outputs = {bad_output};
    model.subgraphs[0]->operators.push_back(std::move(op));

    mlir::MLIRContext context;
    EXPECT_EQ(ImportModel(model, context).get(), nullptr)
        << "bad_output=" << bad_output;
  }
}

TEST(FlatBufferImportTest, RejectsOutOfRangeAndNegativeSubgraphIOIndices) {
  for (int32_t bad_idx : {5, -2}) {
    {
      ModelT model = MakeBaseModel();
      model.subgraphs[0]->inputs = {bad_idx};
      mlir::MLIRContext context;
      EXPECT_EQ(ImportModel(model, context).get(), nullptr)
          << "input bad_idx=" << bad_idx;
    }
    {
      ModelT model = MakeBaseModel();
      model.subgraphs[0]->outputs = {bad_idx};
      mlir::MLIRContext context;
      EXPECT_EQ(ImportModel(model, context).get(), nullptr)
          << "output bad_idx=" << bad_idx;
    }
  }
}

TEST(FlatBufferImportTest, RejectsOutOfRangeAndNegativeOpInputIndices) {
  for (int32_t bad_input : {5, -2}) {
    ModelT model = MakeBaseModel();
    model.operator_codes.push_back(MakeCustomOpCode("custom_op"));
    auto& sg = *model.subgraphs[0];
    sg.tensors.push_back(MakeFloatTensor("out", {1}));
    auto op = std::make_unique<OperatorT>();
    op->opcode_index = 0;
    op->inputs = {bad_input};
    op->outputs = {0};
    sg.operators.push_back(std::move(op));

    mlir::MLIRContext context;
    EXPECT_EQ(ImportModel(model, context).get(), nullptr)
        << "bad_input=" << bad_input;
  }
}

TEST(FlatBufferImportTest, RejectsOutOfRangeIntermediateAndOpcodeIndices) {
  {
    ModelT model = MakeBaseModel();
    model.operator_codes.push_back(MakeCustomOpCode("custom_op"));
    auto op = std::make_unique<OperatorT>();
    op->opcode_index = 0;
    op->intermediates = {3};
    model.subgraphs[0]->operators.push_back(std::move(op));

    mlir::MLIRContext context;
    EXPECT_EQ(ImportModel(model, context).get(), nullptr);
  }
  {
    ModelT model = MakeBaseModel();
    model.operator_codes.push_back(MakeCustomOpCode("custom_op"));
    auto op = std::make_unique<OperatorT>();
    op->opcode_index = 99;
    model.subgraphs[0]->operators.push_back(std::move(op));

    mlir::MLIRContext context;
    EXPECT_EQ(ImportModel(model, context).get(), nullptr);
  }
}

TEST(FlatBufferImportTest, RejectsOutOfRangeTensorBufferIndices) {
  // Op input constant tensor with invalid buffer index.
  {
    ModelT model = MakeBaseModel();
    model.operator_codes.push_back(MakeCustomOpCode("custom_op"));
    auto& sg = *model.subgraphs[0];
    sg.tensors.push_back(MakeFloatTensor("c", {1}, /*buffer_idx=*/99));
    auto op = std::make_unique<OperatorT>();
    op->opcode_index = 0;
    op->inputs = {0};
    sg.operators.push_back(std::move(op));

    mlir::MLIRContext context;
    EXPECT_EQ(ImportModel(model, context).get(), nullptr);
  }
  // Subgraph output constant tensor with invalid buffer index.
  {
    ModelT model = MakeBaseModel();
    auto& sg = *model.subgraphs[0];
    sg.tensors.push_back(MakeFloatTensor("c", {1}, /*buffer_idx=*/99));
    sg.outputs = {0};

    mlir::MLIRContext context;
    EXPECT_EQ(ImportModel(model, context).get(), nullptr);
  }
}

TEST(FlatBufferImportTest, RejectsOutOfBoundsAndOverflowingExternalBuffers) {
  const std::vector<std::pair<uint64_t, uint64_t>> bad_ranges = {
      {0x10000, 4},
      {16, std::numeric_limits<uint64_t>::max() - 8},
      {uint64_t{1} << 63, 4},
      {std::numeric_limits<uint64_t>::max(), 4},
  };
  for (const auto& [offset, size] : bad_ranges) {
    // Op input constant tensor external buffer.
    {
      ModelT model = MakeBaseModel();
      auto buf = std::make_unique<BufferT>();
      buf->offset = offset;
      buf->size = size;
      model.buffers.push_back(std::move(buf));
      model.operator_codes.push_back(MakeCustomOpCode("custom_op"));
      auto& sg = *model.subgraphs[0];
      sg.tensors.push_back(MakeFloatTensor("c", {1}, /*buffer_idx=*/1));
      auto op = std::make_unique<OperatorT>();
      op->opcode_index = 0;
      op->inputs = {0};
      sg.operators.push_back(std::move(op));

      mlir::MLIRContext context;
      EXPECT_EQ(ImportModel(model, context).get(), nullptr)
          << "input const offset=" << offset << " size=" << size;
    }
    // Subgraph output constant tensor external buffer.
    {
      ModelT model = MakeBaseModel();
      auto buf = std::make_unique<BufferT>();
      buf->offset = offset;
      buf->size = size;
      model.buffers.push_back(std::move(buf));
      auto& sg = *model.subgraphs[0];
      sg.tensors.push_back(MakeFloatTensor("c", {1}, /*buffer_idx=*/1));
      sg.outputs = {0};

      mlir::MLIRContext context;
      EXPECT_EQ(ImportModel(model, context).get(), nullptr)
          << "output const offset=" << offset << " size=" << size;
    }
    // Custom op large_custom_options_offset/size.
    {
      ModelT model = MakeBaseModel();
      model.operator_codes.push_back(MakeCustomOpCode("custom_op"));
      auto op = std::make_unique<OperatorT>();
      op->opcode_index = 0;
      op->large_custom_options_offset = offset;
      op->large_custom_options_size = size;
      model.subgraphs[0]->operators.push_back(std::move(op));

      mlir::MLIRContext context;
      EXPECT_EQ(ImportModel(model, context).get(), nullptr)
          << "large_custom_options offset=" << offset << " size=" << size;
    }
  }
}

TEST(FlatBufferImportTest, RejectsOutOfRangeMetadataBufferIndex) {
  ModelT model = MakeBaseModel();
  auto meta = std::make_unique<MetadataT>();
  meta->name = "custom_meta";
  meta->buffer = 99;
  model.metadata.push_back(std::move(meta));

  mlir::MLIRContext context;
  EXPECT_EQ(ImportModel(model, context).get(), nullptr);
}

TEST(FlatBufferImportTest, RejectsOutOfRangeExternalBufferGroupIndex) {
  ModelT model = MakeBaseModel();
  auto ext = std::make_unique<ExternalBufferT>();
  ext->id = 1;
  ext->group = 42;
  model.external_buffers.push_back(std::move(ext));

  auto& sg = *model.subgraphs[0];
  auto t = MakeFloatTensor("ext_const", {1});
  t->external_buffer = 1;
  sg.tensors.push_back(std::move(t));
  sg.outputs = {0};

  mlir::MLIRContext context;
  EXPECT_EQ(ImportModel(model, context).get(), nullptr);
}

TEST(FlatBufferImportTest, RejectsInvalidDebugMetadataFlatBuffer) {
  // Truncated / malformed debug_metadata buffer bytes.
  {
    ModelT model = MakeBaseModel();
    auto buf = std::make_unique<BufferT>();
    buf->data = {0xff, 0xff, 0xff, 0xff, 0x01};
    model.buffers.push_back(std::move(buf));
    auto meta = std::make_unique<MetadataT>();
    meta->name = "debug_metadata";
    meta->buffer = 1;
    model.metadata.push_back(std::move(meta));

    mlir::MLIRContext context;
    EXPECT_EQ(ImportModel(model, context).get(), nullptr);
  }
  // Schema-valid debug_metadata FlatBuffer with out-of-range attribute index.
  {
    debug_metadata::DebugMetadataT dm;
    auto conv = std::make_unique<debug_metadata::ConversionDebugMetadataT>();
    auto sg_dm = std::make_unique<debug_metadata::SubgraphDebugMetadataT>();
    auto op_dm = std::make_unique<debug_metadata::OperatorDebugMetadataT>();
    op_dm->attribute_metadata_indexes = {99};
    sg_dm->operators_debug_metadata.push_back(std::move(op_dm));
    conv->subgraphs_debug_metadata.push_back(std::move(sg_dm));
    debug_metadata::DebugMetadataTypeUnion entry;
    entry.Set(*conv);
    dm.debug_metadata.push_back(std::move(entry));

    flatbuffers::FlatBufferBuilder fbb;
    auto root = debug_metadata::DebugMetadata::Pack(fbb, &dm);
    debug_metadata::FinishDebugMetadataBuffer(fbb, root);

    ModelT model = MakeBaseModel();
    auto buf = std::make_unique<BufferT>();
    buf->data.assign(fbb.GetBufferPointer(),
                     fbb.GetBufferPointer() + fbb.GetSize());
    model.buffers.push_back(std::move(buf));
    auto meta = std::make_unique<MetadataT>();
    meta->name = "debug_metadata";
    meta->buffer = 1;
    model.metadata.push_back(std::move(meta));

    mlir::MLIRContext context;
    EXPECT_EQ(ImportModel(model, context).get(), nullptr);
  }
}

TEST(FlatBufferImportTest, RejectsMismatchedModelControlDependenciesCount) {
  ModelT model = MakeBaseModel();
  // Model has 1 subgraph, but metadata encodes 0 subgraphs.
  ModelControlDependencies empty_deps;
  std::string serialized_deps = SerializeModelControlDependencies(empty_deps);
  auto buf = std::make_unique<BufferT>();
  buf->data.assign(serialized_deps.begin(), serialized_deps.end());
  model.buffers.push_back(std::move(buf));

  auto meta = std::make_unique<MetadataT>();
  meta->name = "model_control_dependencies";
  meta->buffer = 1;
  model.metadata.push_back(std::move(meta));

  mlir::MLIRContext context;
  EXPECT_EQ(ImportModel(model, context).get(), nullptr);
}

TEST(FlatBufferImportTest, RejectsInvalidStringTensorBuffers) {
  auto make_string_model = [](std::vector<uint8_t> raw_bytes) {
    ModelT model = MakeBaseModel();
    auto buf = std::make_unique<BufferT>();
    buf->data = std::move(raw_bytes);
    model.buffers.push_back(std::move(buf));
    auto tensor = std::make_unique<TensorT>();
    tensor->name = "str_const";
    tensor->shape = {1};
    tensor->type = TensorType_STRING;
    tensor->buffer = 1;
    model.subgraphs[0]->tensors.push_back(std::move(tensor));
    model.subgraphs[0]->outputs = {0};
    return model;
  };

  // Truncated header (< 4 bytes).
  {
    mlir::MLIRContext context;
    EXPECT_EQ(ImportModel(make_string_model({0x01, 0x00}), context).get(),
              nullptr);
  }
  // Out-of-bounds string count (1000 strings claimed in 8-byte buffer).
  {
    std::vector<uint8_t> bytes(8, 0);
    int32_t count = 1000;
    std::memcpy(bytes.data(), &count, sizeof(count));
    mlir::MLIRContext context;
    EXPECT_EQ(ImportModel(make_string_model(std::move(bytes)), context).get(),
              nullptr);
  }
  // Out-of-bounds offset in string table.
  {
    std::vector<uint8_t> bytes(12, 0);
    int32_t vals[3] = {1, 12, 99999};
    std::memcpy(bytes.data(), vals, sizeof(vals));
    mlir::MLIRContext context;
    EXPECT_EQ(ImportModel(make_string_model(std::move(bytes)), context).get(),
              nullptr);
  }
}

TEST(FlatBufferImportTest, RejectsMissingOptionsAndInvalidCompositeSubgraph) {
  // 1-operand RESHAPE without ReshapeOptions.
  {
    ModelT model = MakeBaseModel();
    model.operator_codes.push_back(MakeBuiltinOpCode(BuiltinOperator_RESHAPE));
    auto& sg = *model.subgraphs[0];
    sg.tensors.push_back(MakeFloatTensor("in", {2, 2}));
    sg.tensors.push_back(MakeFloatTensor("out", {4}));
    sg.inputs = {0};
    sg.outputs = {1};
    auto op = std::make_unique<OperatorT>();
    op->opcode_index = 0;
    op->inputs = {0};
    op->outputs = {1};
    sg.operators.push_back(std::move(op));

    mlir::MLIRContext context;
    EXPECT_EQ(ImportModel(model, context).get(), nullptr);
  }
  // STABLEHLO_COMPOSITE without StableHLOCompositeOptions.
  {
    ModelT model = MakeBaseModel();
    model.operator_codes.push_back(
        MakeBuiltinOpCode(BuiltinOperator_STABLEHLO_COMPOSITE));
    auto op = std::make_unique<OperatorT>();
    op->opcode_index = 0;
    model.subgraphs[0]->operators.push_back(std::move(op));

    mlir::MLIRContext context;
    EXPECT_EQ(ImportModel(model, context).get(), nullptr);
  }
  // STABLEHLO_COMPOSITE with out-of-range and negative decomposition index.
  for (int32_t bad_idx : {5, -2}) {
    ModelT model = MakeBaseModel();
    model.operator_codes.push_back(
        MakeBuiltinOpCode(BuiltinOperator_STABLEHLO_COMPOSITE));
    auto op = std::make_unique<OperatorT>();
    op->opcode_index = 0;
    StableHLOCompositeOptionsT comp_opts;
    comp_opts.name = "comp";
    comp_opts.decomposition_subgraph_index = bad_idx;
    op->builtin_options_2.Set(std::move(comp_opts));
    model.subgraphs[0]->operators.push_back(std::move(op));

    mlir::MLIRContext context;
    EXPECT_EQ(ImportModel(model, context).get(), nullptr)
        << "bad_idx=" << bad_idx;
  }
}

TEST(FlatBufferImportTest, RejectsInvalidLstmIntermediatesWithoutAborting) {
  ModelT model = MakeBaseModel();
  model.operator_codes.push_back(MakeBuiltinOpCode(BuiltinOperator_LSTM));
  auto& sg = *model.subgraphs[0];
  sg.tensors.push_back(MakeFloatTensor("inter0", {1}));
  auto op = std::make_unique<OperatorT>();
  op->opcode_index = 0;
  op->intermediates = {0};  // LSTM expects 0 or 5 intermediates.
  sg.operators.push_back(std::move(op));

  mlir::MLIRContext context;
  EXPECT_EQ(ImportModel(model, context).get(), nullptr);
}

TEST(FlatBufferImportTest, HandlesInvalidSignatureDefTensorIndicesSafely) {
  ModelT model = MakeBaseModel();
  auto& sg = *model.subgraphs[0];
  sg.tensors.push_back(MakeFloatTensor("in", {1}));
  sg.inputs = {0};
  sg.outputs = {0};

  auto sig = std::make_unique<SignatureDefT>();
  sig->signature_key = "serving_default";
  sig->subgraph_index = 0;
  auto sig_in = std::make_unique<TensorMapT>();
  sig_in->name = "x";
  sig_in->tensor_index = 99;  // Out of bounds.
  sig->inputs.push_back(std::move(sig_in));
  model.signature_defs.push_back(std::move(sig));

  mlir::MLIRContext context;
  // SetSignature warns and returns early without out-of-bounds read.
  EXPECT_NE(ImportModel(model, context).get(), nullptr);
}

TEST(FlatBufferImportTest, HandlesSharedVhloCalleeSubgraphWithoutDoubleErase) {
  ModelT model = MakeBaseModel();
  auto callee = std::make_unique<SubGraphT>();
  callee->name = "shared_body";
  callee->tensors.push_back(MakeFloatTensor("a", {1}));
  callee->inputs = {0};
  callee->outputs = {0};
  model.subgraphs.push_back(std::move(callee));

  model.operator_codes.push_back(
      MakeBuiltinOpCode(BuiltinOperator_STABLEHLO_REDUCE));
  auto& sg = *model.subgraphs[0];
  sg.tensors.push_back(MakeFloatTensor("in", {1}));
  sg.tensors.push_back(MakeFloatTensor("out1", {1}));
  sg.tensors.push_back(MakeFloatTensor("out2", {1}));
  sg.inputs = {0};
  sg.outputs = {1, 2};

  for (int out_idx : {1, 2}) {
    auto op = std::make_unique<OperatorT>();
    op->opcode_index = 0;
    op->inputs = {0};
    op->outputs = {out_idx};
    StablehloReduceOptionsT opts;
    opts.body_subgraph_index = 1;
    op->builtin_options_2.Set(std::move(opts));
    sg.operators.push_back(std::move(op));
  }

  mlir::MLIRContext context;
  EXPECT_NE(ImportModel(model, context).get(), nullptr);
}

TEST(FlatBufferOperatorReadersTest, RejectsInvalidFlexBuffersInOptions) {
  mlir::MLIRContext context;
  context.loadDialect<mlir::TFL::TensorFlowLiteDialect,
                      mlir::stablehlo::StablehloDialect,
                      mlir::vhlo::VhloDialect>();
  mlir::Builder builder(&context);

  // Malformed FlexBuffer with out-of-bounds relative offset.
  const std::vector<uint8_t> bad_flexbuf = {0x08, 0x24, 0x01};

  // 1. FullyConnectedOptions.quant_spec with invalid FlexBuffer.
  {
    BuiltinOptionsUnion opts_union;
    FullyConnectedOptionsT fc_opts;
    fc_opts.quant_spec = bad_flexbuf;
    opts_union.Set(std::move(fc_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptionsToAttributes(opts_union, builder, attrs);
    for (const auto& attr : attrs) {
      EXPECT_NE(attr.getName().getValue(), "tfl.quant_spec");
    }
  }

  // 2. FullyConnectedOptions.quant_spec with unsupported value type (Vector).
  {
    flexbuffers::Builder fbb;
    fbb.Map([&]() { fbb.Vector("bad_key", [&]() { fbb.Int(1); }); });
    fbb.Finish();

    BuiltinOptionsUnion opts_union;
    FullyConnectedOptionsT fc_opts;
    fc_opts.quant_spec = fbb.GetBuffer();
    opts_union.Set(std::move(fc_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptionsToAttributes(opts_union, builder, attrs);
    for (const auto& attr : attrs) {
      EXPECT_NE(attr.getName().getValue(), "tfl.quant_spec");
    }
  }

  // 3. StablehloCustomCallOptions.custom_attributes with invalid FlexBuffer
  // and out-of-range api_version.
  {
    BuiltinOptions2Union opts_union;
    StablehloCustomCallOptionsT cc_opts;
    cc_opts.call_target_name = "target";
    cc_opts.api_version = 9999;
    cc_opts.custom_attributes = bad_flexbuf;
    opts_union.Set(std::move(cc_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    EXPECT_FALSE(attrs.empty());
  }

  // 4. StableHLOCompositeOptions.composite_attributes with invalid FlexBuffer.
  {
    BuiltinOptions2Union opts_union;
    StableHLOCompositeOptionsT comp_opts;
    comp_opts.name = "comp";
    comp_opts.composite_attributes = bad_flexbuf;
    opts_union.Set(std::move(comp_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    EXPECT_FALSE(attrs.empty());
  }

  // 5. StableHLOCompositeOptions with malformed _TENSOR_V1_ shape/data
  // mismatch and unsupported attribute value.
  {
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      fbb.Map("_TENSOR_V1_bad", [&]() {
        fbb.Vector("TENSOR_SHAPE", [&]() { fbb.Int(10); });
        fbb.Int("TENSOR_TYPE", TensorType_INT32);
        fbb.Vector("TENSOR_DATA", [&]() {
          fbb.Int(1);
          fbb.Int(2);
        });
      });
      fbb.Null("null_entry");
    });
    fbb.Finish();

    BuiltinOptions2Union opts_union;
    StableHLOCompositeOptionsT comp_opts;
    comp_opts.name = "comp";
    comp_opts.composite_attributes = fbb.GetBuffer();
    opts_union.Set(std::move(comp_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    EXPECT_FALSE(attrs.empty());
  }
}

TEST(FlatBufferOperatorReadersTest, HandlesMismatchedVectorSizesAndBadEnums) {
  mlir::MLIRContext context;
  context.loadDialect<mlir::TFL::TensorFlowLiteDialect,
                      mlir::stablehlo::StablehloDialect,
                      mlir::vhlo::VhloDialect>();
  mlir::Builder builder(&context);

  // StablehloSliceOptions with mismatched vector lengths.
  {
    BuiltinOptions2Union opts_union;
    StablehloSliceOptionsT opts;
    opts.start_indices = {0, 1};
    opts.limit_indices = {1};
    opts.strides = {1, 1, 1};
    opts_union.Set(std::move(opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    EXPECT_EQ(attrs.size(), 3);
  }

  // StablehloPadOptions with mismatched vector lengths.
  {
    BuiltinOptions2Union opts_union;
    StablehloPadOptionsT opts;
    opts.edge_padding_low = {1, 2};
    opts.edge_padding_high = {1};
    opts.interior_padding = {};
    opts_union.Set(std::move(opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    EXPECT_EQ(attrs.size(), 3);
  }

  // StablehloConvolutionOptions with odd padding size and invalid precision.
  {
    BuiltinOptions2Union opts_union;
    StablehloConvolutionOptionsT opts;
    opts.padding = {1, 2, 3};
    opts.precision_config = {static_cast<StablehloPrecisionConfig>(99)};
    opts_union.Set(std::move(opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    EXPECT_FALSE(attrs.empty());
  }

  // StablehloCompareOptions with invalid enum values.
  {
    BuiltinOptions2Union opts_union;
    StablehloCompareOptionsT opts;
    opts.comparison_direction = static_cast<StablehloComparisonDirection>(99);
    opts.compare_type = static_cast<StablehloComparisonType>(99);
    opts_union.Set(std::move(opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    EXPECT_TRUE(attrs.empty());
  }
}

TEST(FlatBufferOperatorReadersTest, DecodesValidFlexBuffersInOptions) {
  mlir::MLIRContext context;
  context.loadDialect<mlir::TFL::TensorFlowLiteDialect,
                      mlir::stablehlo::StablehloDialect,
                      mlir::vhlo::VhloDialect>();
  mlir::Builder builder(&context);

  // Valid FullyConnectedOptions.quant_spec map.
  {
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      fbb.String("spec", "int4_drq");
      fbb.Bool("flag", true);
      fbb.Int("bits", 4);
      fbb.Float("scale", 1.5f);
    });
    fbb.Finish();

    BuiltinOptionsUnion opts_union;
    FullyConnectedOptionsT fc_opts;
    fc_opts.quant_spec = fbb.GetBuffer();
    opts_union.Set(std::move(fc_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptionsToAttributes(opts_union, builder, attrs);
    bool found_quant_spec = false;
    for (const auto& attr : attrs) {
      if (attr.getName().getValue() == "tfl.quant_spec") {
        auto dict = mlir::dyn_cast<mlir::DictionaryAttr>(attr.getValue());
        ASSERT_NE(dict, nullptr);
        EXPECT_EQ(dict.size(), 4);
        found_quant_spec = true;
      }
    }
    EXPECT_TRUE(found_quant_spec);
  }

  // Valid StableHLOCompositeOptions with _TENSOR_V1_ map and scalar attrs.
  {
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      fbb.Int("k", 7);
      fbb.Map("_TENSOR_V1_weights", [&]() {
        fbb.Vector("TENSOR_SHAPE", [&]() { fbb.Int(2); });
        fbb.Int("TENSOR_TYPE", TensorType_INT32);
        fbb.Vector("TENSOR_DATA", [&]() {
          fbb.Int(10);
          fbb.Int(20);
        });
      });
    });
    fbb.Finish();

    BuiltinOptions2Union opts_union;
    StableHLOCompositeOptionsT comp_opts;
    comp_opts.name = "comp";
    comp_opts.composite_attributes = fbb.GetBuffer();
    opts_union.Set(std::move(comp_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    bool found_composite_attrs = false;
    for (const auto& attr : attrs) {
      if (attr.getName().getValue() == "composite_attributes") {
        auto dict =
            mlir::dyn_cast<mlir::vhlo::DictionaryV1Attr>(attr.getValue());
        ASSERT_NE(dict, nullptr);
        EXPECT_EQ(dict.getValue().size(), 2);
        bool found_weights_tensor = false;
        for (const auto& [k, v] : dict.getValue()) {
          auto k_str = mlir::dyn_cast<mlir::vhlo::StringV1Attr>(k);
          if (k_str && k_str.getValue() == "weights") {
            EXPECT_TRUE(mlir::isa<mlir::vhlo::TensorV1Attr>(v));
            found_weights_tensor = true;
          }
        }
        EXPECT_TRUE(found_weights_tensor);
        found_composite_attrs = true;
      }
    }
    EXPECT_TRUE(found_composite_attrs);
  }
}

TEST(FlatBufferImportTest, RejectsVhloCaseWithInsufficientOperands) {
  ModelT model = MakeBaseModel();
  auto branch = std::make_unique<SubGraphT>();
  branch->name = "branch0";
  branch->tensors.push_back(MakeFloatTensor("a", {1}));
  branch->tensors.push_back(MakeFloatTensor("b", {1}));
  branch->inputs = {0, 1};
  branch->outputs = {0};
  model.subgraphs.push_back(std::move(branch));

  model.operator_codes.push_back(
      MakeBuiltinOpCode(BuiltinOperator_STABLEHLO_CASE));
  auto& sg = *model.subgraphs[0];
  sg.tensors.push_back(MakeFloatTensor("idx", {1}));
  sg.tensors.push_back(MakeFloatTensor("out", {1}));
  sg.inputs = {0};
  sg.outputs = {1};
  auto op = std::make_unique<OperatorT>();
  op->opcode_index = 0;
  // Only 1 operand, while branch expects 2 extra arguments.
  op->inputs = {0};
  op->outputs = {1};
  StablehloCaseOptionsT opts;
  opts.branch_subgraph_indices = {1};
  op->builtin_options_2.Set(std::move(opts));
  sg.operators.push_back(std::move(op));

  mlir::MLIRContext context;
  EXPECT_EQ(ImportModel(model, context).get(), nullptr);
}

TEST(FlatBufferImportTest, ValidatesControlEdgeOperatorIndices) {
  auto make_two_op_model = [](const ControlEdges& edges) {
    ModelT model = MakeBaseModel();
    model.operator_codes.push_back(MakeCustomOpCode("custom_op"));
    auto& sg = *model.subgraphs[0];
    sg.tensors.push_back(MakeFloatTensor("in", {1}));
    sg.tensors.push_back(MakeFloatTensor("mid", {1}));
    sg.tensors.push_back(MakeFloatTensor("out", {1}));
    sg.inputs = {0};
    sg.outputs = {2};
    auto op0 = std::make_unique<OperatorT>();
    op0->opcode_index = 0;
    op0->inputs = {0};
    op0->outputs = {1};
    sg.operators.push_back(std::move(op0));
    auto op1 = std::make_unique<OperatorT>();
    op1->opcode_index = 0;
    op1->inputs = {1};
    op1->outputs = {2};
    sg.operators.push_back(std::move(op1));

    ModelControlDependencies deps = {edges};
    std::string serialized_deps = SerializeModelControlDependencies(deps);
    auto buf = std::make_unique<BufferT>();
    buf->data.assign(serialized_deps.begin(), serialized_deps.end());
    model.buffers.push_back(std::move(buf));

    auto meta = std::make_unique<MetadataT>();
    meta->name = "model_control_dependencies";
    meta->buffer = 1;
    model.metadata.push_back(std::move(meta));
    return model;
  };

  // Positive control: valid edge (0 -> 1).
  {
    mlir::MLIRContext context;
    EXPECT_NE(ImportModel(make_two_op_model({{0, 1}}), context).get(), nullptr);
  }

  // Invalid edges: DenseMap<int> sentinel keys (INT_MAX, INT_MIN), negative,
  // and out-of-range operator indices.
  const std::vector<std::pair<int32_t, int32_t>> bad_edges = {
      {std::numeric_limits<int32_t>::max(), 0},
      {0, std::numeric_limits<int32_t>::max()},
      {std::numeric_limits<int32_t>::min(), 0},
      {0, std::numeric_limits<int32_t>::min()},
      {-1, 0},
      {0, 2},
      {5, 1},
  };
  for (const auto& [from, to] : bad_edges) {
    mlir::MLIRContext context;
    EXPECT_EQ(ImportModel(make_two_op_model({{from, to}}), context).get(),
              nullptr)
        << "edge (" << from << " -> " << to << ")";
  }
}

}  // namespace
}  // namespace tflite
