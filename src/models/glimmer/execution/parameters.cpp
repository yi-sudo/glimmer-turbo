#include "models/glimmer/execution/parameters.h"

#include "core/weight_view.h"
#include "ninfer/ops/linear_split.h"

#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::glimmer::execution {
namespace {

template <class Function>
auto with_context(const std::string& context, Function&& function) {
    try {
        return function();
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(context + ": " + error.what());
    }
}

class Prepare {
public:
    Prepare(const ModelShard& model, const ModelProfile& profile)
        : model_(model), profile_(profile) {}

    LinearParameters linear(WeightId id) const {
        return with_context(model_.weight(id).name,
                            [&] { return ops::prepare_linear_weight(model_.input(id)); });
    }

    LinearParameters linear(WeightUseId id) const {
        return with_context(model_.weight(id.parameter).name,
                            [&] { return ops::prepare_linear_weight(model_.input(id)); });
    }

    Tensor tensor(WeightId id) const {
        const auto& bound = model_.weight(id);
        return with_context(bound.name, [&] { return parameter_tensor(bound); });
    }

    DenseParameters dense(const DenseWeights& w) const {
        return {with_context(model_.weight(w.gate).name,
                             [&] {
                                 return ops::prepare_linear_swiglu_weight(model_.input(w.gate),
                                                                          model_.input(w.up));
                             }),
                linear(w.down)};
    }

    BlockParameters block(const BlockWeights& w) const {
        const auto& a = w.attention;
        const std::array inputs{model_.input(a.query), model_.input(a.key), model_.input(a.gate),
                                model_.input(a.value)};
        const std::array rows{
            dimension(inputs[0].weight.shape[0]), dimension(inputs[1].weight.shape[0]),
            dimension(inputs[2].weight.shape[0]), dimension(inputs[3].weight.shape[0])};
        auto projection = ops::prepare_projection_weights(inputs);
        (void)ops::linear_split_workspace_capacity_bytes(projection, rows, 1, 1);
        BlockParameters out;
        out.input_norm            = tensor(w.input_norm);
        out.post_attention_norm   = tensor(w.post_attention_norm);
        out.pre_feedforward_norm  = tensor(w.pre_feedforward_norm);
        out.post_feedforward_norm = tensor(w.post_feedforward_norm);
        out.attention = AttentionParameters{std::move(projection), rows, tensor(a.query_norm),
                                            tensor(a.key_norm), linear(a.output)};
        out.ffn       = dense(w.ffn);
        return out;
    }

    qwen::VisionParameters vision(const qwen::VisionWeights& weights) const {
        return qwen::prepare_vision(model_.weight_data(), weights);
    }

    DynamicConvParameters convolution(const dflash::DynamicConvWeights& w) const {
        return {tensor(w.base_kernel), linear(w.kernel_projection)};
    }

    DraftParameters draft(const dflash::Weights& w) const {
        DraftParameters out;
        out.feature_projection = linear(w.feature_projection);
        out.context_norm       = tensor(w.context_norm);
        out.final_norm         = tensor(w.final_norm);
        out.output_head        = linear(w.output_head_use);
        out.layers.reserve(w.layers.size());
        for (std::size_t i = 0; i < w.layers.size(); ++i) {
            out.layers.push_back(
                with_context(std::string(profile_.options.speculative_component()) + "/layers/" +
                                 std::to_string(i),
                             [&] {
                                 const auto& layer = w.layers[i];
                                 const auto& a     = layer.attention;
                                 DraftBlockParameters result;
                                 result.input_norm          = tensor(layer.input_norm);
                                 result.post_attention_norm = tensor(layer.post_attention_norm);
                                 const std::array inputs{model_.input(a.query), model_.input(a.key),
                                                         model_.input(a.value)};
                                 result.query_key_value = ops::prepare_linear_weight(inputs);
                                 const std::array rows{dimension(inputs[0].weight.shape[0]),
                                                       dimension(inputs[1].weight.shape[0]),
                                                       dimension(inputs[2].weight.shape[0])};
                                 (void)ops::linear_split_workspace_capacity_bytes(
                                     result.query_key_value, rows, 1, 1);
                                 result.context_key   = linear(a.context_key);
                                 result.context_value = linear(a.context_value);
                                 result.query_norm    = tensor(a.query_norm);
                                 result.key_norm      = tensor(a.key_norm);
                                 result.output        = linear(a.output);
                                 result.mlp           = dense(layer.mlp);
                                 if (layer.attention_conv) {
                                     result.attention_conv = convolution(*layer.attention_conv);
                                 }
                                 if (layer.mlp_conv) {
                                     result.mlp_conv = convolution(*layer.mlp_conv);
                                 }
                                 return result;
                             }));
        }
        if (w.selector) {
            out.selector = SelectorParameters{linear(w.selector->hidden_projection),
                                              tensor(w.selector->predecessor_codebook),
                                              tensor(w.selector->successor_codebook)};
        }
        return out;
    }

private:
    const ModelShard& model_;
    const ModelProfile& profile_;
};

} // namespace

Parameters::Parameters(const ModelShard& source, std::shared_ptr<const ModelProfile> profile)
    : model(source), profile(std::move(profile)) {
    if (!this->profile) throw std::invalid_argument("Parameters require an execution profile");
    const Prepare prepare(model, *this->profile);
    const auto& w        = model.definition().weights();
    text.token_embedding = native_weight(model.weight(w.text.token_embedding).view);
    text.output_head     = prepare.linear(w.text.output_head_use);
    text.embed_norm      = prepare.tensor(w.text.embed_norm);
    text.final_norm      = prepare.tensor(w.text.final_norm);
    text.layers.reserve(w.text.layers.size());
    for (std::size_t i = 0; i < w.text.layers.size(); ++i) {
        text.layers.push_back(with_context("text/layers/" + std::to_string(i),
                                           [&] { return prepare.block(w.text.layers[i]); }));
    }
    if (w.vision) {
        vision = with_context("vision", [&] { return prepare.vision(*w.vision); });
    }
    if (w.draft) {
        draft = with_context(std::string(this->profile->options.speculative_component()),
                             [&] { return prepare.draft(*w.draft); });
    }
    if (w.proposal) {
        proposal =
            ProposalParameters{prepare.linear(w.proposal->head), std::nullopt, w.proposal->rows};
        if (w.proposal->token_ids) { proposal->token_ids = prepare.tensor(*w.proposal->token_ids); }
    }
}

} // namespace ninfer::models::glimmer::execution
