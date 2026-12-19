#include "models/glimmer/execution/profile.h"

#include "models/glimmer/definition.h"
#include "ninfer/ops/weight_input.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::glimmer::execution {
namespace {

std::int32_t dimension(std::uint64_t n) {
    if (!n || n > INT32_MAX) throw std::invalid_argument("execution profile exceeds int32");
    return static_cast<std::int32_t>(n);
}

class Describe {
public:
    explicit Describe(const ModelDefinition& plan) : plan_(plan) {}

    template <class Id>
    ops::LinearProfile linear(Id id) const {
        const auto input = plan_.input(id);
        return ops::describe_linear_weight({&input, 1});
    }

    DenseProfile dense(const DenseWeights& w) const {
        const std::array inputs{plan_.input(w.gate), plan_.input(w.up)};
        return {ops::describe_linear_weight(inputs), linear(w.down)};
    }

    BlockProfile block(const BlockWeights& w) const {
        const auto& a   = w.attention;
        const auto text = [&](WeightId id) { return as_divisor_nvfp4(linear(id)); };
        return BlockProfile{AttentionProfile{text(a.query), text(a.key), text(a.gate),
                                             text(a.value), text(a.output)},
                            TextDenseProfile{text_mlp_use(text(w.ffn.gate)),
                                             text_mlp_use(text(w.ffn.up)),
                                             text_mlp_use(text(w.ffn.down))}};
    }

    // Weights-based counterpart of vision::describe_vision (planning runs before parameters
    // exist): every vision projection is read through its first (only) Use.
    vision::VisionProfile vision(const vision::VisionWeights& w) const {
        const auto use = [&](WeightId id) { return linear(WeightUseId{id, 0}); };
        vision::VisionProfile out{use(w.patch_embedding), use(w.merger_fc1), use(w.merger_fc2),
                                  use(w.projection), {}};
        out.layers.reserve(w.layers.size());
        for (const auto& l : w.layers)
            out.layers.push_back({use(l.query), use(l.key), use(l.value), use(l.output),
                                  use(l.fc1), use(l.fc2)});
        return out;
    }

    // The drafter's NVFP4 matrices are nvfp4_mul like the text ones and run through the same
    // divisor view (see as_divisor_nvfp4); Q8/BF16 drafter matrices are unchanged.
    DraftProfile draft(const dflash::Weights& w) const {
        DraftProfile out;
        out.feature_projection = as_divisor_nvfp4(linear(w.feature_projection));
        out.output_head        = as_divisor_nvfp4(linear(w.output_head_use));
        const auto& config     = *plan_.config().draft;
        if (config.dflash2) {
            const auto key              = linear(w.layers.front().attention.context_key);
            out.context_materialization = ops::ContextKVMaterializeProfile{
                key.k,
                dimension(config.attention.head_dim),
                dimension(config.attention.num_key_value_heads),
                static_cast<std::uint32_t>(config.sliding_window.value_or(0)),
                key.qtype,
                config.rms_norm_eps,
                config.rope_theta};
        }
        for (const auto& layer : w.layers) {
            auto mlp     = dense(layer.mlp);
            mlp.gate_up  = as_divisor_nvfp4(mlp.gate_up);
            mlp.down     = as_divisor_nvfp4(mlp.down);
            out.layers.push_back({as_divisor_nvfp4(linear(layer.attention.output)), mlp});
        }
        if (w.selector) out.selector = SelectorProfile{linear(w.selector->hidden_projection)};
        return out;
    }

private:
    const ModelDefinition& plan_;
};

std::shared_ptr<const ModelProfile> describe_model_impl(const ModelDefinition& plan) {
    auto out                 = std::make_shared<ModelProfile>();
    out->config              = plan.config();
    out->options             = plan.options();
    out->public_tokens       = plan.resources().text.public_token_count;
    if (out->public_tokens > out->config.text.unpadded_vocab_size)
        throw std::invalid_argument(
            "Glimmer tokenizer exceeds unpadded_vocab_size; padded head rows would be sampled");
    out->control_token_limit = plan.resources().text.control_tokens->size();
    const Describe describe(plan);
    const auto& w         = plan.weights();
    out->text.output_head = as_divisor_nvfp4(describe.linear(w.text.output_head_use));
    for (const auto& layer : w.text.layers) out->text.layers.push_back(describe.block(layer));
    if (w.vision) out->vision = describe.vision(*w.vision);
    if (w.draft) out->draft = describe.draft(*w.draft);
    if (w.proposal)
        out->proposal = ProposalProfile{describe.linear(w.proposal->head), w.proposal->rows};
    return out;
}

} // namespace

std::shared_ptr<const ModelProfile> describe_model(const ModelDefinition& source) {
    return describe_model_impl(source);
}


} // namespace ninfer::models::glimmer::execution
