// Glimmer 1.5 vision-encoder op smoke test.
//
// Every op the vision path needs is called at Glimmer's vision geometry (width 1536, 16 heads of 96,
// MLP 8960, adapter 6144 -> 4096 -> 4096 -> 6656, window and full attention) and compared with a
// FP64 reference computed from the BF16-rounded inputs. One RESULT line per case:
//   RESULT <PASS|FAIL|THROW> <case> rel_l2=<..> max_abs=<..> [what]
// The process exits non-zero when any case is not PASS.
#include "cuda_fixture.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gelu.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/layer_norm.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_bias.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/softmax_attention.h"
#include "ops/linear/weights.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

struct Outcome {
    double rel_l2 = 0, max_abs = 0;
    bool finite = true;
};

int g_not_pass = 0;

Outcome compare(const std::vector<double>& got, const std::vector<double>& ref) {
    Outcome o;
    double num = 0, den = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) o.finite = false;
        const double d = got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
        o.max_abs = std::max(o.max_abs, std::abs(d));
    }
    o.rel_l2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    return o;
}

void run(const std::string& name, double tolerance, const std::function<Outcome()>& body) {
    try {
        const Outcome o = body();
        cuda_synchronize();
        const bool pass = o.finite && o.rel_l2 <= tolerance;
        std::printf("RESULT %s %s rel_l2=%.3e max_abs=%.3e tol=%.1e\n", pass ? "PASS" : "FAIL",
                    name.c_str(), o.rel_l2, o.max_abs, tolerance);
        g_not_pass += pass ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("RESULT THROW %s %s\n", name.c_str(), e.what());
        ++g_not_pass;
        // A launch error would poison the context; clear any sticky error for the next case.
        (void)cudaGetLastError();
    }
    std::fflush(stdout);
}

CudaExecutionView exec() { return cuda_environment().default_execution; }
Device dev() { return cuda_environment().context.device(); }

std::vector<int> sample_tokens(int t, int count = 12) {
    std::vector<int> s{0};
    if (t > 1) s.push_back(t - 1);
    if (t > 2) s.push_back(t / 2);
    if (t > 3) s.push_back(1);
    std::mt19937 rng(t);
    while (static_cast<int>(s.size()) < std::min(t, count)) s.push_back(rng() % t);
    std::sort(s.begin(), s.end());
    s.erase(std::unique(s.begin(), s.end()), s.end());
    return s;
}

// ---------------------------------------------------------------------------------- norms etc.

Outcome t_layer_norm(int rows, std::uint32_t seed) {
    constexpr int D = 1536;
    constexpr float eps = 1e-5F;
    std::vector<float> x(std::size_t(D) * rows), w(D), b(D);
    fill_uniform(x, seed, -4, 4);
    fill_uniform(w, seed + 1, 0.5F, 1.5F);
    fill_uniform(b, seed + 2, -1, 1);
    // A few "register-like" outlier tokens as seen late in the tower.
    for (int r = 0; r < rows; r += 97)
        for (int d = 0; d < D; d += 5) x[std::size_t(r) * D + d] *= 400.F;
    round_to_bf16(x);
    round_to_bf16(w);
    round_to_bf16(b);
    std::vector<double> ref(x.size());
    for (int r = 0; r < rows; ++r) {
        double mean = 0, var = 0;
        for (int d = 0; d < D; ++d) mean += x[std::size_t(r) * D + d];
        mean /= D;
        for (int d = 0; d < D; ++d) var += std::pow(x[std::size_t(r) * D + d] - mean, 2);
        const double inv = 1.0 / std::sqrt(var / D + eps);
        for (int d = 0; d < D; ++d)
            ref[std::size_t(r) * D + d] = (x[std::size_t(r) * D + d] - mean) * inv * w[d] + b[d];
    }
    auto dx = to_device_bf16(x), dw = to_device_bf16(w), db = to_device_bf16(b);
    DeviceBuffer dout(dev(), x.size() * 2);
    Tensor tx(dx.span(), DType::BF16, {D, rows}), tw(dw.span(), DType::BF16, {D}),
        tb(db.span(), DType::BF16, {D}), to(dout.span(), DType::BF16, {D, rows});
    ops::layer_norm(tx, tw, tb, eps, to, exec());
    cuda_synchronize();
    return compare(from_device_bf16(dout, x.size()), ref);
}

Outcome t_gelu(int rows, int width) {
    std::vector<float> x(std::size_t(width) * rows);
    fill_uniform(x, 5100 + rows, -6, 6);
    round_to_bf16(x);
    std::vector<double> ref(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
        ref[i] = 0.5 * x[i] * (1.0 + std::erf(x[i] / std::sqrt(2.0)));
    auto dx = to_device_bf16(x);
    Tensor tx(dx.span(), DType::BF16, {width, rows});
    ops::gelu(tx, ops::GeluMode::Exact, exec());
    cuda_synchronize();
    return compare(from_device_bf16(dx, x.size()), ref);
}

Outcome t_residual_add(int rows) {
    constexpr int D = 1536;
    std::vector<float> x(std::size_t(D) * rows), y(x.size());
    fill_uniform(x, 5200 + rows, -50, 50);
    fill_uniform(y, 5201 + rows, -50, 50);
    round_to_bf16(x);
    round_to_bf16(y);
    std::vector<double> ref(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) ref[i] = double(x[i]) + y[i];
    auto dx = to_device_bf16(x), dy = to_device_bf16(y);
    Tensor tx(dx.span(), DType::BF16, {D, rows}), ty(dy.span(), DType::BF16, {D, rows});
    ops::residual_add(ty, tx, exec());
    cuda_synchronize();
    return compare(from_device_bf16(dx, x.size()), ref);
}

Outcome t_rmsnorm_ones(int rows) {
    constexpr int D = 6656;
    constexpr float eps = 1e-5F;
    std::vector<float> x(std::size_t(D) * rows), w(D, 1.0F);
    fill_uniform(x, 5300 + rows, -3, 3);
    round_to_bf16(x);
    std::vector<double> ref(x.size());
    for (int r = 0; r < rows; ++r) {
        double ss = 0;
        for (int d = 0; d < D; ++d) ss += double(x[std::size_t(r) * D + d]) * x[std::size_t(r) * D + d];
        const double inv = 1.0 / std::sqrt(ss / D + eps);
        for (int d = 0; d < D; ++d) ref[std::size_t(r) * D + d] = x[std::size_t(r) * D + d] * inv;
    }
    auto dx = to_device_bf16(x), dw = to_device_bf16(w);
    DeviceBuffer dout(dev(), x.size() * 2);
    Tensor tx(dx.span(), DType::BF16, {D, rows}), tw(dw.span(), DType::BF16, {D}),
        to(dout.span(), DType::BF16, {D, rows});
    ops::rmsnorm(tx, tw, eps, false, to, exec());
    cuda_synchronize();
    return compare(from_device_bf16(dout, x.size()), ref);
}

// 4-tap bilinear position-table interpolation: x[d,p] += sum_c table[d,idx[c,p]] * w[c,p].
Outcome t_interp(int patches) {
    constexpr int D = 1536, R = 1024;
    std::vector<float> table(std::size_t(D) * R), x(std::size_t(D) * patches), w(4 * std::size_t(patches));
    std::vector<int> idx(4 * std::size_t(patches));
    fill_uniform(table, 5400, -2, 2);
    fill_uniform(x, 5401 + patches, -8, 8);
    round_to_bf16(table);
    round_to_bf16(x);
    std::mt19937 rng(patches);
    for (int p = 0; p < patches; ++p) {
        double s = 0;
        for (int c = 0; c < 4; ++c) {
            idx[4 * std::size_t(p) + c] = rng() % R;
            w[4 * std::size_t(p) + c]   = (c == 3 && p % 7 == 0) ? 0.F : float((rng() % 1000) + 1) / 1000.F;
            s += w[4 * std::size_t(p) + c];
        }
        for (int c = 0; c < 4; ++c) w[4 * std::size_t(p) + c] = float(w[4 * std::size_t(p) + c] / s);
    }
    std::vector<double> ref(x.size());
    for (int p = 0; p < patches; ++p)
        for (int d = 0; d < D; ++d) {
            double a = x[std::size_t(p) * D + d];
            for (int c = 0; c < 4; ++c)
                a += double(table[std::size_t(idx[4 * std::size_t(p) + c]) * D + d]) * w[4 * std::size_t(p) + c];
            ref[std::size_t(p) * D + d] = a;
        }
    auto dt = to_device_bf16(table), dxx = to_device_bf16(x);
    auto di = to_device_i32(idx);
    auto dw = to_device_f32(w);
    Tensor tt(dt.span(), DType::BF16, {D, R}), ti(di.span(), DType::I32, {4, patches}),
        tw(dw.span(), DType::FP32, {4, patches}), tx(dxx.span(), DType::BF16, {D, patches});
    ops::embedding_interpolate_add(tt, ti, tw, tx, exec());
    cuda_synchronize();
    return compare(from_device_bf16(dxx, x.size()), ref);
}

// destination[:, idx[i]] = source[:, i] with a random permutation (window <-> raster reorder).
Outcome t_scatter(int n, int width) {
    std::vector<float> src(std::size_t(width) * n), dst(std::size_t(width) * n, 0.F);
    fill_uniform(src, 5500 + n, -4, 4);
    round_to_bf16(src);
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), std::mt19937(n));
    std::vector<double> ref(src.size());
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < width; ++d) ref[std::size_t(perm[i]) * width + d] = src[std::size_t(i) * width + d];
    auto ds = to_device_bf16(src), dd = to_device_bf16(dst);
    auto di = to_device_i32(perm);
    Tensor ts(ds.span(), DType::BF16, {width, n}), ti(di.span(), DType::I32, {n}),
        td(dd.span(), DType::BF16, {width, n});
    ops::scatter(ts, ti, td, exec());
    cuda_synchronize();
    return compare(from_device_bf16(dd, src.size()), ref);
}

// ---------------------------------------------------------------------------------- rope

// Axial 2-D RoPE, head_dim 96: axis 0 (positions row 0) drives pairs 0..23, axis 1 pairs 24..47,
// frequency 10000^(-2j/48), NeoX split-half (partner of element i is i+48).
Outcome t_rope(int tokens, bool pair_form) {
    constexpr int D = 96, H = 16;
    const double theta = 10000.0;
    std::vector<float> q(std::size_t(D) * H * tokens), k(q.size());
    fill_uniform(q, 5600 + tokens, -3, 3);
    fill_uniform(k, 5601 + tokens, -3, 3);
    round_to_bf16(q);
    round_to_bf16(k);
    std::vector<int> pos(2 * std::size_t(tokens));
    std::mt19937 rng(tokens);
    for (int t = 0; t < tokens; ++t) {
        pos[t]          = 1 + int(rng() % 200);          // axis 0 (width + 1)
        pos[tokens + t] = 1 + int(rng() % 200);          // axis 1 (height + 1)
    }
    auto rotate = [&](const std::vector<float>& in) {
        std::vector<double> out(in.size());
        for (int t = 0; t < tokens; ++t)
            for (int h = 0; h < H; ++h) {
                const std::size_t base = (std::size_t(t) * H + h) * D;
                for (int p = 0; p < 48; ++p) {
                    const int axis  = p / 24;
                    const double ang = double(pos[std::size_t(axis) * tokens + t]) *
                                       std::pow(theta, -2.0 * (p % 24) / 48.0);
                    const double c = std::cos(ang), s = std::sin(ang);
                    const double a = in[base + p], b = in[base + p + 48];
                    out[base + p]      = a * c - b * s;
                    out[base + p + 48] = b * c + a * s;
                }
            }
        return out;
    };
    auto rq = rotate(q), rk = rotate(k);
    auto dq = to_device_bf16(q), dk = to_device_bf16(k);
    auto dp = to_device_i32(pos);
    Tensor tq(dq.span(), DType::BF16, {D, H, tokens}), tk(dk.span(), DType::BF16, {D, H, tokens}),
        tp(dp.span(), DType::I32, {tokens, 2});
    if (pair_form)
        ops::rope(tp, D, 10000.F, tq, tk, exec());
    else {
        ops::rope(tp, D, 10000.F, tq, exec());
        ops::rope(tp, D, 10000.F, tk, exec());
    }
    cuda_synchronize();
    auto a = compare(from_device_bf16(dq, q.size()), rq);
    auto b = compare(from_device_bf16(dk, k.size()), rk);
    return {std::max(a.rel_l2, b.rel_l2), std::max(a.max_abs, b.max_abs), a.finite && b.finite};
}

// ---------------------------------------------------------------------------------- attention

std::vector<int> make_cu(const std::vector<int>& lengths) {
    std::vector<int> cu{0};
    for (int l : lengths) cu.push_back(cu.back() + l);
    return cu;
}

enum class AttnForm { CuSeqlens, Uniform, Plain };

// FP64 reference on sampled (head, query) pairs only; the kernel output is compared at those pairs.
Outcome t_attention(const std::vector<int>& lengths, AttnForm form, float amplitude = 2.0F) {
    constexpr int D = 96, H = 16;
    const float scale = 1.0F / std::sqrt(96.0F);
    const auto cu     = make_cu(lengths);
    const int T       = cu.back();
    std::vector<float> q(std::size_t(D) * H * T), k(q.size()), v(q.size());
    fill_uniform(q, 5700 + T, -amplitude, amplitude);
    fill_uniform(k, 5701 + T, -amplitude, amplitude);
    fill_uniform(v, 5702 + T, -1, 1);
    round_to_bf16(q);
    round_to_bf16(k);
    round_to_bf16(v);
    auto dq = to_device_bf16(q), dk = to_device_bf16(k), dv = to_device_bf16(v);
    auto dcu = to_device_i32(cu);
    DeviceBuffer dout(dev(), q.size() * 2);
    dout.fill(0xff);
    Tensor tq(dq.span(), DType::BF16, {D, H, T}), tk(dk.span(), DType::BF16, {D, H, T}),
        tv(dv.span(), DType::BF16, {D, H, T}), to(dout.span(), DType::BF16, {D, H, T});
    const ops::AttentionHeadGeometry geom{D, H, H};
    if (form == AttnForm::CuSeqlens) {
        Tensor tcu(dcu.span(), DType::I32, {int(cu.size())});
        const auto cap = ops::packed_softmax_attention_workspace_capacity_bytes(
            geom, T, T, int(lengths.size()), int(lengths.size()));
        DeviceBuffer ws(dev(), std::max<std::size_t>(cap, 256));
        MemoryArena arena(ws.span());
        ops::packed_softmax_attention(tq, tk, tv, geom, scale, tcu, arena, to, exec());
    } else if (form == AttnForm::Uniform) {
        ops::packed_softmax_attention(tq, tk, tv, geom, scale, lengths[0], to, exec());
    } else {
        DeviceBuffer ws(dev(), 256);
        MemoryArena arena(ws.span());
        ops::softmax_attention(tq, tk, tv, geom, scale, arena, to, exec());
    }
    cuda_synchronize();
    const auto got = from_device_bf16(dout, q.size());
    std::vector<double> g, r;
    std::mt19937 rng(T);
    // sampled queries: the first/last of every segment plus random ones
    std::vector<int> queries;
    for (std::size_t s = 0; s + 1 < cu.size(); ++s) {
        queries.push_back(cu[s]);
        queries.push_back(cu[s + 1] - 1);
        queries.push_back(cu[s] + int(rng() % lengths[s]));
    }
    if (queries.size() > 96) queries.resize(96);
    const int heads_checked[] = {0, 5, 15};
    for (int qi : queries) {
        int seg = 0;
        while (cu[seg + 1] <= qi) ++seg;
        for (int h : heads_checked) {
            std::vector<double> logit(cu[seg + 1] - cu[seg]);
            double mx = -1e300;
            for (int j = cu[seg]; j < cu[seg + 1]; ++j) {
                double s = 0;
                for (int d = 0; d < D; ++d)
                    s += double(q[(std::size_t(qi) * H + h) * D + d]) * k[(std::size_t(j) * H + h) * D + d];
                logit[j - cu[seg]] = s * scale;
                mx                 = std::max(mx, logit[j - cu[seg]]);
            }
            double den = 0;
            for (auto& l : logit) { l = std::exp(l - mx); den += l; }
            for (int d = 0; d < D; ++d) {
                double o = 0;
                for (int j = cu[seg]; j < cu[seg + 1]; ++j)
                    o += logit[j - cu[seg]] * v[(std::size_t(j) * H + h) * D + d];
                r.push_back(o / den);
                g.push_back(got[(std::size_t(qi) * H + h) * D + d]);
            }
        }
    }
    return compare(g, r);
}

// ---------------------------------------------------------------------------------- linears

enum class Kind { Bf16, Mxfp8Bias, Nvfp4MulBias };

Outcome t_linear(Kind kind, int n, int k, int tokens) {
    quantized_weight::PatternedWeightOptions options;
    QType type = kind == Kind::Bf16 ? QType::BF16 : kind == Kind::Mxfp8Bias ? QType::MXFP8 : QType::NVFP4_MUL;
    if (kind == Kind::Nvfp4MulBias) {
        options.weight_scale = 0.0317F;
        options.input_scale  = 0.0193F;
    }
    const auto host = kind == Kind::Bf16
                          ? linear_weights::make_bf16_weight(n, k, 6100 + n + k)
                          : quantized_weight::make_patterned_weight(type, n, k, 6100 + n + k, options);
    std::vector<float> x(std::size_t(k) * tokens), bias(n);
    fill_uniform(x, 6200 + tokens, -2, 2);
    for (int d = 0; d < k; d += 61) x[d] *= 8.F;   // first token has a few large entries
    round_to_bf16(x);
    fill_uniform(bias, 6300, -1, 1);
    round_to_bf16(bias);
    const auto toks = sample_tokens(tokens);
    // dequantized rows of the weight (FP32 holds every represented value exactly)
    std::vector<std::int32_t> all(n);
    std::iota(all.begin(), all.end(), 0);
    const auto wf = quantized_weight::materialize_rows_fp32(host, all);
    std::vector<double> ref, got;
    ref.reserve(toks.size() * n);
    for (int t : toks)
        for (int r = 0; r < n; ++r) {
            double a = 0;
            const float* wr = &wf[std::size_t(r) * k];
            const float* xr = &x[std::size_t(t) * k];
            for (int c = 0; c < k; ++c) a += double(wr[c]) * xr[c];
            ref.push_back(a + (kind == Kind::Bf16 ? 0.0 : double(bias[r])));
        }
    DeviceBuffer dw(dev(), host.payload.size());
    dw.copy_from_host(host.payload.data(), host.payload.size());
    const Weight weight = host.device_weight(dw.span());
    auto dx = to_device_bf16(x);
    auto db = to_device_bf16(bias);
    DeviceBuffer dout(dev(), std::size_t(n) * tokens * 2);
    dout.fill(0xff);
    Tensor tx(dx.span(), DType::BF16, {k, tokens}), tb(db.span(), DType::BF16, {n}),
        to(dout.span(), DType::BF16, {n, tokens});
    const auto policy = ops::LinearPolicy::A16Only;
    std::size_t cap   = 0;
    if (kind != Kind::Bf16) cap = ops::linear_bias_workspace_capacity_bytes(type, n, k, policy, 1, tokens);
    DeviceBuffer ws(dev(), std::max<std::size_t>(cap, std::size_t(1) << 20));
    MemoryArena arena(ws.span());
    if (kind == Kind::Bf16)
        ops::linear(tx, weight, to, policy, arena, exec());
    else
        ops::linear_bias(tx, weight, tb, to, policy, arena, exec());
    cuda_synchronize();
    const auto all_out = from_device_bf16(dout, std::size_t(n) * tokens);
    for (int t : toks)
        for (int r = 0; r < n; ++r) got.push_back(all_out[std::size_t(t) * n + r]);
    return compare(got, ref);
}

} // namespace

int main(int argc, char** argv) {
    const std::string only = argc > 1 ? argv[1] : "";
    auto enabled = [&](const std::string& group) { return only.empty() || only == group; };

    if (enabled("norm")) {
        for (int t : {1, 7, 1024, 16224}) run("layer_norm/D1536/T" + std::to_string(t), 4e-3, [=] { return t_layer_norm(t, 100 + t); });
        for (int t : {1, 257, 16224}) run("gelu_exact/D8960/T" + std::to_string(t), 4e-3, [=] { return t_gelu(t, 8960); });
        for (int t : {1, 1024, 4056}) run("gelu_exact/D4096/T" + std::to_string(t), 4e-3, [=] { return t_gelu(t, 4096); });
        for (int t : {1, 1000, 16224}) run("residual_add/D1536/T" + std::to_string(t), 4e-3, [=] { return t_residual_add(t); });
        for (int t : {1, 33, 4056}) run("rmsnorm_ones/D6656/T" + std::to_string(t), 4e-3, [=] { return t_rmsnorm_ones(t); });
    }
    if (enabled("embed")) {
        for (int p : {4, 1000, 16224}) run("embedding_interpolate_add/D1536/R1024/P" + std::to_string(p), 4e-3, [=] { return t_interp(p); });
        for (int n : {4, 1000, 16224}) run("scatter/D1536/N" + std::to_string(n), 1e-30, [=] { return t_scatter(n, 1536); });
        for (int n : {1, 4056}) run("scatter/D6656/N" + std::to_string(n), 1e-30, [=] { return t_scatter(n, 6656); });
    }
    if (enabled("rope")) {
        for (int t : {1, 5, 1024, 16224}) {
            run("rope_2d_axial/D96/H16/pair/T" + std::to_string(t), 6e-3, [=] { return t_rope(t, true); });
            run("rope_2d_axial/D96/H16/single/T" + std::to_string(t), 6e-3, [=] { return t_rope(t, false); });
        }
    }
    if (enabled("attn")) {
        run("attention_d96/packed_cu/window16x1024", 1e-2, [] { return t_attention(std::vector<int>(16, 1024), AttnForm::CuSeqlens); });
        run("attention_d96/packed_cu/ragged_windows", 1e-2, [] {
            return t_attention({1024, 1024, 512, 1, 3, 96, 1024, 640, 7, 33, 1024, 224}, AttnForm::CuSeqlens); });
        run("attention_d96/packed_cu/single_segment_T2048", 1e-2, [] { return t_attention({2048}, AttnForm::CuSeqlens); });
        run("attention_d96/packed_cu/single_segment_T16224", 1e-2, [] { return t_attention({16224}, AttnForm::CuSeqlens); });
        run("attention_d96/packed_cu/two_segments_T16224", 1e-2, [] { return t_attention({8112, 8112}, AttnForm::CuSeqlens); });
        run("attention_d96/packed_cu/tiny_T1", 1e-2, [] { return t_attention({1}, AttnForm::CuSeqlens); });
        run("attention_d96/packed_cu/large_logits", 1e-2, [] { return t_attention({1024, 1024, 100}, AttnForm::CuSeqlens, 6.F); });
        run("attention_d96/packed_uniform/4x1024", 1e-2, [] { return t_attention(std::vector<int>(4, 1024), AttnForm::Uniform); });
        run("attention_d96/packed_uniform/3x333", 1e-2, [] { return t_attention(std::vector<int>(3, 333), AttnForm::Uniform); });
        run("attention_d96/plain/T1", 1e-2, [] { return t_attention({1}, AttnForm::Plain); });
        run("attention_d96/plain/T2000", 1e-2, [] { return t_attention({2000}, AttnForm::Plain); });
    }
    if (enabled("linear")) {
        const std::vector<int> ts{1, 2, 4, 36, 100, 1032, 4096, 16224};
        for (int t : ts) run("linear_bf16/N1536_K1176/T" + std::to_string(t), 6e-3, [=] { return t_linear(Kind::Bf16, 1536, 1176, t); });
        for (int t : {1, 2, 4, 36, 100, 1032, 4056}) {
            run("linear_bf16/N4096_K6144/T" + std::to_string(t), 6e-3, [=] { return t_linear(Kind::Bf16, 4096, 6144, t); });
            run("linear_bf16/N4096_K4096/T" + std::to_string(t), 6e-3, [=] { return t_linear(Kind::Bf16, 4096, 4096, t); });
            run("linear_bf16/N6656_K4096/T" + std::to_string(t), 6e-3, [=] { return t_linear(Kind::Bf16, 6656, 4096, t); });
        }
        for (int t : ts) {
            run("linear_bias_mxfp8/N1536_K1536/T" + std::to_string(t), 6e-3, [=] { return t_linear(Kind::Mxfp8Bias, 1536, 1536, t); });
            run("linear_bias_mxfp8/N1536_K8960/T" + std::to_string(t), 6e-3, [=] { return t_linear(Kind::Mxfp8Bias, 1536, 8960, t); });
            run("linear_bias_nvfp4_mul/N8960_K1536/T" + std::to_string(t), 6e-3, [=] { return t_linear(Kind::Nvfp4MulBias, 8960, 1536, t); });
        }
    }
    std::printf("SUMMARY not_pass=%d\n", g_not_pass);
    return g_not_pass ? 1 : 0;
}
