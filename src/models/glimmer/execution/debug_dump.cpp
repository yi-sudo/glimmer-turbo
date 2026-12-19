#include "models/glimmer/execution/debug_dump.h"

#include "core/platform.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::glimmer::execution::debug {
namespace {

struct Array {
    std::int32_t columns = 0;
    std::map<std::int32_t, std::vector<float>> rows;
};

struct Dump {
    std::mutex mutex;
    std::string path;
    std::set<std::int32_t> resid_positions, debug_positions;
    std::map<std::string, Array> arrays;
    std::vector<float> logits_raw, logits_final;
    bool written = false;
};

std::set<std::int32_t> parse_positions(const char* text) {
    std::set<std::int32_t> out;
    if (!text) return out;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        if (item.empty()) continue;
        const auto dash = item.find('-', 1);
        if (dash == std::string::npos) {
            out.insert(std::stoi(item));
        } else {
            const auto first = std::stoi(item.substr(0, dash));
            const auto last  = std::stoi(item.substr(dash + 1));
            for (auto p = first; p <= last; ++p) out.insert(p);
        }
    }
    return out;
}

Dump* instance() {
    static Dump* dump = [] () -> Dump* {
        const char* path = std::getenv("NINFER_GLIMMER_DUMP");
        if (!path || !*path) return nullptr;
        auto* d            = new Dump;
        d->path            = path;
        d->resid_positions = parse_positions(std::getenv("NINFER_GLIMMER_DUMP_POS_RESID"));
        d->debug_positions = parse_positions(std::getenv("NINFER_GLIMMER_DUMP_POS_DEBUG"));
        return d;
    }();
    return dump;
}

float bf16_to_float(std::uint16_t bits) {
    const std::uint32_t word = std::uint32_t(bits) << 16;
    float value;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

std::vector<float> to_host_floats(const Tensor& value, std::int64_t count) {
    std::vector<float> out(static_cast<std::size_t>(count));
    if (value.dtype == DType::FP32) {
        CUDA_CHECK(cudaMemcpy(out.data(), value.data, count * sizeof(float),
                              cudaMemcpyDeviceToHost));
    } else if (value.dtype == DType::BF16) {
        std::vector<std::uint16_t> bits(static_cast<std::size_t>(count));
        CUDA_CHECK(cudaMemcpy(bits.data(), value.data, count * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToHost));
        for (std::int64_t i = 0; i < count; ++i) out[i] = bf16_to_float(bits[i]);
    } else {
        throw std::invalid_argument("glimmer debug dump: unsupported dtype");
    }
    return out;
}

bool is_branch(const std::string& name) {
    return name.size() > 1 && name[0] == 'L' && name[1] >= '0' && name[1] <= '9';
}

void write(Dump& d) {
    struct Entry {
        std::string name, dtype;
        std::vector<std::int64_t> shape;
        std::vector<char> bytes;
    };
    std::vector<Entry> entries;
    const auto add_floats = [&](const std::string& name, std::vector<std::int64_t> shape,
                                const std::vector<float>& values) {
        Entry e{name, "F32", std::move(shape), {}};
        e.bytes.resize(values.size() * sizeof(float));
        std::memcpy(e.bytes.data(), values.data(), e.bytes.size());
        entries.push_back(std::move(e));
    };
    const auto add_positions = [&](const std::string& name, const std::set<std::int32_t>& rows) {
        Entry e{name, "I32", {std::int64_t(rows.size())}, {}};
        std::vector<std::int32_t> values(rows.begin(), rows.end());
        e.bytes.resize(values.size() * sizeof(std::int32_t));
        std::memcpy(e.bytes.data(), values.data(), e.bytes.size());
        entries.push_back(std::move(e));
    };
    std::set<std::int32_t> resid_rows, debug_rows;
    for (auto& [name, array] : d.arrays) {
        const auto& wanted = is_branch(name) ? d.debug_positions : d.resid_positions;
        std::set<std::int32_t> rows;
        for (const auto& [position, row] : array.rows)
            if (wanted.empty() || wanted.contains(position)) rows.insert(position);
        (is_branch(name) ? debug_rows : resid_rows).insert(rows.begin(), rows.end());
        std::vector<float> values;
        values.reserve(rows.size() * array.columns);
        for (const auto position : rows) {
            const auto& row = array.rows.at(position);
            values.insert(values.end(), row.begin(), row.end());
        }
        add_floats(name, {std::int64_t(rows.size()), array.columns}, values);
    }
    add_positions("positions_resid", resid_rows);
    add_positions("positions_debug", debug_rows);
    if (!d.logits_raw.empty()) {
        add_floats("logits_raw_last", {std::int64_t(d.logits_raw.size())}, d.logits_raw);
        add_floats("logits_final_last", {std::int64_t(d.logits_final.size())}, d.logits_final);
    }
    std::ostringstream header;
    header << '{';
    std::size_t offset = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        header << (i ? "," : "") << '"' << e.name << "\":{\"dtype\":\"" << e.dtype
               << "\",\"shape\":[";
        for (std::size_t a = 0; a < e.shape.size(); ++a) header << (a ? "," : "") << e.shape[a];
        header << "],\"data_offsets\":[" << offset << ',' << offset + e.bytes.size() << "]}";
        offset += e.bytes.size();
    }
    header << '}';
    auto text = header.str();
    while (text.size() % 8) text.push_back(' ');
    std::ofstream file(d.path, std::ios::binary);
    const std::uint64_t length = text.size();
    file.write(reinterpret_cast<const char*>(&length), sizeof(length));
    file.write(text.data(), static_cast<std::streamsize>(text.size()));
    for (const auto& e : entries)
        file.write(e.bytes.data(), static_cast<std::streamsize>(e.bytes.size()));
    if (!file) throw std::runtime_error("glimmer debug dump: cannot write " + d.path);
    std::fprintf(stderr, "[glimmer-dump] wrote %zu arrays to %s\n", entries.size(),
                 d.path.c_str());
}

} // namespace

bool enabled() {
    auto* d = instance();
    return d && !d->written;
}

void capture(const char* name, const Tensor& value, const Tensor& positions,
             CudaExecutionView execution, float host_scale) {
    auto* d = instance();
    if (!d || d->written) return;
    std::lock_guard lock(d->mutex);
    CUDA_CHECK(cudaStreamSynchronize(execution.stream()));
    const auto columns = value.ne[0];
    const auto tokens  = value.ne[1];
    if (positions.numel() < tokens) throw std::invalid_argument("glimmer dump: short positions");
    std::vector<std::int32_t> host_positions(static_cast<std::size_t>(tokens));
    CUDA_CHECK(cudaMemcpy(host_positions.data(), positions.data, tokens * sizeof(std::int32_t),
                          cudaMemcpyDeviceToHost));
    auto& array   = d->arrays[name];
    array.columns = columns;
    const auto element = static_cast<std::int64_t>(dtype_size(value.dtype));
    for (std::int32_t t = 0; t < tokens; ++t) {
        Tensor column = value;
        column.data   = static_cast<std::byte*>(value.data) + t * value.nb[1];
        if (value.nb[0] != element) throw std::invalid_argument("glimmer dump: strided rows");
        auto row = to_host_floats(column, columns);
        if (host_scale != 1.0F)
            for (auto& x : row) x *= host_scale;
        array.rows[host_positions[t]] = std::move(row);
    }
}

void capture_logits_raw(const Tensor& raw, std::int32_t rows, CudaExecutionView execution) {
    auto* d = instance();
    if (!d || d->written || d->arrays.empty()) return; // armed by a prefill capture only
    std::lock_guard lock(d->mutex);
    CUDA_CHECK(cudaStreamSynchronize(execution.stream()));
    d->logits_raw = to_host_floats(raw, rows);
}

void capture_logits_final(const Tensor& final, std::int32_t rows, CudaExecutionView execution) {
    auto* d = instance();
    if (!d || d->written || d->arrays.empty() || d->logits_raw.empty()) return;
    std::lock_guard lock(d->mutex);
    CUDA_CHECK(cudaStreamSynchronize(execution.stream()));
    d->logits_final = to_host_floats(final, rows);
    write(*d);
    d->written = true;
    d->arrays.clear();
}

void draft_capture(const char* name, const Tensor& value, CudaExecutionView execution) {
    static const char* directory = std::getenv("NINFER_GLIMMER_DRAFT_DUMP");
    if (!directory || !*directory) return;
    static std::mutex mutex;
    static std::set<std::string> seen;
    std::lock_guard lock(mutex);
    if (!seen.insert(name).second) return;
    CUDA_CHECK(cudaStreamSynchronize(execution.stream()));
    const auto count = value.numel();
    const std::string base = std::string(directory) + "/" + name;
    if (value.dtype == DType::I32) {
        std::vector<std::int32_t> out(static_cast<std::size_t>(count));
        CUDA_CHECK(cudaMemcpy(out.data(), value.data, count * sizeof(std::int32_t),
                              cudaMemcpyDeviceToHost));
        std::ofstream(base + ".i32", std::ios::binary)
            .write(reinterpret_cast<const char*>(out.data()), count * sizeof(std::int32_t));
    } else {
        const auto out = to_host_floats(value, count);
        std::ofstream(base + ".f32", std::ios::binary)
            .write(reinterpret_cast<const char*>(out.data()), count * sizeof(float));
    }
    std::ofstream(base + ".shape") << value.ne[0] << ' ' << value.ne[1] << ' ' << value.ne[2] << ' '
                                   << value.ne[3] << '\n';
}

bool embed_dump_enabled() {
    static const bool on = [] {
        const char* dir = std::getenv("NINFER_GLIMMER_DUMP_EMBED");
        return dir && *dir;
    }();
    return on;
}

void dump_embeddings(const Tensor& value, const Tensor& positions, CudaExecutionView execution) {
    if (!embed_dump_enabled()) return;
    if (value.dtype != DType::BF16 || !value.is_contiguous() || positions.dtype != DType::I32)
        throw std::invalid_argument("embedding dump expects contiguous BF16 rows and I32 positions");
    const std::int32_t rows = value.ne[0], columns = value.ne[1];
    CUDA_CHECK(cudaStreamSynchronize(execution.stream()));
    std::vector<std::int32_t> where(static_cast<std::size_t>(columns));
    std::vector<std::uint16_t> data(std::size_t(rows) * columns);
    CUDA_CHECK(cudaMemcpy(where.data(), positions.data, where.size() * sizeof(std::int32_t),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(data.data(), value.data, data.size() * sizeof(std::uint16_t),
                          cudaMemcpyDeviceToHost));
    const std::string path = std::string(std::getenv("NINFER_GLIMMER_DUMP_EMBED")) + "/embed_" +
                             std::to_string(where.front()) + "_" + std::to_string(columns) + ".bin";
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    out.write(reinterpret_cast<const char*>(&columns), sizeof(columns));
    out.write(reinterpret_cast<const char*>(where.data()), std::streamsize(where.size() * 4));
    out.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size() * 2));
}

} // namespace ninfer::models::glimmer::execution::debug
