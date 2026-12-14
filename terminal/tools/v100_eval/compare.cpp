// Compare original -> uniform experts using the the V100 host llama.cpp objects.
// Run "base" first, then "uniform" with the same texts and binary.
// The scratch file contains raw FP32 logits, not rounded log-probabilities.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int batch_size = 256;
constexpr int warm = 256;
constexpr int scored = 1280;
constexpr int count = warm + scored;
constexpr int vocab_size = 248320;

void require(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}

struct Distribution {
    double log_z;
    int top;
    explicit Distribution(const float *x) {
        top = int(std::max_element(x, x + vocab_size) - x);
        const double m = x[top];
        double sum = 0;
        for (int j = 0; j < vocab_size; ++j) sum += std::exp(x[j] - m);
        log_z = m + std::log(sum);
        require(std::isfinite(log_z), "nonfinite distribution");
    }
};

void measure(std::ostream &out, const std::string &name, int pos, int target,
             const float *original, const float *uniform) {
    const Distribution p(original), q(uniform);
    double kl = 0;
    for (int j = 0; j < vocab_size; ++j) {
        const double lp = original[j] - p.log_z;
        const double lq = uniform[j] - q.log_z;
        kl += std::exp(lp) * (lp - lq);
    }
    require(kl > -1e-9 && std::isfinite(kl), "invalid KL");
    out << name << ',' << pos << ',' << target << ',' << p.top << ',' << q.top << ','
        << p.log_z - original[target] << ',' << q.log_z - uniform[target] << ',' << kl << '\n';
}

std::vector<llama_token> read_text(const llama_vocab *vocab, const std::string &path) {
    std::ifstream file(path);
    require(file.good(), "cannot read " + path);
    std::string text((std::istreambuf_iterator<char>(file)), {});
    std::vector<llama_token> ids(text.size() + 16);
    const int n = llama_tokenize(vocab, text.data(), text.size(), ids.data(), ids.size(), false, true);
    std::cerr << path << " tokens " << n << '\n';
    require(n >= count + 1, "short input " + path);
    ids.resize(count + 1);
    return ids;
}

void decode(llama_context *ctx, llama_batch_ext *batch, const std::vector<llama_token> &ids, int start) {
    llama_batch_ext_clear(batch);
    for (int i = 0; i < batch_size; ++i) {
        const llama_pos pos = start + i;
        const int idx = llama_batch_ext_add_token(batch, 0, ids[pos]);
        require(idx == i && llama_batch_ext_set_pos(batch, idx, &pos)
                && llama_batch_ext_set_output_logits(batch, idx, true), "batch rejected");
    }
    require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "decode failed");
}

// Read rows of "greedy_length prompt_token_id ...", one independent
// context per row. Write the first full distribution and the greedy IDs.
void probe(llama_context *ctx, llama_batch_ext *batch, const char *path,
           std::fstream &raw, std::ofstream &out) {
    std::ifstream input(path);
    require(input.good(), "cannot read probe IDs");
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream row(line);
        int limit = 0;
        row >> limit;
        std::vector<llama_token> ids{std::istream_iterator<int>(row), std::istream_iterator<int>()};
        require(row.eof() && limit > 0 && !ids.empty() && ids.size() + limit <= 2048, "bad probe");
        llama_memory_clear(llama_get_memory(ctx), true);
        int pos = 0;
        for (int step = 0; step < limit; ++step) {
            while (pos < (int) ids.size()) {
                llama_batch_ext_clear(batch);
                const int end = std::min(pos + batch_size, (int) ids.size());
                for (; pos < end; ++pos) {
                    const llama_pos index = pos;
                    const int j = llama_batch_ext_add_token(batch, 0, ids[pos]);
                    require(j >= 0 && llama_batch_ext_set_pos(batch, j, &index) &&
                            llama_batch_ext_set_output_logits(batch, j, pos + 1 == end), "probe batch");
                }
                require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "probe failed");
            }
            const float *x = llama_get_logits_ith(ctx, -1);
            require(x != nullptr, "missing probe logits");
            if (!step) raw.write(reinterpret_cast<const char *>(x), vocab_size * sizeof(float));
            ids.push_back(Distribution(x).top);
            out << (step ? " " : "") << ids.back();
        }
        out << '\n';
    }
}

void evaluate(int argc, char **argv) {
    require(argc >= 8, "compare base|uniform|probe|overlay ORIGINAL PLE TRUNK SCRATCH METRICS TEXT...");
    const std::string mode(argv[1]);
    const bool probes = mode == "probe" || mode == "overlay";
    const bool base = mode == "base" || mode == "probe";
    require(probes || base || mode == "uniform", "unknown mode");
    std::fstream ref(argv[5], std::ios::binary | (base || probes ? std::ios::out | std::ios::trunc : std::ios::in));
    ref.exceptions(std::ios::badbit | std::ios::failbit);
    std::ofstream out(argv[6]);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    if (!probes) out << std::setprecision(17) << "text,pos,target,base_top,other_top,base_nll,other_nll,kl\n";
    llama_backend_init();
    const auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    require(cpu && ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU), "missing CPU or GPU");
    const llama_model_tensor_buft_override overrides[] = {
        {"per_layer_token_embd", ggml_backend_dev_buffer_type(cpu)}, {nullptr, nullptr}
    };
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.tensor_buft_overrides = overrides;
    const char *files[] = {argv[2], argv[3], argv[4]};
    auto *model = llama_model_load_from_splits(files, base ? 2 : 3, mp);
    require(model != nullptr, "model load failed");
    const auto *vocab = llama_model_get_vocab(model);
    require(llama_vocab_n_tokens(vocab) == vocab_size, "unexpected vocabulary");
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = cp.n_ubatch = batch_size;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    auto *ctx = llama_init_from_model(model, cp);
    require(ctx != nullptr, "context init failed");
    auto *batch = llama_batch_ext_init(ctx);
    require(batch != nullptr, "batch init failed");
    if (probes) {
        probe(ctx, batch, argv[7], ref, out);
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return;
    }
    const size_t row_bytes = vocab_size * sizeof(float);
    const size_t id_bytes = (count + 1) * sizeof(llama_token);
    std::vector<float> other(vocab_size);
    std::vector<float> control;
    std::vector<llama_token> first;
    for (int input = 7; input < argc; ++input) {
        const std::string path(argv[input]);
        const std::string name = path.substr(path.find_last_of('/') + 1);
        auto ids = read_text(vocab, path);
        if (input == 7) first = ids;
        if (base) {
            ref.write(reinterpret_cast<const char *>(ids.data()), id_bytes);
        } else {
            auto check = ids;
            ref.read(reinterpret_cast<char *>(check.data()), id_bytes);
            require(check == ids, "input token mismatch");
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        for (int start = 0; start < count; start += batch_size) {
            decode(ctx, batch, ids, start);
            if (start < warm) continue;
            for (int i = 0; i < batch_size; ++i) {
                const float *x = llama_get_logits_ith(ctx, i);
                require(x, "missing output");
                if (base) {
                    if (input == 7 && start == warm && i < 64)
                        control.insert(control.end(), x, x + vocab_size);
                    ref.write(reinterpret_cast<const char *>(x), row_bytes);
                } else {
                    ref.read(reinterpret_cast<char *>(other.data()), row_bytes);
                    measure(out, name, start + i + 1, ids[start + i + 1], other.data(), x);
                }
            }
        }
        std::cerr << "scored " << name << ' ' << scored << '\n';
    }
    if (base) {
        // A replay after clearing context estimates the same-model noise floor.
        llama_memory_clear(llama_get_memory(ctx), true);
        decode(ctx, batch, first, 0);
        decode(ctx, batch, first, warm);
        for (int i = 0; i < 64; ++i) {
            auto x = llama_get_logits_ith(ctx, i);
            require(x, "missing replay logits");
            measure(out, "replay", warm + i + 1, first[warm + i + 1],
                    control.data() + size_t(i) * vocab_size, x);
        }
    } else {
        require(ref.peek() == EOF, "unconsumed reference rows");
    }
    ref.close();
    out.close();
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
} // namespace

int main(int argc, char **argv) {
    try {
        evaluate(argc, argv);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "Comparison failed: " << e.what() << '\n';
        return 1;
    }
}
