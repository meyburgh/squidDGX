#include "lora.hpp"

#include "config.hpp"
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string_view>

namespace squid {
namespace {

// --- Minimal JSON scanning (objects of scalars/arrays/objects; no unescaping needed) ---

void skip_ws(std::string_view s, size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p;
}

bool scan_string(std::string_view s, size_t& p, std::string_view* out) {
    if (p >= s.size() || s[p] != '"') return false;
    const size_t start = ++p;
    while (p < s.size() && s[p] != '"') {
        if (s[p] == '\\') ++p;
        ++p;
    }
    if (p >= s.size()) return false;
    *out = s.substr(start, p - start);
    ++p;
    return true;
}

bool skip_value(std::string_view s, size_t& p) {
    skip_ws(s, p);
    if (p >= s.size()) return false;
    if (s[p] == '"') {
        std::string_view tmp;
        return scan_string(s, p, &tmp);
    }
    if (s[p] == '{' || s[p] == '[') {
        int depth = 0;
        while (p < s.size()) {
            const char c = s[p];
            if (c == '"') {
                std::string_view tmp;
                if (!scan_string(s, p, &tmp)) return false;
                continue;
            }
            if (c == '{' || c == '[') ++depth;
            if (c == '}' || c == ']') {
                --depth;
                if (depth == 0) { ++p; return true; }
            }
            ++p;
        }
        return false;
    }
    while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']') ++p;
    return true;
}

// Splits a JSON object into key -> raw value text.
bool scan_object(std::string_view s, std::map<std::string, std::string_view>* out) {
    size_t p = 0;
    skip_ws(s, p);
    if (p >= s.size() || s[p] != '{') return false;
    ++p;
    for (;;) {
        skip_ws(s, p);
        if (p < s.size() && s[p] == '}') return true;
        std::string_view key;
        if (!scan_string(s, p, &key)) return false;
        skip_ws(s, p);
        if (p >= s.size() || s[p] != ':') return false;
        ++p;
        skip_ws(s, p);
        const size_t vstart = p;
        if (!skip_value(s, p)) return false;
        size_t vend = p;
        while (vend > vstart && (s[vend - 1] == ' ' || s[vend - 1] == '\n' || s[vend - 1] == '\r' || s[vend - 1] == '\t')) --vend;
        (*out)[std::string(key)] = s.substr(vstart, vend - vstart);
        skip_ws(s, p);
        if (p < s.size() && s[p] == ',') { ++p; continue; }
        if (p < s.size() && s[p] == '}') return true;
        return false;
    }
}

bool parse_int_list(std::string_view v, std::vector<long long>* out) {
    out->clear();
    size_t p = 0;
    skip_ws(v, p);
    if (p >= v.size() || v[p] != '[') return false;
    ++p;
    for (;;) {
        skip_ws(v, p);
        if (p < v.size() && v[p] == ']') return true;
        char* end = nullptr;
        const std::string num(v.substr(p, std::min<size_t>(32, v.size() - p)));
        errno = 0;
        const long long x = std::strtoll(num.c_str(), &end, 10);
        if (errno == ERANGE || end == num.c_str()) return false;
        out->push_back(x);
        p += static_cast<size_t>(end - num.c_str());
        skip_ws(v, p);
        if (p < v.size() && v[p] == ',') { ++p; continue; }
        if (p < v.size() && v[p] == ']') return true;
        return false;
    }
}

bool read_file_at(int dir_fd, const char* filename, std::vector<uint8_t>* out, size_t max_bytes) {
    const int fd = ::openat(dir_fd, filename, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        static_cast<uint64_t>(st.st_size) > static_cast<uint64_t>(max_bytes)) {
        ::close(fd);
        return false;
    }
    const size_t sz = static_cast<size_t>(st.st_size);
    out->resize(sz);
    size_t got = 0;
    while (got < sz) {
        const ssize_t n = ::pread(fd, out->data() + got, sz - got, static_cast<off_t>(got));
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return false;
        }
        if (n == 0) break;
        got += static_cast<size_t>(n);
    }
    ::close(fd);
    return got == sz;
}

bool is_empty_json(std::string_view v) {
    return v.empty() || v == "null" || v == "{}" || v == "[]" || v == "false";
}

struct TargetSpec {
    const char* suffix;
    LoraTarget target;
    int seg;
    int in_dim;
    int out_dim;
};

// PEFT module path (after "layers.<n>.") -> engine target.
constexpr TargetSpec kTargets[] = {
    {"self_attn.q_proj.linear", LoraTarget::Qrgs, 0, HIDDEN, Q_DIM},
    {"self_attn.relative_position_bias.linear", LoraTarget::Qrgs, 1, HIDDEN, R_DIM},
    {"self_attn.o_proj.gate_proj", LoraTarget::Qrgs, 2, HIDDEN, Q_DIM},
    {"self_attn.sink_proj", LoraTarget::Qrgs, 3, HIDDEN, NUM_HEADS},
    {"self_attn.k_proj.linear", LoraTarget::K, 0, HIDDEN, KV_DIM},
    {"self_attn.v_proj.linear", LoraTarget::V, 0, HIDDEN, KV_DIM},
    {"self_attn.k_proj.sconv.weight_proj", LoraTarget::KTaps, 0, HIDDEN, NUM_KV_HEADS * CONV_TAPS},
    {"self_attn.v_proj.sconv.weight_proj", LoraTarget::VTaps, 0, HIDDEN, NUM_KV_HEADS * CONV_TAPS},
    {"self_attn.o_proj.linear", LoraTarget::O, 0, Q_DIM, HIDDEN},
    {"q_message_gate.down_proj", LoraTarget::CtrlDown, 0, 2 * HIDDEN, GATE_RANK},
    {"k_message_gate.down_proj", LoraTarget::CtrlDown, 1, 2 * HIDDEN, GATE_RANK},
    {"v_message_gate.down_proj", LoraTarget::CtrlDown, 2, 2 * HIDDEN, GATE_RANK},
    {"mlp_message_gate.down_proj", LoraTarget::CtrlDown, 3, 2 * HIDDEN, GATE_RANK},
    {"q_message_gate.forget_gate_proj", LoraTarget::CtrlForget, 0, GATE_RANK, HIDDEN},
    {"k_message_gate.forget_gate_proj", LoraTarget::CtrlForget, 1, GATE_RANK, HIDDEN},
    {"v_message_gate.forget_gate_proj", LoraTarget::CtrlForget, 2, GATE_RANK, HIDDEN},
    {"mlp_message_gate.forget_gate_proj", LoraTarget::CtrlForget, 3, GATE_RANK, HIDDEN},
    {"q_message_gate.message_gate_proj", LoraTarget::CtrlGain, 0, GATE_RANK, HIDDEN},
    {"k_message_gate.message_gate_proj", LoraTarget::CtrlGain, 1, GATE_RANK, HIDDEN},
    {"v_message_gate.message_gate_proj", LoraTarget::CtrlGain, 2, GATE_RANK, HIDDEN},
    {"mlp_message_gate.message_gate_proj", LoraTarget::CtrlGain, 3, GATE_RANK, HIDDEN},
};

bool layer_allows(LoraTarget t, int layer) {
    if (t == LoraTarget::KTaps || t == LoraTarget::VTaps) return is_global_layer(layer);
    if (t == LoraTarget::CtrlDown || t == LoraTarget::CtrlForget || t == LoraTarget::CtrlGain) {
        return layer >= LOOP_START && layer < LOOP_END;
    }
    return true;
}

struct RawTensor {
    std::vector<long long> shape;
    const uint16_t* data = nullptr;
};

} // namespace

bool lora_read_adapter(const std::string& dir, LoraAdapterData* out, std::string* err) {
    out->rank = 0;
    out->alpha = 0.0f;
    out->scale = 0.0f;
    out->file.clear();
    out->converted.clear();
    out->pairs.clear();

    const int dir_fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir_fd < 0) {
        *err = "cannot open adapter directory " + dir;
        return false;
    }
    struct DirFdGuard {
        int fd;
        ~DirFdGuard() { if (fd >= 0) ::close(fd); }
    } dir_guard{dir_fd};

    std::vector<uint8_t> cfg_bytes;
    if (!read_file_at(dir_fd, "adapter_config.json", &cfg_bytes, 1u << 20)) {
        *err = "cannot read " + dir + "/adapter_config.json";
        return false;
    }
    const std::string_view cfg(reinterpret_cast<const char*>(cfg_bytes.data()), cfg_bytes.size());
    std::map<std::string, std::string_view> c;
    if (!scan_object(cfg, &c)) { *err = "adapter_config.json is not a JSON object"; return false; }
    auto val = [&](const char* k) -> std::string_view { auto it = c.find(k); return it == c.end() ? std::string_view{} : it->second; };
    if (val("peft_type") != "\"LORA\"") { *err = "peft_type must be LORA"; return false; }
    if (val("use_dora") == "true") { *err = "DoRA adapters are not supported"; return false; }
    if (!is_empty_json(val("rank_pattern")) || !is_empty_json(val("alpha_pattern"))) {
        *err = "rank_pattern/alpha_pattern are not supported"; return false;
    }
    if (!is_empty_json(val("modules_to_save"))) { *err = "modules_to_save is not supported"; return false; }
    if (!is_empty_json(val("target_parameters"))) { *err = "target_parameters (expert LoRA) is not supported"; return false; }
    if (val("fan_in_fan_out") == "true") { *err = "fan_in_fan_out adapters are not supported"; return false; }
    const std::string r_str(val("r"));
    char* r_end = nullptr;
    errno = 0;
    const long rank_l = std::strtol(r_str.c_str(), &r_end, 10);
    if (r_str.empty() || errno != 0 || r_end != r_str.c_str() + r_str.size() || rank_l < 1 || rank_l > 64) {
        *err = "adapter_config.json needs integer r in 1..64";
        return false;
    }
    const int rank = static_cast<int>(rank_l);

    const std::string a_str(val("lora_alpha"));
    char* a_end = nullptr;
    errno = 0;
    const float alpha = std::strtof(a_str.c_str(), &a_end);
    if (a_str.empty() || errno != 0 || a_end != a_str.c_str() + a_str.size() || !std::isfinite(alpha) || !(alpha > 0.0f)) {
        *err = "adapter_config.json needs finite positive lora_alpha";
        return false;
    }
    const bool rslora = (val("use_rslora") == "true");
    out->rank = rank;
    out->alpha = alpha;
    out->scale = rslora ? alpha / std::sqrt(static_cast<float>(rank)) : alpha / static_cast<float>(rank);

    if (!read_file_at(dir_fd, "adapter_model.safetensors", &out->file, size_t(512) << 20)) {
        *err = "cannot read " + dir + "/adapter_model.safetensors";
        return false;
    }
    const std::vector<uint8_t>& f = out->file;
    if (f.size() < 8) { *err = "adapter_model.safetensors is truncated"; return false; }
    uint64_t hlen = 0;
    std::memcpy(&hlen, f.data(), 8);
    if (hlen > f.size() - 8 || hlen > (16u << 20)) { *err = "adapter_model.safetensors has a bad header"; return false; }
    const std::string_view header(reinterpret_cast<const char*>(f.data() + 8), hlen);
    const size_t data_base = 8 + hlen;
    std::map<std::string, std::string_view> h;
    if (!scan_object(header, &h)) { *err = "adapter_model.safetensors header is not JSON"; return false; }

    // Group tensors by module key: <module path> -> {A, B}.
    std::map<std::string, std::pair<RawTensor, RawTensor>> mods;
    for (const auto& [name, raw] : h) {
        if (name == "__metadata__") continue;
        std::map<std::string, std::string_view> t;
        if (!scan_object(raw, &t)) { *err = "bad tensor entry " + name; return false; }
        const bool is_f32 = (t["dtype"] == "\"F32\"");
        if (t["dtype"] != "\"BF16\"" && !is_f32) { *err = name + ": only BF16 and F32 tensors are supported"; return false; }
        RawTensor rt;
        std::vector<long long> offs;
        if (!parse_int_list(t["shape"], &rt.shape) || rt.shape.size() != 2 ||
            !parse_int_list(t["data_offsets"], &offs) || offs.size() != 2) {
            *err = name + ": bad shape or data_offsets"; return false;
        }
        if (rt.shape[0] <= 0 || rt.shape[1] <= 0 || offs[0] < 0 || offs[1] < offs[0]) {
            *err = name + ": data out of range"; return false;
        }
        const uint64_t d0 = static_cast<uint64_t>(rt.shape[0]);
        const uint64_t d1 = static_cast<uint64_t>(rt.shape[1]);
        const uint64_t elem_bytes = is_f32 ? 4ULL : 2ULL;
        if (d0 > (UINT64_MAX / elem_bytes) / d1) {
            *err = name + ": tensor shape overflow"; return false;
        }
        const uint64_t elems = d0 * d1;
        const uint64_t bytes = elems * elem_bytes;
        const uint64_t off0 = static_cast<uint64_t>(offs[0]);
        const uint64_t off1 = static_cast<uint64_t>(offs[1]);
        if (off1 - off0 != bytes || off1 > static_cast<uint64_t>(f.size() - data_base)) {
            *err = name + ": data out of range"; return false;
        }
        const uint8_t* src = f.data() + data_base + static_cast<size_t>(off0);
        if (is_f32) {
            // Round-to-nearest-even F32 -> BF16 (preserving NaNs without wrapping 0x7fffffff -> -0.0).
            std::vector<uint16_t> bf(static_cast<size_t>(elems));
            for (uint64_t i = 0; i < elems; ++i) {
                uint32_t u;
                std::memcpy(&u, src + 4 * i, 4);
                if ((u & 0x7fffffffu) > 0x7f800000u) {
                    bf[static_cast<size_t>(i)] = static_cast<uint16_t>((u >> 16) | 0x0040u);
                } else {
                    const uint32_t lsb = (u >> 16) & 1u;
                    bf[static_cast<size_t>(i)] = static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
                }
            }
            out->converted.push_back(std::move(bf));
            rt.data = out->converted.back().data();
        } else if ((reinterpret_cast<uintptr_t>(src) & 1u) != 0u) {
            std::vector<uint16_t> bf(static_cast<size_t>(elems));
            std::memcpy(bf.data(), src, static_cast<size_t>(bytes));
            out->converted.push_back(std::move(bf));
            rt.data = out->converted.back().data();
        } else {
            rt.data = reinterpret_cast<const uint16_t*>(src);
        }
        std::string key = name;
        bool is_a = false;
        for (const char* suf : {".lora_A.weight", ".lora_A.default.weight"}) {
            const size_t n = std::strlen(suf);
            if (key.size() > n && key.compare(key.size() - n, n, suf) == 0) { key.resize(key.size() - n); is_a = true; break; }
        }
        bool is_b = false;
        if (!is_a) {
            for (const char* suf : {".lora_B.weight", ".lora_B.default.weight"}) {
                const size_t n = std::strlen(suf);
                if (key.size() > n && key.compare(key.size() - n, n, suf) == 0) { key.resize(key.size() - n); is_b = true; break; }
            }
        }
        if (!is_a && !is_b) { *err = name + ": not a LoRA A/B weight"; return false; }
        (is_a ? mods[key].first : mods[key].second) = rt;
    }

    for (const auto& [key, ab] : mods) {
        const size_t lp = key.find("layers.");
        if (lp == std::string::npos) { *err = key + ": unsupported module (not in a decoder layer)"; return false; }
        char* end = nullptr;
        const long layer = std::strtol(key.c_str() + lp + 7, &end, 10);
        if (end == key.c_str() + lp + 7 || *end != '.' || layer < 0 || layer >= NUM_LAYERS) {
            *err = key + ": bad layer index"; return false;
        }
        const std::string path(end + 1);
        const TargetSpec* spec = nullptr;
        for (const auto& ts : kTargets) {
            if (path == ts.suffix) { spec = &ts; break; }
        }
        if (!spec) { *err = key + ": unsupported LoRA target module"; return false; }
        if (!layer_allows(spec->target, static_cast<int>(layer))) { *err = key + ": module does not exist in this layer"; return false; }
        const RawTensor& a = ab.first;
        const RawTensor& b = ab.second;
        if (!a.data || !b.data) { *err = key + ": missing lora_A or lora_B"; return false; }
        if (a.shape[0] != rank || a.shape[1] != spec->in_dim || b.shape[0] != spec->out_dim || b.shape[1] != rank) {
            char buf[256];
            std::snprintf(buf, sizeof(buf), ": shapes A[%lld,%lld] B[%lld,%lld], expected A[%d,%d] B[%d,%d]",
                          a.shape[0], a.shape[1], b.shape[0], b.shape[1], rank, spec->in_dim, spec->out_dim, rank);
            *err = key + buf;
            return false;
        }
        LoraTensorPair pr;
        pr.layer = static_cast<int>(layer);
        pr.target = spec->target;
        pr.seg = spec->seg;
        pr.rank = rank;
        pr.in_dim = spec->in_dim;
        pr.out_dim = spec->out_dim;
        pr.a = a.data;
        pr.b = b.data;
        out->pairs.push_back(pr);
    }
    if (out->pairs.empty()) { *err = "adapter has no LoRA tensors"; return false; }
    return true;
}

} // namespace squid
