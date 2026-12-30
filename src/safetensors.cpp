#include "safetensors.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>

namespace squid {

namespace {

struct Span {
    size_t start;
    size_t length;
};

inline void st_skip_ws(std::string_view data, size_t& pos) {
    while (pos < data.size()) {
        const char c = data[pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos;
        else break;
    }
}

bool st_parse_raw_string(std::string_view data, size_t& pos, Span* out) {
    st_skip_ws(data, pos);
    if (pos >= data.size() || data[pos] != '"') return false;
    ++pos;
    const size_t start = pos;
    while (pos < data.size()) {
        const char c = data[pos];
        if (c == '\\') {
            if (pos + 2 > data.size()) return false;
            pos += 2;
            continue;
        }
        if (c == '"') {
            const size_t end = pos;
            ++pos;
            *out = {start, end - start};
            return true;
        }
        ++pos;
    }
    return false;
}

bool st_parse_u64(std::string_view data, size_t& pos, uint64_t* out) {
    st_skip_ws(data, pos);
    if (pos >= data.size()) return false;
    uint64_t value = 0;
    uint32_t digits = 0;
    while (pos < data.size()) {
        const char c = data[pos];
        if (c < '0' || c > '9') break;
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (value > (UINT64_MAX - d) / 10ULL) return false;
        value = value * 10ULL + d;
        ++pos;
        ++digits;
    }
    if (digits == 0) return false;
    *out = value;
    return true;
}

bool st_skip_value(std::string_view data, size_t& pos) {
    st_skip_ws(data, pos);
    if (pos >= data.size()) return false;
    const char first = data[pos];
    if (first == '"') {
        Span dummy{};
        return st_parse_raw_string(data, pos, &dummy);
    }
    if (first == '{' || first == '[') {
        constexpr uint32_t kMaxNest = 64;
        char stack[kMaxNest];
        uint32_t sp = 0;
        stack[sp++] = (first == '{') ? '}' : ']';
        ++pos;
        while (pos < data.size()) {
            const char c = data[pos];
            if (c == '"') {
                Span dummy{};
                if (!st_parse_raw_string(data, pos, &dummy)) return false;
                continue;
            }
            if (c == '{' || c == '[') {
                if (sp >= kMaxNest) return false;
                stack[sp++] = (c == '{') ? '}' : ']';
            } else if (c == '}' || c == ']') {
                if (sp == 0 || stack[sp - 1] != c) return false;
                --sp;
                ++pos;
                if (sp == 0) return true;
                continue;
            }
            ++pos;
        }
        return false;
    }
    const size_t start = pos;
    while (pos < data.size()) {
        const char c = data[pos];
        if (c == ',' || c == '}' || c == ']' || c == ' ' || c == '\t' || c == '\n' || c == '\r') break;
        ++pos;
    }
    return pos > start;
}

} // namespace

bool SafetensorsFile::open_file(const char* path_z) {
    SQUID_ASSERT(mapped_ptr == nullptr);
    SQUID_ASSERT(file_descriptor < 0);

    int fd = ::open(path_z, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;

    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 8) {
        ::close(fd);
        return false;
    }
    const uint64_t fbytes = static_cast<uint64_t>(st.st_size);
    void* raw = ::mmap(nullptr, static_cast<size_t>(fbytes), PROT_READ, MAP_PRIVATE, fd, 0);
    if (raw == MAP_FAILED) {
        ::close(fd);
        return false;
    }
    (void)::madvise(raw, static_cast<size_t>(fbytes), MADV_SEQUENTIAL);

    const auto* base = static_cast<const uint8_t*>(raw);
    uint64_t hlen = 0;
    std::memcpy(&hlen, base, sizeof(uint64_t));
    if (hlen == 0 || hlen > SAFETENSORS_HEADER_MAX || hlen > fbytes - 8) {
        ::munmap(raw, static_cast<size_t>(fbytes));
        ::close(fd);
        return false;
    }

    file_descriptor = fd;
    mapped_ptr = base;
    file_bytes = fbytes;
    header_bytes = hlen;
    data_base_offset = 8 + hlen;
    tensor_count = 0;
    for (uint32_t i = 0; i < SAFETENSORS_HASH_SLOTS; ++i) hash_table[i] = kEmptySlot;

    if (!parse_header(std::string_view(reinterpret_cast<const char*>(base + 8), static_cast<size_t>(hlen))) ||
        tensor_count == 0) {
        close_file();
        return false;
    }
    return true;
}

void SafetensorsFile::close_file() {
    if (mapped_ptr) {
        SQUID_ASSERT(file_bytes > 0);
        ::munmap(const_cast<uint8_t*>(mapped_ptr), static_cast<size_t>(file_bytes));
        mapped_ptr = nullptr;
    }
    if (file_descriptor >= 0) {
        // Do NOT call posix_fadvise(POSIX_FADV_DONTNEED): evicting the 30 GB model from
        // the OS page cache regresses warm startup from ~2.1s to ~20s.
        ::close(file_descriptor);
        file_descriptor = -1;
    }
    file_bytes = 0;
    data_base_offset = 0;
    header_bytes = 0;
    tensor_count = 0;
}

const TensorInfo* SafetensorsFile::lookup_optional(std::string_view name) const {
    SQUID_ASSERT(mapped_ptr != nullptr);
    SQUID_ASSERT(!name.empty());
    const std::string_view header(reinterpret_cast<const char*>(mapped_ptr + 8), static_cast<size_t>(header_bytes));
    const uint64_t hash = hash_bytes_u64(name);
    const uint32_t mask = SAFETENSORS_HASH_SLOTS - 1;
    uint32_t slot = static_cast<uint32_t>(hash & mask);

    for (uint32_t probe = 0; probe < SAFETENSORS_HASH_SLOTS; ++probe) {
        const uint16_t idx = hash_table[slot];
        if (idx == kEmptySlot) break;
        SQUID_ASSERT(idx < tensor_count);
        const TensorInfo& info = tensors[idx];
        if (header.substr(info.name_offset, info.name_length) == name) {
            return &info;
        }
        slot = (slot + 1) & mask;
    }
    return nullptr;
}

const TensorInfo* SafetensorsFile::lookup(std::string_view name) const {
    if (const TensorInfo* info = lookup_optional(name)) return info;
    fprintf(stderr, "[safetensors] Missing tensor: %.*s\n", static_cast<int>(name.size()), name.data());
    std::abort();
}

bool SafetensorsFile::insert_tensor(std::string_view header, const TensorInfo& info) {
    if (tensor_count >= SAFETENSORS_MAX_TENSORS || info.name_length == 0) return false;

    const std::string_view name = header.substr(info.name_offset, info.name_length);
    const uint32_t mask = SAFETENSORS_HASH_SLOTS - 1;
    uint32_t slot = static_cast<uint32_t>(hash_bytes_u64(name) & mask);
    for (uint32_t probe = 0; probe < SAFETENSORS_HASH_SLOTS; ++probe) {
        const uint16_t existing = hash_table[slot];
        if (existing == kEmptySlot) {
            const uint16_t idx = static_cast<uint16_t>(tensor_count);
            tensors[idx] = info;
            tensor_count += 1;
            hash_table[slot] = idx;
            return true;
        }
        const TensorInfo& prev = tensors[existing];
        if (header.substr(prev.name_offset, prev.name_length) == name) {
            return false;
        }
        slot = (slot + 1) & mask;
    }
    return false;
}

bool SafetensorsFile::parse_header(std::string_view header) {
    if (header.size() < 2) return false;
    size_t pos = 0;
    st_skip_ws(header, pos);
    if (pos >= header.size() || header[pos] != '{') return false;
    ++pos;

    bool closed = false;
    st_skip_ws(header, pos);
    if (pos < header.size() && header[pos] == '}') {
        closed = true;
        ++pos;
    }

    const uint32_t max_entries = SAFETENSORS_MAX_TENSORS + 16;
    for (uint32_t entry_iter = 0; !closed && pos < header.size() && entry_iter < max_entries; ++entry_iter) {
        Span key_span{};
        if (!st_parse_raw_string(header, pos, &key_span)) return false;
        st_skip_ws(header, pos);
        if (pos >= header.size() || header[pos] != ':') return false;
        ++pos;
        st_skip_ws(header, pos);

        const std::string_view key_name = header.substr(key_span.start, key_span.length);
        if (key_name == "__metadata__") {
            if (!st_skip_value(header, pos)) return false;
        } else {
            if (key_span.length == 0 || key_span.length > UINT16_MAX || key_span.start > UINT32_MAX) {
                return false;
            }
            if (pos >= header.size() || header[pos] != '{') return false;
            ++pos;
            uint64_t start_off = 0;
            uint64_t end_off = 0;
            bool saw_offsets = false;
            TensorDtype dtype = TensorDtype::Other;
            bool obj_closed = false;

            st_skip_ws(header, pos);
            if (pos < header.size() && header[pos] == '}') {
                obj_closed = true;
                ++pos;
            }

            for (uint32_t field_iter = 0; !obj_closed && pos < header.size() && field_iter < 32; ++field_iter) {
                Span fk_span{};
                if (!st_parse_raw_string(header, pos, &fk_span)) return false;
                const std::string_view fk_name = header.substr(fk_span.start, fk_span.length);
                st_skip_ws(header, pos);
                if (pos >= header.size() || header[pos] != ':') return false;
                ++pos;
                st_skip_ws(header, pos);

                if (fk_name == "data_offsets") {
                    if (pos >= header.size() || header[pos] != '[') return false;
                    ++pos;
                    if (!st_parse_u64(header, pos, &start_off)) return false;
                    st_skip_ws(header, pos);
                    if (pos >= header.size() || header[pos] != ',') return false;
                    ++pos;
                    if (!st_parse_u64(header, pos, &end_off)) return false;
                    st_skip_ws(header, pos);
                    if (pos >= header.size() || header[pos] != ']') return false;
                    ++pos;
                    saw_offsets = true;
                } else if (fk_name == "dtype") {
                    Span dt_span{};
                    if (!st_parse_raw_string(header, pos, &dt_span)) return false;
                    const std::string_view dt = header.substr(dt_span.start, dt_span.length);
                    if (dt == "BF16") dtype = TensorDtype::BF16;
                    else if (dt == "F32") dtype = TensorDtype::F32;
                    else if (dt == "U8") dtype = TensorDtype::U8;
                    else if (dt == "F8_E4M3") dtype = TensorDtype::F8_E4M3;
                    else if (dt == "F16") dtype = TensorDtype::F16;
                } else {
                    if (!st_skip_value(header, pos)) return false;
                }
                st_skip_ws(header, pos);
                if (pos < header.size() && header[pos] == ',') {
                    ++pos;
                } else if (pos < header.size() && header[pos] == '}') {
                    obj_closed = true;
                    ++pos;
                } else {
                    return false;
                }
            }

            if (!obj_closed || !saw_offsets || end_off < start_off) return false;
            if (data_base_offset > file_bytes || end_off > file_bytes - data_base_offset) return false;

            TensorInfo info;
            info.name_offset = static_cast<uint32_t>(key_span.start);
            info.name_length = static_cast<uint16_t>(key_span.length);
            info.data_offset = start_off;
            info.byte_length = end_off - start_off;
            info.dtype = dtype;
            if (!insert_tensor(header, info)) return false;
        }

        st_skip_ws(header, pos);
        if (pos < header.size() && header[pos] == ',') {
            ++pos;
        } else if (pos < header.size() && header[pos] == '}') {
            closed = true;
            ++pos;
        } else {
            return false;
        }
    }
    if (!closed) return false;
    st_skip_ws(header, pos);
    return pos == header.size();
}

} // namespace squid
