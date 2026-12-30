#include "json_constraint.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace squid {

namespace {

// ---------------------------------------------------------------------------------------------
// Minimal JSON DOM, used only to read the schema.
// ---------------------------------------------------------------------------------------------
struct Keywords;
struct JVal {
    enum Type : uint8_t { Null, Bool, Num, Str, Arr, Obj } t = Null;
    // Set by index(): number, string length in code points, and a hash of the value
    // (equal for equal values, whatever their number format and key order).
    double num = 0.0;
    uint32_t chars = 0;
    uint64_t hash = 0;
    std::string s;  // decoded string, raw number text, or "true"/"false"
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;
    mutable std::vector<uint32_t> order;        // objects of some size: by key; enum lists: by hash
    mutable const Keywords* keywords = nullptr; // see Compiler::kw()

    const JVal* get(std::string_view k) const {
        if (t != Obj) return nullptr;
        if (order.empty()) {
            for (const auto& kv : obj) if (kv.first == k) return &kv.second;
            return nullptr;
        }
        const auto it = std::lower_bound(order.begin(), order.end(), k,
                                         [&](uint32_t i, std::string_view key) { return obj[i].first < key; });
        return it != order.end() && obj[*it].first == k ? &obj[*it].second : nullptr;
    }

    static uint64_t mix(uint64_t h, uint64_t x) {
        h = (h ^ x) * 0x9E3779B97F4A7C15ULL;
        return h ^ (h >> 32);
    }
    static uint64_t hash_text(std::string_view x) {
        uint64_t h = x.size(), w = 0;
        for (; x.size() >= 8; x.remove_prefix(8)) { std::memcpy(&w, x.data(), 8); h = mix(h, w); }
        w = 0;
        std::memcpy(&w, x.data(), x.size());
        return mix(h, w);
    }
    // Called once, on the finished tree.
    void index() {
        hash = mix(static_cast<uint64_t>(t) + 1, 0);
        switch (t) {
            case Null: break;
            case Bool: hash = mix(hash, s == "true"); break;
            case Num: {
                num = std::strtod(s.c_str(), nullptr) + 0.0;  // no negative zero
                uint64_t bits = 0;
                std::memcpy(&bits, &num, 8);
                hash = mix(hash, bits);
                break;
            }
            case Str:
                for (const char ch : s) if ((static_cast<uint8_t>(ch) & 0xC0) != 0x80) ++chars;
                hash = mix(hash, hash_text(s));
                break;
            case Arr:
                for (JVal& e : arr) { e.index(); hash = mix(hash, e.hash); }
                break;
            case Obj: {
                uint64_t sum = obj.size();
                for (auto& kv : obj) { kv.second.index(); sum += mix(hash_text(kv.first), kv.second.hash); }
                hash = mix(hash, sum);
                if (obj.size() > 8) {
                    order.resize(obj.size());
                    for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
                    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                        const int d = obj[a].first.compare(obj[b].first);
                        return d ? d < 0 : a < b;
                    });
                }
                break;
            }
        }
    }
};

struct JParser {
    static constexpr uint32_t kMaxVals = 65536;
    static constexpr size_t kMaxStrBytes = 1024 * 1024;
    std::string_view in;
    size_t p = 0;
    uint32_t val_count = 0;
    const char* why = "schema is not valid JSON";

    // The whole text as one value, indexed.
    bool parse(JVal& v) {
        if (!val(v, 0)) return false;
        ws();
        if (p != in.size()) { why = "schema has trailing characters"; return false; }
        v.index();
        return true;
    }

    void ws() { while (p < in.size() && (in[p] == ' ' || in[p] == '\t' || in[p] == '\n' || in[p] == '\r')) ++p; }

    static void put_utf8(std::string& o, uint32_t cp) {
        if (cp < 0x80) o.push_back(static_cast<char>(cp));
        else if (cp < 0x800) { o.push_back(static_cast<char>(0xC0 | (cp >> 6))); o.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
        else if (cp < 0x10000) { o.push_back(static_cast<char>(0xE0 | (cp >> 12))); o.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F))); o.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
        else { o.push_back(static_cast<char>(0xF0 | (cp >> 18))); o.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F))); o.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F))); o.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
    }
    bool hex4(uint32_t* out) {
        if (p + 4 > in.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = in[p++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        *out = v;
        return true;
    }
    bool str(std::string& o) {
        if (p >= in.size() || in[p] != '"') return false;
        ++p;
        while (p < in.size()) {
            const char c = in[p++];
            if (c == '"') return true;
            if (static_cast<uint8_t>(c) < 0x20) return false;
            if (o.size() >= kMaxStrBytes) { why = "schema has a string longer than 1 MiB"; return false; }
            if (c != '\\') { o.push_back(c); continue; }
            if (p >= in.size()) return false;
            const char e = in[p++];
            switch (e) {
                case '"': o.push_back('"'); break;
                case '\\': o.push_back('\\'); break;
                case '/': o.push_back('/'); break;
                case 'b': o.push_back('\b'); break;
                case 'f': o.push_back('\f'); break;
                case 'n': o.push_back('\n'); break;
                case 'r': o.push_back('\r'); break;
                case 't': o.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!hex4(&cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (p + 6 > in.size() || in[p] != '\\' || in[p + 1] != 'u') return false;
                        p += 2;
                        uint32_t lo = 0;
                        if (!hex4(&lo) || lo < 0xDC00 || lo > 0xDFFF) return false;
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        return false;
                    }
                    put_utf8(o, cp);
                    break;
                }
                default: return false;
            }
        }
        return false;
    }
    bool val(JVal& v, int depth) {
        if (depth > 64) { why = "schema is nested more than 64 levels deep"; return false; }
        if (++val_count > kMaxVals) { why = "schema has more than 65536 values"; return false; }
        ws();
        if (p >= in.size()) return false;
        const char c = in[p];
        if (c == '{') {
            v.t = JVal::Obj; ++p; ws();
            if (p < in.size() && in[p] == '}') { ++p; return true; }
            for (;;) {
                ws();
                std::string k;
                if (!str(k)) return false;
                ws();
                if (p >= in.size() || in[p] != ':') return false;
                ++p;
                JVal child;
                if (!val(child, depth + 1)) return false;
                v.obj.emplace_back(std::move(k), std::move(child));
                ws();
                if (p < in.size() && in[p] == ',') { ++p; continue; }
                if (p < in.size() && in[p] == '}') { ++p; return true; }
                return false;
            }
        }
        if (c == '[') {
            v.t = JVal::Arr; ++p; ws();
            if (p < in.size() && in[p] == ']') { ++p; return true; }
            for (;;) {
                JVal child;
                if (!val(child, depth + 1)) return false;
                v.arr.push_back(std::move(child));
                ws();
                if (p < in.size() && in[p] == ',') { ++p; continue; }
                if (p < in.size() && in[p] == ']') { ++p; return true; }
                return false;
            }
        }
        if (c == '"') { v.t = JVal::Str; return str(v.s); }
        if (in.substr(p, 4) == "true") { v.t = JVal::Bool; v.s = "true"; p += 4; return true; }
        if (in.substr(p, 5) == "false") { v.t = JVal::Bool; v.s = "false"; p += 5; return true; }
        if (in.substr(p, 4) == "null") { v.t = JVal::Null; p += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const size_t st = p;
            if (in[p] == '-') ++p;
            if (p >= in.size()) return false;
            if (in[p] == '0') {
                ++p;
            } else if (in[p] >= '1' && in[p] <= '9') {
                while (p < in.size() && in[p] >= '0' && in[p] <= '9') ++p;
            } else {
                return false;
            }
            if (p < in.size() && in[p] == '.') {
                ++p;
                if (p >= in.size() || in[p] < '0' || in[p] > '9') return false;
                while (p < in.size() && in[p] >= '0' && in[p] <= '9') ++p;
            }
            if (p < in.size() && (in[p] == 'e' || in[p] == 'E')) {
                ++p;
                if (p < in.size() && (in[p] == '+' || in[p] == '-')) ++p;
                if (p >= in.size() || in[p] < '0' || in[p] > '9') return false;
                while (p < in.size() && in[p] >= '0' && in[p] <= '9') ++p;
            }
            v.t = JVal::Num; v.s = std::string(in.substr(st, p - st));
            return true;
        }
        return false;
    }
};

std::string encode_json_string(std::string_view s) {
    std::string o;
    o.reserve(s.size() + 2);
    o.push_back('"');
    for (const char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            default:
                if (c < 0x20) {
                    static const char* kHex = "0123456789abcdef";
                    o += "\\u00";
                    o.push_back(kHex[c >> 4]);
                    o.push_back(kHex[c & 15]);
                } else {
                    o.push_back(ch);
                }
        }
    }
    o.push_back('"');
    return o;
}

uint8_t type_bits(std::string_view t) {
    if (t == "object") return kJsObj;
    if (t == "array") return kJsArr;
    if (t == "string") return kJsStr;
    if (t == "integer") return kJsInt;
    if (t == "number") return kJsNum;
    if (t == "boolean") return kJsBool;
    if (t == "null") return kJsNull;
    return 0;
}

void serialize(const JVal& v, std::string& out) {
    switch (v.t) {
        case JVal::Str: out += encode_json_string(v.s); return;
        case JVal::Num: case JVal::Bool: out += v.s; return;
        case JVal::Null: out += "null"; return;
        case JVal::Arr: {
            out.push_back('[');
            for (size_t i = 0; i < v.arr.size(); ++i) { if (i) out.push_back(','); serialize(v.arr[i], out); }
            out.push_back(']');
            return;
        }
        case JVal::Obj: {
            out.push_back('{');
            for (size_t i = 0; i < v.obj.size(); ++i) {
                if (i) out.push_back(',');
                out += encode_json_string(v.obj[i].first);
                out.push_back(':');
                serialize(v.obj[i].second, out);
            }
            out.push_back('}');
            return;
        }
    }
}

bool same_value(const JVal& a, const JVal& b) { return a.t == b.t && a.hash == b.hash; }

bool is_false(const JVal& v) { return v.t == JVal::Bool && v.s == "false"; }
bool is_true(const JVal& v) { return v.t == JVal::Bool && v.s == "true"; }

// The keywords of one schema object, looked up once.
enum Kw : uint8_t {
    kwType, kwNullable, kwProperties, kwRequired, kwAdditionalProps, kwUnevaluatedProps, kwPatternProps, kwItems,
    kwPrefixItems, kwAdditionalItems, kwUnevaluatedItems, kwMinItems, kwMaxItems, kwMinLength, kwMaxLength, kwEnum,
    kwConst, kwConstraints,  // those above constrain by themselves
    kwAllOf = kwConstraints, kwAnyOf, kwOneOf, kwRef, kwNot,
    kwUnsupported, kwIf = kwUnsupported, kwDepSchemas, kwDepRequired, kwDependencies, kwDynamicRef, kwRecursiveRef, kwCount
};
constexpr const char* kKeywordNames[kwCount] = {
    "type", "nullable", "properties", "required", "additionalProperties", "unevaluatedProperties", "patternProperties", "items",
    "prefixItems", "additionalItems", "unevaluatedItems", "minItems", "maxItems", "minLength", "maxLength", "enum",
    "const", "allOf", "anyOf", "oneOf", "$ref", "not",
    "if", "dependentSchemas", "dependentRequired", "dependencies", "$dynamicRef", "$recursiveRef",
};
struct Keywords {
    const JVal* k[kwCount] = {};
    const JVal* ref = nullptr;         // target of $ref
    // Types the schema allows by its own type/nullable keywords (kJsAllTypes if it does not say).
    // "number" includes integers. Unknown type names are ignored.
    uint8_t types = kJsAllTypes;
    bool constrains = false;
    bool never = false;                // "not" of something that is always true
    uint32_t min_items = 0, max_items = UINT32_MAX, min_len = 0, max_len = UINT32_MAX;

    const JVal* operator[](Kw w) const { return k[w]; }
    const JVal* list(Kw w) const { return k[w] && k[w]->t == JVal::Arr && !k[w]->arr.empty() ? k[w] : nullptr; }
    const JVal* object(Kw w) const { return k[w] && k[w]->t == JVal::Obj ? k[w] : nullptr; }
};

uint32_t to_u32(const JVal* x, uint32_t dflt) {
    if (!x || x->t != JVal::Num || !(x->num >= 0.0)) return dflt;
    return (x->num >= 4294967295.0) ? UINT32_MAX : static_cast<uint32_t>(x->num);
}

// For messages: long text cut between two characters.
std::string shorten(std::string_view s) {
    size_t n = std::min<size_t>(s.size(), 200);
    while (n < s.size() && n > 0 && (static_cast<uint8_t>(s[n]) & 0xC0) == 0x80) --n;
    return std::string(s.substr(0, n)) + (n < s.size() ? "..." : "");
}

// A schema is compiled as a conjunction of schema objects: $ref, allOf and the chosen member of
// each anyOf/oneOf just add members to the set. expand() turns a conjunction into the list of its
// union-free alternatives; plain() merges one of those into a node.
//
// Reading the text is linear in its size. Everything after that is paid from two budgets, because
// references and combinations can repeat any part of the schema any number of times: work (one unit
// is a few ns) and bytes of nodes. Each loop over parts of the schema must spend() or charge() for
// its iterations. When a budget is used up, or a node needs too many combinations, strict mode
// fails; lenient mode reduces that node (all nodes not yet compiled) to its type.
struct Compiler {
    static constexpr uint64_t kBaseWork = 20'000'000;          // plus the size of the text
    static constexpr uint64_t kBaseBytes = 16u * 1024 * 1024;  // plus kBytesPerByte times that
    static constexpr uint64_t kBytesPerByte = 4;
    static constexpr size_t kMaxNodes = 65536;                 // of all tools together
    static constexpr size_t kMaxExpanded = 4096;     // alternatives of one union before merging
    static constexpr size_t kMaxExpandedRefs = 1u << 20;       // and their members in total
    static constexpr uint32_t kMaxSteps = 200000;    // expansion steps of one node
    static constexpr size_t kMaxChain = 2000;        // $ref / allOf members in one conjunction
    static constexpr int kMaxRelax = 8;
    static constexpr const char* kTooManyCombinations = "schema has too many combinations of alternatives";
    using Conj = std::vector<const JVal*>;

    JsonSchema& sch;
    const JVal& doc;
    const bool strict;
    std::vector<std::string>& warnings;
    uint64_t& work_left;
    uint64_t& bytes_left;
    const int max_depth;
    const int no_fit;
    std::string prefix;        // of the warnings
    std::string err;
    bool over = false;         // a budget is used up
    bool node_limit = false;   // expand(): too many combinations
    bool ignore_unions = false;
    uint32_t steps = 0;        // expand(), this node
    size_t out_refs = 0;
    JVal object_schema;        // {"type":"object"}
    std::deque<Keywords> keywords;
    std::unordered_map<std::string, const JVal*> anchors;
    bool have_anchors = false;
    std::map<Conj, int32_t> memo;        // conjunction as written -> node
    std::map<Conj, int32_t> plain_memo;  // union-free conjunction -> node
    std::deque<std::pair<Conj, int32_t>> todo;  // first in, first out: a used-up budget costs the deepest parts

    Compiler(JsonSchema& s, const JVal& d, bool strict_mode, std::vector<std::string>& warn, uint64_t& work, uint64_t& bytes,
             int max_depth_limit = JsonMatcher::kMaxDepth)
        : sch(s), doc(d), strict(strict_mode), warnings(warn), work_left(work), bytes_left(bytes),
          max_depth(max_depth_limit), no_fit(max_depth_limit + 1) {
        JVal ty;
        ty.t = JVal::Str;
        ty.s = "object";
        object_schema.t = JVal::Obj;
        object_schema.obj.emplace_back("type", std::move(ty));
        object_schema.index();
    }

    void fail(std::string m) { if (err.empty()) err = std::move(m); }
    // Something that cannot be enforced: fatal, or left out with a warning.
    void drop(const std::string& m) {
        if (strict) { fail(m); return; }
        if (warnings.size() >= JsonSchema::kMaxWarnings) return;
        std::string w = prefix + m;
        if (std::find(warnings.begin(), warnings.end(), w) == warnings.end()) warnings.push_back(std::move(w));
    }
    bool stop() const { return over || !err.empty(); }

    bool exhausted() {
        if (!over) drop(strict ? "schema is too large or too complex" : "schema is too large or too complex: only types are enforced in parts of it");
        over = true;
        return false;
    }
    bool take(uint64_t& left, uint64_t n) {
        if (over) return false;
        if (n > left) { left = 0; return exhausted(); }
        left -= n;
        return true;
    }
    bool spend(uint64_t n) { return take(work_left, n); }
    // Merged property tables and literals can be much larger than the schema text.
    bool charge(uint64_t n) { return take(bytes_left, n); }

    int32_t new_node() {
        if (sch.nodes.size() >= kMaxNodes) { exhausted(); return kJsAnyNode; }
        sch.nodes.emplace_back();
        return static_cast<int32_t>(sch.nodes.size() - 1);
    }
    JsonSchemaNode& node(int32_t i) { return sch.nodes[static_cast<size_t>(i)]; }

    const Keywords& kw(const JVal& v) {
        if (v.keywords) return *v.keywords;
        static const std::unordered_map<std::string_view, uint8_t> kNames = [] {
            std::unordered_map<std::string_view, uint8_t> m;
            for (uint8_t i = 0; i < kwCount; ++i) m.emplace(kKeywordNames[i], i);
            return m;
        }();
        Keywords& k = keywords.emplace_back();
        v.keywords = &k;
        for (const auto& kv : v.obj) {
            if (kv.first.size() > 21) continue;
            const auto it = kNames.find(kv.first);
            if (it == kNames.end() || k.k[it->second]) continue;
            k.k[it->second] = &kv.second;
            k.constrains |= it->second < kwConstraints;
        }
        uint8_t types = 0;
        if (const JVal* t = k[kwType]) {
            if (t->t == JVal::Str) types = type_bits(t->s);
            else for (const JVal& e : t->arr) if (e.t == JVal::Str) types |= type_bits(e.s);
        }
        if (types) {
            if (k[kwNullable] && is_true(*k[kwNullable])) types |= kJsNull;
            if (types & kJsNum) types |= kJsInt;
            k.types = types;
        }
        k.min_items = to_u32(k[kwMinItems], 0);
        k.max_items = to_u32(k[kwMaxItems], UINT32_MAX);
        k.min_len = to_u32(k[kwMinLength], 0);
        k.max_len = to_u32(k[kwMaxLength], UINT32_MAX);
        if (const JVal* e = k.list(kwEnum); e && e->arr.size() > 8 && e->order.empty()) {
            e->order.resize(e->arr.size());
            for (uint32_t i = 0; i < e->order.size(); ++i) e->order[i] = i;
            std::sort(e->order.begin(), e->order.end(), [e](uint32_t a, uint32_t b) { return e->arr[a].hash < e->arr[b].hash; });
        }
        // What cannot be enforced counts as absent from here on.
        for (int i = kwUnsupported; i < kwCount; ++i) {
            if (k.k[i]) drop(std::string("schema keyword '") + kKeywordNames[i] + "' is not supported");
        }
        if (const JVal* n = k[kwNot]) {
            if (is_true(*n) || (n->t == JVal::Obj && n->obj.empty())) k.never = true;
            else if (!is_false(*n)) drop("schema keyword 'not' is only supported with a boolean or empty schema");
        }
        if (const JVal* r = k[kwRef]; r && r->t == JVal::Str) {
            k.ref = lookup(r->s);
            if (!k.ref) drop("cannot resolve $ref '" + shorten(r->s) + "'");
        }
        return k;
    }

    static bool in_enum(const JVal& x, const JVal& e) {
        if (e.order.empty()) {
            for (const JVal& m : e.arr) if (same_value(x, m)) return true;
            return false;
        }
        auto it = std::lower_bound(e.order.begin(), e.order.end(), x.hash, [&](uint32_t i, uint64_t h) { return e.arr[i].hash < h; });
        for (; it != e.order.end() && e.arr[*it].hash == x.hash; ++it) if (same_value(x, e.arr[*it])) return true;
        return false;
    }

    void find_anchors(const JVal& v) {
        for (const JVal& e : v.arr) find_anchors(e);
        for (const auto& kv : v.obj) {
            const std::string& s = kv.second.s;
            if (kv.second.t == JVal::Str) {
                if (kv.first == "$anchor" || kv.first == "$dynamicAnchor") anchors.emplace(s, &v);
                else if ((kv.first == "$id" || kv.first == "id") && s.size() > 1 && s[0] == '#') anchors.emplace(s.substr(1), &v);
            }
            find_anchors(kv.second);
        }
    }

    // "#", "#/a/b" (a JSON pointer into this document, percent-decoded) or "#anchor", also after
    // the document's own $id.
    const JVal* lookup(std::string_view ref) {
        if (const JVal* id = doc.get("$id"); id && id->t == JVal::Str && !id->s.empty() && ref.substr(0, id->s.size()) == id->s) {
            const std::string_view tail = ref.substr(id->s.size());
            if (tail.empty()) return &doc;
            if (tail[0] == '#') ref = tail;
        }
        if (ref.empty() || ref[0] != '#') return nullptr;
        std::string p;
        for (size_t i = 1; i < ref.size(); ++i) {
            if (ref[i] == '%' && i + 2 < ref.size() && is_hex_char(ref[i + 1]) && is_hex_char(ref[i + 2])) {
                p.push_back(static_cast<char>(std::strtoul(std::string(ref.substr(i + 1, 2)).c_str(), nullptr, 16)));
                i += 2;
            } else {
                p.push_back(ref[i]);
            }
        }
        if (!p.empty() && p[0] != '/') {
            if (!have_anchors) { have_anchors = true; find_anchors(doc); }
            const auto it = anchors.find(p);
            return it == anchors.end() ? nullptr : it->second;
        }
        const JVal* v = &doc;
        size_t i = 0;
        while (i < p.size()) {
            size_t e = p.find('/', ++i);
            if (e == std::string::npos) e = p.size();
            std::string tok;
            for (size_t q = i; q < e; ++q) {
                if (p[q] == '~' && q + 1 < e && (p[q + 1] == '0' || p[q + 1] == '1')) tok.push_back(p[++q] == '0' ? '~' : '/');
                else tok.push_back(p[q]);
            }
            if (v->t == JVal::Obj) {
                v = v->get(tok);
            } else if (v->t == JVal::Arr && !tok.empty() && tok.size() < 7 &&
                       tok.find_first_not_of("0123456789") == std::string::npos) {
                const size_t n = std::strtoul(tok.c_str(), nullptr, 10);
                v = n < v->arr.size() ? &v->arr[n] : nullptr;
            } else {
                v = nullptr;
            }
            if (!v) return nullptr;
            i = e;
        }
        return v;
    }
    static bool is_hex_char(char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    }

    // Schemas still to be added to a conjunction, each with the schemas it was reached through.
    struct Path { const JVal* v; const Path* up; };
    struct Todo { Path at; const Todo* next; };

    void expand(const Todo* t, std::vector<const JVal*>& seen, Conj& acc, std::vector<Conj>& out) {
        // Members that add nothing are skipped here and not by recursion: there can be 65536.
        for (;; t = t->next) {
            if (stop() || node_limit || !spend(16 + seen.size() / 2)) return;
            if (++steps > kMaxSteps || seen.size() > kMaxChain) { node_limit = true; return; }
            if (!t) {
                out_refs += acc.size() + 8;
                if (out.size() >= kMaxExpanded || out_refs > kMaxExpandedRefs) { node_limit = true; return; }
                if (spend(acc.size())) out.push_back(acc);
                return;
            }
            const JVal* v = t->at.v;
            if (is_false(*v)) return;
            if (v->t != JVal::Obj) continue;
            // Reached through itself without consuming input: that alternative adds nothing.
            for (const Path* p = t->at.up; p; p = p->up) if (p->v == v) return;
            if (std::find(seen.begin(), seen.end(), v) == seen.end()) break;
        }
        const JVal& v = *t->at.v;
        const Keywords& k = kw(v);
        if (!err.empty() || k.never) return;

        const size_t seen0 = seen.size(), acc0 = acc.size();
        seen.push_back(&v);
        if (k.constrains) acc.push_back(&v);

        const Todo* next = t->next;
        std::deque<Todo> added;
        if (const JVal* a = k.list(kwAllOf)) {
            if (!spend(4 * a->arr.size())) return;
            for (size_t i = a->arr.size(); i-- > 0;) {
                added.push_back({{&a->arr[i], &t->at}, next});
                next = &added.back();
            }
        }
        if (k.ref) {
            added.push_back({{k.ref, &t->at}, next});
            next = &added.back();
        }
        const JVal* any = ignore_unions ? nullptr : k.list(kwAnyOf);
        const JVal* one = ignore_unions ? nullptr : k.list(kwOneOf);
        if (!any) std::swap(any, one);
        if (!any) {
            expand(next, seen, acc, out);
        } else {
            for (const JVal& m : any->arr) {
                if (one) {
                    for (const JVal& m2 : one->arr) {
                        const Todo t2{{&m2, &t->at}, next};
                        const Todo t1{{&m, &t->at}, &t2};
                        expand(&t1, seen, acc, out);
                        if (stop() || node_limit) return;
                    }
                } else {
                    const Todo t1{{&m, &t->at}, next};
                    expand(&t1, seen, acc, out);
                }
                if (stop() || node_limit) return;
            }
        }
        seen.resize(seen0);
        acc.resize(acc0);
    }

    static void normalize(Conj& c) {
        std::sort(c.begin(), c.end());
        c.erase(std::unique(c.begin(), c.end()), c.end());
    }

    // The node for a conjunction; its contents are filled in later by run().
    int32_t node_for(Conj c) {
        if (stop() || !spend(8 + 8 * c.size())) return kJsAnyNode;
        c.erase(std::remove_if(c.begin(), c.end(), [](const JVal* v) { return v->t != JVal::Obj && !is_false(*v); }), c.end());
        normalize(c);
        if (c.empty()) return kJsAnyNode;
        if (auto it = memo.find(c); it != memo.end()) return it->second;
        if (!charge(64 + 16 * c.size())) return kJsAnyNode;
        const int32_t idx = new_node();
        if (stop()) return kJsAnyNode;
        memo.emplace(c, idx);
        todo.emplace_back(std::move(c), idx);
        return idx;
    }

    int32_t run(Conj root_conj) {
        const size_t first = sch.nodes.size();
        const int32_t root = node_for(root_conj);
        while (!todo.empty() && err.empty()) {
            const auto [c, idx] = std::move(todo.front());
            todo.pop_front();
            if (!over) fill(c, idx);
            if (over) types_only(c, idx);
        }
        if (!err.empty()) return kJsAnyNode;
        if (root == kJsAnyNode && over) {  // nothing left even for the root node
            fail("schema is too large or too complex");
            return kJsAnyNode;
        }
        if (!prune(first, root)) {
            fail("no JSON value can satisfy the schema (or only one nested deeper than " +
                 std::to_string(max_depth) + " levels)");
        }
        return sch.resolve(root);
    }

    // What is left of a node whose constraints are too much.
    void types_only(const Conj& c, int32_t idx) {
        JsonSchemaNode n;
        for (const JVal* v : c) n.types &= is_false(*v) ? uint8_t{0} : kw(*v).types;
        node(idx) = std::move(n);
    }

    void fill(const Conj& c, int32_t idx) {
        std::deque<Todo> list;
        const Todo* head = nullptr;
        for (size_t i = c.size(); i-- > 0;) { list.push_back({{c[i], nullptr}, head}); head = &list.back(); }
        std::vector<Conj> out;
        auto expand_all = [&](bool skip_unions) {
            std::vector<const JVal*> seen;
            Conj acc;
            out.clear();
            steps = 0;
            out_refs = 0;
            node_limit = false;
            ignore_unions = skip_unions;
            expand(head, seen, acc, out);
        };
        expand_all(false);
        if (node_limit) {
            drop(strict ? kTooManyCombinations : std::string(kTooManyCombinations) + ": they are not enforced there");
            if (stop()) return;
            expand_all(true);
            if (node_limit) { types_only(c, idx); return; }
        }
        if (stop()) return;

        std::vector<int32_t> alts;
        std::unordered_set<int32_t> have;
        std::vector<std::string> lits;
        uint8_t loose = 0;        // types allowed without further constraints
        for (Conj& p : out) {
            const int32_t a = plain(std::move(p));
            if (stop()) return;
            if (a == kJsAnyNode) { node(idx).ref = kJsAnyNode; return; }
            if (have.insert(a).second) alts.push_back(a);
        }
        if (alts.size() > 1) {
            // Fold enums and unconstrained scalars together so that they do not branch the matcher.
            std::vector<int32_t> rest;
            for (const int32_t a : alts) {
                const JsonSchemaNode& n = node(a);
                if (!n.literals.empty()) {
                    size_t sz = 0;
                    for (const auto& l : n.literals) sz += l.size() + 32;
                    if (!charge(sz)) return;
                    lits.insert(lits.end(), n.literals.begin(), n.literals.end());
                } else if (!(n.types & (kJsObj | kJsArr)) && (!(n.types & kJsStr) || (n.min_len == 0 && n.max_len == UINT32_MAX))) {
                    loose |= n.types;
                } else {
                    rest.push_back(a);
                }
            }
            if (loose) {
                const int32_t a = new_node();
                if (stop()) return;
                node(a).types = loose;
                rest.push_back(a);
            }
            if (!lits.empty()) {
                const int32_t a = new_node();
                if (stop()) return;
                sort_unique(lits);
                node(a).literals = std::move(lits);
                rest.push_back(a);
            }
            alts = std::move(rest);
        }
        if (alts.size() > kJsMaxAlts) {
            drop("a schema union has more than " + std::to_string(kJsMaxAlts) + " alternatives" + (strict ? "" : ": only their types are enforced"));
            uint8_t types = 0;
            for (const int32_t a : alts) types |= node_types(node(a));
            node(idx).types = types;
            return;
        }
        JsonSchemaNode& n = node(idx);
        if (alts.empty()) n.types = 0;
        else if (alts.size() == 1) n.ref = alts[0];
        else n.alts = std::move(alts);
    }

    static uint8_t node_types(const JsonSchemaNode& n) {
        if (n.literals.empty()) return n.types;
        uint8_t t = 0;
        for (const std::string& l : n.literals) {
            switch (l[0]) {
                case '{': t |= kJsObj; break;
                case '[': t |= kJsArr; break;
                case '"': t |= kJsStr; break;
                case 't': case 'f': t |= kJsBool; break;
                case 'n': t |= kJsNull; break;
                default: t |= kJsInt | kJsNum;
            }
        }
        return t;
    }

    static void sort_unique(std::vector<std::string>& v) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
    }

    // Schema a member of the conjunction gives to a property it does not name (null: anything).
    static const JVal* other_props(const Keywords& k) {
        const JVal* pp = k.object(kwPatternProps);
        const JVal* ap = k[kwAdditionalProps] ? k[kwAdditionalProps] : k[kwUnevaluatedProps];
        if (ap && is_true(*ap)) ap = nullptr;
        if (pp && !pp->obj.empty()) {
            // Key patterns are not enforced, so any key may be one that matches.
            return (ap && is_false(*ap) && pp->obj.size() == 1) ? &pp->obj[0].second : nullptr;
        }
        return ap;
    }

    // Element schemas: those of the first elements (or null) and the schema of the rest (null: anything).
    struct Items {
        const std::vector<JVal>* first = nullptr;
        const JVal* rest = nullptr;
        const JVal* at(size_t i) const { return first && i < first->size() ? &(*first)[i] : rest; }
    };
    static Items array_items(const Keywords& k) {
        const JVal* items = k[kwItems];
        if (const JVal* p = k[kwPrefixItems]; p && p->t == JVal::Arr) return {&p->arr, items ? items : k[kwUnevaluatedItems]};
        if (items && items->t == JVal::Arr) return {&items->arr, k[kwAdditionalItems]};
        return {nullptr, items ? items : k[kwUnevaluatedItems]};
    }

    // Whether a literal from an enum satisfies a schema (same keywords as the matcher).
    // If the budget runs out the answer does not matter.
    struct Check { const JVal* x; const JVal* s; const Check* up; };
    bool valid(const JVal& x, const JVal& s, int depth, const Check* up) {
        if (is_false(s)) return false;
        if (s.t != JVal::Obj) return true;
        if (!spend(16)) return true;
        // Reached through itself for the same value: adds nothing, as in expand().
        for (const Check* p = up; p && p->x == &x; p = p->up) if (p->s == &s) return false;
        const Check at{&x, &s, up};
        if (depth > 128) { drop("schema is nested too deeply to check an enum or const value"); return true; }
        const Keywords& k = kw(s);
        if (k.never) return false;
        if (k.ref && !valid(x, *k.ref, depth + 1, &at)) return false;
        if (const JVal* a = k.list(kwAllOf)) {
            for (const JVal& m : a->arr) if (!spend(1) || !valid(x, m, depth + 1, &at)) return false;
        }
        for (const Kw w : {kwAnyOf, kwOneOf}) {
            const JVal* a = k.list(w);
            if (!a) continue;
            bool any = false;
            for (const JVal& m : a->arr) if (!spend(1) || valid(x, m, depth + 1, &at)) { any = true; break; }
            if (!any) return false;
        }
        return valid_plain(x, k, depth, &at);
    }
    // skip_enum: x is known to come from this schema's enum.
    bool valid_plain(const JVal& x, const Keywords& k, int depth, const Check* up, bool skip_enum = false) {
        uint8_t t = 0;
        switch (x.t) {
            case JVal::Null: t = kJsNull; break;
            case JVal::Bool: t = kJsBool; break;
            case JVal::Str: t = kJsStr; break;
            case JVal::Arr: t = kJsArr; break;
            case JVal::Obj: t = kJsObj; break;
            case JVal::Num: t = (x.num == std::floor(x.num)) ? (kJsInt | kJsNum) : kJsNum; break;
        }
        if (!(k.types & t)) return false;
        if (const JVal* e = k.list(kwEnum); e && !skip_enum && !in_enum(x, *e)) return false;
        if (const JVal* c = k[kwConst]; c && !same_value(x, *c)) return false;
        if (x.t == JVal::Str) return x.chars >= k.min_len && x.chars <= k.max_len;
        if (x.t == JVal::Arr) {
            if (x.arr.size() < k.min_items || x.arr.size() > k.max_items) return false;
            const Items items = array_items(k);
            if (!items.first && !items.rest) return true;
            for (size_t i = 0; i < x.arr.size(); ++i) {
                if (!spend(1)) return true;
                const JVal* m = items.at(i);
                if (m && !valid(x.arr[i], *m, depth + 1, up)) return false;
            }
        }
        if (x.t == JVal::Obj) {
            if (const JVal* rq = k.list(kwRequired)) {
                for (const JVal& r : rq->arr) {
                    if (!spend(4 + r.s.size() / 16)) return true;
                    if (r.t == JVal::Str && !x.get(r.s)) return false;
                }
            }
            const JVal* props = k.object(kwProperties);
            const JVal* other = other_props(k);
            if (!props && !other) return true;
            for (const auto& kv : x.obj) {
                if (!spend(4 + kv.first.size() / 16)) return true;
                const JVal* m = props ? props->get(kv.first) : nullptr;
                if (!m) m = other;
                if (m && !valid(kv.second, *m, depth + 1, up)) return false;
            }
        }
        return true;
    }

    // Merges a union-free conjunction into one node.
    int32_t plain(Conj c) {
        if (!spend(16 + 16 * c.size())) return kJsAnyNode;
        normalize(c);
        if (c.empty()) return kJsAnyNode;
        if (auto it = plain_memo.find(c); it != plain_memo.end()) return it->second;
        if (!charge(64 + 8 * c.size())) return kJsAnyNode;
        const int32_t idx = new_node();
        if (stop()) return kJsAnyNode;
        plain_memo.emplace(c, idx);

        JsonSchemaNode n;
        bool typed = false, has_props = false, has_items = false;
        const JVal* enums = nullptr;  // the shortest
        const JVal* konst = nullptr;
        for (const JVal* v : c) {
            const Keywords& k = kw(*v);
            if (k.types != kJsAllTypes) typed = true;
            n.types &= k.types;
            if (k[kwProperties] || k[kwRequired] || k[kwAdditionalProps] || k[kwPatternProps] || k[kwUnevaluatedProps]) has_props = true;
            if (k[kwItems] || k[kwPrefixItems]) has_items = true;
            if (const JVal* e = k.list(kwEnum); e && (!enums || e->arr.size() < enums->arr.size())) enums = e;
            if (k[kwConst] && !konst) konst = k[kwConst];
            n.min_len = std::max(n.min_len, k.min_len);
            n.max_len = std::min(n.max_len, k.max_len);
            n.min_items = std::max(n.min_items, k.min_items);
            n.max_items = std::min(n.max_items, k.max_items);
        }
        if (enums || konst) {
            auto consider = [&](const JVal& x) {
                for (const JVal* v : c) {
                    if (!spend(8)) return;
                    const Keywords& k = kw(*v);
                    if (!valid_plain(x, k, 0, nullptr, !konst && k[kwEnum] == enums)) return;
                }
                std::string s;
                serialize(x, s);
                if (charge(s.size() + 32)) n.literals.push_back(std::move(s));
            };
            if (konst) consider(*konst);
            else for (const JVal& x : enums->arr) { consider(x); if (stop()) break; }
            if (stop()) return kJsAnyNode;
            sort_unique(n.literals);
            if (n.literals.empty()) n.types = 0;
            node(idx) = std::move(n);
            return idx;
        }
        // A schema that describes an object (or array) without saying so means one.
        if (!typed) n.types = has_props ? kJsObj : has_items ? kJsArr : kJsAllTypes;
        if (n.min_len > n.max_len) n.types &= static_cast<uint8_t>(~kJsStr);
        if (n.types & kJsObj) object_keywords(c, n);
        if (n.types & kJsArr) array_keywords(c, n);
        node(idx) = std::move(n);
        return idx;
    }

    void array_keywords(const Conj& c, JsonSchemaNode& n) {
        std::vector<Items> items;
        size_t np = 0;
        for (const JVal* v : c) {
            const Items it = array_items(kw(*v));
            if (!it.first && !it.rest) continue;
            items.push_back(it);
            if (it.first) np = std::max(np, it.first->size());
        }
        Conj cj;
        for (size_t i = 0; i <= np; ++i) {
            if (!spend(items.size())) return;
            cj.clear();
            for (const Items& it : items) if (const JVal* e = it.at(i)) cj.push_back(e);
            const int32_t e = node_for(cj);
            if (i == np) n.items = e;
            else if (charge(sizeof(int32_t))) n.prefix.push_back(e);
            else return;
        }
        while (!n.prefix.empty() && n.prefix.back() == n.items) n.prefix.pop_back();
        n.prefix.shrink_to_fit();
    }

    void object_keywords(const Conj& c, JsonSchemaNode& n) {
        struct Prop { std::vector<std::pair<uint32_t, const JVal*>> by; bool required = false; };  // (member, its schema)
        std::map<std::string, Prop> props;
        struct Other { uint32_t member; const JVal* v; bool unnamed_only; };  // unevaluatedProperties sees all names
        std::vector<Other> others;
        size_t n_required = 0;
        auto prop = [&](const std::string& key) -> Prop* {
            if (!spend(8 + key.size() / 8)) return nullptr;
            const auto [it, added] = props.try_emplace(encode_json_string(key));
            return added && !charge(it->first.size() + 192) ? nullptr : &it->second;
        };
        for (uint32_t m = 0; m < c.size(); ++m) {
            const Keywords& k = kw(*c[m]);
            if (const JVal* o = other_props(k)) others.push_back({m, o, !k[kwAdditionalProps] && !k[kwPatternProps]});
            if (const JVal* p = k.object(kwProperties)) {
                for (const auto& kv : p->obj) {
                    Prop* pr = prop(kv.first);
                    if (!pr) return;
                    if (!pr->by.empty() && pr->by.back().first == m) pr->by.back().second = &kv.second;
                    else pr->by.emplace_back(m, &kv.second);
                }
            }
            if (const JVal* rq = k.list(kwRequired)) {
                for (const JVal& r : rq->arr) {
                    if (!spend(1)) return;
                    if (r.t != JVal::Str) continue;
                    Prop* pr = prop(r.s);
                    if (!pr) return;
                    if (pr->required) continue;
                    if (n_required == kJsTrackedProps) {
                        drop("a schema object has more than " + std::to_string(kJsTrackedProps) + " required properties" +
                             (strict ? "" : ": the others are optional"));
                        if (stop()) return;
                        break;
                    }
                    ++n_required;
                    pr->required = true;
                }
            }
        }
        int32_t next_req = 0;
        int32_t next_opt = static_cast<int32_t>(n_required);
        Conj cj;
        for (const auto& [key, pr] : props) {
            if (!spend(others.size() + pr.by.size())) return;
            cj.clear();
            size_t b = 0;
            for (const Other& o : others) {
                while (b < pr.by.size() && pr.by[b].first < o.member) ++b;
                const bool names_it = b < pr.by.size() && pr.by[b].first == o.member;
                if (!names_it && !(o.unnamed_only && !pr.by.empty())) cj.push_back(o.v);
            }
            for (const auto& [m, v] : pr.by) cj.push_back(v);
            n.prop_schema.push_back(node_for(cj));
            if (stop()) return;
            n.prop_keys.push_back(key);
            n.prop_hash.push_back(json_key_hash(std::string_view(key).substr(1, key.size() - 2)));
            int32_t bit = -1;
            if (pr.required) {
                bit = next_req++;
                n.required[bit >> 6] |= 1ULL << (bit & 63);
            } else if (next_opt < static_cast<int32_t>(kJsTrackedProps)) {
                bit = next_opt++;
            }
            n.prop_bit.push_back(bit);
        }
        cj.clear();
        for (const Other& o : others) cj.push_back(o.v);
        n.additional = node_for(cj);
    }

    // Computes how deep the shortest value of each node nests (least fixpoint; never, for schemas
    // that cannot be satisfied) and removes everything that cannot be completed. False if that
    // includes the root; lenient mode first tries without the parts to blame.
    bool prune(size_t first, int32_t root) {
        auto& nodes = sch.nodes;
        // Properties that must be there. A round over the nodes is thus cheap, and values at most
        // kMaxDepth deep limit the number of rounds.
        std::vector<std::vector<uint32_t>> must(nodes.size() - first);
        for (size_t i = first; i < nodes.size(); ++i) {
            JsonSchemaNode& n = nodes[i];
            n.height = n.obj_height = n.arr_height = static_cast<uint8_t>(no_fit);
            if (!(n.types & kJsObj)) continue;
            for (size_t p = 0; p < n.prop_bit.size(); ++p) {
                const int32_t bit = n.prop_bit[p];
                if (bit >= 0 && ((n.required[bit >> 6] >> (bit & 63)) & 1ULL)) must[i - first].push_back(static_cast<uint32_t>(p));
            }
        }
        auto h = [&](int32_t i) -> int { return i < 0 ? no_fit : nodes[static_cast<size_t>(i)].height; };
        auto settle = [&] {
            for (bool changed = true; changed;) {
                changed = false;
                for (size_t i = nodes.size(); i-- > first;) {
                    JsonSchemaNode& n = nodes[i];
                    if (n.height == 1 && n.obj_height == 1 && n.arr_height == 1) continue;
                    int best = no_fit;
                    if (n.ref >= 0) {
                        best = h(n.ref);
                    } else if (!n.alts.empty()) {
                        for (const int32_t a : n.alts) best = std::min(best, h(a));
                    } else if (!n.literals.empty()) {
                        best = 1;
                    } else {
                        if (n.types & (kJsStr | kJsInt | kJsNum | kJsBool | kJsNull)) best = 1;
                        if (n.types & kJsObj) {
                            int o = 1;
                            for (const uint32_t p : must[i - first]) o = std::max(o, 1 + h(n.prop_schema[p]));
                            changed |= o < n.obj_height;
                            n.obj_height = static_cast<uint8_t>(std::min(o, no_fit));
                            best = std::min<int>(best, n.obj_height);
                        }
                        if (n.types & kJsArr) {
                            int o = (n.min_items > n.max_items) ? no_fit : 1;
                            for (size_t e = 0; e < n.prefix.size() && e < n.min_items && o < no_fit; ++e) o = std::max(o, 1 + h(n.prefix[e]));
                            if (n.min_items > n.prefix.size()) o = std::max(o, 1 + h(n.items));
                            changed |= o < n.arr_height;
                            n.arr_height = static_cast<uint8_t>(std::min(o, no_fit));
                            best = std::min<int>(best, n.arr_height);
                        }
                    }
                    if (best < n.height) { n.height = static_cast<uint8_t>(best); changed = true; }
                }
            }
        };
        settle();
        if (!strict) {
            for (int round = 0; round < kMaxRelax && h(root) >= no_fit; ++round) {
                std::vector<uint8_t> state(nodes.size(), 0);
                if (!relax(root, 1, first, must, state)) break;
                drop("a required part of the schema that no JSON value can satisfy is not enforced");
                settle();
            }
        }
        if (h(root) >= no_fit) return false;
        for (size_t i = first; i < nodes.size(); ++i) {
            JsonSchemaNode& n = nodes[i];
            auto link = [&](int32_t& x) { if (x >= 0) x = h(x) >= no_fit ? kJsForbidden : sch.resolve(x); };
            n.alts.erase(std::remove_if(n.alts.begin(), n.alts.end(), [&](int32_t a) { return h(a) >= no_fit; }), n.alts.end());
            for (int32_t& a : n.alts) a = sch.resolve(a);
            for (int32_t& p : n.prop_schema) link(p);
            link(n.additional);
            for (size_t e = 0; e < n.prefix.size(); ++e) {
                link(n.prefix[e]);
                if (n.prefix[e] == kJsForbidden) { n.max_items = std::min(n.max_items, static_cast<uint32_t>(e)); n.prefix.resize(e); break; }
            }
            link(n.items);
            if (n.items == kJsForbidden) n.max_items = std::min(n.max_items, static_cast<uint32_t>(n.prefix.size()));
            if (n.obj_height >= no_fit) n.types &= static_cast<uint8_t>(~kJsObj);
            if (n.arr_height >= no_fit) n.types &= static_cast<uint8_t>(~kJsArr);
        }
        return true;
    }

    // Lets the innermost required values that make node i impossible be anything. False if the
    // reason is node i itself, or its nesting: the caller then replaces it.
    bool relax(int32_t i, int depth, size_t first, const std::vector<std::vector<uint32_t>>& must, std::vector<uint8_t>& state) {
        enum : uint8_t { New, Open, Own, Fixed };
        if (static_cast<size_t>(i) < first) return true;
        JsonSchemaNode& n = node(i);
        uint8_t& st = state[static_cast<size_t>(i)];
        if (n.height < no_fit || st == Fixed) return true;
        if (st != New || depth >= max_depth) return false;
        st = Open;
        bool fixed = false;
        auto child = [&](int32_t& x) {
            if (node(x).height < no_fit) return;
            if (!relax(x, depth + 1, first, must, state)) x = kJsAnyNode;
            fixed = true;
        };
        if (n.ref >= 0) {
            fixed = relax(n.ref, depth, first, must, state);
        } else if (!n.alts.empty()) {
            for (size_t a = 0; a < n.alts.size() && !fixed; ++a) fixed = relax(n.alts[a], depth, first, must, state);
        } else {
            if (n.types & kJsObj) for (const uint32_t p : must[static_cast<size_t>(i) - first]) child(n.prop_schema[p]);
            if (!fixed && (n.types & kJsArr) && n.min_items <= n.max_items) {
                for (size_t e = 0; e < n.prefix.size() && e < n.min_items; ++e) child(n.prefix[e]);
                if (n.min_items > n.prefix.size()) child(n.items);
            }
        }
        st = fixed ? Fixed : Own;
        return fixed;
    }
};

// Frame kinds and states.
enum : uint8_t { kValue = 1, kObj = 2, kArr = 3, kStr = 4, kNum = 5, kLit = 6, kLitSet = 7 };
enum : uint8_t { kObjStart = 0, kObjNeedKey = 1, kObjInKey = 2, kObjColon = 3, kObjAfterValue = 4 };
enum : uint8_t { kArrStart = 0, kArrAfterValue = 1, kArrNeedValue = 2 };

// Whitespace between tokens: at most one line break and 40 spaces/tabs per run (enough for
// pretty-printed JSON), and none before the root value. Without a cap the model pads freely.
constexpr uint16_t kWsSpaceCap = 40;
constexpr uint16_t kWsNewline = 0x8000;
constexpr uint32_t kNumMaxLen = 40;
constexpr const char* kLits[3] = {"true", "false", "null"};
constexpr uint32_t kLitLen[3] = {4, 5, 4};
constexpr uint64_t kFnvInit = 1469598103934665603ULL;

inline bool is_ws(uint8_t c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }
inline bool is_digit(uint8_t c) { return c >= '0' && c <= '9'; }
inline bool is_hex(uint8_t c) { return is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }
inline uint32_t hex_val(uint8_t c) {
    if (c >= '0' && c <= '9') return static_cast<uint32_t>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<uint32_t>(c - 'a' + 10);
    return static_cast<uint32_t>(c - 'A' + 10);
}
inline uint64_t fnv(uint64_t h, uint8_t c) { return (h ^ c) * 1099511628211ULL; }

// Hash a decoded Unicode code point in the exact canonical JSON-encoded form produced by encode_json_string().
inline uint64_t fnv_canonical_cp(uint64_t h, uint32_t cp) {
    switch (cp) {
        case '"':  h = fnv(h, '\\'); return fnv(h, '"');
        case '\\': h = fnv(h, '\\'); return fnv(h, '\\');
        case '\n': h = fnv(h, '\\'); return fnv(h, 'n');
        case '\r': h = fnv(h, '\\'); return fnv(h, 'r');
        case '\t': h = fnv(h, '\\'); return fnv(h, 't');
        case '\b': h = fnv(h, '\\'); return fnv(h, 'b');
        case '\f': h = fnv(h, '\\'); return fnv(h, 'f');
        default: break;
    }
    if (cp < 0x20) {
        static constexpr char kHex[] = "0123456789abcdef";
        h = fnv(h, '\\');
        h = fnv(h, 'u');
        h = fnv(h, '0');
        h = fnv(h, '0');
        h = fnv(h, static_cast<uint8_t>(kHex[cp >> 4]));
        return fnv(h, static_cast<uint8_t>(kHex[cp & 15]));
    }
    if (cp < 0x80) return fnv(h, static_cast<uint8_t>(cp));
    if (cp < 0x800) {
        h = fnv(h, static_cast<uint8_t>(0xC0 | (cp >> 6)));
        return fnv(h, static_cast<uint8_t>(0x80 | (cp & 0x3F)));
    }
    if (cp < 0x10000) {
        h = fnv(h, static_cast<uint8_t>(0xE0 | (cp >> 12)));
        h = fnv(h, static_cast<uint8_t>(0x80 | ((cp >> 6) & 0x3F)));
        return fnv(h, static_cast<uint8_t>(0x80 | (cp & 0x3F)));
    }
    h = fnv(h, static_cast<uint8_t>(0xF0 | (cp >> 18)));
    h = fnv(h, static_cast<uint8_t>(0x80 | ((cp >> 12) & 0x3F)));
    h = fnv(h, static_cast<uint8_t>(0x80 | ((cp >> 6) & 0x3F)));
    return fnv(h, static_cast<uint8_t>(0x80 | (cp & 0x3F)));
}

// Number states: 0 start, 1 after '-', 2 after leading '0', 3 int digits, 4 after '.',
// 5 frac digits, 6 after e/E, 7 after exp sign, 8 exp digits. Complete: 2, 3, 5, 8.
inline int num_next(uint8_t st, uint8_t c, bool int_only) {
    switch (st) {
        case 0: if (c == '-') return 1; if (c == '0') return 2; if (is_digit(c)) return 3; return -1;
        case 1: if (c == '0') return 2; if (is_digit(c)) return 3; return -1;
        case 2: if (!int_only && c == '.') return 4; if (!int_only && (c == 'e' || c == 'E')) return 6; return -1;
        case 3: if (is_digit(c)) return 3; if (!int_only && c == '.') return 4; if (!int_only && (c == 'e' || c == 'E')) return 6; return -1;
        case 4: if (is_digit(c)) return 5; return -1;
        case 5: if (is_digit(c)) return 5; if (c == 'e' || c == 'E') return 6; return -1;
        case 6: if (c == '+' || c == '-') return 7; if (is_digit(c)) return 8; return -1;
        case 7: if (is_digit(c)) return 8; return -1;
        case 8: if (is_digit(c)) return 8; return -1;
        default: return -1;
    }
}
// Bytes still needed before the number is complete.
inline uint32_t num_missing(int st) { return (st == 1 || st == 4 || st == 6 || st == 7) ? 1u : 0u; }
inline bool num_complete(uint8_t st) { return st == 2 || st == 3 || st == 5 || st == 8; }

inline void set_bit(uint64_t* s, uint32_t i) { s[i >> 6] |= (1ULL << (i & 63)); }

// Sorted candidate strings that share the first `pos` bytes: those in [lo, hi) with byte c next.
inline void narrow(const std::vector<std::string>& v, size_t pos, uint8_t c, uint32_t* lo, uint32_t* hi) {
    auto at = [pos](const std::string& s) -> int { return pos < s.size() ? static_cast<uint8_t>(s[pos]) : -1; };
    const auto b = v.begin();
    const auto l = std::partition_point(b + *lo, b + *hi, [&](const std::string& s) { return at(s) < c; });
    const auto h = std::partition_point(l, b + *hi, [&](const std::string& s) { return at(s) <= c; });
    *lo = static_cast<uint32_t>(l - b);
    *hi = static_cast<uint32_t>(h - b);
}
inline uint64_t pack_range(uint32_t lo, uint32_t hi) { return (static_cast<uint64_t>(hi) << 32) | lo; }

// Limits on the byte after a UTF-8 lead byte (Unicode table 3-7: no overlongs, surrogates or >U+10FFFF).
inline void utf8_second(int32_t lead, uint8_t* lo, uint8_t* hi) {
    *lo = lead == 0xE0 ? 0xA0 : lead == 0xF0 ? 0x90 : 0x80;
    *hi = lead == 0xED ? 0x9F : lead == 0xF4 ? 0x8F : 0xBF;
}

// \uXXXX digits: st 2..5 is the first unit (never a lone low surrogate), 8..11 the low surrogate.
inline bool hex_ok(uint8_t st, int32_t so_far, uint8_t c) {
    if (!is_hex(c)) return false;
    const uint32_t v = hex_val(c);
    if (st == 3) return so_far != 0xD || v < 0xC;
    if (st == 8) return v == 0xD;
    if (st == 9) return v >= 0xC;
    return true;
}

} // namespace

uint64_t json_key_hash(std::string_view encoded_inner) {
    uint64_t h = kFnvInit;
    for (const char c : encoded_inner) h = fnv(h, static_cast<uint8_t>(c));
    return h;
}

void JsonSchema::init_empty() {
    nodes.clear();
    nodes.emplace_back();  // 0: any
    root = kJsAnyNode;
    error_.clear();
    last_error_.clear();
    warnings_.clear();
    work_left_ = Compiler::kBaseWork;
    bytes_left_ = Compiler::kBaseBytes;
}

void JsonSchema::init_any_object() {
    init_empty();
    nodes.emplace_back();  // 1: object of anything
    nodes[1].types = kJsObj;
    root = 1;
}

bool JsonSchema::compile(std::string_view schema_json, std::string* err, bool strict) {
    init_empty();
    work_left_ += schema_json.size();
    bytes_left_ += Compiler::kBytesPerByte * schema_json.size();
    JParser jp{schema_json};
    JVal v;
    if (!jp.parse(v)) {
        error_ = jp.why;
    } else if (v.t != JVal::Obj && v.t != JVal::Bool) {
        error_ = "schema must be a JSON object";
    } else {
        Compiler c(*this, v, strict, warnings_, work_left_, bytes_left_);
        root = c.run({&v});
        error_ = std::move(c.err);
    }
    if (error_.empty()) return true;
    std::string e = std::move(error_);
    init_empty();
    error_ = last_error_ = std::move(e);
    if (err) *err = error_;
    return false;
}

int32_t JsonSchema::add_tool(std::string_view name, std::string_view parameters_json, bool strict) {
    const size_t first = nodes.size();
    int32_t params = -1;
    last_error_.clear();
    work_left_ += parameters_json.size();
    bytes_left_ += Compiler::kBytesPerByte * parameters_json.size();
    JParser jp{parameters_json};
    JVal v;
    if (!parameters_json.empty()) {
        const std::string label = "tool '" + shorten(name) + "': ";
        if (!jp.parse(v)) {
            last_error_ = label + jp.why;
        } else if (v.t != JVal::Obj && v.t != JVal::Bool) {
            last_error_ = label + "schema must be a JSON object";
        } else {
            // Tool parameters are always an object, whatever the schema says.
            // Reserve one nesting level for the outer {"name": ..., "args": <params>} wrapper.
            Compiler c(*this, v, strict, warnings_, work_left_, bytes_left_, JsonMatcher::kMaxDepth - 1);
            c.prefix = label;
            params = c.run({&v, &c.object_schema});
            if (!c.err.empty()) {
                last_error_ = label + c.err;
                nodes.resize(first);
                params = -1;
            }
        }
        if (error_.empty()) error_ = last_error_;
    }
    if (params < 0) {
        nodes.emplace_back();
        params = static_cast<int32_t>(nodes.size() - 1);
        nodes.back().types = kJsObj;
    }
    nodes.emplace_back();
    nodes.back().literals.push_back(encode_json_string(name));
    return add_call_node(static_cast<int32_t>(nodes.size() - 1), params);
}

void JsonSchema::finish_tools(const std::vector<std::string>& names) {
    nodes.emplace_back();
    nodes.back().types = kJsObj;
    const int32_t args_node = static_cast<int32_t>(nodes.size() - 1);
    std::vector<std::string> lits;
    for (const auto& nm : names) lits.push_back(encode_json_string(nm));
    Compiler::sort_unique(lits);
    nodes.emplace_back();
    nodes.back().types = lits.empty() ? kJsStr : kJsAllTypes;
    nodes.back().literals = std::move(lits);
    root = add_call_node(static_cast<int32_t>(nodes.size() - 1), args_node);
}

// {"name": <name_node>, "args": <args_node>}
int32_t JsonSchema::add_call_node(int32_t name_node, int32_t args_node) {
    JsonSchemaNode e;
    e.types = kJsObj;
    e.additional = kJsForbidden;
    for (const char* k : {"args", "name"}) {  // sorted
        std::string enc = encode_json_string(k);
        e.prop_hash.push_back(json_key_hash(std::string_view(enc).substr(1, enc.size() - 2)));
        e.prop_keys.push_back(std::move(enc));
    }
    e.prop_schema = {args_node, name_node};
    e.prop_bit = {0, 1};
    e.required[0] = 3;
    e.height = e.obj_height = static_cast<uint8_t>(1 + nodes[static_cast<size_t>(args_node)].height);
    nodes.push_back(std::move(e));
    return static_cast<int32_t>(nodes.size() - 1);
}

int32_t JsonSchema::resolve(int32_t idx) const {
    for (int guard = 0; guard < 32; ++guard) {
        if (idx < 0 || static_cast<size_t>(idx) >= nodes.size()) return kJsAnyNode;
        const int32_t r = nodes[static_cast<size_t>(idx)].ref;
        if (r < 0) return idx;
        idx = r;
    }
    return kJsAnyNode;
}

// ---------------------------------------------------------------------------------------------
// Matcher
// ---------------------------------------------------------------------------------------------

JsonMatcher& JsonMatcher::operator=(const JsonMatcher& o) {
    if (this == &o) return *this;
    schema_ = o.schema_;
    mask_valid_ = o.mask_valid_;
    std::memcpy(first_mask_, o.first_mask_, sizeof(first_mask_));
    cur_.n = o.cur_.n;
    cur_.n_frames = o.cur_.n_frames;
    std::memcpy(cur_.s, o.cur_.s, sizeof(Head) * static_cast<size_t>(o.cur_.n));
    std::memcpy(cur_.f, o.cur_.f, sizeof(Frame) * static_cast<size_t>(o.cur_.n_frames));
    return *this;
}

void JsonMatcher::init(const JsonSchema* schema) { init(schema, schema->root); }

void JsonMatcher::init(const JsonSchema* schema, int32_t root) {
    schema_ = schema;
    cur_.n = 1;
    cur_.n_frames = 1;
    cur_.s[0] = {1, 0, 0, 0};
    std::memset(&cur_.f[0], 0, sizeof(Frame));
    cur_.f[0].kind = kValue;
    cur_.f[0].node = schema->resolve(root);
    compute_first_mask();
}

// `depth` below is always the 1-based position of the frame in question.

// Whether a value of `node` whose frame is at `depth` can still be completed.
bool JsonMatcher::fits(int32_t node, int depth) const {
    return node >= 0 && depth + schema_->nodes[static_cast<size_t>(node)].height - 1 <= kMaxDepth;
}

// Whether the object at `depth` can take keys the schema does not name.
bool JsonMatcher::free_keys(const JsonSchemaNode& n, int depth) const {
    return n.additional != kJsForbidden && fits(n.additional, depth + 1);
}

bool JsonMatcher::key_available(const JsonSchemaNode& n, const Frame& obj, int depth, size_t i) const {
    const int32_t bit = n.prop_bit[i];
    if (bit >= 0 && ((obj.set[bit >> 6] >> (bit & 63)) & 1ULL)) return false;
    return fits(n.prop_schema[i], depth + 1);
}

bool JsonMatcher::any_key(const JsonSchemaNode& n, const Frame& obj, int depth) const {
    if (free_keys(n, depth)) return true;
    for (size_t i = 0; i < n.prop_keys.size(); ++i) if (key_available(n, obj, depth, i)) return true;
    return false;
}

namespace {
// Length of the leading run of complete characters that are plain string content, and their number.
inline size_t plain_run(std::string_view b, uint32_t* chars) {
    size_t i = 0;
    uint32_t n = 0;
    while (i < b.size()) {
        const uint8_t c = static_cast<uint8_t>(b[i]);
        size_t len = 1;
        if (c < 0x80) {
            if (c < 0x20 || c == '"' || c == '\\') break;
        } else {
            len = (c >= 0xC2 && c <= 0xDF) ? 2 : (c >= 0xE0 && c <= 0xEF) ? 3 : (c >= 0xF0 && c <= 0xF4) ? 4 : 0;
            if (len == 0 || i + len > b.size()) break;
            uint8_t lo, hi;
            utf8_second(c, &lo, &hi);
            const uint8_t c1 = static_cast<uint8_t>(b[i + 1]);
            if (c1 < lo || c1 > hi) break;
            bool ok = true;
            for (size_t k = 2; k < len; ++k) ok = ok && (static_cast<uint8_t>(b[i + k]) & 0xC0) == 0x80;
            if (!ok) break;
        }
        i += len;
        ++n;
    }
    *chars = n;
    return i;
}
inline bool in_text(const JsonMatcher::Frame& f) { return f.kind == kStr && f.st == 0 && f.pad == 0 && f.aux == 0; }

inline bool required_done(const JsonSchemaNode& n, const JsonMatcher::Frame& f) {
    return ((n.required[0] & ~f.set[0]) | (n.required[1] & ~f.set[1]) |
            (n.required[2] & ~f.set[2]) | (n.required[3] & ~f.set[3])) == 0;
}
inline int32_t item_node(const JsonSchemaNode& n, uint32_t i) { return i < n.prefix.size() ? n.prefix[i] : n.items; }

// Per-thread temporaries. On the stack, their size alone (not their use) would dominate the cost
// of a step: compilers touch every page of a large frame.
struct Scratch {
    JsonMatcher candidate;
    JsonMatcher backup;
    JsonMatcher::StackSet out;
};
Scratch& scratch() {
    static thread_local std::unique_ptr<Scratch> s(new Scratch);
    return *s;
}
}  // namespace

// Whether a value of the (non-union) node `n` with its frame at `depth` can start with byte c.
bool JsonMatcher::can_enter(const JsonSchemaNode& n, int depth, uint8_t c) const {
    if (!n.literals.empty()) {
        uint32_t lo = 0, hi = static_cast<uint32_t>(n.literals.size());
        narrow(n.literals, 0, c, &lo, &hi);
        return lo < hi;
    }
    switch (c) {
        case '{': return (n.types & kJsObj) && depth + n.obj_height - 1 <= kMaxDepth;
        case '[': return (n.types & kJsArr) && depth + n.arr_height - 1 <= kMaxDepth;
        case '"': return n.types & kJsStr;
        case 't': case 'f': return n.types & kJsBool;
        case 'n': return n.types & kJsNull;
        default: return (c == '-' || is_digit(c)) && (n.types & (kJsInt | kJsNum));
    }
}

void JsonMatcher::feed(Work& s, uint8_t c, StackSet& out, bool& popped) const {
    const JsonSchema& sch = *schema_;

    auto emit = [&](bool reset_ws) {
        if (reset_ws) s.ws = 0;
        if (out.n >= kMaxStacks || out.n_frames + s.depth > kMaxFrames) return;
        out.s[out.n++] = {s.depth, s.ws, static_cast<uint16_t>(out.n_frames), s.done};
        std::memcpy(out.f + out.n_frames, s.f, sizeof(Frame) * s.depth);
        out.n_frames += s.depth;
    };
    auto ws_step = [&]() {
        if (s.depth == 1 && s.f[0].kind == kValue) return;  // nothing before the root value
        if (c == '\n' || c == '\r') {
            if (c == '\r' || (s.ws & kWsNewline)) {
                // allow "\r\n" as one line break
                if (c == '\r' && !(s.ws & kWsNewline)) { s.ws |= kWsNewline; s.ws |= 0x4000; emit(false); }
                else if (c == '\n' && (s.ws & 0x4000)) { s.ws &= static_cast<uint16_t>(~0x4000); emit(false); }
                return;
            }
            s.ws |= kWsNewline;
            emit(false);
            return;
        }
        if ((s.ws & 0x3FFF) >= kWsSpaceCap) return;
        s.ws &= static_cast<uint16_t>(~0x4000);
        s.ws++;
        emit(false);
    };
    auto push = [&](uint8_t kind, int32_t node) -> Frame* {
        if (s.depth >= kMaxDepth) return nullptr;
        Frame& f = s.f[s.depth++];
        std::memset(&f, 0, sizeof(Frame));
        f.kind = kind;
        f.node = node;
        return &f;
    };
    auto pop_value = [&]() {
        popped = true;
        s.depth--;
        if (s.depth == 0) s.done = 1;
    };
    // A key finished: `idx` is the property index or -1 for an additional property.
    auto key_done = [&](int32_t idx) -> bool {
        const int obj_depth = s.depth - 1;
        Frame& o = s.f[obj_depth - 1];
        const JsonSchemaNode& on = sch.nodes[static_cast<size_t>(o.node)];
        if (idx >= 0) {
            if (!key_available(on, o, obj_depth, static_cast<size_t>(idx))) return false;  // duplicate, forbidden or too deep
            const int32_t bit = on.prop_bit[static_cast<size_t>(idx)];
            if (bit >= 0) set_bit(o.set, static_cast<uint32_t>(bit));
        }
        s.depth--;
        o.b = idx;
        o.st = kObjColon;
        return true;
    };

    for (;;) {
        if (s.done || s.depth == 0) return;  // nothing may follow the root value
        Frame& f = s.f[s.depth - 1];
        switch (f.kind) {
        case kValue: {
            if (is_ws(c)) { ws_step(); return; }
            const JsonSchemaNode& n = sch.nodes[static_cast<size_t>(f.node)];
            if (!n.alts.empty()) {
                Work t;
                for (const int32_t alt : n.alts) {
                    if (!can_enter(sch.nodes[static_cast<size_t>(alt)], s.depth, c)) continue;
                    t.depth = s.depth; t.ws = s.ws; t.done = s.done;
                    std::memcpy(t.f, s.f, sizeof(Frame) * s.depth);
                    t.f[t.depth - 1].node = alt;  // never a union itself, so this recurses once
                    feed(t, c, out, popped);
                }
                return;
            }
            if (!can_enter(n, s.depth, c)) return;
            if (!n.literals.empty()) {
                f.kind = kLitSet; f.aux = 0; f.a = 0;
                f.h = pack_range(0, static_cast<uint32_t>(n.literals.size()));
                continue;
            }
            if (c == '{') { f.kind = kObj; f.st = kObjStart; f.b = -1; emit(true); return; }
            if (c == '[') { f.kind = kArr; f.st = kArrStart; f.a = 0; emit(true); return; }
            if (c == '"') { f.kind = kStr; f.st = 0; f.aux = 0; f.a = 0; f.h = kFnvInit; emit(true); return; }
            if (c == 't' || c == 'f' || c == 'n') { f.kind = kLit; f.b = (c == 't') ? 0 : (c == 'f') ? 1 : 2; f.a = 0; continue; }
            f.kind = kNum; f.st = 0; f.a = 0; f.aux = (n.types & kJsNum) ? 0 : 1;
            continue;
        }
        case kObj: {
            const JsonSchemaNode& n = sch.nodes[static_cast<size_t>(f.node)];
            if (is_ws(c)) { ws_step(); return; }
            if (f.st == kObjStart || f.st == kObjNeedKey) {
                if (c == '}' && f.st == kObjStart) {
                    if (!required_done(n, f)) return;
                    pop_value(); emit(true); return;
                }
                if (c != '"') return;
                f.st = kObjInKey;
                if (!free_keys(n, s.depth)) {
                    if (!any_key(n, f, s.depth)) return;
                    Frame* k = push(kLitSet, f.node);
                    if (!k) return;
                    k->aux = 1;
                    k->a = 1;  // the opening quote, which every key has
                    k->h = pack_range(0, static_cast<uint32_t>(n.prop_keys.size()));
                } else {
                    Frame* k = push(kStr, f.node);
                    if (!k) return;
                    k->aux = 1;
                    k->h = kFnvInit;
                }
                emit(true);
                return;
            }
            if (f.st == kObjColon) {
                if (c != ':') return;
                const int32_t child = (f.b >= 0) ? n.prop_schema[static_cast<size_t>(f.b)] : n.additional;
                f.st = kObjAfterValue;
                if (!push(kValue, child)) return;
                emit(true);
                return;
            }
            if (f.st == kObjAfterValue) {
                if (c == ',') {
                    if (!any_key(n, f, s.depth)) return;
                    f.st = kObjNeedKey; emit(true); return;
                }
                if (c == '}') {
                    if (!required_done(n, f)) return;
                    pop_value(); emit(true); return;
                }
            }
            return;
        }
        case kArr: {
            const JsonSchemaNode& n = sch.nodes[static_cast<size_t>(f.node)];
            if (is_ws(c)) { ws_step(); return; }
            if (c == ']' && f.st != kArrNeedValue) {
                if (f.a < n.min_items) return;
                pop_value(); emit(true); return;
            }
            if (f.st == kArrAfterValue) {
                if (c != ',' || f.a >= n.max_items || !fits(item_node(n, f.a), s.depth + 1)) return;
                f.st = kArrNeedValue; emit(true); return;
            }
            // kArrStart or kArrNeedValue: an element starts here.
            if (f.a >= n.max_items) return;
            const int32_t child = item_node(n, f.a);
            if (!fits(child, s.depth + 1)) return;
            f.st = kArrAfterValue;
            f.a++;
            if (!push(kValue, child)) return;
            continue;
        }
        case kStr: {
            if (f.st == 0) {
                if (f.pad > 0) {
                    // Inside a multi-byte UTF-8 sequence (f.b: its lead byte, if c is the second one).
                    uint8_t lo, hi;
                    utf8_second(f.b, &lo, &hi);
                    if (c < lo || c > hi) return;
                    f.b = 0;
                    f.pad--;
                    if (f.aux == 1) f.h = fnv(f.h, c);
                    emit(true);
                    return;
                }
                if (c == '"') {
                    if (f.aux == 1) {
                        const JsonSchemaNode& on = sch.nodes[static_cast<size_t>(f.node)];
                        int32_t idx = -1;
                        for (size_t i = 0; i < on.prop_hash.size(); ++i) {
                            if (on.prop_hash[i] == f.h) { idx = static_cast<int32_t>(i); break; }
                        }
                        if (!key_done(idx)) return;
                    } else {
                        if (f.a < sch.nodes[static_cast<size_t>(f.node)].min_len) return;
                        pop_value();
                    }
                    emit(true);
                    return;
                }
                if (c < 0x20) return;
                uint8_t need_cont = 0;
                if (c >= 0x80) {
                    if (c >= 0xC2 && c <= 0xDF) need_cont = 1;
                    else if (c >= 0xE0 && c <= 0xEF) need_cont = 2;
                    else if (c >= 0xF0 && c <= 0xF4) need_cont = 3;
                    else return; // lone continuation byte, overlong, or >U+10FFFF
                }
                if (f.aux == 0) {
                    if (f.a >= sch.nodes[static_cast<size_t>(f.node)].max_len) return;
                    f.a++;
                }
                f.pad = need_cont;
                f.b = need_cont ? c : 0;
                if (c == '\\') {
                    f.st = 1;
                } else if (f.aux == 1) {
                    f.h = fnv(f.h, c);
                }
                emit(true);
                return;
            }
            if (f.st == 1) {
                if (c == 'u') {
                    f.st = 2;
                    f.b = 0;
                } else if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't') {
                    f.st = 0;
                    if (f.aux == 1) {
                        if (c != '/') f.h = fnv(f.h, '\\');
                        f.h = fnv(f.h, c);
                    }
                } else {
                    return;
                }
                emit(true);
                return;
            }
            if (f.st == 6 || f.st == 7) {  // a high surrogate must be followed by \uDC00..\uDFFF
                if (c != (f.st == 6 ? '\\' : 'u')) return;
                f.st++;
                f.b = 0;
                emit(true);
                return;
            }
            if (!hex_ok(f.st, f.b, c)) return;
            f.b = (f.b << 4) | static_cast<int32_t>(hex_val(c));
            if (f.st == 5) {
                const uint32_t cp = static_cast<uint32_t>(f.b);
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    f.set[0] = cp;  // until the low surrogate is read
                    f.st = 6;
                } else {
                    if (f.aux == 1) f.h = fnv_canonical_cp(f.h, cp);
                    f.st = 0;
                    f.b = 0;
                }
            } else if (f.st == 11) {
                const uint32_t cp = 0x10000u + ((static_cast<uint32_t>(f.set[0]) - 0xD800u) << 10) + (static_cast<uint32_t>(f.b) - 0xDC00u);
                if (f.aux == 1) f.h = fnv_canonical_cp(f.h, cp);
                f.set[0] = 0;
                f.st = 0;
                f.b = 0;
            } else {
                f.st++;
            }
            emit(true);
            return;
        }
        case kNum: {
            const int ns = num_next(f.st, c, f.aux == 1);
            if (ns >= 0) {
                if (f.a + 1 + num_missing(ns) > kNumMaxLen) return;
                ++f.a;
                f.st = static_cast<uint8_t>(ns);
                emit(true);
                return;
            }
            if (!num_complete(f.st)) return;
            pop_value();
            continue;  // the parent sees this byte
        }
        case kLit: {
            const uint32_t li = static_cast<uint32_t>(f.b);
            if (f.a >= kLitLen[li] || static_cast<uint8_t>(kLits[li][f.a]) != c) return;
            if (++f.a == kLitLen[li]) pop_value();
            emit(true);
            return;
        }
        case kLitSet: {
            const JsonSchemaNode& n = sch.nodes[static_cast<size_t>(f.node)];
            const std::vector<std::string>& cands = (f.aux == 1) ? n.prop_keys : n.literals;
            const uint32_t lo0 = static_cast<uint32_t>(f.h);
            uint32_t lo = lo0, hi = static_cast<uint32_t>(f.h >> 32);
            narrow(cands, f.a, c, &lo, &hi);
            if (f.aux == 1) {
                const Frame& obj = s.f[s.depth - 2];
                while (lo < hi && !key_available(n, obj, s.depth - 1, lo)) ++lo;
            }
            if (lo < hi) {
                f.h = pack_range(lo, hi);
                f.a++;
                // Sorted, so a complete candidate comes first; only numbers can be continued.
                if (cands[lo].size() == f.a && hi - lo == 1) {
                    if (f.aux == 1) { if (!key_done(static_cast<int32_t>(lo))) return; }
                    else pop_value();
                }
                emit(true);
                return;
            }
            // No candidate continues: one that is already complete ends here (numbers).
            if (f.aux == 1 || cands[lo0].size() != f.a) return;
            pop_value();
            continue;
        }
        default:
            return;
        }
    }
}

// Bytes that can start a value of `node` with its frame at `depth`.
void JsonMatcher::value_mask(int32_t node, int depth, uint64_t mask[4]) const {
    const JsonSchemaNode& n = schema_->nodes[static_cast<size_t>(node)];
    for (const int32_t alt : n.alts) value_mask(alt, depth, mask);
    if (!n.alts.empty()) return;
    if (!n.literals.empty()) {
        for (uint32_t lo = 0; lo < n.literals.size();) {
            const uint8_t c = static_cast<uint8_t>(n.literals[lo][0]);
            set_bit(mask, c);
            uint32_t l = lo, h = static_cast<uint32_t>(n.literals.size());
            narrow(n.literals, 0, c, &l, &h);
            lo = h;
        }
        return;
    }
    if ((n.types & kJsObj) && depth + n.obj_height - 1 <= kMaxDepth) set_bit(mask, '{');
    if ((n.types & kJsArr) && depth + n.arr_height - 1 <= kMaxDepth) set_bit(mask, '[');
    if (n.types & kJsStr) set_bit(mask, '"');
    if (n.types & (kJsInt | kJsNum)) {
        set_bit(mask, '-');
        for (uint32_t c = '0'; c <= '9'; ++c) set_bit(mask, c);
    }
    if (n.types & kJsBool) { set_bit(mask, 't'); set_bit(mask, 'f'); }
    if (n.types & kJsNull) set_bit(mask, 'n');
}

// Bytes the stack f[0, depth) can take next.
void JsonMatcher::frame_mask(const Frame* fr, int depth, uint16_t ws, uint64_t mask[4]) const {
    if (depth == 0) return;
    const Frame& f = fr[depth - 1];
    const JsonSchemaNode& n = schema_->nodes[static_cast<size_t>(f.node)];

    if (f.kind == kObj || f.kind == kArr || (f.kind == kValue && depth > 1)) {
        if ((ws & 0x3FFF) < kWsSpaceCap) { set_bit(mask, ' '); set_bit(mask, '\t'); }
        if (!(ws & kWsNewline)) { set_bit(mask, '\n'); set_bit(mask, '\r'); }
        else if (ws & 0x4000) set_bit(mask, '\n');
    }
    switch (f.kind) {
    case kValue:
        value_mask(f.node, depth, mask);
        return;
    case kObj:
        if (f.st == kObjColon) { set_bit(mask, ':'); return; }
        if (f.st != kObjNeedKey && required_done(n, f)) set_bit(mask, '}');
        if (any_key(n, f, depth)) set_bit(mask, f.st == kObjAfterValue ? ',' : '"');
        return;
    case kArr:
        if (f.st != kArrNeedValue && f.a >= n.min_items) set_bit(mask, ']');
        if (f.a < n.max_items && fits(item_node(n, f.a), depth + 1)) {
            if (f.st == kArrAfterValue) set_bit(mask, ',');
            else value_mask(item_node(n, f.a), depth + 1, mask);
        }
        return;
    case kStr:
        if (f.st == 0) {
            if (f.pad > 0) {
                uint8_t lo, hi;
                utf8_second(f.b, &lo, &hi);
                for (uint32_t c = lo; c <= hi; ++c) set_bit(mask, c);
                return;
            }
            if (f.aux == 1 || f.a >= n.min_len) set_bit(mask, '"');
            if (f.aux == 1 || f.a < n.max_len) {
                // 0x20..0x7F except '"', and the UTF-8 lead bytes 0xC2..0xF4
                mask[0] |= 0xFFFFFFFF00000000ULL & ~(1ULL << '"');
                mask[1] |= ~0ULL;
                mask[3] |= 0x001FFFFFFFFFFFFCULL;
            }
        } else if (f.st == 1) {
            for (uint8_t ec : {'"', '\\', '/', 'b', 'f', 'n', 'r', 't', 'u'}) set_bit(mask, ec);
        } else if (f.st == 6) {
            set_bit(mask, '\\');
        } else if (f.st == 7) {
            set_bit(mask, 'u');
        } else {
            for (uint8_t c = '0'; c <= 'f'; ++c) if (hex_ok(f.st, f.b, c)) set_bit(mask, c);
        }
        return;
    case kNum:
        for (uint8_t c : {'-', '+', '.', 'e', 'E', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9'}) {
            const int ns = num_next(f.st, c, f.aux == 1);
            if (ns >= 0 && f.a + 1 + num_missing(ns) <= kNumMaxLen) set_bit(mask, c);
        }
        if (num_complete(f.st)) frame_mask(fr, depth - 1, ws, mask);
        return;
    case kLit:
        set_bit(mask, static_cast<uint8_t>(kLits[f.b][f.a]));
        return;
    case kLitSet: {
        const std::vector<std::string>& cands = (f.aux == 1) ? n.prop_keys : n.literals;
        uint32_t lo = static_cast<uint32_t>(f.h);
        const uint32_t end = static_cast<uint32_t>(f.h >> 32);
        if (f.aux == 0 && cands[lo].size() == f.a) {
            frame_mask(fr, depth - 1, ws, mask);
            ++lo;
        }
        while (lo < end) {
            if (f.aux == 1 && !key_available(n, fr[depth - 2], depth - 1, lo)) { ++lo; continue; }
            const uint8_t c = static_cast<uint8_t>(cands[lo][f.a]);
            set_bit(mask, c);
            uint32_t l = lo, h = end;
            narrow(cands, f.a, c, &l, &h);
            lo = h;
        }
        return;
    }
    default:
        return;
    }
}

void JsonMatcher::compute_first_mask() {
    std::memset(first_mask_, 0, sizeof(first_mask_));
    for (int i = 0; i < cur_.n; ++i) {
        const Head& s = cur_.s[i];
        if (!s.done) frame_mask(cur_.f + s.first, s.depth, s.ws, first_mask_);
    }
    mask_valid_ = true;
}

bool JsonMatcher::stack_can_end(const Head& s) const {
    if (s.done) return true;
    // Only a root-level number or numeric literal can end without a closing byte.
    if (s.depth != 1) return false;
    const Frame& f = cur_.f[s.first];
    if (f.kind == kNum) return num_complete(f.st);
    if (f.kind == kLitSet && f.aux == 0) {
        return schema_->nodes[static_cast<size_t>(f.node)].literals[static_cast<uint32_t>(f.h)].size() == f.a;
    }
    return false;
}

bool JsonMatcher::can_end() const {
    for (int i = 0; i < cur_.n; ++i) if (stack_can_end(cur_.s[i])) return true;
    return false;
}

bool JsonMatcher::accepts(std::string_view bytes) const {
    if (bytes.empty()) return false;
    const uint8_t c0 = static_cast<uint8_t>(bytes[0]);
    if (mask_valid_ && !((first_mask_[c0 >> 6] >> (c0 & 63)) & 1ULL)) return false;
    // Inside string values most candidates are plain text, or fail right after some: no copy needed.
    bool all_text = cur_.n > 0;
    for (int i = 0; i < cur_.n && all_text; ++i) {
        const Head& s = cur_.s[i];
        all_text = !s.done && in_text(cur_.f[s.first + s.depth - 1]);
    }
    if (all_text) {
        uint32_t chars = 0;
        const size_t run = plain_run(bytes, &chars);
        if (run < bytes.size() && static_cast<uint8_t>(bytes[run]) < 0x20) return false;
        bool fits_one = false;
        for (int i = 0; i < cur_.n && !fits_one; ++i) {
            const Frame& f = cur_.f[cur_.s[i].first + cur_.s[i].depth - 1];
            fits_one = chars <= schema_->nodes[static_cast<size_t>(f.node)].max_len - f.a;
        }
        if (!fits_one) return false;
        if (run == bytes.size()) return true;
    }
    JsonMatcher& tmp = scratch().candidate;
    tmp = *this;
    return tmp.advance_in_place(bytes);
}

bool JsonMatcher::step_byte(uint8_t c) {
    StackSet& out = scratch().out;
    out.n = 0;
    out.n_frames = 0;
    bool popped = false;
    for (int i = 0; i < cur_.n; ++i) {
        const Head& h = cur_.s[i];
        Work s;
        s.depth = h.depth;
        s.ws = h.ws;
        s.done = h.done;
        std::memcpy(s.f, cur_.f + h.first, sizeof(Frame) * h.depth);
        feed(s, c, out, popped);
    }
    if (out.n == 0) return false;
    if (out.n == 1 || !popped) {
        cur_.n = out.n;
        cur_.n_frames = out.n_frames;
        std::memcpy(cur_.s, out.s, sizeof(Head) * static_cast<size_t>(out.n));
        std::memcpy(cur_.f, out.f, sizeof(Frame) * static_cast<size_t>(out.n_frames));
        return true;
    }
    // Alternatives become identical once the value they disagreed on is complete: keep one of each.
    cur_.n = 0;
    cur_.n_frames = 0;
    if (out.n > 16) {
        constexpr uint32_t kHtSize = 512;
        constexpr uint32_t kHtMask = kHtSize - 1;
        static_assert(kHtSize >= kMaxStacks * 2);
        static_assert(sizeof(Frame) % sizeof(uint64_t) == 0);
        int16_t ht[kHtSize];
        std::memset(ht, -1, sizeof(ht));
        for (int i = 0; i < out.n; ++i) {
            Head h = out.s[i];
            const Frame* hf = out.f + h.first;
            const size_t sz = sizeof(Frame) * h.depth;
            uint64_t hv = (static_cast<uint64_t>(h.depth) << 32) | (static_cast<uint64_t>(h.ws) << 16) | h.done;
            hv ^= hv >> 33;
            hv *= 0xff51afd7ed558ccdULL;
            const auto* bytes = reinterpret_cast<const uint8_t*>(hf);
            for (size_t off = 0; off < sz; off += sizeof(uint64_t)) {
                uint64_t w = 0;
                std::memcpy(&w, bytes + off, sizeof(uint64_t));
                hv ^= w;
                hv *= 0x9e3779b97f4a7c15ULL;
                hv ^= hv >> 29;
            }
            uint32_t slot = static_cast<uint32_t>(hv) & kHtMask;
            bool dup = false;
            while (ht[slot] >= 0) {
                const Head& o = cur_.s[ht[slot]];
                if (o.depth == h.depth && o.ws == h.ws && o.done == h.done &&
                    std::memcmp(cur_.f + o.first, hf, sz) == 0) {
                    dup = true;
                    break;
                }
                slot = (slot + 1) & kHtMask;
            }
            if (dup) continue;
            ht[slot] = static_cast<int16_t>(cur_.n);
            h.first = static_cast<uint16_t>(cur_.n_frames);
            std::memcpy(cur_.f + cur_.n_frames, hf, sz);
            cur_.n_frames += h.depth;
            cur_.s[cur_.n++] = h;
        }
        return true;
    }
    for (int i = 0; i < out.n; ++i) {
        Head h = out.s[i];
        const Frame* hf = out.f + h.first;
        const size_t sz = sizeof(Frame) * h.depth;
        bool dup = false;
        for (int j = 0; j < cur_.n && !dup; ++j) {
            const Head& o = cur_.s[j];
            dup = o.depth == h.depth && o.ws == h.ws && o.done == h.done && std::memcmp(cur_.f + o.first, hf, sz) == 0;
        }
        if (dup) continue;
        h.first = static_cast<uint16_t>(cur_.n_frames);
        std::memcpy(cur_.f + cur_.n_frames, hf, sz);
        cur_.n_frames += h.depth;
        cur_.s[cur_.n++] = h;
    }
    return true;
}

// Plain text inside string values, by far the most common input: takes as much as every reading
// can, all at once. Returns the number of bytes.
size_t JsonMatcher::skip_text(std::string_view bytes) {
    for (int i = 0; i < cur_.n; ++i) {
        if (cur_.s[i].done || !in_text(cur_.f[cur_.s[i].first + cur_.s[i].depth - 1])) return 0;
    }
    uint32_t chars = 0;
    const size_t run = plain_run(bytes, &chars);
    if (run == 0) return 0;
    for (int i = 0; i < cur_.n; ++i) {
        const Frame& f = cur_.f[cur_.s[i].first + cur_.s[i].depth - 1];
        if (chars > schema_->nodes[static_cast<size_t>(f.node)].max_len - f.a) return 0;
    }
    for (int i = 0; i < cur_.n; ++i) cur_.f[cur_.s[i].first + cur_.s[i].depth - 1].a += chars;
    return run;
}

bool JsonMatcher::advance_in_place(std::string_view bytes) {
    if (bytes.empty()) return false;
    mask_valid_ = false;
    while (!bytes.empty()) {
        const size_t run = skip_text(bytes);
        bytes.remove_prefix(run);
        if (bytes.empty()) break;
        if (!step_byte(static_cast<uint8_t>(bytes[0]))) return false;
        bytes.remove_prefix(1);
    }
    return true;
}

bool JsonMatcher::advance(std::string_view bytes) {
    if (bytes.empty()) return false;
    JsonMatcher& backup = scratch().backup;
    backup = *this;
    if (!advance_in_place(bytes)) {
        *this = backup;
        return false;
    }
    compute_first_mask();
    return true;
}

} // namespace squid
