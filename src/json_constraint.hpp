#pragma once

// Grammar-constrained JSON decoding for OpenAI `response_format` and tool arguments.
//
// JsonSchema compiles a JSON Schema (or the implicit "any JSON object" of json_object) into a
// node table. JsonMatcher is a byte-level pushdown matcher over that table: it answers "can the
// output so far be extended by these bytes and still be a prefix of a valid document?" and
// "is the document complete?". It is a fixed-size value type so a candidate token can be
// tested on a copy. Unless the document is complete, a reachable state always has at least one
// valid next byte: parts of the schema nothing can satisfy are pruned when it is compiled.
//
// Enforced: boolean schemas, type, nullable, properties, required, additionalProperties,
// unevaluatedProperties, items, prefixItems (and draft-07 tuple items), additionalItems,
// minItems/maxItems, minLength/maxLength (code points), enum, const (any JSON value, written
// compactly), anyOf, oneOf (as anyOf), allOf, $ref to any "#/..." pointer, `not` of a boolean or
// empty schema. Keywords next to anyOf/oneOf/allOf/$ref all apply.
// Accepted but not enforced: pattern, format, numeric ranges, uniqueItems, min/maxProperties,
// propertyNames, contains; patternProperties applies its schema but not its key pattern.
// Not supported: unresolvable or remote $ref, other `not`, if, dependent*, $dynamicRef; schemas
// nothing can satisfy (within the nesting limit); schemas past the size and work limits below.
// In strict mode these are errors. In lenient mode each is noted in warnings() and drops only its
// own constraint, or that of the smallest part of the schema affected; the rest stays enforced.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace squid {

enum : uint8_t {
    kJsObj = 1, kJsArr = 2, kJsStr = 4, kJsInt = 8, kJsNum = 16, kJsBool = 32, kJsNull = 64,
    kJsAllTypes = 127,
};

constexpr int32_t kJsForbidden = -1;
constexpr int32_t kJsAnyNode = 0;       // node 0 always accepts any JSON value
constexpr size_t kJsMaxAlts = 256;      // alternatives of one union, after merging scalar ones
constexpr size_t kJsTrackedProps = 256; // per object: `required` limit; duplicates past it go unnoticed

struct JsonSchemaNode {
    uint8_t types = kJsAllTypes;
    // Frames needed to finish the shortest value: any type / an object / an array.
    // More than JsonMatcher::kMaxDepth means impossible.
    uint8_t height = 1;
    uint8_t obj_height = 1;
    uint8_t arr_height = 1;
    // Properties, sorted by key.
    std::vector<std::string> prop_keys;   // canonical JSON-encoded names, with quotes
    std::vector<uint64_t> prop_hash;      // hash of the encoded bytes between the quotes
    std::vector<int32_t> prop_schema;     // node index or kJsForbidden
    std::vector<int32_t> prop_bit;        // bit in Frame::set ("seen"), or -1 if not tracked
    uint64_t required[4] = {0, 0, 0, 0};  // by prop_bit
    int32_t additional = kJsAnyNode;      // kJsForbidden, kJsAnyNode or a node index
    std::vector<int32_t> prefix;          // schemas of the first elements
    int32_t items = kJsAnyNode;           // schema of the others
    std::vector<int32_t> alts;            // non-empty => union of these (never unions themselves)
    std::vector<std::string> literals;    // enum / const, serialized, sorted; non-empty => must match one
    uint32_t min_len = 0;                 // strings: minLength / maxLength (code points)
    uint32_t max_len = UINT32_MAX;
    uint32_t min_items = 0;               // arrays
    uint32_t max_items = UINT32_MAX;
    int32_t ref = -1;                     // alias to another node
};

struct JsonSchema {
    std::vector<JsonSchemaNode> nodes;
    int32_t root = kJsAnyNode;

    // json_object: the document must be an object with any contents.
    void init_any_object();
    // json_schema: returns false (with err, and error() set) if the schema text is not valid JSON
    // or cannot be enforced: at all (lenient), or in full (strict).
    bool compile(std::string_view schema_json, std::string* err, bool strict = true);

    // Tool calls: start empty and add one entry per tool; each entry matches
    // {"name": <that name>, "args": <its parameters>}. finish_tools() sets the root to a fallback
    // used when the caller cannot tell which tool is being called: the name must be one of the
    // tools and args any object (a union over many tools would branch the matcher per tool).
    // If a tool's parameters cannot be enforced (as for compile()), error() is set and its entry
    // takes any object.
    void init_empty();
    int32_t add_tool(std::string_view name, std::string_view parameters_json, bool strict = true);  // returns the entry node
    void finish_tools(const std::vector<std::string>& names);

    // Why compile() / add_tool() gave up on a schema (the first problem since the last compile() /
    // init_*()); empty if none was given up.
    const std::string& error() const { return error_; }
    // The same for the last compile() / add_tool() alone.
    const std::string& last_error() const { return last_error_; }
    // Lenient mode: what is not enforced, e.g. "tool 'f': schema keyword 'if' is not supported"
    // (at most kMaxWarnings distinct notes since the last compile() / init_*()).
    static constexpr size_t kMaxWarnings = 16;
    const std::vector<std::string>& warnings() const { return warnings_; }

    int32_t resolve(int32_t idx) const;

private:
    std::string error_, last_error_;
    std::vector<std::string> warnings_;
    // What compiling may still spend, shared by all tools of a request (see Compiler).
    uint64_t work_left_ = 0;
    uint64_t bytes_left_ = 0;
    int32_t add_call_node(int32_t name_node, int32_t args_node);
};

uint64_t json_key_hash(std::string_view encoded_inner);

class JsonMatcher {
public:
    static constexpr int kMaxDepth = 32;
    // Readings of the text so far that are followed in parallel (undecided unions), and their
    // frames in total. Only live ones are ever copied. Past the limit the later ones are dropped.
    static constexpr int kMaxStacks = 256;
    static constexpr int kMaxFrames = 4096;

    // Plain-old-data on purpose: matchers are copied per candidate token.
    struct Frame {
        uint8_t kind;
        uint8_t st;
        uint8_t aux;
        uint8_t pad;
        int32_t node;
        uint32_t a;       // pos / count
        int32_t b;        // current prop index (objects) / literal id (true/false/null) / hex value
        uint64_t h;       // key hash / high surrogate / candidate range (literal sets)
        uint64_t set[4];  // objects: tracked properties seen
    };
    struct Head {
        uint16_t depth;
        uint16_t ws;
        uint16_t first;  // index of its first frame
        uint16_t done;   // root value finished
    };
    // The stack being worked on.
    struct Work {
        uint16_t depth;
        uint16_t ws;
        uint16_t done;
        Frame f[kMaxDepth];
    };
    // Stacks, packed.
    struct StackSet {
        int n;
        int n_frames;
        Head s[kMaxStacks];
        Frame f[kMaxFrames];
    };

    JsonMatcher() { cur_.n = 0; cur_.n_frames = 0; }  // the rest stays uninitialized on purpose
    JsonMatcher(const JsonMatcher& o) { *this = o; }
    JsonMatcher& operator=(const JsonMatcher& o);  // copies only the live stacks and frames

    void init(const JsonSchema* schema);
    void init(const JsonSchema* schema, int32_t root);
    bool advance(std::string_view bytes);              // false => rejected (state unchanged)
    bool advance_in_place(std::string_view bytes);     // false => rejected (state may be modified)
    bool accepts(std::string_view bytes) const;
    bool can_end() const;                              // the bytes so far form a complete document

private:
    const JsonSchema* schema_ = nullptr;
    bool mask_valid_ = false;
    uint64_t first_mask_[4] = {0, 0, 0, 0};
    StackSet cur_;

    bool step_byte(uint8_t c);
    size_t skip_text(std::string_view bytes);
    void feed(Work& s, uint8_t c, StackSet& out, bool& popped) const;
    void compute_first_mask();
    void frame_mask(const Frame* f, int depth, uint16_t ws, uint64_t mask[4]) const;
    void value_mask(int32_t node, int depth, uint64_t mask[4]) const;
    bool can_enter(const JsonSchemaNode& n, int depth, uint8_t c) const;
    bool fits(int32_t node, int depth) const;
    bool free_keys(const JsonSchemaNode& n, int depth) const;
    bool key_available(const JsonSchemaNode& n, const Frame& obj, int depth, size_t i) const;
    bool any_key(const JsonSchemaNode& n, const Frame& obj, int depth) const;
    bool stack_can_end(const Head& s) const;
};

} // namespace squid
