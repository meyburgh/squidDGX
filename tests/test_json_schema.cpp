// JSON-schema constraint tests: which documents a schema admits, compile errors, and that the
// matcher never reaches a state from which nothing can follow.
#include "json_constraint.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

using squid::JsonMatcher;
using squid::JsonSchema;

static int g_checks = 0;
#define CHECK(x) do { ++g_checks; if (!(x)) { fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

static JsonSchema schema(const std::string& text) {
    JsonSchema s;
    std::string err;
    if (!s.compile(text, &err)) { fprintf(stderr, "schema %s: %s\n", text.c_str(), err.c_str()); std::abort(); }
    CHECK(s.error().empty());
    return s;
}
static bool prefix(const JsonSchema& s, const std::string& doc) {
    auto m = std::make_unique<JsonMatcher>();
    m->init(&s);
    return m->advance(doc);
}
static bool admits(const JsonSchema& s, const std::string& doc) {
    auto m = std::make_unique<JsonMatcher>();
    m->init(&s);
    return m->advance(doc) && m->can_end();
}
static bool fails(const std::string& text, const char* why) {
    JsonSchema s;
    std::string err;
    if (s.compile(text, &err)) return false;
    return !err.empty() && err == s.error() && err.find(why) != std::string::npos;
}

static void test_siblings() {
    JsonSchema s = schema(R"({"type":"object","properties":{"a":{"type":"string"},"b":{"type":"integer"}},
        "additionalProperties":false,"anyOf":[{"required":["a"]},{"required":["b"]}]})");
    CHECK(!prefix(s, "\"hello\"") && !prefix(s, "[") && !prefix(s, R"({"z)") && !prefix(s, R"({"a":5)"));
    CHECK(!admits(s, "{}"));
    CHECK(admits(s, R"({"a":"x"})") && admits(s, R"({"b":1})") && admits(s, R"({"b":1,"a":"x"})"));

    s = schema(R"({"allOf":[{"type":"object","required":["a"]},{"properties":{"b":{"type":"integer"}}}]})");
    CHECK(!prefix(s, "[") && !admits(s, "{}") && !prefix(s, R"({"b":"x)") && admits(s, R"({"a":[1],"b":2})"));

    s = schema(R"({"$ref":"#/$defs/base","required":["b"],"$defs":{"base":{"type":"object",
        "properties":{"a":{"type":"integer"},"b":{"type":"integer"}}}}})");
    CHECK(!admits(s, R"({"a":1})") && !prefix(s, R"({"b":"x)") && admits(s, R"({"b":1})"));

    s = schema(R"({"allOf":[{"type":"string"}],"maxLength":2})");
    CHECK(admits(s, R"("ab")") && !prefix(s, R"("abc)"));

    // anyOf and oneOf together; types and enums intersect
    s = schema(R"({"anyOf":[{"type":"string"},{"type":"integer"}],"oneOf":[{"type":"integer"},{"type":"null"}]})");
    CHECK(admits(s, "3") && !prefix(s, "3.") && !prefix(s, "\"") && !prefix(s, "n"));
    s = schema(R"({"type":"string","enum":["a",1,"b"],"anyOf":[{"enum":["b","c"]},{"const":"d"}]})");
    CHECK(admits(s, "\"b\"") && !prefix(s, "\"a") && !prefix(s, "\"c") && !prefix(s, "\"d") && !prefix(s, "1"));
    s = schema(R"({"type":"number","allOf":[{"type":["integer","string"]}]})");
    CHECK(admits(s, "1") && !prefix(s, "1.") && !prefix(s, "\""));

    // additionalProperties of one member applies to the names of another
    s = schema(R"({"allOf":[{"type":"object","properties":{"a":{}},"additionalProperties":{"type":"integer"}},
        {"properties":{"b":{}}}]})");
    CHECK(admits(s, R"({"a":"x","b":1})") && !prefix(s, R"({"b":")"));
    s = schema(R"({"allOf":[{"type":"object","properties":{"a":{}}}],"properties":{"b":{}},"unevaluatedProperties":false})");
    CHECK(admits(s, R"({"a":1,"b":1})") && !prefix(s, R"({"c)"));

    // $ref to any pointer, escaped and percent-encoded; a tree through a union
    s = schema(R"({"type":"object","properties":{"a":{"$ref":"#/properties/b~1%20c"},"b/ c":{"type":"integer"}}})");
    CHECK(!prefix(s, R"({"a":"s)") && admits(s, R"({"a":3})"));
    s = schema(R"({"$ref":"#/$defs/n","$defs":{"n":{"type":"object","properties":{"v":{"type":"integer"},
        "next":{"anyOf":[{"$ref":"#/$defs/n"},{"type":"null"}]}},"required":["v","next"],"additionalProperties":false}}})");
    CHECK(admits(s, R"({"v":1,"next":{"v":2,"next":null}})") && !admits(s, R"({"v":1,"next":{"v":2}})"));
    // A union that mentions itself adds nothing by doing so
    s = schema(R"({"anyOf":[{"$ref":"#"},{"type":"integer"}]})");
    CHECK(admits(s, "1") && !prefix(s, "\""));
}

static void test_tools() {
    JsonSchema s;
    s.init_empty();
    const char* params[] = {
        R"({"type":"object","properties":{"a":{"type":"string"}},"anyOf":[{"required":["a"]},{"required":["b"]}]})",
        R"({"anyOf":[{"type":"object","required":["a"]},{"type":"string"}]})",
        R"({"$ref":"#/$defs/A","$defs":{"A":{"properties":{"a":{"type":"string"}},"required":["a"]}}})",
        R"({"enum":["x",{"a":"s"}]})",
    };
    for (const char* p : params) {
        const int32_t e = s.add_tool("f", p);
        CHECK(s.error().empty());
        auto m = std::make_unique<JsonMatcher>();
        m->init(&s, e);
        CHECK(!m->advance(R"({"name":"f","args":")"));
        CHECK(!m->advance(R"({"name":"f","args":[)"));
        CHECK(!m->advance(R"({"name":"f","args":{}})"));
        CHECK(m->advance(R"({"name":"f","args":{"a":"s"}})") && m->can_end());
    }
    // An unenforceable schema is reported, and its entry still takes any object.
    const int32_t bad = s.add_tool("g", R"({"type":"object","properties":{"a":{"$ref":"other.json#/x"}}})");
    CHECK(s.error().find("tool 'g'") == 0 && s.error().find("other.json") != std::string::npos);
    auto m = std::make_unique<JsonMatcher>();
    m->init(&s, bad);
    CHECK(m->advance(R"({"name":"g","args":{"a":1}})") && m->can_end());
    s.init_empty();
    CHECK(s.error().empty());
    s.add_tool("h", R"({"type":"array"})");
    CHECK(!s.error().empty());
}

static void test_limits() {
    std::string u = R"({"anyOf":[)";
    for (int i = 0; i < 200; ++i) {
        if (i) u += ",";
        u += R"({"type":"object","properties":{"kind":{"const":"k)" + std::to_string(i) + R"("},"v)" + std::to_string(i) +
             R"(":{"type":"integer"}},"required":["kind"],"additionalProperties":false})";
    }
    JsonSchema s = schema(u + "]}");
    for (int i = 0; i < 200; ++i) {
        const std::string n = std::to_string(i), other = std::to_string((i + 1) % 200);
        CHECK(admits(s, R"({"kind":"k)" + n + R"(","v)" + n + R"(":1})"));
        CHECK(!admits(s, R"({"kind":"k)" + n + R"(","v)" + other + R"(":1})"));
        CHECK(admits(s, R"({"v)" + n + R"(":1,"kind":"k)" + n + R"("})"));
    }
    std::string e = R"({"enum":[)", c = R"({"anyOf":[)";
    for (int i = 0; i < 3000; ++i) {
        if (i) { e += ","; c += ","; }
        e += i % 2 ? std::to_string(i) : "\"v" + std::to_string(i) + "\"";
        c += R"({"const":"v)" + std::to_string(i) + "\"}";
    }
    s = schema(e + "]}");
    for (int i = 0; i < 3000; ++i) {
        CHECK(admits(s, i % 2 ? std::to_string(i) : "\"v" + std::to_string(i) + "\""));
        CHECK(!admits(s, i % 2 ? "\"v" + std::to_string(i) + "\"" : std::to_string(i)));
    }
    s = schema(c + "]}");
    CHECK(admits(s, "\"v2999\"") && !prefix(s, "\"v3000"));

    auto required = [](int props, int req) {
        std::string t = R"({"type":"object","additionalProperties":false,"properties":{)", l;
        for (int i = 0; i < props; ++i) t += (i ? ",\"p" : "\"p") + std::to_string(i) + R"(":{"type":"null"})";
        for (int i = 0; i < req; ++i) l += (i ? ",\"p" : "\"p") + std::to_string(i) + "\"";
        return t + R"(},"required":[)" + l + "]}";
    };
    auto doc = [](int n) {
        std::string d = "{";
        for (int i = 0; i < n; ++i) d += (i ? ",\"p" : "\"p") + std::to_string(i) + "\":null";
        return d + "}";
    };
    s = schema(required(250, 250));
    CHECK(!admits(s, doc(64)) && !admits(s, doc(249)) && admits(s, doc(250)));
    s = schema(required(400, 200));
    CHECK(!admits(s, doc(199)) && admits(s, doc(200)) && admits(s, doc(400)));
    CHECK(fails(required(300, 300), "required"));

    // Any JSON value can be a literal, written compactly
    s = schema(R"({"enum":[{"a": [1, 2]}, [ ], "x"]})");
    CHECK(admits(s, R"({"a":[1,2]})") && admits(s, "[]") && !prefix(s, R"({"b)"));

    // Tuples
    s = schema(R"({"type":"array","prefixItems":[{"type":"integer"},{"type":"string"}],"items":false,"minItems":2})");
    CHECK(admits(s, R"([1,"a"])") && !admits(s, "[1]") && !prefix(s, R"(["a)") && !prefix(s, R"([1,"a",)"));
    s = schema(R"({"items":[{"type":"integer"}],"additionalItems":{"type":"string"}})");
    CHECK(admits(s, R"([1,"a","b"])") && !prefix(s, "[1,2"));
}

static void test_errors() {
    CHECK(fails("false", "no JSON value"));
    CHECK(fails(R"({"type":"object","properties":{"x":false},"required":["x"]})", "no JSON value"));
    CHECK(fails(R"({"type":"string","minLength":3,"maxLength":2})", "no JSON value"));
    CHECK(fails(R"({"type":"array","minItems":1,"items":false})", "no JSON value"));
    CHECK(fails(R"({"allOf":[{"type":"string"},{"type":"integer"}]})", "no JSON value"));
    CHECK(fails(R"({"type":"object","properties":{"c":{"$ref":"#"}},"required":["c"]})", "no JSON value"));
    CHECK(fails(R"({"$ref":"#/$defs/nope"})", "nope"));
    CHECK(fails(R"({"$ref":"https://example.com/x"})", "example.com"));
    CHECK(fails(R"({"if":{"type":"string"},"then":{"maxLength":1}})", "'if'"));
    CHECK(fails(R"({"not":{"type":"string"}})", "'not'"));
    CHECK(fails("{", "valid JSON"));
    std::string u = R"({"anyOf":[)";
    for (int i = 0; i < 257; ++i) u += (i ? "," : "") + (R"({"type":"object","required":["k)" + std::to_string(i) + "\"]}");
    CHECK(fails(u + "]}", "256"));
    // Hostile schemas fail fast instead of exhausting the stack or time
    std::string chain = R"({"$ref":"#/$defs/d0","$defs":{)", all = R"({"allOf":[)", prod = R"({"allOf":[)";
    for (int i = 0; i < 5000; ++i) chain += "\"d" + std::to_string(i) + R"(":{"$ref":"#/$defs/d)" + std::to_string(i + 1) + "\"},";
    for (int i = 0; i < 20000; ++i) all += i ? R"(,{"minLength":1})" : R"({"minLength":1})";
    for (int i = 0; i < 40; ++i) prod += (i ? "," : "") + (R"({"anyOf":[{"minLength":)" + std::to_string(i) + R"(},{"maxLength":)" + std::to_string(100 + i) + "}]}");
    CHECK(fails(chain + R"("d5000":{}}})", "too many"));
    CHECK(fails(all + "]}", "too many"));
    CHECK(fails(prod + "]}", "too many"));

    // Annotations and validation keywords that are not enforced stay accepted
    JsonSchema s = schema(R"({"$schema":"x","$id":"y","title":"t","description":"d","default":1,"examples":[1],"type":"object",
        "properties":{"n":{"type":"integer","minimum":1,"maximum":5,"exclusiveMinimum":0,"multipleOf":2},
        "s":{"type":"string","pattern":"^a","format":"date","contentEncoding":"base64","x-foo":{}},
        "l":{"type":"array","uniqueItems":true,"contains":{}},"o":{"type":"object","propertyNames":{"pattern":"a"},
        "patternProperties":{"^x":{"type":"integer"}},"additionalProperties":false,"minProperties":1},
        "q":{"type":"string","nullable":true,"readOnly":true,"deprecated":true},"e":{"enum":[]},"w":{"type":"whatever"},
        "never":{"not":{}},"ok":{"not":false}}})");
    CHECK(admits(s, R"({"n":9,"s":"b","l":[1,1],"o":{"x1":1},"q":null,"e":1,"w":[],"ok":1})"));
    CHECK(!prefix(s, R"({"o":{"x1":")") && !prefix(s, R"({"never":)"));
}

static JsonSchema lenient(const std::string& text) {
    JsonSchema s;
    std::string err;
    if (!s.compile(text, &err, false)) { fprintf(stderr, "schema %s: %s\n", text.c_str(), err.c_str()); std::abort(); }
    CHECK(s.error().empty() && s.last_error().empty());
    return s;
}
static bool warned(const JsonSchema& s, const char* what) {
    for (const std::string& w : s.warnings()) if (w.find(what) != std::string::npos) return true;
    return false;
}

static void test_lenient() {
    // One keyword that is not supported costs only its own constraint.
    struct { const char* extra; const char* note; } cases[] = {
        {R"("if":{"properties":{"n":{"const":1}}},"then":{"required":["n"]})", "'if'"},
        {R"("dependentRequired":{"n":["path"]})", "'dependentRequired'"},
        {R"("dependentSchemas":{"n":false})", "'dependentSchemas'"},
        {R"("dependencies":{"n":["path"]})", "'dependencies'"},
        {R"("not":{"required":["z"]})", "'not'"},
        {R"("$dynamicRef":"#x")", "'$dynamicRef'"},
        {R"("$ref":"https://example.com/x.json")", "example.com"},
        {R"("$ref":"#/$defs/nope")", "nope"},
        {R"("allOf":[{"$ref":"#gone"},{"if":{}}])", "#gone"},
    };
    for (const auto& c : cases) {
        const std::string text = R"({"type":"object","properties":{"path":{"type":"string"},"n":{"type":"integer"}},"required":["path"],)" + std::string(c.extra) + "}";
        CHECK(fails(text, c.note));
        JsonSchema s = lenient(text);
        CHECK(warned(s, c.note));
        CHECK(!admits(s, "{}") && !prefix(s, R"({"path":3)") && !prefix(s, R"({"path":"a","n":"1)") && admits(s, R"({"path":"a","n":1})"));
        // The same inside a tool, among others
        s.init_empty();
        CHECK(s.warnings().empty());
        const int32_t good = s.add_tool("g", R"({"type":"object","required":["q"]})", false), e = s.add_tool("f", text, false);
        CHECK(s.error().empty() && warned(s, "tool 'f': ") && warned(s, c.note) && !warned(s, "tool 'g'"));
        auto m = std::make_unique<JsonMatcher>();
        m->init(&s, e);
        CHECK(!m->advance(R"({"name":"f","args":{}})") && !m->advance(R"({"name":"f","args":{"path":3)"));
        CHECK(m->advance(R"({"name":"f","args":{"path":"a"}})") && m->can_end());
        m->init(&s, good);
        CHECK(!m->advance(R"({"name":"g","args":{}})"));
    }
    // Elsewhere in the schema, the rest of the same node included
    JsonSchema s = lenient(R"({"type":"object","properties":{"a":{"type":"string","maxLength":2,"$ref":"x.json"},"b":{"enum":[1,"q"],"if":{}}},"required":["a","b"]})");
    CHECK(admits(s, R"({"a":"xy","b":1})") && !prefix(s, R"({"a":"xyz)") && !prefix(s, R"({"a":1)") && !prefix(s, R"({"b":2)"));

    // A required part nothing can satisfy: only that part becomes free.
    s = lenient(R"({"type":"object","properties":{"o":{"type":"object","properties":{"bad":{"type":"string","minLength":3,"maxLength":2},"ok":{"type":"integer"}},
        "required":["bad","ok"]},"opt":false},"required":["o"]})");
    CHECK(warned(s, "no JSON value can satisfy"));
    CHECK(admits(s, R"({"o":{"bad":[1],"ok":1}})") && !admits(s, R"({"o":{"ok":1}})") && !prefix(s, R"({"o":{"ok":")") && !prefix(s, R"({"opt":)"));
    s = lenient(R"({"$ref":"#/$defs/n","$defs":{"n":{"type":"object","properties":{"v":{"type":"integer"},"next":{"$ref":"#/$defs/n"}},"required":["v","next"]}}})");
    CHECK(admits(s, R"({"v":1,"next":2})") && !admits(s, R"({"v":1})") && !prefix(s, R"({"v":")"));
    s = lenient(R"({"type":"array","items":{"allOf":[{"type":"string"},{"type":"integer"}]},"minItems":2})");
    CHECK(admits(s, "[1,2]") && !admits(s, "[1]"));
    // Nothing sensible left
    std::string err;
    for (const char* t : {"false", R"({"allOf":[{"type":"string"},{"type":"integer"}]})", "{"}) CHECK(!s.compile(t, &err, false) && !err.empty() && err == s.error());
    s.init_empty();
    s.add_tool("h", R"({"type":"array"})", false);
    CHECK(s.last_error().find("tool 'h'") == 0);
    s.add_tool("i", R"({"type":"object"})", false);
    CHECK(s.last_error().empty() && s.error().find("tool 'h'") == 0);

    // Limits: the node in question loses the constraint, its neighbours keep theirs.
    std::string u, req, prod;
    for (int i = 0; i < 300; ++i) {
        u += (i ? "," : "") + (R"({"type":"object","required":["k)" + std::to_string(i) + "\"]}");
        req += (i ? ",\"p" : "\"p") + std::to_string(i) + "\"";
    }
    for (int i = 0; i < 40; ++i) prod += (i ? "," : "") + (R"({"anyOf":[{"minLength":)" + std::to_string(i % 3) + R"(},{"maxLength":)" + std::to_string(100 + i) + "}]}");
    s = lenient(R"({"type":"object","properties":{"u":{"anyOf":[)" + u + R"(]},"r":{"type":"object","required":[)" + req + R"(]},"p":{"type":"string","maxLength":4,"allOf":[)" +
                prod + R"(]},"n":{"type":"integer"}},"required":["n"]})");
    CHECK(warned(s, "256 alternatives") && warned(s, "256 required") && warned(s, "too many combinations"));
    CHECK(admits(s, R"({"u":{},"p":"abcd","n":1})") && !prefix(s, R"({"u":1)") && !admits(s, R"({"r":{},"n":1})") && !prefix(s, R"({"p":"abcde)") && !admits(s, "{}"));

    // Anchors, and the document's own $id
    s = schema(R"({"$id":"https://e.com/s","type":"object","properties":{"a":{"$ref":"#A"},"b":{"$ref":"https://e.com/s#/$defs/x"},"c":{"$ref":"https://e.com/s#A"}},
        "$defs":{"x":{"$anchor":"A","type":"integer"}}})");
    for (const char* k : {"a", "b", "c"}) CHECK(admits(s, "{\"" + std::string(k) + "\":1}") && !prefix(s, "{\"" + std::string(k) + "\":\""));
    // A value checked against a schema that refers to itself
    s = schema(R"({"enum":[{"a":1},{"a":2}],"properties":{"a":{"$ref":"#/$defs/r"}},"$defs":{"r":{"anyOf":[{"$ref":"#/$defs/r"},{"const":2}]}}})");
    CHECK(admits(s, R"({"a":2})") && !prefix(s, R"({"a":1)"));
}

#ifdef __SANITIZE_ADDRESS__
constexpr double kSlow = 10.0;
#else
constexpr double kSlow = 1.0;
#endif

// Hostile schemas: whatever the outcome, neither the time nor the size may explode.
static void test_cost() {
    auto join = [](int n, auto f) { std::string r; for (int i = 0; i < n; ++i) { if (i) r += ','; r += f(i); } return r; };
    auto num = [](int i) { return std::to_string(i); };
    auto refs = [&](int n, const std::string& def) {
        return R"({"type":"object","properties":{"first":{"type":"integer"},)" + join(n, [&](int i) { return "\"p" + num(i) + R"(":{"$ref":"#/$defs/d","minItems":)" + num(i) + "}"; }) +
               R"(},"required":["first"],"$defs":{"d":)" + def + "}}";
    };
    auto required = [&](int m) {
        return R"({"enum":[{)" + join(m, [&](int i) { return "\"k" + num(i) + "\":0"; }) + R"(}],"required":[)" + join(m, [&](int) { return "\"k" + num(m - 1) + "\""; }) + "]}";
    };
    auto any = [&](int n) { return join(n, [&](int i) { return R"({"anyOf":[{"minLength":)" + num(i) + R"(},{"maxLength":)" + num(100 + i) + "}]}"; }); };
    const std::pair<const char*, std::string> cases[] = {
        {"required x enum, 30 refs", refs(30, required(20000))},
        {"required x enum, 300 refs", refs(300, required(10000))},
        {"prefixItems", refs(4000, R"({"type":"array","prefixItems":[)" + join(20000, [&](int i) { return R"({"minLength":)" + num(i) + "}"; }) + "]}")},
        {"unknown keywords", refs(4000, "{" + join(40000, [&](int i) { return "\"x" + num(i) + "\":0"; }) + "}")},
        {"type list", refs(4000, R"({"type":[)" + join(40000, [](int) { return "\"string\""; }) + "]}")},
        {"allOf of nothing", refs(1000, R"({"allOf":[)" + join(55000, [](int) { return "true"; }) + "]}")},
        {"allOf x anyOf", refs(3000, R"({"allOf":[)" + any(40) + "]}")},
        {"allOf x anyOf, never", refs(3000, R"({"allOf":[)" + any(30) + ",false]}")},
        {"many properties", refs(4000, R"({"properties":{)" + join(20000, [&](int i) { return "\"q" + num(i) + "\":{}"; }) + "}}")},
        {"long const", refs(4000, R"({"const":")" + std::string(1000000, 'x') + "\"}")},
        {"enum x anyOf", refs(4000, R"({"enum":[)" + join(10000, [&](int i) { return "{\"a\":" + num(i) + "}"; }) + R"(],"properties":{"a":{"anyOf":[)" +
                                    join(100, [&](int i) { return R"({"const":-)" + num(i + 1) + "}"; }) + "]}}}")},
        {"enum x enum", refs(1, R"({"allOf":[)" + join(3, [&](int k) { return R"({"enum":[)" + join(20000, [&](int i) { return num(i * (k + 1)); }) + "]}"; }) + "]}")},
    };
    double worst = 0.0;
    size_t most = 0;
    auto timed = [&](const char* name, auto run) {
        const auto t0 = std::chrono::steady_clock::now();
        run();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (s > 5.0 * kSlow) fprintf(stderr, "%s: %.1f s\n", name, s);
        CHECK(s <= 5.0 * kSlow);  // takes about 0.2 s; the rest is for busy machines
        worst = std::max(worst, s);
    };
    for (const auto& [name, text] : cases) {
        JsonSchema s;
        std::string err;
        timed(name, [&] { (void)s.compile(text, &err); });
        timed(name, [&] { CHECK(s.compile(text, &err, false)); });
        most = std::max(most, s.nodes.size());
        CHECK(s.nodes.size() <= 70000);
        CHECK(!admits(s, "{}") && !prefix(s, R"({"first":")") && admits(s, R"({"first":1})"));  // the top is still enforced
    }
    // All tools of a request share one budget.
    const std::string params = R"({"type":"object","properties":{"a":{"allOf":[)" + any(40) + "]}}}";
    timed("many tools", [&] { JsonSchema s; s.init_empty(); for (int i = 0; i < 5000; ++i) s.add_tool("t", params, false); CHECK(s.warnings().size() <= JsonSchema::kMaxWarnings); });
    printf("[test_json_schema] hostile schemas: at most %.2f s, %zu nodes\n", worst, most);

    // 256 undecided alternatives must not make every candidate token expensive.
    JsonSchema s = schema(R"({"anyOf":[)" + join(256, [&](int i) { return R"({"type":"object","properties":{"text":{"type":"string","maxLength":)" + num(20 + i) + R"(}},"required":["text","z)" + num(i) + "\"]}"; }) + "]}");
    auto m = std::make_unique<JsonMatcher>();
    m->init(&s);
    CHECK(m->advance(R"({"text":"hello )"));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 2000; ++i) CHECK(m->accepts("something") && m->accepts("\xC3\xA9t\xC3\xA9") && !m->accepts("some\n"));
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 6000;
    printf("[test_json_schema] 256 open alternatives: %.2f us per text candidate\n", us);
    CHECK(us < 15.0 * kSlow);
    CHECK(m->advance(std::string(200, 'x')) && m->advance("\",\"z255\":1}") && m->can_end());  // only the longest are left
}

// Text is taken in runs: that must be the same as byte by byte, also where only some alternatives have room left.
static void test_text_runs() {
    JsonSchema s = schema(R"({"anyOf":[{"type":"array","items":{"type":"string","maxLength":5}},{"type":"array","items":{"type":"string","minLength":3,"maxLength":9}},{"type":"array","minItems":2}]})");
    std::mt19937 rng(5);
    const char* parts[] = {"a", "bc", "\xC3\xA9", "\xE2\x82\xAC", "\xF0\x9F\x98\x80", "\\n", "\\u00e9", "\"", "\",\"", "\"]", "\xE2", "\x82", "\n", " ", "\xED\xA0\x80"};
    auto a = std::make_unique<JsonMatcher>(), b = std::make_unique<JsonMatcher>();
    for (int k = 0; k < 4000; ++k) {
        a->init(&s);
        CHECK(a->advance("[\""));
        *b = *a;
        for (int i = 0; i < 6; ++i) {
            std::string t;
            for (uint32_t n = 1 + rng() % 5; n-- > 0;) t += parts[rng() % std::size(parts)];
            bool one = true;
            for (const char& c : t) one = one && b->advance_in_place({&c, 1});
            CHECK(a->accepts(t) == one && a->advance(t) == one);
            if (!one) break;
            CHECK(a->can_end() == b->can_end());
            for (int c = 0; c < 256; ++c) { const char ch = static_cast<char>(c); CHECK(a->accepts({&ch, 1}) == b->accepts({&ch, 1})); }
        }
    }
}

static void test_strings() {
    JsonSchema any = schema("{}");
    auto str = [](const char* s) { return "\"" + std::string(s) + "\""; };
    for (const char* ok : {"\xC2\x80", "\xE0\xA0\x80", "\xED\x9F\xBF", "\xEE\x80\x80", "\xF0\x90\x80\x80", "\xF4\x8F\xBF\xBF",
                           "\\uD83D\\uDE00", "\\ud7ff", "\\ue000", "\\u00e9"}) CHECK(admits(any, str(ok)));
    for (const char* bad : {"\xE0\x9F", "\xED\xA0", "\xF0\x8F", "\xF4\x90", "\xC1", "\xF5", "\x80", "\\udc", "\\uDf",
                            "\\ud83dx", "\\ud83d\\n", "\\ud83d\\u0", "\\ud83d\\ud8"}) CHECK(!prefix(any, "\"" + std::string(bad)));
}

// Follows random valid bytes. In every state the first-byte mask must match exactly what the matcher takes,
// and something must be able to follow unless the document may end there.
static void walk(const char* text, uint32_t seed, int walks, int steps, long* n_states, FILE* dump) {
    JsonSchema s = schema(text);
    std::mt19937 rng(seed);
    auto m = std::make_unique<JsonMatcher>(), raw = std::make_unique<JsonMatcher>();
    for (int w = 0; w < walks; ++w) {
        m->init(&s);
        std::string doc;
        for (int k = 0; k < steps; ++k) {
            uint8_t ok[256];
            int n = 0;
            for (int c = 0; c < 256; ++c) {
                const char ch = static_cast<char>(c);
                *raw = *m;
                const bool takes = raw->advance_in_place({&ch, 1});
                CHECK(takes == m->accepts({&ch, 1}));
                if (takes) ok[n++] = static_cast<uint8_t>(c);
            }
            ++*n_states;
            if (n == 0) { if (!m->can_end()) { fprintf(stderr, "dead end: %s after %s\n", text, doc.c_str()); std::abort(); } break; }
            uint8_t c = ok[rng() % static_cast<uint32_t>(n)];
            const bool closing = k > steps / 2;
            for (int t = 0; t < 6; ++t) {
                const uint8_t q = ok[rng() % static_cast<uint32_t>(n)];
                const bool want = closing ? std::strchr("\"}]", q) != nullptr && q : (q > 0x20 && q < 0x7f);
                if (want) { c = q; break; }
            }
            const char ch = static_cast<char>(c);
            CHECK(m->advance({&ch, 1}));
            doc.push_back(ch);
        }
        if (dump && m->can_end()) fprintf(dump, "%s\x1e%s\x1e", text, doc.c_str());
    }
}

static const char* kWalkSchemas[] = {
    R"({"type":"object"})",
    "{}",
    R"({"type":"object","properties":{"x":false,"y":{"type":"string","minLength":2,"maxLength":3}}})",
    R"({"type":"array","prefixItems":[{"type":"integer"},{"enum":[1,10,12.5,"a"]}],"items":false,"minItems":2})",
    R"({"type":"array","items":{"anyOf":[{"type":"integer"},{"type":"null"},{"type":"string","maxLength":2},{"type":"array","items":{"type":"boolean"},"maxItems":1}]},"minItems":1,"maxItems":3})",
    R"({"type":"object","properties":{"c":{"$ref":"#"},"d":{"$ref":"#"}},"additionalProperties":false})",
    R"({"type":"object","properties":{"c":{"anyOf":[{"$ref":"#"},{"type":"null"}]},"k":{"const":1}},"required":["c","k"],"additionalProperties":false})",
    R"({"type":"array","minItems":1,"items":{"anyOf":[{"$ref":"#"},{"type":"number"}]}})",
    R"({"anyOf":[{"type":"object","properties":{"kind":{"const":"a"},"v":{"type":"integer"}},"required":["kind","v"],"additionalProperties":false},
        {"type":"object","properties":{"kind":{"const":"ab"},"w":{"type":"boolean"}},"required":["kind"],"additionalProperties":false},
        {"type":"object","properties":{"kind":{"enum":["c","d"]}},"required":["kind"],"additionalProperties":{"type":"null"}},{"type":"number"}]})",
    R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"string"}},"additionalProperties":false,"anyOf":[{"required":["a"]},{"required":["b"]}]})",
};

static void test_walks(FILE* dump) {
    long states = 0;
    uint32_t seed = 1;
    for (const char* t : kWalkSchemas) walk(t, seed++, 60, 90, &states, dump);
    // Only opening more levels: the nesting limit must not be a dead end either.
    for (const char* t : {R"({"type":"object","properties":{"c":{"$ref":"#"}},"required":["l"],"additionalProperties":{"type":"object","required":["m"]}})",
                          R"({"type":"array","items":{"$ref":"#"}})", "{}"}) {
        JsonSchema s = schema(t);
        auto m = std::make_unique<JsonMatcher>();
        m->init(&s);
        for (int k = 0; k < 600 && !m->can_end(); ++k) {
            bool moved = false;
            for (const char* next : {"{", "[", "\"c\":", "\"l\":", "\"m\":", "\"", ",", "]", "}", "1"}) {
                if (m->advance(next)) { moved = true; break; }
            }
            CHECK(moved);
        }
    }
    // Numbers stop at the length limit only where they are complete.
    JsonSchema num = schema(R"({"type":"number"})");
    for (const char* tail : {".", "e", "e+", "-"}) {
        for (int len = 30; len <= 41; ++len) {
            auto m = std::make_unique<JsonMatcher>();
            m->init(&num);
            if (!m->advance(std::string(static_cast<size_t>(len), '7') + tail)) continue;
            CHECK(m->can_end() || m->accepts("1"));
        }
    }
    printf("[test_json_schema] %ld random states, no dead ends, masks exact\n", states);
}

static void bench() {
    JsonSchema s = schema(R"({"type":"object","additionalProperties":false,"required":["name","kind","tags"],"properties":{"name":{"type":"string"},
        "kind":{"enum":["bar","line","pie"]},"tags":{"type":"array","items":{"type":"object","properties":{"k":{"type":"string"},"n":{"type":"integer"}}}}}})");
    const std::vector<std::string> toks = {"{\"", "name", "\":", " \"", "hello", " there", " world", "\",", " \"", "kind", "\":", "\"", "pie", "\",",
        "\"tags", "\":[", "{\"", "k", "\":\"", "some", " longer", " text", " value", "\",\"", "n", "\":", "42", "},{\"", "k", "\":\"", "x", "\"}", "]}"};
    auto m = std::make_unique<JsonMatcher>();
    const int reps = 20000;
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
        m->init(&s);
        for (const auto& t : toks) { if (!m->accepts(t) || !m->advance(t)) std::abort(); }
    }
    const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
    printf("[test_json_schema] accepts+advance: %.0f ns/token\n", ns / reps / static_cast<double>(toks.size()));
}

int main(int argc, char** argv) {
    if (argc > 1 && !std::strcmp(argv[1], "bench")) { bench(); return 0; }
    FILE* dump = (argc > 2 && !std::strcmp(argv[1], "dump")) ? std::fopen(argv[2], "wb") : nullptr;
    test_siblings();
    test_tools();
    test_limits();
    test_errors();
    test_lenient();
    test_cost();
    test_text_runs();
    test_strings();
    test_walks(dump);
    if (dump) std::fclose(dump);
    printf("[test_json_schema] all %d checks passed\n", g_checks);
}
