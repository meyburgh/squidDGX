"""Interleaved conversations sharing a long system prompt must each keep their own prefix cache.

Before the fix, a request from one conversation overwrote another's cache past the shared system
prompt, so every interleaved turn fell back to the system-prompt checkpoint.

usage: test_interleaved_conversations.py BASE_URL   (env SQUID_KEY = bearer)
"""
import json, os, random, sys, urllib.request

URL = sys.argv[1].rstrip("/")
KEY = os.environ.get("SQUID_KEY", "")
_words = ("river stone lantern copper meadow signal harbor violet engine quiet ledger marble orbit "
          "thistle canyon beacon walnut fabric glacier pepper saddle timber velvet anchor prism "
          "cobalt willow furnace parcel summit ember hollow garnet tundra relay mosaic").split()


def text(seed, n):
    rng = random.Random(seed)
    return "\n".join(f"{i}. " + " ".join(rng.choice(_words) for _ in range(12)) for i in range(n))


TOOLS = [{"type": "function", "function": {"name": "noop", "description": "Does nothing.",
                                          "parameters": {"type": "object", "properties": {}}}}]
SYSTEM = "You are a careful assistant. Reference material follows.\n\n" + text(1, 600)
fails = []


def chat(msgs):
    body = {"model": "inkling-2-mini", "temperature": 0, "max_tokens": 32, "tools": TOOLS,
            "messages": [{"role": "system", "content": SYSTEM}] + msgs}
    h = {"Content-Type": "application/json"}
    if KEY:
        h["Authorization"] = "Bearer " + KEY
    r = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers=h)
    with urllib.request.urlopen(r, timeout=600) as resp:
        j = json.loads(resp.read())
    u = j["usage"]
    return (j["choices"][0]["message"].get("content") or ""), u["prompt_tokens"], u["prompt_tokens_details"]["cached_tokens"]


convs = {}
for name, off in (("A", 2), ("B", 3), ("C", 4)):
    convs[name] = {"msgs": [{"role": "user", "content": f"Conversation {name}. Notes:\n" + text(off, 250) + "\n\nList three key points."}], "prev": 0}

for turn in range(3):
    for name, cv in convs.items():
        text, p, c = chat(cv["msgs"])
        ok = turn == 0 or c >= cv["prev"]
        print(f"turn {turn} {name}: prompt={p} cached={c} prev_prompt={cv['prev']} {'PASS' if ok else 'FAIL'}")
        if not ok:
            fails.append(f"{name}{turn}")
        cv["prev"] = p
        cv["msgs"] += [{"role": "assistant", "content": text or "ok"},
                       {"role": "user", "content": f"Turn {turn + 1}: expand on point {turn + 1}."}]
print("FAILED: " + ", ".join(fails) if fails else "ALL PASS")
sys.exit(1 if fails else 0)
