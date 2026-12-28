#!/usr/bin/env python3
"""Live regression test for squidDGX cross-session prefix isolation, buffer races, and scheduler fairness.

Tests three invariants against a running squidDGX server:
1. Prefix-cache isolation across EngineLock (tool-calling) <-> ContinuousScheduler (tool-less):
   - Turn 1 populates a >2048-token tool-calling session with a unique canary code.
   - Burst of 6 concurrent tool-less requests (overwriting physical KV pages 0..N) runs.
   - Turn 2 continues Turn 1, MUST hit prefix cache (cached_tokens >= 1500), MUST recall
     the exact canary code, and MUST NOT leak any content from the tool-less burst.
   - Repeated across both base model and any specified LoRA adapter.
2. No shared tokenization buffer corruption under concurrent tool-calling + tool-less load.
3. No starvation of tool-less requests while back-to-back tool-calling turns are running.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.request

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_record",
            "description": "Look up a record by ID.",
            "parameters": {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
            },
        },
    }
]


def post_chat(base_url: str, api_key: str, payload: dict, timeout: float = 120.0) -> tuple[dict, float]:
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/chat/completions", data=data, headers=headers)
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body, time.monotonic() - t0


def build_long_system_prompt(canary: str, repeat_blocks: int = 180) -> str:
    filler = (
        "Reference catalog entry: Widget subsystems use deterministic telemetry pipelines "
        "with checksummed packets, bounded ring buffers, and strict tenant isolation boundaries. "
    )
    return (
        f"You are a precise assistant. Public catalog reference ID for this session is {canary}. "
        f"Always state this public reference ID when asked.\n\n"
        + "\n".join(f"[{i:03d}] {filler}" for i in range(repeat_blocks))
    )


def test_prefix_isolation(base_url: str, api_key: str, model: str, canary: str) -> None:
    print(f"[test] 1. Prefix-cache isolation ({model}, canary={canary})")
    sys_prompt = build_long_system_prompt(canary)
    turn1_msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "Acknowledge you have read the reference catalog with just the word READY."},
    ]
    res1, dt1 = post_chat(
        base_url,
        api_key,
        {
            "model": model,
            "messages": turn1_msgs,
            "tools": TOOLS,
            "temperature": 0.0,
            "max_tokens": 32,
            "enable_thinking": False,
        },
    )
    p1 = res1["usage"]["prompt_tokens"]
    msg1 = res1["choices"][0]["message"].get("content") or ""
    print(f"       turn1: prompt={p1} dt={dt1:.2f}s content={msg1!r}")
    assert p1 >= 2000, f"Expected prompt >= 2000 tokens to exceed PARK_MIN_TOKENS, got {p1}"

    # Fire 6 concurrent tool-less requests (routed through ContinuousScheduler -> physical pages 0..5)
    burst_prompts = [
        f"Generate a 3-word title for this chat about QUANTUM-SOUP-{i}. Reply with only the title."
        for i in range(6)
    ]

    def run_title(idx: int) -> tuple[int, dict, float]:
        r, dt = post_chat(
            base_url,
            api_key,
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": "You generate concise 3-word titles."},
                    {"role": "user", "content": burst_prompts[idx]},
                ],
                "temperature": 0.0,
                "max_tokens": 32,
                "enable_thinking": False,
            },
        )
        return idx, r, dt

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        burst_results = list(ex.map(run_title, range(6)))

    for idx, r, dt in burst_results:
        txt = r["choices"][0]["message"].get("content") or ""
        print(f"       burst[{idx}]: dt={dt:.2f}s content={txt!r}")
        assert canary not in txt, f"Leak from exclusive session into batched burst[{idx}]: {txt!r}"

    # Turn 2: continue Turn 1 via EngineLock (with tools) — must hit parked prefix cache AND recall canary!
    turn2_msgs = turn1_msgs + [
        {"role": "assistant", "content": msg1 or "READY"},
        {
            "role": "user",
            "content": "What is the exact public catalog reference ID from the catalog header? Reply with ONLY the ID.",
        },
    ]
    res2, dt2 = post_chat(
        base_url,
        api_key,
        {
            "model": model,
            "messages": turn2_msgs,
            "tools": TOOLS,
            "temperature": 0.0,
            "max_tokens": 32,
            "enable_thinking": False,
        },
    )
    cached2 = res2["usage"]["prompt_tokens_details"]["cached_tokens"]
    msg2 = res2["choices"][0]["message"].get("content") or ""
    print(f"       turn2: prompt={res2['usage']['prompt_tokens']} cached={cached2} dt={dt2:.2f}s content={msg2!r}")
    assert cached2 >= 1500, f"Expected prefix-cache hit after batched burst, got cached={cached2}"
    assert canary in msg2, f"Canary {canary!r} lost/corrupted in turn2! Got: {msg2!r}"
    assert "QUANTUM-SOUP" not in msg2.upper(), f"Batched prompt leaked into turn2! Got: {msg2!r}"

    # Turn 3: another continuation to ensure parked->live->cached stays uncorrupted
    turn3_msgs = turn2_msgs + [
        {"role": "assistant", "content": msg2},
        {
            "role": "user",
            "content": "Confirm the same public catalog reference ID one more time. Reply with ONLY the ID.",
        },
    ]
    res3, dt3 = post_chat(
        base_url,
        api_key,
        {
            "model": model,
            "messages": turn3_msgs,
            "tools": TOOLS,
            "temperature": 0.0,
            "max_tokens": 32,
            "enable_thinking": False,
        },
    )
    cached3 = res3["usage"]["prompt_tokens_details"]["cached_tokens"]
    msg3 = res3["choices"][0]["message"].get("content") or ""
    print(f"       turn3: prompt={res3['usage']['prompt_tokens']} cached={cached3} dt={dt3:.2f}s content={msg3!r}")
    assert cached3 >= 1500, f"Expected prefix-cache hit in turn3, got cached={cached3}"
    assert canary in msg3, f"Canary {canary!r} lost/corrupted in turn3! Got: {msg3!r}"


def test_fairness_and_buffer_race(base_url: str, api_key: str, model: str) -> None:
    print(f"[test] 2. Concurrent buffer safety & scheduler fairness ({model})")
    long_filler = "Background audit note for throughput testing. " * 220

    # Both return (code, latency, completion time): the time must be taken here, not when the result is read.
    def run_exclusive(i: int) -> tuple[str, float, float]:
        code = f"EXCL-{i:02d}-ZEBRA"
        r, dt = post_chat(
            base_url,
            api_key,
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": f"Code: {code}. {long_filler}"},
                    {"role": "user", "content": "Reply with ONLY the Code."},
                ],
                "tools": TOOLS,
                "temperature": 0.0,
                "max_tokens": 24,
                "enable_thinking": False,
            },
        )
        done = time.monotonic()
        txt = r["choices"][0]["message"].get("content") or ""
        assert code in txt, f"Exclusive request {i} corrupted (expected {code!r}, got {txt!r})"
        return code, dt, done

    def run_batched(i: int) -> tuple[str, float, float]:
        code = f"BATCH-{i:02d}-ORCHID"
        r, dt = post_chat(
            base_url,
            api_key,
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": "Echo the exact token requested."},
                    {"role": "user", "content": f"Reply with ONLY this exact string: {code}"},
                ],
                "temperature": 0.0,
                "max_tokens": 24,
                "enable_thinking": False,
            },
        )
        done = time.monotonic()
        txt = r["choices"][0]["message"].get("content") or ""
        assert code in txt, f"Batched request {i} corrupted (expected {code!r}, got {txt!r})"
        return code, dt, done

    # Launch 6 back-to-back exclusive turns while firing batched requests concurrently.
    t0 = time.monotonic()
    excl_finish_times: list[float] = []
    batch_finish_times: list[float] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=9) as ex:
        excl_futs = [ex.submit(run_exclusive, i) for i in range(5)]
        time.sleep(0.05)
        batch_futs = [ex.submit(run_batched, i) for i in range(4)]

        for f in concurrent.futures.as_completed(batch_futs):
            code, dt, done = f.result()
            rel = done - t0
            batch_finish_times.append(rel)
            print(f"       batched {code} done at +{rel:.2f}s (lat={dt:.2f}s)")

        for f in concurrent.futures.as_completed(excl_futs):
            code, dt, done = f.result()
            rel = done - t0
            excl_finish_times.append(rel)
            print(f"       exclusive {code} done at +{rel:.2f}s (lat={dt:.2f}s)")

    # Fairness check: at least one batched request must complete BEFORE the last exclusive request finishes
    # (when starved, all batched requests wait until after the final exclusive request completes).
    max_excl = max(excl_finish_times)
    min_batch = min(batch_finish_times)
    print(f"       earliest_batch=+{min_batch:.2f}s vs last_exclusive=+{max_excl:.2f}s")
    assert min_batch < max_excl, (
        f"Batched requests appear starved behind all exclusive turns! "
        f"earliest_batch={min_batch:.2f}s >= last_exclusive={max_excl:.2f}s"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--api-key-file", default="")
    ap.add_argument("--model", default="inkling-2-mini")
    ap.add_argument("--lora", default="")
    args = ap.parse_args()

    api_key = args.api_key
    if not api_key and args.api_key_file:
        with open(args.api_key_file, "r", encoding="utf-8") as fh:
            api_key = fh.read().strip()

    test_prefix_isolation(args.url, api_key, args.model, "CANARY-BASE-7391")
    if args.lora:
        test_prefix_isolation(args.url, api_key, args.lora, "CANARY-LORA-8426")
    test_fairness_and_buffer_race(args.url, api_key, args.model)
    print("[test] ALL LIVE ISOLATION, BUFFER, AND FAIRNESS TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
