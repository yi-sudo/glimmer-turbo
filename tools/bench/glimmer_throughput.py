"""Throughput benchmark behind the README tables.

Usage: glimmer_throughput.py PORT CONCURRENCY MAX_TOKENS TAG [reasoning_effort]
Sends CONCURRENCY streaming chat requests at once (coding prompts, temperature 0) to an
OpenAI-compatible server on 127.0.0.1:PORT and prints one JSON line: tokens per second over
wall time (thinking tokens included), per-request rates, time to first token and, on this
engine, speculative-decoding counters. Environment: MODEL (served model name), START (index of
the first prompt).
"""
import json, sys, time, threading, urllib.request
PORT, C, NTOK, TAG = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
START = int(__import__("os").environ.get("START", "0"))
EFFORT = sys.argv[5] if len(sys.argv) > 5 else None
URL = f"http://127.0.0.1:{PORT}"
TASKS = [
 "a JSON parser and serializer written from scratch (no json module), including unicode escapes, numbers, and pretty printing",
 "a Markdown to HTML converter supporting headings, lists, nested lists, code blocks, links, emphasis, tables and blockquotes",
 "a regular expression engine using Thompson NFA construction, supporting groups, alternation, character classes and quantifiers",
 "a cache library offering LRU, LFU and TTL eviction policies behind one interface, with statistics and thread safety",
 "a tokenizer, recursive descent parser and tree-walking interpreter for a small language with variables, functions, if/while and closures",
 "a B-tree based key-value store with insert, delete, range scans and persistence to a file",
 "an HTTP/1.1 request parser and a small routing framework with path parameters, middleware and response building",
 "a diff utility implementing the Myers algorithm with unified diff output and patch application",
 "a task scheduler with a cron expression parser, priorities, retries with backoff and a simulated clock",
 "a dense matrix library with LU and QR decomposition, determinant, inverse, least squares and a linear system solver",
 "a spreadsheet engine with cell formulas, ranges, functions, a dependency graph, cycle detection and incremental recalculation",
 "a trie based autocomplete engine with fuzzy matching by edit distance, ranking and incremental updates",
 "an event-sourced bank ledger with commands, events, projections, snapshots and replay",
 "a pathfinding library with Dijkstra, A*, bidirectional search and jump point search on grids and weighted graphs",
 "a configuration parser for a TOML subset with tables, arrays, inline tables, typed values and schema validation with clear errors",
 "a rate limiter library with token bucket, leaky bucket, fixed window and sliding window log algorithms sharing one interface",
 "an in-memory SQL-like query engine supporting SELECT, WHERE, ORDER BY, GROUP BY with aggregates, LIMIT and inner JOIN, with its own parser",
 "a compression tool implementing Huffman coding and LZ77, with a container format, streaming API and round-trip verification",
 "a chess move generator with FEN parsing, legal move generation including castling, en passant and promotion, and perft counting",
 "a text template engine with variables, filters, loops, conditionals, includes, template inheritance and helpful error messages",
]
def prompt(i):
    return ("Write a complete, production-quality, single-file Python implementation of " + TASKS[(i + START) % len(TASKS)] +
            ". Requirements: full type hints, a docstring for every public class and function, thorough error handling, "
            "and a comprehensive unittest suite in the same file with at least 25 test methods covering edge cases. "
            "Output the entire file in one code block. Do not abbreviate, summarize or omit any part of the code.")
def metrics():
    out = {}
    try:
        for line in urllib.request.urlopen(URL + "/metrics", timeout=10).read().decode().splitlines():
            if line and not line.startswith("#"):
                k, _, v = line.rpartition(" ")
                try: out[k] = float(v)
                except ValueError: pass
    except Exception as e:
        out["_err"] = 0
    return out
def one(i, res):
    body = {"model": __import__("os").environ.get("MODEL", "muse-glimmer-1.5-30b"), "messages": [{"role": "user", "content": prompt(i)}], "stream": True,
            "stream_options": {"include_usage": True}, "max_tokens": NTOK, "temperature": 0}
    if EFFORT: body["reasoning_effort"] = EFFORT
    r = {"i": i, "t_submit": time.time(), "t_first": None, "t_last": None, "chunks": [], "usage": None, "finish": None, "err": None,
         "rchars": 0, "cchars": 0}
    try:
        req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3600) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"): continue
                d = line[5:].strip()
                if d == "[DONE]": break
                e = json.loads(d)
                if e.get("usage"): r["usage"] = e["usage"]
                for ch in e.get("choices") or []:
                    dl = ch.get("delta") or {}
                    c = dl.get("content") or ""; rs = dl.get("reasoning_content") or dl.get("reasoning") or ""
                    if c or rs:
                        now = time.time()
                        if r["t_first"] is None: r["t_first"] = now
                        r["t_last"] = now; r["chunks"].append((now, len(c) + len(rs)))
                        r["rchars"] += len(rs); r["cchars"] += len(c); r.setdefault("text", []).append(rs + c)
                    if ch.get("finish_reason"): r["finish"] = ch["finish_reason"]
    except Exception as ex:
        r["err"] = repr(ex)[:200]
    res[i] = r
m0 = metrics(); t0 = time.time(); res = [None] * C
th = [threading.Thread(target=one, args=(i, res)) for i in range(C)]
[t.start() for t in th]; [t.join() for t in th]
wall = time.time() - t0; m1 = metrics()
ok = [r for r in res if r and not r["err"] and r["usage"] and r["t_first"]]
bad = [r for r in res if r not in ok]
out = {"tag": TAG, "C": C, "ok": len(ok), "failed": len(bad), "errors": [b["err"] if b else "none" for b in bad][:3], "wall_s": round(wall, 1)}
if ok:
    toks = [r["usage"]["completion_tokens"] for r in ok]
    first = min(r["t_first"] for r in ok); last = max(r["t_last"] for r in ok)
    per = [(r["usage"]["completion_tokens"] - 1) / max(r["t_last"] - r["t_first"], 1e-6) for r in ok]
    w0 = max(r["t_first"] for r in ok); w1 = min(r["t_last"] for r in ok)
    steady = None
    if w1 > w0 + 1:
        tk = 0.0
        for r in ok:
            tot = sum(n for _, n in r["chunks"]) or 1
            inw = sum(n for t, n in r["chunks"] if w0 < t <= w1)
            tk += r["usage"]["completion_tokens"] * inw / tot
        steady = tk / (w1 - w0)
    rt = []
    for r in ok:
        d = (r["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens")
        if d is None: d = r["usage"]["completion_tokens"] * r["rchars"] / max(r["rchars"] + r["cchars"], 1)
        rt.append(d)
    ttft = [r["t_first"] - r["t_submit"] for r in ok]
    fin = {}
    for r in ok: fin[r["finish"]] = fin.get(r["finish"], 0) + 1
    out.update({"out_min": min(toks), "out_mean": round(sum(toks) / len(toks)), "out_max": max(toks), "finish": fin,
                "total_tps_decode": round(sum(toks) / (last - first), 1), "total_tps_wall": round(sum(toks) / wall, 1),
                "steady_tps": round(steady, 1) if steady else None, "steady_window_s": round(w1 - w0, 1),
                "per_req_mean": round(sum(per) / len(per), 1), "per_req_min": round(min(per), 1),
                "ttft_mean": round(sum(ttft) / len(ttft), 2), "ttft_max": round(max(ttft), 2),
                "reasoning_share": round(sum(rt) / max(sum(toks), 1), 3),
                "prompt_tokens": ok[0]["usage"]["prompt_tokens"]})
def d(k): return m1.get(k, 0) - m0.get(k, 0)
rounds = d("ninfer_spec_decode_rounds_total")
if rounds > 0:
    acc = d("ninfer_spec_decode_accepted_tokens_total"); dr = d("ninfer_spec_decode_draft_tokens_total")
    pos = []
    for i in range(15):
        a = d('ninfer_spec_decode_position_tokens_total{position="%d",kind="attempted"}' % i)
        b = d('ninfer_spec_decode_position_tokens_total{position="%d",kind="accepted"}' % i)
        if a > 0: pos.append(f"{int(b)}/{int(a)}")
    out["spec"] = {"rounds": int(rounds), "drafted_per_round": round(dr / rounds, 2), "accepted_per_round": round(acc / rounds, 2),
                   "tok_per_round": round(acc / rounds + 1, 2), "fallback": int(d("ninfer_spec_decode_fallback_steps_total")),
                   "bypass": int(d("ninfer_spec_decode_bypass_steps_total")), "pos": pos}
out["start"] = START
import hashlib, os
if os.environ.get("DUMP"):
    with open(os.environ["DUMP"], "w") as f:
        json.dump([{"i": r["i"], "task": (r["i"] + START) % len(TASKS), "text": "".join(r.get("text", []))} for r in res if r], f, ensure_ascii=False)
out["text_md5"] = [hashlib.md5("".join(r.get("text", [])).encode()).hexdigest()[:10] for r in res if r]
print(json.dumps(out, ensure_ascii=False), flush=True)
