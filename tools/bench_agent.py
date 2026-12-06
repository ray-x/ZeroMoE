#!/usr/bin/env python3
"""Agent-task benchmark over an OpenAI-compatible chat endpoint (ZeroMoE server, Strata, llama-server).

A small coding agent works in a throwaway copy of bench/agent/project with five tools (list_dir, read_file, grep,
edit_file, run_tests). Two modes:

  replay  Every engine sees byte-identical conversations. A scripted "oracle" agent solves each task; before each of
          its steps the model is asked for the next assistant turn (temperature 0, capped output) on the oracle's
          history. Measures what an agent session costs an engine: time to first token as the context grows, prompt
          tokens read vs reused from the conversation cache, decode speed on short tool-call turns, and whether the
          model's call matches the oracle's (tool name, exact arguments).
  live    The model drives the loop itself until it answers without a tool call or hits --max-turns. The score is
          objective: the project's tests pass (fix tasks) or the final answer holds the expected facts (log tasks).

  python3 -I tools/bench_agent.py --oracle-check                       # no server: proves every task is solvable
  python3 -I tools/bench_agent.py --url http://127.0.0.1:8080 --mode replay --out DIR [--model NAME] [--runs 2]

Standard library only. Speeds come from the client's own clock over the SSE stream (the same for every engine); the
server's `usage` supplies token counts and cached prompt tokens when it reports them.
"""
from __future__ import annotations

import argparse
import http.client
import json
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "bench" / "agent" / "project"
SYSTEM = (
    "You are a coding agent working in a small Python project. Use the tools to look at files, search, edit and run "
    "the tests. Make small, exact edits. When the task is done, reply with a short final answer and no tool call."
)

TOOLS = [
    {"type": "function", "function": {
        "name": "list_dir", "description": "List the entries of a directory (relative to the project root).",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a text file with line numbers. Returns at most 160 lines; use start_line/end_line to page.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "grep", "description": "Search files under a path for a regular expression; prints path:line:text.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                       "required": ["pattern"]}}},
    {"type": "function", "function": {
        "name": "edit_file", "description": "Replace one exact occurrence of old_text with new_text in a file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}},
            "required": ["path", "old_text", "new_text"]}}},
    {"type": "function", "function": {
        "name": "run_tests", "description": "Run the project's unit tests and return their output.",
        "parameters": {"type": "object", "properties": {}}}},
]

READ_CAP = 160


# ---------------------------------------------------------------- fixture: the log
def make_log(seed: int = 7):
    """~480 lines of service log with one needle line. Returns (text, facts)."""
    rng = random.Random(seed)
    routes = ["/v1/embed", "/v1/search", "/v1/ingest", "/v1/rank", "/healthz", "/v1/export"]
    errors = ["E1102", "E2210", "E3305", "E5081", "E6620"]
    lines, counts = [], {}
    needle_at, needle = 311, ("E4417", 7)
    sec = 9 * 3600 + 12 * 60
    needle_ts = ""
    for i in range(480):
        sec += rng.randint(1, 4)
        ts = f"2026-12-05T{sec // 3600 % 24:02d}:{sec // 60 % 60:02d}:{sec % 60:02d}Z"
        shard = rng.randrange(10)
        req = "%08x" % rng.getrandbits(32)
        if i == needle_at:
            code, shard = needle
            needle_ts = ts
            lines.append(f"{ts} ERROR code={code} shard={shard} req={req} route=/v1/rank msg=\"index page checksum mismatch\"")
            counts[shard] = counts.get(shard, 0) + 1
        elif rng.random() < 0.09:
            code = rng.choice(errors)
            # shard 3 is the noisiest on purpose so the "most frequent" question has one answer
            shard = 3 if rng.random() < 0.35 else shard
            lines.append(f"{ts} ERROR code={code} shard={shard} req={req} route={rng.choice(routes)} msg=\"upstream timeout\"")
            counts[shard] = counts.get(shard, 0) + 1
        else:
            lvl = rng.choice(["INFO", "INFO", "INFO", "DEBUG", "WARN"])
            lines.append(f"{ts} {lvl} shard={shard} req={req} route={rng.choice(routes)} "
                         f"latency_ms={rng.randint(3, 480)} bytes={rng.randint(200, 90000)}")
    top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    assert top[0][1] > top[1][1], "log needs a unique noisiest shard"
    facts = {"needle_ts": needle_ts, "needle_shard": str(needle[1]), "top_shard": str(top[0][0]),
             "error_total": str(sum(counts.values()))}
    return "\n".join(lines) + "\n", facts


# ---------------------------------------------------------------- environment
class Env:
    def __init__(self, breaks):
        self.dir = Path(tempfile.mkdtemp(prefix="agentbench-"))
        shutil.copytree(PROJECT, self.dir / "p", ignore=shutil.ignore_patterns("__pycache__"))
        self.root = self.dir / "p"
        text, self.facts = make_log()
        (self.root / "data").mkdir()
        (self.root / "data" / "server.log").write_text(text)
        for path, old, new in breaks:
            f = self.root / path
            s = f.read_text()
            assert s.count(old) == 1, (path, old)
            f.write_text(s.replace(old, new))

    def close(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def _path(self, rel):
        p = (self.root / (rel or ".")).resolve()
        if self.root.resolve() not in (p, *p.parents):
            raise ValueError("path outside the project")
        return p

    def call(self, name, args):
        try:
            return getattr(self, "t_" + name)(**args)
        except Exception as e:  # tool errors go back to the model as text
            return f"error: {type(e).__name__}: {e}"

    def t_list_dir(self, path="."):
        p = self._path(path)
        return "\n".join(sorted(e.name + ("/" if e.is_dir() else "") for e in p.iterdir() if e.name != "__pycache__"))

    def t_read_file(self, path, start_line=1, end_line=None):
        lines = self._path(path).read_text().split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        a = max(1, int(start_line or 1))
        b = min(len(lines), int(end_line) if end_line else a + READ_CAP - 1, a + READ_CAP - 1)
        body = "\n".join(f"{i:5d}\t{lines[i - 1]}" for i in range(a, b + 1))
        return f"{path} lines {a}-{b} of {len(lines)}\n{body}"

    def t_grep(self, pattern, path="."):
        rx, out = re.compile(pattern), []
        base = self._path(path)
        for f in sorted([base] if base.is_file() else base.rglob("*")):
            if not f.is_file() or "__pycache__" in f.parts:
                continue
            for n, line in enumerate(f.read_text().split("\n"), 1):
                if rx.search(line):
                    out.append(f"{f.relative_to(self.root)}:{n}:{line}")
        return "\n".join(out[:40]) + ("\n(more matches omitted)" if len(out) > 40 else "") if out else "no matches"

    def t_edit_file(self, path, old_text, new_text):
        f = self._path(path)
        s = f.read_text()
        n = s.count(old_text)
        if n != 1:
            return f"error: old_text matches {n} places, need exactly 1"
        f.write_text(s.replace(old_text, new_text))
        return f"edited {path}"

    def t_run_tests(self):
        r = subprocess.run([sys.executable, "-I", "-m", "unittest", "discover", "-s", "tests", "-t", "."],
                           cwd=self.root, capture_output=True, text=True, timeout=60)
        out = (r.stdout + r.stderr).strip().split("\n")
        return "\n".join(out[-60:]) + f"\nexit code {r.returncode}"

    def tests_pass(self):
        return self.t_run_tests().endswith("exit code 0")


# ---------------------------------------------------------------- tasks and the oracle agent
def _tok(env):
    return [("textstats/tokenize.py", """_WORD = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")""",
             """_WORD = re.compile(r"[A-Za-z0-9]+")""")]


def _two(env):
    return [("textstats/stats.py", "    return (s[mid - 1] + s[mid]) / 2", "    return s[mid - 1]"),
            ("textstats/report.py", "key=lambda kv: (-kv[1], kv[0])", "key=lambda kv: -kv[1]")]


def oracle_fix_tokenizer(env):
    (path, good, bad), = _tok(env)
    return [("list_dir", {"path": "."}), ("run_tests", {}), ("read_file", {"path": "textstats/tokenize.py"}),
            ("edit_file", {"path": path, "old_text": bad, "new_text": good}), ("run_tests", {})], \
        "Fixed: the word pattern in textstats/tokenize.py dropped apostrophes; the tests pass now."


def oracle_fix_two(env):
    (p1, g1, b1), (p2, g2, b2) = _two(env)
    return [("run_tests", {}), ("read_file", {"path": "textstats/stats.py"}),
            ("edit_file", {"path": p1, "old_text": b1, "new_text": g1}),
            ("read_file", {"path": "textstats/report.py"}),
            ("edit_file", {"path": p2, "old_text": b2, "new_text": g2}), ("run_tests", {})], \
        "Fixed two bugs: median of an even-length list in stats.py, and the tie-break of top_words in report.py."


def oracle_log_lookup(env):
    return [("grep", {"pattern": "E4417", "path": "data"})], \
        f"Error E4417 came from shard {env.facts['needle_shard']} at {env.facts['needle_ts']}."


def oracle_log_scan(env):
    n = len((env.root / "data" / "server.log").read_text().split("\n")) - 1
    steps = [("read_file", {"path": "data/server.log", "start_line": a, "end_line": min(a + READ_CAP - 1, n)})
             for a in range(1, n + 1, READ_CAP)]
    return steps, (f"The noisiest shard is shard {env.facts['top_shard']}; "
                   f"the log holds {env.facts['error_total']} ERROR lines in total.")


TASKS = [
    {"id": "fix-tokenizer", "breaks": _tok, "oracle": oracle_fix_tokenizer, "check": "tests",
     "prompt": "The unit tests are failing. Find the cause, fix it with a minimal edit and confirm the tests pass."},
    {"id": "fix-two-bugs", "breaks": _two, "oracle": oracle_fix_two, "check": "tests",
     "prompt": "Some unit tests fail for more than one reason. Fix every cause with minimal edits and confirm all "
               "tests pass."},
    {"id": "log-lookup", "breaks": lambda e: [], "oracle": oracle_log_lookup,
     "check": lambda e: ["needle_shard", "needle_ts"],
     "prompt": "data/server.log is a service log. Which shard produced error code E4417, and at what timestamp?"},
    {"id": "log-scan", "breaks": lambda e: [], "oracle": oracle_log_scan,
     "check": lambda e: ["top_shard", "error_total"],
     "prompt": "Read data/server.log completely. Which shard logged the most ERROR lines, and how many ERROR lines "
               "are there in total?"},
]


def solved(task, env, answer):
    if task["check"] == "tests":
        return env.tests_pass()
    return all(env.facts[k] in (answer or "") for k in task["check"](env))


def tool_call_msg(i, name, args):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


# ---------------------------------------------------------------- client
class Chat:
    def __init__(self, url, model, extra, timeout):
        u = urllib.parse.urlparse(url)
        self.host, self.port, self.scheme = u.hostname, u.port or (443 if u.scheme == "https" else 80), u.scheme
        self.base = u.path.rstrip("/")
        self.model, self.extra, self.timeout = model, extra, timeout

    def turn(self, messages, max_tokens):
        body = {"model": self.model, "messages": messages, "tools": TOOLS, "stream": True,
                "stream_options": {"include_usage": True}, "temperature": 0, "max_tokens": max_tokens, **self.extra}
        conn = (http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection)(
            self.host, self.port, timeout=self.timeout)
        t0 = time.perf_counter()
        conn.request("POST", self.base + "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {resp.read()[:300]!r}")
        content, calls, usage, timings, chunks = "", {}, {}, {}, 0
        t_first = t_last = None
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            timings = ev.get("timings") or timings
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = d.get("content") or ""
                for tc in d.get("tool_calls") or []:
                    c = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                    f = tc.get("function") or {}
                    c["name"] += f.get("name") or ""
                    c["arguments"] += f.get("arguments") or ""
                    piece = piece or "x"
                if piece or d.get("reasoning_content"):
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    chunks += 1
                content += d.get("content") or ""
        conn.close()
        t_end = time.perf_counter()
        n_out = usage.get("completion_tokens") or chunks
        prompt = usage.get("prompt_tokens")
        cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
        ttft = (t_first - t0) if t_first else None
        decode = (n_out - 1) / (t_last - t_first) if t_first and t_last and t_last > t_first and n_out > 1 else None
        parsed = []
        for i in sorted(calls):
            try:
                args = json.loads(calls[i]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = None
            parsed.append({"name": calls[i]["name"], "args": args, "raw": calls[i]["arguments"]})
        return {"content": content, "calls": parsed, "prompt_tokens": prompt, "cached_tokens": cached,
                "out_tokens": n_out, "ttft_s": ttft, "decode_tps": decode, "total_s": t_end - t0,
                "prefill_tps": ((prompt - cached) / ttft) if prompt and ttft else None, "timings": timings}


# ---------------------------------------------------------------- modes
def run_replay(chat, task, runs, max_out):
    rows = []
    for run in range(runs):
        env = Env(task["breaks"](None))
        try:
            steps, final = task["oracle"](env)
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task["prompt"]}]
            for k in range(len(steps) + 1):
                want = steps[k] if k < len(steps) else None
                r = chat.turn(msgs, max_out)
                first = r["calls"][0] if r["calls"] else None
                r.update(task=task["id"], run=run, step=k, want=want[0] if want else "final",
                         name_ok=(first is not None and first["name"] == want[0]) if want else first is None,
                         args_ok=(first is not None and first["args"] == want[1]) if want else first is None)
                rows.append(r)
                print(f"  {task['id']} r{run} step {k}: prompt={r['prompt_tokens']} cached={r['cached_tokens']} "
                      f"ttft={r['ttft_s'] and round(r['ttft_s'], 2)}s decode={r['decode_tps'] and round(r['decode_tps'], 1)} "
                      f"name_ok={r['name_ok']}", flush=True)
                if want:
                    result = env.call(*want)
                    msgs.append({"role": "assistant", "content": "", "tool_calls": [tool_call_msg(k, *want)]})
                    msgs.append({"role": "tool", "tool_call_id": f"call_{k}", "content": result})
        finally:
            env.close()
    return rows


def run_live(chat, task, runs, max_turns, max_out):
    rows = []
    for run in range(runs):
        env = Env(task["breaks"](None))
        try:
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task["prompt"]}]
            answer, turns, bad_calls, prompt_total, new_total, out_total, t_total = "", 0, 0, 0, 0, 0, 0.0
            for turns in range(1, max_turns + 1):
                r = chat.turn(msgs, max_out)
                prompt_total += r["prompt_tokens"] or 0
                new_total += (r["prompt_tokens"] or 0) - r["cached_tokens"]
                out_total += r["out_tokens"] or 0
                t_total += r["total_s"]
                if not r["calls"]:
                    answer = r["content"]
                    break
                msgs.append({"role": "assistant", "content": r["content"],
                             "tool_calls": [tool_call_msg(f"{turns}_{i}", c["name"], c["args"] or {})
                                            for i, c in enumerate(r["calls"])]})
                for i, c in enumerate(r["calls"]):
                    if c["args"] is None or c["name"] not in {t["function"]["name"] for t in TOOLS}:
                        bad_calls += 1
                        res = "error: invalid tool call"
                    else:
                        res = env.call(c["name"], c["args"])
                    msgs.append({"role": "tool", "tool_call_id": f"call_{turns}_{i}", "content": res})
            ok = solved(task, env, answer)
            rows.append({"task": task["id"], "run": run, "solved": ok, "turns": turns, "bad_calls": bad_calls,
                         "prompt_tokens_total": prompt_total, "new_prompt_tokens_total": new_total,
                         "out_tokens_total": out_total, "wall_s": t_total, "answer": answer[:300]})
            print(f"  {task['id']} r{run}: solved={ok} turns={turns} bad_calls={bad_calls} wall={t_total:.1f}s", flush=True)
        finally:
            env.close()
    return rows


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def summarize(replay, live, meta):
    out = [f"# Agent-task benchmark: {meta['label']}", "",
           f"endpoint `{meta['url']}`, model `{meta['model']}`, runs {meta['runs']}, temperature 0, "
           f"replay output cap {meta['max_out']} tokens. Speeds are client-side over the SSE stream.", ""]
    if replay:
        out += ["## Replay (identical histories for every engine)", "",
                "| task | steps | last prompt tok | prompt tok read (new) | median TTFT s | median prefill tok/s | "
                "median decode tok/s | tool name ok | exact args ok |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for t in sorted({r["task"] for r in replay}, key=[x["id"] for x in TASKS].index):
            rs = [r for r in replay if r["task"] == t]
            n = len(rs)
            out.append(f"| {t} | {max(r['step'] for r in rs) + 1} | {max(r['prompt_tokens'] or 0 for r in rs)} | "
                       f"{sum((r['prompt_tokens'] or 0) - r['cached_tokens'] for r in rs) // max(1, meta['runs'])} | "
                       f"{fmt(med([r['ttft_s'] for r in rs]), 2)} | {fmt(med([r['prefill_tps'] for r in rs]), 0)} | "
                       f"{fmt(med([r['decode_tps'] for r in rs]))} | {sum(r['name_ok'] for r in rs)}/{n} | "
                       f"{sum(r['args_ok'] for r in rs)}/{n} |")
        allr = replay
        out += ["", f"All replay turns: median TTFT {fmt(med([r['ttft_s'] for r in allr]), 2)} s, "
                    f"median decode {fmt(med([r['decode_tps'] for r in allr]))} tok/s, "
                    f"cached prompt tokens {sum(r['cached_tokens'] for r in allr)} of "
                    f"{sum(r['prompt_tokens'] or 0 for r in allr)}.", ""]
    if live:
        out += ["## Live (the model drives)", "", "| task | solved | median turns | bad calls | prompt tok (sum) | "
                "new prompt tok | out tok | wall s |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for t in sorted({r["task"] for r in live}, key=[x["id"] for x in TASKS].index):
            rs = [r for r in live if r["task"] == t]
            out.append(f"| {t} | {sum(r['solved'] for r in rs)}/{len(rs)} | {fmt(med([r['turns'] for r in rs]), 0)} | "
                       f"{sum(r['bad_calls'] for r in rs)} | {fmt(med([r['prompt_tokens_total'] for r in rs]), 0)} | "
                       f"{fmt(med([r['new_prompt_tokens_total'] for r in rs]), 0)} | "
                       f"{fmt(med([r['out_tokens_total'] for r in rs]), 0)} | {fmt(med([r['wall_s'] for r in rs]))} |")
        out.append("")
    return "\n".join(out)


def oracle_check():
    ok = True
    for task in TASKS:
        env = Env(task["breaks"](None))
        try:
            before = env.tests_pass() if task["check"] == "tests" else None
            steps, final = task["oracle"](env)
            for s in steps:
                env.call(*s)
            res = solved(task, env, final)
            print(f"{task['id']}: tests failed before={before is False if before is not None else 'n/a'} "
                  f"solved by the oracle={res} steps={len(steps)}")
            ok &= res and (before is not True)
        finally:
            env.close()
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="default")
    ap.add_argument("--label", default="", help="engine, GPU, model file and commit, for the report")
    ap.add_argument("--mode", choices=["replay", "live", "both"], default="replay")
    ap.add_argument("--tasks", default="", help="comma-separated task ids (default all)")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--max-out", type=int, default=128, help="output cap per replay turn")
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--extra-body", default="{}", help="JSON merged into every request (e.g. thinking off)")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--out", default="")
    ap.add_argument("--oracle-check", action="store_true")
    a = ap.parse_args()
    if a.oracle_check:
        sys.exit(0 if oracle_check() else 1)
    tasks = [t for t in TASKS if not a.tasks or t["id"] in a.tasks.split(",")]
    chat = Chat(a.url, a.model, json.loads(a.extra_body), a.timeout)
    replay, live = [], []
    for t in tasks:
        if a.mode in ("replay", "both"):
            print(f"[replay] {t['id']}", flush=True)
            replay += run_replay(chat, t, a.runs, a.max_out)
        if a.mode in ("live", "both"):
            print(f"[live] {t['id']}", flush=True)
            live += run_live(chat, t, a.runs, a.max_turns, 512)
    meta = {"label": a.label or a.url, "url": a.url, "model": a.model, "runs": a.runs, "max_out": a.max_out}
    text = summarize(replay, live, meta)
    print("\n" + text)
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.md").write_text(text + "\n")
        (out / "results.json").write_text(json.dumps({"meta": meta, "replay": replay, "live": live}, indent=1))


if __name__ == "__main__":
    main()
