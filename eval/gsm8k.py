"""GSM8K (first 50 test items) against the local server: temp 0, reasoning_effort low, concurrency 8."""
import concurrent.futures, json, re, sys, time, urllib.request, os
BASE = os.environ.get("NANO_URL", "http://localhost:8000").rstrip("/")
items = json.load(open(sys.argv[1]))
out_path = sys.argv[2]
EFFORT = sys.argv[3] if len(sys.argv) > 3 else "low"
def ask(it):
    body = {"model": "nemochonk-nano", "messages": [{"role": "user", "content": it["q"] + "\n\nGive the final answer on the last line exactly as: ANSWER: <number>"}],
            "temperature": 0, "max_tokens": 4096, "reasoning_effort": EFFORT}
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
    c = r["choices"][0]["message"].get("content") or ""
    m = re.findall(r"ANSWER:\s*\$?\s*(-?[\d,]*\.?\d+)", c)
    got = m[-1].replace(",", "") if m else None
    def norm(x):
        try: return float(x)
        except Exception: return None
    ok = got is not None and norm(got) == norm(it["a"])
    return {"ok": ok, "got": got, "want": it["a"], "tokens": r["usage"]["completion_tokens"], "s": round(time.time() - t, 1), "content": c[-300:]}
t0 = time.time()
with concurrent.futures.ThreadPoolExecutor(8) as ex:
    res = list(ex.map(ask, items))
acc = sum(r["ok"] for r in res) / len(res)
json.dump({"acc": acc, "n": len(res), "effort": EFFORT, "wall_s": round(time.time() - t0, 1), "items": res}, open(out_path, "w"), indent=1)
print(f"GSM8K-50 acc {acc:.3f} ({sum(r['ok'] for r in res)}/{len(res)}), effort {EFFORT}, wall {time.time() - t0:.0f}s, wrong: {[(i, r['got'], r['want']) for i, r in enumerate(res) if not r['ok']]}")
