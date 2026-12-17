import json, os, sys, time, urllib.request
URL = os.environ.get("NANO_URL", "http://localhost:8000").rstrip("/") + "/v1/chat/completions"
def req(prompt, max_tokens=512, effort=None):
    body = {"model": "nemochonk-nano", "messages": [{"role": "user", "content": prompt}],
            "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "max_tokens": max_tokens}
    if effort:
        body["reasoning_effort"] = effort
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})))
    dt = time.time() - t
    u = r["usage"]
    print(f"{u['completion_tokens']} tok in {dt:.1f}s = {u['completion_tokens']/dt:.1f} tok/s (incl prefill)")
    return r
if __name__ == "__main__":
    r = req(sys.argv[1] if len(sys.argv) > 1 else "Write a Python function that checks whether a string is a palindrome, with a short docstring.", int(sys.argv[2]) if len(sys.argv) > 2 else 600)
    m = r["choices"][0]["message"]
    print("REASONING:", (m.get("reasoning") or "")[:300])
    print("CONTENT:", (m.get("content") or "")[:600])
