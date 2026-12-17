import json, os, sys, time, urllib.request
URL = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("NANO_URL", "http://localhost:8000").rstrip("/") + "/v1/chat/completions"
def go(temp, effort="low"):
    body = {"model": "nemochonk-nano", "messages": [{"role": "user", "content": "Write a detailed 700-word essay on the history of the transistor."}], "temperature": temp, "max_tokens": 1000, "reasoning_effort": effort}
    t = time.time(); r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})))
    dt = time.time() - t; n = r["usage"]["completion_tokens"]; fin = r["choices"][0]["finish_reason"]
    print(f"temp {temp}: {n} tok in {dt:.2f}s wall = {n/dt:.1f} tok/s (incl TTFT), finish={fin}", flush=True)
for t in (0.0, 0.3, 1.0): go(t)
