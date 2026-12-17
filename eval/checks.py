"""Functional checks for the NemoChonk Nano server: chat, tools, reasoning, vision."""
import base64, io, json, os, sys, time, urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("NANO_URL", "http://localhost:8000").rstrip("/") + "/v1"
MODEL = "nemochonk-nano"
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}


def post(body, stream=False):
    body = {"model": MODEL, **SAMPLING, **body}
    if stream:
        body["stream"] = True
    req = urllib.request.Request(BASE + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    try:
        resp = urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as e:
        return {"error": e.code, "body": e.read().decode()[:500]}, time.time() - t
    if not stream:
        return json.load(resp), time.time() - t
    chunks = []
    for line in resp:
        line = line.decode().strip()
        if line.startswith("data: ") and line != "data: [DONE]":
            chunks.append(json.loads(line[6:]))
    return chunks, time.time() - t


WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
        "required": ["city"]}}}
CALC = {"type": "function", "function": {
    "name": "calculate", "description": "Evaluate an arithmetic expression exactly.",
    "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}}
SEARCH = {"type": "function", "function": {
    "name": "web_search", "description": "Search the web for recent information.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"},
                   "max_results": {"type": "integer"}}, "required": ["query"]}}}
TOOLS = [WEATHER, CALC, SEARCH]

results = []


def record(name, ok, detail):
    results.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def calls_of(r):
    if "error" in r:
        return None
    return r["choices"][0]["message"].get("tool_calls") or []


def show_calls(tc):
    return [(c["function"]["name"], c["function"]["arguments"]) for c in tc]


# ---------- chat ----------
for name, prompt, check in [
    ("chat_math", "How many primes are there below 100? Give the number.", lambda c: "25" in c),
    ("chat_code", "Write a Python function fib(n) that returns the n-th Fibonacci number iteratively. Code only.",
     lambda c: "def fib" in c),
    ("chat_plain", "What is the capital of Australia? One word.", lambda c: "Canberra" in c),
]:
    r, dt = post({"messages": [{"role": "user", "content": prompt}], "max_tokens": 3000})
    if "error" in r:
        record(name, False, r); continue
    m = r["choices"][0]["message"]
    c = m.get("content") or ""
    record(name, check(c), f"{dt:.1f}s, {r['usage']['completion_tokens']} tok, content={c[:160]!r}")

# ---------- tools ----------
r, dt = post({"messages": [{"role": "user", "content": "What's the weather in Paris right now?"}],
              "tools": TOOLS, "tool_choice": "auto", "max_tokens": 2000})
tc = calls_of(r)
record("tool_auto_weather", bool(tc) and tc[0]["function"]["name"] == "get_weather"
       and "paris" in tc[0]["function"]["arguments"].lower(), f"{dt:.1f}s {show_calls(tc) if tc is not None else r}")

r, dt = post({"messages": [{"role": "user", "content": "Use the calculator: what is 123456 * 789?"}],
              "tools": TOOLS, "tool_choice": "auto", "max_tokens": 2000})
tc = calls_of(r)
record("tool_auto_calc", bool(tc) and tc[0]["function"]["name"] == "calculate",
       f"{dt:.1f}s {show_calls(tc) if tc is not None else r}")

r, dt = post({"messages": [{"role": "user", "content": "Tell me about Tokyo."}], "tools": TOOLS,
              "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "max_tokens": 2000})
tc = calls_of(r)
record("tool_forced_function", bool(tc) and tc[0]["function"]["name"] == "get_weather",
       f"{dt:.1f}s {show_calls(tc) if tc is not None else r}")

r, dt = post({"messages": [{"role": "user", "content": "Find me recent news about DGX Spark."}],
              "tools": TOOLS, "tool_choice": "required", "max_tokens": 2000})
tc = calls_of(r)
record("tool_required", bool(tc), f"{dt:.1f}s {show_calls(tc) if tc is not None else r}")

r, dt = post({"messages": [{"role": "user", "content": "What's the weather in Paris and in Tokyo? Check both."}],
              "tools": TOOLS, "tool_choice": "auto", "max_tokens": 2000})
tc = calls_of(r)
record("tool_parallel_two_cities", bool(tc) and len(tc) >= 2, f"{dt:.1f}s {show_calls(tc) if tc is not None else r}")

r, dt = post({"messages": [{"role": "user", "content": "Say hello in French. No tools needed."}],
              "tools": TOOLS, "tool_choice": "auto", "max_tokens": 1000})
tc = calls_of(r)
record("tool_auto_none_needed", tc == [] and bool(r["choices"][0]["message"].get("content")),
       f"{dt:.1f}s content={str(r['choices'][0]['message'].get('content'))[:80]!r} calls={tc}")

r, dt = post({"messages": [{"role": "user", "content": "What's the weather in Paris?"}],
              "tools": TOOLS, "tool_choice": "none", "max_tokens": 1000})
tc = calls_of(r)
record("tool_choice_none", tc == [], f"{dt:.1f}s calls={tc} content={str(r['choices'][0]['message'].get('content'))[:80]!r}")

# multi-turn with tool result
r, dt = post({"messages": [{"role": "user", "content": "What's the weather in Paris right now?"}],
              "tools": TOOLS, "tool_choice": "auto", "max_tokens": 2000})
tc = calls_of(r)
if tc:
    msgs = [{"role": "user", "content": "What's the weather in Paris right now?"},
            {"role": "assistant", "content": None, "tool_calls": tc},
            {"role": "tool", "tool_call_id": tc[0]["id"], "content": json.dumps({"city": "Paris", "temp_c": 7, "sky": "light rain"})}]
    r2, dt2 = post({"messages": msgs, "tools": TOOLS, "max_tokens": 2000})
    c = (r2["choices"][0]["message"].get("content") or "") if "error" not in r2 else str(r2)
    record("tool_result_followup", "7" in c and "rain" in c.lower(), f"{dt2:.1f}s content={c[:160]!r}")
else:
    record("tool_result_followup", False, "no tool call in first turn")

# streaming tool call
chunks, dt = post({"messages": [{"role": "user", "content": "Weather in Berlin in fahrenheit please."}],
                   "tools": TOOLS, "tool_choice": "auto", "max_tokens": 2000}, stream=True)
if isinstance(chunks, dict):
    record("tool_streaming", False, chunks)
else:
    name, args = None, ""
    for ch in chunks:
        for c in (ch["choices"][0]["delta"].get("tool_calls") or []) if ch.get("choices") else []:
            f = c.get("function") or {}
            name = f.get("name") or name
            args += f.get("arguments") or ""
    ok = name == "get_weather"
    try:
        a = json.loads(args); ok = ok and "berlin" in a.get("city", "").lower()
    except Exception:
        ok = False
    record("tool_streaming", ok, f"{dt:.1f}s name={name} args={args!r}")

# ---------- reasoning ----------
q = "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. How much is the ball? Answer in cents."
for effort in ["none", "low", "high", "max"]:
    r, dt = post({"messages": [{"role": "user", "content": q}], "reasoning_effort": effort, "max_tokens": 8000})
    if "error" in r:
        record(f"reasoning_{effort}", effort == "none", f"HTTP {r['error']}: {r['body'][:200]}")
        continue
    m = r["choices"][0]["message"]
    rt = r["usage"].get("completion_tokens_details", {}) or {}
    record(f"reasoning_{effort}", "5" in (m.get("content") or ""),
           f"{dt:.1f}s reasoning_tokens={rt.get('reasoning_tokens')} reasoning_chars={len(m.get('reasoning') or '')} content={(m.get('content') or '')[:80]!r}")

# ---------- vision ----------
try:
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (512, 320), "white")
    d = ImageDraw.Draw(img)
    d.ellipse((30, 60, 230, 260), fill="red")
    d.rectangle((290, 80, 470, 240), fill="blue")
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 40)
    except Exception:
        font = ImageFont.load_default()
    d.text((300, 10), "NEMO 42", fill="black", font=font)
    buf = io.BytesIO(); img.save(buf, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    r, dt = post({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "Describe this image: what shapes and colors, and what text is written?"},
        {"type": "image_url", "image_url": {"url": url}}]}], "max_tokens": 2000})
    c = (r["choices"][0]["message"].get("content") or "") if "error" not in r else str(r)
    ok = "red" in c.lower() and "blue" in c.lower() and "42" in c
    record("vision", ok, f"{dt:.1f}s content={c[:240]!r}")
except Exception as e:
    record("vision", False, repr(e))

print(f"\n{sum(ok for _, ok in results)}/{len(results)} passed")
