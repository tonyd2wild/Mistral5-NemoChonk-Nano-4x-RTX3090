"""Long-context sanity: hide a fact in ~N tokens of filler at a given depth, ask for it."""
import json, random, sys, time, urllib.request, os
BASE = os.environ.get("NANO_URL", "http://localhost:8000").rstrip("/")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
DEPTH = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
rnd = random.Random(N)
TOPICS = ["The warehouse inventory was counted twice before the audit.", "Rain moved east across the valley by noon.",
          "The committee postponed the vote until the next session.", "A courier delivered three boxes to the north office.",
          "The library extended its weekend opening hours.", "Engineers replaced the cooling pump on the second floor.",
          "The orchard harvest came in slightly above forecast.", "Traffic on the bridge was light all afternoon."]
code = f"{rnd.randint(1000, 9999)}-{rnd.choice(['ORCHID', 'BASALT', 'COMET', 'TUNDRA'])}"
needle = f"IMPORTANT: The secret access code for the vault is {code}. "
def tok(text):
    req = urllib.request.Request(BASE + "/tokenize", json.dumps({"model": "nemochonk-nano", "prompt": text}).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))["count"]
unit = " ".join(rnd.choice(TOPICS) for _ in range(200))
per = tok(unit)
reps = max(1, int(N / per))
parts = [" ".join(rnd.choice(TOPICS) for _ in range(200)) for _ in range(reps)]
parts.insert(int(len(parts) * DEPTH), needle)
text = "\n".join(parts) + "\n\nWhat is the secret access code for the vault? Reply with the code only."
body = {"model": "nemochonk-nano", "messages": [{"role": "user", "content": text}], "max_tokens": 400,
        "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "reasoning_effort": "low"}
t = time.time()
r = json.load(urllib.request.urlopen(urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=7200))
dt = time.time() - t
c = r["choices"][0]["message"].get("content") or ""
print(f"prompt {r['usage']['prompt_tokens']} tok, depth {DEPTH}, {dt:.1f}s, expected {code}, got {c.strip()[:60]!r} -> {'PASS' if code in c else 'FAIL'}")
