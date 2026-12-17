"""Cold prefill timing: unique (nonce-prefixed) prompts of ~N tokens, max_tokens=1, measures request wall time."""
import json, random, sys, time, urllib.request, os
BASE = os.environ.get("NANO_URL", "http://localhost:8000").rstrip("/")
WORDS = ("the model reads a long document about distributed systems memory bandwidth cache coherence scheduling "
         "kernels tokens experts routing attention sparse indexer state recurrence latency throughput server request "
         "queue batch prefill decode graph capture driver firmware rack cable power thermal fan sensor log metric").split()

def post(path, body):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))

def make_prompt(n_tokens, seed):
    rnd = random.Random(seed)
    words = []
    text = ""
    # ~1.25 tokens/word for this vocabulary; calibrate with /tokenize
    n_words = int(n_tokens / 1.25)
    while True:
        words = [rnd.choice(WORDS) for _ in range(n_words)]
        sents = []
        for i in range(0, len(words), 12):
            sents.append(" ".join(words[i:i + 12]).capitalize() + ".")
        text = f"[doc {seed}-{time.time_ns()}] " + " ".join(sents) + "\n\nIn one word, what is this document about?"
        cnt = post("/tokenize", {"model": "nemochonk-nano", "messages": [{"role": "user", "content": text}]})["count"]
        if abs(cnt - n_tokens) / n_tokens < 0.02:
            return text, cnt
        n_words = int(n_words * n_tokens / cnt)

for n in [int(x) for x in (sys.argv[1:] or ["8192", "32768"])]:
    for rep in range(2):
        text, cnt = make_prompt(n, rep * 1000 + n)
        t = time.time()
        r = post("/v1/chat/completions", {"model": "nemochonk-nano", "messages": [{"role": "user", "content": text}],
                                          "max_tokens": 1, "temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
        dt = time.time() - t
        pt = r["usage"]["prompt_tokens"]
        print(f"prompt {pt:7d} tok  cold prefill {dt:7.2f} s  = {pt / dt:7.0f} tok/s  (run {rep + 1})", flush=True)
