"""Logit agreement vs stock.
  kl.py gen   <prompts.json> <ref_tokens.json>   (stock server: temp-0 chat generations, saves token ids)
  kl.py score <ref_tokens.json> <scores.json>     (any server: prompt_logprobs=20 over prompt+generation)
  kl.py cmp   <stock_scores.json> <variant_scores.json>
"""
import json, math, sys, concurrent.futures, urllib.request, os
BASE = os.environ.get("NANO_URL", "http://localhost:8000").rstrip("/")
def post(path, body):
    return json.load(urllib.request.urlopen(urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
mode = sys.argv[1]
if mode == "gen":
    prompts = json.load(open(sys.argv[2]))
    def gen(p):
        r = post("/v1/chat/completions", {"model": "nemochonk-nano", "messages": [{"role": "user", "content": p}], "temperature": 0,
                                          "max_tokens": 256, "reasoning_effort": "low", "return_token_ids": True})
        return {"prompt_ids": r["prompt_token_ids"], "out_ids": r["choices"][0]["token_ids"]}
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        seqs = list(ex.map(gen, prompts))
    json.dump(seqs, open(sys.argv[3], "w"))
    print(f"{len(seqs)} sequences, {sum(len(s['out_ids']) for s in seqs)} generated tokens")
elif mode == "score":
    seqs = json.load(open(sys.argv[2]))
    def score(s):
        ids = s["prompt_ids"] + s["out_ids"]
        r = post("/v1/completions", {"model": "nemochonk-nano", "prompt": ids, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 20})
        pl = r["choices"][0]["prompt_logprobs"]
        n0 = len(s["prompt_ids"])
        # position i holds the distribution that predicted token ids[i]; keep the generated region
        return [{int(k): v["logprob"] for k, v in pl[i].items()} for i in range(n0, len(ids))]
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        out = list(ex.map(score, seqs))
    json.dump([[{str(k): v for k, v in d.items()} for d in seq] for seq in out], open(sys.argv[3], "w"))
    print(f"scored {len(out)} sequences, {sum(len(x) for x in out)} positions")
elif mode == "cmp":
    A = json.load(open(sys.argv[2])); B = json.load(open(sys.argv[3]))
    n = agree = 0; kl_sum = 0.0; kls = []
    for sa, sb in zip(A, B):
        for da, db in zip(sa, sb):
            pa = {k: v for k, v in da.items()}; pb = {k: v for k, v in db.items()}
            # top-20 (+ actual token) only: renormalize both over their listed tokens
            za = math.log(sum(math.exp(v) for v in pa.values())); zb = math.log(sum(math.exp(v) for v in pb.values()))
            floor_b = min(pb.values())
            kl = 0.0
            for t, lp in pa.items():
                p = math.exp(lp - za)
                kl += p * ((lp - za) - (pb.get(t, floor_b) - zb))
            kl = max(kl, 0.0)
            top_a = max(pa, key=pa.get); top_b = max(pb, key=pb.get)
            agree += top_a == top_b; n += 1; kl_sum += kl; kls.append(kl)
    kls.sort()
    print(json.dumps({"positions": n, "top1_agree": round(agree / n, 4), "mean_kl": round(kl_sum / n, 5),
                      "p99_kl": round(kls[int(0.99 * (n - 1))], 4), "max_kl": round(kls[-1], 3)}))
