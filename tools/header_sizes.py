import json, struct, sys, re, collections, glob, os
d = sys.argv[1]
tot = collections.Counter(); cnt = collections.Counter(); ex = {}
for f in sorted(glob.glob(os.path.join(d, "consolidated-*.safetensors"))):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
    for k, v in h.items():
        if k == "__metadata__": continue
        a, b = v["data_offsets"]; sz = b - a
        key = re.sub(r"\.\d+\.", ".N.", k)
        key = re.sub(r"\.\d+\.", ".N.", key)
        tot[key] += sz; cnt[key] += 1
        ex[key] = (v["dtype"], v["shape"])
grand = sum(tot.values())
print("TOTAL GB", grand / 1e9)
for k, sz in sorted(tot.items(), key=lambda x: -x[1]):
    print(f"{sz/1e9:9.4f} GB  x{cnt[k]:5d}  {ex[k][0]:5s} {str(ex[k][1]):22s} {k}")
