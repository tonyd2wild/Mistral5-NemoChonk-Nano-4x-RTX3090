"""List CUDA archs (ELF/PTX) embedded in .so fatbins. Usage: python fatbin_archs.py lib.so [...]"""
import struct, sys, collections

def scan(path):
    data = open(path, "rb").read()
    res = collections.Counter()
    magic = struct.pack("<I", 0xBA55ED50)
    i = 0
    while True:
        i = data.find(magic, i)
        if i < 0:
            break
        try:
            ver, hsz = struct.unpack_from("<HH", data, i + 4)
            fsz = struct.unpack_from("<Q", data, i + 8)[0]
        except struct.error:
            break
        j = i + hsz
        end = j + fsz
        while j < end and j + 64 <= len(data):
            kind, _, ehs = struct.unpack_from("<HHI", data, j)
            size = struct.unpack_from("<Q", data, j + 8)[0]
            arch = struct.unpack_from("<I", data, j + 28)[0]
            if kind not in (1, 2) or ehs == 0:
                break
            res[("PTX" if kind == 1 else "ELF", arch)] += 1
            j += ehs + size
        i += 4
    return res

for p in sys.argv[1:]:
    r = scan(p)
    print(p.split("/")[-1], sorted(r.items()))
