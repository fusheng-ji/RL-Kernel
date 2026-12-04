"""Resident H3 DiT weights per rank, before (AdaLN projection in full) and after AdaLN TP, from the
checkpoint's safetensors headers.  usage: resident_weights.py <checkpoint>/transformer"""
import json, struct, glob, sys, math
d = sys.argv[1]
sizes = {}
for f in glob.glob(f"{d}/*.safetensors"):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; h = json.loads(fh.read(n))
    for k, v in h.items():
        if k == "__metadata__": continue
        b = {"BF16": 2, "F32": 4, "F16": 2}[v["dtype"]] * math.prod(v["shape"])
        sizes[k] = b
SH = ["attn.to_q.weight","attn.to_k.weight","attn.to_v.weight","attn.to_out.0.weight","ff.net.0.proj.weight","ff.net.2.weight"]
AD = ["adaln_proj.linear.weight","adaln_proj.linear.bias"]
nb = 1 + max(int(k.split(".")[1]) for k in sizes if k.startswith("transformer_blocks."))
blk = lambda i: {k.split(f"transformer_blocks.{i}.",1)[1]: v for k, v in sizes.items() if k.startswith(f"transformer_blocks.{i}.")}
other = sum(v for k, v in sizes.items() if not k.startswith("transformer_blocks."))
b0 = blk(0)
sh = sum(v for k, v in b0.items() if k in SH); ad = sum(v for k, v in b0.items() if k in AD); rest = sum(b0.values()) - sh - ad
G = 2**30
print("blocks", nb, "per block GiB: sharded", sh/G, "adaln", ad/G, "rest", rest/G, "outside blocks", other/G)
for tp, pp in [(4,1),(8,1),(4,2),(2,4),(1,8)]:
    nblk = math.ceil(nb/pp)
    old = other + nblk*(sh/tp + ad + rest)
    new = other + nblk*(sh/tp + ad/tp + rest)
    print(f"TP{tp} PP{pp}: old {old/G:.1f} new {new/G:.1f}")
