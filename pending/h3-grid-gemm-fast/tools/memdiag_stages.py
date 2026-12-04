"""The memory-diagnostics probe's three stages on rollout rank 0: GPU free, PyTorch allocated, the vLLM weights
pool (mapped / allocated), and what the release and the trim changed.  usage: memdiag_stages.py <folder>"""
import json, sys
from pathlib import Path

G = 2**30
stages = {}
for f in sorted(Path(sys.argv[1]).glob("memdiag-*.json")):
    d = json.loads(f.read_text())
    pool = d["cumem"]["pools"].get("weights", {})
    stages[d["stage"]] = d
    print(f"{d['stage']:26s} free {d['mem_get_info_free'] / G:6.2f} GiB  allocated {d['memory_allocated'] / G:6.2f}  "
          f"weights pool mapped {pool.get('total', 0) / G:6.2f}, allocated {pool.get('allocated', 0) / G:6.2f}")
a, b, c = (stages[k] for k in ("a_before_release", "b_after_release", "c_after_trim_empty_cache"))
print(f"the release frees {(a['memory_allocated'] - b['memory_allocated']) / G:.2f} GiB of the weights pool")
print(f"the trim returns {(c['mem_get_info_free'] - b['mem_get_info_free']) / G:.2f} GiB to the GPU; "
      f"free after it: {c['mem_get_info_free'] / G:.2f} GiB")
