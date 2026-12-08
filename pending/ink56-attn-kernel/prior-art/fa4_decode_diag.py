"""Which part of SGLang FA4 decode differs from its prefill (out vs LSE), and why."""
import inspect, json
import torch
from benchmarks.operators.attention import prior_art_inkling2_attention as P

fa4 = P._fa4()
sig = inspect.signature(fa4.flash_attn_with_kvcache)
print("kvcache params:", list(sig.parameters))
print("varlen params:", list(inspect.signature(fa4.flash_attn_varlen_func).parameters))
probe = P.make_doc(12345, P.PROBE_LEN)
for window in (1023, None):
    b, cu = P.pack([probe])
    out, lse, _ = P.make_fa4(fa4, auto=False)(b, cu, window, False)
    want_o, want_l = out[-P.DECODE_ROWS:], lse[-P.DECODE_ROWS:]
    o, l = P.decode_rows("fa4", fa4, probe, [], window)
    res = {
        "layer": "local" if window else "full",
        "decode_out_dtype_note": "decode returns bf16",
        "out_bf16_equal_fraction": (o.bfloat16() == want_o.bfloat16()).float().mean().item(),
        "lse_equal_fraction": (l == want_l).float().mean().item() if l is not None else None,
        "lse_max_abs": (l - want_l).abs().max().item() if l is not None else None,
    }
    # prefill of the same rows with bf16 output (no out= buffer), as a second reference
    res2 = fa4.flash_attn_varlen_func(b["q"], b["k"], b["v"], cu_seqlens_q=cu, cu_seqlens_k=cu,
        max_seqlen_q=P.PROBE_LEN, max_seqlen_k=P.PROBE_LEN, softmax_scale=P.SCALE, causal=True,
        window_size=(window, 0) if window else (-1, -1), rel_bias=b["rel"], return_softmax_lse=True,
        num_splits=1, pack_gqa=False)
    ob = res2[0][-P.DECODE_ROWS:]
    res["prefill_bf16out_vs_decode_out_equal_fraction"] = (o.bfloat16() == ob.bfloat16()).float().mean().item()
    print(json.dumps(res), flush=True)
