"""h3_attention_candidates.py (CPU, ``measure`` stubbed): the #553 baseline is compared with every
candidate whatever the order given, and a deterministic-algorithms candidate runs its whole
measurement (forward and backward) with the setting on, restored afterwards."""

import json
import sys

import torch

from tools.validation.models import h3_attention_candidates as ac


def test_the_baseline_runs_first_and_detalg_holds_over_the_measurement(monkeypatch, tmp_path):
    seen = []

    def measure(name, fn, *args):
        seen.append((name, torch.are_deterministic_algorithms_enabled()))
        out = torch.zeros(1) if name == "h3_full_553" else torch.ones(1)
        return {"candidate": name, "ok": True}, [out]

    real_capability = torch.cuda.get_device_capability
    monkeypatch.setattr(ac, "measure", measure)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "stub")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (0, 0))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    order = "sdpa_flash_detalg,sdpa_flash,h3_full_553"
    monkeypatch.setattr(
        sys, "argv", ["h3_attention_candidates", "--candidates", order, "--out", str(tmp_path)]
    )

    # main() switches TF32 off. The flags are saved and restored by hand: cuBLAS ``allow_tf32``
    # lives behind ``__getattr__``/``__setattr__``, so on recent pytest ``monkeypatch`` records it
    # as unset, ``undo()`` then fails on ``delattr`` and leaves the CUDA stubs above in place.
    tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    before = torch.are_deterministic_algorithms_enabled()
    try:
        ac.main()
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32

    # undo() raises on a patch it cannot revert; the stubs must not leak into later tests.
    monkeypatch.undo()
    assert torch.cuda.get_device_capability is real_capability
    assert (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) == tf32

    assert seen == [("h3_full_553", before), ("sdpa_flash_detalg", True), ("sdpa_flash", before)]
    assert torch.are_deterministic_algorithms_enabled() == before
    report = json.loads((tmp_path / "report.json").read_text())
    assert [c["candidate"] for c in report["candidates"]] == [
        "h3_full_553",
        "sdpa_flash_detalg",
        "sdpa_flash",
    ]
    assert [c["bitwise_vs_553"] for c in report["candidates"]] == [True, False, False]


def test_fa3_packs_the_batch_like_diffusers_and_passes_deterministic(monkeypatch):
    calls = []

    def varlen(**kw):
        calls.append(kw)
        return kw["q"] * 2, None

    monkeypatch.setattr(ac, "_fa3_kernel", lambda: varlen)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (9, 0))
    q, k, v = (torch.randn(2, 5, 3, ac.D) for _ in range(3))

    out = ac.CANDIDATES["fa3"](q, k, v)
    ac.CANDIDATES["fa3_deterministic"](q, k, v)

    assert torch.equal(out, q * 2) and out.shape == q.shape
    recipe, det = calls
    assert recipe["q"].shape == (10, 3, ac.D)
    assert recipe["cu_seqlens_q"].tolist() == recipe["cu_seqlens_k"].tolist() == [0, 5, 10]
    assert recipe["max_seqlen_q"] == recipe["max_seqlen_k"] == 5
    assert recipe["softmax_scale"] == ac.SCALE and recipe["causal"] is False
    assert "deterministic" not in recipe  # the recipe's call: the kernel's default
    assert det["deterministic"] is True


def test_fa3_refuses_off_hopper_before_loading_the_kernel(monkeypatch):
    def load():
        raise AssertionError("must not load the kernel off SM90")

    monkeypatch.setattr(ac, "_fa3_kernel", load)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (10, 0))
    q = torch.randn(1, 4, 2, ac.D)
    try:
        ac.CANDIDATES["fa3"](q, q, q)
    except RuntimeError as e:
        assert "SM90" in str(e)
    else:
        raise AssertionError("FA3 ran on a non-Hopper GPU")
