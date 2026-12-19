"""The context-only pass of the stream on a tiny Muse Glimmer (CPU).

Run:  python tests/test_bridge_stream.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_moe.mlp import MoE  # noqa: E402
from glimmer_moe.stream import Stream  # noqa: E402
from tests.test_glimmer_structure import tiny  # noqa: E402


@torch.no_grad()
def main():
    model, _ = tiny()  # 8 text layers
    taps = [1, 3, 5]
    moe = MoE(model, n_groups=8)
    for b in moe.blocks:
        b.router_w = torch.randn_like(b.router_w)
    ids = torch.randint(3, 500, (40,))
    ran = []
    hooks = [l.register_forward_hook(lambda m, a, o, i=i: ran.append(i)) for i, l in enumerate(model.model.language_model.layers)]

    st = Stream(model, hidden_layers=taps)
    with moe.full():
        st.feed(ids[:24], last_only=True)
    st.trim()
    assert st.context_depth() == 6
    snap = st.snapshot()
    with moe.fast(4, scope="pass"):
        st.feed(ids[24:36])
        ref = st.last_hidden.clone()
    st.restore(snap)
    with moe.fast(4, scope="pass"):
        ran.clear()
        ctx = st.feed_context(ids[24:36])
        assert sorted(set(ran)) == [0, 1, 2, 3, 4, 5], ran  # the layers above the deepest tap do not run
        assert moe.last_pass(st.context_depth())[2] == 0.5
        assert torch.equal(ctx, ref), "taps of a context-only pass must equal those of an ordinary fast pass"
        more = st.feed_context(ids[36:40])  # a second context-only pass on top of the first
        assert more.shape == (4, ref.shape[1]) and st.n == 40
    st.restore(snap)
    with moe.full():
        a = st.feed(ids[24:36])
    st2 = Stream(model, hidden_layers=taps)
    with moe.full():
        st2.feed(ids[:24], last_only=True)
        st2.trim()
        b = st2.feed(ids[24:36])
    assert torch.equal(a, b), "after the rollback the stream must be exactly where it was"
    assert moe.cost_context(0.5, st.context_depth()) < moe.cost(0.5) and moe.cost_context(0.5, None) == moe.cost(0.5)
    for h in hooks:
        h.remove()
    print("  context-only pass: runs only the tapped depth, same taps as an ordinary fast pass, exact rollback")
    print("ALL OK")


if __name__ == "__main__":
    main()
