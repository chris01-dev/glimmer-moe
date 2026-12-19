"""Chained greedy decoding: drafter guesses -> fast mode filters -> full model verifies chunks.

The full model has the last word on every token, so the output equals the full
model's own greedy output (up to floating-point ties, as with any speculative
decoder).  The same weights serve both the fast and the full tier.

Tiers can be switched off to get the baselines:
    plain               no drafter, no fast tier
    drafter + full      ordinary speculative decoding
    fast + full         self-speculative: fast mode drafts one token at a time
    drafter + fast + full   the chain

Policy switches of the chain (all off by default; none of them can change the output, because the full model
still checks every token):
    pad         the chunk handed to the full model gets extra, unchecked guesses at its end (a full pass costs
                the same however many tokens it carries)
    trust       fast mode overrides a drafted token only when it is clearly more likely than the draft
    max_rounds  at most this many drafter + fast rounds before the full model checks
    skip_conf   no fast pass at all in a cycle where the drafter is confident

Lazy-KV policy (``lazy=dict(...)``, off by default).  This one is NOT lossless: tokens that the drafter and fast
mode agree on are emitted without a full pass.  Their cache entries stay approximate (fast mode) until the next
full pass, which rewrites them exactly ("scrub"), checks the remaining guesses as the lossless chain does and
shows, for free, how many of the lazily emitted tokens the full model would have picked itself.  One cycle:
    1. the drafter drafts from the anchor (the newest emitted token, not yet in the cache);
    2. pre-gate: drafter unsure about slot 1 (``tau_hard``) -> full pass over the raw draft;
    3. one fast pass over [anchor + draft]; walk the slots: a drafted token that is fast mode's top token is
       accepted when fast mode is sure enough (``tau_agree`` on the top-1 / top-2 gap, or ``tau_prob`` on its
       probability); where they differ, fast mode's token is accepted and ends the walk when its gap is at least
       ``tau_override``; anything else ends the walk;
    4. at least ``min_lazy`` accepted and room in the lazy budget (``max_lazy``) -> emit them, no full pass;
    5. otherwise one full pass over [lazy tokens + anchor + guesses].
``source="draft"`` is the ablation without fast mode: the leading drafted tokens with confidence of at least
``tau_conf`` are emitted unverified and a full pass over [anchor + those tokens] follows at once.  With
``check_rest`` that pass also carries the rest of the draft and checks it as the lossless chain does.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .mlp import MoE
from .probe import applied
from .stream import Stream, cache_restore, cache_snapshot, cache_truncate


# --------------------------------------------------------------------------- #
# Drafters
# --------------------------------------------------------------------------- #
class NoDrafter:
    """No guesses: with a fast tier this makes fast mode draft token by token."""

    hidden_layers = None
    pass_cost = 0.0
    token_cost = 0.0

    def sync(self, tokens, feats, base, verified):
        pass

    def draft(self, anchor: int, n: int):
        return torch.empty(0, dtype=torch.long), 0, 0


class CausalLMDrafter:
    """Any small causal LM that shares the tokenizer.  Drafts ``n`` tokens greedily, one per pass."""

    hidden_layers = None

    def __init__(self, model, target_token_params: int):
        self.model = model
        self.st = Stream(model)
        self.fed: list[int] = []  # tokens currently in the drafter's cache
        self.ctx: list[int] = []  # tokens the main stream has processed
        head = model.get_output_embeddings().weight.numel()
        own = sum(p.numel() for n_, p in model.named_parameters() if "wte" not in n_ and "wpe" not in n_ and "embed" not in n_)
        self.token_cost = (own + head) / target_token_params
        self.pass_cost = self.token_cost

    def sync(self, tokens, feats, base, verified):
        self.ctx = self.ctx[:base] + [int(t) for t in tokens]

    def draft(self, anchor: int, n: int):
        want = self.ctx + [anchor]
        common = 0
        for a, b in zip(self.fed, want):
            if a != b:
                break
            common += 1
        common = min(common, len(want) - 1)  # always re-run at least the anchor
        self.st.truncate(len(self.fed) - common)
        self.fed = self.fed[:common]
        passes = tokens = 0
        nxt = torch.tensor(want[common:])
        out = []
        for _ in range(n):
            lg = self.st.feed(nxt)
            passes += 1
            tokens += nxt.numel()
            self.fed += nxt.tolist()
            tok = int(lg[-1].argmax())
            out.append(tok)
            nxt = torch.tensor([tok])
        return torch.tensor(out, dtype=torch.long), passes, tokens


class DFlashDrafter:
    """The block drafter that ships with Muse Glimmer (``MuseGlimmerAssistantModel``).

    One pass drafts ``block_size - 1`` tokens.  It is conditioned on the main model's
    hidden states at ``target_layer_ids`` for every token the main model has processed.
    In the chain those states come from fast mode for not-yet-verified tokens and are
    replaced by the full-mode states once the full model has verified them.
    """

    def __init__(self, assistant, main_model, target_token_params: int):
        from transformers.cache_utils import DFlashCache

        self.asst = assistant
        cfg = assistant.config
        self.hidden_layers = list(cfg.target_layer_ids)
        self.block = cfg.block_size
        self.mask_id = cfg.mask_token_id
        self.embed = main_model.get_input_embeddings()
        self.head = main_model.get_output_embeddings()
        self.cache = DFlashCache(config=cfg)
        self.cache.activate_past_recording()
        self.n_ctx = 0  # context tokens already inside the drafter cache
        self.pending: list[torch.Tensor] = []  # features not yet pushed into the cache
        self.snap = None  # (cache state, n_ctx) at the last verified point, while provisional context is present
        own = sum(p.numel() for p in assistant.parameters())
        self.pass_cost = (own + self.head.weight.numel()) / target_token_params
        self.token_cost = self.pass_cost  # per draft pass; a block is one pass
        self.dev = next(assistant.parameters()).device

    def _embed_raw(self, ids):
        norm = getattr(self.embed, "embed_norm", None)
        if norm is None:
            return self.embed(ids)
        try:  # DFlash embeds without the main model's embedding norm
            self.embed.embed_norm = torch.nn.Identity()
            return self.embed(ids)
        finally:
            self.embed.embed_norm = norm

    def sync(self, tokens, feats, base, verified):
        if verified:
            if self.snap is not None:  # drop the provisional (fast-mode) context added since the last verified point
                cache_restore(self.cache, self.snap[0])
                self.n_ctx, self.pending, self.snap = self.snap[1], [], None
            have = self.n_ctx + sum(p.shape[0] for p in self.pending)
            assert have == base, (have, base)
        elif self.snap is None:
            # first provisional context after a verified point: the cache holds exactly the verified context here
            assert not self.pending
            self.snap = (cache_snapshot(self.cache), self.n_ctx)
        self.pending.append(feats)

    @torch.no_grad()
    def draft(self, anchor: int, n: int):
        ctx = torch.cat(self.pending, dim=0).to(self.dev)[None]
        k = ctx.shape[1]
        self.cache.set_previous_accepted_tokens(k)
        pos = torch.arange(self.n_ctx, self.n_ctx + k + self.block, device=self.dev)[None]
        mask = torch.ones(1, self.n_ctx + k + self.block, dtype=torch.long, device=self.dev)
        noise = torch.tensor([[anchor] + [self.mask_id] * (self.block - 1)], device=self.embed.weight.device)
        out = self.asst(
            noise_embeds=self._embed_raw(noise).to(self.dev),
            context_hidden_states=ctx.to(next(self.asst.parameters()).dtype),
            position_ids=pos,
            attention_mask=mask,
            cache=self.cache,
        )
        cand = self.head(out.last_hidden_state[:, 1:].to(self.head.weight.device)).argmax(-1)[0]
        cache_truncate(self.cache, self.block)  # evict the noise block; only context stays cached
        self.n_ctx += k
        self.pending = []
        return cand.cpu(), 1, self.block


# --------------------------------------------------------------------------- #
# Accounting
# --------------------------------------------------------------------------- #
@dataclass
class Ledger:
    """Cost of a run in units of 'one full-model pass', under two hardware regimes.

    mem  - memory-bound (GPU, batch 1): a pass costs the share of weights it reads,
           however many tokens it checks.
    cpu  - compute-bound: a pass costs that share once per token in it.
    """

    full_passes: int = 0
    fast_passes: int = 0
    draft_passes: int = 0
    mem: float = 0.0
    cpu: float = 0.0
    generated: int = 0
    seconds: float = 0.0
    accepted_per_full: list = field(default_factory=list)  # tokens each full pass emitted (lazy policy: verified ones only)
    accepted_per_fast: list = field(default_factory=list)
    # guesses checked / confirmed, counted up to and including the first miss of each pass (per-token acceptance)
    full_checked: int = 0  # guesses the full model checked (from the drafter, or from fast mode when there is a fast tier)
    full_ok: int = 0
    fast_checked: int = 0  # drafter guesses fast mode checked
    fast_ok: int = 0  # ... and let through (with ``trust`` that includes the ones counted in ``trusted``)
    # policy switches (all stay 0 with the defaults)
    trusted: int = 0  # drafted tokens kept although fast mode's top token was a different one
    skips: int = 0  # cycles without a fast pass: the raw draft went straight to the full model
    pad_checked: int = 0  # padding guesses the full model got to (they are also part of full_checked / full_ok)
    pad_ok: int = 0
    # lazy-KV policy (all stay 0 without it)
    lazy_commits: int = 0  # cycles that ended without a full pass: the accepted tokens were emitted unverified
    kv_scrubs: int = 0  # full passes that had approximate cache entries of lazy tokens to rewrite
    lazy_tokens: int = 0  # tokens emitted without verification
    lazy_checked: int = 0  # ... of those, compared with the full model's top token in a later full pass
    lazy_ok: int = 0  # ... and equal to it
    hard_skips: int = 0  # cycles the pre-gate sent straight to the full model (no fast pass)
    overrides: int = 0  # walks that ended with fast mode's own token in place of the drafted one (and it was used)
    budget_hits: int = 0  # cycles whose accepted tokens were emitted lazily, but the full lazy budget forced the full pass
    final_checks: int = 0  # passes after the end that only count agreement (``final_check``; not charged, not in full_passes)

    def summary(self) -> dict:
        g = max(self.generated, 1)
        known = self.generated - self.lazy_tokens + self.lazy_checked  # tokens the full model has ruled on
        open_end = int(self.lazy_tokens > self.lazy_checked or self.final_checks > 0)  # the run ended on lazy tokens
        return dict(
            tokens=self.generated,
            full_passes=self.full_passes,
            fast_passes=self.fast_passes,
            draft_passes=self.draft_passes,
            tokens_per_full_pass=g / max(self.full_passes, 1),
            full_accept=self.full_ok / self.full_checked if self.full_checked else None,
            fast_accept=self.fast_ok / self.fast_checked if self.fast_checked else None,
            pad_accept=self.pad_ok / self.pad_checked if self.pad_checked else None,
            pad_ok=self.pad_ok,
            trusted=self.trusted,
            skips=self.skips,
            cost_units=self.mem,
            seconds=self.seconds,
            speedup_mem=g / max(self.mem, 1e-9),
            speedup_cpu=g / max(self.cpu, 1e-9),
            tok_per_s=g / max(self.seconds, 1e-9),
            lazy_commits=self.lazy_commits,
            kv_scrubs=self.kv_scrubs,
            lazy_tokens=self.lazy_tokens,
            lazy_checked=self.lazy_checked,
            lazy_ok=self.lazy_ok,
            hard_skips=self.hard_skips,
            overrides=self.overrides,
            budget_hits=self.budget_hits,
            final_checks=self.final_checks,
            lazy_share=self.lazy_tokens / g,
            lazy_agree=self.lazy_ok / self.lazy_checked if self.lazy_checked else None,
            # share of tokens equal to the full model's top token given the emitted prefix; verified tokens always are
            step_agree=1.0 - (self.lazy_checked - self.lazy_ok) / known if known > 0 else None,
            # a run that ends on lazy tokens stops without their full pass; this is the speed with that pass charged
            # (the replay in chainsim counts it by default)
            open_end=open_end,
            speedup_mem_closed=g / max(self.mem + open_end, 1e-9),
        )


# --------------------------------------------------------------------------- #
# The chain
# --------------------------------------------------------------------------- #
SKIP_SLOTS = 4  # skip_conf looks at the drafter's confidence over this many leading slots
# the lazy-KV policy's switches and their defaults (``Chain(lazy=dict(...))``; see the module notes)
LAZY = dict(
    fast=None,  # fast-mode config of the lazy pass, e.g. dict(keep=[...per layer], scope="pass")
    tau_agree=0.3,  # consensus: fast mode's top-1 / top-2 probability gap must be at least this
    tau_prob=None,  # ... or its probability for the token at least this; None = off
    tau_override=None,  # fast mode's own token replaces the drafted one when its gap is at least this; None = off
    min_lazy=2,  # fewer accepted tokens than this: the full model takes over
    max_lazy=32,  # lazy budget: unverified tokens (approximate cache entries) allowed before a full pass
    tau_hard=0.0,  # pre-gate: no fast pass when the drafter's confidence for slot 1 is below this; 0 = off
    source="fast",  # "fast", or "draft" for the ablation without fast mode
    tau_conf=0.9,  # source "draft": drafted tokens with at least this confidence are emitted unverified
    check_rest=False,  # source "draft": the full pass that follows also checks the rest of the draft behind them
    final_check=False,  # after the end, one uncharged full pass that checks the lazy tokens still unchecked
)


class Chain:
    def __init__(
        self,
        model,
        moe: MoE | None = None,
        drafter=None,
        fast: dict | None = None,  # e.g. dict(keep=32) or dict(keep=[...per layer], scope="pass"); None = no fast tier
        gamma: int = 8,  # guesses per drafter call (token-by-token drafters)
        chunk: int = 16,  # how many fast-approved tokens to collect before the full model checks
        stop_margin: float = 0.0,  # hand over to the full model early when fast mode's top-1/top-2 probability gap is below this
        eos_token_id: int | None = None,
        pad: bool = False,  # pad the chunk for the full model with unchecked guesses (see ``generate``)
        trust: float = 0.0,  # keep a drafted token against fast mode's top token when p_fast(draft) >= trust * p_fast(top); 0 = off
        max_rounds: int = 0,  # at most this many drafter + fast rounds per full pass; 0 = no limit (with 1, ``chunk`` has no effect)
        skip_conf: float = 0.0,  # no fast pass in a cycle where the drafter's confidence is at least this; 0 = off
        lazy: dict | None = None,  # the lazy-KV policy (not lossless), see LAZY; None = off
        debug: bool = False,  # lazy policy: keep the full-mode feeds (``feeds``) and the end state (``state``) of a run
    ):
        self.model, self.moe = model, moe
        self.drafter = drafter or NoDrafter()
        self.fast = fast
        self.gamma, self.chunk, self.stop_margin = gamma, chunk, stop_margin
        self.eos = eos_token_id
        self.pad, self.trust, self.max_rounds, self.skip_conf = bool(pad), float(trust), int(max_rounds), float(skip_conf)
        if fast is not None and moe is None:
            raise ValueError("a fast tier needs the MoE controller")
        if not 0.0 <= self.trust <= 1.0:
            raise ValueError("trust must be between 0 and 1")
        if self.max_rounds < 0 or self.skip_conf < 0:
            raise ValueError("max_rounds and skip_conf cannot be negative")
        self.debug, self.feeds, self.state = bool(debug), None, None
        self.lazy = None if lazy is None else self._lazy_config(lazy)

    def _lazy_config(self, lazy: dict) -> dict:
        """The lazy policy with its defaults filled in; stops on values that make no sense."""
        unknown = set(lazy) - set(LAZY)
        if unknown:
            raise ValueError(f"unknown lazy switch {sorted(unknown)} (known: {', '.join(LAZY)})")
        if self.pad or self.trust or self.max_rounds or self.skip_conf or self.stop_margin:
            raise ValueError("the lazy policy does not combine with pad, trust, max_rounds, skip_conf or stop_margin")
        z = {**LAZY, **lazy}
        if z["source"] not in ("fast", "draft"):
            raise ValueError("lazy source must be 'fast' or 'draft'")
        if z["source"] == "fast":
            z["fast"] = z["fast"] if z["fast"] is not None else self.fast
            if z["fast"] is None or self.moe is None:
                raise ValueError("the lazy policy needs a fast-mode config and the MoE controller")
        z["min_lazy"], z["max_lazy"] = int(z["min_lazy"]), int(z["max_lazy"])
        if z["min_lazy"] < 1 or z["max_lazy"] < 1:
            raise ValueError("min_lazy and max_lazy must be at least 1")
        for k in ("tau_agree", "tau_hard", "tau_conf"):
            z[k] = float(z[k])
            if z[k] < 0:
                raise ValueError(f"{k} cannot be negative")
        for k in ("tau_prob", "tau_override"):
            if z[k] is not None:
                z[k] = float(z[k])
                if z[k] < 0:
                    raise ValueError(f"{k} cannot be negative")
        z["final_check"] = bool(z["final_check"])
        z["check_rest"] = bool(z["check_rest"])
        return z

    def _full(self):
        return self.moe.full() if self.moe is not None else _null()

    def _sure(self, dr, d) -> bool:
        """skip_conf: is the drafter confident enough about its first slots to go without the fast tier?"""
        conf = getattr(dr, "last_conf", None)  # set by drafters that have a confidence signal
        if self.skip_conf <= 0 or conf is None or len(conf) == 0 or len(d) == 0:
            return False
        return float(conf[:SKIP_SLOTS].float().mean()) >= self.skip_conf

    def _accept(self, d, p, lf):
        """(leading drafts fast mode lets through, how many of those only because of ``trust``).

        ``p[j]`` is fast mode's top token for draft ``d[j]``, ``lf`` its logits.  The pass was fed the drafted
        tokens, so its predictions after a kept draft are still valid.
        """
        if self.trust <= 0 or len(d) == 0:
            return _lead(d, p), 0
        pr = lf[: len(d)].float().softmax(-1)
        p_draft = pr.gather(1, d.to(pr.device)[:, None])[:, 0]
        kept = (p_draft >= self.trust * pr.max(-1).values).cpu()
        n = trusted = 0
        for g, t, k in zip(d.tolist(), p.tolist(), kept.tolist()):
            if g != t and not k:
                break
            n += 1
            trusted += g != t
        return n, trusted

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, max_new_tokens: int = 128):
        """Greedy decoding.  Returns (prompt + new tokens, Ledger).

        One cycle = rounds of (drafter pass, fast pass) that collect a chunk, then one full pass that checks it.
        Padding (``pad``) adds guesses after the part fast mode approved:
          * fast mode is unsure where it disagrees with the draft (early handover): the rest of the draft,
            from that token on (when no draft is left, fast mode's own unsure token);
          * the rounds end for another reason right after fast mode replaced a drafted token: the drafter's
            continuation for the replacement, if the drafter can give one for free (``continuation``).
        """
        if self.lazy is not None:
            return self._generate_lazy(prompt, max_new_tokens)
        dr, led = self.drafter, Ledger()
        st = Stream(self.model, hidden_layers=dr.hidden_layers)
        prompt = prompt.view(-1).cpu()
        P = prompt.numel()
        with self._full():
            lg = st.feed(prompt, last_only=True)
        st.trim()
        dr.sync(prompt.tolist(), st.last_hidden, 0, True)
        anchor = int(lg[-1].argmax())
        out = prompt.tolist() + [anchor]
        t0 = time.perf_counter()
        plain = self.fast is None and isinstance(dr, NoDrafter)

        def done():
            return len(out) - P >= max_new_tokens or (self.eos is not None and self.eos in out[P:])

        while not done():
            snap = st.snapshot()
            chunk: list[int] = []
            n_pad = 0  # guesses at the end of the chunk that fast mode did not approve
            if self.fast is not None:
                cur, rounds, repl = anchor, 0, None
                while len(chunk) < self.chunk and not (self.max_rounds and rounds >= self.max_rounds):
                    d, dp, dt = dr.draft(cur, self.gamma)
                    led.draft_passes += dp
                    led.mem += dp * dr.pass_cost
                    led.cpu += dt * dr.token_cost if not isinstance(dr, DFlashDrafter) else dp * dr.pass_cost
                    if rounds == 0 and self._sure(dr, d):  # confident drafter: the full model checks the raw draft
                        chunk = d.tolist()
                        led.skips += 1
                        break
                    rounds += 1
                    seg = torch.cat([torch.tensor([cur]), d])
                    with applied(self.moe, self.fast):
                        lf = st.feed(seg)
                    p = lf.argmax(-1).cpu()
                    ntok, act, uni = self.moe.last_pass()
                    led.fast_passes += 1
                    led.mem += self.moe.cost(uni)
                    led.cpu += ntok * self.moe.cost(act)
                    n, trusted = self._accept(d, p, lf)
                    led.trusted += trusted
                    led.fast_ok += n
                    led.fast_checked += n + (1 if n < len(d) else 0)
                    st.truncate(len(d) - n)
                    dr.sync(seg[: n + 1].tolist(), None if st.last_hidden is None else st.last_hidden[: n + 1], st.n - (n + 1), False)
                    led.accepted_per_fast.append(n + 1)
                    unsure = False
                    if self.stop_margin > 0:
                        top2 = lf[n].float().softmax(-1).topk(2).values
                        unsure = float(top2[0] - top2[1]) < self.stop_margin
                    if unsure:  # fast mode is guessing here: let the full model decide this token itself
                        chunk += d[:n].tolist()
                        if self.pad:  # ... but a guess is free: the drafter may be right where fast mode is unsure
                            tail = d[n:].tolist() if n < len(d) else [int(p[n])]
                            chunk += tail
                            n_pad = len(tail)
                        break
                    chunk += d[:n].tolist() + [int(p[n])]
                    cur = int(p[n])
                    repl = (n, cur) if n < len(d) else None  # fast mode replaced the draft of slot n with its own token
                    if self.eos is not None and self.eos in chunk:
                        break
                else:  # no break: the chunk is long enough or max_rounds is reached
                    if self.pad and repl is not None and hasattr(dr, "continuation"):
                        tail = dr.continuation(*repl).tolist()  # what the drafter would have drafted after the replacement
                        chunk += tail
                        n_pad = len(tail)
                st.restore(snap)
            elif not plain:
                d, dp, dt = dr.draft(anchor, self.gamma)
                led.draft_passes += dp
                led.mem += dp * dr.pass_cost
                led.cpu += dt * dr.token_cost if not isinstance(dr, DFlashDrafter) else dp * dr.pass_cost
                chunk = d.tolist()
            seg = torch.tensor([anchor] + chunk)
            with self._full():
                q = st.feed(seg).argmax(-1).cpu()
            led.full_passes += 1
            led.mem += 1.0
            led.cpu += seg.numel()
            k = _lead(seg[1:], q)
            led.full_ok += k
            led.full_checked += k + (1 if k < len(chunk) else 0)
            core = len(chunk) - n_pad  # the part fast mode approved (or, without a fast pass, the draft)
            if n_pad and k >= core:
                led.pad_ok += k - core
                led.pad_checked += k - core + (1 if k < len(chunk) else 0)
            st.truncate(len(chunk) - k)
            st.trim()
            dr.sync(seg[: k + 1].tolist(), None if st.last_hidden is None else st.last_hidden[: k + 1], st.n - (k + 1), True)
            out += chunk[:k] + [int(q[k])]
            led.accepted_per_full.append(k + 1)
            anchor = int(q[k])
            if torch.cuda.is_available():
                torch.cuda.empty_cache()  # keep the allocator's cache out of (slow) shared GPU memory on long runs
        led.seconds = time.perf_counter() - t0
        out = out[: P + max_new_tokens]
        if self.eos is not None and self.eos in out[P:]:
            out = out[: P + out[P:].index(self.eos) + 1]
        led.generated = len(out) - P - 1  # the first new token came from the prompt pass
        return torch.tensor(out), led

    # ----------------------------------------------------------------------- #
    # Lazy-KV policy (opt-in, not lossless)
    # ----------------------------------------------------------------------- #
    def _walk(self, d: list, lf):
        """The slot walk of the lazy policy.  ``lf[i]`` are fast mode's logits for draft ``d[i]``.

        Returns (accepted tokens, how many of them are drafted tokens, the walk ended with an override).
        An override is always the last accepted token.
        """
        z, acc = self.lazy, []
        if not d:
            return acc, 0, False
        pr = lf[: len(d)].float().softmax(-1)
        top2 = pr.topk(2, dim=-1)
        top = top2.indices[:, 0].tolist()
        gap = (top2.values[:, 0] - top2.values[:, 1]).tolist()
        p_d = pr.gather(1, torch.tensor(d, device=pr.device)[:, None])[:, 0].tolist()
        for i, tok in enumerate(d):
            if tok == top[i]:  # consensus, if fast mode is sure enough
                if gap[i] >= z["tau_agree"] or (z["tau_prob"] is not None and p_d[i] >= z["tau_prob"]):
                    acc.append(tok)
                    continue
                break
            if z["tau_override"] is not None and gap[i] >= z["tau_override"]:  # fast mode is sure of another token
                acc.append(top[i])
                return acc, len(acc) - 1, True
            break
        return acc, len(acc), False

    @torch.no_grad()
    def _generate_lazy(self, prompt: torch.Tensor, max_new_tokens: int = 128):
        """Greedy decoding with the lazy-KV policy (module notes).  Returns (prompt + new tokens, Ledger).

        Bookkeeping: ``exact`` is the cache length up to which every entry is exact (full mode); ``lazy`` are the
        emitted tokens behind that point, whose entries come from fast mode; the anchor is emitted but not in the
        cache.  At the start of every cycle the cache holds exactly ``exact + len(lazy)`` tokens, which are all
        emitted tokens before the anchor.  The cache is only trimmed right after a full pass.
        """
        z, dr, led = self.lazy, self.drafter, Ledger()
        st = Stream(self.model, hidden_layers=dr.hidden_layers)
        prompt = prompt.view(-1).cpu()
        P = prompt.numel()
        with self._full():
            lg = st.feed(prompt, last_only=True)
        st.trim()
        dr.sync(prompt.tolist(), st.last_hidden, 0, True)
        anchor = int(lg[-1].argmax())
        out = prompt.tolist() + [anchor]
        exact, lazy = st.n, []
        self.feeds = [(prompt.tolist(), P)] if self.debug else None  # full-mode feeds: (tokens fed, entries kept)
        t0 = time.perf_counter()

        def done():
            return len(out) - P >= max_new_tokens or (self.eos is not None and self.eos in out[P:])

        def cut(toks):
            """Tokens that may still be emitted lazily: not past the last new token, nothing after an end token."""
            toks = toks[: max_new_tokens - (len(out) - P)]
            if self.eos is not None and self.eos in toks:
                toks = toks[: toks.index(self.eos) + 1]
            return toks

        def emit_lazy(acc):
            """``acc`` is emitted without a full pass; its last token is the new anchor."""
            nonlocal anchor
            lazy.extend([anchor] + acc[:-1])
            out.extend(acc)
            led.lazy_tokens += len(acc)
            anchor = acc[-1]

        def full_pass(guesses, charge=True):
            """Scrub + verify: one full pass over [lazy tokens + anchor + guesses] from the last exact point."""
            nonlocal anchor, exact, lazy
            st.truncate(st.n - exact)  # every approximate entry goes (this cycle's fast pass too, if one ran)
            L = len(lazy)
            seg = lazy + [anchor] + guesses
            with self._full():
                q = st.feed(torch.tensor(seg)).argmax(-1).cpu().tolist()
            # row j is the full model's token after seg[j] given the emitted prefix: rows 0 .. L-1 rule on the
            # lazily emitted tokens (the next lazy token, or the anchor), the rows from L on check the guesses
            led.lazy_checked += L
            led.lazy_ok += sum(a == b for a, b in zip(q[:L], seg[1 : L + 1]))
            k = _lead(torch.tensor(guesses, dtype=torch.long), torch.tensor(q[L:]))  # q[L] is the token after the anchor
            st.truncate(len(guesses) - k)
            st.trim()
            keep = L + 1 + k
            dr.sync(seg[:keep], None if st.last_hidden is None else st.last_hidden[:keep], exact, True)
            if self.debug:
                self.feeds.append((seg, keep))
            exact, lazy = st.n, []
            if not charge:  # the check after the end: nothing is emitted
                led.final_checks += 1
                return
            led.kv_scrubs += int(L > 0 and z["source"] == "fast")
            led.full_passes += 1
            led.mem += 1.0
            led.cpu += len(seg)
            led.full_ok += k
            led.full_checked += k + (1 if k < len(guesses) else 0)
            out.extend(guesses[:k] + [q[L + k]])
            led.accepted_per_full.append(k + 1)
            anchor = q[L + k]

        while not done():
            d, dp, dt = dr.draft(anchor, self.gamma)
            led.draft_passes += dp
            led.mem += dp * dr.pass_cost
            led.cpu += dt * dr.token_cost if not isinstance(dr, DFlashDrafter) else dp * dr.pass_cost
            d = d.tolist()
            conf = getattr(dr, "last_conf", None)  # set by drafters that have a confidence signal
            conf = [] if conf is None else conf.tolist()[: len(d)]
            if z["source"] == "draft":  # ablation: trust the drafter's own confidence, no fast pass
                m = 0
                while m < min(len(conf), z["max_lazy"]) and conf[m] >= z["tau_conf"]:
                    m += 1
                acc = cut(d[:m])
                # with check_rest the same full pass goes on to check the drafted tokens behind the unverified ones
                # (with no confident token at all this is a cycle of drafter + full)
                rest = d[m:] if z["check_rest"] and len(acc) == m else []
                if acc:
                    emit_lazy(acc)  # no cache entries yet: the full pass below writes exact ones
                if not done():
                    full_pass(rest)
            elif z["tau_hard"] > 0 and conf and conf[0] < z["tau_hard"]:  # hard token: straight to the full model
                led.hard_skips += 1
                full_pass(d)
            else:
                with applied(self.moe, z["fast"]):
                    lf = st.feed(torch.tensor([anchor] + d))
                ntok, act, uni = self.moe.last_pass()
                led.fast_passes += 1
                led.mem += self.moe.cost(uni)
                led.cpu += ntok * self.moe.cost(act)
                acc, n_draft, over = self._walk(d, lf)
                del lf
                led.fast_ok += n_draft
                led.fast_checked += n_draft + (1 if n_draft < len(d) else 0)
                led.accepted_per_fast.append(len(acc))  # here: the tokens the walk accepted (no token of fast mode's own on top)
                if len(acc) < z["min_lazy"]:  # stuck: the full model checks the override, or else the raw draft
                    led.overrides += over
                    full_pass(acc if over else d)
                else:
                    commit = len(lazy) + len(acc) < z["max_lazy"]
                    rest = [] if over else d[len(acc) :]  # what is left of the draft behind the accepted tokens
                    over = over and len(cut(acc)) == len(acc)
                    acc = cut(acc)
                    led.overrides += over
                    # of this pass's 1 + len(d) entries keep those of the anchor and of all of acc but its last token
                    st.truncate(1 + len(d) - len(acc))
                    if commit:
                        feats = None if st.last_hidden is None else st.last_hidden[: len(acc)]
                        dr.sync([anchor] + acc[:-1], feats, st.n - len(acc), False)  # provisional context
                        led.lazy_commits += 1
                    else:
                        led.budget_hits += 1
                    emit_lazy(acc)
                    if not commit and not done():  # the lazy budget is full
                        full_pass(rest)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()  # keep the allocator's cache out of (slow) shared GPU memory on long runs
        led.seconds = time.perf_counter() - t0
        emitted = list(out)
        if z["final_check"] and lazy:  # the run ended on unverified tokens: look at them once (not charged)
            full_pass([], charge=False)
            anchor = None  # it is in the cache now
        out = out[: P + max_new_tokens]
        if self.eos is not None and self.eos in out[P:]:
            out = out[: P + out[P:].index(self.eos) + 1]
        led.generated = len(out) - P - 1  # the first new token came from the prompt pass
        if self.debug:
            self.state = dict(stream=st, exact=exact, lazy=list(lazy), anchor=anchor, emitted=emitted)
        return torch.tensor(out), led


def _lead(guess: torch.Tensor, pred: torch.Tensor) -> int:
    """How many leading guesses match the verifier's predictions (pred[j] is the verifier's token for guess[j])."""
    n = 0
    for g, p in zip(guess.tolist(), pred.tolist()):
        if g != p:
            break
        n += 1
    return n


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False
