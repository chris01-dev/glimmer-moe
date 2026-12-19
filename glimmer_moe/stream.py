"""A token stream with one KV cache that both modes of the same weights can share.

Full mode and fast mode use the same weights, so their keys/values live in the same
space.  The chain exploits that: verified tokens keep the *exact* (full-mode)
keys/values, fast mode appends approximate entries for the tokens it is still
checking, and those entries are dropped again before the full model verifies.

Rollback is done by snapshot/restore of tensor references (no copies), which stays
exact for sliding-window cache layers too (their own ``crop`` trims history).
"""
from __future__ import annotations

import torch


def cache_snapshot(cache):
    return [
        (getattr(l, "keys", None), getattr(l, "values", None), getattr(l, "cumulative_length", None)) for l in cache.layers
    ]


def cache_restore(cache, snap):
    for l, (k, v, c) in zip(cache.layers, snap):
        if k is not None:
            l.keys, l.values = k, v
        if c is not None:
            l.cumulative_length = c


def cache_truncate(cache, r: int):
    """Drop the last ``r`` tokens from every layer without trimming window history."""
    if r <= 0:
        return
    for l in cache.layers:
        if getattr(l, "keys", None) is not None and getattr(l, "is_initialized", True):
            l.keys, l.values = l.keys[..., :-r, :], l.values[..., :-r, :]
            if hasattr(l, "cumulative_length"):
                l.cumulative_length -= r


class Stream:
    def __init__(self, model, hidden_layers: list[int] | None = None):
        self.model = model
        self.cache = None
        self.n = 0  # tokens currently in the cache
        self.hidden_layers = hidden_layers  # decoder layers whose outputs to return (for feature-conditioned drafters)
        self.last_hidden = None
        self.device = next(model.parameters()).device
        import inspect

        self._can_slice = "logits_to_keep" in inspect.signature(model.forward).parameters
        # for context-only passes: the model body without the output head, and the config whose layer count
        # bounds the decoder loop (Muse Glimmer: model.model and model.model.language_model.config)
        self._body = getattr(model, "model", None)
        self._depth_cfg = getattr(getattr(self._body, "language_model", None), "config", None)

    @torch.no_grad()
    def feed(self, ids: torch.Tensor, last_only: bool = False) -> torch.Tensor:
        """Run ``ids`` on top of the cache.

        1-D ids: returns logits (len(ids), vocab); row j predicts the token after ids[j].
        2-D ids (B, n), B parallel streams of equal length: returns logits (B, n, vocab).
        ``last_only``: compute logits for the last position only where the model supports it (long prompts:
        the output head over every position is the largest allocation of a pass).
        """
        return self.feed_grad(ids, last_only)

    def feed_grad(self, ids: torch.Tensor, last_only: bool = False) -> torch.Tensor:
        """``feed`` without switching gradients off (for training a fast-mode add-on)."""
        batched = ids.dim() == 2
        ids = ids.to(self.device) if batched else ids.to(self.device).view(1, -1)
        kw = {"output_hidden_states": True} if self.hidden_layers else {}
        if last_only and self._can_slice:
            kw["logits_to_keep"] = 1
        out = self.model(input_ids=ids, cache=self.cache, use_cache=True, **kw)
        if self.cache is None:
            self.cache = out.cache
            self.cache.activate_past_recording()  # sliding-window layers: keep history until we trim
        self.n += ids.shape[1]
        if self.hidden_layers:
            # hidden_states[0] is the embedding output, so layer i's output is index i + 1
            self.last_hidden = torch.cat([out.hidden_states[i + 1][0] for i in self.hidden_layers], dim=-1)
        return out.logits if batched else out.logits[0]

    def context_depth(self) -> int | None:
        """How many decoder layers a context-only pass runs (the deepest tapped layer and everything below it),
        or None when this model has no shortcut and a context-only pass is an ordinary pass."""
        if not self.hidden_layers or self._depth_cfg is None or not hasattr(self._depth_cfg, "num_hidden_layers"):
            return None
        depth = max(self.hidden_layers) + 1
        return depth if depth < self._depth_cfg.num_hidden_layers else None

    def feed_context(self, ids: torch.Tensor, grad: bool = False) -> torch.Tensor:
        """Context-only pass for a feature-conditioned drafter: run ``ids`` (1-D) on top of the cache only as deep
        as the deepest tapped layer, skip the layers above it and the output head, and return the tap features
        (len(ids), taps * hidden), as ``last_hidden`` holds them after ``feed``.

        Afterwards the cache has entries for the layers that ran only.  That is fine between ``snapshot()`` and
        ``restore()``, which is how the chain treats every provisional pass; further context-only passes may
        follow before the restore, an ordinary ``feed`` may not.
        """
        assert self.hidden_layers and self.cache is not None, "needs tapped layers and a prefix in the cache"
        depth = self.context_depth()
        ids = ids.to(self.device).view(1, -1)
        with torch.enable_grad() if grad else torch.no_grad():
            if depth is None:  # no shortcut for this model
                out = self.model(input_ids=ids, cache=self.cache, use_cache=True, output_hidden_states=True)
                taps = [out.hidden_states[i + 1][0] for i in self.hidden_layers]
            else:
                # The taps are read straight from the layers: in a shortened run the framework reports the deepest
                # layer after the final normalisation, which is not what the drafter is conditioned on.
                got, layers = {}, self._body.language_model.layers
                hooks = [layers[i].register_forward_hook(lambda m, a, o, i=i: got.__setitem__(i, o[0] if isinstance(o, tuple) else o))
                         for i in self.hidden_layers]
                cfg, full_depth = self._depth_cfg, self._depth_cfg.num_hidden_layers
                cfg.num_hidden_layers = depth  # the decoder loop runs layers[:num_hidden_layers]
                try:
                    self._body(input_ids=ids, cache=self.cache, use_cache=True)
                finally:
                    cfg.num_hidden_layers = full_depth
                    for h in hooks:
                        h.remove()
                taps = [got[i][0] for i in self.hidden_layers]
            self.n += ids.shape[1]
            self.last_hidden = torch.cat(taps, dim=-1)
        return self.last_hidden

    # -- rollback ---------------------------------------------------------- #
    def snapshot(self):
        return self.n, cache_snapshot(self.cache)

    def restore(self, snap):
        self.n = snap[0]
        cache_restore(self.cache, snap[1])

    def truncate(self, r: int):
        """Drop the last ``r`` tokens (without trimming any window history)."""
        if r > 0:
            cache_truncate(self.cache, r)
            self.n -= r

    def trim(self):
        """Let sliding-window layers shrink back to their window. Only call at a point you never roll back past."""
        self.cache.crop(0)
