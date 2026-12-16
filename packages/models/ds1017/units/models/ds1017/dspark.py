# Copyright (c) 2023 DeepSeek
# SPDX-License-Identifier: MIT
"""``models.ds1017.dspark``: DSpark, DS 1017's block drafter (``core.contracts.plan.BlockDrafter``). After
``DSparkAttention``, ``DSparkBlock``, ``DSparkMarkovHead`` and ``Transformer.forward_spec`` of the
reference implementation shipped with the checkpoint (``inference/model.py`` of
deepseek-ai/DeepSeek-V4.1-Flash; LICENSE.deepseek in ``kernels/ds1017``).

The draft layers (``mtp.*``) are backbone-like blocks whose attention sees a sliding window of keys
made from the target's states, not from their own inputs: at each position the backbone computed,
the streams going into the target layers (``dspark_target_layer_ids``), averaged over their copies
and side by side, are projected (``main_proj``, ``main_norm``) and each draft layer keeps that
position's key (its ``wkv``, ``kv_norm``, rotation, FP8) in a ring of ``sliding_window`` entries per
row. A block is the last accepted token and ``dspark_block_size - 1`` noise tokens at the positions
after the last one in the rings; every query of the block sees the whole ring and the whole block.
The block's positions go through the shared head; each position's logits get a bias from the Markov
head on the token before it, so the drafts come out one after another (greedy: what verification
compares against).

The rings are this drafter's own, by row of the persistent batch; they hold keys of the positions the
backbone computed for the row, which with the prefix cache are those after the hit (bounded replay
computes at least the window's last ones again). A missing key only costs acceptance: verification
decides. Every operation is a definition of the kernel catalog, so any backend that runs the model
runs the draft.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

GREEDY = "dspark"


class DSparkDrafter:
    """``model.block_drafter`` of ``models.ds1017`` with ``spec.algorithm = "dspark"``."""

    def __init__(self, model: Any) -> None:
        self.model = model
        cfg = model.cfg
        self.cfg = cfg
        self.block = cfg.dspark_block_size
        self.layers = list(cfg.draft_layers)
        self.win = cfg.sliding_window
        self.ring: torch.Tensor | None = None
        """``[rows, draft layers, window, head_dim]``: each row's keys by position modulo the window."""
        self.valid: torch.Tensor | None = None
        """``[rows, window]``: which entries of a row's ring hold a key of its current request."""
        self.last: torch.Tensor | None = None
        """``[rows]``: the latest position in a row's ring (-1: none)."""

    # ---------------------------------------------------------------- BlockDrafter

    def validate_spec_config(self, config: Any) -> int:
        if str(config["spec.algorithm"]) != GREEDY:
            return 0
        tokens = int(config["spec.num_draft_tokens"])
        if tokens != self.block + 1:
            raise ValueError(f"spec.num_draft_tokens = {tokens}: DSpark verifies the token before its block and "
                             f"the block's {self.block} drafts, {self.block + 1}")
        return tokens

    def supports_async_draft(self, batch_size: int) -> bool:
        return False

    def reset_rows(self, rows: set[int] | None = None) -> None:
        if self.valid is None or self.last is None:
            return
        if rows is None:
            self.valid.zero_()
            self.last.fill_(-1)
            return
        index = torch.tensor(sorted(rows), dtype=torch.long, device=self.valid.device)
        self.valid[index] = False
        self.last[index] = -1

    def prefill_draft(self, rows: Sequence[int], starts: Sequence[int], counts: Sequence[int], sampled: torch.Tensor,
                      target_hidden: torch.Tensor, *, sample_at: Sequence[int] | None = None) -> torch.Tensor:
        """The prompt's states into the rings; then a block for each row that sampled (``sample_at``: its
        index among ``rows``), from the sampled token at the position after its prompt's part."""
        at = self.model.hidden_at
        assert at is not None, "forward_hidden ran before"
        tok_rows, tok_pos = at
        self._keep(tok_rows, tok_pos, target_hidden)
        picked = range(len(rows)) if sample_at is None else sample_at
        if not len(picked):
            return torch.empty(0, self.block, dtype=torch.int64, device=target_hidden.device)
        row_index = self._row_index(tok_rows, rows, [i for i in picked])
        first = torch.tensor([starts[i] + counts[i] for i in picked], dtype=torch.long, device=target_hidden.device)
        return self._draft(row_index, sampled.view(-1).long(), first)

    def step_draft(self, idx: torch.Tensor, starts: torch.Tensor, accepts: torch.Tensor, last_tokens: torch.Tensor,
                   target_hidden: torch.Tensor) -> torch.Tensor:
        """After a verify step of ``block + 1`` tokens a row (``idx``: the rows, as the layers number them):
        the accepted ones' states into the rings, then a block from the token the target sampled after
        them. A replayed graph's step leaves ``hidden_at`` as the last eager forward set it, so the rows and
        positions come from here."""
        d, n = self.block + 1, idx.numel()
        tok_rows = idx.long().repeat_interleave(d)
        tok_pos = starts.long().repeat_interleave(d) + torch.arange(d, device=idx.device).repeat(n)
        keep = tok_pos < (starts + accepts).long().repeat_interleave(d)
        self._keep(tok_rows[keep], tok_pos[keep], target_hidden[:n * d][keep])
        return self._draft(idx.long(), last_tokens.view(-1).long(), (starts + accepts).long())

    # ---------------------------------------------------------------- the draft's math

    def _k(self, definition: str) -> Any:
        """A definition's solution for an eager step: the draft runs outside any graph."""
        return self.model.layers.kernels("prefill", definition)

    def _weights(self) -> tuple[Any, list[Any]]:
        weights = self.model._layer_weights()
        n = self.cfg.num_hidden_layers
        return weights[n], list(weights[n + 1:])

    def _rings(self, rows: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The rings of at least ``rows`` rows; grown, what they held kept."""
        if self.ring is None or self.valid is None or self.last is None or self.ring.device != device:
            self.ring = torch.zeros(rows, len(self.layers), self.win, self.cfg.head_dim, dtype=torch.bfloat16,
                                    device=device)
            self.valid = torch.zeros(rows, self.win, dtype=torch.bool, device=device)
            self.last = torch.full((rows,), -1, dtype=torch.long, device=device)
        elif self.ring.shape[0] < rows:
            more = rows - self.ring.shape[0]
            self.ring = torch.cat([self.ring, self.ring.new_zeros(more, *self.ring.shape[1:])])
            self.valid = torch.cat([self.valid, self.valid.new_zeros(more, self.win)])
            self.last = torch.cat([self.last, self.last.new_full((more,), -1)])
        return self.ring, self.valid, self.last

    @staticmethod
    def _row_index(tok_rows: torch.Tensor, rows: Sequence[int], picked: Sequence[int]) -> torch.Tensor:
        """The batch row each picked step row's tokens belong to (``hidden_at``'s index space)."""
        unique = torch.unique_consecutive(tok_rows)
        if unique.numel() == len(rows):
            return unique[torch.tensor(list(picked), dtype=torch.long, device=tok_rows.device)].long()
        return torch.tensor([rows[i] for i in picked], dtype=torch.long, device=tok_rows.device)

    def _keep(self, tok_rows: torch.Tensor, tok_pos: torch.Tensor, hidden: torch.Tensor) -> None:
        """Each token's key of every draft layer into its row's ring; of a row, the window's last ones."""
        if not tok_rows.numel():
            return
        cfg, k = self.cfg, self._k
        _, drafts = self._weights()
        rows, pos = tok_rows.long(), tok_pos.long()
        ring, valid, last = self._rings(int(rows.max()) + 1, hidden.device)
        latest = torch.full_like(last, -1).scatter_reduce(0, rows, pos, "amax")  # [ring rows]
        newest = latest[rows]
        keep = pos > newest - self.win  # older ones would share an entry with a newer one
        rows, pos, hidden = rows[keep], pos[keep], hidden[keep]
        first = drafts[0]
        main = k("ds.linear_fp8@1")(hidden.to(torch.bfloat16), first["main_proj.weight"], first["main_proj.scale"],
                                   first["main_proj.packed"])
        main = k("ds.rms_norm@1")(main, first["main_norm.weight"], cfg.rms_norm_eps)
        slot = pos % self.win
        for j, (layer, w) in enumerate(zip(self.layers, drafts, strict=True)):
            kv = k("ds.linear_fp8@1")(main, w["attn.wkv.weight"], w["attn.wkv.scale"], w["attn.wkv.packed"])
            kv = k("ds.transform@1")(kv, w["attn.kv_norm.weight"], cfg.rms_norm_eps,
                                     self.model.layers.cos_sin(layer, kv.device), pos, cfg.qk_rope_head_dim, "fp8")
            ring[rows, j, slot] = kv.to(ring.dtype)
        # A row whose positions went back holds another request now: what the earlier one left goes.
        seen = latest >= 0
        restarted = seen & (latest < last)
        valid[restarted] = False
        valid[rows, slot] = True
        last.copy_(torch.where(restarted, latest, torch.maximum(last, latest)))

    def _draft(self, rows: torch.Tensor, tokens: torch.Tensor, first: torch.Tensor) -> torch.Tensor:
        """A block per row: ``tokens`` at ``first``, noise after it; the ``block`` drafts after ``tokens``."""
        cfg, layers = self.cfg, self.model.layers
        k = self._k
        top, drafts = self._weights()
        b, n = self.block, rows.numel()
        device = tokens.device
        ring, valid, _ = self._rings(int(rows.max()) + 1 if n else 1, device)
        ids = torch.full((n, b), cfg.dspark_noise_token_id, dtype=torch.long, device=device)
        ids[:, 0] = tokens
        pos = (first.view(-1, 1) + torch.arange(b, device=device)).flatten()
        x0 = self.model.embedding.embed(ids.flatten(), top["embed.weight"])
        h = x0.unsqueeze(1).expand(-1, cfg.hc_mult, -1).contiguous()
        pre = layers.hc_pre0(h.shape[0], device)
        x: torch.Tensor | None = None
        post = comb = None
        heads, dim, rd, eps = cfg.num_attention_heads, cfg.head_dim, cfg.qk_rope_head_dim, cfg.rms_norm_eps
        # Each query's keys: its row's ring (the entries that hold one), then its row's block.
        ring_idx = rows.view(-1, 1) * self.win + torch.arange(self.win, device=device)
        ring_idx = torch.where(valid[rows], ring_idx, torch.full_like(ring_idx, -1))
        own = torch.arange(n, device=device).view(-1, 1) * b + torch.arange(b, device=device)
        for j, (layer, w) in enumerate(zip(self.layers, drafts, strict=True)):
            y, h, attn_pre, post, comb = self._hc(x, h, pre, post, comb, w, "attn")
            q, kv, _ = k("ds.attn_qkv@1")(
                y, w["attn.wq_a.weight"], w["attn.wq_a.scale"], w["attn.wq_a.packed"],
                w["attn.wkv.weight"], w["attn.wkv.scale"], w["attn.wkv.packed"], w["attn.q_norm.weight"], eps,
                w["attn.wq_b.weight"], w["attn.wq_b.scale"], w["attn.wq_b.packed"], None, None, None, heads, dim)
            table = layers.cos_sin(layer, device)
            kv = k("ds.transform@1")(kv, w["attn.kv_norm.weight"], eps, table, pos, rd, "fp8")
            keys = ring[:, j].flatten(0, 1)
            source = torch.cat([keys, kv.to(keys.dtype)])
            idx = torch.cat([ring_idx, own + keys.shape[0]], dim=1).repeat_interleave(b, dim=0).to(torch.int32)
            out = k("ds.sparse_attn_out@1")(
                q, table, pos, rd, source, idx, w["attn.attn_sink"], dim ** -0.5, cfg.o_groups,
                w["attn.wo_a.weight"], w["attn.wo_b.weight"], w["attn.wo_b.scale"], w["attn.wo_b.packed"])
            y, h, pre, post, comb = self._hc(out, h, attn_pre, post, comb, w, "ffn")
            x = self._moe(y, w)
        last = drafts[-1]
        assert x is not None and post is not None and comb is not None
        h = k("ds.hc_post@1")(x, h, post, comb)
        hidden = k("ds.rms_norm@1")(k("ds.hc_pre@1")(h, pre), last["norm.weight"], eps)
        logits = layers.linear(hidden, top["head.weight"]).float().view(n, b, -1)
        out_ids = torch.empty(n, b, dtype=torch.long, device=device)
        prev = tokens
        embed, head = last["markov_head.embed.weight"], last["markov_head.head.weight"]
        for i in range(b):  # the Markov head's bias from the token before each position, in order
            bias = k("ds.linear@1")(embed[prev], head).float()
            prev = (logits[:, i] + bias).argmax(dim=-1)
            out_ids[:, i] = prev
        return out_ids

    def _hc(self, x: torch.Tensor | None, stream: torch.Tensor, pre: torch.Tensor, post: torch.Tensor | None,
            comb: torch.Tensor | None, w: Any, which: str
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        return self._k("ds.hc_step@1")(
            x, stream, pre, post, comb, w[f"hc_{which}_fn"], w[f"hc_{which}_scale"], w[f"hc_{which}_base"],
            w[f"{which}_norm.weight"], cfg.rms_norm_eps, cfg.hc_sinkhorn_iters, cfg.hc_eps, None)

    def _moe(self, x: torch.Tensor, w: Any) -> torch.Tensor:
        """``MoE.forward`` on one rank, which holds all of a draft layer's experts."""
        cfg, k = self.cfg, self._k
        weights, indices = k("ds.moe_gate@1")(x, w["ffn.gate.weight"], w["ffn.gate.bias"],
                                              cfg.dspark_num_experts_per_tok, cfg.routed_scaling_factor)
        y = k("ds.moe_experts@1")(x, weights, indices, w["ffn.experts.w13.weight"], w["ffn.experts.w13.packed"],
                                  w["ffn.experts.w2.weight"], w["ffn.experts.w2.packed"], cfg.swiglu_limit)
        shared = k("ds.shared_expert@1")(x, *(w[f"ffn.shared_experts.{m}.{part}"] for m in ("w13", "w2")
                                              for part in ("weight", "scale", "packed")), cfg.swiglu_limit)
        return (y.float() + shared.float()).to(x.dtype)
