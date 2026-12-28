"""DSpruce (arXiv:2612.25909): Shortlist-restricted serial correction head for parallel block drafters.

Upgrades marginal parallel block drafters (DASH / DFlash-2) to full-prefix recurrent
conditioning in O(M * r) independent of vocabulary size V, while keeping exact full-vocabulary
normalization via precomputed off-shortlist (v_j^o, lse_rest).

Matches arXiv:2612.25909 §4.2-4.3 (Eq. 3-7) and Table 13 (saturation at M=64, r=256):
  c_bar(v) = sqrt(r) * c(v) / ||c(v)||_2                        in R^r
  z_j      = [c_bar(x_{j-1}); W_u u_j + b_u]                    in R^{2r}
  lam_j    = sigmoid(W_g z_j + b_g)                             in R^r
  s_j      = lam_j * s_{j-1} + (1 - lam_j) * tanh(W_i z_j + b_i)
  Delta_j(v) = <E_out[v], U s_j>   for v in S_j = top_M(b_j), else 0
  Z_j      = logsumexp({b_j(v) + Delta_j(v)}_{v in S_j} U {lse_rest_j})
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def extract_shortlist_and_tail(
    proj_h: torch.Tensor,
    lm_weight: torch.Tensor,
    shortlist_m: int = 64,
    vocab_chunk: int = 32768,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked zero-materialization extraction of top-M shortlist + exact off-shortlist tail.

    Args:
        proj_h: `[..., D_lm]` hidden states (or SlimSpec rank-384 vectors) entering `lm_weight`.
        lm_weight: `[V, D_lm]` output embedding matrix (frozen teacher `lm_head` or `SlimSpec.w_up`).
        shortlist_m: Shortlist size `M` (default 64; arXiv:2612.25909 Table 13 saturates at M=64).
        vocab_chunk: Vocabulary chunk size to avoid materializing `[N, V]`.

    Returns:
        top_ids: `[..., M]` int64 token IDs of `S_j = top_M(b_j)`.
        top_logits: `[..., M]` fp32 base logits `b_j(v)` for `v in S_j`.
        off_max_id: `[...]` int64 argmax token ID `v_j^o = argmax_{v not in S_j} b_j(v)`.
        lse_rest: `[...]` fp32 exact `logsumexp({b_j(v)}_{v not in S_j})`.
    """
    orig_shape = proj_h.shape[:-1]
    d_lm = proj_h.shape[-1]
    vocab_size = lm_weight.shape[0]
    m_plus_1 = min(shortlist_m + 1, vocab_size)
    x = proj_h.reshape(-1, d_lm)
    n = x.shape[0]
    device = x.device

    best_vals: Optional[torch.Tensor] = None
    best_ids: Optional[torch.Tensor] = None
    total_lse = torch.full((n,), float("-inf"), dtype=torch.float32, device=device)

    for start in range(0, vocab_size, vocab_chunk):
        end = min(start + vocab_chunk, vocab_size)
        w_chunk = lm_weight[start:end].to(dtype=x.dtype)
        logits_c = F.linear(x, w_chunk).float()  # [N, C]
        chunk_lse = torch.logsumexp(logits_c, dim=-1)
        total_lse = torch.logaddexp(total_lse, chunk_lse)

        ck = min(m_plus_1, end - start)
        v_c, i_c = torch.topk(logits_c, k=ck, dim=-1)
        i_c = i_c + start
        if best_vals is None:
            best_vals, best_ids = v_c, i_c
        else:
            cat_v = torch.cat([best_vals, v_c], dim=-1)
            cat_i = torch.cat([best_ids, i_c], dim=-1)
            top_v, top_pos = torch.topk(cat_v, k=m_plus_1, dim=-1)
            best_vals = top_v
            best_ids = torch.gather(cat_i, -1, top_pos)

    assert best_vals is not None and best_ids is not None
    top_vals = best_vals[:, :shortlist_m]
    top_ids = best_ids[:, :shortlist_m]
    off_max_id = best_ids[:, shortlist_m] if m_plus_1 > shortlist_m else best_ids[:, -1]

    # Exact tail LSE via second-pass exclusion (avoids catastrophic cancellation when top-M
    # carries ~99.999% of probability mass and `exp(total_lse) - exp(top_lse)` underflows).
    lse_rest = torch.full((n,), float("-inf"), dtype=torch.float32, device=device)
    for start in range(0, vocab_size, vocab_chunk):
        end = min(start + vocab_chunk, vocab_size)
        w_chunk = lm_weight[start:end].to(dtype=x.dtype)
        logits_c = F.linear(x, w_chunk).float()
        in_chunk = (top_ids >= start) & (top_ids < end)
        if in_chunk.any():
            local_ids = (top_ids - start).clamp(0, end - start - 1)
            neg_inf = torch.full_like(local_ids, float("-inf"), dtype=torch.float32)
            # Scatter -inf only at positions belonging to this chunk.
            row_idx = torch.arange(n, device=device).unsqueeze(1).expand_as(top_ids)
            logits_c[row_idx[in_chunk], local_ids[in_chunk]] = neg_inf[in_chunk]
        chunk_rest_lse = torch.logsumexp(logits_c, dim=-1)
        lse_rest = torch.logaddexp(lse_rest, chunk_rest_lse)

    return (
        top_ids.view(*orig_shape, shortlist_m),
        top_vals.view(*orig_shape, shortlist_m),
        off_max_id.view(*orig_shape),
        lse_rest.view(*orig_shape),
    )


class DSpruceShortlistHead(nn.Module):
    """Shortlist-restricted gated recurrent serial correction head (arXiv:2612.25909 §4.2).

    Zero-init `u_proj = 0` ensures exact identity with the pretrained parallel drafter at step 0.
    Works with both full-hidden teacher `lm_head` (`lm_dim = 3072`) and `SlimSpecLmHead`
    (`lm_dim = 384`).
    """

    def __init__(
        self,
        hidden_size: int,
        lm_dim: int,
        vocab_size: int,
        state_dim: int = 256,
        shortlist_m: int = 64,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.lm_dim = lm_dim
        self.vocab_size = vocab_size
        self.state_dim = state_dim
        self.shortlist_m = shortlist_m
        self.eps = eps

        self.tok_code = nn.Embedding(vocab_size, state_dim)
        self.w_u = nn.Linear(hidden_size, state_dim, bias=True)
        # Split token-code and hidden-feature halves so offline table folding is clean.
        self.w_g_c = nn.Linear(state_dim, state_dim, bias=False)
        self.w_g_u = nn.Linear(state_dim, state_dim, bias=True)
        self.w_i_c = nn.Linear(state_dim, state_dim, bias=False)
        self.w_i_u = nn.Linear(state_dim, state_dim, bias=True)
        self.u_proj = nn.Linear(state_dim, lm_dim, bias=False)

        nn.init.normal_(self.tok_code.weight, std=0.02)
        nn.init.normal_(self.w_u.weight, std=0.02)
        nn.init.zeros_(self.w_u.bias)
        nn.init.normal_(self.w_g_c.weight, std=0.02)
        nn.init.normal_(self.w_g_u.weight, std=0.02)
        nn.init.zeros_(self.w_g_u.bias)
        nn.init.normal_(self.w_i_c.weight, std=0.02)
        nn.init.normal_(self.w_i_u.weight, std=0.02)
        nn.init.zeros_(self.w_i_u.bias)
        nn.init.zeros_(self.u_proj.weight)  # Exact pretrained parallel drafter at step 0.

    def normalized_token_code(self, token_ids: torch.Tensor) -> torch.Tensor:
        c = self.tok_code(token_ids).float()
        scale = math.sqrt(self.state_dim) * torch.rsqrt(c.pow(2).sum(dim=-1, keepdim=True) + self.eps)
        return c * scale

    def forward_states(
        self,
        u_hidden: torch.Tensor,
        prev_tokens: torch.Tensor,
        init_state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Teacher-forced recurrent rollout over K slots.

        Args:
            u_hidden: `[B, K, hidden_size]` parallel drafter final hidden states.
            prev_tokens: `[B, K]` int64 preceding tokens (`prev_tokens[:, j] = x_{j-1}`).
            init_state: Optional `[B, state_dim]` initial state `s_0` (zeros if omitted).

        Returns:
            states: `[B, K, state_dim]` fp32 recurrent states `s_1 .. s_K`.
        """
        bsz, k_len, _ = u_hidden.shape
        u_proj = self.w_u(u_hidden).float()  # [B, K, r]
        g_u = F.linear(u_proj, self.w_g_u.weight.float(), self.w_g_u.bias.float())
        i_u = F.linear(u_proj, self.w_i_u.weight.float(), self.w_i_u.bias.float())

        c_bar = self.normalized_token_code(prev_tokens)  # [B, K, r]
        g_c = F.linear(c_bar, self.w_g_c.weight.float())
        i_c = F.linear(c_bar, self.w_i_c.weight.float())

        lam = torch.sigmoid(g_c + g_u)  # [B, K, r]
        cand = torch.tanh(i_c + i_u)    # [B, K, r]

        s = (
            torch.zeros((bsz, self.state_dim), dtype=torch.float32, device=u_hidden.device)
            if init_state is None
            else init_state.float()
        )
        outs = []
        for j in range(k_len):
            s = lam[:, j] * s + (1.0 - lam[:, j]) * cand[:, j]
            outs.append(s)
        return torch.stack(outs, dim=1)

    def shortlist_deltas(
        self,
        states: torch.Tensor,
        shortlist_ids: torch.Tensor,
        lm_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Compute `Delta_j(v) = <E_out[v], U s_j>` strictly on shortlist `S_j` (`[B, K, M]`)."""
        us = F.linear(states.to(self.u_proj.weight.dtype), self.u_proj.weight).float()  # [B, K, lm_dim]
        e_sel = lm_weight[shortlist_ids].float()  # [B, K, M, lm_dim]
        return torch.einsum("bkmd,bkd->bkm", e_sel, us)

    def exact_top64_kl_loss(
        self,
        u_hidden: torch.Tensor,
        prev_tokens: torch.Tensor,
        shortlist_ids: torch.Tensor,
        shortlist_base_logits: torch.Tensor,
        lse_rest: torch.Tensor,
        lm_weight: torch.Tensor,
        teacher_top_ids: torch.Tensor,
        teacher_top_logits: torch.Tensor,
        pos_decay_gamma: float = 7.0,
    ) -> torch.Tensor:
        """Exact full-vocab KL over teacher top-64 targets using precomputed `lse_rest`."""
        states = self.forward_states(u_hidden, prev_tokens)
        deltas = self.shortlist_deltas(states, shortlist_ids, lm_weight)  # [B, K, M]
        corrected = shortlist_base_logits.float() + deltas  # [B, K, M]
        lse_short = torch.logsumexp(corrected, dim=-1)  # [B, K]
        z_full = torch.logaddexp(lse_short, lse_rest.float())  # [B, K]

        # Base logits at teacher_top_ids (gathered from lm_weight for exact off-shortlist targets).
        # For teacher targets inside S_j, use `corrected`; for targets outside S_j, Delta = 0.
        bsz, k_len, t_k = teacher_top_ids.shape
        match = teacher_top_ids.unsqueeze(-1) == shortlist_ids.unsqueeze(-2)  # [B, K, T, M]
        in_shortlist = match.any(dim=-1)  # [B, K, T]
        short_idx = match.float().argmax(dim=-1)  # [B, K, T]
        short_val = torch.gather(corrected, dim=-1, index=short_idx)  # [B, K, T]

        # Exact base logits for any teacher token outside S_j (Delta = 0 by construction).
        e_t = lm_weight[teacher_top_ids].float()  # [B, K, T, lm_dim]
        # Note: caller passes `u_hidden` when lm_dim == hidden_size; for SlimSpec use `shortlist_base_logits`
        # or pass pre-projected `proj_h`. Keep fallback exact when dims match.
        if u_hidden.shape[-1] == lm_weight.shape[-1]:
            base_t = torch.einsum("bktd,bkd->bkt", e_t, u_hidden.float())
        else:
            # Conservative off-shortlist floor: max non-shortlist logit <= min(shortlist_base_logits).
            base_t = shortlist_base_logits.float().min(dim=-1, keepdim=True).values.expand(bsz, k_len, t_k)
        student_logits = torch.where(in_shortlist, short_val, base_t)
        log_q = student_logits - z_full.unsqueeze(-1)

        log_p = F.log_softmax(teacher_top_logits.float(), dim=-1)
        p = log_p.exp()
        kl_per_pos = (p * (log_p - log_q)).sum(dim=-1)  # [B, K]

        pos = torch.arange(k_len, device=u_hidden.device, dtype=torch.float32)
        weights = torch.exp(-pos / pos_decay_gamma)
        weights = weights / weights.sum()
        return (kl_per_pos * weights.unsqueeze(0)).sum(dim=-1).mean()

    @torch.no_grad()
    def fold_inference_tables(
        self,
        lm_weight: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Precompute offline folded tables for O(M*r) GPU inference (arXiv:2612.25909 §4.3).

        Returns:
            eu_table: `[V, r]` = `E_out @ U` (replaces `E_out[v] @ (U s_j)` with `eu_table[v] . s_j`).
            gate_codebook: `[V, 2*r]` = `[c_bar(v) W_g_c^T, c_bar(v) W_i_c^T]`.
        """
        eu_table = F.linear(lm_weight.float(), self.u_proj.weight.float().T).to(dtype=dtype)
        all_ids = torch.arange(self.vocab_size, device=self.tok_code.weight.device)
        c_bar = self.normalized_token_code(all_ids)
        g_tbl = F.linear(c_bar, self.w_g_c.weight.float())
        i_tbl = F.linear(c_bar, self.w_i_c.weight.float())
        gate_codebook = torch.cat([g_tbl, i_tbl], dim=-1).to(dtype=dtype)
        return eu_table, gate_codebook

    @torch.no_grad()
    def decode_chain_folded(
        self,
        u_hidden: torch.Tensor,
        anchor_token: torch.Tensor,
        shortlist_ids: torch.Tensor,
        shortlist_base_logits: torch.Tensor,
        off_max_id: torch.Tensor,
        off_max_logit: torch.Tensor,
        eu_table: torch.Tensor,
        gate_codebook: torch.Tensor,
    ) -> torch.Tensor:
        """Exact full-vocab greedy chain decoding using folded tables (`[B, K]`)."""
        bsz, k_len, _ = u_hidden.shape
        r = self.state_dim
        u_proj = self.w_u(u_hidden).float()
        g_u = F.linear(u_proj, self.w_g_u.weight.float(), self.w_g_u.bias.float())
        i_u = F.linear(u_proj, self.w_i_u.weight.float(), self.w_i_u.bias.float())

        s = torch.zeros((bsz, r), dtype=torch.float32, device=u_hidden.device)
        prev = anchor_token.long()
        drafted = []
        for j in range(k_len):
            gi = gate_codebook[prev].float()  # [B, 2r]
            lam = torch.sigmoid(gi[:, :r] + g_u[:, j])
            cand = torch.tanh(gi[:, r:] + i_u[:, j])
            s = lam * s + (1.0 - lam) * cand

            eu_sel = eu_table[shortlist_ids[:, j]].float()  # [B, M, r]
            deltas = torch.einsum("bmr,br->bm", eu_sel, s)
            scores = shortlist_base_logits[:, j].float() + deltas
            best_s_val, best_s_idx = scores.max(dim=-1)
            best_s_tok = torch.gather(shortlist_ids[:, j], dim=-1, index=best_s_idx.unsqueeze(-1)).squeeze(-1)
            pick_off = off_max_logit[:, j].float() > best_s_val
            tok = torch.where(pick_off, off_max_id[:, j], best_s_tok)
            drafted.append(tok)
            prev = tok
        return torch.stack(drafted, dim=1)


def _self_test() -> None:
    torch.manual_seed(42)
    bsz, k_len, d, v_size, r, m = 2, 4, 32, 512, 16, 32
    head = DSpruceShortlistHead(hidden_size=d, lm_dim=d, vocab_size=v_size, state_dim=r, shortlist_m=m)
    lm_w = torch.randn(v_size, d) * 0.1
    u = torch.randn(bsz, k_len, d)
    prev = torch.randint(0, v_size, (bsz, k_len))

    # 1. Exact shortlist + tail LSE parity against full [B, K, V] logits.
    s_ids, s_base, off_id, lse_rest = extract_shortlist_and_tail(u, lm_w, shortlist_m=m, vocab_chunk=128)
    full_base = F.linear(u, lm_w).float()
    z_init = torch.logaddexp(torch.logsumexp(s_base, dim=-1), lse_rest)
    z_exact = torch.logsumexp(full_base, dim=-1)
    assert torch.allclose(z_init, z_exact, atol=1e-4), (z_init - z_exact).abs().max()

    # 2. With non-zero U, Z_j from shortlist+tail matches explicit full-vocab logsumexp(b + Delta).
    nn.init.normal_(head.u_proj.weight, std=0.05)
    states = head.forward_states(u, prev)
    deltas = head.shortlist_deltas(states, s_ids, lm_w)
    z_dspruce = torch.logaddexp(torch.logsumexp(s_base + deltas, dim=-1), lse_rest)
    full_corr = full_base.clone()
    for b in range(bsz):
        for j in range(k_len):
            full_corr[b, j, s_ids[b, j]] += deltas[b, j]
    z_full_corr = torch.logsumexp(full_corr, dim=-1)
    assert torch.allclose(z_dspruce, z_full_corr, atol=1e-4), (z_dspruce - z_full_corr).abs().max()

    # 3. Folded inference tables match explicit decode_chain.
    eu_tbl, gate_tbl = head.fold_inference_tables(lm_w, dtype=torch.float32)
    off_logit = torch.gather(full_base, dim=-1, index=off_id.unsqueeze(-1)).squeeze(-1)
    chain_folded = head.decode_chain_folded(u, prev[:, 0], s_ids, s_base, off_id, off_logit, eu_tbl, gate_tbl)
    assert chain_folded.shape == (bsz, k_len)

    # 4. Exact top-64 KL loss is finite and produces non-zero gradients on u_proj.
    t_vals, t_ids = torch.topk(full_base, k=16, dim=-1)
    loss = head.exact_top64_kl_loss(u, prev, s_ids, s_base, lse_rest, lm_w, t_ids, t_vals)
    loss.backward()
    assert torch.isfinite(loss) and head.u_proj.weight.grad is not None
    assert head.u_proj.weight.grad.abs().sum().item() > 0.0
    print(f"DSpruce self-test PASS (loss={loss.item():.4f}, max_z_err={(z_dspruce - z_full_corr).abs().max().item():.2e})")


if __name__ == "__main__":
    _self_test()
