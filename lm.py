"""The receiver's language model: contexts with a KV cache, and exact
log-probabilities for candidate words, pruned with a bound.

A candidate's log-prob is at most the log-prob of its first token, which
the context's last forward pass gives for every candidate at once. Only
candidates whose bound can still matter (above the true word, or above the
current k-th best) get their remaining tokens scored. Those are scored in a
single forward pass with a tree-shaped attention mask: all candidates' tokens
go end to end after the cached context, each seeing only the context and its
own earlier tokens, and the cache is cropped back afterwards.

  Ctx    one context (the teacher-forced pass).
  Batch  the beams of the beam search in one batched cache, padded where
         their pieces differ in length (a per-row mask hides the padding).
"""
import heapq

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class LM:
    def __init__(self, name, device="cuda", ctx_keep=512, ctx_max=1024,
                 dtype=torch.float16, budget=None):
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name)
        if device == "cpu":
            dtype = torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
        cfg = self.model.config
        maxpos = getattr(cfg, "max_position_embeddings", None) or 1024
        self.ctx_max = min(ctx_max, maxpos - 8)
        self.ctx_keep = min(ctx_keep, self.ctx_max // 2)
        self.bos = (self.tok.bos_token_id if self.tok.bos_token_id is not None
                    else self.tok.eos_token_id)
        self.device = device
        self.params = sum(p.numel() for p in self.model.parameters())
        kvh = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
        hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.kv_bytes = cfg.num_hidden_layers * 2 * kvh * hd * 2   # per token
        self.vocab = self.model.get_output_embeddings().weight.shape[0]
        # Memory for one batch of candidate rows: the GPU may be shared, so
        # take at most 40% of what is free after loading, up to 1.2 GB.
        free = torch.cuda.mem_get_info()[0] if device == "cuda" else 4e9
        self.budget = budget or min(1.2e9, 0.4 * free)
        self._enc = {}

    def enc(self, s):
        ids = self._enc.get(s)
        if ids is None:
            ids = self._enc[s] = self.tok.encode(s, add_special_tokens=False)
        return ids

    def enc_many(self, strs):
        return self.tok(strs, add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def tails(self, ctx, seqs, upto=None):
        """For id lists of 2+ tokens: total log-prob of tokens 2..L given the
        context and token 1. upto: use only the first `upto` cached tokens.

        All candidates go in one batch-1 forward pass: their tokens are laid
        end to end after the cache, and a tree-shaped attention mask lets each
        token see the context and the earlier tokens of its own candidate
        only. The cache is used in place and cropped back afterwards."""
        clen, full = (upto or ctx.clen), ctx.clen
        dev, dt = self.device, self.model.dtype
        lo = torch.finfo(dt).min
        maxq = max(32, int(self.budget // (self.vocab * 8)))
        out, j0 = [0.0] * len(seqs), 0
        while j0 < len(seqs):
            sel, q = [], 0
            while j0 < len(seqs) and (not sel or q + len(seqs[j0]) - 1 <= maxq):
                sel.append(j0)
                q += len(seqs[j0]) - 1
                j0 += 1
            inp, tgt, pos, own = [], [], [], []
            for s, j in enumerate(sel):
                x = seqs[j]
                inp += x[:-1]
                tgt += x[1:]
                pos += range(clen, clen + len(x) - 1)
                own += [s] * (len(x) - 1)
            Q = len(inp)
            own_t = torch.tensor(own, device=dev)
            pos_t = torch.tensor(pos, device=dev)
            mask = torch.full((Q, full + Q), lo, dtype=dt, device=dev)
            mask[:, :clen] = 0
            tree = (own_t[:, None] == own_t[None, :]) & (pos_t[None, :] <= pos_t[:, None])
            mask[:, full:] = torch.where(tree, 0.0, lo).to(dt)
            logits = self.model(input_ids=torch.tensor([inp], device=dev),
                                position_ids=pos_t.unsqueeze(0),
                                attention_mask=mask[None, None],
                                cache=ctx.cache, use_cache=True).logits[0].float()
            ctx.cache.crop(-Q)
            t = torch.tensor(tgt, device=dev)
            lp = logits.gather(1, t.unsqueeze(1)).squeeze(1) - torch.logsumexp(logits, -1)
            sums = torch.zeros(len(sel), device=dev).index_add_(0, own_t, lp).tolist()
            for s, j in enumerate(sel):
                out[j] = sums[s]
            del logits, lp, mask
        return out

    def beaters(self, ctx, lp0, first, seqs, s_true, upto=None):
        """Indices of candidates whose exact log-prob beats s_true.
        lp0: next-token log-probs of the context; first: LongTensor of each
        candidate's first token; seqs: their full id lists."""
        if len(seqs) == 0:
            return []
        ub = lp0[first]
        above = torch.nonzero(ub > s_true).flatten().tolist()
        res = [j for j in above if len(seqs[j]) == 1]
        multi = [j for j in above if len(seqs[j]) > 1]
        if multi:
            ubm = ub[multi].tolist()
            t = self.tails(ctx, [seqs[j] for j in multi], upto=upto)
            res += [j for j, u, v in zip(multi, ubm, t) if u + v > s_true]
        return res

def _additive(mask, dtype):
    """Bool mask [R, q, k] (True = may attend) -> additive [R, 1, q, k]."""
    lo = torch.finfo(dtype).min
    return torch.where(mask, 0.0, lo).to(dtype).unsqueeze(1)


class Batch:
    """Several contexts (the beams) in one batched KV cache. Where rows'
    pieces differ in length a row holds padding; a per-row key mask hides
    it, and position ids count each row's real tokens only. One forward
    pass then extends, or scores candidates for, every beam at once."""

    def __init__(self, lm, lead):
        self.lm = lm
        self.ids = [list(lead)]
        self._rebuild()

    @torch.no_grad()
    def _rebuild(self):
        lm, dev = self.lm, self.lm.device
        wins = [[lm.bos] + ids[-lm.ctx_keep:] for ids in self.ids]
        R, W = len(wins), max(map(len, wins))
        lens = torch.tensor([len(w) for w in wins], device=dev)
        ar = torch.arange(W, device=dev)
        valid = ar[None, :] < lens[:, None]
        mask = valid[:, None, :] & (ar[None, None, :] <= ar[None, :, None])
        out = lm.model(input_ids=torch.tensor([w + [lm.bos] * (W - len(w)) for w in wins], device=dev),
                       position_ids=ar.expand(R, -1), attention_mask=_additive(mask, lm.model.dtype),
                       use_cache=True)
        self.cache, self.valid, self.npos = out.cache, valid, lens.clone()
        self.lp = torch.log_softmax(out.logits[torch.arange(R, device=dev), lens - 1].float(), -1)

    def select(self, rows):
        """Keep these rows, in this order (a row may repeat)."""
        idx = torch.tensor(rows, device=self.lm.device)
        self.cache.reorder_cache(idx)
        self.valid, self.npos, self.lp = self.valid[idx], self.npos[idx], self.lp[idx]
        self.ids = [list(self.ids[r]) for r in rows]

    @torch.no_grad()
    def extend(self, pieces):
        """Append pieces[r] to row r; return each row's total log-prob."""
        lm, dev = self.lm, self.lm.device
        R, L = len(pieces), max(map(len, pieces))
        if self.valid.shape[1] + L > lm.ctx_max:
            self._rebuild()
        P = self.valid.shape[1]
        lens = torch.tensor([len(p) for p in pieces], device=dev)
        inp = torch.tensor([p + [lm.bos] * (L - len(p)) for p in pieces], device=dev)
        ar = torch.arange(L, device=dev)
        newv = ar[None, :] < lens[:, None]
        mask = torch.cat([self.valid[:, None, :].expand(R, L, P),
                          newv[:, None, :] & (ar[None, None, :] <= ar[None, :, None])], 2)
        out = lm.model(input_ids=inp, position_ids=self.npos[:, None] + ar[None, :],
                       attention_mask=_additive(mask, lm.model.dtype), cache=self.cache, use_cache=True)
        lps = torch.log_softmax(out.logits.float(), -1)
        rows = torch.arange(R, device=dev)
        tot = self.lp[rows, inp[:, 0]]
        if L > 1:
            rest = lps[:, :-1].gather(2, inp[:, 1:, None]).squeeze(2)
            tot = tot + (rest * (ar[None, 1:] < lens[:, None])).sum(1)
        self.lp = lps[rows, lens - 1]
        self.cache, self.valid, self.npos = out.cache, torch.cat([self.valid, newv], 1), self.npos + lens
        for r, p in enumerate(pieces):
            self.ids[r] += p
            if len(self.ids[r]) > 2 * lm.ctx_max:
                self.ids[r] = self.ids[r][-lm.ctx_max:]
        return tot.tolist()

    @torch.no_grad()
    def tails(self, req):
        """req: [(row, ids)] with 2+ ids each. Total log-prob of ids[1:]
        given that row's context and ids[0]: one tree-masked pass for all."""
        lm, dev = self.lm, self.lm.device
        R, P = len(self.ids), self.valid.shape[1]
        maxq = max(16, int(lm.budget // (lm.vocab * 8 * R)))
        out, pending = [0.0] * len(req), list(range(len(req)))
        while pending:
            rowq, chunk, rest = [0] * R, [], []
            for x in pending:
                r, need = req[x][0], len(req[x][1]) - 1
                if rowq[r] == 0 or rowq[r] + need <= maxq:
                    chunk.append(x)
                    rowq[r] += need
                else:
                    rest.append(x)
            pending, Q = rest, max(rowq)
            inp = [[lm.bos] * Q for _ in range(R)]
            tgt = [[lm.bos] * Q for _ in range(R)]
            own = [[-1] * Q for _ in range(R)]
            pos = [[0] * Q for _ in range(R)]
            cur = [0] * R
            npos = self.npos.tolist()
            for j, x in enumerate(chunk):
                r, s = req[x]
                for t in range(len(s) - 1):
                    c = cur[r] + t
                    inp[r][c], tgt[r][c], own[r][c], pos[r][c] = s[t], s[t + 1], j, npos[r] + t
                cur[r] += len(s) - 1
            own_t = torch.tensor(own, device=dev)
            pos_t = torch.tensor(pos, device=dev)
            tree = ((own_t[:, :, None] == own_t[:, None, :]) & (own_t[:, None, :] >= 0)
                    & (pos_t[:, None, :] <= pos_t[:, :, None]))
            mask = torch.cat([self.valid[:, None, :].expand(R, Q, P), tree], 2)
            logits = lm.model(input_ids=torch.tensor(inp, device=dev), position_ids=pos_t,
                              attention_mask=_additive(mask, lm.model.dtype),
                              cache=self.cache, use_cache=True).logits.float()
            self.cache.crop(-Q)
            t = torch.tensor(tgt, device=dev)
            lp = logits.gather(2, t[..., None]).squeeze(-1) - torch.logsumexp(logits, -1)
            real = own_t >= 0
            sums = torch.zeros(len(chunk), device=dev).index_add_(0, own_t[real], lp[real]).tolist()
            for j, x in enumerate(chunk):
                out[x] = sums[j]
            del logits, lp, mask
        return out

    def topk(self, base, first, seqs, k):
        """The k best (row score + candidate log-prob) over all rows:
        [(score, row, index)], best first. Exact, pruned by first-token
        bounds; one forward pass per round of exact scoring."""
        ub = self.lp[:, first].tolist()
        order = sorted(((base[r] + u, r, j) for r, row in enumerate(ub) for j, u in enumerate(row)),
                       reverse=True)
        heap, i = [], 0
        while True:
            kth = heap[0][0] if len(heap) >= k else -float("inf")
            batch = []
            while i < len(order) and order[i][0] > kth and len(batch) < 128:
                bound, r, j = order[i]
                i += 1
                if len(seqs[j]) == 1:
                    heapq.heappush(heap, (bound, -r, -j))
                    if len(heap) > k:
                        heapq.heappop(heap)
                    kth = heap[0][0] if len(heap) >= k else kth
                else:
                    batch.append((r, j))
            if not batch:
                break
            for (r, j), v in zip(batch, self.tails([(r, seqs[j]) for r, j in batch])):
                heapq.heappush(heap, (base[r] + ub[r][j] + v, -r, -j))
                if len(heap) > k:
                    heapq.heappop(heap)
        return sorted(((s, -mr, -mj) for s, mr, mj in heap), reverse=True)


class Ctx:
    """The text so far as model tokens, with its KV cache. When the cache
    would pass ctx_max tokens it restarts from the last ctx_keep."""

    def __init__(self, lm):
        self.lm, self.ids = lm, []
        self._rebuild()

    @torch.no_grad()
    def _rebuild(self):
        win = [self.lm.bos] + self.ids[-self.lm.ctx_keep:]
        out = self.lm.model(input_ids=torch.tensor([win], device=self.lm.device), use_cache=True)
        self.cache, self.clen = out.cache, len(win)
        self.lp = torch.log_softmax(out.logits[0, -1].float(), -1)

    def make_room(self, n):
        if self.clen + n > self.lm.ctx_max:
            self._rebuild()

    @torch.no_grad()
    def extend(self, ids):
        """Append ids; return each one's log-prob."""
        if not ids:
            return []
        self.make_room(len(ids))
        out = self.lm.model(input_ids=torch.tensor([ids], device=self.lm.device),
                            cache=self.cache, use_cache=True)
        lps = torch.log_softmax(out.logits[0].float(), -1)
        first = self.lp[ids[0]].unsqueeze(0)
        if len(ids) > 1:
            rest = lps[torch.arange(len(ids) - 1, device=lps.device),
                       torch.tensor(ids[1:], device=lps.device)]
            first = torch.cat([first, rest])
        self.lp = lps[-1]
        self.cache = out.cache
        self.clen += len(ids)
        self.ids += ids
        if len(self.ids) > 4 * self.lm.ctx_max:
            self.ids = self.ids[-self.lm.ctx_max:]
        return first.tolist()
