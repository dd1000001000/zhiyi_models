"""拾新输入法 (Shixin Input, shixin-labs/shixin-input) 智能排序: the untuned baidu/ERNIE-4.5-0.3B-Base-PT, which it
downloads as an 8-bit GGUF (shixin-labs/ERNIE-4.5-0.3B-Base-GGUF; tokenizer: no space prefix, no BOS, the same pieces
as the Hugging Face tokenizer). Scored as its internal/ai/scorer.go: the context tokenized alone (no special tokens),
its last 64 tokens (ContextTokens; the start token when nothing was written); each candidate tokenized alone; score =
sum of the log-probabilities of the candidate's tokens after the context. Model alone: every candidate scored in full
(the IME scores rime's top 5 and the 6 best first-token bounds in full) and no dictionary prior or ordering policy
(rerank.Order with beta and margin). The bf16 weights run in float32 on CUDA.
  m = ErnieRank(<ERNIE-4.5-0.3B-Base-PT folder>); m.score_rows([(context, ["候选", ...]), ...])
"""
import torch

CONTEXT_TOKENS = 64


class ErnieRank:
    def __init__(self, path, device="cuda", dtype=torch.float32):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)
        self.m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
        self.bos = self.tok.bos_token_id
        self.pad = self.tok.pad_token_id or 0
        self.dev = device

    def ids(self, text):
        return self.tok(text, add_special_tokens=False).input_ids

    @torch.no_grad()
    def score(self, context, cands):
        """The context decoded once (as the IME's prefilled app context), the candidates after its cache."""
        ctx = (self.ids(context or "") or [self.bos])[-CONTEXT_TOKENS:]
        toks = [self.ids(c) for c in cands]
        o = self.m(input_ids=torch.tensor([ctx], device=self.dev), use_cache=True)
        first = torch.log_softmax(o.logits[0, -1].float(), -1)[[t[0] if t else 0 for t in toks]].tolist()
        out = [first[i] if t else None for i, t in enumerate(toks)]
        more = [i for i, t in enumerate(toks) if len(t) > 1]
        if more:
            W = max(len(toks[i]) - 1 for i in more)
            x = torch.full((len(more), W), self.pad, dtype=torch.long)
            att = torch.zeros((len(more), len(ctx) + W), dtype=torch.long)
            att[:, :len(ctx)] = 1
            for r, i in enumerate(more):
                x[r, :len(toks[i]) - 1] = torch.tensor(toks[i][:-1])
                att[r, len(ctx):len(ctx) + len(toks[i]) - 1] = 1
            cache = o.past_key_values
            cache.batch_repeat_interleave(len(more))
            pos = torch.arange(len(ctx), len(ctx) + W)[None].expand(len(more), -1)
            lp = torch.log_softmax(self.m(input_ids=x.to(self.dev), attention_mask=att.to(self.dev), past_key_values=cache,
                                          position_ids=pos.to(self.dev)).logits.float(), -1)
            y = torch.zeros((len(more), W), dtype=torch.long)
            for r, i in enumerate(more):
                y[r, :len(toks[i]) - 1] = torch.tensor(toks[i][1:])
            g = lp.gather(-1, y.to(self.dev)[..., None])[..., 0].masked_fill(att[:, len(ctx):].to(self.dev) == 0, 0)
            for r, s in zip(more, g.sum(-1).tolist()):
                out[r] += s
        return out

    @torch.no_grad()
    def score_plain(self, context, cands):
        """The same scores without the cache: every candidate decoded with the whole context (check)."""
        ctx = self.ids(context or "") or [self.bos]
        ctx = ctx[-CONTEXT_TOKENS:]
        toks = [self.ids(c) for c in cands]
        T = len(ctx) + max(len(t) for t in toks) - 1
        x = torch.full((len(toks), T), self.pad, dtype=torch.long)
        att = torch.zeros_like(x)
        for i, t in enumerate(toks):
            s = ctx + t[:-1]
            x[i, :len(s)] = torch.tensor(s)
            att[i, :len(s)] = 1
        lp = torch.log_softmax(self.m(input_ids=x.to(self.dev), attention_mask=att.to(self.dev)).logits.float(), -1)
        out = []
        for i, t in enumerate(toks):
            out.append(sum(lp[i, len(ctx) - 1 + j, tok].item() for j, tok in enumerate(t)) if t else None)
        return out

    @torch.no_grad()
    def score_rows(self, items, bs=256):
        """score() for many rows: every (context + candidate) sequence of many rows in length-sorted batches; the
        same scores (causal attention, right padding)."""
        seqs = []  # (row, candidate, ids, context length, candidate tokens)
        for n, (context, cands) in enumerate(items):
            ctx = (self.ids(context or "") or [self.bos])[-CONTEXT_TOKENS:]
            for j, c in enumerate(cands):
                t = self.ids(c)
                if t:
                    seqs.append((n, j, ctx + t[:-1], len(ctx), t))
        out = [[None] * len(cs) for _, cs in items]
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][2]))
        for s in range(0, len(order), bs):
            chunk = [seqs[i] for i in order[s:s + bs]]
            T = max(len(x[2]) for x in chunk)
            x = torch.tensor([q[2] + [self.pad] * (T - len(q[2])) for q in chunk], device=self.dev)
            att = torch.tensor([[1] * len(q[2]) + [0] * (T - len(q[2])) for q in chunk], device=self.dev)
            y = torch.zeros_like(x)
            keep = torch.zeros_like(x, dtype=torch.bool)
            for b, q in enumerate(chunk):
                y[b, q[3] - 1:q[3] - 1 + len(q[4])] = torch.tensor(q[4])
                keep[b, q[3] - 1:q[3] - 1 + len(q[4])] = True
            hid = self.m.model(input_ids=x, attention_mask=att).last_hidden_state[keep]  # only the scored positions
            lp = torch.log_softmax(self.m.lm_head(hid).float(), -1).gather(-1, y[keep][:, None])[:, 0]
            per = torch.zeros(len(chunk), device=self.dev).index_add_(
                0, keep.nonzero()[:, 0], lp).tolist()
            for q, v in zip(chunk, per):
                out[q[0]][q[1]] = v
        return out
