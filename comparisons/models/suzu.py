"""Suzu (IzumiThe3rd on Hugging Face; input method 1zumiii/suzu-ime): character-level GPT-2 rerankers in GGUF Q8_0 with
their own vocabulary file (one character per line, line number = id: 0 pad, 1 unknown, 2 sentence start).
Scored as suzu-ime's core does (core/model/vocab.cpp, core/runtime/engine.cpp, core/model/suzu_model.cpp and
rime/lua/ai_rerank_filter.lua): the context with all whitespace removed, its last 30 characters after the sentence
start; with fewer than 2 characters the filter does not rerank (scores null: the engine order stays). A candidate's
score is the sum of ln P of its characters, at most its first min(12, n_ctx - context length) characters; a candidate
with a character outside the vocabulary gets -1e12 (as kOovScore). Model alone: no word-frequency prior, no top gate.
The Q8_0 weights are dequantized (gguf) into a plain PyTorch GPT-2 (pre-LN, GELU, tied output) run in float32 on CUDA.
  m = Suzu("suzu-uer6-pg200.q8_0.gguf"); m.score(context, ["候选", ...])
"""
import math
import re

import numpy as np
import torch
import torch.nn.functional as F

CONTEXT_CHARS, CANDIDATE_MAX_CHARS = 30, 12
PAD, UNK, BOS = 0, 1, 2
OOV_SCORE = -1e12


class Suzu:
    def __init__(self, gguf_path, vocab_path=None, device="cuda", threads=None):
        from gguf import GGUFReader
        from gguf.quants import dequantize
        r = GGUFReader(gguf_path)
        f = lambda k: r.fields[k].parts[r.fields[k].data[0]].tolist()[0]  # noqa: E731
        self.n_ctx, d, self.layers = f("gpt2.context_length"), f("gpt2.embedding_length"), f("gpt2.block_count")
        self.heads, self.eps = f("gpt2.attention.head_count"), f("gpt2.attention.layer_norm_epsilon")
        w = {}
        for t in r.tensors:
            a = dequantize(t.data, t.tensor_type).reshape([int(x) for x in reversed(t.shape.tolist())])
            w[t.name] = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)
        self.w, self.d, self.dev = w, d, device
        self.vocab = {}
        for i, line in enumerate(open(vocab_path or gguf_path + ".vocab.txt", encoding="utf-8", newline="")
                                 .read().split("\n")):
            line = line.rstrip("\r")
            self.vocab.setdefault(line, i)
        if threads:
            torch.set_num_threads(threads)

    def encode(self, text):
        return [self.vocab.get(c, UNK) for c in text]

    def forward(self, ids):
        """ids [B, T] -> log-probabilities [B, T, V]."""
        w, B, T = self.w, ids.shape[0], ids.shape[1]
        x = w["token_embd.weight"][ids] + w["position_embd.weight"][:T]
        mask = torch.ones(T, T, dtype=torch.bool, device=self.dev).tril()
        hd = self.d // self.heads
        for i in range(self.layers):
            p = f"blk.{i}."
            h = F.layer_norm(x, (self.d,), w[p + "attn_norm.weight"], w[p + "attn_norm.bias"], self.eps)
            q, k, v = (h @ w[p + "attn_qkv.weight"].T + w[p + "attn_qkv.bias"]).split(self.d, -1)
            q, k, v = (t.view(B, T, self.heads, hd).transpose(1, 2) for t in (q, k, v))
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            x = x + a.transpose(1, 2).reshape(B, T, self.d) @ w[p + "attn_output.weight"].T + w[p + "attn_output.bias"]
            h = F.layer_norm(x, (self.d,), w[p + "ffn_norm.weight"], w[p + "ffn_norm.bias"], self.eps)
            h = F.gelu(h @ w[p + "ffn_up.weight"].T + w[p + "ffn_up.bias"], approximate="tanh")
            x = x + h @ w[p + "ffn_down.weight"].T + w[p + "ffn_down.bias"]
        x = F.layer_norm(x, (self.d,), w["output_norm.weight"], w["output_norm.bias"], self.eps)
        out = w["output.weight"] if "output.weight" in w else w["token_embd.weight"]
        return torch.log_softmax(x @ out.T, -1)

    @torch.no_grad()
    def score(self, context, cands):
        ctx = self.encode(re.sub(r"\s+", "", context or ""))
        if len(ctx) < 2:
            return [None] * len(cands)
        ctx = [BOS] + ctx[-CONTEXT_CHARS:]
        n = min(CANDIDATE_MAX_CHARS, self.n_ctx - len(ctx))
        toks = [self.encode(c)[:n] or [PAD] for c in cands]
        oov = [UNK in self.encode(c) for c in cands]
        L = max(len(t) for t in toks)
        x = torch.tensor([ctx + t + [PAD] * (L - len(t)) for t in toks], device=self.dev)
        lp = self.forward(x[:, :-1] if L > 0 else x)
        y = torch.tensor([t + [PAD] * (L - len(t)) for t in toks], device=self.dev)
        keep = torch.tensor([[j < len(t) for j in range(L)] for t in toks], device=self.dev)
        g = lp[:, len(ctx) - 1:len(ctx) - 1 + L].gather(-1, y[..., None])[..., 0].masked_fill(~keep, 0).sum(-1).tolist()
        return [OOV_SCORE if oov[i] or not math.isfinite(s) else s for i, s in enumerate(g)]
