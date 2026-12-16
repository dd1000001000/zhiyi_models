"""Nova 星语 (nova-ime/nova-windows, nova-macos; model nova-ime/nova-model v1): Rime + a GPT-2 (uer/gpt2-chinese-
cluecorpussmall, 12 layers, 768 wide, BERT character vocabulary, trained further on ~2.2B characters with a homophone
loss) in GGUF Q8_0. Scored as its librime filter nova-lm/nova_lm.cc does (prepare, token, score): the committed text
with spaces, tabs, newlines and U+3000 removed, its last 30 characters (nova_lm/context) after [CLS]; one token per
character (A-Z lowercased, the vocabulary's single-character tokens, else [UNK]); a candidate's score is the sum of the
full-vocabulary ln P of its characters, and a Chinese character scored as [UNK] counts at most -20 nats (kUnseen)
unless it is inside a word of two or more characters (the candidate here). Model alone: not its decoder's sentences,
beam, shares or repick, and not reading_weight * ln P(code | character) or the rare-reading cap, which need the
decoder's codes. The Q8_0 weights are dequantized into the plain PyTorch GPT-2 of suzu.py, float32 on CUDA.
  m = Nova("gpt2.gguf"); m.score_rows([(context, ["候选", ...]), ...])
"""
import numpy as np
import torch

from suzu import Suzu

CONTEXT_CHARS = 30
UNSEEN = -20.0


def is_han(c):
    o = ord(c)
    return 0x3400 <= o <= 0x9fff or 0xf900 <= o <= 0xfaff or 0x20000 <= o <= 0x3ffff


class Nova(Suzu):
    def __init__(self, gguf_path, device="cuda"):
        from gguf import GGUFReader
        from gguf.quants import dequantize
        r = GGUFReader(gguf_path)
        f = lambda k: r.fields[k].parts[r.fields[k].data[0]].tolist()[0]  # noqa: E731
        self.n_ctx, d, self.layers = f("gpt2.context_length"), f("gpt2.embedding_length"), f("gpt2.block_count")
        self.heads, self.eps = f("gpt2.attention.head_count"), f("gpt2.attention.layer_norm_epsilon")
        w = {}
        for t in r.tensors:
            if t.name.startswith(("ent.", "seg.")):  # name / segmentation heads, not used for scores
                continue
            a = dequantize(t.data, t.tensor_type).reshape([int(x) for x in reversed(t.shape.tolist())])
            w[t.name] = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)
        self.w, self.d, self.dev = w, d, device
        field = r.fields["tokenizer.ggml.tokens"]
        toks = [bytes(field.parts[i]).decode("utf-8") for i in field.data]
        self.vocab = {}
        for i, t in enumerate(toks):
            if t == "[CLS]":
                self.cls = i
            elif t == "[UNK]":
                self.unk = i
            elif len(t) == 1:
                self.vocab.setdefault(t, i)

    def token(self, c):
        if "A" <= c <= "Z":
            c = c.lower()
        return self.vocab.get(c, self.unk)

    @torch.no_grad()
    def score(self, context, cands):
        hist = [c for c in (context or "") if c not in " \t\n　"]
        ctx = [self.cls] + [self.token(c) for c in hist[-CONTEXT_CHARS:]]
        toks = [[self.token(c) for c in cand] for cand in cands]
        L = max(len(t) for t in toks)
        x = torch.tensor([ctx + t + [0] * (L - len(t)) for t in toks], device=self.dev)
        lp = self.forward(x[:, :-1])[:, len(ctx) - 1:].gather(
            -1, torch.tensor([t + [0] * (L - len(t)) for t in toks], device=self.dev)[..., None])[..., 0].tolist()
        out = []
        for cand, t, row in zip(cands, toks, lp):
            cap = len(cand) < 2  # inside a word of two or more, the dictionary vouches for the character
            out.append(sum(min(v, UNSEEN) if cap and tok == self.unk and is_han(c) else v
                           for c, tok, v in zip(cand, t, row)))
        return out

    def score_rows(self, items):
        return [self.score(c, cs) for c, cs in items]
