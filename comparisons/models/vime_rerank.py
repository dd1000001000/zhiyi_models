"""VimeML (Voltline/vimeml-tiny-zh-v1 on Hugging Face, Voltline/VimeML; the Vime input method on iOS reranks librime +
rime-ice candidates with it): a 20M SentencePiece decoder. Scored as its release's zh13_lm_scores.score_item: BOS +
context + candidate tokenized jointly; the scored region starts at the common token prefix of BOS + context alone and
every candidate sequence (a context piece merged with a candidate's first characters is rescored for every candidate);
the score is the sum of the full-vocabulary log-probabilities over the region, no end token. The model has 128
positions and its scorer never truncates, so the context is cut from its start (whole characters) until BOS + context +
the longest candidate fit. The context is kept as written (its tokenizer keeps whitespace and has a newline piece).
Loads the release's inference bundle (weights.pt, config.json, tokenizer.model) with the model class of its source/, float32 on CUDA.
Also Voltline/vimeml-zh-v2's 20m/ (vimeml-zh-v2-20m, the model the Vime client reranks with since 2026-11-23): the same
architecture, tokenizer and scoring policy; a folder with its 20m/inference/ as inference/ and the release's source/.
  m = VimeML(<vimeml-tiny-zh-v1 or vimeml-zh-v2-20m folder>); m.score_rows([(context, ["候选", ...]), ...])
"""
import os
import sys

import torch

PAD, BOS = 0, 2
POSITIONS = 128


class VimeML:
    def __init__(self, folder, device="cuda"):
        import json

        import sentencepiece as spm
        sys.path.insert(0, os.path.join(folder, "source", "src"))
        from vimeml.training.model_zh13 import GPTZh13Config, TinyGPTZh13
        inf = os.path.join(folder, "inference")
        self.sp = spm.SentencePieceProcessor(model_file=os.path.join(inf, "tokenizer.model"))
        self.m = TinyGPTZh13(GPTZh13Config(**json.load(open(os.path.join(inf, "config.json"))))).eval()
        state = torch.load(os.path.join(inf, "weights.pt"), map_location="cpu", weights_only=True)
        missing = self.m.load_state_dict(state, strict=False).missing_keys
        assert missing == ["lm_head.weight"], missing
        self.m.lm_head.weight = self.m.token_embedding.weight  # tied: stored once in the bundle
        self.m.to(device)
        self.dev = device

    @torch.no_grad()
    def score(self, context, cands):
        context = context or ""
        longest = max(len(self.sp.encode(c)) for c in cands)
        while context and len(self.sp.encode(context)) + longest + 2 > POSITIONS:
            context = context[max(1, len(context) // 8):]
        ctx = [BOS] + self.sp.encode(context)
        seqs = [[BOS] + self.sp.encode(context + c) for c in cands]
        while max(map(len, seqs)) > POSITIONS:  # a merge across the cut made it longer: cut more
            context = context[1:]
            ctx = [BOS] + self.sp.encode(context)
            seqs = [[BOS] + self.sp.encode(context + c) for c in cands]
        n = min(map(len, [ctx] + seqs))
        common = next((i for i in range(n) if any(s[i] != ctx[i] for s in seqs)), n)
        width = max(len(s) - 1 for s in seqs)
        x = torch.full((len(seqs), width), PAD, dtype=torch.long)
        y = x.clone()
        mask = torch.zeros_like(x, dtype=torch.bool)
        for i, s in enumerate(seqs):
            x[i, :len(s) - 1] = torch.tensor(s[:-1])
            y[i, :len(s) - 1] = torch.tensor(s[1:])
            mask[i, common - 1:len(s) - 1] = True
        lp = self.m(x.to(self.dev)).float().log_softmax(-1).gather(-1, y.to(self.dev).unsqueeze(-1)).squeeze(-1).cpu()
        return [float(lp[i][mask[i]].sum()) for i in range(len(seqs))]

    def score_rows(self, items):
        return [self.score(c, cs) for c, cs in items]
