"""laya-pinyin-2.1 (stevelikesrhino on Hugging Face; macOS input method stevelikesrhino/laya-pinyin-ime): Laya's
ModernBERT encoder (convaiinnovations/laya, multilingual/, 22 layers) with a decision head fine-tuned to choose among a
call's candidate words. A PyTorch port of the release's inference/laya_mlx.py, float32 on CUDA: the question
"上文：" + the context's last 32 characters (（无） when empty), the instruction and every option (<mask> + " " + word,
at most 48 tokens each, cut further when the head part would pass 256 tokens) in one sequence; the scorer's logits
at the option markers, softmaxed over the call's options (temperature 1). Its engine (backend/server.py) asks with the
dictionary's first 32 exact words (90 abbreviations) and adds alpha * ln(prior); here the model alone: one call per row
with the row's whole candidates, score = ln of the option's probability.
  m = LayaPinyin(<convaiinnovations/laya folder>, <laya-pinyin-2.1 folder>); m.score_rows([(context, ["候选", ...])])
"""
import json
import math
import os

import torch
import torch.nn.functional as F

INSTRUCTIONS = "拼音输入法：根据上文，哪个候选词最可能是用户想输入的下一个词？"


class LayaPinyin:
    def __init__(self, base_folder, tuned_folder, device="cuda"):
        from safetensors.torch import load_file
        from tokenizers import Tokenizer
        base = os.path.join(base_folder, "multilingual")
        self.cfg = json.load(open(os.path.join(base, "rl_agent_config.json")))
        self.ecfg = json.load(open(os.path.join(base, "encoder", "config.json")))
        self.tok = Tokenizer.from_file(os.path.join(base, "tokenizer", "tokenizer.json"))
        self.tok.no_padding()
        self.tok.no_truncation()
        special = json.load(open(os.path.join(base, "tokenizer", "tokenizer_config.json"), encoding="utf-8"))
        self.cls_id, self.sep_id = self.tok.token_to_id(special["cls_token"]), self.tok.token_to_id(special["sep_token"])
        self.mask_token = special["mask_token"]
        self.mask_id = self.tok.token_to_id(self.mask_token)
        w = load_file(os.path.join(base, "model.safetensors"))
        tuned = load_file(os.path.join(tuned_folder, "laya_ime.safetensors"))
        assert all(k in w and w[k].shape == v.shape for k, v in tuned.items())
        w.update(tuned)
        self.w = {k: v.float().to(device) for k, v in w.items()}
        self.heads = self.ecfg["num_attention_heads"]
        self.hd = self.ecfg["hidden_size"] // self.heads
        self.eps = self.ecfg.get("norm_eps", 1e-5)
        self.dev = device

    def encode_text(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def encode(self, state, options):
        head = self.encode_text("choice question: " + INSTRUCTIONS.replace(self.mask_token, " "))
        option_ids = [[self.mask_id] + self.encode_text(" " + o.replace(self.mask_token, " "))[:48] for o in options]
        budget = self.cfg["head_max_len"] - sum(map(len, option_ids))
        if budget < 16:
            per = max(4, (self.cfg["head_max_len"] - 16) // max(1, len(options)))
            option_ids = [ids[:per] for ids in option_ids]
            budget = self.cfg["head_max_len"] - sum(map(len, option_ids))
        ids = [self.cls_id] + head[:max(8, budget)] + [self.sep_id]
        markers = []
        for o in option_ids:
            markers.append(len(ids))
            ids.extend(o)
        ids.append(self.sep_id)
        room = max(0, self.cfg["max_len"] - len(ids) - 1)
        ids.extend(self.encode_text(state.replace(self.mask_token, " "))[:room])
        ids.append(self.sep_id)
        return ids, markers

    def lin(self, x, name):
        y = x @ self.w[name + ".weight"].T
        b = self.w.get(name + ".bias")
        return y if b is None else y + b

    def norm(self, x, name, eps=None):
        return F.layer_norm(x, (x.shape[-1],), self.w[name + ".weight"], self.w.get(name + ".bias"),
                            self.eps if eps is None else eps)

    def rope(self, x, base):
        d, L = x.shape[-1], x.shape[-2]
        inv = base ** (-torch.arange(0, d // 2, device=self.dev, dtype=torch.float32) * 2 / d)
        ang = torch.arange(L, device=self.dev, dtype=torch.float32)[:, None] * inv[None]
        cos, sin = ang.cos(), ang.sin()
        a, b = x[..., :d // 2], x[..., d // 2:]
        return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)

    def attention(self, x, prefix, mask, rope_base=None, head=False):
        if head:
            qkv = x @ self.w[prefix + ".in_proj_weight"].T + self.w[prefix + ".in_proj_bias"]
        else:
            qkv = self.lin(x, prefix + ".Wqkv")
        B, L, _ = x.shape
        q, k, v = qkv.view(B, L, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        if rope_base is not None:
            q, k = self.rope(q, rope_base), self.rope(k, rope_base)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.lin(out.transpose(1, 2).reshape(B, L, -1), prefix + (".out_proj" if head else ".Wo"))

    @torch.no_grad()
    def logits(self, batch, markers):
        """Several sequences in one pass, padded to the longest and masked at the keys (as laya_mlx.logits)."""
        L = max(map(len, batch))
        ids = torch.tensor([s + [self.sep_id] * (L - len(s)) for s in batch], device=self.dev)
        valid = torch.tensor([[i < len(s) for i in range(L)] for s in batch], device=self.dev)[:, None, None, :]
        x = self.norm(self.w["encoder.embeddings.tok_embeddings.weight"][ids], "encoder.embeddings.norm")
        pos = torch.arange(L, device=self.dev)
        full = valid.expand(len(batch), 1, L, L)
        local = ((pos[:, None] - pos[None, :]).abs() <= self.ecfg["local_attention"] // 2)[None, None] & valid
        kinds = self.ecfg.get("layer_types")
        for i in range(self.ecfg["num_hidden_layers"]):
            p = f"encoder.layers.{i}"
            kind = kinds[i] if kinds else ("full_attention" if i % self.ecfg["global_attn_every_n_layers"] == 0
                                           else "sliding_attention")
            theta = self.ecfg.get("rope_parameters", {}).get(kind, {}).get("rope_theta", self.ecfg.get(
                "global_rope_theta" if kind == "full_attention" else "local_rope_theta", 160000))
            h = x if i == 0 else self.norm(x, p + ".attn_norm")
            x = x + self.attention(h, p + ".attn", full if kind == "full_attention" else local, theta)
            a, gate = self.lin(self.norm(x, p + ".mlp_norm"), p + ".mlp.Wi").chunk(2, -1)
            x = x + self.lin(F.gelu(a) * gate, p + ".mlp.Wo")
        x = self.norm(x, "encoder.final_norm") + self.w["type_emb.weight"][0]
        for i in range(self.cfg["head_layers"]):
            p = f"head.layers.{i}"
            x = x + self.attention(self.norm(x, p + ".norm1", 1e-5), p + ".self_attn", full, head=True)
            a = self.lin(self.norm(x, p + ".norm2", 1e-5), p + ".linear1")
            x = x + self.lin(torch.relu(a), p + ".linear2")
        rows = torch.tensor([b for b, m in enumerate(markers) for _ in m], device=self.dev)
        cols = torch.tensor([c for m in markers for c in m], device=self.dev)
        y = self.norm(x[rows, cols], "scorer.0", 1e-5)
        y = self.lin(F.gelu(self.lin(y, "scorer.1")), "scorer.3")[:, 0].tolist()
        out, at = [], 0
        for m in markers:
            out.append(torch.tensor(y[at:at + len(m)]))
            at += len(m)
        return out

    def score(self, context, cands):
        return self.score_rows([(context, cands)])[0]

    def score_rows(self, items, bs=16):
        """One call per row (its whole candidates); rows batched bs at a time by length."""
        out = [[0.0] * len(cs) for _, cs in items]
        asked = []
        for n, (context, cands) in enumerate(items):
            if len(cands) >= 2:
                asked.append((n, *self.encode("上文：" + ((context or "")[-32:] or "（无）"), cands)))
        asked.sort(key=lambda q: len(q[1]))
        for s in range(0, len(asked), bs):
            chunk = asked[s:s + bs]
            for (n, _, _), lg in zip(chunk, self.logits([q[1] for q in chunk], [q[2] for q in chunk])):
                out[n] = torch.log_softmax(lg, -1).tolist()
        return out
