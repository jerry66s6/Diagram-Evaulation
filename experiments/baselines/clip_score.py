"""CLIPScore (Hessel et al., 2021) of HS201-HS300 and the 6,000 dataset diagrams: 2.5 * max(cos(image, caption), 0), ViT-B/32.
Plain torch on the weights already in the local Hugging Face cache; captions are cut at CLIP's 77 tokens.

    python3 experiments/baselines/clip_score.py    # clip_scores.json
"""
import csv
import glob
import html
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FOLDER = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--sentence-transformers--clip-ViT-B-32/snapshots/*/0_CLIPModel"))[0]
W = torch.load(FOLDER + "/pytorch_model.bin", weights_only=True, map_location="cpu")
VOCAB = json.load(open(FOLDER + "/vocab.json"))
RANK = {tuple(m.split()): i for i, m in enumerate(open(FOLDER + "/merges.txt", encoding="utf-8").read().split("\n")[1:]) if m}
bs = [*range(33, 127), *range(161, 173), *range(174, 256)]
BYTE = {b: chr(b) for b in bs} | {b: chr(256 + n) for n, b in enumerate(b for b in range(256) if b not in bs)}
WORD = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d|[^\W\d_]+|\d|(?:[^\s\w]|_)+")


def bpe(token):
    word = [*token[:-1], token[-1] + "</w>"]
    while len(word) > 1:
        pair = min(zip(word, word[1:]), key=lambda p: RANK.get(p, 1e9))
        if pair not in RANK:
            break
        out, i = [], 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i + 1]) == pair:
                out.append(word[i] + word[i + 1])
                i += 2
            else:
                out.append(word[i])
                i += 1
        word = out
    return word


def tokenize(text):
    text = re.sub(r"\s+", " ", html.unescape(text)).strip().lower()
    ids = [VOCAB[t] for w in WORD.findall(text) for t in bpe("".join(BYTE[b] for b in w.encode("utf-8")))]
    return [49406, *ids[:75], 49407]


def encoder(x, prefix, layers, heads, mask=None):
    for i in range(layers):
        p = f"{prefix}.encoder.layers.{i}."
        L = lambda n, v: F.linear(v, W[p + n + ".weight"], W[p + n + ".bias"])
        N = lambda n, v: F.layer_norm(v, v.shape[-1:], W[p + n + ".weight"], W[p + n + ".bias"])
        h = N("layer_norm1", x)
        b, t, d = h.shape
        q, k, v = (L(f"self_attn.{n}_proj", h).view(b, t, heads, -1).transpose(1, 2) for n in "qkv")
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(b, t, d)
        x = x + L("self_attn.out_proj", a)
        h = L("mlp.fc1", N("layer_norm2", x))
        x = x + L("mlp.fc2", h * torch.sigmoid(1.702 * h))  # quick gelu
    return x


def embed_text(text):
    ids = torch.tensor([tokenize("A photo depicts " + text)])
    x = W["text_model.embeddings.token_embedding.weight"][ids] + W["text_model.embeddings.position_embedding.weight"][:ids.shape[1]]
    mask = torch.full((ids.shape[1],) * 2, float("-inf")).triu(1)
    x = encoder(x, "text_model", 12, 8, mask)
    x = F.layer_norm(x, x.shape[-1:], W["text_model.final_layer_norm.weight"], W["text_model.final_layer_norm.bias"])
    return F.normalize(x[:, -1] @ W["text_projection.weight"].T, dim=-1)[0]


def pixels(path):
    im = Image.open(path).convert("RGB")
    s = 224 / min(im.size)
    im = im.resize((max(224, round(im.width * s)), max(224, round(im.height * s))), Image.BICUBIC)
    l, t = (im.width - 224) // 2, (im.height - 224) // 2
    a = np.asarray(im.crop((l, t, l + 224, t + 224)), dtype=np.float32) / 255
    a = (a - [0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711]
    return torch.tensor(a, dtype=torch.float32).permute(2, 0, 1)


def embed_images(batch):
    x = F.conv2d(batch, W["vision_model.embeddings.patch_embedding.weight"], stride=32).flatten(2).transpose(1, 2)
    x = torch.cat([W["vision_model.embeddings.class_embedding"].expand(len(batch), 1, -1), x], 1) + W["vision_model.embeddings.position_embedding.weight"]
    pre = "vision_model.pre_layrnorm" if "vision_model.pre_layrnorm.weight" in W else "vision_model.pre_layernorm"
    x = F.layer_norm(x, x.shape[-1:], W[pre + ".weight"], W[pre + ".bias"])
    x = encoder(x, "vision_model", 12, 12)[:, 0]
    x = F.layer_norm(x, x.shape[-1:], W["vision_model.post_layernorm.weight"], W["vision_model.post_layernorm.bias"])
    return F.normalize(x @ W["visual_projection.weight"].T, dim=-1)


if __name__ == "__main__":
    study = [d for d in json.load(open(ROOT / "experiments/human_alignment/human_ratings.json"))["diagrams"] if int(d["id"][2:]) >= 201]
    items = [(d["id"], ROOT / d["image"], d["caption"]) for d in study]
    items += [(r["id"], ROOT / "diagrams" / r["image"], r["caption"]) for r in csv.DictReader(open(ROOT / "diagrams/data.csv")) if not r["human_study_id"]]
    with torch.no_grad():
        T = torch.stack([embed_text(c) for _, _, c in items])
        with ThreadPoolExecutor(6) as pool:
            batches = (torch.stack(list(pool.map(pixels, [p for _, p, _ in items[i:i + 64]]))) for i in range(0, len(items), 64))
            V = torch.cat([embed_images(b) for b in batches])
    sims = (V[:100] @ T[:100].T).numpy()  # check: a figure should match its own caption better than the others
    print("caption found for its own figure among 100:", (sims.argmax(1) == np.arange(100)).mean())
    out = {i: round(float(2.5 * max(s, 0)), 4) for (i, _, _), s in zip(items, (V * T).sum(1))}
    json.dump(out, open(HERE / "clip_scores.json", "w"), indent=0)
    print(len(out), "scores, mean", np.mean(list(out.values())).round(3))
