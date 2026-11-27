"""Shifts of the INT8 attention operands (ATT_INT8 build). For every block and head the scale of
Q, K and V is the power of two at or above max|x| / 127, measured on 8 training batches, and
what is saved is n = log2(4096 * scale), the right shift from Q4.12 to int8.

Usage, from the project folder:
  python python/calibrate_att8.py [--checkpoint ViT_model.pt] [--mask keep_all] [--out att8]
"""
import argparse
import math

import numpy as np
import torch

from data import get_loaders
from model import build_mnist_vit
from vit_fixed import checkpoint_id, find_input, output_path, read_head_mask

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", default="ViT_model.pt")
p.add_argument("--mask", default="keep_all")
p.add_argument("--out", default="att8")
args = p.parse_args()

torch.manual_seed(0)
checkpoint = find_input(args.checkpoint, "checkpoint", ".pt")
model = build_mnist_vit()
model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
mask = read_head_mask(find_input(args.mask, "head_masks", ".txt"))
model.set_head_mask(torch.tensor(mask, dtype=torch.float32))
model.eval()

attentions = [block.attention for block in model.encoder[:-1]]
amax = {}


def observe(key, heads):
    def hook(module, inputs, output):
        m = output.detach().abs().reshape(-1, heads, output.shape[-1] // heads).amax(dim=(0, 2))
        amax[key] = torch.maximum(amax.get(key, m), m)
    return hook


for b, att in enumerate(attentions):
    for f, layer in (("q", att.wq), ("k", att.wk), ("v", att.wv)):
        layer.register_forward_hook(observe((b, f), att.num_heads))

with torch.no_grad():
    for i, (x, _) in enumerate(get_loaders(256, 0)[0]):
        if i == 8:
            break
        model(x)

shifts = {f"encoder.{b}.att.{f}_shift": np.array([12 + math.ceil(math.log2(max(float(v), 1e-8) / 127)) for v in m])
          for (b, f), m in amax.items()}
out = output_path(args.out, "quant", ".npz")
np.savez(out, checkpoint=np.array(checkpoint_id(checkpoint)), **shifts)
print(f"attention shifts of {len(attentions)} blocks written to {out}")
print("shift range:", min(v.min() for v in shifts.values()), "to", max(v.max() for v in shifts.values()))
