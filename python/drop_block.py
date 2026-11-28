"""Accuracy of the ViT with one of its 6 encoder blocks removed, before and after fine-tuning.

Float model (python/model.py). Two starting points:
  keep_all    checkpoint/ViT_model.pt, every head kept
  balanced12  checkpoint/ViT_model_ft_balanced12.pt with head_masks/balanced12 (2 heads per block)
Removing block b deletes encoder[b] (attention and MLP) and row b of the head mask.

Fine-tuning uses the settings of python/finetune.py: AdamW, lr 1e-4, weight decay 1e-4,
cosine schedule, batch 256. The fine-tuned model is saved to
checkpoint/ViT_model_drop<b>_<config>.pt (5 blocks: build it with build_dropped()).

Results are appended to docs/drop_block/results.csv. Run with VIT_BLOCKS unset (6 blocks):
the 6-block checkpoint is loaded first and the block is removed afterwards.

Usage, from the repository root:
  python python/drop_block.py eval
  python python/drop_block.py ft --block 5 --config balanced12 --epochs 3
"""
import argparse
import csv
from pathlib import Path

import torch
import torch.nn as nn
from torch import optim

from data import evaluate, get_loaders
from model import build_mnist_vit
from vit_fixed import read_head_mask

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "drop_block" / "results.csv"
FIELDS = ["config", "dropped_block", "epochs", "float_acc"]
CONFIGS = {"keep_all": ("ViT_model.pt", "keep_all"), "balanced12": ("ViT_model_ft_balanced12.pt", "balanced12")}


def build_dropped(config, block):
    """The trained 6-block model of `config` with encoder block `block` removed (None: keep all 6).
    Returns (model, mask as a tensor of shape [blocks, 4])."""
    checkpoint, mask_name = CONFIGS[config]
    model = build_mnist_vit()
    model.load_state_dict(torch.load(ROOT / "checkpoint" / checkpoint, map_location="cpu"))
    mask = torch.tensor(read_head_mask(ROOT / "head_masks" / f"{mask_name}.txt"), dtype=torch.float32)
    if block is not None:
        kept = [m for i, m in enumerate(model.encoder) if i != block]      # the last item is the final LayerNorm
        model.encoder = nn.Sequential(*kept)
        mask = torch.cat([mask[:block], mask[block + 1:]])
    model.set_head_mask(mask)
    return model, mask


def record(**row):
    new = not RESULTS.exists()
    with open(RESULTS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    print("  ".join(f"{k}={v}" for k, v in row.items()), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["eval", "ft"])
    p.add_argument("--block", type=int, default=5)
    p.add_argument("--config", choices=list(CONFIGS), default="balanced12")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    a = p.parse_args()
    torch.manual_seed(0)
    train_loader, test_loader = get_loaders(256, 0)
    acc = lambda m: f"{100 * evaluate(m, test_loader, 'cpu'):.2f}"

    if a.mode == "eval":
        for config in CONFIGS:
            for block in [None] + list(range(6)):
                model, _ = build_dropped(config, block)
                record(config=config, dropped_block="none" if block is None else block, epochs=0, float_acc=acc(model))
        return

    model, _ = build_dropped(a.config, a.block)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs * len(train_loader))
    for epoch in range(a.epochs):
        model.train()
        for i, (x, y) in enumerate(train_loader):
            loss = criterion(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            if i % 50 == 0:
                print(f"epoch {epoch + 1} iter {i + 1}/{len(train_loader)} loss {loss.item():.4f}", flush=True)
        record(config=a.config, dropped_block=a.block, epochs=epoch + 1, float_acc=acc(model))
    out = ROOT / "checkpoint" / f"ViT_model_drop{a.block}_{a.config}.pt"
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out)
    print(f"checkpoint written to {out}")


if __name__ == "__main__":
    main()
