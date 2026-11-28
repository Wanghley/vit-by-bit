# Removing one encoder block

This study removes one of the 6 encoder blocks of the final design: the shared multiplier
pool, INT8 linear layers, INT8 attention, power-of-two scales and head overlap. The block's
attention and MLP are deleted. Each 5-block model is then fine-tuned for 3 epochs.

## Float accuracy (MNIST test set, 10 000 images)

`python/drop_block.py` writes every row of [`results.csv`](results.csv). The fine-tune
uses AdamW, lr 1e-4, weight decay 1e-4 and a cosine schedule, with one seed.

| Removed block | 4 heads, no fine-tune | 4 heads, 3 epochs | 2 heads, no fine-tune | 2 heads, 3 epochs |
|---|---|---|---|---|
| none (6 blocks) | 99.46 | | 98.84 | |
| 0 | 51.79 | 98.44 | 35.63 | 97.16 |
| 1 | 65.30 | 98.99 | 61.20 | 97.97 |
| 2 | 89.67 | 98.88 | 76.57 | 97.92 |
| 3 | 94.43 | 99.07 | 88.62 | 98.55 |
| 4 | 97.16 | 99.18 | 88.25 | **98.63** |
| 5 | 95.71 | **99.19** | 89.90 | 98.62 |

- **4 heads** means every head kept (`head_masks/keep_all.txt`, `checkpoint/ViT_model.pt`).
- **2 heads** means 2 heads per block (`head_masks/balanced12.txt`, `checkpoint/ViT_model_ft_balanced12.pt`).
- Without fine-tuning, the first blocks matter most, and the last ones can almost be removed.
- After 3 epochs, removing a late block costs 0.2–0.3 points.

## Hardware (RTL simulation, final design)

The best block from the table above was removed for each configuration. The RTL is
bit-exact with the Python model on the 20 simulated images. Accuracy is the final
design's (INT8 attention, power-of-two scales) on the 10 000 test images.

| Model | Latency (cycles) | Throughput (cycles / result) | Hardware accuracy |
|---|---|---|---|
| 6 blocks, 4 heads | 213 | 36 | 99.49 % |
| **5 blocks, 4 heads** (block 5 removed) | **178** | 36 | **99.17 %** |
| 6 blocks, 2 heads | 165 | 28 | 98.79 % |
| **5 blocks, 2 heads** (block 4 removed) | **138** | 28 | **98.56 %** |

- Latency falls by one block's occupancy (35 or 27 cycles).
- Throughput does not change. The blocks form a pipeline, so a result still leaves every
  time the slowest block finishes.
- 5 blocks with 2 heads is only 0.06 points above the 98.5 % floor.

## Reproduce

The number of blocks comes from `VIT_BLOCKS` (default 6). The Python models, the export
and `run_sim.sh` follow it; `run_sim.sh` passes `+define+BLOCKS=N` to the RTL.

```bash
# float study: 6-block checkpoints in, 5-block checkpoints out (run with VIT_BLOCKS unset)
python python/drop_block.py eval
python python/drop_block.py ft --block 5 --config keep_all --epochs 3     # checkpoint/ViT_model_drop5_keep_all.pt
python python/drop_block.py ft --block 4 --config balanced12 --epochs 3   # checkpoint/ViT_model_drop4_balanced12.pt

# hardware: 5 blocks, 4 heads (for 2 heads use ViT_model_drop4_balanced12.pt, b5_balanced12, *_b5_bal)
export VIT_BLOCKS=5
python python/export_float_weights.py --checkpoint ViT_model_drop5_keep_all.pt
python python/quantize_ptq.py --checkpoint ViT_model_drop5_keep_all.pt --out scales_b5
python python/calibrate_att8.py --checkpoint ViT_model_drop5_keep_all.pt --mask b5_keep_all --out att8_b5
python python/export_rtl_data.py --samples 20 --int8 scales_b5 --att8 att8_b5 --shift-scales --cases b5_keep_all
./run_sim.sh --int8 --overlap b5_keep_all
python python/eval_fixed.py --case b5_keep_all --int8 scales_b5 --att8 att8_b5 --shift-scales
```

The 5-block head masks are `head_masks/b5_keep_all.txt` and `head_masks/b5_balanced12.txt`:
the 6-block mask without the row of the removed block.
