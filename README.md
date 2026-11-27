# Part-aware pooling on frozen foundation encoders for dynamic facial expression recognition

## Layout

```
src/partaware/
  paths.py          data, checkpoint and output locations (environment variables)
  common/           shared building blocks: MAE-DFER loading and token grids, classifier heads and training loop,
                    frame preprocessing, tuning grid, fold utilities
  caching/          frozen-encoder token caches (MAE-DFER, V-JEPA 2, PE-Core; MAFW, DFEW, FERV39k, CREMA-D)
  training/         one command, python -m partaware.training <command> [arguments]
    matched/        ferv39k, levers, backbones: shared and class-prior recipes, mean and part-aware pooling
    controls/       controls1, controls2, controls3, controls5, partition: matched tokens, attention pooling,
                    temporal statistics, part separation and row grouping
    ablations/      x, x2b, r13: attention-pooling, part-contrast, replacement and equal-width controls
    tuning/         tuning-ens, pm-select: separately tuned ensembles, held-out part and query counts
    crema.py        crema: actor-disjoint CREMA-D test
    cost.py         cost: parameters, operations, training time and latency
src/dfer/data/    MAFW split and label readers
analysis/         outputs (JSON results and test log-probabilities); analysis/paa/crema_folds.json holds the
                  actor-disjoint CREMA-D folds
```

## Environment

Python 3.12 and one CUDA GPU.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Data and checkpoints

Datasets are obtained from their providers under their license agreements and placed under `DATA_ROOT`
(default `./data`):

```
data/MAFW/        clips/, landmarks/, splits/single/, Labels/ (official release)
data/DFEW/        clip_224x224_16f/, train(single-labeled)/set_*.csv, test(single-labeled)/set_*.csv
data/FERv39k/     2_ClipsforFaceCrop.zip, 4_setups/All_scenes/
data/CREMA-D/frames_16_face/   <clip>.npy (16, 224, 224, 3) uint8 RGB face crops and clips.jsonl (one {"sample_id"} per line)
```

Encoders:

| Encoder | Weights | Code |
|---|---|---|
| MAE-DFER | `weights/maedfer_vox2_pretrain.pth` (VoxCeleb2 pre-training) | official MAE-DFER repository cloned to `~/.cache/dfer/MAE-DFER` |
| V-JEPA 2 ViT-L | `weights/vjepa2/vitl.pt` | `torch.hub` checkout of `facebookresearch/vjepa2` |
| PE-Core-L/14-336 | timm `vit_pe_core_large_patch14_336.fb` (downloaded from the Hugging Face hub) | timm |

# Experiments

### 1. Frames and token caches

```bash
python -m partaware.common.preprocess_mafw --root data --task single frames --n-frames 16 --align
for c in MAFW DFEW; do
  python -m partaware.common.probe_token_head --root data --stage cache --corpus $c
  python -m partaware.common.probe_token_head --root data --stage cache-rows --corpus $c
done
python -m partaware.caching.cache_ferv39k
python -m partaware.caching.cache_views
for c in MAFW DFEW; do python -m partaware.caching.cache_views_mafw_dfew $c; done
for m in vjepa2 pecore; do for c in MAFW DFEW FERv39k; do
  python -m partaware.caching.cache_backbones $m $c
done; done
for s in audit folds gate extract; do python -m partaware.caching.cache_crema $s; done
```

`cache_crema folds` re-derives the actor-disjoint folds and checks them against `analysis/paa/crema_folds.json`.

### 2. Shared recipe, matched comparisons and recipes

```bash
python -m partaware.training ferv39k
python -m partaware.training levers --loss ce
python -m partaware.training controls1
for c in L C S; do python -m partaware.training controls2 --config $c; done
for m in vjepa2 pecore; do
  python -m partaware.training controls2 --config V --model $m --corpora FERv39k
  python -m partaware.training controls3 --config V3 --model $m
  python -m partaware.training backbones $m
done
python -m partaware.training controls3 --config C3
python -m partaware.training controls3 --config S3
```

### 3. Controls and ablations

```bash
for m in vjepa2 pecore; do
  python -m partaware.training controls5 --model $m
  python -m partaware.training partition --model $m
done
python -m partaware.training x --freeze
for c in MAFW DFEW; do
  for m in vjepa2 pecore; do python -m partaware.training x --exp x1 --model $m --corpus $c; done
  for e in x2 x3; do for m in maedfer vjepa2 pecore; do
    python -m partaware.training x --exp $e --model $m --corpus $c
  done; done
  for m in vjepa2 pecore; do python -m partaware.training x2b --model $m --corpus $c; done
done
for m in vjepa2 pecore; do python -m partaware.training r13 --exp cw --model $m; done
```

### 4. Separately tuned ensembles and held-out part and query counts

```bash
for e in vjepa2 pecore maedfer; do python -m partaware.training tuning-ens --encoder $e; done
python -m partaware.training tuning-ens --encoder maedfer --arms mean_tm
python -m partaware.training pm-select --stage select
python -m partaware.training pm-select --stage test --encoder maedfer --arms part_P1,part_P5 --corpora MAFW
python -m partaware.training pm-select --stage test --encoder maedfer --arms part_P1 --corpora DFEW,FERv39k
```

### 5. Unseen actors (CREMA-D)

```bash
python -m partaware.training crema --freeze
for m in vjepa2 pecore maedfer; do python -m partaware.training crema --model $m; done
for m in maedfer vjepa2 pecore; do python -m partaware.training r13 --exp ce --model $m; done
```

### 6. Computational cost

```bash
for m in vjepa2 pecore maedfer; do python -m partaware.training cost --model $m; done
```

