# BDD100K and YOLOv8s

Download 100K Images and Detection 2020 Labels. The default root is `data/bdd100k`. [BDD100K download page](https://bdd-data.berkeley.edu/)

The images and annotations are external datasets governed by the [BDD100K data license](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst). See the [dataset setup](../README.md#bdd100k) for package and release details.

```text
data/bdd100k/
  images/100k/train/
  images/100k/val/
  labels/det_20/det_train.json
  labels/det_20/det_val.json
```

Training uses the official YOLOv8 detection loss. The paper's BDD100K comparison covers FedFisher, FedLPA, Dense, and F-SOSA. Its stream experiment compares F-SOSA-I/U with Retrain on the SUMO request trace.

## One-shot learning

Run the available alpha-specific launchers from the repository root with `DATA_ROOT` pointing to the dataset, for example:

```bash
DATA_ROOT=./data/bdd100k bash scripts/run_bdd100k_alpha01_baselines_fsosa.sh
```

The baseline package can also run a single method:

```bash
python run_bdd100k_yolov8s_baselines.py oneshot \
  --baseline fedlpa --dataroot ./data/bdd100k --model yolov8s \
  --num-clients 20 --rho 1.0 --client-weighting data
```

Use `--dry-run` to print the resolved configuration without loading data. FedLPA defaults to a layer-wise CPU solve and supports `--fedlpa-solver-device cuda`.

## Stream editing

```bash
DATA_ROOT=./data/bdd100k bash scripts/run_bdd100k_yolov8s_stream_editing.sh
```

`scripts/run_bdd100k_yolov8s_stream_editing_cost_only.sh` replays the edit decisions and communication costs from the request CSV without training.
