# One-Shot Federated Model Editing for Device Dynamics at the Edge

Research code for F-SOSA and its model editing algorithms, F-SOSA-I for incremental learning and F-SOSA-U for federated unlearning. [Paper](https://doi.org/10.1109/TON.2026.3745736)

[Installation](#installation) · [Datasets](#datasets) · [Experiments](#experiments) · [Communication reports](#communication-reports) · [Citation](#citation)

## Installation

The training entry points use CUDA. The environment below uses Python 3.10 and the CUDA 11.8 builds of PyTorch and TorchVision. Run the project commands from the repository root.

```bash
conda create -n oneshotFL python=3.10 -y
conda activate oneshotFL
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118
```

## Datasets

| Dataset | Model | Default path |
| --- | --- | --- |
| MNIST | `mnistcnn` | `data/mnist/` |
| SVHN | `cnn` (FedNet) | `data/svhn/` |
| CIFAR-10 | `cnn` (FedNet), `resnet18_pretrained` | `data/cifar10/` |
| FEMNIST | `nistcnn` (NISTNet) | `data/FeMNIST/` |
| BDD100K | `yolov8s` | `data/bdd100k/` |

The TorchVision loaders download MNIST, SVHN, and CIFAR-10. The CIFAR-10 ResNet-18 experiments use TorchVision's default ImageNet weights.

BDD100K and SVHN are third-party benchmarks for reproducing the original paper. Obtain them under their respective data terms and exclude downloaded archives, images, and annotations from public release archives.

### BDD100K

Download **100K Images** and **Detection 2020 Labels**. Place the training and validation data under `data/bdd100k/`. [BDD100K downloads](https://bdd-data.berkeley.edu/) · [Package details](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst)

The image and label terms permit educational, research, and nonprofit use. The published commercial grant is limited to eligible BDD and BAIR Commons members and their affiliates. [BDD100K data license](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst)

```text
data/bdd100k/
  images/100k/train/
  images/100k/val/
  labels/det_20/det_train.json
  labels/det_20/det_val.json
```

#### Pretrained YOLOv8s weights

The BDD100K launchers load `yolov8s.pt` from the repository root. Download the matching checkpoint from the Ultralytics `v8.3.0` assets release and verify its SHA-256. [Official checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt)

```bash
python -c "
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

url = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt'
expected = '1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a'
with urlopen(url, timeout=60) as response:
    checkpoint = response.read()
if sha256(checkpoint).hexdigest() != expected:
    raise SystemExit('YOLOv8s checkpoint checksum mismatch')
Path('yolov8s.pt').write_bytes(checkpoint)
"
```

Ultralytics distributes the checkpoint under GNU AGPLv3. The BDD100K launchers use the `ultralytics` Python package installed through `requirements.txt`. [Ultralytics licensing](https://www.ultralytics.com/license)

### SVHN

The SVHN experiments use the cropped-digit training and test splits (`train_32x32.mat` and `test_32x32.mat`). TorchVision downloads them on demand. The main classification and scale benchmarks use `data/svhn/` by default. The official SVHN distribution limits these files to noncommercial use. [Stanford SVHN downloads and terms](https://ufldl.stanford.edu/housenumbers/)

### FEMNIST

The legacy training entry point and standalone baselines read LEAF JSON files directly under `data/FeMNIST/` and construct clients by sampling and grouping writers. The scale benchmarks use one native writer per client and read the prepared `train/` and `test/` splits. When both layouts are required, set `FEMNIST_ROOT` to a separate directory containing only the scale benchmark splits, such as `data/FeMNIST_scale`.

Preprocessing requires Bash, Git, `wget`, and `unzip`. Set up the LEAF preprocessing environment from the repository root. [LEAF FEMNIST](https://github.com/TalwalkarLab/leaf/tree/master/data/femnist)

```bash
conda create -n leafprep python=3.8 -y
conda activate leafprep

python -m pip install numpy==1.23.5 Pillow==9.5.0
```

Generate the non-IID splits in a fresh LEAF checkout. The preprocessing uses the full dataset, a minimum of 100 samples per writer, an 80/20 train/test split within each writer, and seed 41 for both sampling and splitting.

```bash
PROJECT_DIR="$(pwd -P)"
LEAF_SRC="$(dirname "$PROJECT_DIR")/leaf_femnist_source"

git clone https://github.com/TalwalkarLab/leaf.git "$LEAF_SRC"

cd "$LEAF_SRC/data/femnist"

chmod +x preprocess.sh
chmod +x preprocess/*.sh
chmod +x ../utils/*.sh

./preprocess.sh \
  -s niid \
  --sf 1.0 \
  -k 100 \
  -t sample \
  --tf 0.8 \
  --smplseed 41 \
  --spltseed 41
```

Copy the final splits. Use `"$PROJECT_DIR/data/FeMNIST_scale"` for `FEMNIST_ROOT` when the legacy layout is also present. Keep intermediate LEAF directories such as `all_data`, `sampled_data`, and `rem_user_data` outside the scale input directory to prevent duplicate writer records.

```bash
FEMNIST_ROOT="$PROJECT_DIR/data/FeMNIST"

mkdir -p "$FEMNIST_ROOT/train"
mkdir -p "$FEMNIST_ROOT/test"

cp -a "$LEAF_SRC/data/femnist/data/train/." \
  "$FEMNIST_ROOT/train/"

cp -a "$LEAF_SRC/data/femnist/data/test/." \
  "$FEMNIST_ROOT/test/"
```

Check writer coverage in the same Bash session. At a fixed seed, the writer set for each smaller client population is a prefix of the set for each larger population.

```bash
export FEMNIST_ROOT

python - <<'PY'
import json
import os
from collections import defaultdict
from pathlib import Path

root = Path(os.environ["FEMNIST_ROOT"])
json_files = sorted(root.rglob("*.json"))
counts = defaultdict(int)

for path in json_files:
    payload = json.loads(path.read_text(encoding="utf-8"))
    for user, count in zip(payload["users"], payload["num_samples"]):
        counts[str(user)] += int(count)

eligible = [user for user, count in counts.items() if count >= 100]

print("JSON files:", len(json_files))
print("Native writers:", len(counts))
print("Writers with >=100 samples:", len(eligible))

if len(eligible) < 500:
    raise SystemExit("ERROR: fewer than 500 eligible native FEMNIST writers")
PY
```

Run a one-epoch Retrain smoke test with 20 FEMNIST clients.

```bash
conda deactivate
conda activate oneshotFL

cd "$PROJECT_DIR"

QUICK=1 \
GPU_ID=0 \
DATASETS="FEMNIST" \
SCALES="20" \
METHODS="retrain" \
FEMNIST_ROOT="$FEMNIST_ROOT" \
bash scripts/run_classification_unlearning_scale.sh
```

## Experiments

### One-shot federated learning

Use `main.py` with `--mode sosa` for F-SOSA and `--mode no` for FedFisher and Dense. [FedLPA](FedLPA/experiments_our.py) has a separate entry point. The standard classification setting uses 20 clients, 50 local epochs, and a learning rate of 0.01.

#### CIFAR-10 with ResNet-18

```bash
bash scripts/run_cifar10_resnet18_pretrained_alpha_sweep.sh
```

The launcher uses GPU 0 and defaults to seed 41, 20 clients, 50 local epochs, batch size 64, and a learning rate of 0.001. It sweeps Dirichlet α over 0.1, 0.5, and 0.8 for FedFisher, FedLPA, Dense, and F-SOSA, with two additional Diag variants. The run status is written to `results/cifar10_resnet18_pretrained_alpha_sweep/status.tsv` and logs to `logs/cifar10_resnet18_pretrained_alpha_sweep/`.

#### BDD100K with YOLOv8s

The α = 0.1 and α = 0.8 launchers run FedFisher-KFAC, FedLPA, Dense, and F-SOSA-KFAC. FedFisher-KFAC, FedLPA, and Dense use all 20 clients. F-SOSA-KFAC uses ρ = 0.5. For a single-GPU run, set `GPU_ID` to the available device and launch the jobs sequentially.

**α = 0.1**

```bash
QUICK=0 \
DRY_RUN=0 \
GPU_ID=1 \
DATA_ROOT=./data/bdd100k \
OUTPUT_DIR=results/bdd100k_partition_sweep/alpha_0p1_seed41 \
LOG_DIR=logs/bdd100k_partition_sweep/alpha_0p1_seed41 \
SEED=41 \
NUM_CLIENTS=20 \
LOCAL_EPOCHS=20 \
BATCH_SIZE=32 \
LOCAL_LR=0.001 \
NUM_WORKERS=8 \
IMG_SIZE=640 \
FISHER_MAX_SAMPLES=256 \
FISHER_STEPS=50 \
FISHER_EVAL_INTERVAL=1 \
bash scripts/run_bdd100k_alpha01_baselines_fsosa.sh
```

**α = 0.8**

```bash
QUICK=0 \
DRY_RUN=0 \
GPU_ID=2 \
DATA_ROOT=./data/bdd100k \
OUTPUT_DIR=results/bdd100k_partition_sweep/alpha_0p8_seed41 \
LOG_DIR=logs/bdd100k_partition_sweep/alpha_0p8_seed41 \
SEED=41 \
NUM_CLIENTS=20 \
LOCAL_EPOCHS=20 \
BATCH_SIZE=32 \
LOCAL_LR=0.001 \
NUM_WORKERS=8 \
IMG_SIZE=640 \
FISHER_MAX_SAMPLES=256 \
FISHER_STEPS=50 \
FISHER_EVAL_INTERVAL=1 \
bash scripts/run_bdd100k_alpha08_baselines_fsosa.sh
```

**α = 0.5**

Dense and F-SOSA-KFAC:

```bash
DATA_ROOT=./data/bdd100k bash scripts/run_bdd100k_alpha05_dense_fsosa.sh
```

FedFisher-KFAC and FedLPA:

```bash
QUICK=0 DRY_RUN=0 GPU_ID=0 DATA_ROOT=./data/bdd100k \
OUTPUT_DIR=results/bdd100k_partition_sweep/alpha_0p5_seed41 \
LOG_DIR=logs/bdd100k_partition_sweep/alpha_0p5_seed41 \
ALPHA=0.5 SEED=41 NUM_CLIENTS=20 LOCAL_EPOCHS=20 BATCH_SIZE=32 \
LOCAL_LR=0.001 NUM_WORKERS=8 IMG_SIZE=640 FISHER_MAX_SAMPLES=256 \
FISHER_STEPS=50 FISHER_EVAL_INTERVAL=1 ONESHOT_RHO=1.0 \
FEDFISHER_VARIANT=fedfisher_kfac RUN_FEDFISHER=1 RUN_FEDLPA=1 RUN_DENSE=0 \
bash scripts/run_bdd100k_yolov8s_all_baselines.sh
```

Each setting has its own subdirectory under `results/bdd100k_partition_sweep/` and `logs/bdd100k_partition_sweep/`. Use `QUICK=0` and `DRY_RUN=0` for full runs. Set `DRY_RUN=1` to check the launch commands with an existing data root.

### Local epoch and client sampling sweeps

| Experiment | Launcher | Settings |
| --- | --- | --- |
| Local epochs | [Classification sweep](scripts/run_script_K.sh), [FEMNIST K = 30](scripts/run_script_K2.sh) | K = 10, 70, and 90 for all four classification datasets, with an additional K = 30 run for FEMNIST. |
| Client sampling ratio | [Stream editing sweep](scripts/run_script_rho.sh) | ? = 0.1, 0.3, 0.5, 0.7, and 0.9 for all four classification datasets. For one-shot learning, set `--rho` with `--mode sosa`. |

### Incremental learning and unlearning

The [standalone baselines](baselines/) cover F-SOSA-I/U, Retrain, Fine-tuning, FedEraser, FedRR, and FATS-CU. Batch editing uses `car_changes_0800_results.csv` by default.

**FedEraser on CIFAR-10**

```bash
python -m baselines.baseline_unlearning_federaser --dataset CIFAR10 \
  --model cnn --local_epochs 50 --algs_to_run federaser --mode whole \
  --alpha 0.5 --num_clients 100 --rho 1.0
```

### Membership inference attacks

The [batch editing launcher](scripts/run_script_mia.sh) covers CIFAR-10 and FEMNIST. The [standalone unlearning baselines](baselines/) run the comparison methods. The [FEMNIST baseline launcher](scripts/run_script_baselines.sh) runs FedEraser and FedRR.

### Model editing under a SUMO mobility trace

Stream editing uses the 31 requests in `car_changes_0800_results_stream.csv` by default.

#### Classification datasets

The [classification stream editing launcher](scripts/run_script_stream_editing.sh) runs all four classification datasets with 28 clients.

**CIFAR-10 stream editing**

```bash
python main.py --dataset CIFAR10 --model cnn --local_epochs 50 \
  --algs_to_run fedfisher_kfac --mode whole --alpha 0.5 \
  --num_clients 28 --rho 0.5 --edit_type stream
```

#### BDD100K

The SUMO trace contains 31 editing requests. The run uses 28 clients, seed 41, 20 local epochs, a learning rate of 0.001, α = 0.5, and ρ = 0.5. Model utility is measured by mAP50–95.

```bash
DATA_ROOT=./data/bdd100k/ \
GPU_ID=0 \
bash scripts/run_bdd100k_yolov8s_stream_editing.sh
```

The default output directory is `results/bdd100k_yolov8s_stream_editing/seed41/`. It contains `run.log` and the raw and cumulative results in `work/`.

### Scalability across client populations

The classification benchmarks cover MNIST, SVHN, FEMNIST, and CIFAR-10 with an ImageNet-pretrained ResNet-18 for CIFAR-10. Each population size N ∈ {20, 50, 100, 200, 500} has 15 editing requests. Incremental learning starts with N−15 active clients. Unlearning starts with N. Methods share the request sequence and data partition. MNIST, SVHN, and CIFAR-10 use their official test sets. FEMNIST uses the held-out data of the active writers after each request.

The default seed is 41. Full runs use 50 local epochs. Fine-tuning runs for five epochs at one tenth of the local learning rate. The local learning rate is 0.001 for CIFAR-10 and 0.01 for the other datasets. Retrain, F-SOSA-I/U, and FATS-CU default to ρ = 0.5. FedRR uses AdaHessian from `torch-optimizer`. F-SOSA uses Diag Fisher in these benchmarks and caches local models and Fisher information.

**Full benchmark**

```bash
bash scripts/run_classification_unlearning_scale.sh
bash scripts/run_classification_incremental_scale.sh
```

**Unlearning on MNIST, SVHN, and CIFAR-10**

```bash
GPU_ID=0 \
DATASETS="MNIST SVHN CIFAR10" \
SCALES="20 50 100 200 500" \
METHODS="retrain federaser fedrr fats_cu f_sosa_u" \
QUICK=0 \
RESUME=0 \
bash scripts/run_classification_unlearning_scale.sh
```

**FedRR smoke test**

```bash
GPU_ID=0 \
DATASETS="MNIST" \
SCALES="20" \
METHODS="fedrr" \
QUICK=1 \
RESUME=0 \
bash scripts/run_classification_unlearning_scale.sh
```

The default output roots are `results/classification_unlearning_scale/` and `results/classification_incremental_scale/`.

```text
<OUTPUT_DIR>/<task>/<dataset>/n<scale>/seed<seed>/<method>.events.csv
<OUTPUT_DIR>/<task>/<dataset>/n<scale>/seed<seed>/<method>.json
<OUTPUT_DIR>/<task>/summary_15_requests.csv
<OUTPUT_DIR>/<task>/summary_15_requests.json
```

FedRR logs are written to `logs/classification_unlearning_scale/unlearning/<dataset>/n<scale>/fedrr.log`. The default `RESUME=1` reuses completed results after checking the configuration, partition, protocol, and method. Set `RESUME=0` to rerun a configuration.

#### Metrics

Summary statistics use the 15 post-request evaluations. The initial round is recorded separately under `initial`. Time is reported in seconds, accuracy in percent, and communication in MiB (1,048,576 bytes), including fields with the `_mb` suffix.

| Field | Definition |
| --- | --- |
| `request_count` | Number of editing requests in the summary, fixed at 15. |
| `mean_accuracy_pct`, `std_accuracy_pct` | Mean accuracy and population standard deviation across the 15 post-request evaluations. The standard deviation is measured in percentage points. |
| `mean_parallel_time_seconds`, `sum_parallel_time_seconds` | Mean and total of `serial local training time / max(number of trained clients, 1) + server aggregation time` over the requests. |
| `mean_wall_algorithm_seconds`, `sum_wall_algorithm_seconds` | Mean and total of `serial local training time + server aggregation time` over the requests. |
| `mean_communication_mb`, `sum_communication_mb` | Mean and total communication payload over the requests. |
| `no_op_requests` | Requests that leave the F-SOSA subsample unchanged. These requests contribute zero algorithm time and communication, and their accuracy is included. |

Algorithm time excludes data preparation, the initial round, post-request evaluation, and process and logging overhead. It includes F-SOSA validation used to select the server aggregate, algorithm cache I/O, and FedEraser calibration. Time-cost savings are reported as `100 × (1 − method mean parallel time / Retrain mean parallel time)` and normalized communication as `method mean communication / Retrain mean communication`.

For a communicating round, let M denote the FP32 model payload and P the number of selected clients. Retrain, FedEraser, FedRR, and FATS-CU use `(P + 1) × M`. Fine-tuning uses `3 × M` for a unicast download, an upload, and a broadcast. F-SOSA-I/U uses `M + P × (FP16 model + FP16 Diag Fisher)`.

## Communication reports

```bash
bash scripts/run_fsosa_communication_costs.sh
bash scripts/run_bdd100k_yolov8s_stream_editing_cost_only.sh
bash scripts/run_bdd100k_cifar10_stream_editing_communication_details.sh
```

| Launcher | Report | Default output directory |
| --- | --- | --- |
| `run_fsosa_communication_costs.sh` | Per-round selected and unselected client costs (Table VII) | `results/fsosa_communication_costs/` |
| `run_bdd100k_yolov8s_stream_editing_cost_only.sh` | Communication simulation for the 31 BDD100K editing requests | `results/bdd100k_yolov8s_stream_editing_cost_only/seed41/` |
| `run_bdd100k_cifar10_stream_editing_communication_details.sh` | Per-round breakdowns for five datasets in CSV, JSON, and LaTeX | `results/bdd100k_cifar10_stream_editing_communication_details/seed41/` |

Each communicating round charges one shared server broadcast to all active clients and the uploads from participating clients. The scripts run on CPU. The detailed report defaults to a simulation using the request trace and seed. For exact replay of a classification run, set `<DATASET>_REFERENCE_FSOSA_RESULTS_FILE` and `<DATASET>_REFERENCE_MAIN_LOG_FILE` to the raw result TXT file and terminal log from the same run. Supported dataset prefixes are `MNIST`, `SVHN`, `CIFAR10`, and `FEMNIST`.

## Reproducibility notes

| Setting | Current implementation |
| --- | --- |
| FEMNIST writer sampling | The [legacy loader](dataset_femnist.py#L60) samples 50% of writers after filtering. The main paper reports 10%. The scale benchmarks use a separate native-writer loader. |
| FedLPA on FEMNIST | The [legacy local loader](FedLPA/utils.py#L373) selects the MNIST loader. Reproducing this comparison requires a loader correction. |
| BDD100K SGD momentum | The launch configuration uses 0.937. The appendix reports 0.9. |
| Communication results | The current single-broadcast accounting differs from the historical communication ratios in Table VI. Exact per-round values for Tables VIII–XII require the corresponding run records. |

Training metrics and timing depend on the data, software environment, and hardware.

## Citation

```bibtex
@article{tao2026oneshot,
  title   = {One-Shot Federated Model Editing for Device Dynamics at the Edge},
  author  = {Tao, Youming and Yin, Weijun and Xie, Huanyi and Yao, Yanqing and
             Yu, Dongxiao and Cheng, Xiuzhen and Wang, Di and Dressler, Falko},
  journal = {IEEE Transactions on Networking},
  volume  = {34},
  pages   = {8173--8188},
  year    = {2026},
  doi     = {10.1109/TON.2026.3745736}
}
```

## License

The project-authored code is licensed under Apache-2.0. [Apache License 2.0](LICENSE.md)

Third-party components retain their respective terms. The bundled mblearn code is distributed under GPLv3. [mblearn license](mblearn/LICENSE)
