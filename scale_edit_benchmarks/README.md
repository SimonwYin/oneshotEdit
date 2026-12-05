# Classification editing scale benchmarks

This additive runner compares classification editing methods without importing
or changing the legacy executable baseline modules.

## Protocol

- datasets: MNIST (`alpha=0.5`, `mnistcnn`), SVHN (`alpha=0.5`, `cnn`),
  FEMNIST (`nistcnn`), and CIFAR10 (`alpha=0.5`, ImageNet-pretrained
  `resnet18_pretrained`);
- scales: 20, 50, 100, 200, and 500 total clients;
- unlearning starts with all `N` clients and applies 15 unique exits;
- incremental learning starts with `N-15` clients and applies the 15 held-out
  unique entries, reaching `N` after the final request;
- every `rho` is the direct selected fraction of the current active set. There
  is no second `e_rho` edge-sampling layer; this is necessary for `N=20` to
  admit/remove 15 unique clients and is identical for methods sharing a rho;
- Retrain and F-SOSA-I/U both default to `rho=0.5`. Retrain redraws the
  requested-size subsample and reruns all selected local training from the
  shared initial model after every request, whereas F-SOSA maintains its
  subsample and reuses cached one-shot client artifacts;
- every method reads the same persisted request manifest and the same
  deterministic data partition;
- every aggregation uses uniform client weights and every method uses the same
  optimizer/augmentation settings for equivalent local SGD work;
- FEMNIST samples native LEAF writers directly: one writer is one client. It
  never merges writers to synthesize a requested client count;
- MNIST/SVHN/CIFAR10 use the fixed official test set. FEMNIST uses the same
  concatenated held-out data of the currently active native writers for every
  method at a given request;
- classification accuracy is reported in percent;
- each reported mean is the arithmetic mean of the 15 post-request rows. The
  initial model is excluded.

The formal-run defaults use 50 local epochs for the initial round and every
selected-client retraining round. Fine-tuning uses 5 epochs on each newly
entered client. Fine-tuning always uses one tenth of the corresponding local
learning rate. Therefore CIFAR10/ResNet18-pretrained uses local LR `0.001` and
fine-tuning LR `0.0001`; MNIST, SVHN, and FEMNIST use local LR `0.01` and
fine-tuning LR `0.001`.
`QUICK=1` overrides both epoch settings to one epoch for smoke tests.

F-SOSA-I/U uses the Diag Fisher representation. Its 16-bit model/Fisher cache
is kept on disk and promoted to FP32 for aggregation; the current uniform
probability is applied at use time, avoiding stale cached weights after a
client enters or exits. This avoids retaining hundreds of ResNet K-FAC objects
on GPU. Before training, the runner estimates the worst-case artifact cache,
requires 25% free-space headroom, prints the estimate, and fails early if the
output filesystem is too small. At `N=500`, CIFAR10/ResNet18-pretrained F-SOSA should
still be expected to require roughly 11--12 GiB of temporary artifacts.
FedEraser keeps only the 15 scheduled exit-client vectors plus one running
survivor sum, reducing its corresponding cache to well below 1 GiB.

`fats_cu` intentionally matches the executable baseline already present in
this repository: every request retrains the rho-subsample from the shared
initial model and applies FedAvg. The old file's cache-reuse path is commented
out, so unexecuted comments are not presented as part of the measured method.

## Run

```bash
pip install -r scale_edit_benchmarks/requirements.txt
bash scripts/run_classification_unlearning_scale.sh
bash scripts/run_classification_incremental_scale.sh
```

Useful overrides:

```bash
GPU_ID=0 SCALES="20 50" DATASETS="MNIST CIFAR10" \
METHODS="retrain f_sosa_u" LOCAL_EPOCHS=50 \
bash scripts/run_classification_unlearning_scale.sh

GPU_ID=1 SCALES="20" DATASETS="FEMNIST" QUICK=1 \
bash scripts/run_classification_incremental_scale.sh
```

`LOCAL_LR` remains a global override. Dataset-specific overrides are also
available as `CIFAR10_LOCAL_LR` and `FEMNIST_LOCAL_LR`. The launcher derives
the Fine-tuning LR from the effective dataset-specific local LR by dividing it
by ten.

`RESUME=1` is the default and skips an existing per-method JSON only after its
configuration, partition hash, protocol hash, and method have all matched.
Use a new output directory or set `RESUME=0` to rerun. FedRR defaults to its historical
AdaHessian optimizer and needs `torch-optimizer`; `FEDRR_OPTIMIZER=sgd` is an
explicit ablation.

## Outputs

Each communicating round counts one shared FP32 model broadcast plus the
method's client uploads. Fine-tuning also counts the point-to-point transfer
of the model to and from the entrant. A skipped F-SOSA edit costs zero.
The summary command reads older result files using their saved client counts
and recompiles communication totals without rerunning training.
Resuming a verified old job also refreshes its per-method JSON and event CSV.

Per-method results are stored under:

```text
<OUTPUT_DIR>/<task>/<dataset>/n<scale>/seed<seed>/<method>.json
<OUTPUT_DIR>/<task>/<dataset>/n<scale>/seed<seed>/<method>.events.csv
```

Shared manifests are stored under `<OUTPUT_DIR>/<task>/protocols/`. The final
tables requested for the paper are:

```text
<OUTPUT_DIR>/<task>/summary_15_requests.csv
<OUTPUT_DIR>/<task>/summary_15_requests.json
```

Each table includes mean accuracy, mean ideal-parallel time, mean measured
serial wall-algorithm time, mean communication, totals, and the protocol and
partition hashes. Post-request held-out evaluation is recorded separately and
excluded from all methods' algorithm-time values. F-SOSA's server-validation
passes select its aggregate, so they are algorithm work and remain inside its
server aggregation time, as in the legacy FedFisher path.

The complete default sweep is deliberately expensive, especially Retrain and
FedRR at 500 clients. Run `QUICK=1 SCALES="20"` first, then use `METHODS`,
`DATASETS`, and `SCALES` to schedule full jobs across GPUs.
