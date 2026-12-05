# -*- coding: utf-8 -*-
'''
Author: xmasker
Date: 2025-04-24 22:17:54
'''
'''
Author: xmasker
Date: 2025-04-24 22:17:54
'''
import numpy as np
import random
import copy
import argparse
import csv
import torch
from torchvision import datasets, transforms
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torch import nn, autograd
from torch.utils.data import DataLoader, Dataset, TensorDataset, ConcatDataset
import re
import time
import json
import os
import gc
from data import get_dataset
from dataset_femnist import process_leaf_femnist
from models import get_model
from train_model import LocalUpdate
from run_one_shot_algs import get_one_shot_model
from utils.compute_accuracy import test_img
import logging
from utils.util import str_to_bool, calculate_list_size, get_model_size, get_item_size, get_F_kfac_list_size, mia_attack, output_result
from utils.editing import apply_atomic_subsample_edit, scale_cached_fisher

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


def _progress(iterable, **kwargs):
    if tqdm is None:
        return iterable
    return tqdm(iterable, dynamic_ncols=True, ascii=True, **kwargs)




def _add_model_broadcast(upload_mib, model_vector):
    """Charge one shared FP32 broadcast in addition to the client uploads."""
    return upload_mib + model_vector.numel() * 32 / (8 * 1024 * 1024)


def _offload_completed_bdd100k_client(args, model_vector, model,
                                      fisher_kfac, fisher_diag):
    """Release completed BDD100K client artifacts from CUDA before next client."""
    if (args.get('dataset') != 'BDD100K' or
            args.get('current_alg') not in {
                'fedavg', 'fedfisher_diag',
                'fedfisher_kfac', 'dense'}):
        return model_vector, model, fisher_kfac, fisher_diag

    from utils.yolo_fisher import (
        add_bdd100k_memory_management_time,
        offload_yolo_client_artifacts,
    )

    started = time.perf_counter()
    result = offload_yolo_client_artifacts(
        model, model_vector, fisher_kfac, fisher_diag)
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
        allocated_mb = torch.cuda.memory_allocated() / (1024 * 1024)
        reserved_mb = torch.cuda.memory_reserved() / (1024 * 1024)
        print(f'[BDD100K CUDA memory] retained after client offload: '
              f'allocated={allocated_mb:.1f} MB reserved={reserved_mb:.1f} MB')
    add_bdd100k_memory_management_time(
        args, time.perf_counter() - started)
    return result


def _experiment_time(args):
    """Wall time excluding BDD100K memory and diagnostic instrumentation."""
    return (time.time() -
            float(args.get('_bdd100k_memory_management_time', 0.0)) -
            float(args.get('_bdd100k_diagnostic_time', 0.0)))


def _build_server_validation_dataset(dataset_name, selected_datasets,
                                     combined_dataset, sample_count=500,
                                     heldout_dataset=None):
    """Build the server subset after client selection.

    BDD100K model selection uses an independent subset of the official
    validation split. It must not reuse any selected client's training frames.
    """
    if dataset_name == 'BDD100K':
        if heldout_dataset is None:
            raise ValueError(
                'BDD100K server validation requires an independent held-out '
                'subset of the official validation data.')
        print('[BDD100K server validation] using independent official-val '
              f'subset (samples={len(heldout_dataset)})')
        return heldout_dataset

    indices = np.random.choice(len(combined_dataset), int(sample_count))
    return torch.utils.data.Subset(combined_dataset, indices)

def _validate_edit_client_ids(edit_requests, num_clients, source_file):
    invalid = []
    for row_idx, request in enumerate(edit_requests, start=1):
        for field in ('entered', 'exited'):
            for raw_id in request.get(field, []):
                client_id = int(raw_id)
                if client_id < 0 or client_id >= num_clients:
                    invalid.append((row_idx, request.get('timestamp'), field, client_id))
    if invalid:
        preview = ', '.join(
            f"row={row}, time={ts}, {field}={client_id}"
            for row, ts, field, client_id in invalid[:10]
        )
        max_id = max(item[3] for item in invalid)
        raise ValueError(
            f"Edit CSV {source_file} contains client IDs outside the configured "
            f"range [0, {num_clients - 1}]. Invalid entries: {preview}. "
            f"Use --num_clients at least {max_id + 1}, or remap/edit the CSV "
            "so every entered/exited ID is a valid client index."
        )

# # logging file
# logging file
logger = logging.getLogger("One-shot Federated Model Editing")
logging.basicConfig(level=logging.INFO,
                    filename='output.log',  # Logging file.
                    filemode='w',  # Use write mode to reset the log on each run.
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S')

# logging.info("This is a test log message.")

parser = argparse.ArgumentParser()


parser.add_argument('--dataset', type=str, choices=['MNIST', 'CIFAR10', 'FeMNIST', 'SVHN', 'BDD100K'], default='CIFAR10',
                    help="Paper dataset")
parser.add_argument('--algs_to_run', nargs = '+', type=str, required=True)
parser.add_argument('--mode', type=str, default='sosa', choices=['no', 'sosa', 'whole'], help="Not SOSA, SOSA or SOSA&ILUL mode")
# parser.add_argument('--alg', type=str, choices=['kfac', 'diag'], default='kfac', required=True, help="choose from {kfac, diag}")
parser.add_argument('--seed', type=int, required=False, default = 41)
parser.add_argument('--model', type=str,
                    choices=['mnistcnn', 'cnn', 'nistcnn', 'resnet18_pretrained', 'yolov8s'],
                    default='cnn', help="Paper model architecture")
parser.add_argument('--num_clients', type=int, default=28,
                    help="number of clients (femnist: 28/41)")
parser.add_argument('--batch_size', type=int, default=64,
                    help="batch size for each client")
parser.add_argument('--local_epochs', type=int, default=None,
                    help="number of local epochs (default: 50 for BDD100K, 30 for other datasets)")
# parser.add_argument('--iid', type=str_to_bool, default=True,
#                     help="whether to use IID partition")
parser.add_argument('--lr', type=float, default=None,
                    help="local learning rate (default: 0.001 for BDD100K, 0.01 otherwise)")
parser.add_argument('--alpha', type=float, default=0.5,
                    help="Dirichlet alpha for non-IID data splitting")
parser.add_argument('--rho', type=float, default=0.5,
                    help="fraction of clients to participate in each round")
parser.add_argument('--edit_type', type=str, default="batch", choices=['batch', 'stream'],
                    help="car information edit type")
parser.add_argument('--edit_requests_file', type=str, default=None,
                    help="Optional editing request CSV. Defaults to the existing batch/stream CSV files.")
parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help="cuda or cpu")
parser.add_argument('--img_size', type=int, default=640,
                    help="Input image size for YOLO model (default 640)")
parser.add_argument('--dataroot', type=str, default=None,
                    help="BDD100K root (default: ./data/bdd100k).")
parser.add_argument('--cls_weight_power', type=float, default=1.0,
                    help="Power for inverse-frequency class weights (1.0=full, 0.5=sqrt, 0=disable)")
parser.add_argument('--fisher_steps', type=int, default=None,
                    help="Global FedFisher optimization steps. Default: 2000.")
parser.add_argument('--fisher_eval_interval', type=int, default=None,
                    help="Validation interval during global FedFisher optimization. Use 0 to disable intermediate validation.")
parser.add_argument('--focal_gamma', type=float, default=None,
                    help="BDD100K classification focal exponent. Default: 0 (BCE).")
parser.add_argument('--yolo_kfac_lr', type=float, default=0.001,
                    help="BDD100K YOLO only: server-side FedFisher KFAC learning rate.")
parser.add_argument('--yolo_kfac_damping', type=float, default=1e-6,
                    help="BDD100K YOLO only: server-side KFAC denominator damping.")
parser.add_argument('--bdd100k_min_samples_per_client', type=int, default=50,
                    help="BDD100K only: minimum train frames assigned to each Dirichlet client.")
parser.add_argument('--bdd100k_partition', type=str, default='multilabel_domain',
                    choices=['multilabel_domain', 'primary'],
                    help="BDD100K only: detection-aware multi-label/domain partition or legacy dominant-class partition.")
parser.add_argument('--bdd100k_fisher_max_samples', type=int, default=256,
                    help="BDD100K YOLO only: deterministic images per client used for empirical Fisher.")
parser.add_argument('--bdd100k_fisher_batch_size', type=int, default=1,
                    help="BDD100K YOLO only: must be 1 for strict per-image empirical Fisher E[g_i^2].")
parser.add_argument('--bdd100k_fisher_normalization', type=str, default='mean_diag',
                    choices=['mean_diag', 'none'],
                    help="BDD100K YOLO only: normalize each client Fisher to unit mean diagonal while preserving curvature shape.")
parser.add_argument('--bdd100k_fisher_diagnostics', type=str_to_bool, default=True,
                    help="BDD100K YOLO only: report client Fisher diversity diagnostics outside timed cost.")
parser.add_argument('--bdd100k_max_train_samples', type=int, default=None,
                    help="BDD100K only: optional global training-frame cap for smoke tests.")
parser.add_argument('--bdd100k_max_val_samples', type=int, default=None,
                    help="BDD100K only: optional validation-frame cap for smoke tests.")
parser.add_argument('--bdd100k_server_val_samples', type=int, default=500,
                    help="BDD100K only: official validation frames reserved for server-side Fisher model selection; the remainder is used only for final evaluation.")
parser.add_argument('--bdd100k_num_workers', type=int, default=4,
                    help="BDD100K only: DataLoader worker processes for disk-backed images.")
parser.add_argument('--bdd100k_use_class_weights', type=str_to_bool, default=False,
                    help="BDD100K only: enable inverse-frequency class weights as an ablation. Default False follows the standard YOLOv8 detection loss.")
parser.add_argument('--bdd100k_momentum', type=float, default=0.937,
                    help="BDD100K only: SGD momentum following the YOLO BDD100K recipe.")
parser.add_argument('--bdd100k_weight_decay', type=float, default=5e-4,
                    help="BDD100K only: base weight decay before nominal-batch scaling.")
parser.add_argument('--bdd100k_nominal_batch_size', type=int, default=64,
                    help="BDD100K only: effective batch size implemented with gradient accumulation.")
parser.add_argument('--bdd100k_warmup_epochs', type=float, default=3.0,
                    help="BDD100K only: optimizer warmup duration in local epochs.")
parser.add_argument('--bdd100k_lr_final_factor', type=float, default=0.1,
                    help="BDD100K only: final cosine learning-rate factor.")
parser.add_argument('--bdd100k_amp', type=str_to_bool, default=True,
                    help="BDD100K only: use CUDA automatic mixed precision for local updates.")
parser.add_argument('--bdd100k_mosaic_prob', type=float, default=1.0,
                    help="BDD100K only: probability of four-image YOLO-style mosaic augmentation.")
parser.add_argument('--bdd100k_eval_conf_thr', type=float, default=0.001,
                    help="BDD100K only: Ultralytics validation confidence threshold.")
parser.add_argument('--bdd100k_eval_nms_iou_thr', type=float, default=0.7,
                    help="BDD100K only: Ultralytics validation NMS IoU threshold.")
parser.add_argument('--bdd100k_eval_max_det', type=int, default=300,
                    help="BDD100K only: maximum detections per image during evaluation.")


parser = parser.parse_args()
seed = parser.seed
dataset = parser.dataset
model_name = parser.model
algs_to_run = parser.algs_to_run
# alg = parser.alg
local_epochs = (parser.local_epochs if parser.local_epochs is not None
                else (50 if dataset == 'BDD100K' else 30))
alpha = parser.alpha
num_clients = parser.num_clients
mode = parser.mode
rho = parser.rho
edit_type = parser.edit_type
lr = (parser.lr if parser.lr is not None
      else (0.001 if dataset == 'BDD100K' else 0.01))
print_every_test = 1
print_every_train = 1



filename = "one_shot_results_"+parser.mode+"_"+str(seed)+"_"+dataset+"_"+model_name+"_"+"_"+str(local_epochs)
filename_csv = filename + ".csv"


if (dataset == 'FeMNIST'):
    n_c = 62
elif (dataset == 'BDD100K'):
    n_c = 10
else: n_c = 10

dict_results = {}


def _store_nuscenes_metrics(prefix, metrics, dict_results):
    if not metrics:
        return
    for key, value in metrics.items():
        if key in ['Backend', 'Dataset', 'ResultPath', 'SummaryPath', 'EvalTextPath',
                   'PredictionDiagnosticsPath', 'EvalSet']:
            dict_results[f'{prefix}_{key}'] = value
        elif isinstance(value, (int, float, np.integer, np.floating)):
            dict_results[f'{prefix}_{key}'] = float(value)






for alg in algs_to_run:

    print ("Running algorithm", alg)

    ### Default parameters
    args={
    "bs":parser.batch_size,
    "local_epochs":local_epochs,
    "device":'cuda',
    "num_clients": num_clients,
    "augmentation": False,
    "eta": lr,
    "dataset":dataset,
    "model":model_name,
    "current_alg": alg,
    "n_c":n_c,
    "mode":mode,
    "rho":rho,
    "edit_type":edit_type,
    "edit_requests_file": parser.edit_requests_file,
    "fisher_steps": parser.fisher_steps,
    "fisher_eval_interval": parser.fisher_eval_interval,
    "yolo_kfac_lr": parser.yolo_kfac_lr,
    "yolo_kfac_damping": parser.yolo_kfac_damping,
    "bdd100k_min_samples_per_client": parser.bdd100k_min_samples_per_client,
    "bdd100k_partition": parser.bdd100k_partition,
    "bdd100k_fisher_max_samples": parser.bdd100k_fisher_max_samples,
    "bdd100k_fisher_batch_size": parser.bdd100k_fisher_batch_size,
    "bdd100k_fisher_normalization": parser.bdd100k_fisher_normalization,
    "bdd100k_fisher_diagnostics": parser.bdd100k_fisher_diagnostics,
    "bdd100k_server_val_samples": parser.bdd100k_server_val_samples,
    "detection_num_workers": (parser.bdd100k_num_workers
                               if dataset == 'BDD100K' else 0),
    "yolo_official_detection_loss": dataset == 'BDD100K',
    "bdd100k_momentum": parser.bdd100k_momentum,
    "bdd100k_weight_decay": parser.bdd100k_weight_decay,
    "bdd100k_nominal_batch_size": parser.bdd100k_nominal_batch_size,
    "bdd100k_warmup_epochs": parser.bdd100k_warmup_epochs,
    "bdd100k_lr_final_factor": parser.bdd100k_lr_final_factor,
    "bdd100k_amp": parser.bdd100k_amp,
    "bdd100k_eval_conf_thr": parser.bdd100k_eval_conf_thr,
    "bdd100k_eval_nms_iou_thr": parser.bdd100k_eval_nms_iou_thr,
    "bdd100k_eval_max_det": parser.bdd100k_eval_max_det,
    "dataroot": parser.dataroot,
    }



    np.random.seed(seed)
    random.seed(seed)
    server_validation_dataset = None
    if dataset in ['MNIST', 'CIFAR10', 'SVHN']:
        dataset_train, dataset_train_global, dataset_test_global, net_cls_counts = get_dataset(dataset, num_clients, n_c, alpha, False)
        test_loader = DataLoader(dataset_test_global, batch_size=len(dataset_test_global))

        # ind = np.random.choice(len(dataset_train_global), 500)
        # dataset_val = torch.utils.data.Subset(dataset_train_global, ind)

    elif dataset == 'BDD100K':
        if not args['model'].lower().startswith('yolov8'):
            raise ValueError('BDD100K currently requires a yolov8n/s/m/l/x model.')
        from data_bdd100k import (
            BDD100K_DETECTION_CLASSES,
            BDD100K_DETECTION_NUM_CLASSES,
            _compute_class_weights,
            bdd100k_detection_collate_fn,
            get_bdd100k_detection_data,
            split_bdd100k_validation_dataset,
        )
        n_c = BDD100K_DETECTION_NUM_CLASSES
        args['n_c'] = n_c
        args['img_size'] = parser.img_size
        # Standard YOLOv8 uses BCE classification for BDD100K. Focal loss is
        # retained only as an explicit experiment through --focal_gamma.
        args['focal_gamma'] = (parser.focal_gamma
                               if parser.focal_gamma is not None
                               else 0.0)
        args['detection_class_names'] = list(BDD100K_DETECTION_CLASSES)
        args['detection_dataset_name'] = 'BDD100K'
        (dataset_train, dataset_train_global, dataset_test_global,
         net_cls_counts, class_weights_tensor,
         global_cls_counts) = get_bdd100k_detection_data(
            n_client=num_clients,
            alpha=alpha,
            dataroot=parser.dataroot,
            img_size=parser.img_size,
            min_samples_per_client=parser.bdd100k_min_samples_per_client,
            max_train_samples=parser.bdd100k_max_train_samples,
            max_val_samples=parser.bdd100k_max_val_samples,
            mosaic_prob=parser.bdd100k_mosaic_prob,
            partition=parser.bdd100k_partition,
        )
        server_validation_dataset, dataset_test_global = \
            split_bdd100k_validation_dataset(
                dataset_test_global,
                sample_count=parser.bdd100k_server_val_samples,
                seed=seed,
            )
        print('[main] BDD100K official validation split: '
              f'server={len(server_validation_dataset)} '
              f'final-test={len(dataset_test_global)} seed={seed}')
        if (parser.bdd100k_use_class_weights and
                parser.cls_weight_power > 0):
            class_weights_tensor = _compute_class_weights(
                global_cls_counts, power=parser.cls_weight_power, norm=True)
            print(f'[main] BDD100K class weights '
                  f'(power={parser.cls_weight_power}): '
                  f'{class_weights_tensor.tolist()}')
        else:
            class_weights_tensor = None
            print('[main] BDD100K class weighting disabled. Use '
                  '--bdd100k_use_class_weights True for ablations.')
        args['class_weights'] = class_weights_tensor
        test_loader = DataLoader(
            dataset_test_global, batch_size=parser.batch_size,
            collate_fn=bdd100k_detection_collate_fn,
            num_workers=parser.bdd100k_num_workers,
            pin_memory=True,
        )
        args['augmentation'] = True

    elif dataset == 'FeMNIST':
        dataset_train_all, dataset_test_all, net_cls_counts = process_leaf_femnist('./data/FeMNIST', num_clients=args['num_clients'])
        dataset_train = dataset_train_all[:args['num_clients']]
        dataset_test = dataset_test_all[:args['num_clients']]
        dataset_train_global, dataset_test_global = ConcatDataset(dataset_train), ConcatDataset(dataset_test)
        test_loader = DataLoader(dataset_test_global, batch_size=len(dataset_test_global))

        # ind = np.random.choice(len(dataset_train_global), 500)
        # dataset_val = torch.utils.data.Subset(dataset_train_global, ind)



    if args['model'].lower().startswith('yolov8'):
        if parser.yolo_kfac_lr <= 0:
            raise ValueError('--yolo_kfac_lr must be positive.')
        if parser.yolo_kfac_damping <= 0:
            raise ValueError('--yolo_kfac_damping must be positive.')
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    net_glob_org = get_model(args['model'], args['n_c'], bias=False).to(args['device'])


    M_clients = args['num_clients']
    print ("Number of clients", M_clients)
    all_clients_idx = list(range(M_clients))


    if parser.mode == 'no':
        clients_edge_idx = all_clients_idx
        selected_clients_idx = [i for i in range(M_clients)]    # All clients participate without SOSA down-sampling.
        P_clients = M_clients     # Number of participating clients.

    else:
        if parser.mode == 'sosa':
            clients_edge_idx = all_clients_idx
            M_clients = len(clients_edge_idx)

        elif parser.mode in ('whole', 'retrain'):           # 闁哄鍎戠粻鎺旀閻樺弬鐔煎焺閸愩劎褰查梺缁橆焾閸╂牠鍩€椤戞寧顦风紒妤€鎳橀弻宀勫炊閵娧冾棊闁诲骸绠嶉崹娲春濞戞氨鍗氭い鏍ㄨ壘濡ê鈽夐幘宕囧嚬缂佹梹娼欓埢搴ㄥ焺閸愶絽浜剧憸鎴炵閸儲鐒介柨鏇楀亾妞ゆ帞鍠愮粙濠囨偐鏉堚晝鎳嶉梺鍛婅壘濞寸兘鎮芥繝姘珘濠靛顨宒el edit
            # Read csv to load car stream/batch information
            if parser.edit_requests_file:
                filename = parser.edit_requests_file
            elif args["edit_type"] == "batch":
                filename = "car_changes_0800_results.csv"
            elif args["edit_type"] == "stream":
                filename = "car_changes_0800_results_stream.csv"
            edit_requests = []
            pattern = re.compile(r'\d+')
            with open(filename, mode='r', encoding='utf-8') as file:
                csv_reader = csv.reader(file)
                next(csv_reader)  # skip header
                for row in csv_reader:
                    time_stamp = row[0]
                    entered = pattern.findall(row[1]) if row[1] else []
                    exited = pattern.findall(row[2]) if row[2] else []
                    edit_requests.append({
                        'timestamp': time_stamp,
                        'entered': entered,
                        'exited': exited
                    })
            _validate_edit_client_ids(edit_requests, args['num_clients'], filename)
            clients_edge_idx = [int(item) for item in edit_requests[0]['entered']]     # Initial active edge clients come from the first edit request.
            M_clients = len(clients_edge_idx)

        P_clients = max(1, int(args['rho'] * M_clients))    # Number of clients sampled for aggregation.
        selected_clients_idx = random.sample(clients_edge_idx, P_clients)    # Sample participating clients from the active edge set.

    dataset_train_selected = [dataset_train[i] for i in selected_clients_idx]
    dataset_train_global = ConcatDataset(dataset_train_selected)
    dataset_val = _build_server_validation_dataset(
        dataset, dataset_train_selected, dataset_train_global,
        heldout_dataset=server_validation_dataset)



    ### Computing weights of the local models proportional to datasize (aligned with FedLPA)
    # total_data_points = sum([len(dataset_train[i]) for i in selected_clients_idx])
    p = np.zeros((args['num_clients']))
    # for i in selected_clients_idx:
    #     p[i] = len(dataset_train[i]) / total_data_points
    for i in range(len(p)):
        p[i] = 1/P_clients


    local_model_accs = []
    local_model_loss = []
    flag_list = [False for i in range(args['num_clients'])]
    d = parameters_to_vector(net_glob_org.parameters()).numel()
    net_glob = copy.deepcopy(net_glob_org)
    initial_vector = parameters_to_vector(net_glob.parameters())


    if dataset == 'CIFAR10':
        args['augmentation'] = True


    # Result containers for SOSA editing and retrain comparisons.
    sosa_ilul_edit_results_list = []
    retrain_edit_results_list = []


    ########################### One-shot FL or SOSA ################################

    logger.info(f"********************* One-shot FL or SOSA *************************")

    F_kfac_list = []
    F_diag_list = []
    model_vectors = []
    models = []
    F_kfac_dict = {}
    F_diag_dict = {}
    fisher_weight_dict = {}
    model_vectors_dict = {}
    models_dict = {}
    train_loss = []

    print(f"Selected clients for SOSA: {selected_clients_idx}")
    logger.info(f"Selected clients for SOSA: {selected_clients_idx}")

    oneshot_t1 = _experiment_time(args)
    requires_fisher = alg in {
        'fedfisher_diag', 'fedfisher_kfac'}

    for i in _progress(selected_clients_idx, desc='Local clients', unit='client'):

        print("Training Local Model ", i)

        net_glob.train()
        local = LocalUpdate(args, dataset_train[i])
        model_vector, model, F_kfac, F_diag, training_loss = (
            local.train_and_compute_fisher(
                copy.deepcopy(net_glob), args['n_c'],
                compute_fisher=requires_fisher))
        train_loss.append(training_loss)
        flag_list[i] = True          # 闁荤姳绶ょ槐鏇㈡偩缂佹ɑ浜ら柛銉戝嫬鈧敻鎮樿箛姘跺摵闁绘牭绲块幏瀣箯瀹€鈧粻鐟扳槈閹垮啩绨绘い鎾崇秺楠炲顦版惔顔荤磽
        model_vectors.append(model_vector)
        models.append(model)
        model_vectors_dict[i] = model_vector
        models_dict[i] = model
        args['nuscenes_metrics'] = {}
        test_acc, test_loss = test_img(model, dataset_test_global,args)
        local_nusc = args.get('nuscenes_metrics', {})
        print(f"Local Model {i}   Test Acc. {test_acc}   Test Loss. {test_loss}")
        logger.info(f"Local Model {i}   Test Acc. {test_acc}   Test Loss. {test_loss}")
        if local_nusc:
            print(f"  -> BDD100K Ultralytics/COCO: "
                  f"mAP50={local_nusc.get('mAP50', 0):.2f}%  "
                  f"mAP50-95={local_nusc.get('mAP50-95', 0):.2f}%  "
                  f"mAP75={local_nusc.get('mAP75', 0):.2f}%  "
                  f"P={local_nusc.get('Precision', 0):.2f}%  "
                  f"R={local_nusc.get('Recall', 0):.2f}%")
        local_prefix = f"{alg}_local_client_{i}"
        dict_results[f'{local_prefix}_test_acc_{seed}_'] = test_acc
        dict_results[f'{local_prefix}_test_loss_{seed}_'] = test_loss
        _store_nuscenes_metrics(local_prefix, local_nusc, dict_results)
        local_model_accs.append(test_acc.flatten()[0])
        local_model_loss.append(test_loss)

        ### Multiplying Fisher information with the current client weight
        if requires_fisher:
            F_kfac, F_diag = scale_cached_fisher(
                F_kfac, F_diag, old_weight=1.0, new_weight=p[i])
        model_vector, model, F_kfac, F_diag = \
            _offload_completed_bdd100k_client(
                args, model_vector, model, F_kfac, F_diag)
        if dataset == 'BDD100K':
            del local
        model_vectors[-1] = model_vector
        models[-1] = model
        model_vectors_dict[i] = model_vector
        models_dict[i] = model
        if requires_fisher:
            F_kfac_list.append(F_kfac)
            F_diag_list.append(F_diag)
            F_kfac_dict[i] = F_kfac
            F_diag_dict[i] = F_diag
            fisher_weight_dict[i] = p[i]

    oneshot_t2 = _experiment_time(args)

    net_glob, upload_comm = get_one_shot_model(
        alg, d, P_clients, p, args, net_glob, models, model_vectors,
        F_kfac_list, F_diag_list, dataset_val, dataset_train, dataset_train_global,
        dataset_test_global, filename, net_cls_counts, logger)

    # This is the model reused by every edit request whose coupled participant
    # set does not change. Keep it initialized for every supported algorithm.
    net_glob_last = copy.deepcopy(net_glob)

    oneshot_t3 = _experiment_time(args)

    print(f"Single model communication cost: {model_vectors[0].numel() * 32 / (8*1024*1024)} MB")
    logging.info(f"Single model communication cost: {model_vectors[0].numel() * 32 / (8*1024*1024)} MB")

    train_loss = np.mean(train_loss)
    args['nuscenes_metrics'] = {}
    test_acc, test_loss = test_img(net_glob, dataset_test_global,args)
    print(f"Alg. {alg}, Mode. {args['mode']}, Train Loss. {float(train_loss):.4f}, Test Acc. {float(test_acc):.4f}, Test Loss. {float(test_loss):.4f}")
    logger.info(f"Alg. {alg}, Mode. {parser.mode}, Train Loss. {float(train_loss):.4f}, Test Acc. {float(test_acc):.4f}, Test Loss. {float(test_loss):.4f}")
    dict_results[alg + '_test_loss_'+str(seed)+"_"] = test_loss
    dict_results[alg + '_test_acc_' +str(seed)+"_"] = test_acc

    # Log nuScenes-specific detection metrics if available
    nuscenes_metrics = args.get('nuscenes_metrics', {})
    if nuscenes_metrics:
        print(f"  BDD100K Ultralytics/COCO Detection -> "
              f"mAP50: {nuscenes_metrics.get('mAP50', 0):.2f}%  "
              f"mAP50-95: {nuscenes_metrics.get('mAP50-95', 0):.2f}%  "
              f"mAP75: {nuscenes_metrics.get('mAP75', 0):.2f}%  "
              f"Precision: {nuscenes_metrics.get('Precision', 0):.2f}%  "
              f"Recall: {nuscenes_metrics.get('Recall', 0):.2f}%  "
              f"F1: {nuscenes_metrics.get('F1', 0):.2f}%")
        logger.info(
            f"BDD100K Ultralytics/COCO Detection -> "
            f"mAP50: {nuscenes_metrics.get('mAP50', 0):.2f}%  "
            f"mAP50-95: {nuscenes_metrics.get('mAP50-95', 0):.2f}%  "
            f"mAP75: {nuscenes_metrics.get('mAP75', 0):.2f}%  "
            f"Precision: {nuscenes_metrics.get('Precision', 0):.2f}%  "
            f"Recall: {nuscenes_metrics.get('Recall', 0):.2f}%  "
            f"F1: {nuscenes_metrics.get('F1', 0):.2f}%")
        dict_results[f'{alg}_bdd100k_mAP50_95'] = nuscenes_metrics.get('mAP50-95', 0)
        dict_results[f'{alg}_bdd100k_mAP50'] = nuscenes_metrics.get('mAP50', 0)
        dict_results[f'{alg}_bdd100k_mAP75'] = nuscenes_metrics.get('mAP75', 0)
        dict_results[f'{alg}_bdd100k_Precision'] = nuscenes_metrics.get('Precision', 0)
        dict_results[f'{alg}_bdd100k_Recall'] = nuscenes_metrics.get('Recall', 0)
        dict_results[f'{alg}_bdd100k_F1'] = nuscenes_metrics.get('F1', 0)
        _store_nuscenes_metrics(f'{alg}_global', nuscenes_metrics, dict_results)




    # Communication and Time Cost
    sum_time = (oneshot_t3 - oneshot_t2) + (oneshot_t2 - oneshot_t1) / P_clients
    sum_comm = _add_model_broadcast(upload_comm, model_vectors[0])
    dict_results[alg + '_oneshot_comm'] = sum_comm
    dict_results[alg + '_oneshot_time'] = sum_time
    if mode == 'whole' and parser.edit_type == 'stream':
        selection_policy = 'Stream client selection: independent F-SOSA and Retrain'
        print(selection_policy)
        logger.info(selection_policy)
    print(f"One-shot FL Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
    print(f"One-shot FL Time. Cost for {alg} in {mode} mode: {sum_time} s")
    logger.info(f"One-shot FL Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
    logger.info(f"One-shot FL Time. Cost for {alg} in {mode} mode: {sum_time} s")


    with open(filename_csv, 'w') as csv_file:
        writer = csv.writer(csv_file)
        for i in dict_results.keys():
            writer.writerow([i, dict_results[i]])


    sosa_ilul_edit_results_list.append({f'SOSA':[test_acc.item(), sum_comm, sum_time]})
    retrain_edit_results_list.append({f'SOSA':[test_acc.item(), sum_comm, sum_time]})


    ############################## UL & IL ################################
    if args['mode'] == 'whole':   # incremental learning and unlearning / retrain

        logger.info(f"********************Incremental Learning and Unlearning / Retrain*********************")

        request_id = 0

        # Edit Overhead results list (stream/batch)
        incremental_acc_list = []
        incremental_time_list = []
        incremental_comm_list = []
        unlearning_acc_list = []
        unlearning_time_list = []
        unlearning_comm_list = []

        # MIA results list
        retrain_accuracy_list = []
        unlearning_accuracy_list = []
        retrain_precision_list = []
        unlearning_precision_list = []
        retrain_recall_list = []
        unlearning_recall_list = []
        retrain_auc_list = []
        unlearning_auc_list = []


        for request in edit_requests[1:]:
            request_id += 1
            request_time = request['timestamp']
            request_enter = request['entered'] if request['entered'] else []
            request_enter = [int(item) for item in request_enter]
            request_exit = request['exited'] if request['exited'] else []
            request_exit = [int(item) for item in request_exit]
            print(f"Edit request time:{request_time}, enter requests:{request_enter}, exit requests: {request_exit}")
            logger.info(f"Edit request time:{request_time}, enter requests:{request_enter}, exit requests: {request_exit}")

            batch_selected_changed = None
            batch_edit_t1 = None
            if (args["edit_type"] == "batch" and
                    (request_enter or request_exit)):
                batch_edit_t1 = _experiment_time(args)
                # Treat every CSV row as one atomic state transition. The
                # selection is updated for all exits/entries before any model
                # is trained or aggregated, so a mixed request exposes no
                # intermediate global model.
                (clients_edge_idx, selected_clients_idx, P_clients,
                 batch_selected_changed) = apply_atomic_subsample_edit(
                    clients_edge_idx, selected_clients_idx,
                    request_enter, request_exit, args['rho'])
                M_clients = len(clients_edge_idx)
                p.fill(1 / P_clients)

            if (len(request_enter) != 0 or
                    (args["edit_type"] == "batch" and
                     len(request_exit) != 0)):
                ################################ Incremental learning for SOSA #####################################
                if args["edit_type"] == "batch":
                    phase_name = "Atomic batch editing for SOSA"
                else:
                    phase_name = "Incremental learning for SOSA"
                print(f">>>>>> {phase_name} on timestamp {request_time}: <<<<<<")
                logger.info(f">>>>>> {phase_name} on timestamp {request_time}: <<<<<<")

                model_vectors = []
                models = []
                F_kfac_list = []
                F_diag_list = []
                local_model_accs = []
                local_model_loss = []
                d = parameters_to_vector(net_glob_org.parameters()).numel()
                net_glob = copy.deepcopy(net_glob_org)
                for i in range(len(p)):
                    p[i] = 1/P_clients
                # initial_vector = parameters_to_vector(net_glob.parameters())

                i_new_list = request_enter
                i_list = request_exit
                print(f"new clients id for incremental learning: {i_new_list}")
                logger.info(f"new clients id for incremental learning: {i_new_list}")


                if args["edit_type"] == "batch":
                    oneshot_il_t1 = batch_edit_t1
                    if batch_selected_changed:
                        dataset_train_selected = [
                            dataset_train[i] for i in selected_clients_idx]
                        dataset_train_global = ConcatDataset(
                            dataset_train_selected)
                        dataset_val = _build_server_validation_dataset(
                            dataset, dataset_train_selected,
                            dataset_train_global,
                            heldout_dataset=server_validation_dataset)

                        print("Selected clients for atomic batch editing: "
                              f"{selected_clients_idx}")
                        logger.info(
                            "Selected clients for atomic batch editing: "
                            f"{selected_clients_idx}")

                        for i in _progress(
                                selected_clients_idx, desc='Local clients',
                                unit='client'):
                            if flag_list[i] == False:
                                print("Training Local Model ", i)
                                net_glob.train()
                                local = LocalUpdate(args, dataset_train[i])
                                (model_vector, model, F_kfac, F_diag,
                                 training_loss) = \
                                    local.train_and_compute_fisher(
                                        copy.deepcopy(net_glob), args['n_c'])
                                flag_list[i] = True
                                model_vectors.append(model_vector)
                                models.append(model)

                                F_kfac, F_diag = scale_cached_fisher(
                                    F_kfac, F_diag, old_weight=1.0,
                                    new_weight=p[i])
                                F_kfac_list.append(F_kfac)
                                F_diag_list.append(F_diag)

                                test_acc, test_loss = test_img(
                                    model, dataset_test_global, args)
                                print(f"Local Model {i}   Test Acc. {test_acc}   "
                                      f"Test Loss. {test_loss}")
                                logger.info(
                                    f"Local Model {i}   Test Acc. {test_acc}   "
                                    f"Test Loss. {test_loss}")
                                model_vector, model, F_kfac, F_diag = \
                                    _offload_completed_bdd100k_client(
                                        args, model_vector, model,
                                        F_kfac, F_diag)
                                if dataset == 'BDD100K':
                                    del local
                                model_vectors[-1] = model_vector
                                models[-1] = model
                                F_kfac_list[-1] = F_kfac
                                F_diag_list[-1] = F_diag
                                model_vectors_dict[i] = model_vector
                                models_dict[i] = model
                                F_kfac_dict[i] = F_kfac
                                F_diag_dict[i] = F_diag
                                fisher_weight_dict[i] = p[i]
                            else:
                                F_kfac, F_diag = scale_cached_fisher(
                                    F_kfac_dict[i], F_diag_dict[i],
                                    old_weight=fisher_weight_dict[i],
                                    new_weight=p[i])
                                F_kfac_dict[i] = F_kfac
                                F_diag_dict[i] = F_diag
                                fisher_weight_dict[i] = p[i]
                                model_vectors.append(model_vectors_dict[i])
                                models.append(models_dict[i])
                                F_kfac_list.append(F_kfac)
                                F_diag_list.append(F_diag)

                        net_glob, total_comm = get_one_shot_model(
                            alg, d, P_clients, p, args, net_glob, models,
                            model_vectors, F_kfac_list, F_diag_list,
                            dataset_val, dataset_train, dataset_train_global,
                            dataset_test_global, filename, net_cls_counts,
                            logger)
                        net_glob_last = copy.deepcopy(net_glob)
                        total_comm = _add_model_broadcast(
                            total_comm, model_vectors[0])
                        sum_comm = total_comm
                        oneshot_il_t2 = _experiment_time(args)
                        test_acc, test_loss = test_img(
                            net_glob, dataset_test_global, args)
                    else:
                        # A changed active population does not require an edit
                        # when the coupled participant set is unchanged.
                        sum_comm = 0
                        oneshot_il_t2 = _experiment_time(args)
                        test_acc, test_loss = test_img(
                            net_glob_last, dataset_test_global, args)
                    print(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {float(test_acc):.4f}, Test Loss. {float(test_loss):.4f}")
                    logger.info(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {float(test_acc):.4f}, Test Loss. {float(test_loss):.4f}")

                    sum_time = oneshot_il_t2 - oneshot_il_t1

                    request_label = (f'edit #{request_id} '
                                     f'enter={request_enter} '
                                     f'exit={request_exit}')
                    print(f"Atomic request enter={request_enter}, "
                          f"exit={request_exit} for SOSA >> Comm. Cost for "
                          f"{alg} in {mode} mode: {sum_comm} MB")
                    print(f"Atomic request enter={request_enter}, "
                          f"exit={request_exit} for SOSA >> Time. Cost for "
                          f"{alg} in {mode} mode: {sum_time} s")
                    logger.info(
                        f"{request_label} for SOSA: comm={sum_comm} MB, "
                        f"time={sum_time} s, "
                        f"participant_changed={batch_selected_changed}")

                    sosa_ilul_edit_results_list.append({
                        request_label: [test_acc.item(), sum_comm, sum_time]})
                    if request_enter:
                        incremental_acc_list.append(test_acc)
                        incremental_time_list.append(sum_time)
                        incremental_comm_list.append(sum_comm)
                    if request_exit:
                        unlearning_acc_list.append(test_acc)
                        unlearning_time_list.append(sum_time)
                        unlearning_comm_list.append(sum_comm)

                        if dataset != 'BDD100K':
                            metrics = mia_attack(
                                net_glob_last, dataset_train,
                                selected_clients_idx, request_exit, args)
                            with open(
                                    './' + args['dataset'] +
                                    '_mia_unlearning_metrics.json', 'a') as f:
                                json.dump(metrics, f)
                                f.write('\n')
                            unlearning_precision_list.append(
                                metrics["precision"])
                            unlearning_recall_list.append(metrics["recall"])
                            unlearning_auc_list.append(metrics["auc"])
                        else:
                            logger.info(
                                'Skipping classification-only MIA for '
                                'BDD100K detection editing.')


                elif args["edit_type"] == "stream":
                    edit_change = False        # Track whether the stream request changes the selected participant set.

                    oneshot_il_t1 = _experiment_time(args)

                    idx = i_new_list[0]
                    clients_edge_idx.append(idx)
                    M_clients = len(clients_edge_idx)

                    if P_clients < int(args['rho'] * M_clients):
                        P_clients = int(args['rho'] * M_clients)
                        print(f"P_clients: {P_clients}")
                        selected_clients_idx = random.sample(clients_edge_idx, P_clients)
                        for i in range(len(p)):
                            p[i] = 1/P_clients
                        edit_change = True
                    else:
                        # Bernoulli random variable
                        b = np.random.binomial(1, P_clients/M_clients)
                        print(f"Bernoulli random variable: {b}")
                        logger.info(f"Bernoulli random variable: {b}")
                        if b == 1:
                            i_ = random.choice(selected_clients_idx)
                            selected_clients_idx.remove(i_)
                            selected_clients_idx.append(idx)
                            edit_change = True

                    if edit_change:
                        dataset_train_selected = [dataset_train[i] for i in selected_clients_idx]
                        dataset_train_global = ConcatDataset(dataset_train_selected)
                        dataset_val = _build_server_validation_dataset(
                            dataset, dataset_train_selected,
                            dataset_train_global,
                            heldout_dataset=server_validation_dataset)

                        print(f"Selected clients for incremental learning: {selected_clients_idx}")
                        logger.info(f"Selected clients for incremental learning: {selected_clients_idx}")

                        oneshot_il_t2 = _experiment_time(args)

                        count = 0     # Count newly trained clients for amortized time accounting.
                        for i in _progress(selected_clients_idx, desc='Local clients', unit='client'):
                            if flag_list[i] == False:
                                count += 1
                                print("Training Local Model ", i)
                                net_glob.train()
                                local = LocalUpdate(args, dataset_train[i])
                                model_vector, model, F_kfac, F_diag, training_loss = local.train_and_compute_fisher(copy.deepcopy(net_glob), args['n_c'])
                                flag_list[i] = True
                                model_vectors.append(model_vector)
                                models.append(model)
                                model_vectors_dict[i] = model_vector
                                models_dict[i] = model

                                F_kfac, F_diag = scale_cached_fisher(
                                    F_kfac, F_diag, old_weight=1.0,
                                    new_weight=p[i])
                                F_kfac_list.append(F_kfac)
                                F_diag_list.append(F_diag)
                                F_kfac_dict[i] = F_kfac
                                F_diag_dict[i] = F_diag


                                test_acc, test_loss = test_img(model, dataset_test_global, args)
                                print(f"Local Model {i}   Test Acc. {test_acc}   Test Loss. {test_loss}")
                                logger.info(f"Local Model {i}   Test Acc. {test_acc}   Test Loss. {test_loss}")
                                model_vector, model, F_kfac, F_diag = \
                                    _offload_completed_bdd100k_client(
                                        args, model_vector, model, F_kfac, F_diag)
                                if dataset == 'BDD100K':
                                    del local
                                model_vectors[-1] = model_vector
                                models[-1] = model
                                F_kfac_list[-1] = F_kfac
                                F_diag_list[-1] = F_diag
                                model_vectors_dict[i] = model_vector
                                models_dict[i] = model
                                F_kfac_dict[i] = F_kfac
                                F_diag_dict[i] = F_diag
                                fisher_weight_dict[i] = p[i]


                            else:
                                F_kfac, F_diag = scale_cached_fisher(
                                    F_kfac_dict[i], F_diag_dict[i],
                                    old_weight=fisher_weight_dict[i],
                                    new_weight=p[i])
                                F_kfac_dict[i] = F_kfac
                                F_diag_dict[i] = F_diag
                                fisher_weight_dict[i] = p[i]
                                model_vectors.append(model_vectors_dict[i])
                                models.append(models_dict[i])
                                F_kfac_list.append(F_kfac)
                                F_diag_list.append(F_diag)


                        oneshot_il_t3 = _experiment_time(args)
                        net_glob, total_comm = get_one_shot_model(alg, d, P_clients, p, args, net_glob, models, model_vectors,\
                        F_kfac_list, F_diag_list, dataset_val, dataset_train, dataset_train_global,\
                        dataset_test_global, filename, net_cls_counts, logger)
                        net_glob_last = copy.deepcopy(net_glob)     # Update selected clients when the participant set changes.
                        oneshot_il_t4 = _experiment_time(args)
                        total_comm = _add_model_broadcast(
                            total_comm, model_vectors[0])

                        test_acc, test_loss = test_img(net_glob, dataset_test_global,args)
                        print(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {float(test_acc):.4f}, Test Loss. {float(test_loss):.4f}")
                        logger.info(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {float(test_acc):.4f}, Test Loss. {float(test_loss):.4f}")
                        # dict_results[alg + '_test_loss_'+str(seed)+"_"] = test_loss
                        # dict_results[alg + '_test_acc_' +str(seed)+"_"] = test_acc

                        if count != 0:
                            sum_time = (oneshot_il_t4 - oneshot_il_t3) + (oneshot_il_t3 - oneshot_il_t2)/count + (oneshot_il_t2 - oneshot_il_t1)
                        else:
                            sum_time = oneshot_il_t4 - oneshot_il_t1
                        sum_comm = total_comm

                        print(f"Incremental Learning request {request_enter} for SOSA >> Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
                        print(f"Incremental Learning request {request_enter} for SOSA >> Time. Cost for {alg} in {mode} mode: {sum_time} s")
                        logger.info(f"Incremental Learning request {request_enter} for SOSA >> Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
                        logger.info(f"Incremental Learning request {request_enter} for SOSA >> Time. Cost for {alg} in {mode} mode: {sum_time} s")


                        # sosa_ilul_edit_results_list.append({f'[{idx}]+':[test_acc, sum_comm, sum_time]})
                        sosa_ilul_edit_results_list.append({f'{idx}+':[test_acc.item(), sum_comm, sum_time]})
                        incremental_acc_list.append(test_acc)
                        incremental_time_list.append(sum_time)
                        incremental_comm_list.append(sum_comm)

                    else:    # No selected-participant change; reuse the latest global model.
                        oneshot_il_t2 = _experiment_time(args)
                        sum_time = oneshot_il_t2 - oneshot_il_t1      # No training or aggregation is needed for this request.
                        sum_comm = 0

                        test_acc, test_loss = test_img(net_glob_last, dataset_test_global,args)      # Evaluate the cached latest global model.
                        print(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {float(test_acc):.4f}, Test Loss. {float(test_loss):.4f}")
                        logger.info(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {float(test_acc):.4f}, Test Loss. {float(test_loss):.4f}")

                        print(f"Incremental Learning request {request_enter} for SOSA >> Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
                        print(f"Incremental Learning request {request_enter} for SOSA >> Time. Cost for {alg} in {mode} mode: {sum_time} s")
                        logger.info(f"Incremental Learning request {request_enter} for SOSA >> Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
                        logger.info(f"Incremental Learning request {request_enter} for SOSA >> Time. Cost for {alg} in {mode} mode: {sum_time} s")


                        # sosa_ilul_edit_results_list.append({f'[{idx}]+':[test_acc, sum_comm, sum_time]})
                        sosa_ilul_edit_results_list.append({f'{idx}+':[test_acc.item(), sum_comm, sum_time]})
                        incremental_acc_list.append(test_acc)
                        incremental_time_list.append(sum_time)
                        incremental_comm_list.append(sum_comm)


                ################################## Retrain #######################################
                print(f">>>>>> Retrain on timestamp {request_time}: <<<<<<")
                logger.info(f">>>>>> Retrain on timestamp {request_time}: <<<<<<")

                model_vectors = []
                models = []
                F_kfac_list = []
                F_diag_list = []
                local_model_accs = []
                local_model_loss = []
                d = parameters_to_vector(net_glob_org.parameters()).numel()
                net_glob = copy.deepcopy(net_glob_org)

                oneshot_il_retrain_t1 = _experiment_time(args)

                retrain_selected_clients_idx = random.sample(
                    clients_edge_idx, P_clients)
                for i in range(len(p)):
                    p[i] = 1/P_clients

                dataset_train_selected = [dataset_train[i] for i in clients_edge_idx]
                dataset_train_global = ConcatDataset(dataset_train_selected)
                dataset_val = _build_server_validation_dataset(
                    dataset, dataset_train_selected, dataset_train_global,
                    heldout_dataset=server_validation_dataset)
                # for i in range(len(p)):
                #     p[i] = 1/M_clients

                oneshot_il_retrain_t2 = _experiment_time(args)

                for i in _progress(
                        retrain_selected_clients_idx, desc='Local clients',
                        unit='client'):
                    print("Training Local Model ", i)
                    net_glob.train()
                    local = LocalUpdate(args, dataset_train[i])
                    model_vector, model, F_kfac, F_diag, training_loss = local.train_and_compute_fisher(copy.deepcopy(net_glob), args['n_c'])
                    model_vectors.append(model_vector)
                    models.append(model)

                    F_kfac, F_diag = scale_cached_fisher(
                        F_kfac, F_diag, old_weight=1.0,
                        new_weight=p[i])
                    F_kfac_list.append(F_kfac)
                    F_diag_list.append(F_diag)

                    test_acc, test_loss = test_img(model, dataset_test_global, args)
                    print(f"Local Model {i}   Test Acc. {test_acc}   Test Loss. {test_loss}")
                    logger.info(f"Local Model {i}   Test Acc. {test_acc}   Test Loss. {test_loss}")
                    model_vector, model, F_kfac, F_diag = \
                        _offload_completed_bdd100k_client(
                            args, model_vector, model, F_kfac, F_diag)
                    if dataset == 'BDD100K':
                        del local
                    model_vectors[-1] = model_vector
                    models[-1] = model
                    F_kfac_list[-1] = F_kfac
                    F_diag_list[-1] = F_diag
                    # local_model_accs.append(test_acc.flatten()[0])
                    # local_model_loss.append(test_loss)

                oneshot_il_retrain_t3 = _experiment_time(args)
                # net_glob = get_one_shot_model(alg, d, P_clients, p, args, net_glob, models, model_vectors, \
                # F_kfac_list, F_diag_list, dataset_val, dataset_train_selected, dataset_train_global, \
                # dataset_test_global, filename, net_cls_counts, logger)
                net_glob, total_comm = get_one_shot_model(alg, d, P_clients, p, args, net_glob, models, model_vectors,\
                F_kfac_list, F_diag_list, dataset_val, dataset_train, dataset_train_global,\
                dataset_test_global, filename, net_cls_counts, logger)
                oneshot_il_retrain_t4 = _experiment_time(args)
                total_comm = _add_model_broadcast(
                    total_comm, model_vectors[0])

                test_acc, test_loss = test_img(net_glob, dataset_test_global,args)
                print(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {float(test_acc):.4f}, Test Loss. {float(test_loss):.4f}")
                logger.info(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {float(test_acc):.4f}, Test Loss. {float(test_loss):.4f}")
                # dict_results[alg + '_test_loss_'+str(seed)+"_"] = test_loss
                # dict_results[alg + '_test_acc_' +str(seed)+"_"] = test_acc


                sum_time = (oneshot_il_retrain_t4 - oneshot_il_retrain_t3) +\
                            (oneshot_il_retrain_t3 - oneshot_il_retrain_t2)/P_clients + (oneshot_il_retrain_t2 - oneshot_il_retrain_t1)
                sum_comm = total_comm

                if args["edit_type"] == "batch":
                    print(f"Atomic request enter={request_enter}, "
                          f"exit={request_exit} for Retrain >> Comm. Cost for "
                          f"{alg} in {mode} mode: {sum_comm} MB")
                    print(f"Atomic request enter={request_enter}, "
                          f"exit={request_exit} for Retrain >> Time. Cost for "
                          f"{alg} in {mode} mode: {sum_time} s")
                    logger.info(
                        f"{request_label} for Retrain: comm={sum_comm} MB, "
                        f"time={sum_time} s")
                    retrain_edit_results_list.append({
                        request_label: [test_acc.item(), sum_comm, sum_time]})

                    if request_exit and dataset != 'BDD100K':
                        metrics = mia_attack(
                            net_glob, dataset_train,
                            retrain_selected_clients_idx, request_exit, args)
                        with open(
                                './' + args['dataset'] +
                                '_mia_retrain_metrics.json', 'a') as f:
                            json.dump(metrics, f)
                            f.write('\n')
                        retrain_accuracy_list.append(metrics["acc"])
                        retrain_precision_list.append(metrics["precision"])
                        retrain_recall_list.append(metrics["recall"])
                        retrain_auc_list.append(metrics["auc"])
                    elif request_exit:
                        logger.info(
                            'Skipping classification-only MIA for BDD100K '
                            'retraining.')
                elif args["edit_type"] == "stream":
                    print(f"Incremental Learning request {request_enter} for "
                          f"Retrain >> Comm. Cost for {alg} in {mode} mode: "
                          f"{sum_comm} MB")
                    print(f"Incremental Learning request {request_enter} for "
                          f"Retrain >> Time. Cost for {alg} in {mode} mode: "
                          f"{sum_time} s")
                    logger.info(
                        f"Incremental request {request_enter} for Retrain: "
                        f"comm={sum_comm} MB, time={sum_time} s")
                    retrain_edit_results_list.append({f'{idx}+':[test_acc.item(), sum_comm, sum_time]})



            if (len(request_exit) != 0 and
                    args["edit_type"] == "stream"):
                print(f">>>>>> Unlearning for SOSA on timestamp {request_time}: <<<<<<")
                logger.info(f">>>>>> Unlearning for SOSA on timestamp {request_time}: <<<<<<")

                model_vectors = []
                models = []
                F_kfac_list = []
                F_diag_list = []
                local_model_accs = []
                local_model_loss = []
                d = parameters_to_vector(net_glob_org.parameters()).numel()
                net_glob = copy.deepcopy(net_glob_org)
                for i in range(len(p)):
                    p[i] = 1/P_clients
                # initial_vector = parameters_to_vector(net_glob.parameters())

                # iu_time_start = time.time()
                i_list = request_exit
                # clients_edge_idx.extend(i_new_list)
                # M_clients = len(clients_edge_idx)
                print(f"clients ids for unlearning: {i_list}")
                logger.info(f"clients ids for unlearning: {i_list}")



                if args["edit_type"] == "batch":
                    oneshot_ul_t1 = _experiment_time(args)

                    for idx in i_list:                 # Handle client-exiting requests.
                        # Remove exiting clients from the active edge set.
                        clients_edge_idx.remove(idx)
                        M_clients = len(clients_edge_idx)

                        if P_clients > int(args['rho'] * M_clients):
                            P_clients = max(1, int(args['rho'] * M_clients))
                            selected_clients_idx = random.sample(clients_edge_idx, P_clients)
                            for i in range(len(p)):
                                p[i] = 1/P_clients
                        else:
                            # Check whether the unlearning client in selected set
                            if idx in selected_clients_idx:
                                selected_clients_idx = random.sample(clients_edge_idx, P_clients)

                    dataset_train_selected = [dataset_train[i] for i in selected_clients_idx]
                    dataset_train_global = ConcatDataset(dataset_train_selected)
                    dataset_val = _build_server_validation_dataset(
                        dataset, dataset_train_selected, dataset_train_global,
                        heldout_dataset=server_validation_dataset)

                    print(f"Selected clients for unlearning: {selected_clients_idx}")
                    logger.info(f"Selected clients for unlearning: {selected_clients_idx}")

                    for i in _progress(selected_clients_idx, desc='Local clients', unit='client'):
                        if flag_list[i] == False:
                            print("Training Local Model ", i)
                            net_glob.train()
                            local = LocalUpdate(args, dataset_train[i])
                            model_vector, model, F_kfac, F_diag, training_loss = local.train_and_compute_fisher(copy.deepcopy(net_glob), args['n_c'])
                            flag_list[i] = True
                            model_vectors.append(model_vector)
                            models.append(model)
                            model_vectors_dict[i] = model_vector
                            models_dict[i] = model

                            F_kfac, F_diag = scale_cached_fisher(
                                F_kfac, F_diag, old_weight=1.0,
                                new_weight=p[i])
                            F_kfac_list.append(F_kfac)
                            F_diag_list.append(F_diag)
                            F_kfac_dict[i] = F_kfac
                            F_diag_dict[i] = F_diag


                            test_acc, test_loss = test_img(model, dataset_test_global, args)
                            print(f"Local Model {i}   Test Acc. {test_acc}   Test Loss. {test_loss}")
                            logger.info(f"Local Model {i}   Test Acc. {test_acc}   Test Loss. {test_loss}")
                            model_vector, model, F_kfac, F_diag = \
                                _offload_completed_bdd100k_client(
                                    args, model_vector, model, F_kfac, F_diag)
                            if dataset == 'BDD100K':
                                del local
                            model_vectors[-1] = model_vector
                            models[-1] = model
                            F_kfac_list[-1] = F_kfac
                            F_diag_list[-1] = F_diag
                            model_vectors_dict[i] = model_vector
                            models_dict[i] = model
                            F_kfac_dict[i] = F_kfac
                            F_diag_dict[i] = F_diag
                            fisher_weight_dict[i] = p[i]
                            # local_model_accs.append(test_acc.flatten()[0])
                            # local_model_loss.append(test_loss)

                        else:
                            F_kfac, F_diag = scale_cached_fisher(
                                F_kfac_dict[i], F_diag_dict[i],
                                old_weight=fisher_weight_dict[i],
                                new_weight=p[i])
                            F_kfac_dict[i] = F_kfac
                            F_diag_dict[i] = F_diag
                            fisher_weight_dict[i] = p[i]
                            model_vectors.append(model_vectors_dict[i])
                            models.append(models_dict[i])
                            F_kfac_list.append(F_kfac)
                            F_diag_list.append(F_diag)


                    net_glob, total_comm = get_one_shot_model(alg, d, P_clients, p, args, net_glob, models, model_vectors,\
                    F_kfac_list, F_diag_list, dataset_val, dataset_train, dataset_train_global,\
                    dataset_test_global, filename, net_cls_counts, logger)
                    total_comm = _add_model_broadcast(
                        total_comm, model_vectors[0])


                    test_acc, test_loss = test_img(net_glob, dataset_test_global,args)
                    print(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {float(test_acc):.4f}, Test Loss. {float(test_loss):.4f}")
                    logger.info(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {float(test_acc):.4f}, Test Loss. {float(test_loss):.4f}")


                    oneshot_ul_t2 = _experiment_time(args)
                    sum_time = oneshot_ul_t2 - oneshot_ul_t1
                    sum_comm = total_comm
                    print(f"Unearning request {request_exit} for SOSA >> Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
                    print(f"Unearning request {request_exit} for SOSA >> Time. Cost for {alg} in {mode} mode: {sum_time} s")
                    logger.info(f"Unearning request {request_exit} for SOSA >> Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
                    logger.info(f"Unearning request {request_exit} for SOSA >> Time. Cost for {alg} in {mode} mode: {sum_time} s")


                    sosa_ilul_edit_results_list.append({f'exit #{request_id} {request_exit}':[test_acc.item(), sum_comm, sum_time]})
                    unlearning_acc_list.append(test_acc)
                    unlearning_time_list.append(sum_time)
                    unlearning_comm_list.append(sum_comm)


                    ####################>> mia for unlearning <<####################
                    if dataset != 'BDD100K':
                        metrics = mia_attack(
                            net_glob, dataset_train, selected_clients_idx,
                            i_list, args)
                        print(f'MIA result: {metrics}')
                        logger.info(f'MIA result: {metrics}')
                        with open('./' + args['dataset'] + '_mia_unlearning_metrics.json', 'a') as f:
                            json.dump(metrics, f)
                            f.write('\n')
                        unlearning_precision_list.append(metrics["precision"])
                        unlearning_recall_list.append(metrics["recall"])
                        unlearning_auc_list.append(metrics["auc"])
                    else:
                        logger.info(
                            'Skipping classification-only MIA for BDD100K detection editing.')



                elif args["edit_type"] == "stream":
                    edit_change = False        # Count newly trained clients for amortized time accounting.

                    oneshot_ul_t1 = _experiment_time(args)

                    idx = i_list[0]
                    # Remove exiting clients from the active edge set.
                    clients_edge_idx.remove(idx)
                    M_clients = len(clients_edge_idx)

                    if P_clients > int(args['rho'] * M_clients):
                        P_clients = max(1, int(args['rho'] * M_clients))
                        selected_clients_idx = random.sample(clients_edge_idx, P_clients)
                        for i in range(len(p)):
                            p[i] = 1/P_clients
                        edit_change = True
                    else:
                        if idx in selected_clients_idx:
                            selected_clients_idx = random.sample(clients_edge_idx, P_clients)
                            edit_change = True

                    if edit_change:
                        dataset_train_selected = [dataset_train[i] for i in selected_clients_idx]
                        dataset_train_global = ConcatDataset(dataset_train_selected)
                        dataset_val = _build_server_validation_dataset(
                            dataset, dataset_train_selected,
                            dataset_train_global,
                            heldout_dataset=server_validation_dataset)

                        print(f"Selected clients for unlearning: {selected_clients_idx}")
                        logger.info(f"Selected clients for unlearning: {selected_clients_idx}")

                        oneshot_ul_t2 = _experiment_time(args)

                        count = 0     # Update selected clients when the participant set changes.
                        for i in _progress(selected_clients_idx, desc='Local clients', unit='client'):
                            if flag_list[i] == False:
                                count += 1
                                print("Training Local Model ", i)
                                net_glob.train()
                                local = LocalUpdate(args, dataset_train[i])
                                model_vector, model, F_kfac, F_diag, training_loss = local.train_and_compute_fisher(copy.deepcopy(net_glob), args['n_c'])
                                flag_list[i] = True
                                model_vectors.append(model_vector)
                                models.append(model)
                                model_vectors_dict[i] = model_vector
                                models_dict[i] = model

                                F_kfac, F_diag = scale_cached_fisher(
                                    F_kfac, F_diag, old_weight=1.0,
                                    new_weight=p[i])
                                F_kfac_list.append(F_kfac)
                                F_diag_list.append(F_diag)
                                F_kfac_dict[i] = F_kfac
                                F_diag_dict[i] = F_diag


                                test_acc, test_loss = test_img(model, dataset_test_global, args)
                                print(f"Local Model {i}   Test Acc. {test_acc}   Test Loss. {test_loss}")
                                logger.info(f"Local Model {i}   Test Acc. {test_acc}   Test Loss. {test_loss}")
                                model_vector, model, F_kfac, F_diag = \
                                    _offload_completed_bdd100k_client(
                                        args, model_vector, model, F_kfac, F_diag)
                                if dataset == 'BDD100K':
                                    del local
                                model_vectors[-1] = model_vector
                                models[-1] = model
                                F_kfac_list[-1] = F_kfac
                                F_diag_list[-1] = F_diag
                                model_vectors_dict[i] = model_vector
                                models_dict[i] = model
                                F_kfac_dict[i] = F_kfac
                                F_diag_dict[i] = F_diag
                                fisher_weight_dict[i] = p[i]
                                # local_model_accs.append(test_acc.flatten()[0])
                                # local_model_loss.append(test_loss)

                            else:
                                F_kfac, F_diag = scale_cached_fisher(
                                    F_kfac_dict[i], F_diag_dict[i],
                                    old_weight=fisher_weight_dict[i],
                                    new_weight=p[i])
                                F_kfac_dict[i] = F_kfac
                                F_diag_dict[i] = F_diag
                                fisher_weight_dict[i] = p[i]
                                model_vectors.append(model_vectors_dict[i])
                                models.append(models_dict[i])
                                F_kfac_list.append(F_kfac)
                                F_diag_list.append(F_diag)


                        oneshot_ul_t3 = _experiment_time(args)
                        net_glob, total_comm = get_one_shot_model(alg, d, P_clients, p, args, net_glob, models, model_vectors,\
                        F_kfac_list, F_diag_list, dataset_val, dataset_train, dataset_train_global,\
                        dataset_test_global, filename, net_cls_counts, logger)
                        net_glob_last = copy.deepcopy(net_glob)     # Estimate one-shot wall-clock time with parallel local training.
                        oneshot_ul_t4 = _experiment_time(args)
                        total_comm = _add_model_broadcast(
                            total_comm, model_vectors[0])

                        test_acc, test_loss = test_img(net_glob, dataset_test_global,args)
                        print(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {float(test_acc):.4f}, Test Loss. {float(test_loss):.4f}")
                        logger.info(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {float(test_acc):.4f}, Test Loss. {float(test_loss):.4f}")

                        if count != 0:
                            sum_time = (oneshot_ul_t4 - oneshot_ul_t3) + (oneshot_ul_t3 - oneshot_ul_t2)/count + (oneshot_ul_t2 - oneshot_ul_t1)
                        else:
                            sum_time = oneshot_ul_t4 - oneshot_ul_t1
                        sum_comm = total_comm

                        print(f"Unearning request {request_exit} for SOSA >> Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
                        print(f"Unearning request {request_exit} for SOSA >> Time. Cost for {alg} in {mode} mode: {sum_time} s")
                        logger.info(f"Unearning request {request_exit} for SOSA >> Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
                        logger.info(f"Unearning request {request_exit} for SOSA >> Time. Cost for {alg} in {mode} mode: {sum_time} s")


                        # sosa_ilul_edit_results_list.append({f'[{idx}]-':[test_acc, sum_comm, sum_time]})
                        sosa_ilul_edit_results_list.append({f'{idx}-':[test_acc.item(), sum_comm, sum_time]})
                        unlearning_acc_list.append(test_acc)
                        unlearning_time_list.append(sum_time)
                        unlearning_comm_list.append(sum_comm)


                    else:    # Append one MIA metric record as a JSON line.
                        oneshot_ul_t2 = _experiment_time(args)
                        sum_time = oneshot_ul_t2 - oneshot_ul_t1
                        sum_comm = 0

                        test_acc, test_loss = test_img(net_glob_last, dataset_test_global,args)
                        print(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {float(test_acc):.4f}, Test Loss. {float(test_loss):.4f}")
                        logger.info(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {float(test_acc):.4f}, Test Loss. {float(test_loss):.4f}")

                        print(f"Unearning request {request_exit} for SOSA >> Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
                        print(f"Unearning request {request_exit} for SOSA >> Time. Cost for {alg} in {mode} mode: {sum_time} s")
                        logger.info(f"Unearning request {request_exit} for SOSA >> Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
                        logger.info(f"Unearning request {request_exit} for SOSA >> Time. Cost for {alg} in {mode} mode: {sum_time} s")


                        # sosa_ilul_edit_results_list.append({f'[{idx}]-':[test_acc, sum_comm, sum_time]})
                        sosa_ilul_edit_results_list.append({f'{idx}-':[test_acc.item(), sum_comm, sum_time]})
                        unlearning_acc_list.append(test_acc)
                        unlearning_time_list.append(sum_time)
                        unlearning_comm_list.append(sum_comm)



                ################################## Retrain #######################################
                print(f">>>>>> Retrain on timestamp {request_time}: <<<<<<")
                logger.info(f">>>>>> Retrain on timestamp {request_time}: <<<<<<")

                model_vectors = []
                models = []
                F_kfac_list = []
                F_diag_list = []
                local_model_accs = []
                local_model_loss = []
                d = parameters_to_vector(net_glob_org.parameters()).numel()
                net_glob = copy.deepcopy(net_glob_org)

                oneshot_ul_retrain_t1 = _experiment_time(args)

                retrain_selected_clients_idx = random.sample(
                    clients_edge_idx, P_clients)
                for i in range(len(p)):
                    p[i] = 1/P_clients

                dataset_train_selected = [dataset_train[i] for i in clients_edge_idx]
                dataset_train_global = ConcatDataset(dataset_train_selected)
                dataset_val = _build_server_validation_dataset(
                    dataset, dataset_train_selected, dataset_train_global,
                    heldout_dataset=server_validation_dataset)

                oneshot_ul_retrain_t2 = _experiment_time(args)

                for i in _progress(
                        retrain_selected_clients_idx, desc='Local clients',
                        unit='client'):
                    print("Training Local Model ", i)
                    net_glob.train()
                    local = LocalUpdate(args, dataset_train[i])
                    model_vector, model, F_kfac, F_diag, training_loss = local.train_and_compute_fisher(copy.deepcopy(net_glob), args['n_c'])
                    model_vectors.append(model_vector)
                    models.append(model)

                    F_kfac, F_diag = scale_cached_fisher(
                        F_kfac, F_diag, old_weight=1.0,
                        new_weight=p[i])
                    F_kfac_list.append(F_kfac)
                    F_diag_list.append(F_diag)

                    test_acc, test_loss = test_img(model, dataset_test_global, args)
                    print(f"Local Model {i}   Test Acc. {test_acc}   Test Loss. {test_loss}")
                    logger.info(f"Local Model {i}   Test Acc. {test_acc}   Test Loss. {test_loss}")
                    model_vector, model, F_kfac, F_diag = \
                        _offload_completed_bdd100k_client(
                            args, model_vector, model, F_kfac, F_diag)
                    if dataset == 'BDD100K':
                        del local
                    model_vectors[-1] = model_vector
                    models[-1] = model
                    F_kfac_list[-1] = F_kfac
                    F_diag_list[-1] = F_diag
                    # local_model_accs.append(test_acc.flatten()[0])
                    # local_model_loss.append(test_loss)

                oneshot_ul_retrain_t3 = _experiment_time(args)
                # net_glob = get_one_shot_model(alg, d, P_clients, p, args, net_glob, models, model_vectors, \
                # F_kfac_list, F_diag_list, dataset_val, dataset_train_selected, dataset_train_global, \
                # dataset_test_global, filename, net_cls_counts, logger)
                net_glob, total_comm = get_one_shot_model(alg, d, P_clients, p, args, net_glob, models, model_vectors,\
                F_kfac_list, F_diag_list, dataset_val, dataset_train, dataset_train_global,\
                dataset_test_global, filename, net_cls_counts, logger)
                oneshot_ul_retrain_t4 = _experiment_time(args)
                total_comm = _add_model_broadcast(
                    total_comm, model_vectors[0])

                test_acc, test_loss = test_img(net_glob, dataset_test_global,args)
                print(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {float(test_acc):.4f}, Test Loss. {float(test_loss):.4f}")
                logger.info(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {float(test_acc):.4f}, Test Loss. {float(test_loss):.4f}")
                # dict_results[alg + '_test_loss_'+str(seed)+"_"] = test_loss
                # dict_results[alg + '_test_acc_' +str(seed)+"_"] = test_acc


                sum_time = (oneshot_ul_retrain_t4 - oneshot_ul_retrain_t3) +\
                            (oneshot_ul_retrain_t3 - oneshot_ul_retrain_t2)/P_clients + (oneshot_ul_retrain_t2 - oneshot_ul_retrain_t1)
                sum_comm = total_comm
                print(f"Unearning request {request_exit} for Retrain >> Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
                print(f"Unearning request {request_exit} for Retrain >> Time. Cost for {alg} in {mode} mode: {sum_time} s")
                logger.info(f"Unearning request {request_exit} for Retrain >> Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
                logger.info(f"Unearning request {request_exit} for Retrain >> Time. Cost for {alg} in {mode} mode: {sum_time} s")


                # retrain_edit_results_list.append({f'exit #{request_id}':[test_acc, sum_comm, sum_time]})
                if args["edit_type"] == "batch":
                    retrain_edit_results_list.append({f'exit #{request_id} {request_exit}':[test_acc.item(), sum_comm, sum_time]})

                    ####################>> mia for retrain <<####################
                    if dataset != 'BDD100K':
                        metrics = mia_attack(
                            net_glob, dataset_train,
                            retrain_selected_clients_idx,
                            i_list, args)
                        print(f'MIA result: {metrics}')
                        logger.info(f'MIA result: {metrics}')
                        with open('./' + args['dataset'] + '_mia_retrain_metrics.json', 'a') as f:
                            json.dump(metrics, f)
                            f.write('\n')
                        retrain_accuracy_list.append(metrics["acc"])
                        retrain_precision_list.append(metrics["precision"])
                        retrain_recall_list.append(metrics["recall"])
                        retrain_auc_list.append(metrics["auc"])
                    else:
                        logger.info(
                            'Skipping classification-only MIA for BDD100K retraining.')


                elif args["edit_type"] == "stream":
                    # retrain_edit_results_list.append({f'[{idx}]-':[test_acc, sum_comm, sum_time]})
                    retrain_edit_results_list.append({f'{idx}-':[test_acc.item(), sum_comm, sum_time]})



        ############################# MIA Accuracy & Precision & Recall & AUC ###############################
        if dataset != 'BDD100K':
            print('retrain accuracy:')
            retrain_accuracy_result = output_result(retrain_accuracy_list)
            logger.info(f'retrain accuracy:'+retrain_accuracy_result)
            print('unlearning accuracy:')
            unlearning_accuracy_result = output_result(unlearning_accuracy_list)
            logger.info(f'unlearning accuracy:'+unlearning_accuracy_result)
            print('retrain precision:')
            retrain_precision_result = output_result(retrain_precision_list)
            logger.info(f'retrain precision:'+retrain_precision_result)
            print('unlearning precision:')
            unlearning_precision_result = output_result(unlearning_precision_list)
            logger.info(f'unlearning precision:'+unlearning_precision_result)
            print('retrain recall:')
            retrain_recall_result = output_result(retrain_recall_list)
            logger.info(f'retrain recall:'+retrain_recall_result)
            print('unlearning recall:')
            unlearning_recall_result = output_result(unlearning_recall_list)
            logger.info(f'unlearning recall:'+unlearning_recall_result)
            print('retrain auc:')
            retrain_auc_result = output_result(retrain_auc_list)
            logger.info(f'retrain auc:'+retrain_auc_result)
            print('unlearning auc:')
            unlearning_auc_result = output_result(unlearning_auc_list)
            logger.info(f'unlearning auc:'+unlearning_auc_result)


        ############################# MIA and edit overhead summaries ##############################
        print(f'rho={args["rho"]}, edittype={args["edit_type"]}__Incremental for SOSA Acc List: {incremental_acc_list}')
        logger.info(f'rho={args["rho"]}, edittype={args["edit_type"]}__Incremental for SOSA Acc List: {incremental_acc_list}')
        print(f'rho={args["rho"]}, edittype={args["edit_type"]}__Incremental for SOSA Time List: {incremental_time_list}')
        logger.info(f'rho={args["rho"]}, edittype={args["edit_type"]}__Incremental for SOSA Time List: {incremental_time_list}')
        print(f'rho={args["rho"]}, edittype={args["edit_type"]}__Incremental for SOSA Comm List: {incremental_comm_list}')
        logger.info(f'rho={args["rho"]}, edittype={args["edit_type"]}__Incremental for SOSA Comm List: {incremental_comm_list}')
        print(f'rho={args["rho"]}, edittype={args["edit_type"]}__Unlearning for SOSA Acc List: {unlearning_acc_list}')
        logger.info(f'rho={args["rho"]}, edittype={args["edit_type"]}__Unlearning for SOSA Acc List: {unlearning_acc_list}')
        print(f'rho={args["rho"]}, edittype={args["edit_type"]}__Unlearning for SOSA Time List: {unlearning_time_list}')
        logger.info(f'rho={args["rho"]}, edittype={args["edit_type"]}__Unlearning for SOSA Time List: {unlearning_time_list}')
        print(f'rho={args["rho"]}, edittype={args["edit_type"]}__Unlearning for SOSA Comm List: {unlearning_comm_list}')
        logger.info(f'rho={args["rho"]}, edittype={args["edit_type"]}__Unlearning for SOSA Comm List: {unlearning_comm_list}')


# with open(filename_csv, 'w') as csv_file:
#     writer = csv.writer(csv_file)
#     for i in dict_results.keys():
#         writer.writerow([i, dict_results[i]])

    # Save per-request editing results.
    with open(f"{args['dataset']}_model_editing_original_results.txt", "w") as file:
        for item in sosa_ilul_edit_results_list:
            file.write(str(item) + "\n")

    # Build accuracy comparison series.
    ######################################### Accuracy ##########################################
    sosa_test_acc = [list(d.values())[0][0] for d in sosa_ilul_edit_results_list]

    retrain_test_acc = [list(d.values())[0][0] for d in retrain_edit_results_list]

    ########## Save accumulated accuracy results ##########
    # 闂傚倸娲犻崑鎾绘偡閺囨氨顦﹂柣銊ｅ灲瀹曟瑩宕卞▎灞稿亾濮椻偓閹娊宕堕妸锔筋啀闂佺顕栭崰鏇犳崲濮樻墎鍋撳☉娆欏叕缂佽鲸鐟︾粙澶嬫償閳╁啫鈧敻姊婚崼娑樼伄闁汇値鍣ｅ畷婵嬫偐閾忣偅顔嶉梺纭咁嚃閸犳洜鎹㈠鎵佸亾濞戞顏勶耿椤忓懐鈻旈柍褜鍓涢幐褔宕欓妶鍥╊槴
    with open(f"{args['dataset']}_model_editing_accumulate_results.txt", "w") as file:
        file.write(f"sosa_test_acc: {sosa_test_acc}\n")
        file.write(f"retrain_test_acc: {retrain_test_acc}\n")

    # Build cumulative communication-cost series.
    sosa_sum_comm = [list(d.values())[0][1] for d in sosa_ilul_edit_results_list]

    retrain_sum_comm = [list(d.values())[0][1] for d in retrain_edit_results_list]

    for i in range(1, len(sosa_sum_comm)):
        sosa_sum_comm[i] += sosa_sum_comm[i-1]
    for i in range(1, len(retrain_sum_comm)):
        retrain_sum_comm[i] += retrain_sum_comm[i-1]
    with open(f"{args['dataset']}_model_editing_accumulate_results.txt", "a") as file:
        file.write(f"sosa_sum_comm: {sosa_sum_comm}\n")
        file.write(f"retrain_sum_comm: {retrain_sum_comm}\n")

    sosa_sum_time = [list(d.values())[0][2] for d in sosa_ilul_edit_results_list]

    retrain_sum_time = [list(d.values())[0][2] for d in retrain_edit_results_list]

    for i in range(1, len(sosa_sum_time)):
        sosa_sum_time[i] += sosa_sum_time[i-1]
    for i in range(1, len(retrain_sum_time)):
        retrain_sum_time[i] += retrain_sum_time[i-1]
    with open(f"{args['dataset']}_model_editing_accumulate_results.txt", "a") as file:
        file.write(f"sosa_sum_time: {sosa_sum_time}\n")
        file.write(f"retrain_sum_time: {retrain_sum_time}\n")
