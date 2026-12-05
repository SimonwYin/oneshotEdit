import numpy as np
import copy
import time
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from data import get_dataset
from models import get_model
from train_model import LocalUpdate
from utils.compute_accuracy import test_img
from utils.compress_fisher import quantize,compress_fisher_kfac, quantize_layer
from algs.fisher_avg import one_shot_fisher_kfac, one_shot_fisher_diag
from algs.dense import KLDiv,AdvSynthesizer,Ensemble,kd_train,Generator,test
from utils.util import get_F_kfac_list_size
from utils.yolo_fisher import (
    add_bdd100k_diagnostic_time,
    move_bdd100k_tensor_to,
)

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


def _progress(iterable, **kwargs):
    if tqdm is None:
        return iterable
    return tqdm(iterable, dynamic_ncols=True, ascii=True, **kwargs)


def get_fedavg_model(d, n, p, args, net_glob, model_vectors):
    fedavg_model = copy.deepcopy(net_glob)
    model_avg = torch.zeros(d).to(args['device'])
    for i in _progress(range(n), desc='FedAvg aggregation', unit='client'):
        local_vector = move_bdd100k_tensor_to(
            model_vectors[i], model_avg.device, args)
        model_avg += p[i]*local_vector
        del local_vector
    vector_to_parameters(model_avg,fedavg_model.parameters())
    return fedavg_model





def get_fisher_diag_model(d, n, p, args, net_glob, model_vectors, F_diag_list, dataset_val, logger):

    args_fisher = {}
    is_yolo = args.get('model', '').lower().startswith('yolov8')
    args_fisher['eta'] = 0.01  
    args_fisher['T'] = args.get('fisher_steps') or 2000
    args_fisher['eval_interval'] = args.get('fisher_eval_interval') if args.get('fisher_eval_interval') is not None else 100
    print(f"[FedFisher Diag] optimization steps={args_fisher['T']} eval_interval={args_fisher['eval_interval']}")
    grad_diag_sum = torch.zeros(d).to(args['device'])
    F_diag_sum = torch.zeros(d).to(args['device'])
    model_vector_sum = torch.zeros(d).to(args['device'])
    total_diag_comm = 0
    diversity_enabled = bool(
        is_yolo and args.get('bdd100k_fisher_diagnostics', True) and n > 1)
    normalized_diag_sum = None
    diversity_norms = []
    diversity_means = []

    for i in _progress(range(n), desc='FedFisher Diag aggregate', unit='client'):
        F_diag_source = move_bdd100k_tensor_to(
            F_diag_list[i], F_diag_sum.device, args)
        model_vector_source = move_bdd100k_tensor_to(
            model_vectors[i], model_vector_sum.device, args)
        if diversity_enabled:
            diagnostic_started = time.perf_counter()
            source_float = F_diag_source.float()
            source_norm = source_float.norm().clamp_min(1e-12)
            if normalized_diag_sum is None:
                normalized_diag_sum = torch.zeros_like(source_float)
            normalized_diag_sum.add_(source_float / source_norm)
            diversity_norms.append(float(source_norm))
            diversity_means.append(float(source_float.mean()))
            del source_float, source_norm
            add_bdd100k_diagnostic_time(
                args, time.perf_counter() - diagnostic_started)
        F_diag_quantized = quantize_layer(F_diag_source,net_glob,15)
        model_vector_quantized = quantize_layer(model_vector_source,net_glob,15)
        grad_diag = F_diag_quantized*model_vector_quantized
        grad_diag_sum += grad_diag
        F_diag_sum += F_diag_quantized
        model_vector_sum += p[i]*model_vector_quantized
        total_diag_comm = total_diag_comm + model_vector_quantized.numel() * 16 / (8*1024*1024) + F_diag_quantized.numel() * 16 / (8*1024*1024)
        del (F_diag_source, model_vector_source, F_diag_quantized,
             model_vector_quantized, grad_diag)

    if diversity_enabled:
        diagnostic_started = time.perf_counter()
        mean_pairwise_cosine = float(
            (normalized_diag_sum.square().sum() - n) /
            max(n * (n - 1), 1))
        norm_mean = max(float(np.mean(diversity_norms)), 1e-12)
        diagonal_mean = max(abs(float(np.mean(diversity_means))), 1e-12)
        print('[YOLO Diag client diversity] '
              f'mean_pairwise_cosine={mean_pairwise_cosine:.6f} '
              f'norm_cv={np.std(diversity_norms) / norm_mean:.6f} '
              f'mean_curvature_cv='
              f'{np.std(diversity_means) / diagonal_mean:.6f}')
        del normalized_diag_sum
        add_bdd100k_diagnostic_time(
            args, time.perf_counter() - diagnostic_started)


    fisher_avg_model = copy.deepcopy(net_glob)
    fedavg_quantized_model = copy.deepcopy(net_glob)
    vector_to_parameters(model_vector_sum,fedavg_quantized_model.parameters())
    if is_yolo:
        diagnostic_started = time.perf_counter()
        initial_acc, _ = test_img(
            fedavg_quantized_model, dataset_val, args, verbose=False)
        args_fisher['initial_val'] = float(initial_acc)
        print('[YOLO Diag initialization] deterministic server subset: '
              f'FP16_FedAvg_mAP50={float(initial_acc):.4f}%')
        add_bdd100k_diagnostic_time(
            args, time.perf_counter() - diagnostic_started)
    fisher_avg = one_shot_fisher_diag(fedavg_quantized_model, F_diag_sum, grad_diag_sum, p, dataset_val, args_fisher, args)
    vector_to_parameters(fisher_avg,fisher_avg_model.parameters())

    return fisher_avg_model, total_diag_comm


def get_fisher_kfac_model(d, n, p, args, net_glob, models, model_vectors, F_kfac_list, dataset_val, dataset_train, logger):
    
    args_fisher = {}
    is_yolo = args.get('model', '').lower().startswith('yolov8')
    if is_yolo:
        args_fisher['eta'] = args.get('yolo_kfac_lr', 0.001)
    else:
        args_fisher['eta'] = 0.01
    args_fisher['damping'] = (
        args.get('yolo_kfac_damping', 1e-6) if is_yolo else 0.01)
    if args_fisher['eta'] <= 0:
        raise ValueError('KFAC server learning rate must be positive.')
    if args_fisher['damping'] <= 0:
        raise ValueError('KFAC server damping must be positive.')
    args_fisher['lambda'] = 0
    args_fisher['T'] = args.get('fisher_steps') or 2000
    args_fisher['eval_interval'] = args.get('fisher_eval_interval') if args.get('fisher_eval_interval') is not None else 100
    print(f"[FedFisher KFAC] learning_rate={args_fisher['eta']} "
          f"damping={args_fisher['damping']} "
          f"optimization_steps={args_fisher['T']} "
          f"eval_interval={args_fisher['eval_interval']}")
    model_vector_sum = torch.zeros(d).to(args['device'])
    model_vector_sum_fp32 = (
        torch.zeros(d).to(args['device']) if is_yolo else None)

    for i in _progress(range(n), desc='FedFisher KFAC model avg', unit='client'):
        model_vector_source = move_bdd100k_tensor_to(
            model_vectors[i], model_vector_sum.device, args)
        if is_yolo:
            model_vector_sum_fp32 += p[i] * model_vector_source
        model_vector_quantized = quantize_layer(
            model_vector_source, net_glob, 15)
        model_vector_sum += p[i]*model_vector_quantized
        del model_vector_source, model_vector_quantized

    fedavg_quantized_model = copy.deepcopy(net_glob)
    vector_to_parameters(model_vector_sum,fedavg_quantized_model.parameters())
    if is_yolo:
        diagnostic_started = time.perf_counter()
        fedavg_fp32_model = copy.deepcopy(net_glob)
        vector_to_parameters(
            model_vector_sum_fp32, fedavg_fp32_model.parameters())
        fp32_acc, _ = test_img(
            fedavg_fp32_model, dataset_val, args, verbose=False)
        quantized_acc, _ = test_img(
            fedavg_quantized_model, dataset_val, args, verbose=False)
        quantization_delta = (
            (model_vector_sum - model_vector_sum_fp32).norm() /
            model_vector_sum_fp32.norm().clamp_min(1e-12)).item()
        args['_yolo_kfac_initial_val'] = float(quantized_acc)
        print('[YOLO KFAC initialization] deterministic server subset: '
              f'FP32_FedAvg_mAP50={float(fp32_acc):.4f}% '
              f'FP16_FedAvg_mAP50={float(quantized_acc):.4f}% '
              f'quantization_relative_l2={quantization_delta:.6e}')
        del fedavg_fp32_model
        del model_vector_sum_fp32
        add_bdd100k_diagnostic_time(
            args, time.perf_counter() - diagnostic_started)
    F_kfac_list_comp, grad_avg_comp, total_kfac_comm = compress_fisher_kfac(args, F_kfac_list, models, model_vectors, dataset_train,p)
    fisher_avg_model = copy.deepcopy(net_glob)
    fisher_avg = one_shot_fisher_kfac(fedavg_quantized_model, F_kfac_list_comp, grad_avg_comp, p, dataset_val, args_fisher, args)
    vector_to_parameters(fisher_avg,fisher_avg_model.parameters())

    return fisher_avg_model, total_kfac_comm









def get_dense_model(d, n, p, args, net_glob, models, model_vectors, dataset_val, filename):
    
    args['dataset'] = args['dataset'].lower()
    save_dir_str = filename
    fedavg_model = get_fedavg_model(d, n, p, args, net_glob, model_vectors)
    global_model = copy.deepcopy(fedavg_model)
    global_model.train()

    model_list = []
    for i in _progress(range(len(models)), desc='Dense ensemble build', unit='model'):
        net =copy.deepcopy(net_glob)
        net.load_state_dict(models[i].state_dict())
        net.eval()
        # Dense teachers are never optimized. Freezing their parameters keeps
        # gradients with respect to the synthesized images while avoiding one
        # redundant parameter-gradient tensor for every client model.
        for parameter in net.parameters():
            parameter.requires_grad_(False)
        model_list.append(net)

    ensemble_model = Ensemble(model_list,p)
    # data generator
    nz = 256
    nc = 3 if "cifar" in args['dataset'] or args['dataset'] == "svhn" or "cinic" in args['dataset'] else 1
    img_size = 32 if "cifar" in args['dataset'] or args['dataset'] == "svhn" or "cinic" in args['dataset']  else 28
    generator = Generator(nz=nz, ngf=64, img_size=img_size, nc=nc).cuda()
    img_size2 = (3, 32, 32) if "cifar" in args['dataset'] or args['dataset'] == "svhn" or "cinic" in args['dataset'] else (1, 28, 28)
    synthesizer = AdvSynthesizer(ensemble_model, model_list, global_model, generator,
                                  nz=nz, num_classes=args['n_c'], img_size=img_size2,
                                  iterations=30, lr_g=1e-3,
                                    synthesis_batch_size=256,   # 原参数
                                #   synthesis_batch_size=32,    # 显存受限参数
                                    sample_batch_size=256,  # 原参数
                                #   sample_batch_size=64,    # 显存受限参数
                                  adv=0.5, bn=1, oh=1,
                                  save_dir=save_dir_str, dataset=args['dataset'],p=p)

    # &&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&
    criterion = KLDiv(T=20)
    lr_dense = 0.01 # 原参数
    # if(args['model'] == 'ResNet18' and args['use_pretrained'] == True):
    # if args['model'] == 'resnet18':
    # if 'resnet' in args['model'].lower():
    #     lr_dense = 0.001
    # else:
    #     lr_dense = 0.01

    optimizer = torch.optim.SGD(global_model.parameters(), lr=lr_dense, momentum=0.9)
    global_model.train()
    distill_acc = []
    distill_loss = []
    cur_ep = 0
    sum_acc_test_best = 0
    dense_model = copy.deepcopy(global_model)

    for epoch in _progress(range(20), desc='Dense distillation', unit='epoch'):
        synthesizer.gen_data(cur_ep)  # g_steps
        cur_ep += 1
        kd_train(synthesizer, [global_model, ensemble_model], criterion, optimizer)  # # kd_steps
        print ("Epoch No.", epoch)
        sum_acc_test, sum_loss_test = test_img(global_model, dataset_val, args)
        if(sum_acc_test > sum_acc_test_best):
          sum_acc_test_best = sum_acc_test
          dense_model = copy.deepcopy(global_model)
        distill_acc.append(sum_acc_test)
        distill_loss.append(sum_loss_test)
        
    return dense_model



def get_one_shot_model(alg,d,n,p,args,net_glob, models, model_vectors, F_kfac_list, F_diag_list, dataset_val,dataset_train, dataset_train_global, dataset_test_global, filename, net_cls_counts, logger):
    
    # >>> 【核心修复】：聚合 PyTorch BatchNorm 层的 running_mean 和 running_var <<<
    # if 'resnet' in args.get('model', '').lower():
    model_name_lower = args.get('model', '').lower()
    if 'resnet' in model_name_lower or 'yolo' in model_name_lower:
        with torch.no_grad():
            for buffer_name, buffer in net_glob.named_buffers():
                avg_buffer = torch.zeros_like(buffer, dtype=torch.float32)
                for i in _progress(range(n), desc='Aggregate BN buffers', unit='client', leave=False):
                    local_buffer = move_bdd100k_tensor_to(
                        dict(models[i].named_buffers())[buffer_name],
                        avg_buffer.device, args).to(dtype=torch.float32)
                    avg_buffer += p[i] * local_buffer
                    del local_buffer
                buffer.copy_(avg_buffer.to(buffer.dtype))

    # 计算标准的客户端模型上传开销 (MB)：n个客户端 * d个参数 * FP32位数 / 换算MB
    upload_comm = n * d * 32 / (8 * 1024 * 1024)

    if(alg=='fedavg'):
        return get_fedavg_model(d, n, p, args, net_glob, model_vectors), upload_comm
    elif(alg == 'fedfisher_diag'):
        return get_fisher_diag_model(d, n, p, args, net_glob, model_vectors, F_diag_list, dataset_val, logger)
    elif(alg == 'fedfisher_kfac'):
        return get_fisher_kfac_model(d, n, p, args, net_glob, models, model_vectors, F_kfac_list, dataset_val, dataset_train, logger)
    elif(alg == 'dense'):
        return get_dense_model(d, n, p, args, net_glob, models, model_vectors, dataset_val, filename), upload_comm
    return
