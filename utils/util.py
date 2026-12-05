import argparse
import random
import torch
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import sys
from sklearn.ensemble import RandomForestClassifier
from mblearn import AttackModels, ShadowModels
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# 自定义一个函数，将字符串转换为布尔值
def str_to_bool(value):
    if value.lower() in ('true', '1', 't', 'y', 'yes'):
        return True
    elif value.lower() in ('false', '0', 'f', 'n', 'no'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')
    
# 按照相同seed随机置乱训练集和测试集
def shuffle_two_lists(list1, list2, seed=None):
    """
    将列表1随机打乱，然后将列表2按照列表1的打乱顺序进行同样的打乱
    
    参数:
        list1: 第一个列表
        list2: 第二个列表
        seed: 随机种子（可选）
        
    返回:
        shuffled_list1: 打乱后的列表1
        shuffled_list2: 打乱后的列表2
    """
    if len(list1) != len(list2):
        raise ValueError("两个列表的长度必须相同!")
    # 创建一个索引列表
    indices = list(range(len(list1)))
    # 设置随机种子并打乱索引
    random.seed(seed)
    random.shuffle(indices)
    # 根据打乱的索引重新排列两个列表
    shuffled_list1 = [list1[i] for i in indices]
    shuffled_list2 = [list2[i] for i in indices]
    return shuffled_list1, shuffled_list2

def calculate_list_size(lst):
    """
    计算列表的通信开销，单位为MB。
    
    :param lst: 输入列表
    :return: 列表的字节数，单位为MB
    """
    # 获取列表本身的大小
    total_size = sys.getsizeof(lst)
    
    # 获取列表中每个元素的大小并累加
    for item in lst:
        total_size += sys.getsizeof(item)
    
    # 将字节数转换为MB（1MB = 1024 * 1024 字节）
    total_mb = total_size / (1024 * 1024)
    return total_mb

def get_model_size(model):
    """
    计算 PyTorch 模型的大小，单位为 MB。

    Args:
        model: PyTorch 模型。

    Returns:
        float: 模型的大小，单位为 MB。
    """
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    total_size_bytes = param_size + buffer_size
    total_size_mb = total_size_bytes / (1024 * 1024)
    return total_size_mb

def get_item_size(item):
    total_size = sys.getsizeof(item)
    total_size_mb = total_size / (1024 * 1024)
    return total_size_mb

def get_F_kfac_list_size(F_kfac_list):
    total_bytes = 0

    for F_kfac in F_kfac_list:
        for layer_id, tensors in F_kfac.data.items():
            if isinstance(tensors, list) or isinstance(tensors, tuple):
                for tensor in tensors:
                    if isinstance(tensor, torch.Tensor):
                        num_elements = tensor.numel()
                        dtype = tensor.dtype
                        bytes_per_element = 0
                        if dtype == torch.float32:
                            bytes_per_element = 4
                        elif dtype == torch.float16:
                            bytes_per_element = 2
                        elif dtype == torch.float64:
                            bytes_per_element = 8
                        elif dtype == torch.int8:
                            bytes_per_element = 1
                        elif dtype == torch.int16:
                            bytes_per_element = 2
                        elif dtype == torch.int32:
                            bytes_per_element = 4
                        elif dtype == torch.int64:
                            bytes_per_element = 8
                        total_bytes += num_elements * bytes_per_element
            elif isinstance(tensors, torch.Tensor): # 处理 F_kfac.data[layer_id] 直接是张量的情况（虽然不常见）
                num_elements = tensors.numel()
                dtype = tensors.dtype
                bytes_per_element = 0
                if dtype == torch.float32:
                    bytes_per_element = 4
                elif dtype == torch.float16:
                    bytes_per_element = 2
                elif dtype == torch.float64:
                    bytes_per_element = 8
                elif dtype == torch.int8:
                    bytes_per_element = 1
                elif dtype == torch.int16:
                    bytes_per_element = 2
                elif dtype == torch.int32:
                    bytes_per_element = 4
                elif dtype == torch.int64:
                    bytes_per_element = 8
                total_bytes += num_elements * bytes_per_element

    # 将总的字节数转换为 MB
    total_mb = total_bytes / (1024 * 1024)

    print(f"F-kfac 实际存储的数据开销: {total_mb:.4f} MB")

    return total_mb


def mia_attack(
    # old_net,
    new_net,
    dataset_train,
    selected_clients_idx,
    unlearned_clients_idx,
    args):
    """Perform membership inference attack.
    Args:
        old_parameters: List of old parameters.
        new_parameters: List of new parameters.
        args: Arguments.
    Returns:
        acc, precision, recall
    """
    # move the old and new model to cpu
    new_net.eval()
    new_net.cpu()

    # create the unlearned data loader
    unle_datasets = [dataset_train[cid] for cid in unlearned_clients_idx]
    unle_dloaders = [DataLoader(unle_datasets[i], batch_size=args['bs'], shuffle=True) for i in range(len(unle_datasets))]

    # create the learned data loader
    le_datasets = [dataset_train[cid] for cid in range(
        len(dataset_train)) if cid in selected_clients_idx]
    le_dloaders = [DataLoader(le_datasets[i], batch_size=args['bs'], shuffle=True) for i in range(len(le_datasets))]

    rf_attack = RandomForestClassifier(n_estimators=100)
    attacker = AttackModels(
        target_classes=args['n_c'], attack_learner=rf_attack)
    # randomly get 100 samples from the learned data loader to train the attack model
    x, y = [], []
    for cid in range(len(le_dloaders)):
        for images, labels in le_dloaders[cid]:
            x.append(images.numpy().reshape(images.shape[0], -1))
            y.append(labels.numpy())
            if len(x) > 100000:
                break

    x = np.concatenate(x)
    y = np.concatenate(y)

    sh = ShadowModels(x, y, n_models=5, target_classes=args['n_c'],
                      learner=RandomForestClassifier(n_estimators=100))
    attacker.fit(sh.results)

    # get the output of the learned data loader and unlearned data loader from the new model
    x_mem, y_mem = [], []
    for cid in range(len(le_dloaders)):
        for images, labels in le_dloaders[cid]:
            output = new_net(images)
            output = torch.nn.functional.softmax(output, dim=1)
            x_mem.append(output.detach().numpy())
            y_mem.append(labels.numpy())
            if len(x_mem) > 100000:
                break

    x_mem = np.concatenate(x_mem)
    y_mem = np.concatenate(y_mem)

    x_nonmem, y_nonmem = [], []
    for cid in range(len(unle_dloaders)):
        for images, labels in unle_dloaders[cid]:
            output = new_net(images)
            output = torch.nn.functional.softmax(output, dim=1)
            x_nonmem.append(output.detach().numpy())
            y_nonmem.append(labels.numpy())

    x_nonmem = np.concatenate(x_nonmem)
    y_nonmem = np.concatenate(y_nonmem)

    res_mem = attacker.predict(x_mem, y_mem, batch=True)
    res_nonmem = attacker.predict(x_nonmem, y_nonmem, batch=True)
    ave_acc, ave_precision, ave_recall, ave_f1score, ave_auc = [], [], [], [], []
    for _ in range(100):
        rand_index = np.random.choice(
            len(res_mem), len(res_nonmem), replace=False)
        y_pred = np.concatenate(
            (np.argmax(res_mem[rand_index], axis=1), np.argmax(res_nonmem, axis=1)))
        y_true = np.concatenate(
            (np.ones_like(y_mem[rand_index]), np.zeros_like(y_nonmem)))
        ave_acc.append(accuracy_score(y_true, y_pred))
        ave_precision.append(precision_score(y_true, y_pred))
        ave_recall.append(recall_score(y_true, y_pred))
        ave_f1score.append(f1_score(y_true, y_pred))
        ave_auc.append(roc_auc_score(y_true, y_pred))

    metrics = {
        "acc": np.mean(ave_acc),
        "precision": np.mean(ave_precision),
        "recall": np.mean(ave_recall),
        "f1_score": np.mean(ave_f1score),
        "auc": np.mean(ave_auc)
    }

    return metrics


def output_result(metrics_list):
    # 计算平均值和标准差
    mean = np.mean(metrics_list)
    std_dev = np.std(metrics_list)

    # 输出结果，格式为 50.06 ± 1.40
    print(f"{mean:.4f} ± {std_dev:.4f}")
    return f"{mean:.4f} ± {std_dev:.4f}"