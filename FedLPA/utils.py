import glob
import json
import logging
import os
import random
from collections import OrderedDict
from math import sqrt

import numpy as np
import torch
import torch.utils.data as data
import torchvision.transforms as transforms
from sklearn.metrics import confusion_matrix
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset, random_split

from datasets import CIFAR10_truncated, MNIST_truncated, SVHN_custom

logger = logging.getLogger()
logger.setLevel(logging.INFO)


def mkdirs(dirpath):
    try:
        os.makedirs(dirpath)
    except Exception as _:
        pass


def load_mnist_data(datadir):

    transform = transforms.Compose([transforms.ToTensor()])

    mnist_train_ds = MNIST_truncated(datadir, train=True, download=True, transform=transform)
    mnist_test_ds = MNIST_truncated(datadir, train=False, download=True, transform=transform)

    X_train, y_train = mnist_train_ds.data, mnist_train_ds.target
    X_test, y_test = mnist_test_ds.data, mnist_test_ds.target

    X_train = X_train.data.numpy()
    y_train = y_train.data.numpy()
    X_test = X_test.data.numpy()
    y_test = y_test.data.numpy()

    return (X_train, y_train, X_test, y_test)


def load_svhn_data(datadir):

    transform = transforms.Compose([transforms.ToTensor()])

    svhn_train_ds = SVHN_custom(datadir, train=True, download=True, transform=transform)
    svhn_test_ds = SVHN_custom(datadir, train=False, download=True, transform=transform)

    X_train, y_train = svhn_train_ds.data, svhn_train_ds.target
    X_test, y_test = svhn_test_ds.data, svhn_test_ds.target

    # X_train = X_train.data.numpy()
    # y_train = y_train.data.numpy()
    # X_test = X_test.data.numpy()
    # y_test = y_test.data.numpy()

    return (X_train, y_train, X_test, y_test)


def load_cifar10_data(datadir):

    transform = transforms.Compose([transforms.ToTensor()])

    cifar10_train_ds = CIFAR10_truncated(datadir, train=True, download=True, transform=transform)
    cifar10_test_ds = CIFAR10_truncated(datadir, train=False, download=True, transform=transform)

    X_train, y_train = cifar10_train_ds.data, cifar10_train_ds.target
    X_test, y_test = cifar10_test_ds.data, cifar10_test_ds.target

    # y_train = y_train.numpy()
    # y_test = y_test.numpy()

    return (X_train, y_train, X_test, y_test)


def load_femnist_data(datadir, min_samples=100, train_ratio=0.8, num_clients=20):
    """
    处理Leaf FEMNIST数据集为PyTorch DataLoader格式
    参数：
        data_dir: 包含所有JSON文件的目录路径
        min_samples: 客户端最小样本数要求
        train_ratio: 训练集比例
        num_clients: 总客户端数
    返回：
        train_loaders: 各客户端训练集DataLoader列表
        test_loaders: 各客户端测试集DataLoader列表
    """
    # 获取所有JSON文件路径
    json_files = glob.glob(os.path.join(datadir, "*.json"))

    dataset_train_all = []
    dataset_test_all = []
    u_train = []
    u_test = []
    all_data = []
    all_labels = []
    idx_train_all = []
    idx_test_all = []

    sum_samples = 0
    user_samples = []    # 每个客户端的样本数

    # 用于存储所有用户的数据
    all_users_data = []

    for file_path in json_files:
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        # 遍历每个用户
        for user_id, num_samples in zip(data["users"], data["num_samples"]):
            if num_samples < min_samples:
                continue  # 跳过样本不足的客户端
            
            # 获取用户数据
            user_data = data["user_data"][user_id]
            features = torch.tensor(user_data["x"], dtype=torch.float32)
            labels = torch.tensor(user_data["y"], dtype=torch.long)

            if len(features.shape) == 2:
                features = features.view(-1, 1, 28, 28)
            
            # 将用户数据保存到列表
            all_users_data.append((features, labels))
            

    # 采样率为0.01进行采样部分users进行联邦学习
    sampled_users_data = random.sample(all_users_data, int(len(all_users_data)*0.1))
    all_users_data = sampled_users_data   # 之前都使用的是完整femnist数据集all_users_data，为了保持一致这里也使用all_users_data
    
    # 按照每个客户端的数据进行数据集分割
    for idx, (features, labels) in enumerate(all_users_data):

        print(f'features shape:{features.shape}')

        dataset = TensorDataset(features, labels)

        # 计算样本数
        sum_samples += len(dataset)
        user_samples.append(len(dataset))

        # 计算分割大小
        train_size = int(train_ratio * len(dataset))
        test_size = len(dataset) - train_size
        
        # 随机分割数据集
        train_dataset, test_dataset = random_split(
            dataset, [train_size, test_size],
            generator=torch.Generator().manual_seed(42)  # 固定随机种子保证可重复性
        )

        dataset_train_all.append(train_dataset)
        dataset_test_all.append(test_dataset)
        u_train.append(len(train_dataset))
        u_test.append(len(test_dataset))
        idx_train_all.extend([idx]*len(train_dataset))
        idx_test_all.extend([idx]*len(test_dataset))


    print(f"共处理 {len(dataset_train_all)} 个客户端")
    print(f"实际使用的采样后数据集总样本数 {sum_samples} ")
    print(f"每个客户端样本数列表 {user_samples} ")

    # all_data_tensor = torch.cat(all_data, dim=0)
    # all_labels_tensor = torch.cat(all_labels, dim=0)
    

    dataset_train, dataset_test = ConcatDataset(dataset_train_all), ConcatDataset(dataset_test_all)
    X_train = torch.stack([data[0] for data in dataset_train])
    print(f'X_train.shape:{X_train.shape}')
    y_train = torch.stack([data[1] for data in dataset_train])
    print(f'y_train.shape:{y_train.shape}')
    X_test = torch.stack([data[0] for data in dataset_test])
    y_test = torch.stack([data[1] for data in dataset_test])
    idx_train = torch.tensor(idx_train_all)
    idx_test = torch.tensor(idx_test_all)

    torch.save((X_train, y_train, idx_train), '../data/femnist_train.pt')
    torch.save((X_test, y_test, idx_test), '../data/femnist_test.pt')


    X_train = X_train.data.numpy()
    y_train = y_train.data.numpy()
    u_train = np.array(u_train)
    print(f'u_train:{u_train}')
    X_test = X_test.data.numpy()
    y_test = y_test.data.numpy()
    u_test = np.array(u_test)
    print(f'u_test:{u_test}')
    print(f'len_u_test:{len(u_test)}')

    # idx_train = np.array(idx_train_all)
    # idx_test = np.array(idx_test_all)

    # np.save('./data/femnist_train.npy', (X_train, y_train, idx_train))
    # np.save('./data/femnist_test.npy', (X_test, y_test, idx_test))

    # train_ds_global = dataset_train
    # test_ds_global = dataset_test

    train_ds_global = dataset_train
    test_ds_global = dataset_test

    train_dl_global = DataLoader(dataset=train_ds_global, batch_size=64, shuffle=True)
    test_dl_global = DataLoader(dataset=test_ds_global, batch_size=len(test_ds_global), shuffle=False)

    return (X_train, y_train, u_train, X_test, y_test, u_test, train_dl_global, test_dl_global, train_ds_global, test_ds_global)


def record_net_data_stats(y_train, net_dataidx_map, logdir):

    net_cls_counts = {}

    for net_i, dataidx in net_dataidx_map.items():
        unq, unq_cnt = np.unique(y_train[dataidx], return_counts=True)
        tmp = {unq[i]: unq_cnt[i] for i in range(len(unq))}
        net_cls_counts[net_i] = tmp

    logger.info('Data statistics: %s' % str(net_cls_counts))

    return net_cls_counts


def partition_data(dataset, datadir, logdir, partition, n_parties, beta=0.4):
    #np.random.seed(2020)
    #torch.manual_seed(2020)

    if dataset == 'mnist':
        X_train, y_train, X_test, y_test = load_mnist_data(datadir)
    elif dataset == 'cifar10':
        X_train, y_train, X_test, y_test = load_cifar10_data(datadir)
    elif dataset == 'svhn':
        X_train, y_train, X_test, y_test = load_svhn_data(datadir)
    elif dataset == 'femnist':
        X_train, y_train, u_train, X_test, y_test, u_test, \
        train_dl_global, test_dl_global, train_ds_global, test_ds_global = load_femnist_data(datadir, num_clients=n_parties)
    else:
        raise ValueError(f"Unsupported FedLPA dataset: {dataset}")

    n_train = y_train.shape[0]

    if partition == "homo":
        idxs = np.random.permutation(n_train)
        batch_idxs = np.array_split(idxs, n_parties)
        net_dataidx_map = {i: batch_idxs[i] for i in range(n_parties)}


    elif partition == "noniid-labeldir":
        K = 10
        net_dataidx_map = {}
        p_client = np.zeros((n_parties, K))

        for i in range(n_parties):
            p_client[i] = np.random.dirichlet(np.repeat(beta, K))
        idx_batch = [[] for _ in range(n_parties)]

        for k in range(K):
            idx_k = np.where(y_train == k)[0]
            np.random.shuffle(idx_k)
            proportions = p_client[:, k]
            proportions = proportions / proportions.sum()
            proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
            idx_batch = [idx_j + idx.tolist() for idx_j, idx in zip(idx_batch, np.split(idx_k, proportions))]

        for j in range(n_parties):
            np.random.shuffle(idx_batch[j])
            net_dataidx_map[j] = idx_batch[j]

    elif partition == "real" and dataset == "femnist":                          # Femnist数据集的处理，将FeMNSIT数据集用户划分到num_user中
        num_user = u_train.shape[0]
        user = np.zeros(num_user+1,dtype=np.int32)
        for i in range(1,num_user+1):
            user[i] = user[i-1] + u_train[i-1]     # user中元素代表每个user数据条目的起始索引，u_train代表每个用户的数据条目数
        no = np.random.permutation(num_user)           # 生成一个从 0 到 num_user-1 的随机排列（不重复）
        batch_idxs = np.array_split(no, n_parties)      # 将数组 no 分成 n_parties 个大致相等的部分（把 users 分配到 party 中）
        net_dataidx_map = {i:np.zeros(0,dtype=np.int32) for i in range(n_parties)}
        for i in range(n_parties):
            for j in batch_idxs[i]:
                net_dataidx_map[i]=np.append(net_dataidx_map[i], np.arange(user[j], user[j+1]))
                
    else:
        raise ValueError(f"Unsupported FedLPA partition for {dataset}: {partition}")

    traindata_cls_counts = record_net_data_stats(y_train, net_dataidx_map, logdir)

    if dataset == 'femnist':
        return (X_train, y_train, X_test, y_test, net_dataidx_map, traindata_cls_counts, \
                    train_dl_global, test_dl_global, train_ds_global, test_ds_global)
    else:
        return (X_train, y_train, X_test, y_test, net_dataidx_map, traindata_cls_counts)


def compute_accuracy(model, dataloader, get_confusion_matrix=False, moon_model=False, device="cpu"):

    was_training = False
    if model.training:
        model.eval()
        was_training = True

    true_labels_list, pred_labels_list = np.array([]), np.array([])

    if type(dataloader) == type([1]):
        pass
    else:
        dataloader = [dataloader]

    correct, total = 0, 0
    with torch.no_grad():
        for tmp in dataloader:
            for batch_idx, (x, target) in enumerate(tmp):
                x, target = x.to(device), target.to(device,dtype=torch.int64)
                if moon_model:
                    _, _, out = model(x)
                else:
                    out = model(x)
                _, pred_label = torch.max(out.data, 1)

                total += x.data.size()[0]
                correct += (pred_label == target.data).sum().item()

                if device == "cpu":
                    pred_labels_list = np.append(pred_labels_list, pred_label.numpy())
                    true_labels_list = np.append(true_labels_list, target.data.numpy())
                else:
                    pred_labels_list = np.append(pred_labels_list, pred_label.cpu().numpy())
                    true_labels_list = np.append(true_labels_list, target.data.cpu().numpy())

    if get_confusion_matrix:
        conf_matrix = confusion_matrix(true_labels_list, pred_labels_list)

    if was_training:
        model.train()

    if get_confusion_matrix:
        return correct/float(total), conf_matrix

    return correct/float(total)


class AddGaussianNoise(object):
    def __init__(self, mean=0., std=1., net_id=None, total=0):
        self.std = std
        self.mean = mean
        self.net_id = net_id
        self.num = int(sqrt(total))
        if self.num * self.num < total:
            self.num = self.num + 1

    def __call__(self, tensor):
        if self.net_id is None:
            return tensor + torch.randn(tensor.size()) * self.std + self.mean
        else:
            tmp = torch.randn(tensor.size())
            filt = torch.zeros(tensor.size())
            size = int(28 / self.num)
            row = int(self.net_id / size)
            col = self.net_id % size
            for i in range(size):
                for j in range(size):
                    filt[:,row*size+i,col*size+j] = 1
            tmp = tmp * filt
            return tensor + tmp * self.std + self.mean

    def __repr__(self):
        return self.__class__.__name__ + '(mean={0}, std={1})'.format(self.mean, self.std)


def get_dataloader(dataset, datadir, train_bs, test_bs, dataidxs=None, noise_level=0, net_id=None, total=0):
    if dataset in ('mnist', 'femnist'):
        dl_obj = MNIST_truncated

        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
            AddGaussianNoise(0., noise_level, net_id, total)])

        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
            AddGaussianNoise(0., noise_level, net_id, total)])

    elif dataset == 'svhn':
        dl_obj = SVHN_custom
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            AddGaussianNoise(0., noise_level, net_id, total)])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            AddGaussianNoise(0., noise_level, net_id, total)])

    elif dataset == 'cifar10':
        dl_obj = CIFAR10_truncated

        normalize = transforms.Normalize(mean=[0.491, 0.482, 0.447],
                                      std=[0.247, 0.243, 0.262])
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            normalize,
            AddGaussianNoise(0., noise_level, net_id, total),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            normalize,
            AddGaussianNoise(0., noise_level, net_id, total)])

    else:
        raise ValueError(f"Unsupported FedLPA dataset: {dataset}")

    train_ds = dl_obj(datadir, dataidxs=dataidxs, train=True, transform=transform_train, download=True)
    test_ds = dl_obj(datadir, train=False, transform=transform_test, download=True)

    train_dl = data.DataLoader(dataset=train_ds, batch_size=train_bs, shuffle=True, drop_last=False)
    test_dl = data.DataLoader(dataset=test_ds, batch_size=test_bs, shuffle=False, drop_last=False)

    return train_dl, test_dl, train_ds, test_ds


def compute_model_num(model: OrderedDict):
    total_num = 0
    for param_name, param_tensor in model.items():
        total_num += param_tensor.numel()
    return total_num  # 返回数量
