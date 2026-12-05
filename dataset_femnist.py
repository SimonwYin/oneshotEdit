'''
Author: xmasker
Date: 2025-05-26 21:50:26
'''
import os
import glob
import json
import random
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import transforms

def process_leaf_femnist(data_dir, min_samples=100, train_ratio=0.8, num_clients=20):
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
    json_files = glob.glob(os.path.join(data_dir, "*.json"))

    dataset_train_all = []
    dataset_test_all = []

    sum_samples = 0
    client_samples = []    # 每个客户端的样本数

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

    # 打乱用户数据顺序
    random.shuffle(all_users_data)
    # 采样率为0.5进行采样部分users进行联邦学习
    sampled_users_data = random.sample(all_users_data, int(len(all_users_data)*0.5))
    all_users_data = sampled_users_data   # 之前都使用的是完整femnist数据集all_users_data，为了保持一致这里也使用all_users_data

    # 计算每个客户端的样本数量
    samples_per_client = len(all_users_data) // num_clients
    remainder = len(all_users_data) % num_clients
    
    # 分配用户数据到各客户端
    client_data = []
    start_idx = 0
    for i in range(num_clients):
        end_idx = start_idx + samples_per_client + (1 if i < remainder else 0)
        client_data.append(all_users_data[start_idx:end_idx])
        start_idx = end_idx
    
    # 按照每个客户端的数据进行数据集分割
    for client in client_data:
        features = torch.cat([item[0] for item in client], dim=0)
        labels = torch.cat([item[1] for item in client], dim=0)
        
        dataset = TensorDataset(features, labels)

        # 计算样本数
        sum_samples += len(dataset)
        client_samples.append(len(dataset))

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

    print(f"共处理 {len(dataset_train_all)} 个客户端")
    print(f"实际使用的采样后数据集总样本数 {sum_samples} ")
    print(f"每个客户端样本数 {client_samples} ")

    return dataset_train_all, dataset_test_all, None
