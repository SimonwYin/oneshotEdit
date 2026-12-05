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
import os
import json
from data import get_dataset
from dataset_femnist import process_leaf_femnist
from models import get_model
from run_one_shot_algs import get_one_shot_model
from utils.compute_accuracy import test_img
import logging
from utils.util import str_to_bool, calculate_list_size, get_model_size, get_item_size, get_F_kfac_list_size, mia_attack, output_result


class LocalUpdate(object):
    def __init__(self, args, dataset=None):
        self.args = args
        self.loss_func = nn.CrossEntropyLoss()
        self.dataset = dataset
        self.ldr_train = DataLoader(dataset, batch_size=self.args['bs'], shuffle=True)
        self.transform_train = transforms.Compose([transforms.RandomCrop(32, padding=4),transforms.RandomHorizontalFlip(),])

    def train(self, net):
        net.train()
        optimizer = torch.optim.SGD(net.parameters(), lr=self.args['eta'], momentum = 0.9)
        step_count = 0
        for epoch in range(self.args['local_epochs']):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(self.args['device']), labels.to(self.args['device'])
                if(self.args['augmentation']==True):
                    images = self.transform_train(images)
                optimizer.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            print ("Epoch No. ", epoch, "Loss " , sum(batch_loss)/len(batch_loss))
            if epoch == self.args['local_epochs'] - 1:
                training_loss = sum(batch_loss)/len(batch_loss)
        return net, training_loss


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, choices=['MNIST', 'CIFAR10', 'FeMNIST', 'SVHN'], default='CIFAR10',
                        help="choose from {mnist, fashionmnist, cifar10, cifar100, femnist, svhn}")
    parser.add_argument('--algs_to_run', nargs = '+', type=str, required=True)
    parser.add_argument('--mode', type=str, default='sosa', choices=['no', 'sosa', 'whole'], help="Not F-SOSA or F-SOSA or F-SOSA&IL/UL mode")
    parser.add_argument('--seed', type=int, required=False, default = 42)
    parser.add_argument('--model', type=str, choices=['mnistcnn', 'cnn', 'nistcnn'], default='cnn',
                        help="choose from {mnistcnn, cnn, nistcnn}")
    parser.add_argument('--num_clients', type=int, default=28,
                        help="number of clients (femnist: 28/100)")
    parser.add_argument('--batch_size', type=int, default=64,
                        help="batch size for each client")
    parser.add_argument('--local_epochs', type=int, default=30,
                        help="number of local rounds")
    parser.add_argument('--lr', type=float, default=0.01,
                        help="local learning rate")
    parser.add_argument('--alpha', type=float, default=0.5,
                        help="Dirichlet alpha for non-IID data splitting")
    parser.add_argument('--rho', type=float, default=0.5,
                        help="fraction of clients to participate in each round")
    parser.add_argument('--e_rho', type=float, default=0.5,
                        help="fraction of clients as edge client")
    parser.add_argument('--edit_type', type=str, default="stream", choices=['batch', 'stream'],
                        help="car information edit type")
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help="cuda or cpu")
    parser = parser.parse_args()
    return parser

def FedAvg(w):
    w_avg = copy.deepcopy(w[0])
    for k in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[k] += w[i][k]
        w_avg[k] = torch.div(w_avg[k], len(w))
    return w_avg

def eraser_unlearning(old_client_models, new_client_models, global_model_before_forget, global_model_after_forget):
    # from https://github.com/Liar-Mask/FedAU/blob/main/baselines/federaser_base.py
    old_param_update = dict()#Model Params： oldCM - oldGM_t
    new_param_update = dict()#Model Params： newCM - newGM_t
    new_global_model_state = global_model_after_forget#newGM_t
    return_model_state = dict()#newGM_t + ||oldCM - oldGM_t||*(newCM - newGM_t)/||newCM - newGM_t||
    assert len(old_client_models) == len(new_client_models)
    for layer in global_model_before_forget.keys():
        old_param_update[layer] = 0*global_model_before_forget[layer]
        new_param_update[layer] = 0*global_model_before_forget[layer]
        return_model_state[layer] = 0*global_model_before_forget[layer]
        for ii in range(len(new_client_models)):
            old_param_update[layer] += old_client_models[ii][layer]
            new_param_update[layer] += new_client_models[ii][layer]
        old_param_update[layer] /= (ii+1)#Model Params： oldCM
        new_param_update[layer] /= (ii+1)#Model Params： newCM
        old_param_update[layer] = old_param_update[layer] - global_model_before_forget[layer]#参数： oldCM - oldGM_t
        new_param_update[layer] = new_param_update[layer] - global_model_after_forget[layer]#参数： newCM - newGM_t
        step_length = torch.norm(old_param_update[layer])#||oldCM - oldGM_t||
        step_direction = new_param_update[layer]/torch.norm(new_param_update[layer])#(newCM - newGM_t)/||newCM - newGM_t||
        return_model_state[layer] = new_global_model_state[layer] + step_length*step_direction    
    return return_model_state

def federaser_fl(net_glob, idxs_users, args, dataset_train, dataset_test_global, logger=None, verbose=True):
    acc, loss = -1, -1
    tr_loss = []
    old_ws = [copy.deepcopy(net_glob.state_dict()) for _ in range(args['num_clients'])]
    for iter in range(1):
        net_glob.train()
        loss_locals = []
        w_locals = []
        for idx in idxs_users:
            local = LocalUpdate(args, dataset=dataset_train[i])
            w, loss = local.train(net=copy.deepcopy(net_glob))
            w_locals.append(copy.deepcopy(w.state_dict()))
            loss_locals.append(copy.deepcopy(loss))
            tr_loss.append(loss)
            old_ws[idx] = copy.deepcopy(w.state_dict())
        w_glob = FedAvg(w_locals)
        net_glob.load_state_dict(w_glob)
        loss_avg = sum(loss_locals) / len(loss_locals)
        print('Round {:3d}, Average loss {:.3f}'.format(iter, loss_avg))
        acc, loss = test_img(net_glob, dataset_test_global, args)
    if logger:
        logger.info(f"Before FL: Average loss {loss_avg}, Test Acc. {acc}, Test Loss. {loss}")
    return acc, loss, tr_loss, old_ws

# logging file
logger = logging.getLogger("One-shot Federated Model Editing")
logging.basicConfig(level=logging.INFO,
                    filename='baseline_federaser_results.log',  # 日志文件
                    filemode='w',  # 'w' 表示写入模式（覆盖），'a' 表示追加模式
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S')

# logging.info("This is a test log message.")
parser = parse_args()
seed = parser.seed
dataset = parser.dataset
model_name = parser.model
algs_to_run = parser.algs_to_run
local_epochs = parser.local_epochs
alpha = parser.alpha
num_clients = parser.num_clients
mode = parser.mode
rho = parser.rho
e_rho = parser.e_rho
edit_type = parser.edit_type
lr = parser.lr
print_every_test = 1
print_every_train = 1

# filename = "baseline_ulwithFedEraser_results_"+parser.mode+"_"+str(seed)+"_"+dataset+"_"+model_name+"_"+"_"+str(local_epochs)

json_path  = './' + dataset + '_mia_baselines_unlearningwithFedEraser_metrics.json'
# save metrics to a file
if os.path.exists(json_path):
    os.remove(json_path)



dict_results = {}
alg = 'federaser'
print ("Running algorithm", alg)
### Default parameters
args={"bs":64, "local_epochs":local_epochs, "device":'cuda', "num_clients": num_clients,
"augmentation": False, "eta": lr, "dataset":dataset, "model":model_name,
"n_c":n_c, "mode":mode, "e_rho":e_rho,  "rho":rho,
"edit_type":edit_type, "affix" : time.strftime("%Y%m%d-%H%M%S")}
np.random.seed(seed)
random.seed(seed)
if dataset in ['MNIST', 'CIFAR10', 'SVHN']:
    dataset_train, dataset_train_global, dataset_test_global, net_cls_counts = get_dataset(dataset, num_clients, n_c, alpha, False)
elif dataset == 'FeMNIST':
    dataset_train_all, dataset_test_all, net_cls_counts = process_leaf_femnist('./data/FeMNIST', num_clients=args['num_clients'])
    dataset_train = dataset_train_all[:args['num_clients']]
    dataset_test = dataset_test_all[:args['num_clients']]

torch.manual_seed(seed)
torch.backends.cudnn.deterministic = True
net_glob_org = get_model(args['model'], args['n_c'], bias = False).to(args['device'])

M_clients = args['num_clients']        # 所有客户端数量（数据集划分的客户端数量）单纯unlearning或者incremental可以设大一点，例如100
print ("Number of clients", M_clients)
all_clients_idx = list(range(M_clients)) 
E_clients = max(1, int(args['e_rho'] * M_clients))
clients_edge_idx = random.sample(all_clients_idx, E_clients)
P_clients = max(1, int(args['rho'] * E_clients))
selected_clients_idx = random.sample(clients_edge_idx, P_clients)    # F-SOSA中实际被选中参与聚合的客户端

# dataset_train_selected = [dataset_train[i] for i in selected_clients_idx]
# dataset_train_global = ConcatDataset(dataset_train_selected)
# ind = np.random.choice(len(dataset_train_global), 500)
# dataset_val = torch.utils.data.Subset(dataset_train_global, ind)
if dataset == 'FeMNIST':
    dataset_test_edge = [dataset_test[i] for i in clients_edge_idx]
    dataset_test_global = ConcatDataset(dataset_test_edge)

### Computing weights of the local models proportional to datasize
p = np.zeros((args['num_clients']))
for i in range(len(p)):
    p[i] = 1/P_clients

local_model_accs = []
local_model_loss = []

d = parameters_to_vector(net_glob_org.parameters()).numel()
net_glob = copy.deepcopy(net_glob_org)

# 分别存储根据随机生成遗忘请求数据基于 F-SOSA 遗忘方法的结果序列
federaser_ul_edit_results_list = []



logger.info(f"********************* One-shot FL or F-SOSA *************************")   

print(f"Selected clients for One-shot FL: {selected_clients_idx}")
logger.info(f"Selected clients for One-shot FL: {selected_clients_idx}")
oneshot_t1 = time.time()
# One-shot FL
old_local_weight_list = []
test_acc, test_loss, train_losses, old_local_weight_list = federaser_fl(
    net_glob=net_glob, idxs_users=selected_clients_idx, 
    args=args, dataset_train=dataset_train, 
    dataset_test_global=dataset_test_global, 
    logger=logger, verbose=True)
old_global_weight = copy.deepcopy(net_glob.state_dict())
oneshot_t3 = time.time()
logging.info(f"单个模型通信开销: {d * 32 / (8*1024*1024)}")
train_loss = np.mean(train_losses)
logger.info(f"Alg. {alg}, Mode. {parser.mode}, Train Loss. {train_loss:2f}, Test Acc. {test_acc:2f}, Test Loss. {test_loss:2f}")
dict_results[alg + '_test_loss_'+str(seed)+"_"] = test_loss
dict_results[alg + '_test_acc_' +str(seed)+"_"] = test_acc
# Communication and Time Cost
model_comm = (len(train_losses) + 1) * d * 32 / (8*1024*1024)  # 上传加下发的通信开销
sum_time = (oneshot_t3 - oneshot_t1) / P_clients     # 时间开销
if alg in ['fedavg', 'dense', 'federaser']:
    sum_comm = model_comm
# elif alg in ['fedfisher_diag', 'fedfisher_kfac']:
#     sum_comm = total_comm
dict_results[alg + '_oneshot_comm'] = sum_comm
dict_results[alg + '_oneshot_time'] = sum_time
logger.info(f"One-shot FL Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
logger.info(f"One-shot FL Time. Cost for {alg} in {mode} mode: {sum_time} s")
federaser_ul_edit_results_list.append({f'FedAvg':[test_acc.item(), sum_comm, sum_time]})



############################## Start Handling Unlearning Requests ################################
logger.info(f"******************** Unlearning Requests with FedEraser ***********************")

# Edit Overhead results list (stream)
unlearning_acc_list = []
unlearning_time_list = []
unlearning_comm_list = []

# Removed clients idx
removed_clients_idx = []
if dataset == 'CIFAR10':
    request_clients_idx = [25, 77, 94, 99, 35, 0, 2, 3, 79, 82, 6, 24, 13, 46, 69, 81]
elif dataset == 'FeMNIST':
    request_clients_idx = [33, 25, 94, 31, 35, 69, 30, 61, 77, 86, 47, 57, 13, 26, 28, 49]

# MIA metrics
mia_accuracy_list = []
mia_precision_list = []
mia_recall_list = []
mia_f1_list = []
mia_auc_list = []

request_numbers = 16

# total_comm = 0.
for request_id in range(request_numbers):
    request_time = time.time()
    # i_ = random.choice(clients_edge_idx)
    i_ = request_clients_idx[request_id]
    request_exit = [i_]
    removed_clients_idx.append(i_)


    if len(request_exit) != 0:         # 有遗忘请求
        ################################ Unlearning with FedEraser #####################################
        print(f">>>>>> Unlearning with FedEraser on timestamp {request_time}: <<<<<<")
        logger.info(f">>>>>> Unlearning with FedEraser on timestamp {request_time}: <<<<<<")
        local_model_accs = []
        local_model_loss = []
        d = parameters_to_vector(net_glob_org.parameters()).numel()
        net_glob = copy.deepcopy(net_glob_org)
        for i in range(len(p)):
            p[i] = 1/P_clients


        i_list = request_exit
        idx = i_list[0]   # 要遗忘的客户端id
        print(f"clients ids for unlearning: {i_list}")
        logger.info(f"clients ids for unlearning: {i_list}")

        # 更新边缘节点集合
        clients_edge_idx.remove(idx)
        E_clients = len(clients_edge_idx)

        # 更新全局测试集
        if dataset == 'FeMNIST':
            dataset_test_edge = [dataset_test[i] for i in clients_edge_idx]
            dataset_test_global = ConcatDataset(dataset_test_edge)
        oneshot_ul_t1 = time.time()

        P_clients = max(1, int(args['rho'] * E_clients))
        selected_clients_idx = random.sample(clients_edge_idx, P_clients)

        # # 更新全局训练集和全局验证集
        # dataset_train_selected = [dataset_train[i] for i in selected_clients_idx]
        # dataset_train_global = ConcatDataset(dataset_train_selected)
        # ind = np.random.choice(len(dataset_train_global), 500)
        # dataset_val = torch.utils.data.Subset(dataset_train_global, ind)

        print(f"Selected clients for unlearning: {selected_clients_idx}")
        logger.info(f"Selected clients for unlearning: {selected_clients_idx}")

        oneshot_ul_t2 = time.time()

        new_local_weight_list = []
        test_acc, test_loss, train_losses, new_local_weight_list = federaser_fl(
            net_glob=net_glob, idxs_users=selected_clients_idx, 
            args=args, dataset_train=dataset_train, 
            dataset_test_global=dataset_test_global, 
            logger=logger, verbose=True)
        
        oneshot_ul_t3 = time.time()

        new_global_weight = copy.deepcopy(net_glob.state_dict())
        global_weight = eraser_unlearning(
            old_local_weight_list, new_local_weight_list, old_global_weight, new_global_weight
        )
        net_glob.load_state_dict(global_weight)
        net_glob_last = copy.deepcopy(net_glob)
        test_acc, test_loss = test_img(net_glob, dataset_test_global, args)
        print(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {test_acc:2f}, Test Loss. {test_loss:2f}")
        logger.info(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {test_acc:2f}, Test Loss. {test_loss:2f}")

        oneshot_ul_t4 = time.time()

        sum_time = (oneshot_ul_t4 - oneshot_ul_t3) + (oneshot_ul_t3 - oneshot_ul_t2)/P_clients + (oneshot_ul_t2 - oneshot_ul_t1)
        sum_comm = (P_clients + 1) * d * 32 / (8*1024*1024)   # 上传加上下发的通信开销
        logger.info(f"Unearning request {request_exit} for federaser >> Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
        logger.info(f"Unearning request {request_exit} for federaser >> Time. Cost for {alg} in {mode} mode: {sum_time} s")
        federaser_ul_edit_results_list.append({f'{idx}-':[test_acc.item(), sum_comm, sum_time]})
        unlearning_acc_list.append(test_acc)
        unlearning_time_list.append(sum_time)
        unlearning_comm_list.append(sum_comm)



        ####################>> mia for unlearning <<####################
        # dataset_train_edge = [dataset_train[i] for i in clients_train_edge_idx]
        metrics = mia_attack(net_glob_last, dataset_train, selected_clients_idx, removed_clients_idx, args)
        print(f'MIA result: {metrics}')
        logger.info(f'MIA result: {metrics}')
        # save metrics to a file
        with open(json_path, 'a') as f:
            json.dump(metrics, f)
            f.write('\n')  # 每次写入后换行
        mia_accuracy_list.append(metrics["acc"])
        mia_precision_list.append(metrics["precision"])
        mia_recall_list.append(metrics["recall"])
        mia_f1_list.append(metrics["f1_score"])
        mia_auc_list.append(metrics["auc"])


############################# MIA Accuracy & Precision & Recall & F1-Score &  AUC ###############################
print('mia accuracy:')
mia_accuracy_result = output_result(mia_accuracy_list)
logger.info(f'mia accuracy:'+mia_accuracy_result)
print('mia precision:')
mia_precision_result = output_result(mia_precision_list)
logger.info(f'mia precision:'+mia_precision_result)
print('mia recall:')
mia_recall_result = output_result(mia_recall_list)
logger.info(f'mia recall:'+mia_recall_result)
print('mia f1_score:')
mia_f1_result = output_result(mia_f1_list)
logger.info(f'mia f1_score:'+mia_f1_result)
print('mia auc:')
mia_auc_result = output_result(mia_auc_list)
logger.info(f'mia auc:'+mia_auc_result)
mia_results = {
    "accuracy": mia_accuracy_result,
    "precision": mia_precision_result,
    "recall": mia_recall_result,
    "f1_score": mia_f1_result,
    "auc": mia_auc_result
}
with open(json_path, 'a') as f:
    json.dump(mia_results, f, indent=4)  # 使用缩进使文件更易读
        




######### 保存遗忘的准确率/时间开销/通信开销原始结果（Baselines对比折线图原始数据）#########
with open(f"{args['dataset']}_baselines_federaser_original_results.txt", "w") as file:
    file.write("Unlearning Requests:" + str(removed_clients_idx) + "\n")
    for item in federaser_ul_edit_results_list:
        file.write(str(item) + "\n")

# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> 记录画图所需累加处理数据 <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
# 需要存储 unlearning requests
with open(f"{args['dataset']}_baseline_federaser_accumulate_results.txt", "w") as file:
    file.write("Unlearning Requests:" + str(removed_clients_idx) + "\n") 


######################################### 准确率 ##########################################
federaser_keys = [list(d.keys())[0] for d in federaser_ul_edit_results_list]
federaser_test_acc = [list(d.values())[0][0] for d in federaser_ul_edit_results_list]

# 需要将准确率数据保存（与后面累加数据保存在一起）
with open(f"{args['dataset']}_baseline_federaser_accumulate_results.txt", "a") as file:
    file.write(f"federaser_test_acc: {federaser_test_acc}\n")


######################################## 通信开销 #########################################
# 提取数据
federaser_keys = [list(d.keys())[0] for d in federaser_ul_edit_results_list]
federaser_sum_comm = [list(d.values())[0][1] for d in federaser_ul_edit_results_list]

# 需要将通信开销数据处理成accumulate cost，即从第二个数开始处理，使用累加和
for i in range(1, len(federaser_sum_comm)):
    federaser_sum_comm[i] += federaser_sum_comm[i-1]
with open(f"{args['dataset']}_baseline_federaser_accumulate_results.txt", "a") as file:
    file.write(f"federaser_sum_comm: {federaser_sum_comm}\n")


######################################## 时间开销 ###########################################
# 提取数据
federaser_keys = [list(d.keys())[0] for d in federaser_ul_edit_results_list]
federaser_sum_time = [list(d.values())[0][2] for d in federaser_ul_edit_results_list]

# 需要将时间开销数据处理成accumulate cost，即从第二个数开始处理，使用累加和
for i in range(1, len(federaser_sum_time)):
    federaser_sum_time[i] += federaser_sum_time[i-1]
with open(f"{args['dataset']}_baseline_federaser_accumulate_results.txt", "a") as file:
    file.write(f"federaser_sum_time: {federaser_sum_time}\n")
