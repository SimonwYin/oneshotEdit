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
from train_model import LocalUpdate
from run_one_shot_algs import get_one_shot_model
from utils.compute_accuracy import test_img
import logging
from utils.util import str_to_bool, calculate_list_size, get_model_size, get_item_size, get_F_kfac_list_size, mia_attack, output_result


# # logging file
# logging file
logger = logging.getLogger("One-shot Federated Model Editing")
logging.basicConfig(level=logging.INFO,
                    filename='baseline_ulforsosa_results.log',  # 日志文件
                    filemode='w',  # 'w' 表示写入模式（覆盖），'a' 表示追加模式
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S')

# logging.info("This is a test log message.")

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
seed = parser.seed
dataset = parser.dataset
model_name = parser.model
algs_to_run = parser.algs_to_run
# alg = parser.alg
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


filename = "baseline_ulforsosa_results_"+parser.mode+"_"+str(seed)+"_"+dataset+"_"+model_name+"_"+"_"+str(local_epochs)

json_path  = './' + dataset + '_mia_baselines_unlearningforsosa_metrics.json'
# save metrics to a file
if os.path.exists(json_path):
    os.remove(json_path)



dict_results = {}


for alg in algs_to_run:

    print ("Running algorithm", alg)

    ### Default parameters
    args={
    "bs":64,
    "local_epochs":local_epochs,
    "device":'cuda',
    "num_clients": num_clients,
    "augmentation": False,
    "eta": lr,
    "dataset":dataset,
    "model":model_name,
    "n_c":n_c,
    "mode":mode,
    "e_rho":e_rho,  # 设定所有客户端的多少比例作为边缘节点
    "rho":rho,
    "edit_type":edit_type,
    "affix" : time.strftime("%Y%m%d-%H%M%S")
    }



    np.random.seed(seed)
    random.seed(seed)
    if dataset in ['MNIST', 'CIFAR10', 'SVHN']:
        dataset_train, dataset_train_global, dataset_test_global, net_cls_counts = get_dataset(dataset, num_clients, n_c, alpha, False)
    elif dataset == 'FeMNIST':
        dataset_train_all, dataset_test_all, net_cls_counts = process_leaf_femnist('./data/FeMNIST', num_clients=args['num_clients'])
        dataset_train = dataset_train_all[:args['num_clients']]
        dataset_test = dataset_test_all[:args['num_clients']]
        # dataset_train_global, dataset_test_global = ConcatDataset(dataset_train), ConcatDataset(dataset_test)
        # test_loader = DataLoader(dataset_test_global, batch_size=len(dataset_test_global))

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
    # clients_train_edge_idx = clients_edge_idx[:]                    # 为MIA做准备


    dataset_train_selected = [dataset_train[i] for i in selected_clients_idx]
    dataset_train_global = ConcatDataset(dataset_train_selected)
    ind = np.random.choice(len(dataset_train_global), 500)
    dataset_val = torch.utils.data.Subset(dataset_train_global, ind)
    if dataset == 'FeMNIST':
        dataset_test_edge = [dataset_test[i] for i in clients_edge_idx]
        dataset_test_global = ConcatDataset(dataset_test_edge)


    ### Computing weights of the local models proportional to datasize
    p = np.zeros((args['num_clients']))
    for i in range(len(p)):
        p[i] = 1/P_clients


    local_model_accs = []
    local_model_loss = []
    flag_list = [False for i in range(args['num_clients'])]           # 用于记录客户端是否被训练过
    d = parameters_to_vector(net_glob_org.parameters()).numel()
    net_glob = copy.deepcopy(net_glob_org)
    initial_vector = parameters_to_vector(net_glob.parameters())



    # 分别存储根据随机生成遗忘请求数据基于 F-SOSA 遗忘方法的结果序列
    sosa_ul_edit_results_list = []


    ########################### One-shot FL or F-SOSA ################################

    logger.info(f"********************* One-shot FL or F-SOSA *************************")   
    
    F_kfac_list = []
    F_diag_list = []
    model_vectors = []
    models = []
    F_kfac_dict = {}
    F_diag_dict = {}
    model_vectors_dict = {}
    models_dict = {}
    train_loss = []

    print(f"Selected clients for F-SOSA: {selected_clients_idx}")
    logger.info(f"Selected clients for F-SOSA: {selected_clients_idx}")

    oneshot_t1 = time.time()

    for i in selected_clients_idx:

        print("Training Local Model ", i)

        net_glob.train()
        local = LocalUpdate(args=args, dataset=dataset_train[i])
        model_vector, model, F_kfac, F_diag, training_loss = local.train_and_compute_fisher(copy.deepcopy(net_glob), args['n_c'])
        train_loss.append(training_loss)
        flag_list[i] = True          # 计算过后就标记这个客户端
        model_vectors.append(model_vector)
        models.append(model)
        model_vectors_dict[i] = model_vector
        models_dict[i] = model
        test_acc, test_loss = test_img(model, dataset_test_global,args)
        print(f"Local Model {i}   Test Acc. {test_acc}   Test Loss. {test_loss}")
        logger.info(f"Local Model {i}   Test Acc. {test_acc}   Test Loss. {test_loss}")
        local_model_accs.append(test_acc.flatten()[0])
        local_model_loss.append(test_loss)

        ### Multiplying Fisher information with datasize weights
        F_diag = F_diag*p[i]
        for layer_id in F_kfac.data.keys():
            F_kfac.data[layer_id] = list(F_kfac.data[layer_id])
            F_kfac.data[layer_id][0].mul_(p[i])
            F_kfac.data[layer_id][1].mul_(p[i])
        F_kfac_list.append(F_kfac)
        F_diag_list.append(F_diag)
        F_kfac_dict[i] = F_kfac
        F_diag_dict[i] = F_diag

    oneshot_t2 = time.time()

    ### Creating one-shot model depending on the algorithm
    if alg in ['fedfisher_diag', 'fedfisher_kfac']:
        net_glob, total_comm = get_one_shot_model(alg, d, P_clients, p, args, net_glob, models, model_vectors, \
        F_kfac_list, F_diag_list, dataset_val, dataset_train, dataset_train_global, \
        dataset_test_global, filename, net_cls_counts, logger)
        net_glob_last = copy.deepcopy(net_glob)     # 服务器存储最新的全局模型
        total_comm = total_comm + model_vectors[0].numel() * 32 / (8*1024*1024)   # 上传加上下发的通信开销
    else:
        net_glob = get_one_shot_model(alg, d, P_clients, p, args, net_glob, models, model_vectors, \
        F_kfac_list, F_diag_list, dataset_val, dataset_train, dataset_train_global, \
        dataset_test_global, filename, net_cls_counts, logger)

    oneshot_t3 = time.time()

    print(f"单个模型通信开销: {model_vectors[0].numel() * 32 / (8*1024*1024)}")
    logging.info(f"单个模型通信开销: {model_vectors[0].numel() * 32 / (8*1024*1024)}")

    train_loss = np.mean(train_loss)
    test_acc, test_loss = test_img(net_glob, dataset_test_global,args)
    print(f"Alg. {alg}, Mode. {args['mode']}, Train Loss. {train_loss:2f}, Test Acc. {test_acc:2f}, Test Loss. {test_loss:2f}")
    logger.info(f"Alg. {alg}, Mode. {parser.mode}, Train Loss. {train_loss:2f}, Test Acc. {test_acc:2f}, Test Loss. {test_loss:2f}")
    dict_results[alg + '_test_loss_'+str(seed)+"_"] = test_loss
    dict_results[alg + '_test_acc_' +str(seed)+"_"] = test_acc


    # Communication and Time Cost
    model_comm = (len(models) + 1) * model_vectors[0].numel() * 32 / (8*1024*1024)  # 上传加下发的通信开销
    sum_time = (oneshot_t3 - oneshot_t2) + (oneshot_t2 - oneshot_t1) / P_clients     # 时间开销
    if alg in ['fedavg', 'dense']:
        sum_comm = model_comm
    elif alg in ['fedfisher_diag', 'fedfisher_kfac']:
        sum_comm = total_comm
    dict_results[alg + '_oneshot_comm'] = sum_comm
    dict_results[alg + '_oneshot_time'] = sum_time
    print(f"One-shot FL Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
    print(f"One-shot FL Time. Cost for {alg} in {mode} mode: {sum_time} s")
    logger.info(f"One-shot FL Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
    logger.info(f"One-shot FL Time. Cost for {alg} in {mode} mode: {sum_time} s")

    sosa_ul_edit_results_list.append({f'F-SOSA':[test_acc.item(), sum_comm, sum_time]})



    ############################## Start Handling Unlearning Requests ################################
    logger.info(f"******************** Unlearning Requests for F-SOSA ***********************")

    # Edit Overhead results list (stream)
    unlearning_acc_list = []
    unlearning_time_list = []
    unlearning_comm_list = []

    # Removed clients idx
    removed_clients_idx = []

    # MIA metrics
    mia_accuracy_list = []
    mia_precision_list = []
    mia_recall_list = []
    mia_f1_list = []
    mia_auc_list = []


    request_numbers = 16

        
    for request_id in range(request_numbers):
        request_time = time.time()
        i_ = random.choice(clients_edge_idx)
        request_exit = [i_]
        removed_clients_idx.append(i_)

        
        if len(request_exit) != 0:         # 有遗忘请求
            ################################ Unlearning for F-SOSA #####################################
            print(f">>>>>> Unlearning for F-SOSA on timestamp {request_time}: <<<<<<")
            logger.info(f">>>>>> Unlearning for F-SOSA on timestamp {request_time}: <<<<<<")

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


            i_list = request_exit
            idx = i_list[0]   # 要遗忘的客户端id
            print(f"clients ids for unlearning: {i_list}")
            logger.info(f"clients ids for unlearning: {i_list}")


            edit_change = False        # 用于指示参与聚合的客户端集合是否变化


            # 更新边缘节点集合
            clients_edge_idx.remove(idx)
            E_clients = len(clients_edge_idx)

            # 更新全局测试集
            if dataset == 'FeMNIST':
                dataset_test_edge = [dataset_test[i] for i in clients_edge_idx]
                dataset_test_global = ConcatDataset(dataset_test_edge)


            oneshot_ul_t1 = time.time()


            # 判断P_clients是否满足稳定性条件
            if P_clients > int(args['rho'] * E_clients):
                P_clients = max(1, int(args['rho'] * E_clients))
                selected_clients_idx = random.sample(clients_edge_idx, P_clients)
                for i in range(len(p)):
                    p[i] = 1/P_clients
                edit_change = True
            else:
                # 检查需要遗忘的客户端是否在被选中的客户端集合中
                if idx in selected_clients_idx:
                    selected_clients_idx = random.sample(clients_edge_idx, P_clients)
                    edit_change = True

            if edit_change:
                # 更新全局训练集和全局验证集
                dataset_train_selected = [dataset_train[i] for i in selected_clients_idx]
                dataset_train_global = ConcatDataset(dataset_train_selected)
                ind = np.random.choice(len(dataset_train_global), 500)
                dataset_val = torch.utils.data.Subset(dataset_train_global, ind)

                print(f"Selected clients for unlearning: {selected_clients_idx}")
                logger.info(f"Selected clients for unlearning: {selected_clients_idx}")

                oneshot_ul_t2 = time.time()

                count = 0     # 需要首次并行训练的客户端个数计数器
                for i in selected_clients_idx:
                    if flag_list[i] == False:          # 对没训练过的客户端进行训练
                        count += 1
                        print("Training Local Model ", i)
                        net_glob.train()
                        local = LocalUpdate(args=args, dataset=dataset_train[i])
                        model_vector, model, F_kfac, F_diag, training_loss = local.train_and_compute_fisher(copy.deepcopy(net_glob), args['n_c'])
                        flag_list[i] = True
                        model_vectors.append(model_vector)
                        models.append(model)
                        model_vectors_dict[i] = model_vector
                        models_dict[i] = model

                        ### Multiplying Fisher information with datasize weights
                        F_diag = F_diag*p[i]
                        for layer_id in F_kfac.data.keys():
                            F_kfac.data[layer_id] = list(F_kfac.data[layer_id])
                            F_kfac.data[layer_id][0].mul_(p[i])
                            F_kfac.data[layer_id][1].mul_(p[i])
                        F_kfac_list.append(F_kfac)
                        F_diag_list.append(F_diag)
                        F_kfac_dict[i] = F_kfac
                        F_diag_dict[i] = F_diag


                        test_acc, test_loss = test_img(model, dataset_test_global, args)
                        print(f"Local Model {i}   Test Acc. {test_acc}   Test Loss. {test_loss}")
                        logger.info(f"Local Model {i}   Test Acc. {test_acc}   Test Loss. {test_loss}")
                        # local_model_accs.append(test_acc.flatten()[0])
                        # local_model_loss.append(test_loss)

                    else:
                        model_vectors.append(model_vectors_dict[i])
                        models.append(models_dict[i])
                        F_kfac_list.append(F_kfac_dict[i])
                        F_diag_list.append(F_diag_dict[i])


                oneshot_ul_t3 = time.time()
                net_glob, total_comm = get_one_shot_model(alg, d, P_clients, p, args, net_glob, models, model_vectors, \
                F_kfac_list, F_diag_list, dataset_val, dataset_train, dataset_train_global, \
                dataset_test_global, filename, net_cls_counts, logger)
                net_glob_last = copy.deepcopy(net_glob)     # 服务器存储最新的全局模型
                oneshot_ul_t4 = time.time()
                total_comm = total_comm + model_vectors[0].numel() * 32 / (8*1024*1024)   # 上传加上下发的通信开销

                test_acc, test_loss = test_img(net_glob, dataset_test_global, args)
                print(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {test_acc:2f}, Test Loss. {test_loss:2f}")
                logger.info(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {test_acc:2f}, Test Loss. {test_loss:2f}")

                if count != 0:
                    sum_time = (oneshot_ul_t4 - oneshot_ul_t3) + (oneshot_ul_t3 - oneshot_ul_t2)/count + (oneshot_ul_t2 - oneshot_ul_t1)
                else:
                    sum_time = oneshot_ul_t4 - oneshot_ul_t1
                sum_comm = total_comm

                print(f"Unearning request {request_exit} for F-SOSA >> Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
                print(f"Unearning request {request_exit} for F-SOSA >> Time. Cost for {alg} in {mode} mode: {sum_time} s")
                logger.info(f"Unearning request {request_exit} for F-SOSA >> Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
                logger.info(f"Unearning request {request_exit} for F-SOSA >> Time. Cost for {alg} in {mode} mode: {sum_time} s")


                # sosa_ul_edit_results_list.append({f'[{idx}]-':[test_acc, sum_comm, sum_time]})
                sosa_ul_edit_results_list.append({f'{idx}-':[test_acc.item(), sum_comm, sum_time]})
                unlearning_acc_list.append(test_acc)
                unlearning_time_list.append(sum_time)
                unlearning_comm_list.append(sum_comm)


            else:    # edit_change == False的情况，说明实际没有编辑
                oneshot_ul_t2 = time.time()
                sum_time = oneshot_ul_t2 - oneshot_ul_t1
                sum_comm = 0

                test_acc, test_loss = test_img(net_glob_last, dataset_test_global, args)
                print(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {test_acc:2f}, Test Loss. {test_loss:2f}")
                logger.info(f"Alg. {alg}, Mode. {parser.mode}, Test Acc. {test_acc:2f}, Test Loss. {test_loss:2f}")

                print(f"Unearning request {request_exit} for F-SOSA >> Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
                print(f"Unearning request {request_exit} for F-SOSA >> Time. Cost for {alg} in {mode} mode: {sum_time} s")
                logger.info(f"Unearning request {request_exit} for F-SOSA >> Comm. Cost for {alg} in {mode} mode: {sum_comm} MB")
                logger.info(f"Unearning request {request_exit} for F-SOSA >> Time. Cost for {alg} in {mode} mode: {sum_time} s")


                # sosa_ul_edit_results_list.append({f'[{idx}]-':[test_acc, sum_comm, sum_time]})
                sosa_ul_edit_results_list.append({f'{idx}-':[test_acc.item(), sum_comm, sum_time]})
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
    with open(f"{args['dataset']}_baselines_ulforsosa_original_results.txt", "w") as file:
        file.write("Unlearning Requests:" + str(removed_clients_idx) + "\n")
        for item in sosa_ul_edit_results_list:
            file.write(str(item) + "\n")


    # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> 记录画图所需累加处理数据 <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    # 需要存储 unlearning requests
    with open(f"{args['dataset']}_baseline_ulforsosa_accumulate_results.txt", "w") as file:
        file.write("Unlearning Requests:" + str(removed_clients_idx) + "\n") 


    ######################################### 准确率 ##########################################
    sosa_keys = [list(d.keys())[0] for d in sosa_ul_edit_results_list]
    sosa_test_acc = [list(d.values())[0][0] for d in sosa_ul_edit_results_list]

    # 需要将准确率数据保存（与后面累加数据保存在一起）
    with open(f"{args['dataset']}_baseline_ulforsosa_accumulate_results.txt", "a") as file:
        file.write(f"sosa_test_acc: {sosa_test_acc}\n")


    ######################################## 通信开销 #########################################
    # 提取数据
    sosa_keys = [list(d.keys())[0] for d in sosa_ul_edit_results_list]
    sosa_sum_comm = [list(d.values())[0][1] for d in sosa_ul_edit_results_list]

    # 需要将通信开销数据处理成accumulate cost，即从第二个数开始处理，使用累加和
    for i in range(1, len(sosa_sum_comm)):
        sosa_sum_comm[i] += sosa_sum_comm[i-1]
    with open(f"{args['dataset']}_baseline_ulforsosa_accumulate_results.txt", "a") as file:
        file.write(f"sosa_sum_comm: {sosa_sum_comm}\n")


    ######################################## 时间开销 ###########################################
    # 提取数据
    sosa_keys = [list(d.keys())[0] for d in sosa_ul_edit_results_list]
    sosa_sum_time = [list(d.values())[0][2] for d in sosa_ul_edit_results_list]

    # 需要将时间开销数据处理成accumulate cost，即从第二个数开始处理，使用累加和
    for i in range(1, len(sosa_sum_time)):
        sosa_sum_time[i] += sosa_sum_time[i-1]
    with open(f"{args['dataset']}_baseline_ulforsosa_accumulate_results.txt", "a") as file:
        file.write(f"sosa_sum_time: {sosa_sum_time}\n")
