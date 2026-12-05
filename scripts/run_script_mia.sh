#!/bin/bash
###
 # @Author: xmasker
 # @Date: 2025-06-17 13:16:51
### 

# 定义输出文件
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1

output_file="mia_result.log"

# 清空输出文件（如果文件已经存在）
> $output_file

# FeMNIST
echo "Executing MIA python main.py --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type batch …………"
echo "Executing MIA python main.py --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type batch" >> $output_file
python main.py --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type batch >> $output_file 2>&1


# CIFAR10
echo "Executing MIA python main.py --dataset CIFAR10 --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type batch …………"
echo "Executing MIA python main.py --dataset CIFAR10 --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type batch" >> $output_file
python main.py --dataset CIFAR10 --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type batch >> $output_file 2>&1
