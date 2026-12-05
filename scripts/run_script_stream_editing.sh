#!/bin/bash
###
 # @Author: xmasker
 # @Date: 2025-06-17 13:16:51
### 

# MNIST
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1

echo "Executing python main.py --dataset MNIST --model mnistcnn --local_epochs 50 --algs_to_run 'fedfisher_diag' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type stream …………"
python main.py --dataset MNIST --model mnistcnn --local_epochs 50 --algs_to_run 'fedfisher_diag' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type stream

# SVHN
echo "Executing python main.py --dataset SVHN --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type stream …………"
python main.py --dataset SVHN --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type stream

# CIFAR10
echo "Executing python main.py --dataset CIFAR10 --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type stream …………"
python main.py --dataset CIFAR10 --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type stream

# FeMNIST
echo "Executing python main.py --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type stream …………"
python main.py --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type stream
