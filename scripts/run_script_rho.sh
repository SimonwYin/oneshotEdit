#!/bin/bash
###
 # @Author: xmasker
 # @Date: 2025-06-17 13:16:51
### 

# 定义输出文件
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1

output_file="result.log"

# 清空输出文件（如果文件已经存在）
> $output_file

# MNIST
echo "Executing python main.py --dataset MNIST --model mnistcnn --local_epochs 50 --algs_to_run 'fedfisher_diag' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.1 --edit_type stream …………"
echo "Executing python main.py --dataset MNIST --model mnistcnn --local_epochs 50 --algs_to_run 'fedfisher_diag' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.1 --edit_type stream" >> $output_file
python main.py --dataset MNIST --model mnistcnn --local_epochs 50 --algs_to_run 'fedfisher_diag' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.1 --edit_type stream >> $output_file 2>&1

echo "Executing python main.py --dataset MNIST --model mnistcnn --local_epochs 50 --algs_to_run 'fedfisher_diag' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.3 --edit_type stream …………"
echo "Executing python main.py --dataset MNIST --model mnistcnn --local_epochs 50 --algs_to_run 'fedfisher_diag' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.3 --edit_type stream" >> $output_file
python main.py --dataset MNIST --model mnistcnn --local_epochs 50 --algs_to_run 'fedfisher_diag' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.3 --edit_type stream >> $output_file 2>&1

echo "Executing python main.py --dataset MNIST --model mnistcnn --local_epochs 50 --algs_to_run 'fedfisher_diag' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type stream …………"
echo "Executing python main.py --dataset MNIST --model mnistcnn --local_epochs 50 --algs_to_run 'fedfisher_diag' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type stream" >> $output_file
python main.py --dataset MNIST --model mnistcnn --local_epochs 50 --algs_to_run 'fedfisher_diag' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type stream >> $output_file 2>&1

echo "Executing python main.py --dataset MNIST --model mnistcnn --local_epochs 50 --algs_to_run 'fedfisher_diag' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.7 --edit_type stream …………"
echo "Executing python main.py --dataset MNIST --model mnistcnn --local_epochs 50 --algs_to_run 'fedfisher_diag' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.7 --edit_type stream" >> $output_file
python main.py --dataset MNIST --model mnistcnn --local_epochs 50 --algs_to_run 'fedfisher_diag' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.7 --edit_type stream >> $output_file 2>&1

echo "Executing python main.py --dataset MNIST --model mnistcnn --local_epochs 50 --algs_to_run 'fedfisher_diag' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.9 --edit_type stream …………"
echo "Executing python main.py --dataset MNIST --model mnistcnn --local_epochs 50 --algs_to_run 'fedfisher_diag' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.9 --edit_type stream" >> $output_file
python main.py --dataset MNIST --model mnistcnn --local_epochs 50 --algs_to_run 'fedfisher_diag' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.9 --edit_type stream >> $output_file 2>&1


# SVHN
echo "Executing python main.py --dataset SVHN --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.1 --edit_type stream …………"
echo "Executing python main.py --dataset SVHN --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.1 --edit_type stream" >> $output_file
python main.py --dataset SVHN --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.1 --edit_type stream >> $output_file 2>&1

echo "Executing python main.py --dataset SVHN --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.3 --edit_type stream …………"
echo "Executing python main.py --dataset SVHN --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.3 --edit_type stream" >> $output_file
python main.py --dataset SVHN --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.3 --edit_type stream >> $output_file 2>&1

echo "Executing python main.py --dataset SVHN --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type stream …………"
echo "Executing python main.py --dataset SVHN --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type stream" >> $output_file
python main.py --dataset SVHN --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type stream >> $output_file 2>&1

echo "Executing python main.py --dataset SVHN --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.7 --edit_type stream …………"
echo "Executing python main.py --dataset SVHN --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.7 --edit_type stream" >> $output_file
python main.py --dataset SVHN --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.7 --edit_type stream >> $output_file 2>&1

echo "Executing python main.py --dataset SVHN --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.9 --edit_type stream …………"
echo "Executing python main.py --dataset SVHN --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.9 --edit_type stream" >> $output_file
python main.py --dataset SVHN --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.9 --edit_type stream >> $output_file 2>&1

# CIFAR10
echo "Executing python main.py --dataset CIFAR10 --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.1 --edit_type stream …………"
echo "Executing python main.py --dataset CIFAR10 --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.1 --edit_type stream" >> $output_file
python main.py --dataset CIFAR10 --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.1 --edit_type stream >> $output_file 2>&1

echo "Executing python main.py --dataset CIFAR10 --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.3 --edit_type stream …………"
echo "Executing python main.py --dataset CIFAR10 --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.3 --edit_type stream" >> $output_file
python main.py --dataset CIFAR10 --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.3 --edit_type stream >> $output_file 2>&1

echo "Executing python main.py --dataset CIFAR10 --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type stream …………"
echo "Executing python main.py --dataset CIFAR10 --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type stream" >> $output_file
python main.py --dataset CIFAR10 --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type stream >> $output_file 2>&1

echo "Executing python main.py --dataset CIFAR10 --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.7 --edit_type stream …………"
echo "Executing python main.py --dataset CIFAR10 --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.7 --edit_type stream" >> $output_file
python main.py --dataset CIFAR10 --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.7 --edit_type stream >> $output_file 2>&1

echo "Executing python main.py --dataset CIFAR10 --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.9 --edit_type stream …………"
echo "Executing python main.py --dataset CIFAR10 --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.9 --edit_type stream" >> $output_file
python main.py --dataset CIFAR10 --model cnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.9 --edit_type stream >> $output_file 2>&1


# FeMNIST
echo "Executing python main.py --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.1 --edit_type stream …………"
echo "Executing python main.py --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.1 --edit_type stream" >> $output_file
python main.py --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.1 --edit_type stream >> $output_file 2>&1

echo "Executing python main.py --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.3 --edit_type stream …………"
echo "Executing python main.py --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.3 --edit_type stream" >> $output_file
python main.py --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.3 --edit_type stream >> $output_file 2>&1

echo "Executing python main.py --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type stream …………"
echo "Executing python main.py --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type stream" >> $output_file
python main.py --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.5 --edit_type stream >> $output_file 2>&1

echo "Executing python main.py --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.7 --edit_type stream …………"
echo "Executing python main.py --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.7 --edit_type stream" >> $output_file
python main.py --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.7 --edit_type stream >> $output_file 2>&1

echo "Executing python main.py --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.9 --edit_type stream …………"
echo "Executing python main.py --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.9 --edit_type stream" >> $output_file
python main.py --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedfisher_kfac' --mode 'whole' --alpha 0.5 --num_client 28 --rho 0.9 --edit_type stream >> $output_file 2>&1


# # 打印并执行第二个 Python 脚本，将输出重定向到文件
# echo "Executing script2.py" >> $output_file
# python3 script2.py >> $output_file 2>&1

# # 打印并执行第三个 Python 脚本，将输出重定向到文件
# echo "Executing script3.py" >> $output_file
# python3 script3.py >> $output_file 2>&1
