#!/bin/bash
###
 # @Author: xmasker
 # @Date: 2025-06-17 13:16:51
### 

# 定义输出文件
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_DIR"

output_file="baselines_result.log"

# 清空输出文件（如果文件已经存在）
> $output_file


echo "Executing python -m baselines.baseline_unlearning_federaser --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'federaser' --mode 'whole' --alpha 0.5 --num_client 100 --rho 1.0 …………"
echo "Executing python -m baselines.baseline_unlearning_federaser --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'federaser' --mode 'whole' --alpha 0.5 --num_client 100 --rho 1.0" >> $output_file
python -m baselines.baseline_unlearning_federaser --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'federaser' --mode 'whole' --alpha 0.5 --num_client 100 --rho 1.0 >> $output_file 2>&1

echo "Executing python -m baselines.baseline_unlearning_fedrr --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedrr' --mode 'whole' --alpha 0.5 --num_client 100 --rho 1.0 …………"
echo "Executing python -m baselines.baseline_unlearning_fedrr --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedrr' --mode 'whole' --alpha 0.5 --num_client 100 --rho 1.0" >> $output_file
python -m baselines.baseline_unlearning_fedrr --dataset FeMNIST --model nistcnn --local_epochs 50 --algs_to_run 'fedrr' --mode 'whole' --alpha 0.5 --num_client 100 --rho 1.0 >> $output_file 2>&1
