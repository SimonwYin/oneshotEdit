# FedLPA
This is the repository of our article published in NeurIPS 2024 "FedLPA: One-shot Federated Learning with Layer-Wise Posterior Aggregation".

## Upstream and Local Changes

This copy adapts the [FedLPA implementation by Xiang Liu et al.](https://github.com/lebronlambert/FedLPA_NeurIPS2024/tree/08dd7297a3d29f0368cfe36517f0f14a3eee1236). The referenced revision has no identified code license.

- `experiments_our.py` provides the classification entry point and uses the repository's broadcast communication accounting.
- `datasets.py`, `model.py`, and `utils.py` retain the data, model, and evaluation paths used by the classification experiments. `resnetcifar.py` provides the TorchVision pretrained ResNet-18 for CIFAR-10.
- `kfac.py`, `kfac_utils.py`, and `requirements.txt` match the upstream reference revision.

Portions of `datasets.py` and `utils.py` match [NIID-Bench](https://github.com/Xtra-Computing/NIID-Bench/tree/61b901ab645e62391772e9898384c2c3485b7a6c). `kfac.py` and `kfac_utils.py` also contain code matching [KFAC-Pytorch](https://github.com/alecwangcq/KFAC-Pytorch/tree/25e6dbe14752348d4f6030697b4b7f553ead2e92), whose referenced revision has no identified code license.

## Set Up the Environment

We recommend you to use anaconda to run this Repo with python=3.8, then you should pip3 install requirements.txt.

## How to Run

This copy includes the FedLPA entry point used in the F-SOSA paper. Run `experiments_our.py` with `--alg our` and `--comm_round 1`. Use `simple-cnn` for MNIST, SVHN, CIFAR-10 and FEMNIST, or `resnet18_pretrained` for the additional CIFAR-10 comparison. The repository-level CIFAR-10 ResNet-18 sweep invokes this entry point.

## Cite

Please cite the following paper if you find our work contributes to yours in any way:

```
@article{liu2024fedlpa,
  title={FedLPA: Personalized One-shot Federated Learning with Layer-Wise Posterior Aggregation},
  author={Liu, Xiang and Liu, Liangxi and Ye, Feiyang and Shen, Yunheng and Li, Xia and Jiang, Linshan and Li, Jialin},
  journal={Advances in neural information processing systems},
  year={2024}
}

```

其余数据集

```bash
python3 -W ignore experiments_our.py --model=simple-cnn --dataset=svhn --alg=our --lr=0.01 --batch-size=64 --epochs=50 --n_parties=20 --rho=0.9 --comm_round=1 --partition=noniid-labeldir --beta=0.5 --device='cuda:0' --datadir='./data/' --logdir='./logs/' --noise=0 --init_seed=0 --coor=0.999
```

FeMNIST数据集

```bash
python3 -W ignore experiments_our.py --model=simple-cnn --dataset=femnist --alg=our --lr=0.01 --batch-size=64 --epochs=50 --n_parties=20 --rho=0.9 --comm_round=1 --partition=real --beta=0.5 --device='cuda:0' --datadir='./data/FeMNIST' --logdir='./logs/' --noise=0 --init_seed=0 --coor=0.999
```
