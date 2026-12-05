'''
Author: xmasker
Date: 2025-04-24 22:30:42
'''
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def test_img(net_g, datatest, args, verbose=True):
    model_str = args.get('model', '').lower()
    is_ul_yolo = model_str.startswith('yolov8')
    if is_ul_yolo and args.get('dataset') == 'BDD100K':
        from utils.yolo_coco_eval import evaluate_bdd100k_yolo_coco
        return evaluate_bdd100k_yolo_coco(
            net_g, datatest, args, verbose=verbose)
    return test_img_classification(net_g, datatest, args, verbose=verbose)


def test_img_classification(net_g, datatest, args, verbose=True):
    net_g.to(args['device'])
    net_g.eval()
    test_loss = 0
    correct = 0

    data_loader = DataLoader(datatest, batch_size=args['bs'])
    l = len(data_loader)
    for idx, (data, target) in enumerate(data_loader):
        data, target = data.to(args['device']), target.to(args['device'])
        log_probs = net_g(data)
        test_loss += F.cross_entropy(log_probs, target, reduction = 'sum').item()
        y_pred = log_probs.data.max(1, keepdim=True)[1]
        correct += y_pred.eq(target.data.view_as(y_pred)).long().cpu().sum()


    test_loss /= len(data_loader.dataset)
    accuracy = 100.00 * correct / len(data_loader.dataset)
    return accuracy.numpy(), test_loss
