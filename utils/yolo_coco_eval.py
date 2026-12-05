"""Ultralytics/COCO-style detection metrics for the BDD100K YOLO branch."""

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


def _detection_collate(batch):
    images = torch.stack([sample[0] for sample in batch], dim=0)
    labels = [sample[1] for sample in batch]
    return images, labels


def _xywhn_to_xyxy(boxes, width, height):
    result = torch.empty_like(boxes)
    result[:, 0] = (boxes[:, 0] - boxes[:, 2] * 0.5) * width
    result[:, 1] = (boxes[:, 1] - boxes[:, 3] * 0.5) * height
    result[:, 2] = (boxes[:, 0] + boxes[:, 2] * 0.5) * width
    result[:, 3] = (boxes[:, 1] + boxes[:, 3] * 0.5) * height
    return result


def _match_predictions(pred_classes, gt_classes, iou, iou_thresholds):
    """Match predictions exactly as the Ultralytics detection validator."""
    correct = np.zeros(
        (pred_classes.shape[0], iou_thresholds.numel()), dtype=bool)
    correct_class = gt_classes[:, None] == pred_classes[None, :]
    for index, threshold in enumerate(iou_thresholds):
        matches = torch.where((iou >= threshold) & correct_class)
        if matches[0].numel() == 0:
            continue
        matched = torch.cat((
            torch.stack(matches, dim=1),
            iou[matches[0], matches[1]][:, None],
        ), dim=1).detach().cpu().numpy()
        if matched.shape[0] > 1:
            matched = matched[matched[:, 2].argsort()[::-1]]
            matched = matched[
                np.unique(matched[:, 1], return_index=True)[1]]
            matched = matched[
                np.unique(matched[:, 0], return_index=True)[1]]
        correct[matched[:, 1].astype(int), index] = True
    return torch.as_tensor(correct, device=pred_classes.device)


def _metric_imports():
    try:
        from ultralytics.utils.metrics import ap_per_class, box_iou
    except ImportError:
        from ultralytics.yolo.utils.metrics import ap_per_class, box_iou

    try:
        from ultralytics.utils.nms import non_max_suppression
    except ImportError:
        try:
            from ultralytics.utils.ops import non_max_suppression
        except ImportError:
            from ultralytics.yolo.utils.ops import non_max_suppression
    return ap_per_class, box_iou, non_max_suppression


def _run_ap_per_class(ap_per_class, true_positives, confidence,
                      predicted_classes, target_classes, class_names):
    kwargs = {
        'tp': true_positives,
        'conf': confidence,
        'pred_cls': predicted_classes,
        'target_cls': target_classes,
        'plot': False,
        'names': dict(enumerate(class_names)),
    }
    try:
        return ap_per_class(**kwargs)
    except TypeError:
        kwargs['names'] = tuple(class_names)
        return ap_per_class(**kwargs)


def evaluate_bdd100k_yolo_coco(net, dataset, args, verbose=True):
    """Evaluate BDD100K with mAP50 primary and COCO metrics retained."""
    ap_per_class, box_iou, non_max_suppression = _metric_imports()
    device = torch.device(args['device'])
    net.to(device)
    net.eval()
    model = net.yolo_model
    model.eval()

    loader = DataLoader(
        dataset, batch_size=args['bs'], shuffle=False,
        collate_fn=_detection_collate,
        num_workers=max(0, int(args.get('detection_num_workers', 0))),
        pin_memory=device.type == 'cuda')
    num_classes = int(args['n_c'])
    class_names = list(args.get(
        'detection_class_names', [str(i) for i in range(num_classes)]))
    confidence_threshold = float(args.get('bdd100k_eval_conf_thr', 0.001))
    nms_iou_threshold = float(args.get('bdd100k_eval_nms_iou_thr', 0.7))
    max_detections = int(args.get('bdd100k_eval_max_det', 300))
    iou_thresholds = torch.linspace(0.5, 0.95, 10, device=device)
    statistics = []

    with torch.inference_mode():
        for images, labels in tqdm(
                loader, desc='BDD100K COCO evaluation', leave=False,
                dynamic_ncols=True):
            images = images.to(device, non_blocking=True)
            predictions = model(images)
            if isinstance(predictions, (tuple, list)):
                predictions = predictions[0]
            predictions = non_max_suppression(
                predictions, conf_thres=confidence_threshold,
                iou_thres=nms_iou_threshold, multi_label=True,
                agnostic=False, max_det=max_detections)

            height, width = images.shape[-2:]
            for prediction, target in zip(predictions, labels):
                target = target.to(device)
                target_classes = target[:, 0] if target.numel() else torch.zeros(
                    0, device=device)
                correct = torch.zeros(
                    (prediction.shape[0], iou_thresholds.numel()),
                    dtype=torch.bool, device=device)
                if prediction.shape[0] and target.shape[0]:
                    target_boxes = _xywhn_to_xyxy(
                        target[:, 1:5], width, height)
                    iou = box_iou(target_boxes, prediction[:, :4])
                    correct = _match_predictions(
                        prediction[:, 5], target_classes, iou,
                        iou_thresholds)
                statistics.append((
                    correct.cpu().numpy(),
                    prediction[:, 4].detach().cpu().numpy(),
                    prediction[:, 5].detach().cpu().numpy(),
                    target_classes.detach().cpu().numpy(),
                ))

    if statistics:
        true_positives, confidence, predicted_classes, target_classes = (
            np.concatenate(values, axis=0) for values in zip(*statistics))
    else:
        true_positives = np.zeros((0, 10), dtype=bool)
        confidence = np.zeros(0, dtype=np.float32)
        predicted_classes = np.zeros(0, dtype=np.float32)
        target_classes = np.zeros(0, dtype=np.float32)

    per_class = {}
    if confidence.size and target_classes.size:
        results = _run_ap_per_class(
            ap_per_class, true_positives, confidence, predicted_classes,
            target_classes, class_names)
        precision, recall, f1, ap, ap_classes = results[2:7]
        precision = np.asarray(precision, dtype=np.float64)
        recall = np.asarray(recall, dtype=np.float64)
        f1 = np.asarray(f1, dtype=np.float64)
        ap = np.asarray(ap, dtype=np.float64)
        ap_classes = np.asarray(ap_classes, dtype=np.int64)
        mean_precision = float(precision.mean())
        mean_recall = float(recall.mean())
        mean_f1 = float(f1.mean())
        map50 = float(ap[:, 0].mean())
        map75 = float(ap[:, 5].mean())
        map50_95 = float(ap.mean())
        for row, class_id in enumerate(ap_classes):
            name = (class_names[class_id] if class_id < len(class_names)
                    else f'class_{class_id}')
            per_class[name] = {
                'AP50': float(ap[row, 0] * 100.0),
                'AP75': float(ap[row, 5] * 100.0),
                'AP50-95': float(ap[row].mean() * 100.0),
                'Precision': float(precision[row] * 100.0),
                'Recall': float(recall[row] * 100.0),
            }
    else:
        mean_precision = mean_recall = mean_f1 = 0.0
        map50 = map75 = map50_95 = 0.0

    metrics = {
        'Backend': 'ultralytics_coco',
        'Dataset': 'BDD100K',
        'mAP50': map50 * 100.0,
        'mAP50-95': map50_95 * 100.0,
        'mAP75': map75 * 100.0,
        'mAP@0.5': map50 * 100.0,
        'Precision': mean_precision * 100.0,
        'Recall': mean_recall * 100.0,
        'F1': mean_f1 * 100.0,
        'PerClass': per_class,
        'EvalConfThreshold': confidence_threshold,
        'NmsIoUThreshold': nms_iou_threshold,
        'MaxDetections': max_detections,
    }
    args['nuscenes_metrics'] = metrics

    if verbose:
        print('  [BDD100K Ultralytics/COCO] '
              f"mAP50: {metrics['mAP50']:.2f}%  "
              f"mAP50-95: {metrics['mAP50-95']:.2f}%  "
              f"mAP75: {metrics['mAP75']:.2f}%  "
              f"Precision: {metrics['Precision']:.2f}%  "
              f"Recall: {metrics['Recall']:.2f}%  "
              f"F1: {metrics['F1']:.2f}%")
        for name, values in per_class.items():
            print(f"    {name}: AP50={values['AP50']:.2f}%  "
                  f"AP50-95={values['AP50-95']:.2f}%")

    # The legacy BDD100K YOLO reference reports AP50 as its main score.
    # Keep every COCO metric in args while exposing mAP50 to the generic FL
    # code as Test Acc. and as the server-side model-selection criterion.
    return np.array(metrics['mAP50']), 0.0
