"""BDD100K-only native Ultralytics YOLOv8 detection loss."""

import copy

import torch


def _build_batch(images, labels, device):
    classes = []
    boxes = []
    batch_indices = []
    for batch_index, label_tensor in enumerate(labels):
        if label_tensor.shape[0] == 0:
            continue
        classes.append(label_tensor[:, 0:1].to(device))
        boxes.append(label_tensor[:, 1:5].to(device))
        batch_indices.append(torch.full(
            (label_tensor.shape[0],), batch_index, device=device,
            dtype=torch.long))

    if classes:
        return {
            'img': images,
            'cls': torch.cat(classes, dim=0),
            'bboxes': torch.cat(boxes, dim=0),
            'batch_idx': torch.cat(batch_indices, dim=0),
        }
    return {
        'img': images,
        'cls': torch.zeros((0, 1), device=device),
        'bboxes': torch.zeros((0, 4), device=device),
        'batch_idx': torch.zeros((0,), device=device, dtype=torch.long),
    }


def _criterion(model, focal_gamma, class_weights):
    profile = (float(focal_gamma), class_weights is not None)
    if (getattr(model, '_bdd100k_criterion', None) is not None and
            getattr(model, '_bdd100k_criterion_profile', None) == profile):
        return model._bdd100k_criterion

    from ultralytics.cfg import DEFAULT_CFG

    yolo_model = model.yolo_model
    if not hasattr(yolo_model, 'args') or isinstance(yolo_model.args, dict):
        args_object = copy.deepcopy(DEFAULT_CFG)
        if hasattr(yolo_model, 'args') and isinstance(yolo_model.args, dict):
            for key, value in yolo_model.args.items():
                setattr(args_object, key, value)
        yolo_model.args = args_object

    try:
        from ultralytics.utils.loss import v8DetectionLoss
        criterion = v8DetectionLoss(yolo_model)
    except ImportError:
        from ultralytics.models.yolo.detect.train import Loss
        criterion = Loss(yolo_model)

    # The standard BDD100K path leaves Ultralytics BCE untouched. These two
    # options are explicit ablations and are local to this helper.
    if float(focal_gamma) > 0.0 or class_weights is not None:
        from models import YOLOv8FocalBCE
        criterion.bce = YOLOv8FocalBCE(
            gamma=focal_gamma, class_weights=class_weights)

    model._bdd100k_criterion = criterion
    model._bdd100k_criterion_profile = profile
    return criterion


def bdd100k_yolo_loss(model, images, labels, device='cuda',
                      class_weights=None, focal_gamma=0.0):
    """Return the native batch-scaled YOLOv8 detection loss for BDD100K.

    Ultralytics already multiplies the three-component loss by batch size.
    The caller must sum the returned vector but must not divide it by batch
    size again.
    """
    criterion = _criterion(model, focal_gamma, class_weights)
    batch = _build_batch(images, labels, device)
    predictions = model.yolo_model(images)
    loss, loss_items = criterion(predictions, batch)
    model.last_detection_loss_items = loss_items.detach()
    return loss
