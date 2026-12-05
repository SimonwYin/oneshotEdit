"""BDD100K 2D object detection data for federated YOLO experiments."""

import json
import os
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


BDD100K_DETECTION_CLASSES = [
    'person', 'rider', 'car', 'bus', 'truck', 'bike', 'motor',
    'traffic light', 'traffic sign', 'train',
]
BDD100K_DETECTION_NUM_CLASSES = len(BDD100K_DETECTION_CLASSES)
_BDD100K_CANONICAL_CLASS_TO_IDX = {
    name: index for index, name in enumerate(BDD100K_DETECTION_CLASSES)
}

# BDD100K det_20 uses the long category names, while older BDD100K YOLO
# conversions use person/bike/motor. Accept both without adding extra classes.
BDD100K_CLASS_TO_IDX = {
    **_BDD100K_CANONICAL_CLASS_TO_IDX,
    'pedestrian': _BDD100K_CANONICAL_CLASS_TO_IDX['person'],
    'bicycle': _BDD100K_CANONICAL_CLASS_TO_IDX['bike'],
    'motorcycle': _BDD100K_CANONICAL_CLASS_TO_IDX['motor'],
}


def _compute_class_weights(class_counts, power=1.0, norm=True):
    counts = np.asarray(class_counts, dtype=np.float32)
    counts = np.where(counts > 0, counts, 1.0)
    weights = (1.0 / counts) ** float(power)
    if norm:
        weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def _resolve_existing(root, candidates, description):
    for relative_path in candidates:
        path = os.path.join(root, *relative_path)
        if os.path.exists(path):
            return path
    rendered = '\n  '.join(os.path.join(root, *path) for path in candidates)
    raise FileNotFoundError(
        f'BDD100K {description} was not found. Checked:\n  {rendered}')


def _resolve_split_paths(dataroot, split):
    image_dir = _resolve_existing(
        dataroot,
        [
            ('images', '100k', split),
            ('bdd100k', 'images', '100k', split),
            ('images', split),
        ],
        f'{split} image directory',
    )
    annotation_path = _resolve_existing(
        dataroot,
        [
            ('labels', 'det_20', f'det_{split}.json'),
            ('bdd100k', 'labels', 'det_20', f'det_{split}.json'),
            ('labels', f'det_{split}.json'),
        ],
        f'{split} detection annotations',
    )
    return image_dir, annotation_path


def _load_records(dataroot, split, max_samples=None):
    image_dir, annotation_path = _resolve_split_paths(dataroot, split)
    print(f'[data_bdd100k] Loading {annotation_path}')
    with open(annotation_path, 'r', encoding='utf-8') as handle:
        frames = json.load(handle)
    if not isinstance(frames, list):
        raise ValueError(
            f'BDD100K annotation file must contain a list, got {type(frames).__name__}.')

    records = []
    missing_images = []
    for frame in frames:
        image_name = frame.get('name')
        if not image_name:
            continue
        image_path = os.path.join(image_dir, image_name)
        if not os.path.isfile(image_path):
            missing_images.append(image_path)
            continue

        boxes = []
        class_histogram = Counter()
        for label in frame.get('labels') or []:
            class_id = BDD100K_CLASS_TO_IDX.get(label.get('category'))
            box = label.get('box2d')
            if class_id is None or not isinstance(box, dict):
                continue
            try:
                x1 = float(box['x1'])
                y1 = float(box['y1'])
                x2 = float(box['x2'])
                y2 = float(box['y2'])
            except (KeyError, TypeError, ValueError):
                continue
            if not np.isfinite([x1, y1, x2, y2]).all() or x2 <= x1 or y2 <= y1:
                continue
            boxes.append((class_id, x1, y1, x2, y2))
            class_histogram[class_id] += 1

        primary_class = (-1 if not class_histogram else
                         min(class_histogram, key=lambda key: (-class_histogram[key], key)))
        records.append({
            'image_path': image_path,
            'boxes': boxes,
            'primary_class': int(primary_class),
            'attributes': frame.get('attributes') or {},
        })

    if missing_images:
        preview = '\n  '.join(missing_images[:5])
        raise FileNotFoundError(
            f'{len(missing_images)} BDD100K {split} images referenced by the JSON '
            f'are missing. First paths:\n  {preview}')
    if not records:
        raise ValueError(f'No BDD100K {split} records were loaded.')

    if max_samples is not None:
        max_samples = int(max_samples)
        if max_samples <= 0:
            raise ValueError('BDD100K sample limits must be positive.')
        if max_samples < len(records):
            selected = np.random.choice(len(records), max_samples, replace=False)
            records = [records[index] for index in sorted(selected.tolist())]
    return records


class BDD100KDetectionDataset(Dataset):
    """Disk-backed BDD100K dataset returning normalized YOLO labels."""

    def __init__(self, records, img_size=640, augment=False,
                 mosaic_prob=1.0):
        self.records = records
        self.img_size = int(img_size)
        self.augment = bool(augment)
        self.mosaic_prob = float(mosaic_prob)
        if not 0.0 <= self.mosaic_prob <= 1.0:
            raise ValueError('BDD100K mosaic probability must be in [0, 1].')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if (self.augment and self.mosaic_prob > 0.0 and
                np.random.rand() < self.mosaic_prob):
            image_tensor, label_tensor = self._load_mosaic(index)
        else:
            image_tensor, label_tensor = self._load_letterboxed(index)
        if self.augment:
            image_tensor, label_tensor = self._augment(
                image_tensor, label_tensor)
        return image_tensor, label_tensor
    def _load_letterboxed(self, index):
        record = self.records[index]
        with Image.open(record['image_path']) as source:
            image = source.convert('RGB')
            width, height = image.size
            scale = min(self.img_size / width, self.img_size / height)
            resized_width = max(1, int(round(width * scale)))
            resized_height = max(1, int(round(height * scale)))
            image = image.resize(
                (resized_width, resized_height), Image.Resampling.BILINEAR)
            pad_x = (self.img_size - resized_width) // 2
            pad_y = (self.img_size - resized_height) // 2
            image_np = np.full(
                (self.img_size, self.img_size, 3), 114, dtype=np.uint8)
            resized = np.asarray(image, dtype=np.uint8)
            image_np[
                pad_y:pad_y + resized_height,
                pad_x:pad_x + resized_width,
            ] = resized

        labels = []
        for class_id, x1, y1, x2, y2 in record['boxes']:
            x1 = float(np.clip(x1, 0.0, width))
            y1 = float(np.clip(y1, 0.0, height))
            x2 = float(np.clip(x2, 0.0, width))
            y2 = float(np.clip(y2, 0.0, height))
            if x2 <= x1 or y2 <= y1:
                continue
            labels.append([
                float(class_id),
                (((x1 + x2) * 0.5) * scale + pad_x) / self.img_size,
                (((y1 + y2) * 0.5) * scale + pad_y) / self.img_size,
                ((x2 - x1) * scale) / self.img_size,
                ((y2 - y1) * scale) / self.img_size,
            ])

        label_tensor = (torch.tensor(labels, dtype=torch.float32)
                        if labels else torch.zeros((0, 5), dtype=torch.float32))
        image_tensor = torch.from_numpy(image_np.transpose(2, 0, 1)).float().div_(255.0)
        return image_tensor, label_tensor

    def _load_mosaic(self, index):
        size = self.img_size
        center_x = int(np.random.uniform(size * 0.5, size * 1.5))
        center_y = int(np.random.uniform(size * 0.5, size * 1.5))
        canvas = torch.full((3, size * 2, size * 2), 114.0 / 255.0)
        indices = [index] + [
            int(np.random.randint(0, len(self.records))) for _ in range(3)]
        mosaic_boxes = []

        for quadrant, sample_index in enumerate(indices):
            image, labels = self._load_letterboxed(sample_index)
            if quadrant == 0:  # top-left
                x1a, y1a = max(center_x - size, 0), max(center_y - size, 0)
                x2a, y2a = center_x, center_y
                x1b, y1b = size - (x2a - x1a), size - (y2a - y1a)
            elif quadrant == 1:  # top-right
                x1a, y1a = center_x, max(center_y - size, 0)
                x2a, y2a = min(center_x + size, size * 2), center_y
                x1b, y1b = 0, size - (y2a - y1a)
            elif quadrant == 2:  # bottom-left
                x1a, y1a = max(center_x - size, 0), center_y
                x2a, y2a = center_x, min(center_y + size, size * 2)
                x1b, y1b = size - (x2a - x1a), 0
            else:  # bottom-right
                x1a, y1a = center_x, center_y
                x2a, y2a = min(center_x + size, size * 2), min(center_y + size, size * 2)
                x1b, y1b = 0, 0
            x2b, y2b = x1b + (x2a - x1a), y1b + (y2a - y1a)
            canvas[:, y1a:y2a, x1a:x2a] = image[:, y1b:y2b, x1b:x2b]

            if labels.numel() > 0:
                boxes = self._xywhn_to_xyxy(labels[:, 1:5], size)
                boxes[:, [0, 2]] += x1a - x1b
                boxes[:, [1, 3]] += y1a - y1b
                mosaic_boxes.append(torch.cat([labels[:, :1], boxes], dim=1))

        crop_x = int(np.clip(center_x - size // 2, 0, size))
        crop_y = int(np.clip(center_y - size // 2, 0, size))
        image = canvas[:, crop_y:crop_y + size, crop_x:crop_x + size]
        if not mosaic_boxes:
            return image, torch.zeros((0, 5), dtype=torch.float32)
        labels = torch.cat(mosaic_boxes, dim=0)
        labels[:, [1, 3]] -= crop_x
        labels[:, [2, 4]] -= crop_y
        return image, self._clip_and_normalize(labels, size)

    @staticmethod
    def _xywhn_to_xyxy(boxes, size):
        result = torch.empty_like(boxes)
        result[:, 0] = (boxes[:, 0] - boxes[:, 2] * 0.5) * size
        result[:, 1] = (boxes[:, 1] - boxes[:, 3] * 0.5) * size
        result[:, 2] = (boxes[:, 0] + boxes[:, 2] * 0.5) * size
        result[:, 3] = (boxes[:, 1] + boxes[:, 3] * 0.5) * size
        return result

    @staticmethod
    def _clip_and_normalize(labels, size):
        labels[:, 1:5].clamp_(0, size)
        widths = labels[:, 3] - labels[:, 1]
        heights = labels[:, 4] - labels[:, 2]
        labels = labels[(widths > 1.0) & (heights > 1.0)]
        if labels.numel() == 0:
            return torch.zeros((0, 5), dtype=torch.float32)
        boxes = labels[:, 1:5].clone()
        labels[:, 1] = ((boxes[:, 0] + boxes[:, 2]) * 0.5) / size
        labels[:, 2] = ((boxes[:, 1] + boxes[:, 3]) * 0.5) / size
        labels[:, 3] = (boxes[:, 2] - boxes[:, 0]) / size
        labels[:, 4] = (boxes[:, 3] - boxes[:, 1]) / size
        return labels

    @staticmethod
    def _augment(image, labels):
        from torchvision.transforms import functional as TF

        size = image.shape[-1]
        scale = float(np.random.uniform(0.5, 1.5))
        scaled_size = max(1, int(round(size * scale)))
        scaled = F.interpolate(
            image.unsqueeze(0), size=(scaled_size, scaled_size),
            mode='bilinear', align_corners=False).squeeze(0)
        offset = (size - scaled_size) // 2
        if scaled_size <= size:
            result = torch.full_like(image, 114.0 / 255.0)
            result[:, offset:offset + scaled_size,
                   offset:offset + scaled_size] = scaled
        else:
            crop = -offset
            result = scaled[:, crop:crop + size, crop:crop + size]
        image = result
        if labels.numel() > 0:
            boxes = BDD100KDetectionDataset._xywhn_to_xyxy(labels[:, 1:5], size)
            boxes.mul_(scale).add_(offset)
            labels = torch.cat([labels[:, :1], boxes], dim=1)
            labels = BDD100KDetectionDataset._clip_and_normalize(labels, size)

        if np.random.rand() < 0.5:
            image = torch.flip(image, dims=[2])
            if labels.numel() > 0:
                labels = labels.clone()
                labels[:, 1] = 1.0 - labels[:, 1]

        image = TF.adjust_hue(image, float(np.random.uniform(-0.014, 0.014)))
        image = TF.adjust_saturation(
            image, max(0.0, float(np.random.uniform(1.0 - 0.68, 1.0 + 0.68))))
        image = TF.adjust_brightness(
            image, max(0.0, float(np.random.uniform(1.0 - 0.36, 1.0 + 0.36))))
        image.clamp_(0.0, 1.0)
        return image, labels


def make_bdd100k_fisher_dataset(dataset, max_samples=None):
    """Return a deterministic, non-augmented view of one client's records."""
    if not isinstance(dataset, BDD100KDetectionDataset):
        raise TypeError(
            'BDD100K Fisher requires a BDD100KDetectionDataset client split.')
    records = dataset.records
    if max_samples is not None:
        max_samples = int(max_samples)
        if max_samples <= 0:
            raise ValueError('BDD100K Fisher max samples must be positive.')
        if max_samples < len(records):
            # Even spacing is deterministic and avoids biasing Fisher toward
            # the beginning of a client's shuffled partition.
            indices = np.linspace(
                0, len(records) - 1, num=max_samples, dtype=np.int64)
            records = [records[index] for index in indices.tolist()]
    return BDD100KDetectionDataset(
        records, img_size=dataset.img_size, augment=False,
        mosaic_prob=0.0)


def _rebalance_minimum(idx_batch, minimum):
    if minimum <= 0:
        return idx_batch
    total = sum(len(indices) for indices in idx_batch)
    if minimum * len(idx_batch) > total:
        raise ValueError(
            f'Cannot assign at least {minimum} BDD100K samples to '
            f'{len(idx_batch)} clients with only {total} samples.')

    while min(map(len, idx_batch)) < minimum:
        receiver = min(range(len(idx_batch)), key=lambda i: len(idx_batch[i]))
        donor = max(range(len(idx_batch)), key=lambda i: len(idx_batch[i]))
        if len(idx_batch[donor]) <= minimum:
            raise RuntimeError('BDD100K minimum-client-size rebalancing stalled.')
        move_count = min(
            minimum - len(idx_batch[receiver]),
            len(idx_batch[donor]) - minimum,
        )
        moved = idx_batch[donor][-move_count:]
        del idx_batch[donor][-move_count:]
        idx_batch[receiver].extend(moved)
    return idx_batch


def partition_bdd100k_noniid(primary_labels, n_clients, alpha,
                             min_samples_per_client=50):
    """Partition frames by dominant detection class using a Dirichlet prior."""
    labels = np.asarray(primary_labels, dtype=np.int64)
    if n_clients <= 0 or alpha <= 0:
        raise ValueError('n_clients and alpha must be positive.')
    idx_batch = [[] for _ in range(n_clients)]

    for class_id in range(BDD100K_DETECTION_NUM_CLASSES):
        class_indices = np.flatnonzero(labels == class_id)
        np.random.shuffle(class_indices)
        if class_indices.size == 0:
            continue
        proportions = np.random.dirichlet(
            np.full(n_clients, float(alpha), dtype=np.float64))
        boundaries = (np.cumsum(proportions) * class_indices.size).astype(int)[:-1]
        for client_id, split_indices in enumerate(np.split(class_indices, boundaries)):
            idx_batch[client_id].extend(split_indices.tolist())

    background_indices = np.flatnonzero(labels < 0)
    np.random.shuffle(background_indices)
    for offset, sample_index in enumerate(background_indices.tolist()):
        idx_batch[offset % n_clients].append(sample_index)

    for indices in idx_batch:
        np.random.shuffle(indices)
    idx_batch = _rebalance_minimum(idx_batch, int(min_samples_per_client))
    for indices in idx_batch:
        np.random.shuffle(indices)

    flattened = [index for indices in idx_batch for index in indices]
    if len(flattened) != len(labels) or len(set(flattened)) != len(labels):
        raise RuntimeError('BDD100K partition must cover every frame exactly once.')
    return idx_batch


def _record_partition_key(record, class_frequencies):
    """Build a detection-aware stratum from all labels and scene metadata."""
    present_classes = sorted({int(box[0]) for box in record['boxes']})
    if present_classes:
        rarest_class = min(
            present_classes,
            key=lambda class_id: (class_frequencies[class_id], class_id))
    else:
        rarest_class = -1
    attributes = record.get('attributes') or {}
    return (
        str(attributes.get('weather', 'undefined')).lower(),
        str(attributes.get('scene', 'undefined')).lower(),
        str(attributes.get('timeofday', 'undefined')).lower(),
        int(rarest_class),
    )


def _rebalance_minimum_preserving_strata(idx_batch, minimum, partition_keys):
    """Repair undersized clients while retaining their existing strata bias."""
    if minimum <= 0:
        return idx_batch
    total = sum(len(indices) for indices in idx_batch)
    if minimum * len(idx_batch) > total:
        raise ValueError(
            f'Cannot assign at least {minimum} BDD100K samples to '
            f'{len(idx_batch)} clients with only {total} samples.')

    while min(map(len, idx_batch)) < minimum:
        receiver = min(range(len(idx_batch)), key=lambda i: len(idx_batch[i]))
        donor = max(range(len(idx_batch)), key=lambda i: len(idx_batch[i]))
        donor_surplus = len(idx_batch[donor]) - minimum
        if donor_surplus <= 0:
            raise RuntimeError('BDD100K minimum-client-size rebalancing stalled.')

        receiver_counts = Counter(
            partition_keys[index] for index in idx_batch[receiver])
        donor_counts = Counter(
            partition_keys[index] for index in idx_batch[donor])
        if receiver_counts:
            candidate_keys = sorted(
                donor_counts,
                key=lambda key: (receiver_counts.get(key, 0),
                                 donor_counts[key]),
                reverse=True,
            )
        else:
            candidate_keys = sorted(
                donor_counts, key=donor_counts.get, reverse=True)

        selected_key = candidate_keys[0]
        candidates = [
            index for index in idx_batch[donor]
            if partition_keys[index] == selected_key
        ]
        move_count = min(
            minimum - len(idx_batch[receiver]), donor_surplus,
            len(candidates),
        )
        moved = candidates[-move_count:]
        moved_set = set(moved)
        idx_batch[donor] = [
            index for index in idx_batch[donor] if index not in moved_set
        ]
        idx_batch[receiver].extend(moved)
    return idx_batch


def partition_bdd100k_multilabel_domain(records, n_clients, alpha,
                                         min_samples_per_client=50):
    """Dirichlet-partition multi-label frames by scene domain and rare class.

    BDD100K frames usually contain several object classes. A dominant-class
    partition hides that heterogeneity because common car/sign boxes occur in
    nearly every client. The combined domain/rarest-class strata retain every
    frame exactly once while exposing both environment and long-tail label
    shifts to the federated clients.
    """
    if n_clients <= 0 or alpha <= 0:
        raise ValueError('n_clients and alpha must be positive.')
    if not records:
        raise ValueError('BDD100K partition requires at least one record.')
    class_frequencies = np.zeros(
        BDD100K_DETECTION_NUM_CLASSES, dtype=np.int64)
    for record in records:
        for class_id, *_ in record['boxes']:
            class_frequencies[int(class_id)] += 1

    strata = {}
    for index, record in enumerate(records):
        key = _record_partition_key(record, class_frequencies)
        strata.setdefault(key, []).append(index)

    # Draw one distribution over all strata for each client, as the
    # classification path draws one persistent distribution over all classes.
    # Re-drawing an independent client allocation for every stratum makes the
    # shifts cancel when a dataset contains many domain/class combinations.
    ordered_strata = sorted(
        strata.items(), key=lambda item: (-len(item[1]), item[0]))
    client_preferences = np.stack([
        np.random.dirichlet(np.full(
            len(ordered_strata), float(alpha), dtype=np.float64))
        for _ in range(n_clients)
    ])

    idx_batch = [[] for _ in range(n_clients)]
    for stratum_index, (_, stratum_indices) in enumerate(ordered_strata):
        indices = np.asarray(stratum_indices, dtype=np.int64)
        np.random.shuffle(indices)
        proportions = client_preferences[:, stratum_index]
        proportions = proportions / proportions.sum()
        boundaries = (np.cumsum(proportions) * len(indices)).astype(int)[:-1]
        for client_id, split_indices in enumerate(
                np.split(indices, boundaries)):
            idx_batch[client_id].extend(split_indices.tolist())

    for indices in idx_batch:
        np.random.shuffle(indices)
    partition_keys = [
        _record_partition_key(record, class_frequencies)
        for record in records
    ]
    idx_batch = _rebalance_minimum_preserving_strata(
        idx_batch, int(min_samples_per_client), partition_keys)
    for indices in idx_batch:
        np.random.shuffle(indices)

    flattened = [index for indices in idx_batch for index in indices]
    if (len(flattened) != len(records) or
            len(set(flattened)) != len(records)):
        raise RuntimeError('BDD100K partition must cover every frame exactly once.')
    return idx_batch


def split_bdd100k_validation_dataset(dataset, sample_count=500, seed=41):
    """Return deterministic, disjoint server-validation and final-test views."""
    dataset_size = len(dataset)
    if dataset_size < 2:
        raise ValueError(
            'BDD100K held-out validation splitting requires at least two samples.')
    sample_count = int(sample_count)
    if sample_count <= 0:
        raise ValueError('BDD100K server-validation sample count must be positive.')
    # Smoke-test caps can make the requested validation subset larger than the
    # available official validation split. Keep both views useful in that case.
    sample_count = min(sample_count, max(1, dataset_size // 2))

    generator = np.random.RandomState(int(seed))
    permutation = generator.permutation(dataset_size)
    server_indices = sorted(permutation[:sample_count].tolist())
    final_indices = sorted(permutation[sample_count:].tolist())
    return (
        torch.utils.data.Subset(dataset, server_indices),
        torch.utils.data.Subset(dataset, final_indices),
    )


def _primary_class_counts(primary_labels, indices):
    values, counts = np.unique(np.asarray(primary_labels)[indices], return_counts=True)
    return {
        int(value): int(count)
        for value, count in zip(values, counts) if int(value) >= 0
    }


def _box_class_counts(records, indices):
    counts = np.zeros(BDD100K_DETECTION_NUM_CLASSES, dtype=np.int64)
    for index in indices:
        for class_id, *_ in records[index]['boxes']:
            counts[int(class_id)] += 1
    return {
        class_id: int(count)
        for class_id, count in enumerate(counts) if count > 0
    }


def _mean_pairwise_js_divergence(client_counts):
    distributions = []
    for counts in client_counts:
        counts = np.asarray(counts, dtype=np.float64)
        distributions.append(counts / max(counts.sum(), 1.0))
    divergences = []
    for left in range(len(distributions)):
        for right in range(left + 1, len(distributions)):
            p, q = distributions[left], distributions[right]
            midpoint = 0.5 * (p + q)
            p_mask = p > 0
            q_mask = q > 0
            divergence = 0.5 * np.sum(
                p[p_mask] * np.log2(p[p_mask] / midpoint[p_mask]))
            divergence += 0.5 * np.sum(
                q[q_mask] * np.log2(q[q_mask] / midpoint[q_mask]))
            divergences.append(float(divergence))
    return float(np.mean(divergences)) if divergences else 0.0


def get_bdd100k_detection_data(n_client, alpha=0.5, dataroot=None,
                                img_size=640, min_samples_per_client=50,
                                max_train_samples=None, max_val_samples=None,
                                mosaic_prob=1.0,
                                partition='multilabel_domain'):
    if dataroot is None:
        dataroot = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'data', 'bdd100k')
    dataroot = os.path.abspath(dataroot)

    train_records = _load_records(dataroot, 'train', max_train_samples)
    val_records = _load_records(dataroot, 'val', max_val_samples)
    primary_labels = np.asarray(
        [record['primary_class'] for record in train_records], dtype=np.int64)
    if partition == 'primary':
        idx_batch = partition_bdd100k_noniid(
            primary_labels, n_client, alpha, min_samples_per_client)
    elif partition == 'multilabel_domain':
        idx_batch = partition_bdd100k_multilabel_domain(
            train_records, n_client, alpha, min_samples_per_client)
    else:
        raise ValueError(
            f'Unknown BDD100K partition {partition!r}.')

    train_eval_dataset = BDD100KDetectionDataset(
        train_records, img_size=img_size, augment=False)
    val_dataset = BDD100KDetectionDataset(
        val_records, img_size=img_size, augment=False)
    # Each client owns a separate records list so mosaic augmentation cannot
    # draw images from another client's non-IID partition.
    client_datasets = [
        BDD100KDetectionDataset(
            [train_records[index] for index in indices],
            img_size=img_size, augment=True, mosaic_prob=mosaic_prob)
        for indices in idx_batch
    ]
    net_cls_counts = {
        client_id: _box_class_counts(train_records, indices)
        for client_id, indices in enumerate(idx_batch)
    }

    global_box_counts = np.zeros(BDD100K_DETECTION_NUM_CLASSES, dtype=np.float32)
    for record in train_records:
        for class_id, *_ in record['boxes']:
            global_box_counts[class_id] += 1
    class_weights = _compute_class_weights(global_box_counts)

    sizes = [len(dataset) for dataset in client_datasets]
    dense_client_counts = [
        [net_cls_counts[client_id].get(class_id, 0)
         for class_id in range(BDD100K_DETECTION_NUM_CLASSES)]
        for client_id in range(n_client)
    ]
    class_frequencies = global_box_counts.astype(np.int64)
    partition_keys = [
        _record_partition_key(record, class_frequencies)
        for record in train_records
    ]
    unique_partition_keys = sorted(set(partition_keys))
    partition_key_to_id = {
        key: index for index, key in enumerate(unique_partition_keys)
    }
    dense_stratum_counts = []
    for client_indices in idx_batch:
        counts = np.zeros(len(unique_partition_keys), dtype=np.int64)
        for record_index in client_indices:
            counts[partition_key_to_id[partition_keys[record_index]]] += 1
        dense_stratum_counts.append(counts)
    print(f'[data_bdd100k] {len(train_records)} train / {len(val_records)} val frames')
    print(f'[data_bdd100k] Partition: {partition} alpha={float(alpha):.4g}')
    print(f'[data_bdd100k] Client sizes: min={min(sizes)} max={max(sizes)} '
          f'mean={np.mean(sizes):.1f}')
    print(f'[data_bdd100k] GT box-class counts by client: {net_cls_counts}')
    print('[data_bdd100k] Mean pairwise box-distribution JS divergence: '
          f'{_mean_pairwise_js_divergence(dense_client_counts):.6f}')
    print('[data_bdd100k] Mean pairwise domain/rare-class stratum JS '
          f'divergence: {_mean_pairwise_js_divergence(dense_stratum_counts):.6f}')
    print(f'[data_bdd100k] GT box class counts: {global_box_counts.astype(int).tolist()}')
    return (client_datasets, train_eval_dataset, val_dataset, net_cls_counts,
            class_weights, global_box_counts)


def bdd100k_detection_collate_fn(batch):
    images = torch.stack([item[0] for item in batch], dim=0)
    labels = [item[1] for item in batch]
    return images, labels
