"""Data-free ensemble distillation (Dense) adapted to YOLOv8 detection."""

from __future__ import annotations

import copy
from typing import Any, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from .common import (
    ClientArtifact,
    ExperimentContext,
    evaluate,
    fedavg,
    parameter_megabytes,
)


class CompactImageGenerator(nn.Module):
    """Generate small RGB images and resize only at the YOLO boundary."""

    def __init__(self, latent_dim: int, resolution: int, channels: int = 64):
        super().__init__()
        self.resolution = int(resolution)
        self.channels = int(channels)
        self.project = nn.Linear(latent_dim, channels * 4 * 8 * 8)
        self.blocks = nn.Sequential(
            nn.BatchNorm2d(channels * 4),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(channels * 4, channels * 2, 3, padding=1),
            nn.BatchNorm2d(channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(channels, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        output = self.project(latent).view(latent.shape[0], self.channels * 4, 8, 8)
        output = self.blocks(output)
        if output.shape[-1] != self.resolution:
            output = F.interpolate(
                output, size=(self.resolution, self.resolution),
                mode="bilinear", align_corners=False)
        return output


class _BatchNormFeatureHook:
    def __init__(self, module: nn.modules.batchnorm._BatchNorm):
        self.module = module
        self.value = torch.tensor(0.0)
        self.handle = module.register_forward_hook(self._capture)

    def _capture(self, module: nn.Module, inputs: Tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        value = inputs[0]
        dimensions = [0] + list(range(2, value.ndim))
        mean = value.mean(dim=dimensions)
        variance = value.var(dim=dimensions, unbiased=False)
        self.value = (torch.linalg.vector_norm(mean - module.running_mean) +
                      torch.linalg.vector_norm(variance - module.running_var))

    def remove(self) -> None:
        self.handle.remove()


def _as_raw_map_sequence(value: Any) -> Optional[List[torch.Tensor]]:
    """Return legacy YOLO Detect maps without accepting decoded predictions."""
    if not isinstance(value, (list, tuple)) or not value:
        return None
    if not all(torch.is_tensor(item) and item.ndim == 4 for item in value):
        return None
    return list(value)


def _maps_from_prediction_dict(
        value: Mapping[str, Any]) -> Optional[List[torch.Tensor]]:
    """Rebuild per-level YOLO maps from the current Detect dictionary.

    Recent Ultralytics releases return ``boxes``, ``scores`` and ``feats``
    instead of the historical list of ``[B, no, H, W]`` tensors.  ``boxes``
    and ``scores`` retain the pre-decoding DFL/class logits, concatenated over
    pyramid levels.  Splitting them with the spatial sizes in ``feats``
    recovers the legacy representation used by Dense.
    """
    boxes = value.get("boxes")
    scores = value.get("scores")
    if not (torch.is_tensor(boxes) and torch.is_tensor(scores)):
        return None
    if boxes.ndim != 3 or scores.ndim != 3:
        return None
    if boxes.shape[0] != scores.shape[0] or boxes.shape[-1] != scores.shape[-1]:
        return None

    combined = torch.cat((boxes, scores), dim=1)
    features = value.get("feats")
    if isinstance(features, (list, tuple)) and features and all(
            torch.is_tensor(item) and item.ndim >= 4 for item in features):
        spatial_shapes = [
            (int(item.shape[-2]), int(item.shape[-1])) for item in features
        ]
        split_sizes = [height * width for height, width in spatial_shapes]
        if sum(split_sizes) == combined.shape[-1]:
            return [
                part.reshape(combined.shape[0], combined.shape[1], height, width)
                for part, (height, width) in zip(
                    combined.split(split_sizes, dim=-1), spatial_shapes)
            ]

    # Some Ultralytics variants omit the pyramid features but still expose
    # raw, concatenated box/class logits.  A single flattened level preserves
    # every anchor and remains valid for Dense's channel-wise losses.
    return [combined.unsqueeze(2)]


def _extract_detection_maps(output: Any) -> Optional[List[torch.Tensor]]:
    """Extract raw Detect maps across legacy and current Ultralytics APIs."""
    legacy_maps = _as_raw_map_sequence(output)
    if legacy_maps is not None:
        return legacy_maps

    if isinstance(output, Mapping):
        # End-to-end heads expose both branches.  The one-to-many branch is
        # the backward-compatible YOLOv8 training signal Dense should mimic.
        for key in ("one2many", "preds", "predictions"):
            if key in output:
                maps = _extract_detection_maps(output[key])
                if maps is not None:
                    return maps

        maps = _maps_from_prediction_dict(output)
        if maps is not None:
            return maps

        for key in ("one2one", "output", "outputs"):
            if key in output:
                maps = _extract_detection_maps(output[key])
                if maps is not None:
                    return maps
        return None

    if isinstance(output, (list, tuple)):
        # Evaluation output is commonly ``(decoded, raw_predictions)``.  Look
        # at auxiliary values first so a decoded 3-D tensor is never mistaken
        # for raw Detect maps.
        ordered = list(output[1:]) + list(output[:1])
        for item in ordered:
            maps = _extract_detection_maps(item)
            if maps is not None:
                return maps
    return None


def _output_structure(value: Any, depth: int = 0) -> str:
    """Create a bounded output description for actionable server errors."""
    if torch.is_tensor(value):
        return f"Tensor(shape={tuple(value.shape)}, dtype={value.dtype})"
    if depth >= 2:
        return type(value).__name__
    if isinstance(value, Mapping):
        items = list(value.items())[:6]
        body = ", ".join(
            f"{key}={_output_structure(item, depth + 1)}"
            for key, item in items)
        if len(value) > len(items):
            body += ", ..."
        return "{" + body + "}"
    if isinstance(value, (list, tuple)):
        items = list(value)[:4]
        body = ", ".join(_output_structure(item, depth + 1) for item in items)
        if len(value) > len(items):
            body += ", ..."
        return f"{type(value).__name__}({body})"
    return type(value).__name__


def _raw_detection_maps(model: torch.nn.Module, images: torch.Tensor, train: bool) -> List[torch.Tensor]:
    raw_model = model.yolo_model
    raw_model.train(train)
    output = raw_model(images)
    maps = _extract_detection_maps(output)
    if maps is not None:
        return maps
    raise RuntimeError(
        "Unsupported Ultralytics output: Dense requires raw multi-scale "
        "YOLO Detect feature maps. Received " + _output_structure(output))


def _class_presence_logits(raw_maps: Sequence[torch.Tensor], class_count: int) -> torch.Tensor:
    logits = [feature[:, -class_count:].flatten(2) for feature in raw_maps]
    return torch.cat(logits, dim=2).mean(dim=2)


def _teacher_targets(
    artifacts: Sequence[ClientArtifact],
    weights: Sequence[float],
    images: torch.Tensor,
    device: torch.device,
) -> List[torch.Tensor]:
    target: List[torch.Tensor] = []
    with torch.no_grad():
        for probability, artifact in zip(weights, artifacts):
            teacher = artifact.model.to(device)
            teacher.eval()
            maps = _raw_detection_maps(teacher, images, train=False)
            if not target:
                target = [float(probability) * item.detach().float()
                          for item in maps]
            else:
                for total, item in zip(target, maps):
                    total.add_(item.detach().float(), alpha=float(probability))
            teacher.cpu()
            del maps
    return target


def _detection_distillation_loss(
    student_maps: Sequence[torch.Tensor],
    teacher_maps: Sequence[torch.Tensor],
    class_count: int,
    temperature: float,
    box_weight: float,
    class_weight: float,
    dfl_weight: float,
) -> Tuple[torch.Tensor, Tuple[float, float, float]]:
    box_loss = torch.zeros((), device=student_maps[0].device)
    class_loss = torch.zeros_like(box_loss)
    dfl_loss = torch.zeros_like(box_loss)
    for student, teacher in zip(student_maps, teacher_maps):
        regression_channels = student.shape[1] - class_count
        if regression_channels <= 0 or regression_channels % 4:
            raise RuntimeError("YOLO Detect output does not expose four DFL sides.")
        reg_max = regression_channels // 4
        student_reg = student[:, :regression_channels].reshape(
            student.shape[0], 4, reg_max, -1)
        teacher_reg = teacher[:, :regression_channels].reshape(
            teacher.shape[0], 4, reg_max, -1)
        student_cls = student[:, regression_channels:]
        teacher_cls = teacher[:, regression_channels:]
        class_loss = class_loss + F.binary_cross_entropy_with_logits(
            student_cls, teacher_cls.sigmoid())
        # DFL defines one categorical distribution over ``reg_max`` bins for
        # every box side and anchor location.  ``batchmean`` would sum over
        # all four sides and all anchors, making this term grow linearly with
        # image resolution (about 8,400 anchors at 640 px).  Sum only over the
        # bins of each distribution, then average the resulting per-side,
        # per-anchor KL values so its scale matches the mean box/class losses.
        dfl_per_bin = F.kl_div(
            F.log_softmax(student_reg / temperature, dim=2),
            F.softmax(teacher_reg / temperature, dim=2),
            reduction="none",
        )
        dfl_loss = dfl_loss + dfl_per_bin.sum(dim=2).mean() * (
            temperature * temperature)
        projection = torch.arange(
            reg_max, device=student.device, dtype=student.dtype).view(1, 1, -1, 1)
        student_distance = (student_reg.softmax(dim=2) * projection).sum(dim=2)
        teacher_distance = (teacher_reg.softmax(dim=2) * projection).sum(dim=2)
        box_loss = box_loss + F.smooth_l1_loss(
            student_distance, teacher_distance)
    layer_count = max(1, len(student_maps))
    box_loss = box_loss / layer_count
    class_loss = class_loss / layer_count
    dfl_loss = dfl_loss / layer_count
    total = (box_weight * box_loss + class_weight * class_loss +
             dfl_weight * dfl_loss)
    return total, (float(box_loss.detach()), float(class_loss.detach()),
                   float(dfl_loss.detach()))


def _synthesize_batch(
    ctx: ExperimentContext,
    generator: CompactImageGenerator,
    student: torch.nn.Module,
    artifact: ClientArtifact,
    latent_dim: int,
    batch_size: int,
    steps: int,
    learning_rate: float,
    bn_weight: float,
    one_hot_weight: float,
    adversarial_weight: float,
    tv_weight: float,
) -> torch.Tensor:
    device = ctx.device
    teacher = artifact.model.to(device)
    teacher.eval()
    hooks = [_BatchNormFeatureHook(module) for module in teacher.modules()
             if isinstance(module, nn.modules.batchnorm._BatchNorm)]
    teacher_parameters = [parameter for parameter in teacher.parameters()]
    student_parameters = [parameter for parameter in student.parameters()]
    teacher_flags = [parameter.requires_grad for parameter in teacher_parameters]
    student_flags = [parameter.requires_grad for parameter in student_parameters]
    for parameter in teacher_parameters + student_parameters:
        parameter.requires_grad_(False)
    latent = torch.randn(batch_size, latent_dim, device=device, requires_grad=True)
    target_classes = torch.arange(batch_size, device=device) % ctx.args["n_c"]
    optimizer = torch.optim.Adam(
        list(generator.parameters()) + [latent], lr=learning_rate,
        betas=(0.5, 0.999))
    best_loss = float("inf")
    best_images = None
    try:
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            small_images = generator(latent)
            images = F.interpolate(
                small_images,
                size=(ctx.args["img_size"], ctx.args["img_size"]),
                mode="bilinear", align_corners=False)
            teacher_maps = _raw_detection_maps(teacher, images, train=False)
            student_maps = _raw_detection_maps(student, images, train=False)
            teacher_logits = _class_presence_logits(
                teacher_maps, ctx.args["n_c"])
            student_logits = _class_presence_logits(
                student_maps, ctx.args["n_c"])
            bn_loss = sum((hook.value for hook in hooks),
                          torch.zeros((), device=device))
            one_hot_loss = F.cross_entropy(teacher_logits, target_classes)
            adversarial_loss = -F.kl_div(
                F.log_softmax(student_logits, dim=1),
                F.softmax(teacher_logits.detach(), dim=1),
                reduction="batchmean")
            tv_loss = ((small_images[:, :, 1:] - small_images[:, :, :-1]).abs().mean() +
                       (small_images[:, :, :, 1:] - small_images[:, :, :, :-1]).abs().mean())
            loss = (bn_weight * bn_loss + one_hot_weight * one_hot_loss +
                    adversarial_weight * adversarial_loss + tv_weight * tv_loss)
            loss.backward()
            optimizer.step()
            current = float(loss.detach())
            if current < best_loss or best_images is None:
                best_loss = current
                best_images = small_images.detach().cpu()
    finally:
        for hook in hooks:
            hook.remove()
        for parameter, flag in zip(teacher_parameters, teacher_flags):
            parameter.requires_grad_(flag)
        for parameter, flag in zip(student_parameters, student_flags):
            parameter.requires_grad_(flag)
        teacher.cpu()
    if best_images is None:
        raise RuntimeError("Dense synthesis failed to produce an image batch.")
    return best_images


def aggregate_dense(
    ctx: ExperimentContext,
    artifacts: Sequence[ClientArtifact],
    weights: Sequence[float],
    *,
    epochs: int,
    synthesis_steps: int,
    synthesis_batch_size: int,
    synthesis_resolution: int,
    latent_dim: int,
    generator_lr: float,
    student_lr: float,
    temperature: float,
    bn_weight: float,
    one_hot_weight: float,
    adversarial_weight: float,
    tv_weight: float,
    box_weight: float,
    class_weight: float,
    dfl_weight: float,
) -> Tuple[torch.nn.Module, float]:
    """Run detection-aware Dense with box, class and DFL distillation."""
    if epochs <= 0 or synthesis_steps <= 0 or synthesis_batch_size <= 0:
        raise ValueError("Dense epochs, synthesis steps and batch size must be positive.")
    student = fedavg(ctx, artifacts, weights).to(ctx.device)
    generator = CompactImageGenerator(
        latent_dim, synthesis_resolution).to(ctx.device)
    optimizer = torch.optim.SGD(
        student.parameters(), lr=student_lr, momentum=0.9)
    pool: List[torch.Tensor] = []
    best_score = float("-inf")
    best_state = None

    for epoch in range(epochs):
        teacher_index = epoch % len(artifacts)
        synthesized = _synthesize_batch(
            ctx, generator, student, artifacts[teacher_index], latent_dim,
            synthesis_batch_size, synthesis_steps, generator_lr,
            bn_weight, one_hot_weight, adversarial_weight, tv_weight)
        pool.append(synthesized)
        student.train()
        totals = []
        for small_images in pool:
            images = F.interpolate(
                small_images.to(ctx.device),
                size=(ctx.args["img_size"], ctx.args["img_size"]),
                mode="bilinear", align_corners=False)
            teacher_maps = _teacher_targets(
                artifacts, weights, images, ctx.device)
            optimizer.zero_grad(set_to_none=True)
            student_maps = _raw_detection_maps(student, images, train=True)
            loss, components = _detection_distillation_loss(
                student_maps, teacher_maps, ctx.args["n_c"], temperature,
                box_weight, class_weight, dfl_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("Dense YOLO distillation loss is non-finite.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=10.0)
            optimizer.step()
            totals.append((float(loss.detach()), components))
        mean_loss = sum(item[0] for item in totals) / len(totals)
        box = sum(item[1][0] for item in totals) / len(totals)
        classification = sum(item[1][1] for item in totals) / len(totals)
        dfl = sum(item[1][2] for item in totals) / len(totals)
        print(f"[Dense YOLO] epoch={epoch + 1}/{epochs} total={mean_loss:.6f} "
              f"box={box:.6f} cls={classification:.6f} dfl={dfl:.6f}")

        # Legacy Dense tests on dataset_val after every distillation epoch;
        # those evaluations are part of the reported server time and the best
        # validation checkpoint is returned.
        validation_metrics = evaluate(ctx, student, split="server")
        validation_score = float(validation_metrics.get("mAP50", 0.0))
        if validation_score > best_score:
            best_score = validation_score
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in student.state_dict().items()
            }

    if best_state is not None:
        student.load_state_dict(best_state)
    student.eval()
    communication_mb = len(artifacts) * parameter_megabytes(student)
    return student, float(communication_mb)
