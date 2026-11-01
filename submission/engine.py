"""
Training helpers used by fashion_training.py: seeding, a dataset view with its own transform,
and one-epoch train / evaluate loops.
"""

import copy
import random
import numpy as np
import torch


def set_seed(seed):
    # Fix the random number generators, so that runs can be repeated
    # (exactly on the CPU; on the GPU cuDNN may still pick non-deterministic kernels)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SubsetWithTransform(torch.utils.data.Dataset):
    """
    Part of a dataset (given by indices) with its own transform, so that training and
    validation data can use different transforms.
    """
    def __init__(self, dataset, indices, transform=None):
        self.dataset = dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        image, label = self.dataset[self.indices[idx]]
        if self.transform:
            image = self.transform(image)
        return image, int(label)


def autocast(device, enabled):
    # bfloat16 mixed precision on the GPU: faster, and unlike float16 it needs no loss scaling
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=enabled and device.type == 'cuda')


def resolve_mix(kind, alpha, prob):
    """Validate mixing settings and fill in the default Beta parameter."""
    if kind not in (None, 'mixup', 'cutmix'):
        raise ValueError(f"Unknown mix kind '{kind}', must be None, 'mixup' or 'cutmix'.")
    if not 0 <= prob <= 1:
        raise ValueError('mix_prob must be between 0 and 1.')
    if kind is not None:
        if alpha is None:
            alpha = 0.2 if kind == 'mixup' else 1.0
        if not alpha > 0:
            raise ValueError('mix_alpha must be positive.')
    return alpha


def mix_batch(inputs, labels, kind=None, alpha=None, prob=0.5):
    """Mix one batch and return (inputs, labels_a, labels_b, lam)."""
    alpha = resolve_mix(kind, alpha, prob)
    # Keep the random streams unchanged when mixing is off.
    if kind is None or prob == 0 or np.random.random() >= prob:
        return inputs, labels, labels, 1.0

    lam = float(np.random.beta(alpha, alpha))
    # drawn on the batch's device: copying a CPU permutation to the GPU would wait for all queued GPU work
    perm = torch.randperm(inputs.size(0), device=inputs.device)
    labels_b = labels[perm]
    if kind == 'mixup':
        return lam * inputs + (1 - lam) * inputs[perm], labels, labels_b, lam

    height, width = inputs.shape[-2:]
    side = np.sqrt(1 - lam)
    box_width, box_height = int(width * side), int(height * side)
    cx, cy = np.random.randint(width), np.random.randint(height)
    left, right = max(cx - box_width // 2, 0), min(cx + (box_width + 1) // 2, width)
    top, bottom = max(cy - box_height // 2, 0), min(cy + (box_height + 1) // 2, height)
    mixed = inputs.clone()
    mixed[:, :, top:bottom, left:right] = inputs[perm, :, top:bottom, left:right]
    # Clipping the box changes how much of each label is actually present.
    lam = 1 - (right - left) * (bottom - top) / (width * height)
    return mixed, labels, labels_b, lam


class ModelEMA:
    """Average parameters and buffers without adding them to the training graph."""
    def __init__(self, model, decay):
        if not 0 < decay < 1:
            raise ValueError('ema must be between 0 and 1 (exclusive).')
        self.model = copy.deepcopy(model).eval()
        self.model.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        # Start with short averages so random initial weights fade quickly.
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        current = dict(model.named_parameters())
        current.update(model.named_buffers())
        averaged = dict(self.model.named_parameters())
        averaged.update(self.model.named_buffers())
        ema_values, new_values = [], []
        for name, value in averaged.items():
            if value.is_floating_point():
                ema_values.append(value)
                new_values.append(current[name])
            else:
                value.copy_(current[name])
        # one fused update for all tensors (a loop of small kernels would slow every step down noticeably):
        # ema + (1 - decay) * (new - ema) = decay * ema + (1 - decay) * new
        torch._foreach_lerp_(ema_values, new_values, 1 - decay)
        self.updates += 1


def train(model, data_loader, criterion, optimizer, device, scheduler=None, amp=False,
          mix=None, mix_alpha=None, mix_prob=0.5, ema=None, channels_last=False):
    """One epoch of training. Returns (mean loss, accuracy) over the training batches seen."""
    model.to(device)
    if channels_last:
        model.to(memory_format=torch.channels_last)
    if ema is not None:
        ema.model.to(device)
        if channels_last:
            ema.model.to(memory_format=torch.channels_last)
    model.train()

    # Running totals stay on the device: calling .item() every batch would make the CPU wait for the GPU each
    # step, and these small models are limited by how fast the CPU queues GPU work, not by the GPU itself
    epoch_loss = torch.zeros((), device=device)
    n_correct = torch.zeros((), dtype=torch.long, device=device)
    n_samples = 0
    for inputs, labels in data_loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        inputs, labels_a, labels_b, lam = mix_batch(inputs, labels, mix, mix_alpha, mix_prob)
        if channels_last:
            inputs = inputs.to(memory_format=torch.channels_last)

        optimizer.zero_grad(set_to_none=True)
        with autocast(device, amp):
            outputs = model(inputs)
            loss = criterion(outputs, labels_a)
            if lam != 1:
                loss = lam * loss + (1 - lam) * criterion(outputs, labels_b)
        loss.backward()
        optimizer.step()
        if ema is not None:
            ema.update(model)
        if scheduler is not None:
            scheduler.step()  # per-batch schedules (OneCycle, cosine with warmup)

        epoch_loss += loss.detach().float() * inputs.size(0)  # loss is the mean over the batch
        accuracy_labels = labels_a if lam >= 0.5 else labels_b
        n_correct += (outputs.argmax(dim=1) == accuracy_labels).sum()
        n_samples += inputs.size(0)

    return epoch_loss.item() / max(n_samples, 1), n_correct.item() / max(n_samples, 1)


def evaluate(model, data_loader, criterion, device, amp=False, return_predictions=False,
             channels_last=False):
    """Returns (mean loss, accuracy), plus (predictions, targets) arrays if return_predictions."""
    model.to(device)
    if channels_last:
        model.to(memory_format=torch.channels_last)
    model.eval()

    targets = []
    predictions = []
    total_loss = 0.0

    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs = inputs.to(device, non_blocking=True)
            if channels_last:
                inputs = inputs.to(memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=True)

            with autocast(device, amp):
                outputs = model(inputs)
            loss = criterion(outputs.float(), labels)

            targets.append(labels.cpu())
            predictions.append(outputs.argmax(dim=1).cpu())
            total_loss += loss.item() * inputs.size(0)

    targets = torch.cat(targets).numpy() if targets else np.array([], dtype=np.int64)
    predictions = torch.cat(predictions).numpy() if predictions else np.array([], dtype=np.int64)
    accuracy = float((predictions == targets).mean()) if len(targets) else float('nan')
    avg_loss = total_loss / max(len(targets), 1)
    if return_predictions:
        return avg_loss, accuracy, predictions, targets
    return avg_loss, accuracy
