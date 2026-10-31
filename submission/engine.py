"""
Training helpers used by fashion_training.py: seeding, a dataset view with its own transform,
and one-epoch train / evaluate loops.
"""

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


def train(model, data_loader, criterion, optimizer, device, scheduler=None, amp=False):
    """One epoch of training. Returns (mean loss, accuracy) over the training batches seen."""
    model.to(device)
    model.train()

    epoch_loss = 0.0
    n_correct = 0
    n_samples = 0
    for inputs, labels in data_loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(device, amp):
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()  # per-batch schedules (OneCycle, cosine with warmup)

        epoch_loss += loss.item() * inputs.size(0)  # loss.item() is the mean over the batch
        n_correct += (outputs.argmax(dim=1) == labels).sum().item()
        n_samples += inputs.size(0)

    return epoch_loss / max(n_samples, 1), n_correct / max(n_samples, 1)


def evaluate(model, data_loader, criterion, device, amp=False, return_predictions=False):
    """Returns (mean loss, accuracy), plus (predictions, targets) arrays if return_predictions."""
    model.to(device)
    model.eval()

    targets = []
    predictions = []
    total_loss = 0.0

    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs = inputs.to(device, non_blocking=True)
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
