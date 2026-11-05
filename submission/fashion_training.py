"""
Training code for the submitted model.

train_fashion_model() is called during marking (30 dummy images, 1 epoch, CPU) and by the experiment
scripts in experiments/ (hold-out screening, 5-fold cross-validation), so the submitted weights are
trained by exactly the code that was validated.

This training script uses imports relative to the project root directory.
To run this training script with uv, ensure you're in the project root directory
and execute: uv run -m submission.fashion_training
"""
import math
import os
import time

import numpy as np
import torch, torchvision
from sklearn.model_selection import train_test_split

from submission import engine
from submission.fashion_model import Net

# Pixel mean and std of the 60,000 training images on the [0, 1] scale that ToTensor gives
# (computed in stage 1, see logs/stage1_data/; the test set was not used)
FASHION_MNIST_MEAN = (0.2860,)
FASHION_MNIST_STD = (0.3530,)

# Training-time augmentation, chosen by name or given as a dict with the keys below
AUGMENT_KEYS = {'crop_padding', 'hflip', 'rotation', 'auto', 'erasing'}
AUGMENT_PRESETS = {
    'none': {},
    'basic': {'crop_padding': 2, 'hflip': True},
}
# The final recipe's training augmentation.
DEFAULT_AUGMENT = {'crop_padding': 2, 'hflip': True, 'erasing': 0.262}


def train_fashion_model(fashion_mnist,
                        n_epochs=200,
                        batch_size=128,
                        learning_rate=0.0204,
                        USE_GPU=False,
                        seed=0,
                        model_kwargs=None,
                        return_state_dict_only=True,
                        *,
                        train_indices=None,
                        val_indices=None,
                        val_fraction=0.0,
                        optimizer='sgd',
                        weight_decay=0.00195,
                        momentum=0.9,
                        scheduler='onecycle',
                        warmup_epochs=0,
                        label_smoothing=0.066,
                        augment=None,
                        num_workers=0,
                        amp=False,
                        eval_batch_size=1000,
                        epoch_callback=None,
                        verbose=True,
                        mix=None,
                        mix_alpha=None,
                        mix_prob=0.5,
                        ema=None,
                        channels_last=False):
    """
    You can modify the contents of this function as needed, but DO NOT CHANGE the arguments,
    the function name, or the return value when return_state_dict_only=True, as this will be called during marking!
    (You can change the default values or add additional keyword arguments if needed.)
    During marking this is also run on a small dummy dataset (30 samples, 1 epoch), so it must work on that too.

    Keyword-only arguments added for the experiments (the defaults are what marking uses):
      train_indices, val_indices: explicit split of fashion_mnist (e.g. a saved hold-out or CV fold).
          By default val_fraction=0 trains on everything, with no validation set. A positive value makes
          a stratified split when explicit indices are not given.
      optimizer: 'adam', 'adamw' or 'sgd' (Nesterov momentum); weight_decay is applied to weight
          matrices and conv kernels only, not to biases or BatchNorm parameters.
      scheduler: None (constant), 'onecycle' or 'cosine' (linear warmup for warmup_epochs, then cosine to 0).
      label_smoothing: for the training loss only; validation loss is plain cross-entropy.
      augment: None (DEFAULT_AUGMENT), a preset name from AUGMENT_PRESETS, or a dict (see get_transforms).
      mix: None (off), 'mixup' or 'cutmix', applied to whole training batches.
      mix_alpha: Beta(alpha, alpha) parameter; None uses 0.2 for MixUp and 1.0 for CutMix.
      mix_prob: probability of mixing each batch (0.5 by default).
      ema: None (off) or a decay in (0, 1); validation and returned weights use the moving average.
          val_loss_raw and val_acc_raw always record the trained model's validation metrics.
      channels_last: use channels-last memory format for the models and input batches (speed only).
      num_workers, amp, eval_batch_size: speed only (DataLoader processes, bfloat16 autocast on the GPU).
      epoch_callback: called after every epoch with a dict of that epoch's metrics.
    With return_state_dict_only=False, returns (state_dict, history), history being per-epoch lists.
    """
    mix_alpha = engine.resolve_mix(mix, mix_alpha, mix_prob)
    if ema is not None and not 0 < ema < 1:
        raise ValueError('ema must be between 0 and 1 (exclusive).')

    # Optionally fix the random seed, so that results can be repeated
    if seed is not None:
        engine.set_seed(seed)

    # Optionally use GPU if available
    if USE_GPU and torch.cuda.is_available():
        device = torch.device('cuda')
        torch.backends.cudnn.benchmark = True  # pick the fastest conv kernels for this input size
    else:
        device = torch.device('cpu')
    if verbose:
        print(f"Using device: {device}")

    # Create train-val split
    if train_indices is None:
        train_indices, val_indices = split_indices(fashion_mnist, val_fraction, seed)
    if val_indices is None:
        val_indices = []

    # Create datasets with transforms: random augmentation for training, deterministic for validation
    train_data = engine.SubsetWithTransform(fashion_mnist, train_indices, get_transforms('train', augment))
    pin_memory = device.type == 'cuda'
    train_loader = torch.utils.data.DataLoader(train_data,
                                               batch_size=batch_size,
                                               shuffle=True,
                                               # drop a small last batch (a batch of 1 breaks BatchNorm),
                                               # but keep it when there is only one batch (the 30-image check)
                                               drop_last=len(train_data) > batch_size,
                                               num_workers=num_workers,
                                               pin_memory=pin_memory,
                                               persistent_workers=num_workers > 0,
                                               )
    val_loader = None
    if len(val_indices) > 0:
        # the eval transform is deterministic, so it is applied once here instead of every epoch
        val_data = materialise(engine.SubsetWithTransform(fashion_mnist, val_indices, get_transforms('eval')))
        val_loader = torch.utils.data.DataLoader(val_data,
                                                 batch_size=eval_batch_size,
                                                 shuffle=False,
                                                 pin_memory=pin_memory,
                                                 )

    # Initialize model, loss function, and optimizer
    model = Net(**(model_kwargs or {}))
    model.to(device)
    if channels_last:
        model.to(memory_format=torch.channels_last)
    model_ema = engine.ModelEMA(model, ema) if ema is not None else None
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing).to(device)
    eval_criterion = torch.nn.CrossEntropyLoss().to(device)
    opt = make_optimizer(model, optimizer, learning_rate, weight_decay, momentum)
    sched = make_scheduler(opt, scheduler, learning_rate, n_epochs, len(train_loader), warmup_epochs)

    # Training loop
    history = {key: [] for key in ('epoch', 'lr', 'train_loss', 'train_acc', 'val_loss', 'val_acc',
                                  'val_loss_raw', 'val_acc_raw', 'epoch_time')}
    for epoch in range(1, n_epochs + 1):
        start = time.perf_counter()
        lr = opt.param_groups[0]['lr']
        train_loss, train_acc = engine.train(model, train_loader, criterion, opt, device, sched, amp,
                                             mix=mix, mix_alpha=mix_alpha, mix_prob=mix_prob,
                                             ema=model_ema, channels_last=channels_last)
        val_loss, val_acc = float('nan'), float('nan')
        if val_loader is not None:
            val_loss, val_acc = engine.evaluate(model, val_loader, eval_criterion, device, amp,
                                                channels_last=channels_last)
        val_loss_raw, val_acc_raw = val_loss, val_acc
        if val_loader is not None and model_ema is not None:
            val_loss, val_acc = engine.evaluate(model_ema.model, val_loader, eval_criterion, device, amp,
                                                channels_last=channels_last)
        row = {'epoch': epoch, 'lr': lr, 'train_loss': train_loss, 'train_acc': train_acc,
               'val_loss': val_loss, 'val_acc': val_acc, 'val_loss_raw': val_loss_raw,
               'val_acc_raw': val_acc_raw, 'epoch_time': time.perf_counter() - start}
        for key, value in row.items():
            history[key].append(value)
        if verbose:
            print(f"Epoch [{epoch}/{n_epochs}], Training Loss: {train_loss:.4f}, Training Acc: {train_acc:.4f}, "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, {row['epoch_time']:.1f}s")
        if epoch_callback is not None:
            epoch_callback(row)

    # Return the model's state_dict (weights) - DO NOT CHANGE THIS
    saved_model = model_ema.model if model_ema is not None else model
    state_dict = {name: tensor.detach().cpu().contiguous() for name, tensor in saved_model.state_dict().items()}
    if return_state_dict_only:
        return state_dict
    # Add whatever else you want to return here - return_state_dict_only=True will be enforced at runtime
    return state_dict, history


def split_indices(dataset, val_fraction, seed=None):
    """Stratified train/validation split of a dataset's indices (val_fraction=0: no validation)."""
    indices = np.arange(len(dataset))
    if val_fraction <= 0:
        return indices, indices[:0]
    labels = getattr(dataset, 'targets', None)
    try:
        return train_test_split(indices, test_size=val_fraction, random_state=seed,
                                stratify=None if labels is None else np.asarray(labels))
    except ValueError:  # too few images per class to stratify, e.g. the 30-image marking check
        return train_test_split(indices, test_size=val_fraction, random_state=seed)


def materialise(dataset):
    """Apply a dataset's (deterministic) transform to every item once, and keep the tensors in memory."""
    images, labels = zip(*(dataset[i] for i in range(len(dataset))))
    return torch.utils.data.TensorDataset(torch.stack(images), torch.tensor(labels))


def make_optimizer(model, name, learning_rate, weight_decay, momentum):
    # Weight decay on weight matrices and conv kernels only: decaying biases and BatchNorm scales
    # does not reduce overfitting and can hurt
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    groups = [g for g in ({'params': decay, 'weight_decay': weight_decay},
                          {'params': no_decay, 'weight_decay': 0.0}) if g['params']]
    if name == 'adam':
        return torch.optim.Adam(groups, lr=learning_rate)
    if name == 'adamw':
        return torch.optim.AdamW(groups, lr=learning_rate)
    if name == 'sgd':
        return torch.optim.SGD(groups, lr=learning_rate, momentum=momentum, nesterov=momentum > 0)
    raise ValueError(f"Unknown optimizer '{name}', must be 'adam', 'adamw' or 'sgd'.")


def make_scheduler(optimizer, name, learning_rate, n_epochs, steps_per_epoch, warmup_epochs=0):
    """Learning-rate schedule, stepped after every batch."""
    total_steps = max(n_epochs * steps_per_epoch, 1)
    if name is None or name == 'none':
        return None
    if name == 'onecycle':
        pct_start = warmup_epochs / n_epochs if warmup_epochs > 0 else 0.3
        return torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=learning_rate, total_steps=total_steps,
                                                   pct_start=pct_start)
    if name == 'cosine':
        warmup_steps = warmup_epochs * steps_per_epoch

        def lr_factor(step):
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    raise ValueError(f"Unknown scheduler '{name}', must be None, 'onecycle' or 'cosine'.")


def resolve_augment(augment):
    if augment is None:
        augment = DEFAULT_AUGMENT
    if isinstance(augment, str):
        if augment not in AUGMENT_PRESETS:
            raise ValueError(f"Unknown augmentation preset '{augment}', known: {sorted(AUGMENT_PRESETS)}")
        augment = AUGMENT_PRESETS[augment]
    unknown = set(augment) - AUGMENT_KEYS
    if unknown:  # fail loudly on a typo in an experiment config rather than silently not augmenting
        raise ValueError(f"Unknown augmentation keys {sorted(unknown)}, allowed: {sorted(AUGMENT_KEYS)}")
    return augment


def get_transforms(mode='train', augment=None):
    """
    Define any data augmentations or preprocessing here if needed.
    Only standard torchvision transforms are permitted (no lambda functions, sorry), please check that
    these pass by running model_calls.py before submission. The 'eval' transforms must be
    deterministic (no random augmentation), so only use transforms such as ToTensor, Normalize,
    Pad, Resize or CenterCrop there.

    augment (training only): None for DEFAULT_AUGMENT, a preset name, or a dict with
      crop_padding (int): RandomCrop(28) after zero-padding by this many pixels
      hflip (bool): RandomHorizontalFlip (no vertical flips: upside-down clothes do not occur)
      rotation (degrees): RandomRotation
      auto: 'trivial' (TrivialAugmentWide), 'randaugment' or 'autoaugment' (CIFAR-10 policy)
      erasing (probability): RandomErasing on the normalised tensor
    """
    T = torchvision.transforms
    to_normalised_tensor = [T.ToTensor(), T.Normalize(FASHION_MNIST_MEAN, FASHION_MNIST_STD)]
    if mode == 'train':
        aug = resolve_augment(augment)
        pil_ops = []
        if aug.get('crop_padding'):
            pil_ops.append(T.RandomCrop(28, padding=aug['crop_padding']))
        if aug.get('hflip'):
            pil_ops.append(T.RandomHorizontalFlip())
        if aug.get('rotation'):
            pil_ops.append(T.RandomRotation(aug['rotation']))
        auto = aug.get('auto')
        if auto == 'trivial':
            pil_ops.append(T.TrivialAugmentWide())
        elif auto == 'randaugment':
            pil_ops.append(T.RandAugment())
        elif auto == 'autoaugment':
            pil_ops.append(T.AutoAugment(T.AutoAugmentPolicy.CIFAR10))
        elif auto:
            raise ValueError(f"Unknown auto augmentation '{auto}'")
        tensor_ops = [T.RandomErasing(p=aug['erasing'])] if aug.get('erasing') else []
        tfs = T.Compose(pil_ops + to_normalised_tensor + tensor_ops)
    elif mode == 'eval': # deterministic transforms only
        tfs = T.Compose(to_normalised_tensor)
    else:
        raise ValueError(f"Unknown mode {mode} for transforms, must be 'train' or 'eval'.")
    return tfs


def load_training_data():
    # Load FashionMNIST dataset
    # Do not change the dataset or its parameters
    print("Loading Fashion-MNIST dataset...")
    fashion_mnist = torchvision.datasets.FashionMNIST(
        root="./data",
        train=True,
        download=True,
    )
    # We load in data as the raw PIL images - recommended to have a look in visualise_dataset.ipynb!
    return fashion_mnist


def main():
    # Train on all 60,000 images. Every setting that affects the result is a default above;
    # num_workers, amp and channels_last only change speed. This takes over an hour on the GPU
    # and overwrites the saved weights.
    fashion_mnist = load_training_data()
    use_gpu = torch.cuda.is_available()
    model_weights = train_fashion_model(fashion_mnist, USE_GPU=use_gpu, num_workers=1,
                                         amp=use_gpu, channels_last=use_gpu)

    # Save model weights
    # However you tune and evaluate your model, make sure to save the final weights
    # to submission/model_weights.pth before submission!
    model_save_path = os.path.join('submission', 'model_weights.pth')
    torch.save(model_weights, f=model_save_path)


if __name__ == "__main__":
    main()
