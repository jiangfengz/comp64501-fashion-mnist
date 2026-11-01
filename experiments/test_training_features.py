"""CPU checks; run from the repo root with python -m experiments.test_training_features."""
import math
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from submission import engine
from submission.fashion_model import Net
from submission.fashion_training import get_transforms, train_fashion_model


MODEL_KWARGS = {'arch': 'simple_cnn', 'channels': [8, 16, 16]}
AUGMENT = {'crop_padding': 2, 'hflip': True, 'erasing': 0.25, 'auto': 'trivial'}


class DummyDataset:
    def __init__(self, images, labels):
        self.data = images
        self.targets = labels
        self.transform = None

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image = Image.fromarray(self.data[idx].numpy())
        label = self.targets[idx]
        if self.transform:
            image = self.transform(image)
        return image, label


def make_dummy(size):
    generator = torch.Generator().manual_seed(123)
    images = torch.randint(0, 256, (size, 28, 28), dtype=torch.uint8, generator=generator)
    return DummyDataset(images, torch.arange(size) % 10)


def run_training(dataset, **kwargs):
    options = {'n_epochs': 2, 'batch_size': 32, 'USE_GPU': False, 'seed': 0,
               'model_kwargs': MODEL_KWARGS, 'return_state_dict_only': False,
               'train_indices': list(range(192)), 'val_indices': list(range(192, 256)),
               'label_smoothing': 0.1, 'augment': AUGMENT, 'verbose': False}
    options.update(kwargs)
    return train_fashion_model(dataset, **options)


def same_weights(first, second):
    return first.keys() == second.keys() and all(torch.equal(first[name], second[name]) for name in first)


def check_marker():
    dummy = make_dummy(30)
    assert dummy.data.dtype == torch.uint8 and isinstance(dummy[0][0], Image.Image)
    state = train_fashion_model(dummy, n_epochs=1, USE_GPU=False, return_state_dict_only=True)
    assert isinstance(state, dict) and state
    model = Net()
    assert sum(parameter.numel() for parameter in model.parameters()) <= 100_000
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        assert model(torch.zeros(2, 1, 28, 28)).shape == (2, 10)
    print('PASS marker-style PIL dataset and default Net reload')


def check_features(dataset):
    configs = [('mixup', {'mix': 'mixup'}),
               ('cutmix', {'mix': 'cutmix'}),
               ('ema', {'ema': 0.99}),
               ('channels_last', {'channels_last': True}),
               ('combined_mixup', {'mix': 'mixup', 'ema': 0.99, 'channels_last': True}),
               ('combined_cutmix', {'mix': 'cutmix', 'ema': 0.99, 'channels_last': True})]
    states = {}
    transform = get_transforms('eval')
    val_images = torch.stack([transform(dataset[i][0]) for i in range(192, 256)])
    val_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(val_images, dataset.targets[192:256]), batch_size=1000)
    expected_keys = {'epoch', 'lr', 'train_loss', 'train_acc', 'val_loss', 'val_acc',
                     'val_loss_raw', 'val_acc_raw', 'epoch_time'}

    for name, options in configs:
        rows = []
        with patch.object(engine, 'evaluate', wraps=engine.evaluate) as evaluate:
            state, history = run_training(dataset, epoch_callback=rows.append, **options)
        assert set(history) == expected_keys
        assert history['epoch'] == [1, 2]
        assert all(len(values) == 2 for values in history.values())
        assert len(rows) == 2 and all(set(row) == expected_keys for row in rows)
        for epoch, row in enumerate(rows):
            assert all(row[key] == history[key][epoch] for key in expected_keys)
        for key in ('train_loss', 'val_loss', 'val_loss_raw'):
            assert all(math.isfinite(value) for value in history[key]), (name, key)
        for key in ('train_acc', 'val_acc', 'val_acc_raw'):
            assert all(0 <= value <= 1 for value in history[key]), (name, key)
        has_ema = options.get('ema') is not None
        assert evaluate.call_count == (4 if has_ema else 2)
        if not has_ema:
            assert history['val_loss_raw'] == history['val_loss']
            assert history['val_acc_raw'] == history['val_acc']

        model = Net(**MODEL_KWARGS)
        model.load_state_dict(state)
        assert all(tensor.device.type == 'cpu' and tensor.is_contiguous() for tensor in state.values())
        assert all(torch.isfinite(tensor).all().item() for tensor in state.values())
        # The saved weights must reproduce the reported validation metrics, including EMA.
        loss, accuracy = engine.evaluate(model, val_loader, torch.nn.CrossEntropyLoss(), torch.device('cpu'),
                                         channels_last=options.get('channels_last', False))
        assert math.isclose(loss, history['val_loss'][-1], rel_tol=1e-6, abs_tol=1e-6)
        assert accuracy == history['val_acc'][-1]
        states[name] = state
        print(f'PASS {name}: smoothing, augmentation, history, callback and reload')
    return states


def check_ema(ema_state, raw_state):
    assert ema_state.keys() == raw_state.keys()
    assert any(not torch.equal(ema_state[name], raw_state[name])
               for name in ema_state if name.endswith('weight'))

    for decay in (0.99, 0.15):
        model = torch.nn.Linear(2, 1)
        model.register_buffer('running_mean', torch.tensor([1.0, -1.0]))
        model.register_buffer('running_var', torch.tensor([2.0, 3.0]))
        model.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long))
        model.register_buffer('temporary', torch.tensor([4.0]), persistent=False)
        averaged = engine.ModelEMA(model, decay)
        expected = {name: value.detach().clone() for name, value in model.state_dict().items()}
        expected_temporary = model.temporary.clone()
        assert not averaged.model.training
        assert all(not parameter.requires_grad for parameter in averaged.model.parameters())
        for name, value in averaged.model.state_dict().items():
            assert value.data_ptr() != model.state_dict()[name].data_ptr()
            assert value.device == model.state_dict()[name].device
        for t in range(3):
            with torch.no_grad():
                model.weight.fill_(t + 1.0)
                model.bias.fill_(-t - 1.0)
                model.running_mean.add_(0.5)
                model.running_var.add_(1.0)
                model.num_batches_tracked.add_(1)
                model.temporary.add_(0.25)
            d = min(decay, (1 + t) / (10 + t))
            expected_temporary = d * expected_temporary + (1 - d) * model.temporary
            for name, current in model.state_dict().items():
                if current.is_floating_point():
                    expected[name] = d * expected[name] + (1 - d) * current
                else:
                    expected[name] = current.clone()
            averaged.update(model)
            assert averaged.updates == t + 1
            assert torch.allclose(averaged.model.temporary, expected_temporary, rtol=1e-6, atol=1e-7)
            for name, value in averaged.model.state_dict().items():
                if value.is_floating_point():
                    assert torch.allclose(value, expected[name], rtol=1e-6, atol=1e-7), (t, name)
                else:
                    assert torch.equal(value, expected[name]), (t, name)
    print('PASS EMA returned weights, three warm-up updates and floating/integer buffers')


def check_mix_batch():
    inputs = torch.arange(4 * 8 * 10, dtype=torch.float32).reshape(4, 1, 8, 10)
    original = inputs.clone()
    labels = torch.arange(4)
    engine.set_seed(0)
    mixed, labels_a, labels_b, lam = engine.mix_batch(inputs, labels, 'mixup', prob=1)
    assert 0 <= lam <= 1 and torch.equal(labels_a, labels)
    assert sorted(labels_b.tolist()) == labels.tolist()
    assert torch.equal(mixed, lam * inputs + (1 - lam) * inputs[labels_b])
    assert torch.equal(inputs, original)

    inputs = torch.stack([torch.zeros(1, 8, 10), torch.ones(1, 8, 10)])
    original = inputs.clone()
    labels = torch.arange(2)
    # Force a swap so the box area can be measured from every changed pixel.
    for centre in ((5, 4), (0, 0), (9, 7)):
        with patch.object(np.random, 'beta', return_value=0.4), \
                patch.object(np.random, 'randint', side_effect=centre), \
                patch.object(torch, 'randperm', return_value=torch.tensor([1, 0])) as randperm:
            mixed, labels_a, labels_b, lam = engine.mix_batch(inputs, labels, 'cutmix', prob=1)
        randperm.assert_called_once_with(2, device=inputs.device)
        assert torch.equal(labels_a, labels) and torch.equal(labels_b, torch.tensor([1, 0]))
        changed = (mixed != inputs).any(dim=1)
        assert changed[0].any() and torch.equal(changed[0], changed[1])
        positions = changed[0].nonzero()
        top, left = positions.amin(dim=0).tolist()
        bottom, right = positions.amax(dim=0).tolist()
        rectangle = torch.zeros_like(changed[0])
        rectangle[top:bottom + 1, left:right + 1] = True
        assert torch.equal(changed[0], rectangle)
        assert torch.equal(mixed, torch.where(rectangle[None, None], inputs[labels_b], inputs))
        assert lam == 1 - changed[0].sum().item() / (inputs.size(-2) * inputs.size(-1))
        assert torch.equal(inputs, original)

    for kind, prob in ((None, 0.5), ('mixup', 0), ('cutmix', 0)):
        with patch.object(np.random, 'random', side_effect=AssertionError('unexpected random draw')), \
                patch.object(torch, 'randperm', side_effect=AssertionError('unexpected permutation')):
            mixed, labels_a, labels_b, lam = engine.mix_batch(inputs, labels, kind, prob=prob)
        assert mixed is inputs and labels_a is labels and labels_b is labels and lam == 1
    print('PASS MixUp formula, CutMix rectangles and clipped area, disabled mixing')


def check_determinism(dataset, first):
    second, _ = run_training(dataset, mix='mixup')
    assert same_weights(first, second)
    print('PASS two CPU MixUp runs with seed=0 have identical state_dicts')


def check_defaults(dataset, implicit_state, implicit_history):
    explicit_state, explicit_history = run_training(dataset, mix=None, mix_alpha=None, mix_prob=0.5,
                                                     ema=None, channels_last=False)
    assert same_weights(implicit_state, explicit_state)
    for key in implicit_history:
        if key != 'epoch_time':
            assert implicit_history[key] == explicit_history[key], key
    print('PASS explicit feature defaults match omitted arguments')


def check_validation(dataset):
    invalid = ({'mix': 'unknown'}, {'mix_prob': -0.1}, {'mix_prob': 1.1},
               {'mix': 'mixup', 'mix_alpha': 0}, {'mix': 'cutmix', 'mix_alpha': -1},
               {'ema': 0}, {'ema': 1}, {'ema': -0.1}, {'ema': 1.1})
    for options in invalid:
        try:
            run_training(dataset, **options)
        except ValueError:
            pass
        else:
            raise AssertionError(f'Expected ValueError for {options}')
    for kind, prob in (('unknown', 0.5), (None, -0.1), ('mixup', 1.1)):
        try:
            engine.mix_batch(torch.zeros(2, 1, 8, 8), torch.arange(2), kind, prob=prob)
        except ValueError:
            pass
        else:
            raise AssertionError(f'Expected ValueError for mix={kind}, prob={prob}')
    print('PASS invalid mixing and EMA settings raise ValueError')


def main():
    # Small CPU batches spend less time in thread scheduling with one worker thread.
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        check_marker()
        dataset = make_dummy(256)
        states = check_features(dataset)
        raw_state, raw_history = run_training(dataset)
        check_ema(states['ema'], raw_state)
        check_mix_batch()
        check_determinism(dataset, states['mixup'])
        check_defaults(dataset, raw_state, raw_history)
        check_validation(dataset)
        print('ALL PASSED')
    finally:
        torch.set_num_threads(previous_threads)


if __name__ == '__main__':
    main()
