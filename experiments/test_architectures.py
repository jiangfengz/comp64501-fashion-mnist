"""Architecture smoke tests: run with python -m experiments.test_architectures."""
import json

import torch
import torch.nn as nn

from model_calls import count_parameters
from submission.architectures import ARCHITECTURES
from submission.fashion_model import Net


FAMILIES = ('mlp', 'simple_cnn', 'resnet', 'mobilenetv2', 'ghostnet',
            'shufflenetv2', 'convnext', 'convmixer', 'vit')
ATTENTION_FAMILIES = ('simple_cnn', 'resnet', 'mobilenetv2', 'ghostnet',
                      'shufflenetv2', 'convnext', 'convmixer')

CONFIGS = [(f'{arch}/default', {'arch': arch}) for arch in FAMILIES]
CONFIGS += [(f'{arch}/{attention}', {'arch': arch, 'attention': attention})
            for arch in ATTENTION_FAMILIES for attention in ('se', 'eca', 'cbam')]
CONFIGS += [
    ('simple_cnn/deep-k5', {'arch': 'simple_cnn', 'channels': [16, 32, 64],
                            'convs_per_stage': 2, 'kernel_size': 5, 'dropout': 0.2}),
    ('resnet/uneven-k5', {'arch': 'resnet', 'widths': [16, 32, 64],
                        'blocks': [1, 3, 2], 'kernel_size': 5}),
    ('mobilenetv2/four-stages', {'arch': 'mobilenetv2', 'widths': [16, 24, 32, 48],
                               'blocks': [1, 2, 2, 1], 'strides': [1, 2, 2, 1],
                               'activation': 'hardswish'}),
    ('mobilenetv2/no-expansion', {'arch': 'mobilenetv2', 'expansion': 1,
                                'activation': 'relu', 'attention': 'none'}),
    ('ghostnet/odd-widths', {'arch': 'ghostnet', 'widths': [15, 25, 35],
                           'blocks': [1, 2, 1], 'strides': [1, 2, 1],
                           'stem_width': 15, 'kernel_size': 5}),
    ('shufflenetv2/matching-stem', {'arch': 'shufflenetv2', 'widths': [48, 96, 192],
                                  'blocks': [2, 3, 2], 'strides': [2, 2, 1],
                                  'stem_width': 48}),
    ('shufflenetv2/basic-first', {'arch': 'shufflenetv2', 'widths': [24, 48, 96],
                                'stem_width': 24}),
    ('convnext/patch2-no-scale', {'arch': 'convnext', 'widths': [32, 64, 128],
                                 'depths': [2, 2, 2], 'stem': 'patch2',
                                 'layer_scale': None}),
    ('convnext/zero-scale', {'arch': 'convnext', 'widths': [16, 32, 64],
                             'depths': [1, 1, 1], 'layer_scale': 0}),
    ('convmixer/patch1-k9', {'arch': 'convmixer', 'patch_size': 1, 'kernel_size': 9,
                            'activation': 'silu'}),
    ('vit/patch2', {'arch': 'vit', 'stem': 'patch', 'patch_size': 2}),
    ('vit/conv2', {'arch': 'vit', 'stem': 'conv', 'patch_size': 2}),
]


def check_output(output, batch_size):
    if output.shape != (batch_size, 10):
        raise AssertionError(f'output shape {tuple(output.shape)}, expected {(batch_size, 10)}')
    if not torch.isfinite(output).all().item():
        raise AssertionError('non-finite output')


def check_gradients(model):
    missing, nonfinite = [], []
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            missing.append(name)
        elif not torch.isfinite(parameter.grad).all().item():
            nonfinite.append(name)
    if missing or nonfinite:
        raise AssertionError(f'missing gradients: {missing}; non-finite gradients: {nonfinite}')


def check_simple_cnn(model):
    """Check compatibility with the original default CNN layout and checkpoint."""
    layers, in_ch = [], 1
    for out_ch in (16, 32, 64):
        layers += [nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                   nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        in_ch = out_ch
    original = nn.Module()
    original.features = nn.Sequential(*layers)
    original.pool = nn.AdaptiveAvgPool2d(1)
    original.dropout = nn.Dropout(0.0)
    original.fc = nn.Linear(in_ch, 10)
    if count_parameters(model) != 24_058:
        raise AssertionError(f'default SimpleCNN has {count_parameters(model)} parameters, expected 24058')
    actual_modules = [(name, type(module)) for name, module in model.body.named_modules() if name]
    original_modules = [(name, type(module)) for name, module in original.named_modules() if name]
    if actual_modules != original_modules:
        raise AssertionError('default SimpleCNN module structure changed')
    if list(model.body.state_dict()) != list(original.state_dict()):
        raise AssertionError('default SimpleCNN state_dict keys changed')
    model.body.load_state_dict(original.state_dict(), strict=True)


def check_cpu(model):
    model.train()
    model.zero_grad(set_to_none=True)
    output = model(torch.randn(4, 1, 28, 28, dtype=torch.float32))
    check_output(output, 4)
    output.sum().backward()
    check_gradients(model)
    model.eval()
    with torch.no_grad():
        check_output(model(torch.randn(1, 1, 28, 28, dtype=torch.float32)), 1)


def check_cuda(model):
    model.zero_grad(set_to_none=True)
    model.cuda()
    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        model.train()
        check_output(model(torch.randn(2, 1, 28, 28, device='cuda')), 2)
        model.eval()
        check_output(model(torch.randn(1, 1, 28, 28, device='cuda')), 1)


def main():
    torch.manual_seed(0)
    cuda = torch.cuda.is_available()
    failed = 0
    for name, config in CONFIGS:
        parameters = None
        model = None
        try:
            # Build from JSON as the search runner does, including list-valued sequences.
            config = json.loads(json.dumps(config, allow_nan=False))
            if config['arch'] not in ARCHITECTURES:
                raise AssertionError(f"unregistered architecture: {config['arch']}")
            model = Net(**config).float().cpu()
            parameters = count_parameters(model)
            if name == 'simple_cnn/default':
                check_simple_cnn(model)
            check_cpu(model)
            if cuda:
                check_cuda(model)
            print(f'{name}: {parameters:,} parameters OK', flush=True)
        except Exception as error:
            failed += 1
            count = 'unknown' if parameters is None else f'{parameters:,}'
            detail = ' '.join(str(error).splitlines())
            print(f'{name}: {count} parameters FAIL {type(error).__name__}: {detail}', flush=True)
        finally:
            del model
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
