"""
The model families compared during development. Each one is registered under a short name, so that
an experiment config can pick it with Net(arch='<name>', **kwargs) (see fashion_model.py).

All models take a batch of normalised 1x28x28 images and return (N, 10) logits.
"""
import torch.nn as nn

ARCHITECTURES = {}


def register(name):
    def add(cls):
        ARCHITECTURES[name] = cls
        return cls
    return add


def build(arch, **kwargs):
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture '{arch}', known: {sorted(ARCHITECTURES)}")
    return ARCHITECTURES[arch](**kwargs)


@register('mlp')
class MLP(nn.Module):
    """The starter model: one hidden layer. hidden_size=128 gives 101,770 parameters (over the
    100,000 limit); 120 gives 95,410."""
    def __init__(self, input_size=28 * 28, hidden_size=120, num_classes=10):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        nn.init.kaiming_normal_(self.fc1.weight)  # He initialisation, suits ReLU

    def forward(self, x):
        x = x.flatten(1)
        return self.fc2(self.fc1(x).relu())


@register('simple_cnn')
class SimpleCNN(nn.Module):
    """Plain CNN: blocks of Conv3x3-BN-ReLU-MaxPool, then global average pooling and one linear layer.
    channels=(16, 32, 64) gives 24,058 parameters."""
    def __init__(self, channels=(16, 32, 64), num_classes=10, dropout=0.0):
        super().__init__()
        layers, in_ch = [], 1
        for out_ch in channels:
            layers += [nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),  # BN makes the conv bias redundant
                       nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            in_ch = out_ch
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_ch, num_classes)

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        return self.fc(self.dropout(x))
