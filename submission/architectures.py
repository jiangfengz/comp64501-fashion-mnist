"""
The model families compared during development. Each one is registered under a short name, so that
an experiment config can pick it with Net(arch='<name>', **kwargs) (see fashion_model.py).

All models take a batch of normalised 1x28x28 images and return (N, 10) logits.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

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


def make_act(name):
    acts = {'relu': nn.ReLU, 'relu6': nn.ReLU6, 'hardswish': nn.Hardswish,
            'silu': nn.SiLU, 'gelu': nn.GELU}
    if name not in acts:
        raise ValueError(f"Unknown activation '{name}', valid names: {sorted(acts)}")
    return acts[name]() if name == 'gelu' else acts[name](inplace=True)


def make_attention(kind, channels, reduction=8):
    if kind is None or kind == 'none':
        return nn.Identity()
    if kind == 'se':
        return SqueezeExcite(channels, reduction)
    if kind == 'eca':
        return ECA(channels)
    if kind == 'cbam':
        return CBAM(channels, reduction)
    raise ValueError(f"Unknown attention '{kind}', valid kinds: None, 'none', 'se', 'eca', 'cbam'")


class SqueezeExcite(nn.Module):
    """Channel attention from global average pooling."""
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=True),
            nn.Sigmoid())

    def forward(self, x):
        return x * self.gate(x)


class ECA(nn.Module):
    """Local channel attention without a channel bottleneck."""
    def __init__(self, channels):
        super().__init__()
        k = int(abs((math.log2(channels) + 1) / 2))
        k = max(k + 1 if k % 2 == 0 else k, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        gate = self.pool(x).flatten(2).transpose(1, 2)
        gate = self.conv(gate).sigmoid().transpose(1, 2).unsqueeze(-1)
        return x * gate


class CBAM(nn.Module):
    """Channel attention followed by spatial attention."""
    def __init__(self, channels, reduction=8, spatial_kernel=7):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=True))
        self.spatial = nn.Conv2d(2, 1, spatial_kernel,
                                 padding=spatial_kernel // 2, bias=False)

    def forward(self, x):
        gate = (self.mlp(self.avgpool(x)) + self.mlp(self.maxpool(x))).sigmoid()
        x = x * gate
        spatial = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        return x * self.spatial(spatial).sigmoid()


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
    """Plain CNN: stages of convs_per_stage x (Conv-BN-ReLU), each followed by MaxPool, then global average
    pooling and one linear layer. channels=(16, 32, 64) gives 24,058 parameters."""
    def __init__(self, channels=(16, 32, 64), num_classes=10, dropout=0.0,
                 convs_per_stage=1, kernel_size=3, attention=None):
        super().__init__()
        channels = tuple(channels)
        layers, in_ch = [], 1
        for out_ch in channels:
            for _ in range(convs_per_stage):
                layers += [nn.Conv2d(in_ch, out_ch, kernel_size,
                                     padding=kernel_size // 2, bias=False),
                           nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)]
                in_ch = out_ch
            if attention is not None and attention != 'none':
                layers.append(make_attention(attention, out_ch))
            layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_ch, num_classes)

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        return self.fc(self.dropout(x))


class BasicBlock(nn.Module):
    """Two convolutions with a residual shortcut."""
    def __init__(self, in_ch, out_ch, stride, kernel_size, attention):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride,
                               padding=kernel_size // 2, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size,
                               padding=kernel_size // 2, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.attention = make_attention(attention, out_ch)
        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch))

    def forward(self, x):
        branch = self.relu(self.bn1(self.conv1(x)))
        branch = self.attention(self.bn2(self.conv2(branch)))
        return self.relu(branch + self.shortcut(x))


@register('resnet')
class ResNet(nn.Module):
    """Small residual network with optional block attention."""
    def __init__(self, widths=(16, 32, 64), blocks=(2, 2, 2), kernel_size=3,
                 attention=None, num_classes=10, dropout=0.0):
        super().__init__()
        widths, blocks = tuple(widths), tuple(blocks)
        if not widths or len(widths) != len(blocks):
            raise ValueError('widths and blocks must have the same nonzero length')
        self.stem = nn.Sequential(
            nn.Conv2d(1, widths[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        stages, in_ch = [], widths[0]
        for i, (out_ch, count) in enumerate(zip(widths, blocks)):
            stage = []
            for j in range(count):
                stride = 2 if i > 0 and j == 0 else 1
                stage.append(BasicBlock(in_ch, out_ch, stride, kernel_size, attention))
                in_ch = out_ch
            stages.append(nn.Sequential(*stage))
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_ch, num_classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, BasicBlock):
                # Zero the residual branch so identity shortcuts start as identity mappings.
                nn.init.zeros_(module.bn2.weight)

    def forward(self, x):
        x = self.pool(self.stages(self.stem(x))).flatten(1)
        return self.fc(self.dropout(x))


class InvertedResidual(nn.Module):
    """Expanded depthwise convolution with a linear bottleneck."""
    def __init__(self, in_ch, out_ch, stride, expansion, kernel_size, activation, attention):
        super().__init__()
        hidden = int(round(in_ch * expansion))
        layers = []
        if expansion != 1:
            layers += [nn.Conv2d(in_ch, hidden, 1, bias=False),
                       nn.BatchNorm2d(hidden), make_act(activation)]
        layers += [nn.Conv2d(hidden, hidden, kernel_size, stride=stride,
                             padding=kernel_size // 2, groups=hidden, bias=False),
                   nn.BatchNorm2d(hidden), make_act(activation),
                   make_attention(attention, hidden),
                   nn.Conv2d(hidden, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch)]
        self.branch = nn.Sequential(*layers)
        self.use_residual = stride == 1 and in_ch == out_ch

    def forward(self, x):
        branch = self.branch(x)
        return x + branch if self.use_residual else branch


@register('mobilenetv2')
class MobileNetV2(nn.Module):
    """MobileNetV2 with a full-resolution stem for small images."""
    def __init__(self, widths=(16, 32, 64), blocks=(1, 2, 2), strides=(1, 2, 2),
                 expansion=4, kernel_size=3, stem_width=16, activation='relu6',
                 attention=None, num_classes=10, dropout=0.0):
        super().__init__()
        widths, blocks, strides = tuple(widths), tuple(blocks), tuple(strides)
        if not widths or not (len(widths) == len(blocks) == len(strides)):
            raise ValueError('widths, blocks and strides must have the same nonzero length')
        self.stem = nn.Sequential(
            nn.Conv2d(1, stem_width, 3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width), make_act(activation))
        stages, in_ch = [], stem_width
        for out_ch, count, stride in zip(widths, blocks, strides):
            stage = []
            for j in range(count):
                stage.append(InvertedResidual(in_ch, out_ch, stride if j == 0 else 1,
                                              expansion, kernel_size, activation, attention))
                in_ch = out_ch
            stages.append(nn.Sequential(*stage))
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_ch, num_classes)

    def forward(self, x):
        x = self.pool(self.stages(self.stem(x))).flatten(1)
        return self.fc(self.dropout(x))


class GhostModule(nn.Module):
    """Generate extra feature maps with cheap depthwise convolutions."""
    def __init__(self, in_ch, out_ch, ratio=2, dw_size=3, act=True):
        super().__init__()
        init = math.ceil(out_ch / ratio)
        primary = [nn.Conv2d(in_ch, init, 1, bias=False), nn.BatchNorm2d(init)]
        cheap = [nn.Conv2d(init, init * (ratio - 1), dw_size,
                           padding=dw_size // 2, groups=init, bias=False),
                 nn.BatchNorm2d(init * (ratio - 1))]
        if act:
            primary.append(nn.ReLU(inplace=True))
            cheap.append(nn.ReLU(inplace=True))
        self.primary = nn.Sequential(*primary)
        self.cheap = nn.Sequential(*cheap)
        self.out_ch = out_ch

    def forward(self, x):
        primary = self.primary(x)
        return torch.cat([primary, self.cheap(primary)], 1)[:, :self.out_ch]


class GhostBottleneck(nn.Module):
    """Ghost expansion and projection with an optional spatial reduction."""
    def __init__(self, in_ch, out_ch, stride, expansion, kernel_size, attention):
        super().__init__()
        mid = int(round(in_ch * expansion))
        self.ghost1 = GhostModule(in_ch, mid, act=True)
        self.depthwise = nn.Identity()
        if stride > 1:
            self.depthwise = nn.Sequential(
                nn.Conv2d(mid, mid, kernel_size, stride=stride,
                          padding=kernel_size // 2, groups=mid, bias=False),
                nn.BatchNorm2d(mid))
        self.attention = make_attention(attention, mid)
        self.ghost2 = GhostModule(mid, out_ch, act=False)
        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, in_ch, kernel_size, stride=stride,
                          padding=kernel_size // 2, groups=in_ch, bias=False),
                nn.BatchNorm2d(in_ch),
                nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch))

    def forward(self, x):
        branch = self.attention(self.depthwise(self.ghost1(x)))
        return self.ghost2(branch) + self.shortcut(x)


@register('ghostnet')
class GhostNet(nn.Module):
    """Ghost bottlenecks with configurable stage widths."""
    def __init__(self, widths=(24, 48, 96), blocks=(2, 2, 2), strides=(1, 2, 2),
                 expansion=3, kernel_size=3, stem_width=16, attention=None,
                 num_classes=10, dropout=0.0):
        super().__init__()
        widths, blocks, strides = tuple(widths), tuple(blocks), tuple(strides)
        if not widths or not (len(widths) == len(blocks) == len(strides)):
            raise ValueError('widths, blocks and strides must have the same nonzero length')
        self.stem = nn.Sequential(
            nn.Conv2d(1, stem_width, 3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width), nn.ReLU(inplace=True))
        stages, in_ch = [], stem_width
        for out_ch, count, stride in zip(widths, blocks, strides):
            stage = []
            for j in range(count):
                stage.append(GhostBottleneck(in_ch, out_ch, stride if j == 0 else 1,
                                             expansion, kernel_size, attention))
                in_ch = out_ch
            stages.append(nn.Sequential(*stage))
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_ch, num_classes)

    def forward(self, x):
        x = self.pool(self.stages(self.stem(x))).flatten(1)
        return self.fc(self.dropout(x))


def channel_shuffle(x, groups=2):
    batch, channels, height, width = x.shape
    if groups < 1 or channels % groups:
        raise ValueError('channels must be divisible by a positive number of groups')
    x = x.reshape(batch, groups, channels // groups, height, width)
    return x.transpose(1, 2).contiguous().reshape(batch, channels, height, width)


class ShuffleUnit(nn.Module):
    """Split or project branches, then mix their channels."""
    def __init__(self, in_ch, out_ch, stride, kernel_size, attention):
        super().__init__()
        if out_ch % 2:
            raise ValueError('ShuffleUnit output width must be even')
        b = out_ch // 2
        self.basic = stride == 1 and in_ch == out_ch
        self.branch1 = nn.Identity()
        if not self.basic:
            self.branch1 = nn.Sequential(
                nn.Conv2d(in_ch, in_ch, kernel_size, stride=stride,
                          padding=kernel_size // 2, groups=in_ch, bias=False),
                nn.BatchNorm2d(in_ch),
                nn.Conv2d(in_ch, b, 1, bias=False),
                nn.BatchNorm2d(b), nn.ReLU(inplace=True))
        self.branch2 = nn.Sequential(
            nn.Conv2d(b if self.basic else in_ch, b, 1, bias=False),
            nn.BatchNorm2d(b), nn.ReLU(inplace=True),
            nn.Conv2d(b, b, kernel_size, stride=stride,
                      padding=kernel_size // 2, groups=b, bias=False),
            nn.BatchNorm2d(b),
            nn.Conv2d(b, b, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
            make_attention(attention, b))

    def forward(self, x):
        if self.basic:
            x1, x2 = x.chunk(2, dim=1)
        else:
            x1, x2 = self.branch1(x), x
        return channel_shuffle(torch.cat([x1, self.branch2(x2)], 1))


@register('shufflenetv2')
class ShuffleNetV2(nn.Module):
    """ShuffleNetV2 stages with a full-resolution stem."""
    def __init__(self, widths=(48, 96, 192), blocks=(2, 3, 2), strides=(1, 2, 2),
                 kernel_size=3, stem_width=16, attention=None, num_classes=10, dropout=0.0):
        super().__init__()
        widths, blocks, strides = tuple(widths), tuple(blocks), tuple(strides)
        if not widths or not (len(widths) == len(blocks) == len(strides)):
            raise ValueError('widths, blocks and strides must have the same nonzero length')
        if any(width % 2 for width in widths):
            raise ValueError('ShuffleNetV2 widths must all be even')
        self.stem = nn.Sequential(
            nn.Conv2d(1, stem_width, 3, padding=1, bias=False),
            nn.BatchNorm2d(stem_width), nn.ReLU(inplace=True))
        stages, in_ch = [], stem_width
        for out_ch, count, stride in zip(widths, blocks, strides):
            stage = [ShuffleUnit(in_ch, out_ch, stride, kernel_size, attention)]
            stage += [ShuffleUnit(out_ch, out_ch, 1, kernel_size, attention)
                      for _ in range(count - 1)]
            stages.append(nn.Sequential(*stage))
            in_ch = out_ch
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_ch, num_classes)

    def forward(self, x):
        x = self.pool(self.stages(self.stem(x))).flatten(1)
        return self.fc(self.dropout(x))


class LayerNorm2d(nn.Module):
    """Layer normalisation over the channels of an NCHW tensor."""
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, (self.weight.numel(),), self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class ConvNeXtBlock(nn.Module):
    """Depthwise convolution and a channel MLP in a residual block."""
    def __init__(self, dim, kernel_size, mlp_ratio, layer_scale, attention):
        super().__init__()
        hidden = int(round(mlp_ratio * dim))
        self.depthwise = nn.Conv2d(dim, dim, kernel_size,
                                   padding=kernel_size // 2, groups=dim, bias=True)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.gamma = nn.Parameter(torch.full((dim,), float(layer_scale))) if layer_scale else None
        self.attention = make_attention(attention, dim)

    def forward(self, x):
        branch = self.depthwise(x).permute(0, 2, 3, 1)
        branch = self.fc2(self.act(self.fc1(self.norm(branch))))
        if self.gamma is not None:
            branch = branch * self.gamma
        branch = self.attention(branch.permute(0, 3, 1, 2))
        return x + branch


@register('convnext')
class ConvNeXt(nn.Module):
    """ConvNeXt stages adapted to small grayscale images."""
    def __init__(self, widths=(32, 64, 128), depths=(2, 2, 2), kernel_size=7,
                 mlp_ratio=4, stem='conv', layer_scale=1e-6, attention=None,
                 num_classes=10, dropout=0.0):
        super().__init__()
        widths, depths = tuple(widths), tuple(depths)
        if not widths or len(widths) != len(depths):
            raise ValueError('widths and depths must have the same nonzero length')
        if stem == 'conv':
            stem_conv = nn.Conv2d(1, widths[0], 3, padding=1)
        elif stem == 'patch2':
            stem_conv = nn.Conv2d(1, widths[0], 2, stride=2)
        else:
            raise ValueError("ConvNeXt stem must be 'conv' or 'patch2'")
        self.stem = nn.Sequential(stem_conv, LayerNorm2d(widths[0]))
        stages = []
        for i, (dim, depth) in enumerate(zip(widths, depths)):
            if i:
                stages.append(nn.Sequential(LayerNorm2d(widths[i - 1]),
                                            nn.Conv2d(widths[i - 1], dim, 2, stride=2)))
            stages.append(nn.Sequential(*[
                ConvNeXtBlock(dim, kernel_size, mlp_ratio, layer_scale, attention)
                for _ in range(depth)]))
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.norm = nn.LayerNorm(widths[-1], eps=1e-6)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(widths[-1], num_classes)
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.pool(self.stages(self.stem(x))).flatten(1)
        return self.fc(self.dropout(self.norm(x)))


class ConvMixerLayer(nn.Module):
    """Residual spatial mixing followed by channel mixing."""
    def __init__(self, width, kernel_size, activation, attention):
        super().__init__()
        self.depthwise = nn.Sequential(
            nn.Conv2d(width, width, kernel_size, padding=kernel_size // 2, groups=width),
            make_act(activation), nn.BatchNorm2d(width))
        self.pointwise = nn.Sequential(
            nn.Conv2d(width, width, 1), make_act(activation), nn.BatchNorm2d(width),
            make_attention(attention, width))

    def forward(self, x):
        return self.pointwise(x + self.depthwise(x))


@register('convmixer')
class ConvMixer(nn.Module):
    """Patch embedding followed by spatial and channel mixing."""
    def __init__(self, width=64, depth=8, kernel_size=7, patch_size=2,
                 activation='gelu', attention=None, num_classes=10, dropout=0.0):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError('ConvMixer kernel_size must be odd')
        self.stem = nn.Sequential(
            nn.Conv2d(1, width, patch_size, stride=patch_size),
            make_act(activation), nn.BatchNorm2d(width))
        self.layers = nn.Sequential(*[
            ConvMixerLayer(width, kernel_size, activation, attention) for _ in range(depth)])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(width, num_classes)

    def forward(self, x):
        x = self.pool(self.layers(self.stem(x))).flatten(1)
        return self.fc(self.dropout(x))


class SelfAttention(nn.Module):
    """Multi-head attention using PyTorch's scaled dot product attention."""
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.heads, dim // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(batch, tokens, dim))


class TransformerBlock(nn.Module):
    """Pre-norm attention and MLP residuals."""
    def __init__(self, dim, heads, mlp_ratio):
        super().__init__()
        hidden = int(round(mlp_ratio * dim))
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SelfAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


@register('vit')
class ViT(nn.Module):
    """Vision transformer with mean pooling and an optional convolutional stem."""
    def __init__(self, dim=64, depth=6, heads=4, mlp_ratio=2, stem='conv',
                 patch_size=4, num_classes=10, dropout=0.0):
        super().__init__()
        if heads < 1 or dim % heads:
            raise ValueError('ViT dim must be divisible by a positive number of heads')
        if stem == 'patch':
            if patch_size < 1 or 28 % patch_size:
                raise ValueError('ViT patch_size must divide 28')
            self.stem = nn.Conv2d(1, dim, patch_size, stride=patch_size)
        elif stem == 'conv':
            if patch_size == 2:
                self.stem = nn.Sequential(
                    nn.Conv2d(1, dim, 3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(dim), nn.GELU())
            elif patch_size == 4:
                self.stem = nn.Sequential(
                    nn.Conv2d(1, dim // 2, 3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(dim // 2), nn.GELU(),
                    nn.Conv2d(dim // 2, dim, 3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(dim), nn.GELU())
            else:
                raise ValueError('ViT convolutional stem patch_size must be 2 or 4')
        else:
            raise ValueError("ViT stem must be 'conv' or 'patch'")
        tokens = (28 // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.empty(1, tokens, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.Sequential(*[
            TransformerBlock(dim, heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(dim, num_classes)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.stem(x).flatten(2).transpose(1, 2) + self.pos_embed
        x = self.norm(self.blocks(x)).mean(1)
        return self.fc(self.dropout(x))
