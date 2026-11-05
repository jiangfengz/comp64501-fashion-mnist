import torch
import torch.nn as nn  # neural network modules

from submission.architectures import build

# The architecture that Net() builds with no arguments: this is the submitted model.
# Final model chosen in stage 5 (5-fold CV 95.30 +/- 0.14 %, 98,450 parameters).
DEFAULT_ARCH = 'mobilenetv2'
DEFAULT_KWARGS = {'widths': [20, 28, 42], 'blocks': [2, 3, 2], 'strides': [1, 2, 2], 'expansion': 6,
                  'kernel_size': 5, 'stem_width': 16, 'activation': 'relu6', 'dropout': 0.121}

# In eval mode, average each image's logits with its horizontal flip: no extra parameters or retraining.
# Decided before looking at the official test set; stage 5 CV gain for this configuration: +0.24 +/- 0.06 points.
FLIP_AVERAGE = True


class Net(nn.Module):
    """
    The submitted model. Do not change the class name; Net() must work with no arguments.

    Net() builds DEFAULT_ARCH with DEFAULT_KWARGS. During development, experiments build other
    candidates from submission/architectures.py with Net(arch='<name>', **kwargs), e.g. through the
    model_kwargs argument of train_fashion_model. In eval mode, forward averages the logits of the
    image and its horizontal flip when FLIP_AVERAGE is True; training always uses the plain body.
    """
    def __init__(self, arch=None, **kwargs):
        super().__init__()
        if arch is None:
            arch, kwargs = DEFAULT_ARCH, {**DEFAULT_KWARGS, **kwargs}
        self.arch = arch
        self.body = build(arch, **kwargs)

    def forward(self, x):
        if FLIP_AVERAGE and not self.training:
            return (self.body(x) + self.body(torch.flip(x, dims=[-1]))) / 2
        return self.body(x)
