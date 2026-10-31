import torch.nn as nn  # neural network modules

from submission.architectures import build

# The architecture that Net() builds with no arguments: this is the submitted model.
# Placeholder until the model is chosen (stages 2-5): the starter MLP shrunk to 120 hidden units,
# so that it stays under the 100,000-parameter limit (95,410 parameters).
DEFAULT_ARCH = 'mlp'
DEFAULT_KWARGS = {'hidden_size': 120}


class Net(nn.Module):
    """
    The submitted model. Do not change the class name; Net() must work with no arguments.

    Net() builds DEFAULT_ARCH with DEFAULT_KWARGS. During development, experiments build other
    candidates from submission/architectures.py with Net(arch='<name>', **kwargs), e.g. through the
    model_kwargs argument of train_fashion_model.
    """
    def __init__(self, arch=None, **kwargs):
        super().__init__()
        if arch is None:
            arch, kwargs = DEFAULT_ARCH, {**DEFAULT_KWARGS, **kwargs}
        self.arch = arch
        self.body = build(arch, **kwargs)

    def forward(self, x):
        return self.body(x)
