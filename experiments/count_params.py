"""
Parameter count of a model config, with the marker's own counting rule (model_calls.count_parameters:
all parameters + buffers, except BatchNorm running statistics). Limit: 100,000.

    .venv/Scripts/python -m experiments.count_params                       # Net() and every registered family
    .venv/Scripts/python -m experiments.count_params '{"arch": "simple_cnn", "channels": [32, 64, 128]}'

In a plan: `from experiments.count_params import n_params` and skip configs over the limit before running them.
"""
import json
import sys

from experiments.common import PARAM_LIMIT


def n_params(model_kwargs=None):
    from model_calls import count_parameters
    from submission.fashion_model import Net
    return count_parameters(Net(**(model_kwargs or {})))


def describe(model_kwargs):
    n = n_params(model_kwargs)
    flag = 'OK' if n <= PARAM_LIMIT else 'OVER LIMIT'
    return f'{n:>9,}  {flag:<10}  {json.dumps(model_kwargs) if model_kwargs else "Net()  (the submitted default)"}'


def main():
    if len(sys.argv) > 1:
        configs = [json.loads(arg) for arg in sys.argv[1:]]
    else:
        from submission.architectures import ARCHITECTURES
        configs = [None] + [{'arch': name} for name in sorted(ARCHITECTURES)]
    for config in configs:
        print(describe(config))


if __name__ == '__main__':
    main()
