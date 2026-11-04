"""
Run ONE experiment: train with submission.fashion_training.train_fashion_model on a saved split.

    .venv/Scripts/python -m experiments.run_one --run-dir logs/runs/<plan>/<run_id>

The run directory must contain config.json (written by the orchestrator, or by hand):
    {"run_id": "...", "plan": "...", "name": "...",
     "model": {"arch": "simple_cnn", ...},          -> Net(**model)
     "train": {"n_epochs": 30, "batch_size": 128, ...},  -> keyword arguments of train_fashion_model
     "split": "holdout" | "cv" | "full", "fold": null | 0..4, "seed": 0,
     "use_gpu": true, "save_weights": true, "max_params": 100000, "tags": {...}}

It writes into the run directory:
    status.json       state (running / completed / failed / interrupted), pid, heartbeat, error
    metrics.csv       one row per epoch (loss, accuracy, learning rate, time)
    weights.pth       final state_dict (if save_weights)
    val_predictions.npy  predictions of the final weights on the validation images
    summary.json      written last, only when the run completed: it is the completion marker

Exit code: 0 completed, 1 failed, 3 over the parameter budget (not retried), 130 interrupted.
"""
import argparse
import csv
import os
import sys
import time
import traceback

import numpy as np
import torch

from experiments.common import (PARAM_LIMIT, config_hash, git_commit, now_iso, process_create_time,
                                read_json, update_status, write_json)
from experiments.fingerprint import compute_fingerprint, run_fingerprint

EXIT_FAILED, EXIT_OVER_BUDGET, EXIT_INTERRUPTED = 1, 3, 130


class OverBudget(Exception):
    pass


def count_parameters(model):
    # the marker's own count (all parameters + non-BatchNorm buffers), imported so it cannot drift
    from model_calls import count_parameters as marker_count
    return marker_count(model)


def run(run_dir):
    fingerprint = run_fingerprint()
    from submission import engine
    from submission.fashion_model import Net
    from submission.fashion_training import get_transforms, load_training_data, materialise, train_fashion_model
    from experiments.splits import get_indices

    config = read_json(os.path.join(run_dir, 'config.json'))
    if config is None:
        raise FileNotFoundError(f'No readable config.json in {run_dir}')
    status_path = os.path.join(run_dir, 'status.json')
    previous = read_json(status_path, {}) or {}
    update_status(status_path, state='running', pid=os.getpid(), pid_create_time=process_create_time(os.getpid()),
                  started_at=previous.get('started_at') or now_iso(), last_heartbeat=now_iso(),
                  epoch=0, n_epochs=config['train'].get('n_epochs'), fingerprint=fingerprint)
    # The orchestrator's attempt_id is preserved by every merge, including the final exit marker.

    # 1. parameter budget, before spending any time on data
    model_kwargs = config.get('model', {})
    n_params = count_parameters(Net(**model_kwargs))
    max_params = config.get('max_params', PARAM_LIMIT)
    if max_params is not None and n_params > max_params:
        raise OverBudget(f'{n_params} parameters > limit {max_params}')

    # 2. data and split
    dataset = load_training_data()
    labels = dataset.targets.numpy()
    train_idx, val_idx = get_indices(config['split'], config.get('fold'), labels=labels)

    # 3. train, logging every epoch
    metrics_path = os.path.join(run_dir, 'metrics.csv')
    if os.path.exists(metrics_path):
        raise RuntimeError('Existing metrics.csv must be archived by the orchestrator before rerunning')

    def on_epoch(row):
        new_file = not os.path.exists(metrics_path)
        with open(metrics_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        try:
            update_status(status_path, last_heartbeat=now_iso(), epoch=row['epoch'])
        except (TimeoutError, OSError) as e:   # a busy status file must not end a long run; next epoch writes again
            print(f'status not updated at epoch {row["epoch"]}: {e}', file=sys.stderr)

    use_gpu = config.get('use_gpu', True)
    start = time.time()
    state_dict, history = train_fashion_model(
        dataset, USE_GPU=use_gpu, seed=config.get('seed'), model_kwargs=model_kwargs,
        return_state_dict_only=False, train_indices=train_idx, val_indices=val_idx,
        epoch_callback=on_epoch, **config['train'])
    train_time = time.time() - start

    # 4. save the weights and re-check them: the saved state_dict must reproduce the last epoch's accuracy
    if config.get('save_weights', True):
        torch.save(state_dict, os.path.join(run_dir, 'weights.pth'))
    final = {}
    if len(val_idx):
        device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
        model = Net(**model_kwargs)
        model.load_state_dict(state_dict)
        val_data = materialise(engine.SubsetWithTransform(dataset, val_idx, get_transforms('eval')))
        loader = torch.utils.data.DataLoader(val_data, batch_size=1000)
        loss, acc, preds, targets = engine.evaluate(model, loader, torch.nn.CrossEntropyLoss(), device,
                                                    amp=config['train'].get('amp', False),
                                                    return_predictions=True)
        np.save(os.path.join(run_dir, 'val_predictions.npy'), preds.astype(np.int8))
        per_class = [float((preds[targets == c] == c).mean()) for c in range(10)]
        final = {'reloaded_val_acc': acc, 'reloaded_val_loss': loss, 'val_acc_per_class': per_class}

    val_acc = history['val_acc']
    best_epoch = int(np.nanargmax(val_acc)) + 1 if len(val_idx) else None
    summary = {
        'run_id': config['run_id'], 'plan': config.get('plan'), 'name': config.get('name'),
        'split': config['split'], 'fold': config.get('fold'), 'seed': config.get('seed'),
        'params': n_params,
        'final_val_acc': val_acc[-1] if len(val_idx) else None,
        'final_val_loss': history['val_loss'][-1] if len(val_idx) else None,
        # with EMA, val_acc is the averaged weights' accuracy and val_acc_raw the trained weights'
        'final_val_acc_raw': history['val_acc_raw'][-1] if len(val_idx) else None,
        'best_val_acc': max(val_acc) if len(val_idx) else None,
        'best_epoch': best_epoch,
        'final_train_loss': history['train_loss'][-1],
        'final_train_acc': history['train_acc'][-1],
        'n_epochs': len(history['epoch']),
        'train_time_s': round(train_time, 1),
        'time_per_epoch_s': round(float(np.mean(history['epoch_time'])), 2),
        'device': torch.cuda.get_device_name(0) if use_gpu and torch.cuda.is_available() else 'cpu',
        'torch': torch.__version__,
        'git_commit': git_commit(),
        'config_hash': config_hash({k: config.get(k) for k in ('model', 'train', 'split', 'fold', 'seed')}),
        'finished_at': now_iso(),
        'fingerprint': fingerprint,
        'model': model_kwargs, 'train': config['train'], 'tags': config.get('tags', {}),
        **final,
    }
    if compute_fingerprint()['digest'] != fingerprint['digest']:
        raise RuntimeError('Run fingerprint changed during training (code, data or dependencies); '
                           'no summary written. Archive the partial artefacts and rerun.')
    write_json(os.path.join(run_dir, 'summary.json'), summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run-dir', required=True)
    args = parser.parse_args()
    run_dir = os.path.abspath(args.run_dir)
    status_path = os.path.join(run_dir, 'status.json')
    summary_path = os.path.join(run_dir, 'summary.json')
    exit_code, error = EXIT_FAILED, None
    try:
        if os.path.exists(summary_path):
            raise RuntimeError('Existing summary.json must be validated/archived by the orchestrator before rerunning')
        summary = run(run_dir)
        print(f"COMPLETED {summary['run_id']}: final val acc {summary['final_val_acc']}, "
              f"{summary['params']} params, {summary['train_time_s']} s")
        exit_code = 0
    except OverBudget as e:
        exit_code, error = EXIT_OVER_BUDGET, f'over_param_budget: {e}'
    except KeyboardInterrupt:
        exit_code, error = EXIT_INTERRUPTED, 'interrupted'
    except BaseException:
        error = traceback.format_exc()
    finally:
        # exit marker, whatever happened (a hard kill skips this; the orchestrator then sees a dead pid)
        state = {0: 'completed', EXIT_INTERRUPTED: 'interrupted'}.get(exit_code, 'failed')
        update_status(status_path, state=state, ended_at=now_iso(), exit_code=exit_code, error=error)
        if error:
            print(f'{state.upper()}: {error}', file=sys.stderr)
    sys.exit(exit_code)


if __name__ == '__main__':
    main()
