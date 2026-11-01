"""
Stage 4 smoke test: every candidate for 3 epochs with stage 3's recipe and with the heaviest recipe the search can
propose (batch 64, TrivialAugment, random erasing 0.5, CutMix, EMA, dropout 0.3, SGD + cosine), 2 runs sharing the
GPU: checks the new training features on the GPU and gives the times per epoch behind
stage4_space.MINUTES_PER_EPOCH. Watch the commit charge while it runs.
"""
from experiments import stage4_space as space
from experiments.pipeline import Stage, make_run

PLAN = 'stage4_smoke'
EPOCHS = 3
HEAVY = dict(space.BASELINE, optimizer='sgd', lr=0.1, weight_decay=5e-4, batch_size=64, scheduler='cosine',
             label_smoothing=0.1, crop_padding=4, auto='trivial', erasing=0.5, mix='cutmix', ema=True, dropout=0.3)


def runs(ctx):
    out = []
    for cand in space.CANDIDATES:
        for label, recipe in (('base', space.BASELINE), ('heavy', HEAVY)):
            out.append(make_run(f'{cand}_{label}', space.to_model(cand, recipe), space.to_train(cand, recipe, EPOCHS),
                                split='holdout', seed=0, expected_minutes=5,
                                tags={'cand': cand, 'recipe': space.normalise(recipe), 'desc': space.describe(recipe)}))
    return out


def workers2_runs(ctx):
    # 2 DataLoader workers instead of 3 (1.6 GB less commit per run): is the heaviest augmentation still fed fast
    # enough for the two lighter models?
    return [make_run(f'{cand}_heavy_w2', space.to_model(cand, HEAVY),
                     dict(space.to_train(cand, HEAVY, EPOCHS), num_workers=2), split='holdout', seed=0,
                     expected_minutes=5, tags={'cand': cand, 'recipe': space.normalise(HEAVY), 'workers': 2})
            for cand in ('ghost', 'shuffle')]


def stages():
    return [Stage('smoke', runs=runs), Stage('workers2', runs=workers2_runs)]
