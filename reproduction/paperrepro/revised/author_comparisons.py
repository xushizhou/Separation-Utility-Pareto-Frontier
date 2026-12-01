"""Separate full-grid author-objective comparisons; never overwrite the original adaptations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
import torch

from . import config as C, evaluate as E, binary as B, acs as A
from .checkpoints import capture_models

SCHEMA = 'author-rr9t-v1'
METHODS = ['FairDRO (author-code port)', 'InfoFair SP (author-code port)',
           'InfoFair EO (author-code adaptation)']


def specs(module, dataset=None):
    result = [(METHODS[0], C.FAIRDRO_AUTHOR_RHO_GRID, module.train_author_fairdro, {}),
            (METHODS[1], C.INFOFAIR_AUTHOR_BETA_GRID, module.train_author_infofair, {'conditional': False}),
            (METHODS[2], C.INFOFAIR_AUTHOR_BETA_GRID, module.train_author_infofair, {'conditional': True})]
    if dataset is not None and not dataset.startswith('ACS'):
        result.append(('FairDummy (author-code port)', C.FAIRDUMMY_AUTHOR_MU_GRID,
                       module.train_author_fairdummy, {}))
    return result


def collect(root, dataset):
    paths = sorted((Path(root) / dataset / 'runs' / SCHEMA).glob('fold*/*.csv'))
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True) if paths else pd.DataFrame()


def run(dataset, root, fold, *, smoke=False, n_perm=30, celeba_cache=None):
    from . import author_baselines as AB
    is_acs = dataset.startswith('ACS')
    if is_acs:
        from .. import _orig_acs as M
        *lists, meta = A.load_acs(dataset, large_definition='paper')
        if smoke:
            lists = A._smoke_subsample(lists)
        K, G = int(meta['n_classes']), int(meta['n_groups'])
        M.N_CLASSES, M.N_GROUPS = K, G
        X, y, z = (np.asarray(lists[j][fold]) for j in range(3))
        y, z = y.ravel(), z.ravel()
        tr, va = next(StratifiedShuffleSplit(n_splits=1, test_size=.2, random_state=C.SEED).split(X, y))
        ctx = E.FoldCtx(dataset, fold, K, G, X[tr], y[tr], z[tr],
                        np.asarray(lists[3][fold]), np.asarray(lists[4][fold]).ravel(), np.asarray(lists[5][fold]).ravel(),
                        X[va], y[va], z[va], n_perm=n_perm, probe=False)
        append = M._append_sensitive
        batch_size = 2048
    else:
        from .. import _orig_binary as M
        from .methods_added import _append_binary
        lists = B.load_lists(dataset, smoke=smoke, celeba_cache=celeba_cache)
        ctx = B.make_ctx(dataset, lists, fold, C.ALL_CORRECTIONS, C.ALL_ADDITIONS,
                         n_perm=n_perm, probe_max_n=20000, probe=False)
        append, batch_size = _append_binary, 256
    out = Path(root) / ('smoke' if smoke else '') / dataset
    cache = out / 'runs' / SCHEMA / f'fold{fold}'
    cache.mkdir(parents=True, exist_ok=True)
    ctx.extra['predictions_dir'] = cache / 'predictions'
    epochs = 2 if smoke else 60
    source = Path(AB.__file__)
    identity_base = {'dataset': dataset, 'fold': fold, 'K': ctx.K, 'G': ctx.G,
                     'epochs': epochs, 'batch_size': batch_size, 'lr': .001,
                     'code_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                     'cache_schema': SCHEMA, 'dataset_definition': 'paper' if is_acs else 'original',
                     'n_perm': n_perm, 'smoke': smoke}
    (cache / 'run_info.json').write_text(json.dumps(identity_base, indent=2)+'\n')
    for mi, (method, grid, trainer, kwargs) in enumerate(specs(AB, dataset)):
        grid = list(grid)
        if smoke:
            grid = [grid[0], grid[len(grid)//2], grid[-1]]
        for gi, lam in enumerate(grid):
            stem = f'author__{B._slug(method)}__{B._lamtag(lam)}'
            csv = cache / (stem+'.csv')
            checkpoint = cache / 'checkpoints' / stem
            if csv.exists() and (checkpoint/'manifest.json').exists():
                previous = json.loads((checkpoint/'manifest.json').read_text())
                if previous.get('code_sha256') != identity_base['code_sha256']:
                    raise ValueError(f'Source changed for {csv}; use a new output root')
                continue
            seed = C.SEED if not is_acs else C.SEED + 1000*fold + 300 + 100*mi + gi
            identity = {**identity_base, 'method': method, 'lambda': float(lam), 'seed': seed, 'block': 'author'}
            t0 = time.perf_counter()
            with capture_models(checkpoint, identity, AB):
                # Resolve the wrapped function after capture_models installs its wrapper.
                fn = getattr(AB, trainer.__name__)
                model = fn(M, ctx.Xtr, ctx.Ytr, ctx.Ztr, lam=float(lam), K=ctx.K, G=ctx.G,
                           append=append, epochs=epochs, lr=.001, batch_size=batch_size, seed=seed, **kwargs)
                if isinstance(model, tuple):
                    model, info = model
                else:
                    info = getattr(model, 'author_info', {})
                runtime = time.perf_counter()-t0
                te = model.predict_proba(ctx.Xte, ctx.Zte)
                va = model.predict_proba(ctx.Xva, ctx.Zva)
                if is_acs:
                    rows = E.acs_rows(M, ctx, method, float(lam), float(lam), te, va,
                                      runtime=runtime, block='author', note='author objective/update with controlled settings')
                else:
                    rows = E.binary_score_rows(M, ctx, method, float(lam), te[:,1], va[:,1],
                        lam_det=float(lam), lam_train=float(lam), runtime=runtime, block='author',
                        note='author objective/update with controlled settings')
                for row in rows:
                    row['checkpoint_manifest'] = str(checkpoint/'manifest.json')
                    row.update({'training_'+k: v for k,v in info.items() if np.isscalar(v) or isinstance(v,str)})
                d = pd.DataFrame(rows)
                required = ['acc','auroc','eo_gap','mi_yhat_y','cmi_yhat_z_given_y']
                if not np.isfinite(d[required].to_numpy(float)).all():
                    raise ValueError(f'Nonfinite primary metrics: {dataset} {method} {lam}')
            B._atomic_csv(d, csv, index=False)
            print(f'[{dataset} f{fold}] {method} lambda={lam:g}: ok ({time.perf_counter()-t0:.1f}s)', flush=True)
    d = collect(Path(root)/('smoke' if smoke else ''), dataset)
    B._atomic_csv(d, out/'results.csv', index=False)
    print(f'{dataset} fold{fold}: complete; cached rows {len(d)}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True)
    p.add_argument('--fold', type=int, required=True)
    p.add_argument('--root', default='results/rr9t_author_comparison')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--n-perm', type=int, default=30)
    p.add_argument('--celeba-cache', default='data/celeba_raw/celeba_original_resnet18.npz')
    a=p.parse_args(); torch.set_num_threads(a.threads)
    run(a.dataset,a.root,a.fold,smoke=a.smoke,n_perm=a.n_perm,celeba_cache=a.celeba_cache)


if __name__ == '__main__':
    main()
