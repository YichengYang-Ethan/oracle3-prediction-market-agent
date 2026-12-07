"""Forward test: score models frozen at a past date on contracts that resolved after it.

The served bundle is scored exactly as shipped. Every benchmark method (baselines, eight learners,
two ensembles) is fitted once on the training snapshots with the procedure the cross-validation
uses for each fold, or loaded from a fit saved earlier, so its predictions are frozen as well.

Test snapshots come from contracts collected after the freeze. Rows of contracts or events that
are in the training data are dropped, and the main scores keep only predictions made at or after
the freeze time, so each one is a prediction the frozen model could have made live. Every snapshot
of the new contracts is scored as a second, wider set.

    python -m oracle3.ml.forward --train TRAIN.parquet --test NEW.parquet [MORE.parquet ...] \\
        --freeze 2026-11-13T00:00:00Z --evidence DIR [--models FIT.joblib]

Each test file is one batch, labelled by its directory name (or by its file name when that is not
``snapshots.parquet``). A file passed to ``--models`` is a pickle: load only fits you made.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from oracle3.ml.benchmark import (
    ISO_CLIP,
    _jsonable,
    apply_isotonic,
    apply_stacker,
    fit_isotonic,
    fit_pipeline_oof,
    fit_stacker,
    git_commit,
    liquidity_bucket,
    recalibrate,
    summarize,
)
from oracle3.ml.cv import inner_walk_forward
from oracle3.ml.features import FEATURES
from oracle3.ml.metrics import brier, cluster_bootstrap, ece, reliability, score
from oracle3.ml.models import LEARNERS, WangBaseline, design, predict
from oracle3.ml.report import LABELS, ORDER
from oracle3.ml.serve import _sha256, load_bundle

WEEK = 7 * 86400.0
SLICE_TITLES = {
    'platform': 'Venue',
    'liquidity': 'Quote quality at prediction time',
    'category': 'Category',
    'batch': 'Batch (contracts collected together)',
    'week': 'Week after the freeze (by prediction time)',
}


LIQUIDITY_ORDER = [
    'kalshi: spread <= 5c',
    'kalshi: spread 5-20c',
    'kalshi: spread > 20c',
    'polymarket: price moved in last 24h',
    'polymarket: no move in last 24h',
]


def _iso(ts: float) -> str:
    return pd.Timestamp(ts, unit='s', tz='UTC').strftime('%Y-%m-%dT%H:%M:%SZ')


def _ts(text: str) -> float:
    return float(pd.Timestamp(text).timestamp())


# ── frozen methods ───────────────────────────────────────────────────────


@dataclass
class FrozenMethods:
    """Every benchmark method fitted once on the training snapshots."""

    train_sha256: str
    market_isotonic: Any
    wang: WangBaseline
    wang_hier: WangBaseline
    learners: dict[str, dict[str, Any]]
    stacker: Any
    log: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def fit(
        cls,
        train: pd.DataFrame,
        train_sha256: str,
        inner_blocks: int = 3,
        embargo: float = 86400.0,
    ) -> FrozenMethods:
        X, y = design(train), train['label'].to_numpy(int)
        idx = np.arange(len(train))
        pairs = inner_walk_forward(
            train['t'].to_numpy(float),
            train['resolve_ts'].to_numpy(float),
            train['event_id'].to_numpy(),
            idx,
            inner_blocks,
            embargo,
        )
        log: list[dict[str, Any]] = []
        learners: dict[str, dict[str, Any]] = {}
        oof_by: dict[str, np.ndarray] = {}
        stack_rows: np.ndarray | None = None
        for learner in LEARNERS:
            t0 = time.time()
            est, iso, params, oof, oof_at = fit_pipeline_oof(
                learner, X, y, idx, pairs, log, 0
            )
            if stack_rows is not None and not np.array_equal(stack_rows, oof_at):
                raise RuntimeError('learners were tuned on different inner rows')
            stack_rows = oof_at
            keep = recalibrate(learner, oof, y[oof_at], pairs, log, 0)
            oof_by[learner.name] = oof
            learners[learner.name] = {
                'est': est,
                'iso': iso,
                'keep': keep,
                'params': _jsonable(params),
                'seconds': round(time.time() - t0, 1),
            }
            print(
                f'[forward] {learner.name} fitted in {time.time() - t0:.0f}s '
                f'params={params} recalibration={"isotonic" if keep else "none"}',
                flush=True,
            )
        if stack_rows is None:
            raise RuntimeError('no learners')
        return cls(
            train_sha256=train_sha256,
            market_isotonic=fit_isotonic(train['price'].to_numpy(float), y),
            wang=WangBaseline().fit(train),
            wang_hier=WangBaseline(hierarchical=True).fit(train),
            learners=learners,
            stacker=fit_stacker(oof_by, y[stack_rows]),
            log=log,
        )

    def predict(self, test: pd.DataFrame) -> pd.DataFrame:
        """Columns named as in the cross-validation predictions, one row per test row."""
        test = test.reset_index(drop=True)
        Xt = design(test)
        out = pd.DataFrame({'row': np.arange(len(test))})
        out['market'] = test['price'].to_numpy(float)
        out['market_isotonic'] = apply_isotonic(
            self.market_isotonic, out['market'].to_numpy(float)
        )
        out['wang'] = self.wang.predict(test)
        out['wang_hier'] = self.wang_hier.predict(test)
        raw_by: dict[str, np.ndarray] = {}
        for name, m in self.learners.items():
            raw = predict(m['est'], Xt)
            raw_by[name] = raw
            out[f'{name}_raw'] = raw
            out[f'{name}_isotonic'] = apply_isotonic(m['iso'], raw)
            out[name] = (
                out[f'{name}_isotonic']
                if m['keep']
                else np.clip(raw, ISO_CLIP, 1 - ISO_CLIP)
            )
        out['ensemble_mean'] = out[list(self.learners)].mean(axis=1)
        out['stacked'] = apply_stacker(self.stacker, raw_by)
        return out

    def chosen(self) -> dict[str, Any]:
        return {
            name: {
                'params': m['params'],
                'recalibration': 'isotonic' if m['keep'] else 'none',
                'seconds': m['seconds'],
            }
            for name, m in self.learners.items()
        }

    def save(self, path: Path) -> None:
        import joblib

        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: Path) -> FrozenMethods:
        import joblib

        fit = joblib.load(path)
        if not isinstance(fit, FrozenMethods):
            raise TypeError(f'{path} does not hold a forward-test fit')
        return fit


def frozen_methods(
    train: pd.DataFrame,
    train_sha256: str,
    path: Path | None,
    inner_blocks: int,
    embargo: float,
) -> FrozenMethods:
    """The saved fit at ``path`` when it was made from this training file, else a new one (saved there)."""
    if path is not None and path.exists():
        fit = FrozenMethods.load(path)
        if fit.train_sha256 == train_sha256:
            print(f'[forward] reusing the fit saved in {path}', flush=True)
            return fit
        print(f'[forward] {path} was fitted on other data; refitting', flush=True)
    fit = FrozenMethods.fit(train, train_sha256, inner_blocks, embargo)
    if path is not None:
        fit.save(path)
    return fit


def bundle_scores(
    test: pd.DataFrame, path: str | Path | None = None
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """The served bundle's (calibrated, raw) probabilities, computed exactly as the MCP tool does."""
    b = load_bundle(path)
    if list(b.manifest['features']) != list(FEATURES):
        raise ValueError('the bundle was trained on other features')
    X = design(test.reset_index(drop=True))
    if b.manifest['model'] == 'lightgbm':
        raw = np.asarray(b.model.predict(X.to_numpy()), float)
    else:
        raw = np.asarray(b.model.predict_proba(X)[:, 1], float)
    cal = np.clip(np.interp(raw, b.iso_x, b.iso_y), 1e-4, 1 - 1e-4)
    for i in np.unique(np.linspace(0, len(X) - 1, num=min(25, len(X)), dtype=int)):
        c, r = b.predict({f: float(X.iloc[i][f]) for f in FEATURES})
        if abs(c - cal[i]) > 1e-9 or abs(r - raw[i]) > 1e-9:
            raise RuntimeError('vectorized scoring disagrees with the served path')
    return cal, raw, b.manifest


# ── test data ────────────────────────────────────────────────────────────


def batch_label(path: Path) -> str:
    return path.parent.name if path.name == 'snapshots.parquet' else path.stem


def load_tests(
    paths: list[Path], train: pd.DataFrame, freeze: float
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Concatenated batches without training contracts or events, with batch and week labels."""
    parts = []
    for path in sorted(paths, key=batch_label):
        part = pd.read_parquet(path)
        part['batch'] = batch_label(path)
        parts.append(part)
    test = pd.concat(parts, ignore_index=True)
    in_train_m = test['market_id'].isin(set(train['market_id']))
    in_train_e = test['event_id'].isin(set(train['event_id']))
    dropped = {
        'test_rows_before_filters': int(len(test)),
        'rows_removed': int((in_train_m | in_train_e).sum()),
        'rows_of_contracts_in_training': int(in_train_m.sum()),
        'rows_of_events_in_training': int(in_train_e.sum()),
    }
    test = test[~in_train_m & ~in_train_e].reset_index(drop=True)
    weeks = np.floor((test['t'].to_numpy(float) - freeze) / WEEK).astype(int) + 1
    test['week'] = np.where(
        test['t'].to_numpy(float) >= freeze, weeks.astype(str), 'before freeze'
    )
    return test, dropped


# ── scores ───────────────────────────────────────────────────────────────


def vs_market(
    p: np.ndarray, mkt: np.ndarray, y: np.ndarray, groups: np.ndarray, n_boot: int
) -> dict[str, Any]:
    def rel_brier(r: np.ndarray) -> float:
        return 1.0 - brier(p[r], y[r]) / brier(mkt[r], y[r])

    def rel_ece(r: np.ndarray) -> float:
        return 1.0 - ece(p[r], y[r]) / ece(mkt[r], y[r])

    every = np.arange(len(y))
    out: dict[str, Any] = {
        'rows': int(len(y)),
        'events': int(len(np.unique(groups))),
        'outcome_rate': float(np.mean(y)),
        'brier_market': brier(mkt, y),
        'brier_model': brier(p, y),
        'brier_reduction_pct': 100.0 * rel_brier(every),
        'ece_market': ece(mkt, y),
        'ece_model': ece(p, y),
        'ece_reduction_pct': 100.0 * rel_ece(every),
    }
    if n_boot and len(np.unique(groups)) >= 30:
        out['brier_reduction_pct_ci95'] = [
            100.0 * v for v in cluster_bootstrap(groups, rel_brier, n_boot)
        ]
    return out


def slices(df: pd.DataFrame, p: np.ndarray, n_boot: int) -> dict[str, Any]:
    sub = df.reset_index(drop=True).copy()
    sub['liquidity'] = liquidity_bucket(sub)
    y, mkt = sub['label'].to_numpy(int), sub['price'].to_numpy(float)
    g = sub['event_id'].to_numpy()
    res: dict[str, Any] = {}
    for key in SLICE_TITLES:
        rows = {str(val): part.index.to_numpy() for val, part in sub.groupby(key)}
        res[key] = {}
        for val in sorted(rows, key=partial(_slice_rank, key)):
            i = rows[val]
            res[key][val] = vs_market(p[i], mkt[i], y[i], g[i], n_boot)
    return res


def _slice_rank(key: str, val: str) -> tuple[int, str]:
    """Weeks in numeric order (rows before the freeze first), quote quality from tight to stale."""
    if key == 'week':
        return (int(val), '') if val.isdigit() else (-1, val)
    if key == 'liquidity' and val in LIQUIDITY_ORDER:
        return (LIQUIDITY_ORDER.index(val), '')
    return (len(LIQUIDITY_ORDER), val)


def cv_reference(path: Path | None) -> dict[str, Any] | None:
    """Cross-validation figures to compare with: each method against the market, and the
    served learner's slices."""
    if path is None or not path.exists():
        return None
    r = json.loads(path.read_text())['results']
    served = r['served']
    return {
        'served': served,
        'vs_market': {
            m: {
                'brier_reduction_pct': v['brier_reduction_pct'],
                'brier_reduction_pct_ci95': v.get('brier_reduction_pct_ci95'),
            }
            for m, v in r['vs_market'].items()
        },
        'slices': {
            key: {
                val: 100.0 * (1.0 - s[served]['brier'] / s['market']['brier'])
                for val, s in part.items()
            }
            for key, part in r['breakdown'].items()
        },
    }


def score_set(
    df: pd.DataFrame, preds: pd.DataFrame, n_boot: int, batch_index: dict[str, int]
) -> dict[str, Any]:
    df = df.reset_index(drop=True)
    pr = preds.reset_index(drop=True).copy()
    pr['row'] = np.arange(len(df))
    pr['fold'] = df['batch'].map(batch_index).to_numpy(int)
    y, g = df['label'].to_numpy(int), df['event_id'].to_numpy()
    mkt, served = pr['market'].to_numpy(float), pr['served'].to_numpy(float)
    s = summarize(df, pr, n_boot)
    return {
        'rows': int(len(df)),
        'contracts': int(df['market_id'].nunique()),
        'events': int(df['event_id'].nunique()),
        'by_platform': {
            k: {
                'rows': int(len(v)),
                'contracts': int(v['market_id'].nunique()),
                'events': int(v['event_id'].nunique()),
                'yes_rate': float(v['label'].mean()),
            }
            for k, v in df.groupby('platform')
        },
        'prediction_time_range': [_iso(df['t'].min()), _iso(df['t'].max())],
        'pooled': s['pooled'],
        'vs_market': s['vs_market'],
        'best_by_brier': s['best_by_brier'],
        'best_overall_by_brier': s['best_overall_by_brier'],
        'served': {
            'scores': score(served, y),
            'vs_market': vs_market(served, mkt, y, g, n_boot),
            'vs_market_isotonic_brier_reduction_pct': 100.0
            * (
                1.0 - brier(served, y) / brier(pr['market_isotonic'].to_numpy(float), y)
            ),
            'slices': slices(df, served, max(200, n_boot // 2)),
            'reliability': {
                'market': reliability(mkt, y),
                'served': reliability(served, y),
            },
        },
    }


def batches_summary(test: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {
            'batch': str(b),
            'rows': int(len(part)),
            'contracts': int(part['market_id'].nunique()),
            'events': int(part['event_id'].nunique()),
            'resolved': [
                _iso(part['resolve_ts'].min()),
                _iso(part['resolve_ts'].max()),
            ],
        }
        for b, part in test.groupby('batch')
    ]


def run(a: argparse.Namespace) -> dict[str, Any]:
    freeze = _ts(a.freeze)
    train = pd.read_parquet(a.train)
    train_sha = _sha256(a.train)
    fit = frozen_methods(
        train, train_sha, a.models, a.inner_blocks, a.embargo_hours * 3600.0
    )
    test, dropped = load_tests(list(a.test), train, freeze)
    preds = fit.predict(test)
    preds['served'], preds['served_raw'], manifest = bundle_scores(test, a.bundle)
    if a.predictions is not None:
        keep = ['market_id', 'event_id', 'platform', 'category', 'batch', 'week']
        keep += ['t', 'resolve_ts', 'label', 'price', 'spread']
        a.predictions.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([test[keep], preds.drop(columns=['row'])], axis=1).to_parquet(
            a.predictions, index=False
        )
    batch_index = {b: i + 1 for i, b in enumerate(sorted(test['batch'].unique()))}
    after = (test['t'] >= freeze).to_numpy()
    sets = {
        'after_freeze': (after, a.n_boot),
        'all_new_contracts': (np.ones(len(test), bool), max(200, a.n_boot // 5)),
    }
    trained_on = manifest.get('trained_on', {}).get('snapshots')
    return {
        'generated_at': _iso(time.time()),
        'git_commit': a.commit or git_commit(),
        'freeze': _iso(freeze),
        'training': {
            'file_sha256': train_sha,
            'snapshots': int(len(train)),
            'prediction_times': [_iso(train['t'].min()), _iso(train['t'].max())],
            'served_bundle_trained_on_this_file': trained_on == len(train),
        },
        'served_bundle': {
            'model': manifest['model'],
            'params': manifest.get('params'),
            'recalibration': manifest.get('recalibration'),
            'files': manifest.get('files'),
        },
        'refitted_matches_served': float(
            np.max(np.abs(preds['served'] - preds[manifest['model']]))
        )
        if manifest['model'] in preds
        else None,
        'design': {
            'methods': 'every benchmark method fitted once on all training snapshots with the '
            'cross-validation procedure; the served bundle scored as shipped',
            'after_freeze': 'snapshots taken at or after the freeze, of contracts and events '
            'not in the training data',
            'all_new_contracts': 'every snapshot of contracts and events not in the training data',
            'bootstrap': f'{a.n_boot} event-cluster resamples (after the freeze), '
            '95% percentile intervals',
        },
        'dropped': dropped,
        'batches': batches_summary(test),
        'chosen': fit.chosen(),
        'cv_reference': cv_reference(a.cv_results),
        'sets': {
            name: score_set(test[m], preds[m], n_boot, batch_index)
            for name, (m, n_boot) in sets.items()
            if m.any()
        },
    }


# ── report ───────────────────────────────────────────────────────────────


def _pct(x: float | None) -> str:
    return '—' if x is None else f'{x:+.1f}%'


def _lower(x: float) -> str:
    return f'{abs(x):.1f}% {"lower" if x >= 0 else "higher"}'


def _ci(c: list[float] | None) -> str:
    return '—' if not c else f'[{c[0]:+.1f}%, {c[1]:+.1f}%]'


def _head(r: dict[str, Any]) -> list[str]:
    s = r['sets']['after_freeze']
    lines = [
        '# Forward test of the calibrated-probability models',
        '',
        f'Generated {r["generated_at"]} from commit `{str(r["git_commit"])[:10]}`. The models were '
        f'frozen at {r["freeze"]}: the served bundle as shipped, and every other method fitted once on '
        f'the {r["training"]["snapshots"]:,} training snapshots (prediction times '
        f'{r["training"]["prediction_times"][0]} to {r["training"]["prediction_times"][1]}). '
        'The test uses contracts collected afterwards and, in the main set, only predictions made at '
        'or after the freeze, so each one is a prediction the frozen model could have made live.',
        '',
        '## Data',
        '',
        f'{s["contracts"]:,} resolved contracts in {s["events"]:,} events, {s["rows"]:,} prediction '
        f'snapshots after the freeze (prediction times {s["prediction_time_range"][0]} to '
        f'{s["prediction_time_range"][1]}). Rows removed before scoring because the contract or '
        f'its event is in the training data: {r["dropped"]["rows_removed"]:,} (of which '
        f'{r["dropped"]["rows_of_contracts_in_training"]:,} are training contracts).',
        '',
        '| Venue | Contracts | Events | Snapshots | YES rate |',
        '|---|---:|---:|---:|---:|',
    ]
    for k, v in s['by_platform'].items():
        lines.append(
            f'| {k} | {v["contracts"]:,} | {v["events"]:,} | {v["rows"]:,} | {v["yes_rate"]:.3f} |'
        )
    lines += ['', '| Batch | Contracts | Events | Snapshots | Resolved |']
    lines.append('|---|---:|---:|---:|---|')
    for b in r['batches']:
        lines.append(
            f'| {b["batch"]} | {b["contracts"]:,} | {b["events"]:,} | {b["rows"]:,} | '
            f'{b["resolved"][0][:10]} to {b["resolved"][1][:10]} |'
        )
    return [*lines, '']


def _scores(r: dict[str, Any]) -> list[str]:
    s, cv = r['sets']['after_freeze'], r.get('cv_reference') or {}
    cvm = cv.get('vs_market', {})
    pooled, vm, sv = s['pooled'], s['vs_market'], s['served']
    lines = [
        '## Scores after the freeze',
        '',
        '| Method | Brier | ECE (10 bins) | Brier vs market | 95% CI | Cross-validation |',
        '|---|---:|---:|---:|---|---:|',
        f'| {LABELS["market"]} | {pooled["market"]["brier"]:.5f} | {pooled["market"]["ece"]:.4f} | — | — | — |',
    ]
    for m in ORDER[1:]:
        lines.append(
            f'| {LABELS[m]} | {pooled[m]["brier"]:.5f} | {pooled[m]["ece"]:.4f} | '
            f'{_pct(vm[m]["brier_reduction_pct"])} | {_ci(vm[m].get("brier_reduction_pct_ci95"))} | '
            f'{_pct(cvm.get(m, {}).get("brier_reduction_pct"))} |'
        )
    model = r['served_bundle']['model']
    lines += [
        f'| **Served bundle ({LABELS.get(model, model)})** | {sv["scores"]["brier"]:.5f} | '
        f'{sv["scores"]["ece"]:.4f} | **{_pct(sv["vs_market"]["brier_reduction_pct"])}** | '
        f'{_ci(sv["vs_market"].get("brier_reduction_pct_ci95"))} | '
        f'{_pct(cvm.get(model, {}).get("brier_reduction_pct"))} |',
        '',
        'Positive percentages are reductions relative to the market price; the last column is the '
        "same method in the cross-validation. The served model's Brier score is "
        f'{_lower(sv["vs_market_isotonic_brier_reduction_pct"])} than the price-only '
        'recalibration\'s, and its expected calibration error is '
        f'{_lower(sv["vs_market"]["ece_reduction_pct"])} than the market price\'s.',
    ]
    diff = r.get('refitted_matches_served')
    if diff is not None:
        how = 'exactly' if diff == 0 else f'to within {diff:.1e} in probability'
        lines.append(
            f'Refitted with the same procedure on the same file, the {LABELS.get(model, model)} '
            f'learner reproduces the served bundle {how}.'
        )
    wide = r['sets'].get('all_new_contracts')
    if wide:
        w = wide['served']['vs_market']
        lines += [
            '',
            f'All {wide["rows"]:,} snapshots of the new contracts, including those taken before the '
            f'freeze ({wide["events"]:,} events): served model {_pct(w["brier_reduction_pct"])} '
            f'{_ci(w.get("brier_reduction_pct_ci95"))} on Brier.',
        ]
    return [*lines, '']


def _slices(r: dict[str, Any]) -> list[str]:
    sv = r['sets']['after_freeze']['served']
    ref = (r.get('cv_reference') or {}).get('slices', {})
    lines = ['## Where the served model gains (after the freeze)', '']
    for key, title in SLICE_TITLES.items():
        lines += [
            f'### {title}',
            '',
            '| Slice | Snapshots | Events | Market Brier | Model Brier | Brier vs market | 95% CI | Cross-validation |',
            '|---|---:|---:|---:|---:|---:|---|---:|',
        ]
        for val, v in sv['slices'][key].items():
            lines.append(
                f'| {val} | {v["rows"]:,} | {v["events"]:,} | {v["brier_market"]:.5f} | '
                f'{v["brier_model"]:.5f} | {_pct(v["brier_reduction_pct"])} | '
                f'{_ci(v.get("brier_reduction_pct_ci95"))} | {_pct(ref.get(key, {}).get(val))} |'
            )
        lines.append('')
    return lines


def _reliability(r: dict[str, Any]) -> list[str]:
    rel = r['sets']['after_freeze']['served']['reliability']
    by_m = {d['bin']: d for d in rel['market']}
    by_s = {d['bin']: d for d in rel['served']}

    def cell(d: dict[str, Any] | None) -> str:
        if not d:
            return '— | — | 0'
        return f'{d["mean_prediction"]:.3f} | {d["outcome_rate"]:.3f} | {d["n"]:,}'

    lines = [
        '## Reliability after the freeze (10 bins)',
        '',
        '| Bin | Market: mean price | Outcome rate | n | Model: mean prediction | Outcome rate | n |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for k in range(10):
        lines.append(
            f'| {k / 10:.1f}–{(k + 1) / 10:.1f} | {cell(by_m.get(k))} | {cell(by_s.get(k))} |'
        )
    return [*lines, '']


LIMITS = [
    'A few weeks of contracts give wider intervals than the cross-validation, and slices with few '
    'events are noisy.',
    'The mix differs from the cross-validation: the freeze cut keeps late snapshots of long-lived '
    'contracts and every snapshot of short-lived ones, so compare slices, not only the pooled number.',
    'Features come from the historical collection pipeline, as in training; this does not test the '
    'live feature path of the MCP tool.',
    'Contracts still unresolved when a batch was collected are not in it.',
]


def render(r: dict[str, Any]) -> str:
    if 'after_freeze' not in r['sets']:
        return '# Forward test of the calibrated-probability models\n\nNo predictions after the freeze yet.\n'
    lines = [*_head(r), *_scores(r), *_slices(r), *_reliability(r), '## Limits', '']
    lines += [f'- {x}' for x in LIMITS]
    return '\n'.join([*lines, ''])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--train', required=True, type=Path)
    ap.add_argument('--test', required=True, type=Path, nargs='+')
    ap.add_argument('--freeze', required=True, help='UTC time the models were frozen')
    ap.add_argument('--evidence', required=True, type=Path)
    ap.add_argument('--models', type=Path, help='fit to reuse, written when missing')
    ap.add_argument('--cv-results', type=Path, help="the benchmark's results.json")
    ap.add_argument('--bundle', help='served bundle (default: the shipped one)')
    ap.add_argument('--predictions', type=Path, help='also write every prediction here')
    ap.add_argument('--commit', help='code version to record (default: git HEAD)')
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--inner-blocks', type=int, default=3)
    ap.add_argument('--embargo-hours', type=float, default=24.0)
    a = ap.parse_args(argv)
    res = run(a)
    a.evidence.mkdir(parents=True, exist_ok=True)
    (a.evidence / 'results.json').write_text(json.dumps(_jsonable(res), indent=1))
    (a.evidence / 'REPORT.md').write_text(render(res))
    head = res['sets'].get('after_freeze', {}).get('served', {}).get('vs_market', {})
    print(
        f'[forward] served model {head.get("brier_reduction_pct", float("nan")):+.2f}% '
        f'Brier vs market after the freeze, CI {head.get("brier_reduction_pct_ci95")}; '
        f'wrote {a.evidence}',
        flush=True,
    )


if __name__ == '__main__':
    main()
