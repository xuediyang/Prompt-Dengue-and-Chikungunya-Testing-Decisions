"""Run with python burden.py. Aggregate outputs only."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
X = ROOT / '14_full_source'
REF = ROOT / '09_fusion_and_sensitivity_analyses/01_分数融合'
KEY = '行级记录键'
SYM = ['症状_发热', '症状_皮疹', '症状_关节肌肉痛']


def load_days():
    d = pd.read_parquet(ROOT / '03_futian_baselines/00_shared_cohort_and_folds/共同评价数据.parquet',
                        columns=[KEY, 'row_index', '就诊月份', '建模候选'] + SYM)
    assert len(d) == 4513018 and np.array_equal(d.row_index, np.arange(len(d)))
    assert d[KEY].notna().all() and d[KEY].is_unique
    # Verify the exact key sequence before assigning each cleaned block.
    blocks = []
    start = 0
    for path in sorted((ROOT / '02_futian_preprocessing/intermediate/03_cleaned').glob('*.parquet')):
        b = pd.read_parquet(path, columns=[KEY, 'JZKSRQ', 'YLJGDM'])
        end = start + len(b)
        assert np.array_equal(b.pop(KEY), d[KEY].iloc[start:end]), 'Key alignment failed'
        blocks.append(b)
        start = end
    assert start == len(d)
    visits = pd.concat(blocks, ignore_index=True)
    dates = visits.JZKSRQ.dt.normalize()
    codes = visits.YLJGDM.astype('string').str.strip()
    assert codes.notna().all() and codes.ne('').all() and codes.nunique() == 99
    assert dates.notna().all() and dates.dt.year.eq(2025).all()
    assert np.array_equal(dates.dt.month, d.就诊月份)
    visits = pd.DataFrame(dict(date=dates, site=pd.factorize(codes, sort=True)[0]+1))
    idx = np.load(ROOT / '04_score_and_parameter_transfer/intermediate/candidate_indices.npy')
    assert np.array_equal(np.sort(idx), np.flatnonzero(d.建模候选))
    eligible = d.就诊月份.between(7, 11) & d[SYM].any(axis=1)
    rows = idx[eligible.to_numpy(bool)[idx]]
    assert len(rows) == 257383
    totals = pd.read_csv(X / 'summary.csv').set_index('method')
    months = pd.read_csv(X / 'months.csv').set_index(['method', 'month'])
    with np.load(X / 'internal/alerts.npz') as saved:
        for method, source in [('LR_fusion', '迁移LR与本地XGBoost融合'),
                               ('local', '本地XGBoost'), ('joint_fusion', None)]:
            p = saved[method]
            assert p.dtype == bool and p.shape == rows.shape
            full = np.zeros(len(d), bool)
            full[rows] = p
            if source:
                old = np.load(REF / (source + '.npy'))
                assert np.array_equal(full, old)
                full = old
            assert full.sum() == totals.loc[method, 'alerts']
            counts = dates[full].dt.month.value_counts()
            for m in range(7, 12):
                assert counts.get(m, 0) == months.loc[(method, m), 'alerts']
            visits[method] = full
    visits['visits'] = 1
    return visits.groupby(['date', 'site']).sum().reset_index()


def stats(g, method):
    a = g[method]
    return dict(visits=g.visits.sum(), site_days=len(g), alerts=a.sum(),
                zero_days=a.eq(0).sum(), zero_pct=100*a.eq(0).mean(),
                mean_daily=a.mean(), median_daily=a.median(),
                p90_daily=a.quantile(.9), p95_daily=a.quantile(.95),
                max_daily=a.max(), alerts_per_1000=1000*a.sum()/g.visits.sum())


def main():
    days = load_days()
    active = days[days.date.dt.month.between(7, 11)]
    assert active.visits.sum() == 1894567
    periods = [('Jul-Nov', active), ('Full year', days), *days.groupby(days.date.dt.strftime('%Y-%m'))]
    summary, sites, daily = [], [], []
    for method in ['LR_fusion', 'local', 'joint_fusion']:
        daily.append(days[['date', 'site', 'visits', method]].rename(
            columns={method: 'alerts'}).assign(method=method))
        for period, data in periods:
            label = dict(period=period, method=method)
            records = [dict(**label, site=site, **stats(g, method))
                       for site, g in data.groupby('site')]
            sites.extend(records)
            means = pd.Series([r['mean_daily'] for r in records])
            summary.append(dict(**label, sites=len(means), **stats(data, method),
                                site_mean_min=means.min(), site_mean_median=means.median(),
                                site_mean_p90=means.quantile(.9), site_mean_max=means.max()))
    for name, table in [('summary', pd.DataFrame(summary)), ('sites', pd.DataFrame(sites)),
                        ('site_days', pd.concat(daily))]:
        table.to_csv(OUT / (name+'.csv'), index=False, float_format='%.6f')
    print(pd.DataFrame(summary).query("period == 'Jul-Nov'").round(3).to_string(index=False))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O for validation')
    main()
