"""Verify data and regenerate benchmark, ablation, disease specificity and case results."""
import argparse
import csv
import json
import statistics as st
from collections import defaultdict
import numpy as np
from .data import ROOT, population, load_split, PROTOCOLS, SEEDS
from .split_runtime import outer_splits, sha

RESULTS = ROOT / 'results'


def read(name):
    with (RESULTS / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def metrics(pop, split, scores):
    from .core2_metrics import evaluate
    detail = evaluate(pop, split, scores, ratios=False)
    eligible = [q for q in detail['queries'] if q['primary_eligible']]
    return {'AP': detail['primary_disease_macro_AP'], 'AUROC': st.mean(q['AUROC'] for q in eligible)}


def verify(pop):
    hashes = json.loads((ROOT / 'checksums.json').read_text())
    for name, checksum in hashes.items():
        if sha(ROOT / name) != checksum:
            raise ValueError('Changed file: ' + name)
    assert pop['positive'].shape == (1662, 220) and pop['positive'].sum() == 9920
    assert np.array_equal(pop['allowed'], pop['positive'] | ~pop['exclusion'])
    for protocol in PROTOCOLS:
        for seed in SEEDS:
            for expected in outer_splits(pop, protocol, seed):
                key = f"{protocol}_s{seed}_f{expected['fold']}"
                observed = load_split(pop, key)
                for field in ('train_mask', 'test_mask', 'train_lnc', 'train_dis', 'eval_lnc', 'eval_dis'):
                    np.testing.assert_array_equal(observed[field], expected[field])
    print('Verified benchmark hashes and regenerated all 100 outer splits.')


def aggregate(rows, expected):
    groups = defaultdict(dict)
    for row in rows:
        pair = int(row['seed']), int(row['fold'])
        by_fold = groups[row['protocol'], row['model']]
        if pair in by_fold:
            raise ValueError(f'Duplicate fold: {pair}')
        by_fold[pair] = row
    assert len(groups) == expected
    for (protocol, model), group in sorted(groups.items()):
        assert set(group) == {(s, f) for s in SEEDS for f in range(5)}
        values = []
        for metric in ('AP', 'AUROC'):
            seed_means = [st.mean(float(group[s, f][metric]) for f in range(5)) for s in SEEDS]
            values.append(f'{st.mean(seed_means):.6f} +/- {st.stdev(seed_means):.6f}')
        print(protocol, model, *values, sep='\t')


def replay(pop, rows, selected):
    with np.load(RESULTS / 'predictions.npz', allow_pickle=False) as pack:
        assert len(pack.files) == 100
        for row in rows:
            if row['model'] != 'RRLDA':
                continue
            key = "{protocol}_s{seed}_f{fold}".format(**row)
            if selected and selected != key:
                continue
            split = load_split(pop, key)
            scores = unpack(pack, split, key)
            recovered = metrics(pop, split, scores)
            np.testing.assert_allclose([recovered[k] for k in ('AP','AUROC')],
                                       [float(row[k]) for k in ('AP','AUROC')], rtol=0, atol=1e-10)
            print(key, recovered)
        if selected and selected not in pack.files:
            raise KeyError(selected)


def unpack(pack, split, key):
    mask = split['test_mask']
    values = pack[key]
    if len(values) != mask.sum() or not np.isfinite(values).all():
        raise ValueError('Prediction coverage mismatch: ' + key)
    scores = np.full(mask.shape, np.nan, dtype=np.float32)
    scores[mask] = values
    return scores


def cases(pop):
    key = 'disease_s41001_f0'
    split = load_split(pop, key)
    with np.load(RESULTS / 'predictions.npz') as pack:
        scores = unpack(pack, split, key)
    expected = json.loads((RESULTS / 'case_ids.json').read_text())
    cols = [pop['diseases'].index(d) for d in expected['rankings']]
    ix = np.flatnonzero((split['test_mask'][:, cols] & ~pop['positive'][:, cols]).all(1))
    assert len(ix) == expected['candidates'] == 1227
    tie = np.empty(len(pop['genes']), int)
    tie[np.random.default_rng(np.random.SeedSequence([41001,0,947])).permutation(len(tie))] = np.arange(len(tie))
    for d,j in zip(expected['rankings'], cols):
        genes = [pop['genes'][i] for i in ix[np.lexsort((tie[ix], -scores[ix,j]))][:20]]
        assert genes == expected['rankings'][d]
        print(d, *genes[:10])
    for row in read('case_study.csv'):
        print(*row.values(), sep='\t')


def disease(pop, compute_overlap):
    rows = read('disease_swap.csv')
    assert len({(r['protocol'],r['seed'],r['fold'],r['draw']) for r in rows}) == len(rows) == 500
    for protocol in ('both', 'disease'):
        orig = [r for r in read('benchmark.csv') if r['model']=='RRLDA' and r['protocol']==protocol]
        draws = [r for r in rows if r['protocol']==protocol]
        print(protocol, 'original and swapped AP', st.mean(float(r['AP']) for r in orig),
              st.mean(float(r['AP']) for r in draws))
        if compute_overlap:
            from .specificity import ranks
            measurements = []
            with np.load(RESULTS / 'predictions.npz') as pack:
                for r in orig:
                    key = '{protocol}_s{seed}_f{fold}'.format(**r)
                    split = load_split(pop,key)
                    measurements.append(ranks(pop,split,unpack(pack,split,key)))
            print(protocol, {m:st.mean(x[m] for x in measurements) for m in ('overlap','jaccard','spearman')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['verify','tables','replay','case','specificity'])
    parser.add_argument('--split', help='One published split for replay')
    parser.add_argument('--overlap', action='store_true', help='Recompute pairwise disease rankings')
    args = parser.parse_args()
    pop = population()
    if args.action=='verify': verify(pop)
    elif args.action=='tables':
        print('setting\tmodel\tdisease-macro AP (mean +/- seed SD)\tdisease-macro AUROC (mean +/- seed SD)')
        aggregate(read('benchmark.csv'),44)
        aggregate(read('ablation.csv'),7)
    elif args.action=='replay': replay(pop, read('benchmark.csv'), args.split)
    elif args.action=='case': cases(pop)
    else: disease(pop, args.overlap)

