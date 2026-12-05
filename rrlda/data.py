"""Load the frozen feature matrices and unpack the common 2-core splits."""
from pathlib import Path
import json
import numpy as np
from .split_runtime import check_split, sha, fingerprint

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'benchmark' / 'data'
SPLITS = ROOT / 'benchmark' / 'splits'
PROTOCOLS = ('both', 'disease', 'lncRNA', 'warm')
SEEDS = range(41001, 41006)


def population():
    pop = json.loads((DATA / 'population.json').read_text())
    pop['groups'] = np.asarray(pop['groups'])
    for key in ('positive', 'allowed', 'exclusion'):
        pop[key] = np.load(DATA / (key + '.npy'), allow_pickle=False)
    return pop


def load_split(pop, key):
    manifest = json.loads((SPLITS / 'manifest.json').read_text())
    if any(pop[name] != manifest[name] for name in ('genes', 'diseases')):
        raise ValueError('Node order mismatch')
    record = next(r for r in manifest['splits'] if r['key'] == key)
    path = SPLITS / record['file']
    if sha(path) != record['file_sha256']:
        raise ValueError(f'Changed split: {key}')
    split = {k: record[k] for k in ('protocol', 'seed', 'fold', 'warm_excluded_candidates')}
    shape = pop['positive'].shape
    with np.load(path, allow_pickle=False) as pack:
        for name in ('train', 'test'):
            mask = np.unpackbits(pack[name], count=pop['positive'].size).reshape(shape).astype(bool)
            if fingerprint(mask) != record[name + '_fingerprint']:
                raise ValueError(f'Mask mismatch: {key} {name}')
            split[name + '_mask'] = mask
        for name in ('train_lnc', 'train_dis', 'eval_lnc', 'eval_dis'):
            split[name] = pack[name]
    check_split(pop, split, pop['allowed'])
    return split


def load_features():
    return {k: np.load(DATA / (k + '.npy'), allow_pickle=False)
            for k in ('lnc_ortho', 'disease_emb', 'disease_semsim', 'disease_dag')}

