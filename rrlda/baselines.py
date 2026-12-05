"""Run the native CDELDA comparison arms on the common outer splits."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from pathlib import Path
import numpy as np
from .cdelda_models import PairModel, reference_scores, configure
from .data import load_split, load_features, population
from .split_runtime import training_view
from .report import metrics

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=['CDELDA','CDELDA-DT','MF','Popularity','Random'])
    parser.add_argument('--split', required=True)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    parser.add_argument('--output', default='runs/baselines')
    args = parser.parse_args()
    configure(args.device)
    pop = population()
    split = load_split(pop, args.split)
    view = training_view(pop, pop['positive'], split)
    data = dict(load_features(), M=view.y, genes=pop['genes'], doids=pop['diseases'])
    if args.model in ('Popularity','Random'):
        scores = reference_scores(data,split,args.model,split['seed'])
    else:
        arm = {'CDELDA':'F-MV','CDELDA-DT':'F-T','MF':'MF'}[args.model]
        model = PairModel(data, split, arm, split['seed'], args.device)
        model.train()
        scores = model.predict()
    folder = Path(args.output) / args.model / args.split
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder/'scores.npy',scores,allow_pickle=False)
    print(args.model, args.split, metrics(pop, split, scores))

