"""Fit the three RRLDA stages on one or all published outer splits (CUDA)."""
import argparse
import json
import os
from pathlib import Path
import tempfile
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch.nn import functional as F
from . import sampling as E
from .attention_train import fit_stage1
from .data import load_features, load_split, population, ROOT, PROTOCOLS, SEEDS
from .features import disease_features
from .inference import score
from .networks import GraphTeacher, graph_adjacency
from .objective import training_loss
from .split_runtime import training_view
from .student import Direct, Residual

MAIN = 'ReferenceConditionedDirectCVAE'
ARMS = (MAIN, 'ReferenceOnly', 'ContentOnly', 'DirectCVAE', 'ReferenceResidualCVAE')


def config(seed, arm):
    return dict(content_dim=2304, hidden_dim=256, latent_dim=64, batch=256, auxiliary_nodes=64,
                lr=5e-6, weight_decay=2.3620221539560747e-6, dropout=.1, reconstruction_weight=.8,
                kl_weight=.030977291171536508, kl_warmup=300, node_mask_fraction=.35, mc_samples=8,
                score_batch=4096, grad_clip=1., reference_k=8, reference_temperature=.1,
                decoder_width=256, decoder_depth=2, predictor_kind='MLP', raw_mode='multiview_only',
                extra_head='factorized', relation_weight=.25, training_seeds=[seed],
                predictor_initialization_seed=seed, pair_attention_initialization_seed=seed,
                completion_initialization_seed=seed, control=arm)


def context(pop, split, smoke):
    seed = split['seed']
    data = load_features()
    view = training_view(pop, pop['positive'], split)
    ids = [E.tensor(np.argwhere(view.mask & (view.y == value))) for value in (0, 1)]
    nl, nd = view.y.shape
    adjacency, degree = graph_adjacency(ids[1].cpu().numpy(), nl, nd, 'cuda')
    nodes = [E.tensor(split[k]) for k in ('train_lnc', 'train_dis')]
    available = [E.tensor(degree[:nl] > 0), E.tensor(degree[nl:] > 0)]
    ctx = dict(view=view, ids=ids, nodes=nodes, available=available, split=split)
    raw = [E.tensor(data['lnc_ortho'].astype(np.float32)),
           E.tensor(disease_features(data, split['train_dis'], True).astype(np.float32))]
    ac = json.loads((Path(__file__).with_name('attention.json')).read_text())
    encoder, h, c, _ = fit_stage1(*raw, view, ac, seed, 1 if smoke else 600)
    del encoder
    E.setup(seed)
    teacher = GraphTeacher(nl, nd, 256, 2, adjacency).cuda()
    optim = torch.optim.AdamW(teacher.parameters(), lr=.003, weight_decay=.0001)
    generator = E.rng(seed + 1)
    upstream = dict(batch=256, grad_clip=1.)
    for _ in range(1 if smoke else 2000):
        pairs, labels = E.sample_pairs(ctx, upstream, generator)
        E.step_optimizer(F.binary_cross_entropy_with_logits(teacher(pairs), labels), teacher, optim, upstream)
    with torch.no_grad():
        graph = teacher.representations().detach()
        supported = torch.cat(available)
        graph = graph / graph[supported].square().mean().sqrt().clamp_min(1e-6)
        graph[~supported] = 0
        ctx['relations'] = [graph[:nl], graph[nl:]]
        ctx['x'], ctx['donors'], ctx['similarities'] = [], [], []
        for side, embed in enumerate((h, c)):
            def normalize(v):
                fit = v[nodes[side]]
                return (v - fit.mean(0)) / fit.std(0, unbiased=False).clamp_min(.05)
            h_norm = normalize(embed)
            key = F.normalize(h_norm, dim=1, eps=1e-8)
            donors = torch.nonzero(available[side], as_tuple=True)[0]
            ctx['donors'].append(donors)
            ctx['similarities'].append((key @ key[donors].T).detach())
            ctx['x'].append(torch.cat([h_norm, normalize(raw[side])], dim=1))
    return ctx


def fit(ctx, cfg, smoke):
    seed = cfg['training_seeds'][0]
    E.setup(seed)
    model = (Residual if cfg['control'] == 'ReferenceResidualCVAE' else Direct)(cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    rngs = [E.rng(seed + k) for k in (1, 2, 3, 4)]
    step = 0
    for _ in range(1 if smoke else 50):
        model.train()
        pos, unseen = E.sample_epoch(ctx, rngs[0])
        for start in range(0, len(pos), cfg['batch'] // 2):
            pairs, labels = E.minibatch(ctx, pos, unseen, start, cfg)
            step += 1
            loss, _ = training_loss(model, ctx, cfg, pairs, labels, *rngs[1:], step)
            E.step_optimizer(loss, model, opt, cfg)
            if smoke:
                break
    return model


def execute(args):
    pop = population()
    if args.all and args.smoke:
        raise ValueError('Choose one split for a smoke test')
    keys = ([f'{p}_s{s}_f{f}' for p in PROTOCOLS for s in SEEDS for f in range(5)]
            if args.all else [args.split])
    for key in keys:
        split = load_split(pop, key)
        folder = Path(args.output) / ('smoke' if args.smoke else 'paper') / key / args.arm
        if (folder / 'result.json').is_file():
            print(f'Skipping completed {folder}', flush=True)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        ctx = context(pop, split, args.smoke)
        cfg = config(split['seed'], args.arm)
        model = fit(ctx, cfg, args.smoke)
        scores = score(model, ctx, cfg, split['seed'])
        from .report import metrics
        result = metrics(pop, split, scores)
        np.save(folder / 'scores.npy', scores, allow_pickle=False)
        torch.save(model.state_dict(), folder / 'weights.pt')
        if args.controls and not args.smoke and args.arm == MAIN:
            from .controls import controls
            result['controls'] = controls(model, ctx, cfg, pop)
        result.update(split=key, model=args.arm, smoke_test=args.smoke)
        with tempfile.NamedTemporaryFile('w', dir=folder, delete=False) as out:
            json.dump(result, out, indent=2)
        os.replace(out.name, folder / 'result.json')
        print(key, result['AP'], result['AUROC'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    splits = parser.add_mutually_exclusive_group(required=True)
    splits.add_argument('--split')
    splits.add_argument('--all', action='store_true')
    parser.add_argument('--arm', choices=ARMS, default=MAIN)
    parser.add_argument('--controls', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--output', default='runs')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('Training requires CUDA. CPU replay is available via python -m rrlda.report.')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    execute(args)

