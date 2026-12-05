import time
import torch
import numpy as np
from torch import nn
from .attention_model import PairModel
from .early_stop import EarlyStopping

def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def setup(seed):
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))


def pair_ids(view):
    return [torch.as_tensor(np.argwhere(view.mask & (view.y == label)), device='cuda')
            for label in [0, 1]]


def batch(ids, n, rng):
    u, p = [x[torch.randint(len(x), (n // 2,), generator=rng, device='cuda')] for x in ids]
    return torch.cat([u, p]), torch.cat([torch.zeros(len(u), device='cuda'), torch.ones(len(p), device='cuda')])


def update(loss, model, opt, cfg):
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite loss')
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'], error_if_nonfinite=True)
    opt.step()
    return float(norm.detach())


@torch.no_grad()
def embeddings(model, x, d, cfg):
    model.eval()
    n = cfg['node_batch']
    h = torch.cat([model.lnc(x[i:i+n]) for i in range(0, len(x), n)])
    c = torch.cat([model.disease(d[i:i+n]) for i in range(0, len(d), n)])
    return h.detach(), c.detach()


def fit_stage1(x, d, view, cfg, seed, steps, validate=None, log=None):
    if cfg.get('early_stopping_enabled') is False:
        assert validate is None, 'Fixed-budget experiment forbids validation checkpoint selection'
    setup(seed)
    model = PairModel(cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['stage1_lr'], weight_decay=cfg['weight_decay'])
    rng = torch.Generator(device='cuda').manual_seed(seed + 1)
    ids = pair_ids(view)
    best, best_step, best_state = -np.inf, None, None
    stopping = EarlyStopping('max', cfg['early_stopping_patience'], cfg['early_stopping_auroc_delta'])
    stopped_early = False
    history = []
    start = time.monotonic()
    for step in range(1, steps + 1):
        model.train()
        pairs, y = batch(ids, cfg['batch'], rng)
        loss = nn.functional.binary_cross_entropy_with_logits(model(x, d, pairs), y)
        norm = update(loss, model, opt, cfg)
        if step % cfg['validation_interval'] == 0 or step == steps:
            row = dict(step=step,loss=float(loss.detach()),grad_norm=norm,seconds=time.monotonic()-start)
            if validate:
                h, c = embeddings(model, x, d, cfg)
                row['validation_AUROC'] = validate(model.predictor, h, c)
                improved, stop = stopping.observe(row['validation_AUROC'], step)
                if improved:
                    best, best_step, best_state = row['validation_AUROC'], step, cpu_state(model)
            history.append(row)
            if log: log('stage1', row)
            if validate and stop:
                stopped_early = step < steps
                break
    if validate:
        assert best_state is not None
        model.load_state_dict(best_state)
    else:
        best_step = steps
    h, c = embeddings(model, x, d, cfg)
    for p in model.parameters(): p.requires_grad_(False)
    return model, h, c, dict(selected_updates=best_step, executed_updates=step,
                            stopped_early=stopped_early, history=history,
                            training_identity=view.identity, seconds=time.monotonic()-start)

