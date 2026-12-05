import torch
import numpy as np
from . import sampling as E
from .networks import choose_relation
from .reference_model import reference_vectors

@torch.no_grad()
def score(model, ctx, cfg, seed, availability=None):
    model.eval()
    ec = [model.encode(x, side) for side,x in enumerate(ctx['x'])]
    av = ctx['available'] if availability is None else availability
    bases = [reference_vectors(ctx, cfg, s, torch.arange(len(e), device='cuda'), ~av[s])
             if model.reference else torch.zeros_like(e) for s,e in enumerate(ec)]
    ids = np.argwhere(ctx['split']['test_mask']); pairs = E.tensor(ids)
    result = torch.zeros(len(ids), device='cuda'); nr = E.rng(seed+79000)
    draws = cfg['mc_samples'] if model.stochastic else 1
    for _ in range(draws):
        fused = []
        for side,e in enumerate(ec):
            noise = torch.randn(len(e), cfg['latent_dim'], device='cuda', generator=nr)
            generated = model.complete(e, bases[side], side, noise)
            g = choose_relation(ctx['relations'][side], generated, ~av[side]) if model.generated else torch.zeros_like(e)
            fused.append(model.fuse(e, g, side))
        for a in range(0, len(pairs), cfg['score_batch']):
            p = pairs[a:a+cfg['score_batch']]
            result[a:a+len(p)] += model.predict(fused[0][p[:,0]], fused[1][p[:,1]]).sigmoid()/draws
    assert torch.isfinite(result).all()
    out = np.full(ctx['split']['test_mask'].shape, np.nan, np.float32)
    out[ids[:,0], ids[:,1]] = result.cpu().numpy()
    return out

