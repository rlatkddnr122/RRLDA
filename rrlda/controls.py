"""Inference interventions with model parameters, splits and noise seeds fixed."""
import numpy as np
import torch
from .inference import score
from .report import metrics
from .student import Direct


def controls(model, ctx, cfg, pop):
    split = ctx['split']
    seed, fold = split['seed'], split['fold']
    def evaluate(m, altered):
        return metrics(pop, split, score(m, altered, cfg, seed))
    results = {}
    if split['protocol'] == 'both':
        class PriorMean(Direct):
            def complete(self, e, b, side, noise):
                return super().complete(e, b, side, torch.zeros_like(noise))
        mean_model = PriorMean(cfg).cuda()
        mean_model.load_state_dict(model.state_dict())
        mean_model.stochastic = False
        results['prior_mean'] = evaluate(mean_model, ctx)
        results['donor_permutation'] = []
        for draw in range(5):
            relations = [x.clone() for x in ctx['relations']]
            for side, ids in enumerate(ctx['donors']):
                rng = np.random.default_rng(np.random.SeedSequence([seed, fold, side, draw, 229]))
                cycle = ids[torch.as_tensor(rng.permutation(len(ids)), device=ids.device)]
                relations[side][cycle] = ctx['relations'][side][cycle.roll(1)]
            results['donor_permutation'].append(evaluate(model, dict(ctx, relations=relations)))
    if split['protocol'] in ('both','disease'):
        held = split['eval_dis']
        results['disease_swap'] = []
        for draw in range(10):
            rng = np.random.default_rng(np.random.SeedSequence([seed,fold,20260910,8201,draw]))
            order = np.arange(len(pop['diseases']))
            other = rng.permutation(held)
            while np.any(other == held):
                other = rng.permutation(held)
            order[held] = other
            index = torch.as_tensor(order, device='cuda')
            altered = dict(ctx, x=[ctx['x'][0],ctx['x'][1][index]],
                           similarities=[ctx['similarities'][0],ctx['similarities'][1][index]])
            results['disease_swap'].append(evaluate(model, altered))
    return results

