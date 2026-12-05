import torch
from torch.nn import functional as F
from . import sampling as E
from .networks import choose_relation
from .reference_model import reference_vectors

@torch.no_grad()
def weight_table(ctx,cfg):
    power=float(cfg.get('disease_balance_power',0.))
    mix=float(cfg.get('disease_balance_mix',0.))
    assert 0.<=power<=1. and 0.<=mix<=1.
    cache=ctx.setdefault('_disease_balance_tables',{})
    key=(power,mix)
    if key not in cache:
        nd=ctx['x'][1].shape[0]
        counts=torch.stack([torch.bincount(ids[:,1],minlength=nd) for ids in ctx['ids']]).double()
        assert counts.shape==(2,nd) and (counts.sum(1)>0).all()
        active=counts>0
        raw=torch.where(active,counts.clamp_min(1.).pow(-power),torch.zeros_like(counts))
        expected=(raw*counts).sum(1,keepdim=True)/counts.sum(1,keepdim=True)
        weights=(1.-mix)+mix*raw/expected
        weights=torch.where(active,weights,torch.zeros_like(weights)).float()
        assert torch.isfinite(weights).all() and (weights[active]>0).all()
        torch.testing.assert_close((weights*counts).sum(1)/counts.sum(1),torch.ones(2,device=counts.device,dtype=counts.dtype),rtol=1e-6,atol=1e-6)
        cache[key]=(weights,counts)
    return cache[key]


def prediction_bce(logits,labels,pairs,ctx,cfg):
    if cfg.get('disease_balance_mix',0.)==0. or cfg.get('disease_balance_power',0.)==0.:
        return F.binary_cross_entropy_with_logits(logits,labels)
    table,_=weight_table(ctx,cfg)
    weights=table[labels.long(),pairs[:,1]]
    return (F.binary_cross_entropy_with_logits(logits,labels,reduction='none')*weights).mean()


def training_loss(model, ctx, cfg, pairs, labels, aux_rng, noise_rng, mask_rng, iteration):
    # Always consume identical explicit pair/aux/noise/mask streams for all six arms.
    masks, mode = E.cold_mask(ctx, cfg, mask_rng, iteration)
    ec, generated, truth, inverse, rec, kl = [], [], [], [], [], []
    for side in range(2):
        supported = ctx['donors'][side]
        extra = supported[torch.randint(len(supported), (cfg['auxiliary_nodes'],), device='cuda', generator=aux_rng)]
        ix, inv = torch.unique(torch.cat([pairs[:,side], extra]), sorted=True, return_inverse=True)
        e = model.encode(ctx['x'][side][ix], side)
        ec.append(e); inverse.append(inv[:len(pairs)])
        target = ctx['relations'][side][ix]; truth.append(target)
        noise = torch.randn(len(ix), cfg['latent_dim'], device='cuda', generator=noise_rng)
        noise2 = torch.randn(noise.shape, device='cuda', generator=noise_rng)
        b = reference_vectors(ctx, cfg, side, ix, masks[side]) if model.reference else torch.zeros_like(e)
        generated.append(model.complete(e, b, side, noise))
        good = ctx['available'][side][ix]
        rr, kk = model.reconstruction(e[good], b[good], target[good], side, noise2[good])
        rec.append(rr); kl.append(kk)
    prior_inputs = [model.fuse(ec[s], generated[s], s)[inverse[s]] for s in range(2)]
    prior = prediction_bce(model.predict(*prior_inputs), labels, pairs, ctx, cfg)
    context_inputs = []
    for side in range(2):
        inv = inverse[side]
        hidden = masks[side][pairs[:,side]] | ~ctx['available'][side][pairs[:,side]]
        g = choose_relation(truth[side][inv], generated[side][inv], hidden)
        if not model.generated: g = torch.zeros_like(g)
        context_inputs.append(model.fuse(ec[side][inv], g, side))
    context = prediction_bce(model.predict(*context_inputs), labels, pairs, ctx, cfg)
    reconstruction, divergence = sum(rec)/2, sum(kl)/2
    beta = cfg['kl_weight']*min(1., iteration/cfg['kl_warmup'])
    weight = cfg.get('prior_bce_weight', .5)
    assert 0. <= weight <= 1.
    loss = weight*prior+(1.-weight)*context + cfg['reconstruction_weight']*reconstruction + beta*divergence
    return loss, dict(prior_bce=float(prior.detach()), context_bce=float(context.detach()),
        reconstruction=float(reconstruction.detach()), kl=float(divergence.detach()), context=mode)

