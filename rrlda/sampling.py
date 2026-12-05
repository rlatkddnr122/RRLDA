import torch
import numpy as np

def setup(seed):
    torch.manual_seed(seed); np.random.seed(seed % (2**32))


def rng(seed):
    return torch.Generator(device='cuda').manual_seed(seed)


def tensor(x):
    return torch.as_tensor(x, device='cuda')


def sample_pairs(ctx, cfg, generator):
    out = [a[torch.randint(len(a), (cfg['batch']//2,), device='cuda', generator=generator)] for a in ctx['ids']]
    return torch.cat(out), torch.cat([torch.zeros(len(out[0]), device='cuda'), torch.ones(len(out[1]), device='cuda')])


def step_optimizer(loss, model, opt, cfg):
    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
    opt.zero_grad(set_to_none=True); loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'], error_if_nonfinite=True)
    opt.step(); return float(grad)


def cold_mask(ctx, cfg, generator, iteration):
    masks = [torch.zeros(len(a), dtype=torch.bool, device='cuda') for a in ctx['x']]
    # Cycle the three missingness modes; all incident pairs share a node's mask.
    mode = ['lncRNA', 'disease', 'both'][(iteration-1) % 3]
    for side in range(2):
        if mode == 'both' or mode == ['lncRNA', 'disease'][side]:
            nodes = ctx['nodes'][side]
            n = max(1, int(len(nodes)*cfg['node_mask_fraction']))
            ix = nodes[torch.randperm(len(nodes), device='cuda', generator=generator)[:n]]
            masks[side][ix] = True
    return masks, mode


def sample_epoch(ctx,generator):
    n=len(ctx['ids'][1]);assert len(ctx['ids'][0])>=n
    pos=torch.randperm(n,device='cuda',generator=generator)
    unobserved=torch.randperm(len(ctx['ids'][0]),device='cuda',generator=generator)[:n]
    # Exhaustive epoch coverage and without-replacement controls, not expectations.
    assert len(torch.unique(pos))==n and len(torch.unique(unobserved))==n
    return pos,unobserved


def minibatch(ctx,pos,unobserved,start,cfg):
    stop=min(start+cfg['batch']//2,len(pos));count=stop-start
    pairs=torch.cat([ctx['ids'][0][unobserved[start:stop]],ctx['ids'][1][pos[start:stop]]])
    labels=torch.cat([torch.zeros(count,device='cuda'),torch.ones(count,device='cuda')])
    return pairs,labels
