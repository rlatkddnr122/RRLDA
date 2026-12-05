"""Six controlled completion variants, sharing the v21 PairAttention predictor."""
import torch
from torch import nn
from torch.nn import functional as F
from .pair_models import PairModel
from .networks import mlp, ConditionalVAE


class ResidualVAE(nn.Module):
    def __init__(self, d, z):
        super().__init__()
        self.prior = mlp(2*d, d, 2*z)
        self.posterior = mlp(3*d, d, 2*z)
        self.decoder = mlp(2*d+z, 2*d, d)

    @staticmethod
    def distribution(v):
        mean, logvar = v.chunk(2, -1)
        return mean, logvar.clamp(-8, 6)

    def generate(self, e, b, noise):
        c = torch.cat([e, b], -1)
        m, l = self.distribution(self.prior(c))
        return b + self.decoder(torch.cat([c, m + (.5*l).exp()*noise], -1))

    def objective(self, e, b, target, noise):
        c = torch.cat([e, b], -1)
        pm, pl = self.distribution(self.prior(c))
        qm, ql = self.distribution(self.posterior(torch.cat([c, target-b], -1)))
        recon = b + self.decoder(torch.cat([c, qm + (.5*ql).exp()*noise], -1))
        kl = .5*(pl-ql+(ql.exp()+(qm-pm).square())/pl.exp()-1).mean()
        return F.mse_loss(recon, target), kl


class ReferenceModel(PairModel):
    def __init__(self, cfg, arm):
        # Initialize every model through the same original CVAE path. Replacements
        # happen in a forked RNG; content towers, head, attention and dropout RNG match.
        super().__init__(cfg, 'PairAttention')
        self.variant = arm
        self.generated = arm != 'ContentOnly'
        self.stochastic = arm in ['DirectCVAE', 'ReferenceResidualCVAE']
        self.masked = True
        self.reference = arm.startswith('Reference')
        d, z = cfg['hidden_dim'], cfg['latent_dim']
        with torch.random.fork_rng():
            torch.manual_seed(cfg['completion_initialization_seed'])
            if arm == 'DirectMLP':
                self.generators = nn.ModuleList(mlp(d, 2*d, d) for _ in range(2))
            elif arm == 'ReferenceResidualMLP':
                self.generators = nn.ModuleList(mlp(2*d, 2*d, d) for _ in range(2))
            elif arm == 'ReferenceResidualCVAE':
                self.generators = nn.ModuleList(ResidualVAE(d, z) for _ in range(2))
            elif arm in ['ContentOnly', 'ReferenceOnly']:
                self.generators = nn.ModuleList()
            elif arm != 'DirectCVAE':
                raise ValueError(arm)

    def complete(self, e, b, side, noise):
        if self.variant == 'ContentOnly': return torch.zeros_like(e)
        if self.variant == 'ReferenceOnly': return b
        gen = self.generators[side]
        if self.variant == 'ReferenceResidualCVAE': return gen.generate(e, b, noise)
        if self.variant == 'ReferenceResidualMLP': return b + gen(torch.cat([e, b], -1))
        if self.variant == 'DirectCVAE': return gen.generate(e, noise)
        return gen(e)

    def reconstruction(self, e, b, target, side, noise):
        if not len(self.generators): return e.new_zeros(()), e.new_zeros(())
        if self.variant == 'ReferenceResidualCVAE':
            return self.generators[side].objective(e, b, target, noise)
        if self.variant == 'DirectCVAE':
            return self.generators[side].objective(e, target, noise)
        return F.mse_loss(self.complete(e, b, side, noise), target), e.new_zeros(())


@torch.no_grad()
def reference_vectors(ctx, cfg, side, ids, hidden=None, return_selection=False):
    """Fixed content similarities; train-supported, nonself, currently unmasked donors."""
    donors = ctx['donors'][side]
    sims = ctx['similarities'][side][ids].clone()
    allowed = ids[:, None] != donors[None, :]
    if hidden is not None: allowed &= ~hidden[donors][None, :]
    sims.masked_fill_(~allowed, -torch.inf)
    k = min(cfg['reference_k'], len(donors))
    values, positions = torch.topk(sims, k, dim=1, sorted=True)
    finite = torch.isfinite(values)
    # A zero reference is defined for a node with no eligible donor.
    has_any = finite.any(1, keepdim=True)
    safe = torch.where(has_any, values/cfg['reference_temperature'], torch.zeros_like(values))
    weights = torch.softmax(safe, 1)*finite
    selected = donors[positions]
    b = (ctx['relations'][side][selected]*weights[..., None]).sum(1)
    if return_selection: return b, selected, weights
    return b
