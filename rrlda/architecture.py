"""One-factor architecture variants of the fixed reference residual CVAE."""
import math
import torch
from torch import nn
from .reference_model import ReferenceModel

class ArchitectureModel(ReferenceModel):
    def __init__(self,cfg):
        super().__init__(cfg,'ReferenceResidualCVAE')
        self.predictor_kind=cfg['predictor_kind']
        d,z=cfg['hidden_dim'],cfg['latent_dim']
        if (cfg['decoder_width'],cfg['decoder_depth']) != (512,1):
            for side,gen in enumerate(self.generators):
                with torch.random.fork_rng():
                    torch.manual_seed(92001+side)
                    layers=[];width=2*d+z
                    for _ in range(cfg['decoder_depth']):
                        layers += [nn.Linear(width,cfg['decoder_width']),nn.GELU()]
                        width=cfg['decoder_width']
                    layers.append(nn.Linear(width,d))
                    gen.decoder=nn.Sequential(*layers)
        if self.predictor_kind != 'Attention':
            del self.interaction,self.types
        if self.predictor_kind == 'Dot':del self.head

    def predict(self,left,right):
        if self.predictor_kind=='Dot':return (left*right).sum(-1)/math.sqrt(left.shape[-1])
        if self.predictor_kind=='MLP':return self.head(torch.cat([left,right],-1)).squeeze(-1)
        return super().predict(left,right)
