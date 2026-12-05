"""Pair-wise predictors over normalized content/relation tokens."""
import torch
from torch import nn
from torch.nn import functional as F
from .networks import CompletionModel

class PairModel(CompletionModel):
    def __init__(self,cfg,arm):
        super().__init__(cfg,'CVAE_ColdMask')
        self.arm=arm
        if arm not in ['NormDot','PairMLP','PairAttention']:raise ValueError(arm)
        if arm!='NormDot':
            # Both nonlinear predictors have exactly the same head initialization.
            # Added modules cannot consume the shared student RNG stream.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(cfg['predictor_initialization_seed'])
                self.head=nn.Sequential(nn.Linear(4*cfg['hidden_dim'],256),nn.GELU(),
                    nn.Linear(256,128),nn.GELU(),nn.Linear(128,1))
        if arm=='PairAttention':
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(cfg['pair_attention_initialization_seed'])
                self.types=nn.Parameter(torch.zeros(1,4,cfg['hidden_dim']))
                self.interaction=nn.TransformerEncoderLayer(cfg['hidden_dim'],4,512,
                    dropout=.1,activation='gelu',batch_first=True,norm_first=True)

    def fuse(self,e,g,side):
        # Same parameter-free normalization as v20 NormOnly; no within-node attention.
        e=F.layer_norm(e,(e.shape[-1],),eps=1e-5)
        g=F.layer_norm(g,(g.shape[-1],),eps=1e-5)
        return torch.cat([e,g],dim=-1)

    def predict(self,left,right):
        if self.arm=='NormDot':return super().predict(left,right)
        tokens=torch.cat([left,right],dim=-1)
        if self.arm=='PairAttention':
            tokens=self.interaction(tokens.reshape(-1,4,self.cfg['hidden_dim'])+self.types).flatten(1)
        return self.head(tokens).squeeze(-1)
