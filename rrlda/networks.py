"""LightGCN targets, own-node completion, concatenation and scaled dot product."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def graph_adjacency(positive_pairs, nl, nd, device):
    """Only supplied training-positive edges; no self loops or held-out edges."""
    pairs=np.asarray(positive_pairs, dtype=np.int64)
    a=pairs[:,0]; b=pairs[:,1]+nl
    rows=np.concatenate([a,b]); cols=np.concatenate([b,a])
    deg=np.bincount(rows,minlength=nl+nd).astype(np.float32)
    weights=1/np.sqrt(deg[rows]*deg[cols])
    adjacency=torch.sparse_coo_tensor(torch.tensor(np.stack([rows,cols]),device=device),
        torch.tensor(weights,device=device),(nl+nd,nl+nd)).coalesce()
    return adjacency,deg


class GraphTeacher(nn.Module):
    """LightGCN propagation; balanced logistic BCE instead of original BPR objective."""
    def __init__(self,nl,nd,dim,layers,adjacency):
        super().__init__()
        self.nl,self.layers=nl,layers
        self.embedding=nn.Embedding(nl+nd,dim)
        nn.init.normal_(self.embedding.weight,std=0.1)
        self.register_buffer('adjacency',adjacency)

    def representations(self):
        h=self.embedding.weight
        total=h
        for _ in range(self.layers):
            h=torch.sparse.mm(self.adjacency,h)
            total=total+h
        return total/(self.layers+1)

    def forward(self,pairs):
        g=self.representations()
        return (g[pairs[:,0]]*g[pairs[:,1]+self.nl]).sum(-1)


def mlp(a,h,b):
    return nn.Sequential(nn.Linear(a,h),nn.GELU(),nn.Linear(h,b))


class ConditionalVAE(nn.Module):
    def __init__(self,dim,latent):
        super().__init__()
        self.prior=mlp(dim,dim,2*latent)
        self.posterior=mlp(2*dim,dim,2*latent)
        self.decoder=mlp(dim+latent,2*dim,dim)

    def distribution(self,value):
        mean,logvar=value.chunk(2,-1)
        return mean,logvar.clamp(-8,6)

    def generate(self,content,noise):
        mean,logvar=self.distribution(self.prior(content))
        return self.decoder(torch.cat([content,mean+(0.5*logvar).exp()*noise],-1))

    def objective(self,content,target,noise):
        pm,pl=self.distribution(self.prior(content))
        qm,ql=self.distribution(self.posterior(torch.cat([content,target],-1)))
        recon=self.decoder(torch.cat([content,qm+(0.5*ql).exp()*noise],-1))
        kl=0.5*(pl-ql+(ql.exp()+(qm-pm).square())/pl.exp()-1).mean()
        return F.mse_loss(recon,target),kl


class CompletionModel(nn.Module):
    def __init__(self,cfg,arm):
        super().__init__()
        self.cfg,self.arm=cfg,arm
        d=cfg['hidden_dim']
        self.left=nn.Sequential(nn.Linear(cfg['content_dim'],d),nn.GELU(),nn.LayerNorm(d))
        self.right=nn.Sequential(nn.Linear(cfg['content_dim'],d),nn.GELU(),nn.LayerNorm(d))
        self.generated=arm!='ContentOnly'
        self.stochastic=arm.startswith('CVAE')
        self.masked=arm.endswith('ColdMask')
        if self.generated:
            self.generators=nn.ModuleList(ConditionalVAE(d,cfg['latent_dim']) if self.stochastic
                                         else mlp(d,2*d,d) for _ in range(2))

    def encode(self,x,side):
        return (self.left if side==0 else self.right)(x)

    def generate(self,e,side,noise):
        g=self.generators[side]
        return g.generate(e,noise) if self.stochastic else g(e)

    def auxiliary(self,e,target,side,noise):
        if self.stochastic: return self.generators[side].objective(e,target,noise)
        return F.mse_loss(self.generators[side](e),target),e.new_zeros(())

    def fuse(self,e,g,side):
        # Content-only uses zero relation padding: identical dot-product scale.
        return torch.cat([e,g if self.generated else torch.zeros_like(e)],-1)

    def predict(self,left,right):
        return (left*right).sum(-1)/math.sqrt(2*self.cfg['hidden_dim'])


def choose_relation(truth,generated,cold):
    return torch.where(cold[:,None],generated,truth)
