"""Shared-seed cold-node architectures, with no node-ID parameters."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def mlp(a,h,b):
    return nn.Sequential(nn.Linear(a,h),nn.GELU(),nn.Linear(h,b))


class RawViews(nn.Module):
    def __init__(self,widths,d):
        super().__init__();self.widths=widths
        self.blocks=nn.ModuleList(nn.Sequential(nn.Linear(w,128),nn.GELU(),nn.LayerNorm(128)) for w in widths)
        self.output=nn.Sequential(nn.Linear(384,d),nn.GELU(),nn.LayerNorm(d))
    def forward(self,x):
        return self.output(torch.cat([m(v) for m,v in zip(self.blocks,x.split(self.widths,-1))],-1))


class GatedResidual(nn.Module):
    def __init__(self,base,cfg):
        super().__init__();self.prior=base.prior;self.posterior=base.posterior;self.decoder=base.decoder
        d=cfg['hidden_dim'];width=d if cfg['adaptive_residual']=='vector' else 1
        self.gate=nn.Linear(2*d,width)
        nn.init.zeros_(self.gate.weight)
        initial=cfg.get('residual_gate_initial',.25)
        nn.init.constant_(self.gate.bias,math.log(initial/(1-initial)))
    @staticmethod
    def distribution(x):
        m,v=x.chunk(2,-1);return m,v.clamp(-8,6)
    def decode(self,c,b,z):
        return b+torch.sigmoid(self.gate(c))*self.decoder(torch.cat([c,z],-1))
    def generate(self,e,b,noise):
        c=torch.cat([e,b],-1);m,l=self.distribution(self.prior(c))
        return self.decode(c,b,m+(.5*l).exp()*noise)
    def objective(self,e,b,target,noise):
        c=torch.cat([e,b],-1);pm,pl=self.distribution(self.prior(c))
        qm,ql=self.distribution(self.posterior(torch.cat([c,target-b],-1)))
        rec=self.decode(c,b,qm+(.5*ql).exp()*noise)
        kl=.5*(pl-ql+(ql.exp()+(qm-pm).square())/pl.exp()-1).mean()
        return F.mse_loss(rec,target),kl


def model_class(Base):
    class RobustModel(Base):
        def __init__(self,cfg):
            super().__init__(cfg)
            self.raw_mode=cfg.get('raw_mode','none');self.extra_head=cfg.get('extra_head','none')
            self.fusion_gate=cfg.get('fusion_gate','none')
            self.relation_weight=cfg.get('relation_weight',1.)
            d=cfg['hidden_dim']
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(cfg['training_seeds'][0]+219)
                if self.raw_mode!='none':
                    if self.raw_mode.startswith('multiview'):
                        self.raw=nn.ModuleList([RawViews([640,8,54],d),RawViews([768,220,8],d)])
                    else:
                        self.raw=nn.ModuleList(nn.Sequential(mlp(w,cfg.get('raw_width',256),d),nn.LayerNorm(d)) for w in [702,996])
                    if self.raw_mode=='concat':
                        self.raw_fusion=nn.ModuleList(nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.LayerNorm(d)) for _ in range(2))
                    else:
                        initial=cfg.get('raw_gate_initial',.5)
                        self.raw_logits=nn.Parameter(torch.full((2,),math.log(initial/(1-initial))))
                if cfg.get('adaptive_residual','none')!='none':
                    self.generators=nn.ModuleList(GatedResidual(gen,cfg) for gen in self.generators)
                if self.fusion_gate!='none':
                    self.fusion_gates=nn.ModuleList(nn.Linear(2*d,d if self.fusion_gate=='vector' else 1) for _ in range(2))
                    initial=cfg.get('fusion_gate_initial',.5)
                    for gate in self.fusion_gates:
                        nn.init.zeros_(gate.weight);nn.init.constant_(gate.bias,math.log(initial/(1-initial)))
                if self.extra_head in ['factorized','cosine']:
                    width=cfg.get('factor_dim',128)
                    self.factor=nn.ModuleList(nn.Linear(2*d,width) for _ in range(2))
                    self.log_scale=nn.Parameter(torch.tensor(math.log(10.)))
                    self.bias=nn.Parameter(torch.zeros(()))
                if self.extra_head=='content_skip':
                    self.content_factor=nn.ModuleList(nn.Linear(d,128) for _ in range(2))
                    self.skip_logit=nn.Parameter(torch.zeros(()))

        def encode(self,x,side):
            e=super().encode(x[:,:2304].contiguous(),side)
            if self.raw_mode=='none':return e
            r=self.raw[side](x[:,2304:])
            if self.raw_mode in ['only','multiview_only']:return r
            if self.raw_mode=='concat':return self.raw_fusion[side](torch.cat([e,r],-1))
            a=self.raw_logits[side].sigmoid()
            return F.layer_norm((1-a)*e+a*r,(e.shape[-1],))

        def fuse(self,e,g,side):
            result=super().fuse(e,g,side)
            d=e.shape[-1];left,right=result[:,:d],result[:,d:]
            if self.fusion_gate!='none':
                right=right*torch.sigmoid(self.fusion_gates[side](result))
            return torch.cat([left,self.relation_weight*right],-1)

        def predict(self,left,right):
            if self.extra_head in ['factorized','cosine']:
                a,b=self.factor[0](left),self.factor[1](right)
                if self.extra_head=='cosine':
                    return (F.normalize(a,dim=-1)*F.normalize(b,dim=-1)).sum(-1)*self.log_scale.clamp(-3,4).exp()+self.bias
                return (a*b).sum(-1)/math.sqrt(a.shape[-1])+self.bias
            value=super().predict(left,right)
            if self.extra_head=='content_skip':
                d=left.shape[-1]//2
                a,b=self.content_factor[0](left[:,:d]),self.content_factor[1](right[:,:d])
                value=value+self.skip_logit.sigmoid()*(a*b).sum(-1)/math.sqrt(a.shape[-1])
            return value
    return RobustModel
