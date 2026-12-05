import torch
from .architecture import ArchitectureModel
from .structures import model_class

class SeededT100(ArchitectureModel):
    """Keep the exact T100 layers but reset the hard-coded decoder initializers."""

    def __init__(self, cfg):
        super().__init__(cfg)
        with torch.random.fork_rng():
            torch.manual_seed(cfg["training_seeds"][0])
            for generator in self.generators:
                for layer in generator.decoder:
                    if isinstance(layer, torch.nn.Linear):
                        layer.reset_parameters()


def ablation_class(base):
    class Ablation(base):
        def __init__(self,cfg):
            super().__init__(cfg)
            self.control=cfg["control"]
            self.reference=self.control not in ["ContentOnly","DirectCVAE"]
            self.generated=self.control!="ContentOnly"
            self.stochastic=self.control in ["DirectCVAE","ReferenceConditionedDirectCVAE"]
            if self.control in ["ContentOnly","ReferenceOnly"]:
                self.generators=torch.nn.ModuleList()
            if self.control=="ReferenceResidualMLP":
                self.generators=torch.nn.ModuleList(x.decoder for x in self.generators)

        def complete(self,e,b,side,noise):
            if self.control=="ContentOnly":return torch.zeros_like(e)
            if self.control=="ReferenceOnly":return b
            if self.control=="ReferenceResidualMLP":
                return b+self.generators[side](torch.cat([e,b,torch.zeros_like(noise)],-1))
            gen=self.generators[side]
            c=torch.cat([e,b],-1)
            mu,lv=gen.distribution(gen.prior(c))
            return gen.decoder(torch.cat([c,mu+(.5*lv).exp()*noise],-1))

        def reconstruction(self,e,b,target,side,noise):
            zero=e.new_zeros(())
            if self.control in ["ContentOnly","ReferenceOnly"]:return zero,zero
            if self.control=="ReferenceResidualMLP":
                return torch.nn.functional.mse_loss(self.complete(e,b,side,noise),target),zero
            c=torch.cat([e,b],-1)
            gen=self.generators[side]
            pm,pl=gen.distribution(gen.prior(c))
            qm,ql=gen.distribution(gen.posterior(torch.cat([c,target-b],-1)))
            out=gen.decoder(torch.cat([c,qm+(.5*ql).exp()*noise],-1))
            kl=.5*(pl-ql+(ql.exp()+(qm-pm).square())/pl.exp()-1).mean()
            return torch.nn.functional.mse_loss(out,target),kl
    return Ablation


Residual = model_class(SeededT100)
Direct = ablation_class(Residual)
