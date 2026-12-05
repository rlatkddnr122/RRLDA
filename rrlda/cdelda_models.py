"""Isolated MLP2 disease-head revision, exact unchanged balanced BCE.

PEFT configuration: https://huggingface.co/docs/peft/package_reference/lora
Optimizer: https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html
Only this revision's explicit configs are read. Text batches accumulate one
full-objective gradient per update; no held-out endpoint enters training forward.
"""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .cdelda_core import HP, digest
from .features import disease_features

def configure(device):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no CPU fallback")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

def tower(width, hp):
    return nn.Sequential(nn.Linear(width,hp["hidden"]), nn.ReLU(),
                         nn.Dropout(hp["head_dropout"]), nn.Linear(hp["hidden"],hp["latent"]))

def pooled(model, tokens):
    h = model(**tokens).last_hidden_state
    a = tokens["attention_mask"].unsqueeze(-1).to(h.dtype)
    p = (h*a).sum(1)/a.sum(1).clamp(min=1)
    return nn.functional.normalize(p, p=2, dim=1)

def backbone_mode(model, train):
    model.eval()
    if train:
        for m in model.modules():
            if hasattr(m, "lora_dropout"):
                m.lora_dropout.train()

class PairModel:
    def __init__(self, data, split, arm, seed, device, model_path=None, hp=None):
        self.hp = dict(HP if hp is None else hp)
        self.arm, self.seed, self.device = arm, seed, torch.device(device)
        self.architecture_revision = ('disease_mlp2_20260909_v1'
                                      if arm in ['F-MV','F-T'] else 'unchanged_control')
        self.data, self.split = data, split
        hp = self.hp
        torch.manual_seed(seed+1000)
        self.lhead = (nn.Embedding(len(data["genes"]), hp["latent"]) if arm in ["MF","TT-free-L"]
                      else tower(702, hp)).to(device)
        multiview = arm.endswith("MV")
        d = disease_features(data, split["train_dis"], multiview)
        self.dhead = (nn.Embedding(len(data["doids"]), hp["latent"]) if arm in ["MF","TT-free-D"]
            else tower(d.shape[1],hp) if arm in ["F-MV","F-T","TT","TT-free-L"]
            else nn.Linear(d.shape[1],hp["latent"])).to(device)
        self.lx = torch.tensor(data["lnc_ortho"],device=device)
        self.dx = torch.tensor(d,device=device)
        self.tl = torch.tensor(split["train_lnc"],device=device)
        self.td = torch.tensor(split["train_dis"],device=device)
        self.encoder = self.tokens = None
        if arm.startswith("C-"):
            from transformers import AutoModel, AutoTokenizer
            from peft import LoraConfig, TaskType, get_peft_model
            assert model_path and Path(model_path).is_dir()
            torch.manual_seed(seed+2000)
            base = AutoModel.from_pretrained(model_path, local_files_only=True,
                                             attn_implementation="eager")
            assert base.config.hidden_size == 768
            tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            self.tokens = tok(data["texts"], padding="max_length", truncation=True,
                              max_length=75, return_tensors="pt")
            self.tokens = {k:v.to(device) for k,v in self.tokens.items()
                           if k in ["input_ids","attention_mask","token_type_ids"]}
            self.encoder = get_peft_model(base, LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION, r=hp["lora_r"],lora_alpha=hp["lora_alpha"],
                lora_dropout=hp["lora_dropout"], target_modules=["query","value"],
                bias="none", init_lora_weights=True)).to(device)
            trainable = [(n,p) for n,p in self.encoder.named_parameters() if p.requires_grad]
            assert trainable and all("lora_" in n for n,p in trainable)
            assert sum(p.numel() for n,p in trainable) == 294912
            backbone_mode(self.encoder, False)
        self.initial_head_digest = self.head_digest()

    def head_digest(self):
        return digest({f"{prefix}.{name}": __import__("hashlib").sha256(
                       p.detach().cpu().numpy().tobytes()).hexdigest()
            for prefix, module in [("lnc", self.lhead), ("disease", self.dhead)]
            for name,p in module.named_parameters()})

    def lencode(self, ids):
        return self.lhead(ids) if isinstance(self.lhead, nn.Embedding) else self.lhead(self.lx[ids])

    def dencode(self, ids, step=0, chunk=0):
        if self.encoder is not None:
            devices = [self.device.index or 0] if self.device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(self.seed+100000+step*1000+chunk)
                v = pooled(self.encoder, {k:t[ids] for k,t in self.tokens.items()})
            if self.arm.endswith("MV"):
                v = torch.cat([v,self.dx[ids,768:]],dim=1)
            return self.dhead(v)
        return self.dhead(ids) if isinstance(self.dhead,nn.Embedding) else self.dhead(self.dx[ids])

    def train(self, updates=None, progress=None):
        hp = self.hp
        updates = hp["updates"] if updates is None else updates
        groups = []
        for module, lr in [(self.lhead,hp["head_lr"]), (self.dhead,hp["head_lr"]),
                            (self.encoder,hp["adapter_lr"])]:
            if module is None:
                continue
            for decay in [False,True]:
                params = [p for n,p in module.named_parameters() if p.requires_grad
                          and (not n.endswith("bias")) == decay]
                if params:
                    groups.append(dict(params=params,lr=lr,
                                       weight_decay=hp["weight_decay"] if decay else 0.))
        opt = torch.optim.AdamW(groups, betas=(.9,.999), eps=1e-8, foreach=False)
        m = torch.tensor(self.data["M"], device=self.device,dtype=torch.float32)
        mask = torch.tensor(self.split["train_mask"],device=self.device)
        npos = float(m[mask].sum().item())
        nneg = float(mask.sum().item()-npos)
        assert min(npos,nneg)>0
        self.lhead.train()
        self.dhead.train()
        if self.encoder is not None:
            backbone_mode(self.encoder,True)
        chunks = self.td.split(hp["text_batch_size"])
        losses, max_adapter_grad = [], 0.
        start = time.monotonic()
        for step in range(updates):
            torch.manual_seed(self.seed+200000+step)
            opt.zero_grad(set_to_none=True)
            e = self.lencode(self.tl)
            total = 0.
            for ci, ids in enumerate(chunks):
                q = self.dencode(ids,step,ci)
                logits = e@q.T
                y = m[self.tl[:,None],ids[None,:]]
                take = mask[self.tl[:,None],ids[None,:]]
                loss = (.5*nn.functional.softplus(-logits)[take & (y==1)].sum()/npos+
                        .5*nn.functional.softplus(logits)[take & (y==0)].sum()/nneg)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                loss.backward(retain_graph=ci<len(chunks)-1)
                total += float(loss.detach())
            if self.encoder is not None:
                grad = sum(float(p.grad.detach().abs().sum())
                    for n,p in self.encoder.named_parameters() if p.requires_grad and p.grad is not None)
                max_adapter_grad = max(max_adapter_grad,grad)
            opt.step()
            losses.append(total)
            if progress and ((step+1)%25==0 or step==0 or step==updates-1):
                progress(dict(update=step+1,loss=total,elapsed_sec=time.monotonic()-start,
                              adapter_grad_l1=max_adapter_grad))
        if self.encoder is not None and max_adapter_grad <= 0:
            raise RuntimeError("Inactive LoRA gradient; refusing frozen fallback")
        return dict(updates=updates, loss_initial=losses[0],loss_final=losses[-1],
                    architecture_revision=self.architecture_revision,
                    disease_head=str(self.dhead),
                    loss_history=losses, elapsed_sec=time.monotonic()-start,
                    adapter_gradient_l1_max=max_adapter_grad,
                    initial_head_digest=self.initial_head_digest, final_head_digest=self.head_digest(),
                    adapter_parameters=294912 if self.encoder is not None else 0,
                    trainable_parameters=sum(p.numel() for mod in [self.lhead,self.dhead,self.encoder]
                        if mod is not None for p in mod.parameters() if p.requires_grad),
                    train_positives=npos, train_unobserved=nneg,
                    optimizer="AdamW", objective="0.5 mean positive + 0.5 mean train-unobserved BCE")

    @torch.no_grad()
    def predict(self):
        self.lhead.eval()
        self.dhead.eval()
        if self.encoder is not None:
            backbone_mode(self.encoder,False)
        e = self.lencode(torch.arange(len(self.lx),device=self.device))
        scores = []
        for ci, ids in enumerate(torch.arange(len(self.dx),device=self.device).split(self.hp["text_batch_size"])):
            q = self.dencode(ids,0,ci)
            scores.append((e@q.T).cpu().numpy())
        scores = np.concatenate(scores,axis=1)
        assert np.isfinite(scores).all()
        return scores.astype(np.float32)

    def checkpoint(self):
        state = dict(arm=self.arm,seed=self.seed,hp=self.hp,
                     architecture_revision=self.architecture_revision,
                     lhead={k:v.detach().cpu() for k,v in self.lhead.state_dict().items()},
                     dhead={k:v.detach().cpu() for k,v in self.dhead.state_dict().items()})
        if self.encoder is not None:
            from peft import get_peft_model_state_dict
            state["adapter"] = {k:v.detach().cpu() for k,v in get_peft_model_state_dict(self.encoder).items()}
        return state

def reference_scores(data, split, arm, seed):
    m = data["M"]*split["train_mask"]
    if arm == "Popularity":
        return np.outer(m.sum(1),m.sum(0)).astype(np.float32)
    if arm == "Random":
        return np.random.default_rng(np.random.SeedSequence([seed,731])).random(m.shape).astype(np.float32)
    assert arm == "kNN"
    from .features import l2
    l = l2(data["lnc_ortho"])
    d = l2(data["disease_emb"])
    tl,td = split["train_lnc"],split["train_dis"]
    a,b = np.maximum(l@l[tl].T,0),np.maximum(d@d[td].T,0)
    for x in [a,b]:
        ix = np.argsort(-x,axis=1,kind="stable")[:,min(10,x.shape[1]):]
        np.put_along_axis(x,ix,0,axis=1)
        x /= np.maximum(x.sum(1,keepdims=True),1e-8)
    return (a@m[np.ix_(tl,td)]@b.T).astype(np.float32)
