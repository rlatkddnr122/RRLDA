import hashlib
import numpy as np
from dataclasses import dataclass
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def fingerprint(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str((a.dtype.str,a.shape)).encode()+a.tobytes()).hexdigest()


def group_folds(groups,seed,nfold):
    unique,counts=np.unique(groups,return_counts=True)
    if len(unique)<nfold:raise ValueError('Too few distinct groups')
    rng=np.random.default_rng(np.random.SeedSequence([seed,110]))
    sizes=np.zeros(nfold,int);assign={}
    for ix in rng.permutation(len(unique)):
        f=int(rng.choice(np.flatnonzero(sizes==sizes.min())))
        assign[unique[ix]]=f;sizes[f]+=counts[ix]
    return np.array([assign[g] for g in groups])


def _partitions(pop,protocol,seed,nfold,scope,lnc_ids,dis_ids):
    if protocol not in ['both','disease','lncRNA','warm']:raise ValueError('Unknown protocol')
    scope=np.asarray(scope)
    if scope.dtype!=bool or scope.shape!=pop['positive'].shape or (scope&~pop['allowed']).any():
        raise ValueError('Scope must exclude protected unknowns')
    p=pop['positive'];lf=group_folds(pop['groups'][lnc_ids],seed,nfold)
    df=np.empty(len(dis_ids),int)
    if len(dis_ids)<nfold:raise ValueError('Too few diseases')
    rng=np.random.default_rng(np.random.SeedSequence([seed,111]))
    for f,ids in enumerate(np.array_split(rng.permutation(len(dis_ids)),nfold)):df[ids]=f
    if protocol=='warm':
        assignment=np.full(p.size,-1,int)
        rng=np.random.default_rng(np.random.SeedSequence([seed,112]))
        for value in [0,1]:
            candidates=np.flatnonzero(scope.ravel()&(p.ravel()==value))
            for f,ids in enumerate(np.array_split(rng.permutation(candidates),nfold)):assignment[ids]=f
    for fold in range(nfold):
        tl=lnc_ids[lf!=fold] if protocol in ['both','lncRNA'] else lnc_ids
        el=lnc_ids[lf==fold] if protocol in ['both','lncRNA'] else lnc_ids
        td=dis_ids[df!=fold] if protocol in ['both','disease'] else dis_ids
        ed=dis_ids[df==fold] if protocol in ['both','disease'] else dis_ids
        if protocol=='warm':
            test=(assignment.reshape(p.shape)==fold)&scope;train=scope&~test
            observed=p&train
            warm_eligible=(observed.sum(1)>0)[:,None]&(observed.sum(0)>0)[None,:]
            dropped=int((test&~warm_eligible).sum());test&=warm_eligible
        else:
            train=np.zeros_like(p);test=np.zeros_like(p)
            train[np.ix_(tl,td)]=True;test[np.ix_(el,ed)]=True
            train&=scope;test&=scope;dropped=0
        split=dict(train_mask=train,test_mask=test,train_lnc=tl,train_dis=td,eval_lnc=el,eval_dis=ed,
                   protocol=protocol,seed=seed,fold=fold,warm_excluded_candidates=dropped)
        check_split(pop,split,scope)
        yield split


def outer_splits(pop,protocol,seed):
    return _partitions(pop,protocol,seed,5,pop['allowed'],np.arange(len(pop['genes'])),np.arange(len(pop['diseases'])))


def check_split(pop,s,scope):
    a,b=s['train_mask'],s['test_mask'];p=pop['positive']
    if a.dtype!=bool or b.dtype!=bool or a.shape!=p.shape or b.shape!=p.shape:raise ValueError('Invalid mask')
    if (a&b).any() or ((a|b)&~scope).any() or ((a|b)&~pop['allowed']).any():raise ValueError('Forbidden/overlapping pairs')
    if not a.any() or not b.any() or not p[a].any() or p[a].all():raise ValueError('Degenerate train/evaluation scope')
    tl,td,el,ed=(s[k] for k in ['train_lnc','train_dis','eval_lnc','eval_dis'])
    if s['protocol'] in ['both','lncRNA']:
        if set(pop['groups'][tl])&set(pop['groups'][el]) or a[el].any():raise ValueError('Gene group leakage')
    if s['protocol'] in ['both','disease']:
        if set(td)&set(ed) or a[:,ed].any():raise ValueError('Disease leakage')
    expected=np.zeros_like(p);expected[np.ix_(el,ed)]=True
    if (b&~expected).any():raise ValueError('Wrong evaluation block')


@dataclass(frozen=True)
class SafeTrainingView:
    y:np.ndarray
    mask:np.ndarray
    identity:str


def training_view(pop,labels,split,loss_exclusion=None):
    check_split(pop,split,pop['allowed'])
    labels=np.asarray(labels)
    if labels.shape!=pop['positive'].shape:raise ValueError('Labels shape')
    mask=split['train_mask'].copy()
    if loss_exclusion is not None:
        e=np.asarray(loss_exclusion)
        if e.dtype!=bool or e.shape!=mask.shape or (e&~mask).any() or (e&pop['positive']).any():
            raise ValueError('HCE can exclude only permitted training U')
        mask&=~e
    if not np.isfinite(labels[mask]).all() or not np.isin(labels[mask],[0,1]).all():raise ValueError('Bad training labels')
    # Never validate/read held-out labels numerically; NaN poison remains unreachable.
    y=np.where(mask,labels,0).astype(np.float64)
    if not y[mask].any() or y[mask].all():raise ValueError('Training must contain P and U')
    y.setflags(write=False);mask.setflags(write=False)
    return SafeTrainingView(y,mask,fingerprint(y)+':'+fingerprint(mask))

