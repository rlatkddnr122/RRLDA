"""One primary disease-macro AP definition across all four protocols.

U denotes permitted, unreported controls, never biological negatives.
Evaluation labels are read only here, after scores have been generated.
"""
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score


def binary(labels,scores):
    p=int(labels.sum());n=len(labels)
    return dict(AP=float(average_precision_score(labels,scores)) if p else 0.,
                AUROC=float(roc_auc_score(labels,scores)) if 0<p<n else None)


def control_draws(pop,split,ratio,draw):
    if ratio not in [1,5,10] or type(draw) is not int or not 0<=draw<10:raise ValueError('Fixed evaluation sampling specification')
    mask=split['test_mask'];p=pop['positive']
    if (mask&~pop['allowed']).any():raise ValueError('Forbidden evaluation candidate')
    pos=np.flatnonzero(mask&p);neg=np.flatnonzero(mask&~p)
    gen=np.random.default_rng(np.random.SeedSequence([split['seed'],split['fold'],991,draw]))
    take=gen.permutation(neg)[:min(ratio*len(pos),len(neg))]
    return pos,take


def evaluate(pop,split,scores,ratios=True):
    scores=np.asarray(scores);p=pop['positive'];mask=split['test_mask']
    if scores.shape!=p.shape or mask.shape!=p.shape or mask.dtype!=bool or not mask.any():raise ValueError('Evaluation axes/mask')
    if (mask&~pop['allowed']).any() or not np.isfinite(scores[mask]).all():raise ValueError('Unsafe/nonfinite evaluation')
    # Seeded tie policy is shared across arms; no hash/model-dependent randomness.
    tie=np.empty(len(pop['genes']),int)
    tie[np.random.default_rng(np.random.SeedSequence([split['seed'],split['fold'],947])).permutation(len(tie))]=np.arange(len(tie))
    rows=[]
    for j in np.flatnonzero(mask.any(0)):
        ix=np.flatnonzero(mask[:,j]);y=p[ix,j];s=scores[ix,j]
        positives=int(y.sum());unobserved=len(y)-positives
        order=np.lexsort((tie[ix],-s));r=dict(disease_id=pop['diseases'][j],n_candidates=len(ix),
            n_positive=positives,n_unobserved=unobserved,primary_eligible=bool(positives and unobserved),**binary(y,s))
        for k in [10,20]:
            kk=min(k,len(y));hits=int(y[order[:kk]].sum())
            r[f'P@{k}']=hits/kk;r[f'R@{k}']=hits/positives if positives else None
        kk=min(20,len(y));discount=1/np.log2(np.arange(kk)+2)
        ideal=float(discount[:min(positives,kk)].sum())
        r['NDCG@20']=float(y[order[:kk]]@discount)/ideal if ideal else None
        rows.append(r)
    eligible=[r for r in rows if r['primary_eligible']]
    sampled={}
    if ratios:
        for ratio in [1,5,10]:
            sampled[str(ratio)]=[]
            for draw in range(10):
                pos,neg=control_draws(pop,split,ratio,draw);ids=np.r_[pos,neg]
                sampled[str(ratio)].append(dict(draw=draw,positive=len(pos),unobserved=len(neg),
                    actual_ratio=len(neg)/len(pos) if len(pos) else None,
                    **binary(p.ravel()[ids],scores.ravel()[ids])))
    return dict(primary_disease_macro_AP=float(np.mean([r['AP'] for r in eligible])) if eligible else None,
        all_query_disease_macro_AP_zero_positive_as_zero=float(np.mean([r['AP'] for r in rows])),
        pooled=binary(p[mask],scores[mask]),queries=rows,sampled_pooled=sampled,
        counts=dict(candidates=int(mask.sum()),positive=int(p[mask].sum()),
            unobserved=int((mask&~p).sum()),queries=len(rows),primary_eligible_queries=len(eligible),
            zero_positive_queries=sum(r['n_positive']==0 for r in rows),
            no_control_queries=sum(r['n_unobserved']==0 for r in rows)),
        primary_axis='disease_in_every_protocol',
        caveat='Primary eligible queries require at least one observed positive and one allowed U; U are not biological negatives')
