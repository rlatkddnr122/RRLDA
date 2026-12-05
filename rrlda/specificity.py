import statistics as st
import numpy as np
from scipy.stats import spearmanr

def ranks(pop, split, scores):
    mask = split["test_mask"]
    cols = np.flatnonzero(mask.any(0))
    ix = np.flatnonzero(mask[:,cols[0]])
    tie = np.empty(len(pop["genes"]),int)
    tie[np.random.default_rng(np.random.SeedSequence([split["seed"],split["fold"],947])).permutation(len(tie))]=np.arange(len(tie))
    # In cold splits different diseases can have different forbidden pairs.
    jaccard, overlap, rho = [], [], []
    for i,d in enumerate(cols):
        for c in cols[:i]:
            ix = np.flatnonzero(mask[:,d]&mask[:,c])
            if not len(ix): continue
            v,w = scores[ix,d],scores[ix,c]
            ka=set(np.lexsort((tie[ix],-v))[:20])
            kb=set(np.lexsort((tie[ix],-w))[:20])
            overlap.append(len(ka&kb)/len(ka))
            jaccard.append(len(ka&kb)/len(ka|kb))
            if np.ptp(v)>0 and np.ptp(w)>0: rho.append(float(spearmanr(v,w).statistic))
    return dict(pairs=len(jaccard),jaccard=st.mean(jaccard),overlap=st.mean(overlap),spearman=st.mean(rho))

