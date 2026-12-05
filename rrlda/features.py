import numpy as np

def l2(x):
    x = np.asarray(x, np.float64)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x), where=n > 0).astype(np.float32)


def disease_features(data, train_dis, multiview=False):
    if not multiview:
        return data["disease_emb"].copy()
    w = data["disease_semsim"].copy()
    held = np.setdiff1d(np.arange(len(w)), train_dis)
    w[:, held] = 0
    return np.concatenate([data["disease_emb"], l2(w), l2(data["disease_dag"])], axis=1)

