import torch
from torch import nn

class ViewEncoder(nn.Module):
    def __init__(self, widths, cfg):
        super().__init__()
        self.widths = widths
        dim = cfg['token_dim']
        self.tokens = nn.ModuleList(nn.Linear(w, dim) for w in widths)
        self.view_type = nn.Parameter(torch.empty(1, len(widths), dim))
        nn.init.normal_(self.view_type, std=0.02)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(dim, cfg['heads'], cfg['ffn_dim'],
                                       cfg['dropout'], activation='gelu',
                                       batch_first=True, norm_first=True)
            for _ in range(cfg['encoder_layers']))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        parts = x.split(self.widths, dim=-1)
        z = torch.stack([layer(p) for layer, p in zip(self.tokens, parts)], 1)
        z = z + self.view_type
        for block in self.blocks:
            z = block(z)
        return self.norm(z).flatten(1)


class Predictor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        widths = cfg['predictor_widths']
        layers = []
        for i, (a, b) in enumerate(zip(widths[:-1], widths[1:])):
            layers.append(nn.Linear(a, b))
            if i < len(widths) - 2:
                layers.extend([nn.GELU(), nn.Dropout(cfg['dropout'])])
        self.net = nn.Sequential(*layers)

    def forward(self, h, c):
        return self.net(torch.cat([h, c], -1)).squeeze(-1)


class PairModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.lnc = ViewEncoder([640, 8, 54], cfg)
        self.disease = ViewEncoder([768, 220, 8], cfg)
        self.predictor = Predictor(cfg)

    def forward(self, x, d, pairs):
        # Encode each sampled node once; reuse it across its pairs.
        il, ml = torch.unique(pairs[:, 0], return_inverse=True)
        jd, md = torch.unique(pairs[:, 1], return_inverse=True)
        return self.predictor(self.lnc(x[il])[ml], self.disease(d[jd])[md])

