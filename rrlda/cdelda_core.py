import json
import hashlib
HP = dict(latent=128, hidden=256, head_lr=1e-3, adapter_lr=5e-4,
          weight_decay=1e-3, head_dropout=.2, updates=500,
          lora_r=8, lora_alpha=16, lora_dropout=.05, max_length=75,
          text_batch_size=16)

def canonical(v):
    return json.dumps(v, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()

def digest(v):
    return hashlib.sha256(canonical(v)).hexdigest()

