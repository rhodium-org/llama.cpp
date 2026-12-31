"""MLP inputs, and queries, keys and values of a long conversation, from the real model.
usage: capture.py model_dir tokens.txt [line=0]   each line of tokens.txt: count, then token ids (as for llama-attn-cut)"""
import os, sys, torch, numpy as np, transformers.models.qwen2.modeling_qwen2 as Q; from transformers import AutoModelForCausalLM
torch.set_num_threads(4); os.makedirs("d", exist_ok=True); L = [3, 10, 17, 24]
m = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.float32).eval(); X = {}; A = {}
ids = torch.tensor([[int(t) for t in open(sys.argv[2]).read().split("\n")[int(sys.argv[3]) if len(sys.argv) > 3 else 0].split()[1:]]])
from transformers import DynamicCache
c = DynamicCache()
with torch.no_grad():
    for i in range(0, ids.shape[1] - 1, 512): m.model(ids[:, i:min(i + 512, ids.shape[1] - 1)], past_key_values=c)
    for l in L:
        for p in ("gate_proj", "up_proj", "down_proj"): getattr(m.model.layers[l].mlp, p).register_forward_pre_hook(lambda mod, a, k=f"{l}.{p}": X.__setitem__(k, a[0][0, -1].numpy().copy()))
    rot = Q.apply_rotary_pos_emb
    calls = []
    def spy(q, k, *a, **kw): r = rot(q, k, *a, **kw); calls.append(r[0][0, :, -1].numpy().copy()); return r
    Q.apply_rotary_pos_emb = spy; m.model(ids[:, -1:], past_key_values=c)
np.savez("d/x.npz", **X); n = ids.shape[1]
for l in L:
    k, v = (c.layers[l].keys, c.layers[l].values); assert k.shape[2] == n
    k[0].numpy().astype(np.float16).tofile(f"d/{l}.k"); v[0].numpy().astype(np.float16).tofile(f"d/{l}.v"); calls[l].astype(np.float32).tofile(f"d/{l}.q")
print("cells", n, k.shape, calls[0].shape)
