"""Validate the torch MoE/shared-expert code against ZeroMoE's verified target layer-1 prefill trace (CPU only)."""
import glob, sys
import numpy as np, torch
sys.path.insert(0, '/home/ray/Projects/llama.cpp/gguf-py')
from gguf import GGUFReader
from gguf.quants import dequantize

TR = '/home/ray/Projects/ZeroMoE/.worktrees/deepseek-v41-continuation/build_mtp_results/2026-11-05-47ef7b3-deepseek41-cpu-fullresident-grouped-v51/trace-cpu-1/'
def ld(name, shape):
    return np.fromfile(TR + name, dtype=np.float32).reshape(shape)
S = 959
x_in = ld('l01-p0-hc-ffn-pre-seq.f32', (S, 5120))
moe_out = ld('l01-p0-moe-out-seq.f32', (S, 5120))
probs_ref = ld('l01-p0-router-probs-seq.f32', (S, 384))
sel_ref = ld('l01-p0-router-select-scores-seq.f32', (S, 384))
ids_ref = ld('l01-p0-route-ids-seq.f32', (S, 6)) if False else None
shards = sorted(glob.glob('/home/ray/vllm-workspace/DeepSeek-V41-Flash/GSQ-RCO-IQ2_XXS/*IQ2_XXS-0000?-of-00006.gguf'))
T = {}
for sp in shards:
    for t in GGUFReader(sp).tensors:
        if t.name.startswith('blk.1.') : T[t.name] = t
print({k: (v.tensor_type.name, list(map(int, v.shape))) for k, v in T.items() if 'ffn' in k or 'exp_probs' in k})
def W(n):
    t = T[n]; return torch.from_numpy(dequantize(t.data, t.tensor_type).astype(np.float32))
eps = 1e-20
norm_w = W('blk.1.ffn_norm.weight'); gate_inp = W('blk.1.ffn_gate_inp.weight')
bias = W('blk.1.exp_probs_b.bias') if 'blk.1.exp_probs_b.bias' in T else None
print('gate_inp', gate_inp.shape, 'bias', None if bias is None else bias.shape)
xs = torch.from_numpy(x_in[100:104])
xn = xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + eps) * norm_w
logits = xn @ gate_inp.T
probs = torch.sqrt(torch.nn.functional.softplus(logits))
print('router probs max abs diff vs trace:', float((probs - torch.from_numpy(probs_ref[100:104])).abs().max()), ' ref max', float(probs_ref[100:104].max()))
if bias is not None:
    sel = probs + bias
    print('select scores max abs diff:', float((sel - torch.from_numpy(sel_ref[100:104])).abs().max()))

# ---- routed + shared experts ----
def Wslice(n, e=None):
    t = T[n]; d = t.data if e is None else t.data[e]
    return torch.from_numpy(dequantize(np.ascontiguousarray(d), t.tensor_type).astype(np.float32))
sg, su, sd = W('blk.1.ffn_gate_shexp.weight'), W('blk.1.ffn_up_shexp.weight'), W('blk.1.ffn_down_shexp.weight')
print('shexp shapes', sg.shape, su.shape, sd.shape)
silu = torch.nn.functional.silu
LIM = None
def swi(g, u): return silu(g) * u
shared = (swi(xn @ sg.T, xn @ su.T)) @ sd.T
sel = probs + bias

route_w = np.fromfile(TR+'l01-p0-route-weights-seq.f32',dtype=np.float32).reshape(S,6)
route_i = np.fromfile(TR+'l01-p0-route-ids-seq.f32',dtype=np.float32).reshape(S,6).astype(int)
for i in range(xs.shape[0]):
    ids = route_i[100+i]; w = torch.from_numpy(route_w[100+i])
    cols = []
    for e, we in zip(ids.tolist(), w):
        g = Wslice('blk.1.ffn_gate_exps.weight', e); u = Wslice('blk.1.ffn_up_exps.weight', e); d = Wslice('blk.1.ffn_down_exps.weight', e)
        cols.append(we * (swi(g @ xn[i], u @ xn[i]) @ d.T))
    C = torch.stack(cols, 1)
    r = torch.from_numpy(moe_out[100+i]) - shared[i]
    coef = torch.linalg.lstsq(C, r[:, None]).solution[:, 0]
    print(i, 'coef per expert', [round(float(c), 3) for c in coef], '|r|=%.3f resid=%.3f' % (r.norm(), (C @ coef - r).norm()))
