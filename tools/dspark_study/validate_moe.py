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
for i in range(xs.shape[0]):
    ids = torch.topk(sel[i], 6).indices
    w = probs[i, ids]; wn = w / w.sum()
    routed = torch.zeros(5120)
    for e, we in zip(ids.tolist(), wn):
        g = Wslice('blk.1.ffn_gate_exps.weight', e); u = Wslice('blk.1.ffn_up_exps.weight', e); d = Wslice('blk.1.ffn_down_exps.weight', e)
        routed += we * (swi(g @ xn[i], u @ xn[i]) @ d.T)
    ref = torch.from_numpy(moe_out[100 + i])
    # solve ref ~ a*routed + shared
    r = ref - shared[i]
    a = float((r @ routed) / (routed @ routed))
    cos = float(torch.nn.functional.cosine_similarity(a * routed + shared[i], ref, dim=0))
    print(i, "ids", ids.tolist(), "a=%.4f cos=%.5f" % (a, cos), "|routed|=%.3f |shared|=%.3f |ref|=%.3f |ref-shared|=%.3f" % (routed.norm(), shared[i].norm(), ref.norm(), r.norm()))
