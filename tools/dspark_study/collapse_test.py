import glob, sys, numpy as np, torch
sys.path.insert(0, '.')
from draft import Draft, rms
from study import load_dump
pos, tok, feat = load_dump('../../build_mtp_results/2026-11-08-dspark-record-v108/dspark_dump.bin')
dr = Draft(sys.argv[1], sorted(glob.glob('/home/ray/vllm-workspace/DeepSeek-V41-Flash/GSQ-RCO-IQ2_XXS/*IQ2_XXS-0000?-of-00006.gguf')))
dr.hc_own = False
fg = torch.from_numpy(feat).cuda(); pg = torch.from_numpy(pos.astype(np.int64)).cuda()
inj = dr.inject(fg, pg)
H, tops = [], []
for i in range(440, 690, 25):
    lo = i - dr.swa
    hidden, logits = dr.forward_block([int(tok[i])] + [dr.mask_id] * 4, int(pos[i]), [x[lo:i] for x in inj], pg[lo:i])
    H.append(hidden[0]); tops.append(logits[0].topk(3).indices.tolist())
H = torch.stack(H); Hn = H / H.norm(dim=1, keepdim=True)
cos = Hn @ Hn.T
print('slot0 hidden cos-sim across steps: mean offdiag %.3f' % float((cos.sum() - cos.shape[0]) / (cos.numel() - cos.shape[0])))
print('slot0 hidden norm', H.norm(dim=1).mean().item())
print('top-3 tokens per step:', tops)
# mean-removed similarity: how much of the hidden is a shared constant vector
Hc = H - H.mean(0, keepdim=True); print('norm of mean vector %.2f vs centered %.2f' % (H.mean(0).norm().item(), Hc.norm(dim=1).mean().item()))
