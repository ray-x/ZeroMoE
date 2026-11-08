import glob, sys, numpy as np, torch
sys.path.insert(0, '.')
from draft import Draft
from study import load_dump
pos, tok, feat = load_dump('../../build_mtp_results/2026-11-08-dspark-record-v108/dspark_dump.bin')
dr = Draft(sys.argv[1], sorted(glob.glob('/home/ray/vllm-workspace/DeepSeek-V41-Flash/GSQ-RCO-IQ2_XXS/*IQ2_XXS-0000?-of-00006.gguf')))
dr.hc_own = False
fg = torch.from_numpy(feat).cuda(); pg = torch.from_numpy(pos.astype(np.int64)).cuda()
B = dr.block
def run(label, label_shift=0, include_anchor=False, block_shift=0, n=40, stride=6):
    inj = dr.inject(fg, pg + label_shift)
    hit = np.zeros(B); cnt = 0
    for i in range(440, 690, stride):
        if cnt >= n: break
        hi = i + 1 if include_anchor else i
        lo = hi - dr.swa
        ik = [x[lo:hi] for x in inj]; ipos = pg[lo:hi] + label_shift
        anchor = int(tok[i])
        hidden, logits = dr.forward_block([anchor] + [dr.mask_id] * (B - 1), int(pos[i]) + block_shift, ik, ipos)
        toks, _ = dr.draft_tokens(hidden, logits, anchor)
        for k in range(B): hit[k] += int(toks[k] == tok[i + 1 + k])
        cnt += 1
    print(f'{label:34s}', (hit / cnt).round(2).tolist(), flush=True)
run('baseline')
run('feature labels +1', label_shift=1)
run('feature labels -1', label_shift=-1)
run('include anchor features', include_anchor=True)
run('block positions +1', block_shift=1)
run('block positions -1', block_shift=-1)
