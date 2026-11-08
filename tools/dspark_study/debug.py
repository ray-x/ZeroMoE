import glob, sys, numpy as np, torch
sys.path.insert(0, '.')
from draft import Draft
from study import load_dump
pos, tok, feat = load_dump('../../build_mtp_results/2026-11-08-dspark-record-v108/dspark_dump.bin')
dr = Draft(sys.argv[1] if len(sys.argv) > 1 else '/home/ray/vllm-workspace/DeepSeek-V41-Flash/Lucebox-DSpark-draft-Q2K-Q4K.dflash.sp.gguf',
           sorted(glob.glob('/home/ray/vllm-workspace/DeepSeek-V41-Flash/GSQ-RCO-IQ2_XXS/*IQ2_XXS-0000?-of-00006.gguf')))
fg = torch.from_numpy(feat).cuda(); pg = torch.from_numpy(pos.astype(np.int64)).cuda()
inj = dr.inject(fg, pg)
B = dr.block
def run(label, hc_own=False, inj_shift=0, n=40, stride=12):
    dr.hc_own = hc_own
    hits = {d: np.zeros(B) for d in (-1, 0, 1, 2)}; cnt = 0
    for i in range(440, 690, stride):
        if cnt >= n: break
        lo = i - dr.swa - inj_shift; hi = i - inj_shift
        ik = [x[lo:hi] for x in inj]; ipos = pg[lo:hi]
        anchor = int(tok[i])
        hidden, logits = dr.forward_block([anchor] + [dr.mask_id] * (B - 1), int(pos[i]), ik, ipos)
        toks, _ = dr.draft_tokens(hidden, logits, anchor)
        for d in hits:
            for k in range(B):
                j = i + 1 + k + d
                if 0 <= j < len(tok): hits[d][k] += int(toks[k] == tok[j])
        cnt += 1
    print(label, {d: (hits[d] / cnt).round(2).tolist() for d in hits}, flush=True)



def ablate(label, mode, n=40, stride=6):
    hit = np.zeros(B); cnt = 0; ent = []; top = []
    for i in range(440, 690, stride):
        if cnt >= n: break
        lo = i - dr.swa
        if mode == 'none':
            ik = [x[lo:lo] for x in inj]; ipos = pg[lo:lo]
        elif mode == 'shuffle':
            perm = torch.randperm(dr.swa, device='cuda')
            ik = [x[lo:i][perm] for x in inj]; ipos = pg[lo:i]
        elif mode == 'old':   # features from 400 positions earlier but correct pos labels
            ik = [x[lo-200:i-200] for x in inj]; ipos = pg[lo:i]
        else:
            ik = [x[lo:i] for x in inj]; ipos = pg[lo:i]
        anchor = int(tok[i])
        hidden, logits = dr.forward_block([anchor] + [dr.mask_id] * (B - 1), int(pos[i]), ik, ipos)
        toks, _ = dr.draft_tokens(hidden, logits, anchor)
        p = torch.softmax(logits[0], -1); top.append(float(p.max())); ent.append(float(-(p * torch.log(p + 1e-12)).sum()))
        for k in range(B): hit[k] += int(toks[k] == tok[i + 1 + k])
        cnt += 1
    print(label, (hit / cnt).round(2).tolist(), 'slot0 top-prob mean %.2f entropy %.2f' % (np.mean(top), np.mean(ent)), flush=True)
def hc(own):
    dr.hc_own = own
for own in (False, True):
    dr.hc_own = own
    ablate('full context hc_own=%s' % own, 'full')
    dr.hc_own = False
ablate('full context', 'full')
ablate('NO context', 'none')
ablate('shuffled context', 'shuffle')
ablate('stale features', 'old')
