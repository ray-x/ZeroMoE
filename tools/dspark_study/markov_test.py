import glob, sys, numpy as np, torch
sys.path.insert(0, '.')
from draft import Draft
from study import load_dump
pos, tok, feat = load_dump('../../build_mtp_results/2026-11-08-dspark-record-v108/dspark_dump.bin')
dr = Draft(sys.argv[1], sorted(glob.glob('/home/ray/vllm-workspace/DeepSeek-V41-Flash/GSQ-RCO-IQ2_XXS/*IQ2_XXS-0000?-of-00006.gguf')))
dr.hc_own = False
fg = torch.from_numpy(feat).cuda(); pg = torch.from_numpy(pos.astype(np.int64)).cuda()
inj = dr.inject(fg, pg); B = dr.block
base = np.zeros(B); chain = np.zeros(B); forced = np.zeros(B); top10 = np.zeros(B); cnt = 0
for i in range(440, 690, 6):
    lo = i - dr.swa
    ik = [x[lo:i] for x in inj]; ipos = pg[lo:i]
    anchor = int(tok[i]); truth = tok[i + 1:i + 1 + B]
    hidden, logits = dr.forward_block([anchor] + [dr.mask_id] * (B - 1), int(pos[i]), ik, ipos)
    for k in range(B):
        base[k] += int(logits[k].argmax()) == truth[k]
        top10[k] += int(truth[k]) in logits[k].topk(10).indices.tolist()
    toks, _ = dr.draft_tokens(hidden, logits, anchor)
    for k in range(B): chain[k] += toks[k] == truth[k]
    prev = anchor                      # teacher-forced Markov: previous token = the TRUE previous token
    for k in range(B):
        w1 = dr.mk1[prev]; col = logits[k] + dr.mk2 @ w1
        forced[k] += int(col.argmax()) == truth[k]
        prev = int(truth[k])
    cnt += 1
r = lambda a: (a / cnt).round(2).tolist()
print('base logits only         ', r(base)); print('base top-10 contains true', r(top10))
print('Markov chain (argmax)    ', r(chain)); print('Markov, true prev token  ', r(forced))
