import glob, sys, numpy as np, torch
sys.path.insert(0, '.')
from draft import Draft, rms
from study import load_dump
pos, tok, feat = load_dump('../../build_mtp_results/2026-11-08-dspark-record-v108/dspark_dump.bin')
dr = Draft('/home/ray/vllm-workspace/DeepSeek-V41-Flash/Lucebox-DSpark-draft-Q2K-Q4K.dflash.sp.gguf',
           sorted(glob.glob('/home/ray/vllm-workspace/DeepSeek-V41-Flash/GSQ-RCO-IQ2_XXS/*IQ2_XXS-0000?-of-00006.gguf')))
fg = torch.from_numpy(feat).cuda(); pg = torch.from_numpy(pos.astype(np.int64)).cuda()
inj = dr.inject(fg, pg)
i = 500; lo = i - 128
T = 5
print('target feature norms', fg[i].reshape(3, -1).norm(dim=1).tolist())
g = rms(fg[lo:i] @ dr.fc.T, None, dr.eps) * dr.enc_norm
print('enc out rms per-elem', float(g.pow(2).mean().sqrt()), ' enc_norm weight mean', float(dr.enc_norm.mean()))
for il, L in enumerate(dr.layers):
    print('stage', il, 'inj k rms', float(inj[il][lo:i].pow(2).mean().sqrt()), 'kv_norm w mean', float(L['attn_kv_a_norm'].mean()),
          'q_a_norm', float(L['attn_q_a_norm'].mean()), 'attn_norm', float(L['attn_norm'].mean()), 'ffn_norm', float(L['ffn_norm'].mean()),
          'sinks', L['attn_sinks'][:4].tolist())
    print('   hc_attn scale', L['hc_attn_scale'].tolist(), 'base', L['hc_attn_base'][:8].tolist())
# trace one forward
tokens = [int(tok[i])] + [dr.mask_id] * 4
x = dr.embed(tokens); print('embed rms', float(x.pow(2).mean().sqrt()))
res = x[:, None, :].repeat(1, dr.hc, 1)
carry = torch.zeros(T, dr.hc, device='cuda'); carry[:, 0] = 1
posn = torch.arange(int(pos[i]), int(pos[i]) + T, device='cuda')
for il, L in enumerate(dr.layers):
    cur, post, comb, pre_a = dr.hc_mix(res, L["hc_attn_fn"], L["hc_attn_scale"], L["hc_attn_base"], carry)
    print(f'stage {il} pre', pre_a[0].tolist(), 'post', post[0].tolist(), 'comb rowsum', comb[0].sum(0).tolist(), 'colsum', comb[0].sum(1).tolist())
    cur = rms(cur, None, dr.eps) * L["attn_norm"]
    attn = dr.attention(L, cur, posn, inj[il][lo:i], pg[lo:i])
    print('   attn out rms', float(attn.pow(2).mean().sqrt()), 'cur rms', float(cur.pow(2).mean().sqrt()))
    res = dr.hc_post(attn, res, post, comb)
    print('   res rms after attn', float(res.pow(2).mean().sqrt()))
    cur, post, comb, pre_f = dr.hc_mix(res, L["hc_ffn_fn"], L["hc_ffn_scale"], L["hc_ffn_base"], pre_a)
    cur = rms(cur, None, dr.eps) * L["ffn_norm"]
    moe = dr.moe(il, L, cur); sh = dr.shared(L, cur)
    print('   moe rms', float(moe.pow(2).mean().sqrt()), 'shared rms', float(sh.pow(2).mean().sqrt()))
    res = dr.hc_post(moe + sh, res, post, comb)
    print('   res rms after ffn', float(res.pow(2).mean().sqrt()))
    carry = pre_f
