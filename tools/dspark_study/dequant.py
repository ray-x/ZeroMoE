"""GPU (torch) dequantizers for the GGML K-quants used by the DSpark draft and the DeepSeek target.

Layouts follow ggml-quants.c (pinned llama.cpp 8baabd53). Each function takes the raw bytes of
`nblocks` consecutive blocks as a uint8 tensor [..., nblocks * BYTES] and returns float32
[..., nblocks * 256]. Validated against gguf-py's numpy dequantizers in check_dequant().
"""
import numpy as np
import torch

QK_K = 256


def _f16(b):  # uint8 [..., 2] -> float32 [...]
    return b.contiguous().view(torch.float16).to(torch.float32).squeeze(-1)


def dequant_q2_k(raw):
    lead = raw.shape[:-1]
    x = raw.reshape(-1, 84)
    scales, qs = x[:, :16], x[:, 16:80]
    d = _f16(x[:, 80:82]).unsqueeze(1)
    dmin = _f16(x[:, 82:84]).unsqueeze(1)
    out = torch.empty(x.shape[0], 256, device=x.device)
    for half in range(2):            # n = 0, 128
        q = qs[:, half * 32:(half + 1) * 32]
        for j in range(4):           # shift 0,2,4,6
            shift = 2 * j
            for g in range(2):       # groups of 16
                sc = scales[:, half * 8 + j * 2 + g].to(torch.int32)
                dl = d[:, 0] * (sc & 0xF).to(torch.float32)
                ml = dmin[:, 0] * (sc >> 4).to(torch.float32)
                v = ((q[:, g * 16:(g + 1) * 16].to(torch.int32) >> shift) & 3).to(torch.float32)
                base = half * 128 + j * 32 + g * 16
                out[:, base:base + 16] = dl.unsqueeze(1) * v - ml.unsqueeze(1)
    return out.reshape(*lead, -1)


def _scale_min_k4(scales, j):  # scales [N,12] uint8 -> (sc, m) float32 [N]
    s = scales.to(torch.int32)
    if j < 4:
        sc = s[:, j] & 63
        m = s[:, j + 4] & 63
    else:
        sc = (s[:, j + 4] & 0xF) | ((s[:, j - 4] >> 6) << 4)
        m = (s[:, j + 4] >> 4) | ((s[:, j] >> 6) << 4)
    return sc.to(torch.float32), m.to(torch.float32)


def dequant_q4_k(raw):
    lead = raw.shape[:-1]
    x = raw.reshape(-1, 144)
    d = _f16(x[:, 0:2])
    dmin = _f16(x[:, 2:4])
    scales, qs = x[:, 4:16], x[:, 16:144]
    out = torch.empty(x.shape[0], 256, device=x.device)
    for it in range(4):
        q = qs[:, it * 32:(it + 1) * 32].to(torch.int32)
        sc1, m1 = _scale_min_k4(scales, it * 2)
        sc2, m2 = _scale_min_k4(scales, it * 2 + 1)
        out[:, it * 64:it * 64 + 32] = (d * sc1).unsqueeze(1) * (q & 0xF).to(torch.float32) - (dmin * m1).unsqueeze(1)
        out[:, it * 64 + 32:it * 64 + 64] = (d * sc2).unsqueeze(1) * (q >> 4).to(torch.float32) - (dmin * m2).unsqueeze(1)
    return out.reshape(*lead, -1)


def dequant_q5_k(raw):
    lead = raw.shape[:-1]
    x = raw.reshape(-1, 176)
    d = _f16(x[:, 0:2])
    dmin = _f16(x[:, 2:4])
    scales, qh, qs = x[:, 4:16], x[:, 16:48].to(torch.int32), x[:, 48:176].to(torch.int32)
    out = torch.empty(x.shape[0], 256, device=x.device)
    for it in range(4):
        q = qs[:, it * 32:(it + 1) * 32]
        u1, u2 = 1 << (2 * it), 2 << (2 * it)
        sc1, m1 = _scale_min_k4(scales, it * 2)
        sc2, m2 = _scale_min_k4(scales, it * 2 + 1)
        v1 = (q & 0xF) + ((qh & u1) != 0).to(torch.int32) * 16
        v2 = (q >> 4) + ((qh & u2) != 0).to(torch.int32) * 16
        out[:, it * 64:it * 64 + 32] = (d * sc1).unsqueeze(1) * v1.to(torch.float32) - (dmin * m1).unsqueeze(1)
        out[:, it * 64 + 32:it * 64 + 64] = (d * sc2).unsqueeze(1) * v2.to(torch.float32) - (dmin * m2).unsqueeze(1)
    return out.reshape(*lead, -1)


_MXFP4 = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=torch.float32)


def dequant_mxfp4(raw):
    """MXFP4: blocks of 32 values = 1 byte E8M0 exponent + 16 bytes of nibbles (low nibbles first 16, high next 16)."""
    lead = raw.shape[:-1]
    x = raw.reshape(-1, 17)
    e = x[:, 0].to(torch.int32)
    # GGML_E8M0_TO_FP32_HALF: 2^(e-128)
    d = torch.pow(2.0, (e - 128).to(torch.float32))
    q = x[:, 1:].to(torch.int64)
    tbl = _MXFP4.to(raw.device)
    lo, hi = tbl[q & 0xF], tbl[q >> 4]
    out = torch.cat([lo, hi], dim=1) * d.unsqueeze(1)
    return out.reshape(*lead, -1)


BYTES = {"Q2_K": 84, "Q4_K": 144, "Q5_K": 176}
FUNCS = {"Q2_K": dequant_q2_k, "Q4_K": dequant_q4_k, "Q5_K": dequant_q5_k}
BLOCK = {"Q2_K": 256, "Q4_K": 256, "Q5_K": 256, "MXFP4": 32}
BYTES["MXFP4"] = 17
FUNCS["MXFP4"] = dequant_mxfp4


def check_dequant(device="cuda"):
    """Compare against gguf-py's numpy reference on random valid blocks."""
    import gguf
    from gguf.quants import dequantize
    rng = np.random.default_rng(0)
    for name, qt in (("Q2_K", gguf.GGMLQuantizationType.Q2_K), ("Q4_K", gguf.GGMLQuantizationType.Q4_K),
                     ("Q5_K", gguf.GGMLQuantizationType.Q5_K), ("MXFP4", gguf.GGMLQuantizationType.MXFP4)):
        nb = 64
        raw = rng.integers(0, 256, size=(8, nb * BYTES[name]), dtype=np.uint8)
        if name == "MXFP4":
            for r in range(8):
                for b in range(nb):
                    raw[r, b * 17] = rng.integers(110, 130)
        # keep the fp16 scales finite and small
        for r in range(8 if name != "MXFP4" else 0):
            for b in range(nb):
                o = b * BYTES[name] + (80 if name == "Q2_K" else 0)
                raw[r, o:o + 2] = np.frombuffer(np.float16(rng.uniform(0.001, 0.05)).tobytes(), np.uint8)
                raw[r, o + 2:o + 4] = np.frombuffer(np.float16(rng.uniform(0.0, 0.05)).tobytes(), np.uint8)
        ref = dequantize(raw, qt)
        got = FUNCS[name](torch.from_numpy(raw).to(device)).cpu().numpy()
        err = np.abs(ref - got).max()
        print(f"{name}: max|torch - gguf-py| = {err:.3e} (|ref| max {np.abs(ref).max():.3e})")
        assert err <= 1e-4 * max(1.0, np.abs(ref).max()), name


if __name__ == "__main__":
    check_dequant()
