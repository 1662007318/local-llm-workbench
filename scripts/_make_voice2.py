# -*- coding: utf-8 -*-
"""重做御姐参考音频：降基频的同时把共振峰一起搬，避免"变声器感" """
import os, sys, time, wave
import numpy as np
import scipy.interpolate as si

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COSY_REPO = os.path.join(BASE, 'CosyVoice-main')
MODEL_DIR = os.path.join(BASE, 'models', 'CosyVoice2-0.5B')
VOICE_DIR = os.path.join(BASE, 'models', 'voice')
os.makedirs(VOICE_DIR, exist_ok=True)
sys.path.insert(0, COSY_REPO)
sys.path.insert(0, os.path.join(COSY_REPO, 'third_party', 'Matcha-TTS'))

import torch
import pyworld as pw
from cosyvoice.cli.cosyvoice import CosyVoice2

SR = 24000
REF_TEXT = '这事儿我早就料到了，你急也没用。'
INS = 'You are a helpful assistant. 用低沉、成熟、略带沙哑的女性嗓音，语速偏慢，语气疏离。<|endofprompt|>'


def to_wav(path, a, sr=SR):
    a = np.clip(np.asarray(a, np.float32), -1, 1)
    with wave.open(path, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((a * 32767).astype('<i2').tobytes())


def f0s(a, sr=SR):
    x = np.asarray(a, np.float64)
    f0, t = pw.harvest(x, sr, f0_floor=50, f0_ceil=500, frame_period=5.0)
    v = f0[f0 > 0]
    return (round(float(np.mean(v))), round(float(np.median(v)))) if v.size else (0, 0)


def np_of(t):
    return t.detach().cpu().numpy().reshape(-1) if isinstance(t, torch.Tensor) else np.asarray(t).reshape(-1)


def shift(a, sr, semitones, formant_ratio=None):
    """
    formant_ratio=None  : 只降基频（旧做法，像变声器）
    formant_ratio=r     : 频谱包络沿频率轴缩放 r 倍（r<1 共振峰下移 = 真的低沉）
    """
    x = np.asarray(a, np.float64)
    f0, t = pw.harvest(x, sr, f0_floor=50, f0_ceil=500, frame_period=5.0)
    sp = pw.cheaptrick(x, f0, t, sr)
    ap = pw.d4c(x, f0, t, sr)
    k = 2.0 ** (semitones / 12.0)
    if formant_ratio:
        nbin = sp.shape[1]
        grid = np.arange(nbin)
        # 对数幅度域转线性再沿频率轴重采样，避免在对数域插值导致包络塌陷
        lin = np.exp(sp)
        src = grid / formant_ratio
        out = np.empty_like(lin)
        for i in range(lin.shape[0]):
            out[i] = np.interp(src, grid, lin[i])
        sp = np.log(np.maximum(out, 1e-9))
    y = pw.synthesize(f0 * k, sp, ap, sr, frame_period=5.0)
    return np.asarray(y, np.float32)


print('== 加载模型 ==', flush=True)
base_path = os.path.join(VOICE_DIR, '_base.wav')
if os.path.exists(base_path):
    with wave.open(base_path) as w:
        a0 = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2').astype(np.float32) / 32768
    print(f'复用源音频 {len(a0)/SR:.2f}s f0={f0s(a0)}', flush=True)
else:
    t0 = time.time()
    M = CosyVoice2(MODEL_DIR, load_jit=False, load_trt=False, load_vllm=False, fp16=True)
    print(f'加载 {time.time()-t0:.1f}s', flush=True)
    M.add_zero_shot_spk('希望你以后能够做的比我还好呦。',
                        os.path.join(COSY_REPO, 'asset', 'zero_shot_prompt.wav'), 'dft')
    spk = M.frontend.spk2info['dft']
    tt, tl = M.frontend._extract_text_token(REF_TEXT)
    it, il = M.frontend._extract_text_token(INS)
    mi = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in spk.items()}
    mi['text'], mi['text_len'] = tt, tl
    mi['prompt_text'], mi['prompt_text_len'] = it, il
    mi.pop('llm_prompt_speech_token', None); mi.pop('llm_prompt_speech_token_len', None)
    t0 = time.time()
    a0 = np.concatenate([np_of(o['tts_speech']) for o in M.model.tts(stream=False, speed=0.95, **mi)])
    print(f'源音频 {len(a0)/SR:.2f}s 耗时 {int((time.time()-t0)*1000)}ms f0={f0s(a0)}', flush=True)
    to_wav(base_path, a0)

# 目标：f0 落在 165-190Hz（成年女声到御姐），共振峰只做 3-5% 的轻移。
# 教训：formant 全移 16%（-3 半音）会把女声推进男声共振峰区间，听起来直接变男声。
cands = [
    ('yujie_a', -1.0, lambda k: k**0.40, '御姐 A · 偏高女声'),
    ('yujie_b', -2.0, lambda k: k**0.45, '御姐 B · 标准御姐'),
    ('yujie_c', -3.0, None,             '御姐 C · 更低（只降调）'),
]
for vid, st, fr, label in cands:
    k = 2.0 ** (st / 12.0)
    y = shift(a0, SR, st, fr(k) if fr else None)
    to_wav(os.path.join(VOICE_DIR, vid + '.wav'), y)
    f_ratio = fr(k) if fr else 1.0
    print(f'{vid} {label}: 降{st:.1f}半音 f0={f0s(y)} 共振峰移{100*(f_ratio-1):+.1f}%', flush=True)
print('== done ==', flush=True)
