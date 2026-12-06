# -*- coding: utf-8 -*-
"""
用「长参考音频」重做御姐音，减少播音腔。

思路：
1. 用官方真人 3.5s 样本作零样本参考，合成一段 12-15 秒、带疑问/停顿/语气词的口语长句
   —— 参考音频越长，模型能学到的韵律越丰富，才不会退化成播报腔
2. 只做很小的变调（-4/-5 半音），把音质损失压到最低
3. 输出 yujie_la / yujie_lb 两个档，跟现有 yujie_a 对比
"""
import os, sys, time, wave
import numpy as np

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
OFFICIAL_WAV = os.path.join(COSY_REPO, 'asset', 'zero_shot_prompt.wav')
OFFICIAL_TEXT = '希望你以后能够做的比我还好呦。'

# 参考句设计：疑问 + 省略号 + 破折号 + 口语尾巴，逼模型拿出自然的韵律
LONG_TEXT = ('你今天怎么这么晚才回来？我等了你一整个下午。'
             '算了……不说这个了——厨房里还有饭，自己去热吧。')
LONG_TEXT2 = ('我跟你讲，这事儿真没那么简单。你先别急着下结论，'
              '听我把话说完，行不行？')


def to_wav(path, a, sr=SR):
    a = np.clip(np.asarray(a, np.float32), -1, 1)
    with wave.open(path, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((a * 32767).astype('<i2').tobytes())


def f0s(a, sr=SR):
    x = np.asarray(a, np.float64)
    f0, t = pw.harvest(x, sr, f0_floor=50, f0_ceil=500, frame_period=5.0)
    v = f0[f0 > 0]
    if not v.size:
        return (0, 0, 0.0)
    return (round(float(np.mean(v))), round(float(np.median(v))), float(np.std(v) / np.mean(v) * 100))


def np_of(t):
    return t.detach().cpu().numpy().reshape(-1) if isinstance(t, torch.Tensor) else np.asarray(t).reshape(-1)


def shift(a, sr, semitones, formant_ratio=None):
    x = np.asarray(a, np.float64)
    f0, t = pw.harvest(x, sr, f0_floor=50, f0_ceil=500, frame_period=5.0)
    sp = pw.cheaptrick(x, f0, t, sr)
    ap = pw.d4c(x, f0, t, sr)
    k = 2.0 ** (semitones / 12.0)
    if formant_ratio:
        grid = np.arange(sp.shape[1])
        lin = np.exp(sp)
        src = grid / formant_ratio
        out = np.empty_like(lin)
        for i in range(lin.shape[0]):
            out[i] = np.interp(src, grid, lin[i])
        sp = np.log(np.maximum(out, 1e-9))
    y = pw.synthesize(f0 * k, sp, ap, sr, frame_period=5.0)
    return np.asarray(y, np.float32)


def trim(a, sr, pad=0.15):
    n = max(1, int(sr * 0.02))
    cnt = len(a) // n
    if cnt < 5:
        return a
    fr = a[:cnt * n].reshape(cnt, n)
    rms = np.sqrt((fr ** 2).mean(axis=1))
    db = 20 * np.log10(np.maximum(rms, 1e-9))
    lo, hi = np.percentile(db, 5), np.percentile(db, 95)
    if hi - lo < 6:
        return a
    idx = np.where(db > lo + (hi - lo) * 0.35)[0]
    if not idx.size:
        return a
    return a[max(0, idx[0] * n - int(sr * pad)):min(len(a), (idx[-1] + 1) * n + int(sr * pad))]


print('== 加载模型 ==', flush=True)
t0 = time.time()
M = CosyVoice2(MODEL_DIR, load_jit=False, load_trt=False, load_vllm=False, fp16=True)
print(f'加载 {time.time() - t0:.1f}s', flush=True)

M.add_zero_shot_spk(OFFICIAL_TEXT, OFFICIAL_WAV, 'dft')
spk = M.frontend.spk2info['dft']
print(f'官方参考 f0={f0s(M.frontend._load_wav(OFFICIAL_WAV, 16000)) if hasattr(M.frontend, "_load_wav") else "?"}', flush=True)


def gen(text, speed=1.0):
    mi = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in spk.items()}
    tt, tl = M.frontend._extract_text_token(text)
    mi['text'], mi['text_len'] = tt, tl
    # 注意：这里不 pop llm_prompt_speech_token，也不改 prompt_text ——
    # 走标准 zero_shot，让模型拿官方真人音频当韵律上下文
    out = []
    for o in M.model.tts(stream=False, speed=speed, **mi):
        out.append(np_of(o['tts_speech']))
    return np.concatenate(out)


for tag, text in (('long1', LONG_TEXT), ('long2', LONG_TEXT2)):
    t1 = time.time()
    a = gen(text, 1.0)
    a = trim(a, SR)
    a = np.clip(a * (0.89 / max(np.max(np.abs(a)), 1e-5)), -1, 1)
    p = os.path.join(VOICE_DIR, f'_ref_{tag}.wav')
    to_wav(p, a)
    print(f'{tag}: {len(a)/SR:.2f}s f0={f0s(a)} 耗时{int((time.time()-t1)*1000)}ms', flush=True)

# 拼成一段更长的参考（两句之间留 0.25s 静音）
with wave.open(os.path.join(VOICE_DIR, '_ref_long1.wav')) as w:
    a1 = np.frombuffer(w.readframes(w.getnframes()), '<i2').astype(np.float32) / 32768
with wave.open(os.path.join(VOICE_DIR, '_ref_long2.wav')) as w:
    a2 = np.frombuffer(w.readframes(w.getnframes()), '<i2').astype(np.float32) / 32768
gap = np.zeros(int(SR * 0.25), np.float32)
joined = np.concatenate([a1, gap, a2])
joined = np.clip(joined * (0.89 / max(np.max(np.abs(joined)), 1e-5)), -1, 1)
to_wav(os.path.join(VOICE_DIR, '_ref_joined.wav'), joined)
joined_text = LONG_TEXT + LONG_TEXT2
print(f'拼接参考: {len(joined)/SR:.2f}s f0={f0s(joined)}', flush=True)

# 只做很小的变调：-4 / -5 半音，共振峰跟着轻移（避免变声器感）
cands = [
    ('yujie_la', -4.0, lambda k: k ** 0.42),
    ('yujie_lb', -5.0, lambda k: k ** 0.38),
]
for vid, st, fr in cands:
    k = 2.0 ** (st / 12.0)
    y = shift(joined, SR, st, fr(k))
    y = np.clip(y * (0.89 / max(np.max(np.abs(y)), 1e-5)), -1, 1)
    to_wav(os.path.join(VOICE_DIR, vid + '.wav'), y)
    with open(os.path.join(VOICE_DIR, vid + '.txt'), 'w', encoding='utf-8') as f:
        f.write(joined_text)
    r = fr(k)
    print(f'{vid}: 降{st:.0f}半音 共振峰{100*(r-1):+.1f}% 时长{len(y)/SR:.2f}s f0={f0s(y)}', flush=True)

print('== done ==', flush=True)
