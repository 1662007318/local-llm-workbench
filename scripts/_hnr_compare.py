# -*- coding: utf-8 -*-
"""手工 RIFF 解析读 float32/int16 wav，测 HNR 与 f0 中位。"""
import os, struct, math

BASE = os.path.join(os.path.dirname(__file__), '..', 'models', 'voice')

def read_wav(p):
    with open(p, 'rb') as f:
        d = f.read()
    assert d[:4] == b'RIFF' and d[8:12] == b'WAVE'
    i = 12; fmt = None; data = None
    while i + 8 <= len(d):
        cid = d[i:i+4]; sz = struct.unpack('<I', d[i+4:i+8])[0]; body = d[i+8:i+8+sz]
        if cid == b'fmt ':
            fmt = struct.unpack('<HHIIHH', body[:16])
        elif cid == b'data':
            data = body
        i += 8 + sz + (sz & 1)
    format_tag, ch, sr, byte_rate, block_align, bits = fmt
    if bits == 32 and format_tag == 3:
        n = len(data)//4
        xs = struct.unpack('<%df' % n, data[:n*4])
    elif bits == 16:
        n = len(data)//2
        xs = [v/32768.0 for v in struct.unpack('<%dh' % n, data[:n*2])]
    else:
        raise ValueError(f'unsupported fmt {format_tag}/{bits}')
    if ch == 2:
        xs = xs[::2]
    return list(xs), sr

def hnr_f0(xs, sr, minf=70, maxf=400):
    N = 1024; hop = 256
    vals = []; f0s = []
    lo = int(sr/maxf); hi = int(sr/minf)
    for s in range(0, len(xs)-N, hop):
        w = xs[s:s+N]
        e = sum(v*v for v in w)
        if e < 1e-8: continue
        # 自相关（去均值）
        m = sum(w)/N; w = [v-m for v in w]; e0 = sum(v*v for v in w)
        if e0 < 1e-8: continue
        best = 0; bl = -1
        for lag in range(lo, min(hi, N//2)):
            r = sum(w[k]*w[k+lag] for k in range(N-lag))
            if r > best: best = r; bl = lag
        if bl > 0:
            r = best/e0
            if 0 < r < 1:
                vals.append(10*math.log10(max(1e-6, r/(1-r))))
                f0s.append(sr/bl)
    vals.sort(); f0s.sort()
    return (vals[len(vals)//2] if vals else 0, f0s[len(f0s)//2] if f0s else 0)

for n in ['bzn_c1.wav', 'sovits_demo1.wav', 'natural.wav', 'yujie_la.wav', 'my_1202_190111.wav']:
    p = os.path.join(BASE, n)
    if not os.path.exists(p): continue
    xs, sr = read_wav(p)
    h, f = hnr_f0(xs, sr)
    print(f'{n:<26} dur={len(xs)/sr:5.1f}s sr={sr} HNR={h:5.1f}dB f0={f:6.0f}Hz')
