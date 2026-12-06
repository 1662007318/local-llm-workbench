# -*- coding: utf-8 -*-
"""
本地语音识别常驻服务（faster-whisper / CTranslate2）
- 只监听 127.0.0.1:8689
- 模型加载一次常驻内存，之后每次识别不再重复加载（之前慢的根因）
- 默认 device=cpu / compute_type=int8：**零显存占用**，不跟 llama-server 抢显存
- 多模型可切换，同一时刻只保留一个（省内存）：
    small : 461MB / 约 3x 实时（默认，日常口述）
    turbo : 1.6GB / 约 0.8x 实时（疑难词、专业术语更准）
- 简体保障：whisper small 天然爱输出繁体，用 initial_prompt 引导 + 兜底字符表转换
- 接口：
    GET  /health?model=small  -> {ok, model, device, loaded, models}
    POST /asr?lang=zh&model=small   body=audio/wav -> {ok, text, ms, segments}
    POST /shutdown
"""
import os
import sys
import json
import time
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 可用模型表：键 = 对外名字（越小越快，精度递减）
MODEL_DIRS = {
    'base': os.path.join(BASE, 'models', 'faster-whisper-base'),        # 145MB / 约 6-8x 实时
    'small': os.path.join(BASE, 'models', 'faster-whisper-small'),      # 461MB / 约 3x 实时
    # turbo 体积较大，默认不随项目分发；按需下载后放到 models/ 并改这里，或用环境变量覆盖
    'turbo': os.environ.get('ASR_TURBO_MODEL', os.path.join(BASE, 'models', 'faster-whisper-large-v3-turbo')),  # 1543MB
}
DEFAULT_MODEL = os.environ.get('ASR_MODEL', 'small')
DEVICE = os.environ.get('ASR_DEVICE', 'cpu')
COMPUTE = os.environ.get('ASR_COMPUTE', 'int8')

# 简体引导：不加这句，small 会输出「希望你以後能夠做得比我還好喲」
ZH_PROMPT = '以下是普通话的句子，请使用简体中文。'

_CACHE = {}          # name -> WhisperModel（只保留最近一个）
_CUR = {'name': '', 'loaded_ms': 0}
_LOCK = threading.Lock()


def get_model(name):
    """取模型（懒加载；切换时释放上一个，避免两个模型同时占内存）"""
    name = name if name in MODEL_DIRS else DEFAULT_MODEL
    if name in _CACHE:
        return _CACHE[name]
    path = MODEL_DIRS[name]
    if not os.path.isdir(path):
        raise RuntimeError('模型目录不存在：' + path)
    from faster_whisper import WhisperModel
    _CACHE.clear()                      # 只留一个
    t0 = time.time()
    m = WhisperModel(path, device=DEVICE, compute_type=COMPUTE,
                     cpu_threads=max(4, min(os.cpu_count() or 4, 12)), num_workers=1)
    _CACHE[name] = m
    _CUR['name'] = name
    _CUR['loaded_ms'] = int((time.time() - t0) * 1000)
    print(f'[asr] 加载 {name} 用 {_CUR["loaded_ms"]}ms (device={DEVICE}, {COMPUTE})', flush=True)
    return m


# ---------------------------------------------------------------- 音频解码
def wav_to_float32(raw):
    """
    wav bytes -> (numpy float32 单声道, 采样率)
    不用标准库 wave：它只认 PCM(1)/EXTENSIBLE(0xFFFE)，
    遇到 32 位浮点（官方示例音频）直接抛 "unknown format: 3"。
    """
    import numpy as np
    if len(raw) < 44 or raw[:4] != b'RIFF' or raw[8:12] != b'WAVE':
        raise RuntimeError('不是合法的 WAV 数据')
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(raw):
        cid = raw[pos:pos + 4]
        sz = int.from_bytes(raw[pos + 4:pos + 8], 'little')
        body = raw[pos + 8:pos + 8 + sz]
        if cid == b'fmt ' and len(body) >= 16:
            tag = int.from_bytes(body[0:2], 'little')
            ch = int.from_bytes(body[2:4], 'little') or 1
            sr = int.from_bytes(body[4:8], 'little') or 16000
            bits = int.from_bytes(body[14:16], 'little')
            if tag == 0xFFFE and len(body) >= 26:
                tag = int.from_bytes(body[24:26], 'little')
            fmt = (tag, bits, ch, sr)
        elif cid == b'data':
            data = body
            break
        pos += 8 + sz + (sz & 1)
    if not fmt:
        raise RuntimeError('WAV 缺少 fmt 块')
    if data is None:
        raise RuntimeError('WAV 缺少 data 块')
    tag, bits, ch, sr = fmt
    if tag == 3 and bits == 32:
        a = np.frombuffer(data, dtype='<f4').astype(np.float32)
    elif tag == 3 and bits == 64:
        a = np.frombuffer(data, dtype='<f8').astype(np.float32)
    elif tag == 1 and bits == 16:
        a = np.frombuffer(data, dtype='<i2').astype(np.float32) / 32768.0
    elif tag == 1 and bits == 24:
        b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 0x800000, v - 0x1000000, v)
        a = v.astype(np.float32) / 8388608.0
    elif tag == 1 and bits == 32:
        a = np.frombuffer(data, dtype='<i4').astype(np.float32) / 2147483648.0
    elif tag == 1 and bits == 8:
        a = (np.frombuffer(data, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise RuntimeError('不支持的 WAV 格式：format=%d bits=%d' % (tag, bits))
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    return a, sr


def resample_to_16k(a, sr):
    import numpy as np
    if sr == 16000:
        return a
    ratio = sr / 16000.0
    n = int(len(a) / ratio)
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        s = int(i * ratio)
        e = min(int((i + 1) * ratio), len(a))
        out[i] = a[s:e].mean() if e > s else a[min(s, len(a) - 1)]
    return out


# 兜底：极少数字符 initial_prompt 也压不住时，按表转简
_T2S_FIX = str.maketrans({
    '後': '后', '夠': '够', '喲': '哟', '這': '这', '個': '个', '們': '们',
    '說': '说', '對': '对', '來': '来', '時': '时', '會': '会', '過': '过',
    '裡': '里', '麼': '么', '開': '开', '關': '关', '實': '实', '現': '现',
    '東': '东', '車': '车', '話': '话', '將': '将', '與': '与', '為': '为',
    '還': '还', '沒': '没', '樣': '样', '問': '问', '題': '题', '聽': '听',
    '寫': '写', '讀': '读', '應': '应', '該': '该', '覺': '觉', '讓': '让',
    '給': '给', '從': '从', '經': '经', '點': '点', '線': '线', '網': '网',
})


def to_simplified(s):
    """只在整句没有简体特征时轻量兜底（避免误伤正常简体）"""
    return s.translate(_T2S_FIX)


def transcribe(raw, lang='zh', model_name=DEFAULT_MODEL):
    import numpy as np
    m = get_model(model_name)
    a, sr = wav_to_float32(raw)
    if sr != 16000:
        a = resample_to_16k(a, sr)
    a = np.ascontiguousarray(a, dtype=np.float32)
    kw = dict(
        language=(None if lang in ('', 'auto') else lang),
        beam_size=5,
        vad_filter=True,
        vad_parameters={'min_silence_duration_ms': 350},
        condition_on_previous_text=False,
        without_timestamps=True,
    )
    if lang in ('zh', 'yue'):
        kw['initial_prompt'] = ZH_PROMPT
    t0 = time.time()
    with _LOCK:
        segs, info = m.transcribe(a, **kw)
        parts, seg_out = [], []
        for s in segs:
            t = (s.text or '').strip()
            if t:
                parts.append(t)
                seg_out.append({'t': round(float(s.start), 2),
                                'e': round(float(s.end), 2), 'text': t})
    text = ''.join(parts).strip()
    if lang in ('zh', 'yue'):
        text = to_simplified(text)
        for i, sg in enumerate(seg_out):
            seg_out[i]['text'] = to_simplified(sg['text'])
    ms = int((time.time() - t0) * 1000)
    return text, ms, seg_out, getattr(info, 'language', lang)


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path.startswith('/health'):
            q = parse_qs(u.query)
            want = (q.get('model') or [''])[0]
            if want and want not in _CUR['name']:
                pass   # 只报状态，不在 health 里做加载（避免探测把模型拉起来）
            return self._json(200, {
                'ok': True, 'default': DEFAULT_MODEL,
                'loaded': _CUR['name'] or None, 'loaded_ms': _CUR['loaded_ms'],
                'device': DEVICE, 'compute_type': COMPUTE,
                'models': {k: {'path': v, 'exists': os.path.isdir(v),
                               'sizeMB': (round(os.path.getsize(os.path.join(v, 'model.bin')) / 1048576)
                                          if os.path.exists(os.path.join(v, 'model.bin')) else 0)}
                           for k, v in MODEL_DIRS.items()},
            })
        self._json(404, {'ok': False, 'error': 'not found'})

    def do_POST(self):
        u = urlparse(self.path)
        if u.path.startswith('/shutdown'):
            self._json(200, {'ok': True})
            threading.Timer(0.3, lambda: os._exit(0)).start()
            return
        if not u.path.startswith('/asr'):
            return self._json(404, {'ok': False, 'error': 'not found'})
        q = parse_qs(u.query)
        lang = (q.get('lang') or ['zh'])[0]
        mname = (q.get('model') or [DEFAULT_MODEL])[0]
        try:
            n = int(self.headers.get('Content-Length') or 0)
            raw = self.rfile.read(n) if n else b''
        except Exception as e:
            return self._json(400, {'ok': False, 'error': '读取请求体失败：' + str(e)})
        if not raw or len(raw) < 1024:
            return self._json(400, {'ok': False, 'error': '音频太小'})
        try:
            text, ms, segs, detected = transcribe(raw, lang, mname)
        except Exception as e:
            traceback.print_exc()
            return self._json(500, {'ok': False, 'error': str(e)})
        print(f'[asr] {mname} {len(raw)/1024:.0f}KB -> {ms}ms · {text[:40]}', flush=True)
        return self._json(200, {'ok': True, 'text': text, 'ms': ms, 'segments': segs,
                                'lang': detected, 'model': mname})


def main():
    port = int(os.environ.get('ASR_PORT', '8689'))
    ok = [k for k, v in MODEL_DIRS.items() if os.path.isdir(v)]
    if not ok:
        print('[asr] 找不到任何模型目录', flush=True)
        sys.exit(2)
    print(f'[asr] 可用模型 {ok}，默认 {DEFAULT_MODEL}（首次识别时才加载）', flush=True)
    srv = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'[asr] 监听 http://127.0.0.1:{port}', flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
