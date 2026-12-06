"""下载 GPT-SoVITS v2Pro 推理所需的预训练模型（约 1.2GB）。
源：ModelScope AI-ModelScope/GPT-SoVITS（文件在仓库根目录）
目标：GPT-SoVITS/GPT_SoVITS/pretrained_models/
"""
import os
import sys
import time
import urllib.parse
import urllib.request

REPO = 'AI-ModelScope/GPT-SoVITS'
BASE = 'https://www.modelscope.cn/api/v1/models/%s/repo?Revision=master&FilePath=' % REPO
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    'GPT-SoVITS', 'GPT_SoVITS', 'pretrained_models')

FILES = [
    ('s1v3.ckpt', 's1v3.ckpt'),
    ('v2Pro/s2Gv2Pro.pth', 'v2Pro/s2Gv2Pro.pth'),
    ('sv/pretrained_eres2netv2w24s4ep4.ckpt', 'sv/pretrained_eres2netv2w24s4ep4.ckpt'),
    ('chinese-hubert-base/config.json', 'chinese-hubert-base/config.json'),
    ('chinese-hubert-base/preprocessor_config.json', 'chinese-hubert-base/preprocessor_config.json'),
    ('chinese-hubert-base/pytorch_model.bin', 'chinese-hubert-base/pytorch_model.bin'),
    ('chinese-roberta-wwm-ext-large/config.json', 'chinese-roberta-wwm-ext-large/config.json'),
    ('chinese-roberta-wwm-ext-large/pytorch_model.bin', 'chinese-roberta-wwm-ext-large/pytorch_model.bin'),
    ('chinese-roberta-wwm-ext-large/tokenizer.json', 'chinese-roberta-wwm-ext-large/tokenizer.json'),
]


def human(n):
    for u in ('B', 'KB', 'MB', 'GB'):
        if n < 1024:
            return f'{n:.1f}{u}'
        n /= 1024
    return f'{n:.1f}TB'


def fetch(src, dst):
    path = os.path.join(ROOT, dst)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    url = BASE + urllib.parse.quote(src)
    # 已存在且大小非零就跳过（便于断点续跑，不做字节校验以免重复下载）
    if os.path.exists(path) and os.path.getsize(path) > 1024:
        print(f'[跳过] {dst}  已存在 {human(os.path.getsize(path))}', flush=True)
        return True
    tmp = path + '.part'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    t0 = time.time()
    done = 0
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, 'wb') as f:
        total = int(r.headers.get('Content-Length') or 0)
        while True:
            buf = r.read(1024 * 256)
            if not buf:
                break
            f.write(buf)
            done += len(buf)
            if total and done % (1024 * 1024 * 8) < 1024 * 256:
                pct = done * 100 / total
                sp = done / max(time.time() - t0, 0.01)
                print(f'  {dst}  {pct:5.1f}%  {human(done)}/{human(total)}  {human(sp)}/s', flush=True)
    os.replace(tmp, path)
    print(f'[完成] {dst}  {human(os.path.getsize(path))}  {time.time() - t0:.1f}s', flush=True)
    return True


def main():
    os.makedirs(ROOT, exist_ok=True)
    print('目标目录：' + ROOT, flush=True)
    ok = 0
    for src, dst in FILES:
        try:
            fetch(src, dst)
            ok += 1
        except Exception as e:
            print(f'[失败] {dst}: {e}', flush=True)
    total = 0
    for _, dst in FILES:
        p = os.path.join(ROOT, dst)
        if os.path.exists(p):
            total += os.path.getsize(p)
    print(f'\n完成 {ok}/{len(FILES)} 个文件，合计 {human(total)}', flush=True)


if __name__ == '__main__':
    main()
