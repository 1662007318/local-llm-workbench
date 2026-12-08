# -*- coding: utf-8 -*-
"""把 TTS 相关目录/文件送进回收站（SHFileOperationW + FOF_ALLOWUNDO）。
逐项执行、逐项校验，失败立即停下，不会 fallback 到永久删除。
"""
import ctypes
from ctypes import wintypes
import os
import sys

ROOT = Path(__file__).resolve().parent.parent
ITEMS = [
    os.path.join(ROOT, "models", ".venv-cosyvoice"),
    os.path.join(ROOT, "models", "CosyVoice2-0.5B"),
    os.path.join(ROOT, "GPT-SoVITS"),
    os.path.join(ROOT, "CosyVoice-main"),
    os.path.join(ROOT, "models", "voice"),
    os.path.join(ROOT, "scripts", "cosyvoice_server.py"),
    os.path.join(ROOT, "scripts", "tts_sapi.ps1"),
    os.path.join(ROOT, "scripts", "tts_voices.ps1"),
]


class SHFILEOPSTRUCTW(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("wFunc", wintypes.UINT),
        ("pFrom", ctypes.c_wchar_p),
        ("pTo", ctypes.c_wchar_p),
        ("fFlags", ctypes.c_ushort),
        ("fAnyOperationsAborted", wintypes.BOOL),
        ("hNameMappings", ctypes.c_void_p),
        ("lpszProgressTitle", ctypes.c_wchar_p),
    ]


shell32 = ctypes.windll.shell32
shell32.SHFileOperationW.argtypes = [ctypes.POINTER(SHFILEOPSTRUCTW)]
shell32.SHFileOperationW.restype = ctypes.c_int

FO_DELETE = 3
FOF_SILENT = 0x0004
FOF_NOCONFIRMATION = 0x0010
FOF_ALLOWUNDO = 0x0040       # 进回收站，可还原
FOF_NOERRORUI = 0x0400

# 一次只处理一项：39k 小文件的 venv 很慢，分开跑才能看到进度、避免超时回滚
idx_list = [int(x) for x in sys.argv[1:]] or list(range(len(ITEMS)))
for i in idx_list:
    path = ITEMS[i]
    if not os.path.exists(path):
        print("SKIP 不存在:", path, flush=True)
        continue
    print("处理中 [%d/%d] %s" % (i + 1, len(ITEMS), path), flush=True)
    op = SHFILEOPSTRUCTW()
    op.hwnd = None
    op.wFunc = FO_DELETE
    op.pFrom = path + "\x00"          # ctypes 会自动再补一个结尾 0 => 双 0
    op.pTo = None
    op.fFlags = FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI
    op.fAnyOperationsAborted = 0
    op.hNameMappings = None
    op.lpszProgressTitle = None
    rc = shell32.SHFileOperationW(ctypes.byref(op))
    # SHFileOperation 在中文长路径下偶尔回 rc=2，但文件确实进了回收站；以"路径已不存在"为准
    ok = (not op.fAnyOperationsAborted and not os.path.exists(path))
    print(("OK   " if ok else "FAIL ") + "rc=%d aborted=%d exists=%s %s"
          % (rc, op.fAnyOperationsAborted, os.path.exists(path), path))
    if not ok:
        print("中止：有一项未成功，未继续处理后续项")
        sys.exit(1)
print("全部完成：%d 项" % len(ITEMS))
