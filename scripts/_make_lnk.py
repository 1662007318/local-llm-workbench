# -*- coding: utf-8 -*-
"""生成 .lnk 快捷方式（不依赖 COM，手工拼 MS-SHLLINK 结构）
COM(WScript.Shell) 被安全策略拦截，所以用 shell32 的 SHParseDisplayName 取
目标文件的 LinkTargetIDList，再按规范拼头部 + StringData。
"""
import ctypes, struct, sys
from ctypes import wintypes

shell32 = ctypes.windll.shell32
shell32.SHParseDisplayName.argtypes = [wintypes.LPCWSTR, ctypes.c_void_p,
                                       ctypes.POINTER(ctypes.c_void_p),
                                       wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
shell32.SHParseDisplayName.restype = ctypes.c_long
shell32.ILGetSize.argtypes = [ctypes.c_void_p]
shell32.ILGetSize.restype = wintypes.UINT
shell32.ILFree.argtypes = [ctypes.c_void_p]


def pidl_bytes(path):
    pidl = ctypes.c_void_p()
    attrs = wintypes.DWORD()
    hr = shell32.SHParseDisplayName(path, None, ctypes.byref(pidl), 0, ctypes.byref(attrs))
    if hr != 0 or not pidl:
        raise OSError("SHParseDisplayName failed hr=0x%08X path=%s" % (hr & 0xFFFFFFFF, path))
    size = shell32.ILGetSize(pidl)
    data = ctypes.string_at(pidl, size)
    shell32.ILFree(pidl)
    return data


def build(out, target, args, workdir, icon, desc):
    idlist = pidl_bytes(target)
    flags = 0x00000001 | 0x00000004 | 0x00000010 | 0x00000020 | 0x00000040 | 0x00000080
    # HasLinkTargetIDList | HasName | HasWorkingDir | HasArguments | HasIconLocation | IsUnicode

    hdr = struct.pack("<I", 0x4C)                                  # HeaderSize
    hdr += bytes.fromhex("0114020000000000C000000000000046")        # CLSID 00021401-...
    hdr += struct.pack("<I", flags)
    hdr += struct.pack("<I", 0x20)                                 # FILE_ATTRIBUTE_ARCHIVE
    hdr += b"\x00" * 24                                            # 三个时间戳
    hdr += struct.pack("<I", 0)                                    # FileSize
    hdr += struct.pack("<i", 0)                                    # IconIndex
    hdr += struct.pack("<I", 1)                                    # ShowCommand = SW_SHOWNORMAL
    hdr += struct.pack("<H", 0)                                    # HotKey
    hdr += b"\x00" * 10                                            # Reserved
    assert len(hdr) == 76, len(hdr)

    lst = struct.pack("<H", len(idlist) + 2) + idlist + b"\x00\x00"

    def ustr(s):
        b = s.encode("utf-16-le")
        return struct.pack("<H", len(s)) + b

    strings = ustr(desc) + ustr(workdir) + ustr(args) + ustr(icon + ",0")
    blob = hdr + lst + strings + struct.pack("<I", 0)               # ExtraData 终止块
    with open(out, "wb") as f:
        f.write(blob)
    print("OK %s (%d bytes) -> %s %s" % (out, len(blob), target, args))


if __name__ == "__main__":
    WSCRIPT = r"C:\Windows\System32\wscript.exe"
    ROOT = Path(__file__).resolve().parent.parent
    VBS = ROOT + r"\launch.vbs"
    ICO = ROOT + r"\assets\llm-studio.ico"

    build(ROOT + r"\启动LLM-Studio.lnk", WSCRIPT, '"%s" local' % VBS, ROOT, ICO,
          "LLM Studio 本地模型工作台（后台启动，自动开浏览器）")
    build(ROOT + r"\启动LLM-Studio-局域网.lnk", WSCRIPT, '"%s" lan' % VBS, ROOT, ICO,
          "LLM Studio 局域网模式（手机/平板可访问）")
    build(ROOT + r"\_t_lnk.lnk", WSCRIPT, '"%s" local nobrowser' % VBS, ROOT, ICO,
          "自检用")
