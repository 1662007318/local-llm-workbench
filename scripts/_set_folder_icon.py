# -*- coding: utf-8 -*-
import ctypes, os

CH = chr(92)
base = 'J:' + CH + 'LLM-Studio'
ini = base + CH + 'desktop.ini'
ico = base + CH + 'assets' + CH + 'llm-studio.ico'

k32 = ctypes.windll.kernel32
FA_READONLY = 0x1
FA_HIDDEN = 0x2
FA_SYSTEM = 0x4
FA_DIRECTORY = 0x10

# 先清掉只读/隐藏/系统，确保能覆盖旧文件
k32.SetFileAttributesW(base, FA_DIRECTORY)
if os.path.exists(ini):
    k32.SetFileAttributesW(ini, 0x80)  # NORMAL
    try:
        os.remove(ini)
    except Exception as e:
        print('remove failed:', e)

content = (
    '[.ShellClassInfo]\r\n'
    'IconResource=' + ico + ',0\r\n'
    'InfoTip=LLM Studio ' + chr(183) + ' 本地模型工作台 ' + chr(8212) + ' 双击 start-llm-studio.bat 启动\r\n'
)
with open(ini, 'w', encoding='utf-8', newline='') as f:
    f.write(content)

k32.SetFileAttributesW(ini, FA_HIDDEN | FA_SYSTEM)
k32.SetFileAttributesW(base, FA_DIRECTORY | FA_READONLY)

print('ini text:')
print(open(ini, encoding='utf-8').read().replace('\r\n', '\n'))
print('ini attrs: 0x%X' % k32.GetFileAttributesW(ini))
print('dir attrs: 0x%X' % k32.GetFileAttributesW(base))
