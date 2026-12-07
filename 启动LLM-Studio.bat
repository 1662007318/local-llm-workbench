@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
cd /d "%~dp0"
title LLM Studio Server - Local
REM 传 hidden 参数表示由 launch.vbs 静默拉起：结束时不 pause（避免留下隐藏的挂起进程）
set "HIDDEN=%~1"

echo.
echo   ============================================
echo      LLM Studio  -  Local Model Console
echo   ============================================
echo.
echo   本机模式：http://127.0.0.1:8765/
echo   手机访问请用「启动LLM-Studio-局域网.bat」
echo.

REM === 找 node ===
set "NODE_EXE="
if exist "C:\Program Files\nodejs\node.exe" set "NODE_EXE=C:\Program Files\nodejs\node.exe"
if not defined NODE_EXE if exist "%LOCALAPPDATA%\Programs\nodejs\node.exe" set "NODE_EXE=%LOCALAPPDATA%\Programs\nodejs\node.exe"
if not defined NODE_EXE if exist "%USERPROFILE%\.workbuddy\binaries\node\versions\22.22.2-6\node.exe" set "NODE_EXE=%USERPROFILE%\.workbuddy\binaries\node\versions\22.22.2-6\node.exe"
if not defined NODE_EXE (
  echo   [错误] 没找到 node.exe，请先安装 Node.js。
  if /i not "!HIDDEN!"=="hidden" pause
  exit /b 1
)

REM === 若服务已在运行，直接开浏览器，不重复启动（避免撞端口）===
netstat -ano | findstr ":8765" | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 (
  echo   服务已在运行，直接打开浏览器...
  start "" "http://127.0.0.1:8765/"
  ping -n 3 127.0.0.1 >nul 2>&1
  exit /b 0
)

set "LLM_HOST=127.0.0.1"
del "logs\stop.flag" >nul 2>&1

REM === 看门狗循环：node 崩了自动重启；主动停止时用网页「退出」按钮会写 stop.flag ===
:LOOP
echo.
echo   --------------------------------------------
echo   启动控制台... （保持窗口打开；关窗口=停止服务）
echo.
"%NODE_EXE%" server.js

if exist "logs\stop.flag" (
  del "logs\stop.flag" >nul 2>&1
  echo.
  echo   已主动停止。
  goto END
)
echo.
echo   [!] 控制台意外退出，3 秒后自动重启（Ctrl+C 可强制停止）...
ping -n 4 127.0.0.1 >nul 2>&1
goto LOOP

:END
echo.
if /i not "!HIDDEN!"=="hidden" pause
