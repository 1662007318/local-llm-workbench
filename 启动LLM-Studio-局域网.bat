@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
cd /d "%~dp0"
title LLM Studio Server - LAN
REM 传 hidden 参数表示由 launch.vbs 静默拉起：结束时不 pause（避免留下隐藏的挂起进程）
set "HIDDEN=%~1"

echo.
echo   ============================================
echo      LLM Studio  -  LAN Mode
echo   ============================================
echo.

REM === 探测局域网 IP ===
set "LANIP="
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /c:"IPv4"') do (
  set "IP=%%a"
  set "IP=!IP: =!"
  echo !IP! | findstr /r "^192\.168\. ^10\.0\. ^172\.1[6-9]\. ^172\.2[0-9]\. ^172\.3[01]\." >nul && set "LANIP=!IP!"
)
if not defined LANIP set "LANIP=192.168.31.158"

netsh advfirewall firewall show rule name="LLM Studio 8765" >nul 2>&1
if errorlevel 1 netsh advfirewall firewall add rule name="LLM Studio 8765" dir=in action=allow protocol=TCP localport=8765 >nul 2>&1

echo   手机/平板连同一 Wi-Fi 访问：http://%LANIP%:8765/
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

REM === 若服务已在运行，直接开浏览器 ===
netstat -ano | findstr ":8765" | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 (
  echo   服务已在运行，直接打开浏览器...
  start "" "http://%LANIP%:8765/"
  ping -n 3 127.0.0.1 >nul 2>&1
  exit /b 0
)

set "LLM_HOST=0.0.0.0"
del "logs\stop.flag" >nul 2>&1

REM === 看门狗循环 ===
:LOOP
echo.
echo   --------------------------------------------
echo   启动控制台（局域网模式）... （关窗口=停止服务）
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
