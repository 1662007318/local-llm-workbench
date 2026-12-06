@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 下载 llama.cpp 官方后端

echo.
echo   ============================================
echo      下载 llama.cpp 官方后端
echo      从 GitHub 官方 Release 获取 llama-server.exe
echo   ============================================
echo.

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\download_backend.ps1"

if errorlevel 1 (
  echo.
  echo   下载脚本执行出错，请检查网络后重试。
  echo   也可手动访问: https://github.com/ggml-org/llama.cpp/releases
  pause
)
