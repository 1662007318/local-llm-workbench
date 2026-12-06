@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 下载示例模型（gemma4 coding Q2_K）

echo.
echo   ============================================
echo      下载示例模型（约 4.5GB）
echo      gemma-4-12B coding · Q2_K 量化
echo      来源：hf-mirror 公开直连
echo   ============================================
echo.
echo   支持断点续传：中断后重新双击本文件，会接着下。
echo   想下载别的模型：编辑 scripts\download_model.ps1 顶部的 Url。
echo.

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\download_model.ps1"

if errorlevel 1 (
  echo.
  echo   下载脚本执行出错，请检查网络后重试。
  pause
)
