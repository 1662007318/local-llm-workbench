# llama.cpp 官方后端一键下载器
# 从 ggml-org/llama.cpp 官方 Release 下载 Windows 预编译 llama-server.exe
# 双击「一键下载后端.bat」运行即可，无需手动找版本

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$BACKEND_DIR = Join-Path $PSScriptRoot '..\backends'
$RELEASES_API = 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=25'
$DL_BASE = 'https://github.com/ggml-org/llama.cpp/releases/download'

function Write-Head($t) { Write-Host "`n=== $t ===" -ForegroundColor Cyan }

# ---------- 1. 查询最新含 Windows 二进制的构建版本 ----------
Write-Head '正在查询 llama.cpp 官方最新版本…'
try {
  $releases = Invoke-RestMethod -Uri $RELEASES_API -Headers @{
    'Accept' = 'application/vnd.github+json'
    'User-Agent' = 'llm-studio-backend-downloader'
  } -TimeoutSec 30
} catch {
  Write-Host "查询失败：$($_.Exception.Message)" -ForegroundColor Red
  Write-Host '请检查网络，或手动到 https://github.com/ggml-org/llama.cpp/releases 下载。' -ForegroundColor Yellow
  Read-Host '按回车退出'; exit 1
}

# 找到第一个带 Windows CUDA 12.4 主包的 release（版本号形如 b13037）
$target = $null
foreach ($r in $releases) {
  if ($r.tag_name -match '^b\d+$' -and
      ($r.assets | Where-Object { $_.name -match '^llama-b\d+-bin-win-cuda-12\.4-x64\.zip$' })) {
    $target = $r; break
  }
}
if (-not $target) {
  Write-Host '没找到可用的 Windows 构建，请稍后重试或手动下载。' -ForegroundColor Red
  Read-Host '按回车退出'; exit 1
}
$tag = $target.tag_name
Write-Host "最新版本：$tag" -ForegroundColor Green

# ---------- 2. 选择加速类型 ----------
Write-Host "`n请选择你的显卡类型：" -ForegroundColor White
Write-Host "  1) NVIDIA 显卡（CUDA 12.4）—— 大多数 N 卡选这个，速度最快" -ForegroundColor White
Write-Host "  2) NVIDIA 显卡（CUDA 13.5）—— 新驱动/新卡，架构更新" -ForegroundColor White
Write-Host "  3) 无独显 / AMD 核显（Vulkan）—— 通用加速" -ForegroundColor White
Write-Host "  4) 纯 CPU —— 没有显卡也能跑（最慢）" -ForegroundColor White
$choice = Read-Host '输入 1/2/3/4（默认 1）'
if (-not $choice) { $choice = '1' }

$variant = ''; $needCudart = $false
switch ($choice) {
  '1' { $variant = 'cuda-12.4'; $needCudart = $true }
  '2' { $variant = 'cuda-13.5'; $needCudart = $true }
  '3' { $variant = 'vulkan' }
  '4' { $variant = 'cpu' }
  default { Write-Host '无效选择，按 CUDA 12.4 处理' -ForegroundColor Yellow; $variant = 'cuda-12.4'; $needCudart = $true }
}

$mainZip = "llama-$tag-bin-win-$variant-x64.zip"
$asset = $target.assets | Where-Object { $_.name -eq $mainZip } | Select-Object -First 1
if (-not $asset) {
  Write-Host "该版本没有找到 $mainZip，请选其它加速类型或手动下载。" -ForegroundColor Red
  Read-Host '按回车退出'; exit 1
}
Write-Host "将下载：$mainZip ($([math]::Round($asset.size/1MB)) MB)" -ForegroundColor Green

# ---------- 3. 下载 ----------
New-Item -ItemType Directory -Force -Path $BACKEND_DIR | Out-Null
$tmp = Join-Path $env:TEMP "llama-$tag-$variant"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$mainPath = Join-Path $tmp $mainZip

Write-Head '下载主程序包'
if (-not (Test-Path $mainPath)) {
  Invoke-WebRequest -Uri "$DL_BASE/$tag/$mainZip" -OutFile $mainPath -TimeoutSec 600
}
Write-Host '主程序包下载完成' -ForegroundColor Green

# CUDA 需要额外的运行时 DLL，否则 llama-server.exe 启动即退出
if ($needCudart) {
  $cudartZip = "cudart-llama-bin-win-$variant-x64.zip"
  $cudartPath = Join-Path $tmp $cudartZip
  Write-Head '下载 CUDA 运行时（必须，缺了会启动失败）'
  try {
    if (-not (Test-Path $cudartPath)) {
      Invoke-WebRequest -Uri "$DL_BASE/$tag/$cudartZip" -OutFile $cudartPath -TimeoutSec 600
    }
    Expand-Archive -Path $cudartPath -DestinationPath $tmp -Force
    Write-Host 'CUDA 运行时已解压' -ForegroundColor Green
  } catch {
    Write-Host "运行时下载失败：$($_.Exception.Message)" -ForegroundColor Yellow
    Write-Host '若启动报缺 cudart64_*.dll，请手动补下这个包。' -ForegroundColor Yellow
  }
}

# ---------- 4. 解压到 backends 目录 ----------
Write-Head '解压后端'
$dest = Join-Path $BACKEND_DIR "llama-$tag-$variant"
Expand-Archive -Path $mainPath -DestinationPath $dest -Force
# 官方 zip 常多套一层目录，把它拉平
$sub = Get-ChildItem -Path $dest -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'llama-server.exe') } | Select-Object -First 1
if ($sub) {
  Copy-Item -Path (Join-Path $sub.FULLNAME '*') -Destination $dest -Recurse -Force
  Remove-Item -Path $sub.FullName -Recurse -Force
}

$exe = Join-Path $dest 'llama-server.exe'
if (Test-Path $exe) {
  Write-Host "`n✅ 后端已就绪：$exe" -ForegroundColor Green
  Write-Host "`n下一步：打开工作台 → 启动面板 → 选择后端 →「＋ 添加后端」→ 选中这个文件夹" -ForegroundColor Cyan
  Write-Host "（也可以把上面这个 exe 的完整路径粘贴到模型区下方的路径输入框）" -ForegroundColor Cyan
} else {
  Write-Host "`n⚠️ 没在 $dest 找到 llama-server.exe，请检查解压结果。" -ForegroundColor Yellow
}
Remove-Item -Path $tmp -Recurse -Force -ErrorAction SilentlyContinue
Write-Host ''
Read-Host '按回车退出'
