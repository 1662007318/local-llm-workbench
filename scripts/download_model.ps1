# 示例模型一键下载器
# 默认下载一个公开的 GGUF 直连模型（gemma-4-12B coding Q2_K，约 4.5GB）
# 双击根目录「一键下载示例模型.bat」运行；也可传 -Url / -Out 下载其它模型
# 用系统自带的 curl.exe 下载，支持断点续传（断了重跑会接着下，不重头）

param(
  # 默认示例模型：hf-mirror 公开直链。想换模型改这里，或运行时传 -Url
  [string]$Url = 'https://hf-mirror.net/yuxinlu1/gemma-4-12B-coder-fable5-composer2.5-v1-GGUF/resolve/main/gemma4-coding-Q2_K.gguf?download=true',
  [string]$Out = ''   # 输出文件名；留空则自动从 URL 取
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$MODEL_DIR = Join-Path $PSScriptRoot '..\models'
New-Item -ItemType Directory -Force -Path $MODEL_DIR | Out-Null

# 输出文件名：优先用 -Out，否则从 URL 路径末段取
if (-not $Out) {
  $cleanUrl = ($Url -split '\?')[0]
  $Out = [System.IO.Path]::GetFileName($cleanUrl.TrimEnd('/'))
}
if (-not $Out -or $Out -notmatch '\.gguf$') { $Out = 'example-model.gguf' }
$dest = Join-Path $MODEL_DIR $Out

function Write-Head($t) { Write-Host "`n=== $t ===" -ForegroundColor Cyan }

# 找 curl.exe（Win10 1803+ / Win11 系统自带）
$curlCmd = Get-Command curl.exe -ErrorAction SilentlyContinue
if (-not $curlCmd) {
  Write-Host '找不到 curl.exe。请用 Windows 10 1803+ / Windows 11，或手动下载模型。' -ForegroundColor Red
  Read-Host '按回车退出'; exit 1
}
$curl = $curlCmd.Source

Write-Head '示例模型下载'
Write-Host "来源：$Url" -ForegroundColor Gray
Write-Host "保存：$dest" -ForegroundColor White

# 已存在时询问是否续传（curl -C - 会自动从断点继续）
if (Test-Path $dest) {
  $size = (Get-Item $dest).Length
  Write-Host "检测到已有文件（$([math]::Round($size/1MB,1)) MB），将自动断点续传。" -ForegroundColor Yellow
}

Write-Host "`n开始下载（4.5GB 大文件，请耐心等待；中断后重跑本脚本会接着下）…" -ForegroundColor Green
Write-Host '若网速慢，可换网络或稍后重试，已下载部分不会丢。' -ForegroundColor Gray

# -L 跟随重定向，-C - 断点续传，--retry 网络抖动自动重试，--progress-bar 显示进度
& $curl -L --fail --retry 5 --retry-delay 3 -C - --progress-bar -o $dest "$Url"
$code = $LASTEXITCODE

# 退出码 60 = SSL 证书不受信任（某些公司/校园网代理会替换证书）。
# 这种情况自动用 -k 跳过证书校验重试一次，并明确告知，避免用户卡住。
if ($code -eq 60) {
  Write-Host "`n检测到证书校验失败（可能网络代理替换了证书），正在跳过证书校验重试…" -ForegroundColor Yellow
  & $curl -kL --fail --retry 5 --retry-delay 3 -C - --progress-bar -o $dest "$Url"
  $code = $LASTEXITCODE
}

if ($code -ne 0) {
  Write-Host "`n下载中断（curl 退出码 $code）。已下载部分已保留，重跑本脚本会从断点继续。" -ForegroundColor Yellow
  Read-Host '按回车退出'; exit 1
}

# 校验：拿远端 Content-Length 对比本地大小
Write-Head '校验文件'
try {
  $head = & $curl -sL -I --max-time 30 "$Url"
  $len = 0
  foreach ($line in $head) {
    if ($line -match '(?i)^content-length:\s*(\d+)') { $len = [int64]$matches[1] }
  }
  $local = (Get-Item $dest).Length
  if ($len -gt 0 -and $local -eq $len) {
    Write-Host "✅ 下载完整：$([math]::Round($local/1MB,1)) MB" -ForegroundColor Green
  } elseif ($len -gt 0) {
    Write-Host "⚠️ 大小不符：本地 $([math]::Round($local/1MB,1)) MB / 远端 $([math]::Round($len/1MB,1)) MB" -ForegroundColor Yellow
    Write-Host '   可重跑本脚本续传补齐。' -ForegroundColor Yellow
  } else {
    Write-Host "下载完成：$([math]::Round($local/1MB,1)) MB（远端未提供大小，跳过校验）" -ForegroundColor Green
  }
} catch {
  Write-Host "下载完成（校验跳过：$($_.Exception.Message)）" -ForegroundColor Green
}

Write-Host "`n下一步：启动工作台 → 模型区点『＋ 添加模型』→ 选中这个文件" -ForegroundColor Cyan
Write-Host "或在 config.json 的 modelDirs 里填入 $MODEL_DIR，界面会自动扫描到。" -ForegroundColor Cyan
Write-Host ''
Read-Host '按回车退出'
