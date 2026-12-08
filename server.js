/**
 * LLM Studio · 本地模型控制台启动器
 * 零第三方依赖，Node 内置模块。端口 8765。
 *
 * 职责：
 *  - 管理一个独立的 llama-server 实例（默认端口 8687，不碰 LocModel 占用的 8686）
 *  - 提供启动参数（显存分层 / 上下文 / 思考模式 / flash-attn / 缓存重用等）
 *  - 扫描本机 GGUF 模型
 *  - 代理 /v1/* 与 /slots /props 到 llama-server，前端同源访问无 CORS 问题
 *  - 静态托管 index.html
 */
'use strict';
const http = require('http');
const https = require('https');
const fs = require('fs');
const path = require('path');
const dns = require('dns');
const { spawn, execFile } = require('child_process');
const { promisify } = require('util');
const execFileAsync = promisify(execFile);
const MCP = require('./mcp-client');
const VOICE = require('./voice');   // 语音合成 / 语音识别
const NOVEL = require('./novel');   // 小说库：切片 + BM25 检索（零显存）
const BU = require('./backend-update');   // 后端更新：国内镜像 + 多线程分块下载
const SMIPATH = fs.existsSync('C:\\Windows\\system32\\nvidia-smi.exe')
  ? 'C:\\Windows\\system32\\nvidia-smi.exe'
  : 'C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe';

const ROOT = __dirname;
const PORT = Number(process.env.LLM_STUDIO_PORT) || 8765;   // 环境变量可覆盖，便于用第二实例自测而不打断在用会话
// 监听地址：默认只绑 127.0.0.1（安全）；手机/局域网访问时设 LLM_HOST=0.0.0.0。
// 后端 8687 与各语音服务始终绑本地，手机只连这个控制台，由它同源代理。
const HOST = process.env.LLM_HOST || '127.0.0.1';
const CFG_FILE = path.join(ROOT, 'config.json');
// 跨设备共享的前端配置（提示词预设等轻量设置）：与后端启动参数分开存，避免互相覆盖。
const SHARE_FILE = path.join(ROOT, 'shared-ui.json');
function loadShare() {
  try { return JSON.parse(fs.readFileSync(SHARE_FILE, 'utf8')); }
  catch (e) { return {}; }
}
function saveShare(obj) {
  // 覆盖前先留一份带时间戳的备份，任何设备的提示词都不会被静默冲掉后无法找回。
  try {
    if (fs.existsSync(SHARE_FILE)) {
      const old = fs.readFileSync(SHARE_FILE, 'utf8');
      const bakDir = path.join(ROOT, 'shared-ui-backups');
      if (!fs.existsSync(bakDir)) fs.mkdirSync(bakDir);
      const stamp = new Date().toISOString().replace(/[:.]/g, '-');
      fs.writeFileSync(path.join(bakDir, `shared-ui-${stamp}.json`), old, 'utf8');
      // 最多保留 50 份，多了删最旧的
      const baks = fs.readdirSync(bakDir).filter(f=>f.startsWith('shared-ui-')).sort();
      while (baks.length > 50) { try { fs.unlinkSync(path.join(bakDir, baks.shift())); } catch(e){} }
    }
  } catch(e) { log('WARN','share','备份共享配置失败: '+e.message); }
  fs.writeFileSync(SHARE_FILE, JSON.stringify(obj, null, 2), 'utf8');
  return obj;
}
const LOG_DIR = path.join(ROOT, 'logs');
try { fs.mkdirSync(LOG_DIR, { recursive: true }); } catch (e) {}

// ---- 配置 ----
const DEFAULT_CFG = {
  exe: '',  // 首次使用请在启动面板选择后端，或填 config.json
  // 引擎统一从 backendDir（LM Studio 后端目录）自动扫描；自定义引擎按需加，默认留空。
  // 旧的自定义路径已随软件搬迁失效，不再作为默认值填回。
  engine: 'lm:llama.cpp-win-x86_64-nvidia-cuda13-avx2-2.85.0',
  engines: [],
  model: '',
  modelDirs: [
    // 模型目录按需添加（也可在界面里扫描/导入）
    // 模型目录按需添加（也可在界面里扫描/导入）
  ],
  extraModelDirs: [],   // 用户手动添加的额外模型目录
  extraModelFiles: [],  // 用户手动添加的单个 GGUF 文件

  serverPort: 8687,
  host: '127.0.0.1',
  // 启动参数
  ngl: -1,          // GPU 层数，-1=全部
  ctx: 16384,       // 上下文
  flashAttn: 'on',  // on/off/auto
  fit: 'on',        // 自动适配显存
  fitTarget: 1024,  // MiB 余量
  cacheReuse: 0,     // 部分模型/上下文不支持，默认关闭避免警告（需要时可手动开）
  threads: -1,
  batch: 2048,
  ubatch: 512,
  jinja: true,
  reasoning: 'auto',      // on/off/auto —— 思考模式
  reasoningEffort: 'default', // default/minimal/low/medium/high/xhigh
  reasoningBudget: -1,    // 思考 token 预算，-1=不限
  parallel: 1,
  extra: '',        // 额外参数字符串
  // LM Studio 后端目录：扫描其中的 llama.cpp 引擎包，全部接入引擎下拉
  // （每个版本一个文件夹，同一个变体只把版本号最高的标为“最新”）
  backendDir: path.join(process.env.USERPROFILE || process.env.HOME || '', '.lmstudio', 'extensions', 'backends'),
  engineName: '',   // 当前引擎展示名（扫描出来的引擎不在 engines 数组里，靠这个记住名字）
  // 推理加速（都是启动参数）
  kvType: 'q8_0',       // KV 缓存精度：q8_0 推荐 / f16 最准 / q4_0 最省
  specType: 'ngram-mod', // 投机解码：'' 关闭 / ngram-mod（通用，任何模型可用）/ draft-mtp（需 MTP 头）
  specNgramMatch: 24,   // ngram-mod 索引长度（LocModel 实测值，也是后端默认）
  specNgramMin: 48,
  specNgramMax: 64,
  autoRestart: false,   // 进程异常退出时自动重启（最多连续 3 次）
  // 第三方（云端）OpenAI 兼容 API。baseUrl 要带版本路径，如 https://api.deepseek.com/v1
  // 存本地 config.json；返回给前端时 apiKey 只给尾号，避免整串暴露在页面/日志里
  providers: []
};
function loadCfg() {
  let c;
  try { c = Object.assign({}, DEFAULT_CFG, JSON.parse(fs.readFileSync(CFG_FILE, 'utf8'))); }
  catch (e) { c = Object.assign({}, DEFAULT_CFG); }
  // 引擎规范化：engines 缺失时回落默认；exe 与当前选中引擎不一致时以引擎为准
  if (!Array.isArray(c.engines)) c.engines = DEFAULT_CFG.engines.slice();  // 空数组合法：扫描出的后端已够用，别把失效旧路径填回来
  // 失效的自定义引擎路径（软件搬迁/用户删目录）直接剔除，避免旧页面回写后又在列表里冒出来
  c.engines = c.engines.filter(e => e && e.exe && fs.existsSync(e.exe));
  const curEng = c.engines.find(e => e.id === c.engine);
  if (curEng && curEng.exe && curEng.exe !== c.exe) c.exe = curEng.exe;
  return c;
}
function saveCfg(c) {
  const merged = Object.assign({}, loadCfg(), c);
  // 自愈：任何来源（含旧页面回写）带来的失效自定义引擎路径，落盘前一律剔除
  if (Array.isArray(merged.engines))
    merged.engines = merged.engines.filter(e => e && e.exe && fs.existsSync(e.exe));
  fs.writeFileSync(CFG_FILE, JSON.stringify(merged, null, 2), 'utf8');
  return merged;
}
let CFG = loadCfg();

// ---- 日志 ----
function log(level, tag, msg) {
  const d = new Date();
  const day = `${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,'0')}-${String(d.getDate()).padStart(2,'0')}`;
  const ts = `${String(d.getHours()).padStart(2,'0')}:${String(d.getMinutes()).padStart(2,'0')}:${String(d.getSeconds()).padStart(2,'0')}.${String(d.getMilliseconds()).padStart(3,'0')}`;
  const line = `[${ts}] [${level}] [${tag}] ${msg}\n`;
  try { fs.appendFileSync(path.join(LOG_DIR, day + '.log'), line); } catch (e) {}
  process.stdout.write(line);
}

// 兜底护栏：云端 API 断流/超时/客户端点停止，都会抛出 Promise 拒绝。
// Node 22 默认把未处理的拒绝当致命错误 → 整个控制台直接退出（2026-12-01 20:32 就是这么崩的）。
// 这是本机控制台，宁可记一条日志继续跑，也不能因为对方服务器掐了连接就全挂。
process.on('unhandledRejection', (e) => {
  try { log('WARN','guard', '未处理的 Promise 异常（已忽略，进程继续）：' + ((e && (e.message || e.toString())) || e)); } catch (_) {}
});
process.on('uncaughtException', (e) => {
  try { log('ERROR','guard', '未捕获异常（已忽略，进程继续）：' + ((e && (e.stack || e.message)) || e)); } catch (_) {}
});

// ---- 子进程管理 ----
let child = null;
let childStartAt = 0;
// 后端进程"实际"加载的模型。绝不能拿 config.json 的 model 来代替：
// btnLaunch 的流程是先写 /config 再调 /switch-model，若用 cfg.model 判断，
// 配置一写就会误判"已经在跑这个模型"→ 直接返回 already，模型根本没加载。
let childModel = '';
let lastExit = null;
// 模型架构不被当前后端支持时自动轮换后端（每个模型每轮只试一遍，避免死循环）
let archFallbackTried = new Set();
let archFallbackFor = '';
let restartCount = 0;   // 连续崩溃自动重启计数（稳定运行 60 秒后清零）
const BACKEND_LOG = path.join(LOG_DIR, 'llama-server.log');
// 模型能力探测：KV 缓存真实精度 + 是否支持 MTP，都只有"实际加载一次"才能确定。
// llama.cpp 日志里：
//   KV  → `llama_kv_cache: size = ... K (q8_0): ..., V (q8_0)` 或 K (f16)
//   MTP → `context type MTP requested but model doesn't contain MTP layers`（不支持）
//         或 `creating MTP draft context against ...`（支持）
// 默认 verbosity 不打印这些，所以用一次独立 CPU 探测进程（-ngl 0 不占显存）抓日志，
// 结果按模型路径缓存到 model-caps.json，界面直接显示确定值，不再写"以日志为准"。
const CAPS_FILE = path.join(LOG_DIR, 'model-caps.json');
let modelCaps = {};   // { [模型全路径]: { kv:{k,v,ok}, mtp:bool, at } }
try { modelCaps = JSON.parse(fs.readFileSync(CAPS_FILE, 'utf8')) || {}; } catch (e) { modelCaps = {}; }
function saveCaps() { try { fs.writeFileSync(CAPS_FILE, JSON.stringify(modelCaps, null, 2)); } catch (e) {} }

// 用探测进程抓一次模型能力。cb(caps) 回调；失败则不缓存，下次启动再试。
function probeModelCaps(model, cb) {
  const cfg = loadCfg();
  if (!cfg.exe || !fs.existsSync(cfg.exe) || !model || !fs.existsSync(model)) return cb && cb(null);
  const port = 18800 + Math.floor(Math.random() * 500);
  // 注意：spawn(exe, args) 里 args 不能再含 exe 本身，否则 llama-server 报 invalid argument
  const args = ['-m', model, '-c', '512', '-ngl', '0', '-t', '2',
    '-ctk', 'q8_0', '-ctv', 'q8_0', '--spec-type', 'draft-mtp',
    '--host', '127.0.0.1', '--port', String(port), '-lv', '5'];
  const vd = lmVendorDir(cfg.exe);
  const env = Object.assign({}, process.env);
  if (vd) env.PATH = vd + ';' + (env.PATH || env.Path || '');
  let proc;
  try {
    proc = spawn(cfg.exe, args, { cwd: path.dirname(cfg.exe), env, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
  } catch (e) { return cb && cb(null); }
  let buf = '', done = false, timer;
  const finish = (caps) => {
    if (done) return; done = true;
    clearTimeout(timer);
    try { proc.kill(); } catch (e) {}
    cb && cb(caps);
  };
  const scan = () => {
    const kvLine = buf.split(/\r?\n/).find(l => /llama_kv_cache:/.test(l) && /cells/.test(l) && /\bK\s*\(/.test(l));
    let kv = null;
    if (kvLine) {
      const k = /\bK\s*\(\s*([a-z0-9_]+)\s*\)/i.exec(kvLine);
      const v = /\bV\s*\(\s*([a-z0-9_]+)\s*\)/i.exec(kvLine);
      if (k) {
        const kk = k[1].toLowerCase(), vv = v ? v[1].toLowerCase() : kk;
        kv = { k: kk, v: vv, ok: kk !== 'f16' && kk !== 'bf16' };
      }
    }
    // MTP：明确报"不含 MTP 层"=不支持；出现 creating MTP draft context = 支持
    let mtp = null;
    if (/doesn't contain MTP layers|does not contain MTP layers|no MTP layers/i.test(buf)) mtp = false;
    else if (/creating MTP draft context|MTP draft context (created|initialized)/i.test(buf)) mtp = true;
    if (kv && mtp !== null) finish({ kv, mtp, at: Date.now() });
  };
  const onData = chunk => { buf += chunk.toString('utf8'); if (buf.length > 4e6) buf = buf.slice(-2e6); scan(); };
  proc.stdout.on('data', onData);
  proc.stderr.on('data', onData);
  proc.on('error', () => finish(null));
  proc.on('exit', () => { scan(); finish(null); });
  timer = setTimeout(() => finish(null), 45000);
}
function refreshCaps(model) {
  if (!model || (modelCaps[model] && Date.now() - modelCaps[model].at < 7 * 864e5)) return; // 7天内已探测过
  probeModelCaps(model, caps => {
    if (!caps) return;
    modelCaps[model] = caps; saveCaps();
    log('INFO', 'caps', `${path.basename(model)}：KV ${caps.kv.ok ? caps.kv.k.toUpperCase() + ' 已生效' : '回落 ' + caps.kv.k.toUpperCase()} · MTP ${caps.mtp ? '支持' : '不支持'}`);
  });
}

// 用端口反查后端 PID（控制台重启后 child 变量丢失，靠这个认领已在跑的 llama-server）
async function findBackendPid(){
  try{
    const { stdout } = await execFileAsync('netstat', ['-ano','-p','TCP'], { timeout:3000, windowsHide:true });
    const line = stdout.split(/\r?\n/).find(l => l.includes(':'+CFG.serverPort+' ') && /LISTENING/i.test(l));
    if(line){ const pid=parseInt(line.trim().split(/\s+/).pop(),10); if(pid && pid!==process.pid) return pid; }
  }catch(e){}
  return null;
}
// 启动时认领已存在的后端：找到 pid 且 /health 通，就把它当 child 接管
async function adoptExisting(){
  try{
    const r = await fetch(`http://${CFG.host}:${CFG.serverPort}/health`, { signal: AbortSignal.timeout(1500) });
    if(!r.ok) return false;
    const pid = await findBackendPid();
    if(!pid) return false;
    // 伪造成 child 对象（只有 pid/kill 被用到；unref/on 无需）
    child = { pid, kill: sig => { try{ process.kill(pid, sig||'SIGTERM'); }catch(e){} }, on: ()=>{} };
    childStartAt = Date.now();
    // 认领时 config 里的 model 未必可信（可能刚被 /config 改过），以 /props 的实际值为准
    try{
      const pr = await fetch(`http://${CFG.host}:${CFG.serverPort}/props`, { signal: AbortSignal.timeout(2000) });
      if(pr.ok){ const pj = await pr.json(); childModel = pj.model_path || CFG.model || ''; }
      else childModel = CFG.model || '';
    }catch(e){ childModel = CFG.model || ''; }
    log('INFO','launch', `认领已运行的后端 pid=${pid} 端口=${CFG.serverPort}`);
    return true;
  }catch(e){ return false; }
}

function isChildAlive() {
  if (!child || !child.pid) return false;
  try { process.kill(child.pid, 0); return true; } catch (e) { return false; }
}
// 物理核数：8 核 16 线程的 CPU 要传 8 而不是 16（SMT 超订阅对推理是负收益）
let _physCores = 0;
function physicalCores(){
  if (_physCores) return _physCores;
  try {
    const { execFileSync } = require('child_process');
    const out = execFileSync('powershell.exe',
      ['-NoProfile','-NonInteractive','-Command','(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum'],
      { timeout: 6000, windowsHide: true }).toString().trim();
    const n = parseInt(out, 10);
    if (n > 0) { _physCores = n; return n; }
  } catch (e) {}
  _physCores = Math.max(1, Math.round(require('os').cpus().length / 2));
  return _physCores;
}
// 不同 llama.cpp 版本的卸载参数不同：老版 --no-mmap，新版（1.1+）改成 --load-mode none。
// 传错会秒退 "invalid argument"。按 exe 缓存一次探测结果，避免每次启动都跑 --help。
const mmapCaps = new Map();
function mmapCap(exe){
  if (!exe) return 'none';
  if (mmapCaps.has(exe)) return mmapCaps.get(exe);
  let cap = 'none';  // 探测失败就不传卸载参数，让后端用默认（最安全）
  try {
    const { spawnSync } = require('child_process');
    const r = spawnSync(exe, ['--help'], { windowsHide:true, timeout:4000, maxBuffer:2*1024*1024, encoding:'utf8' });
    const out = String(r.stdout||'') + String(r.stderr||'');
    // 关键：新版只有 --load-mode，没有 --no-mmap；老版反之
    if (/--load-mode\b/i.test(out) && !/--no-mmap\b/i.test(out)) cap='load-mode';
  } catch(e) {}
  mmapCaps.set(exe, cap);
  log('INFO','launch',`后端卸载参数能力：${path.basename(path.dirname(exe))} → ${cap}`);
  return cap;
}
function noMmapArg(exe){ const c=mmapCap(exe); return c==='load-mode' ? ['--load-mode','none'] : c==='no-mmap' ? ['--no-mmap'] : []; }

function buildArgs(cfg) {
  const a = [
    '-m', cfg.model,
    '-c', String(cfg.ctx),
    '--host', cfg.host,
    '--port', String(cfg.serverPort)
  ];
  if (cfg.ngl !== undefined && cfg.ngl !== null && cfg.ngl !== '') a.push('-ngl', String(cfg.ngl));
  if (cfg.flashAttn && cfg.flashAttn !== 'auto') a.push('-fa', cfg.flashAttn);
  if (cfg.fit && cfg.fit !== 'off') { a.push('--fit', cfg.fit); a.push('--fit-target', String(cfg.fitTarget)); }
  if (cfg.cacheReuse > 0) a.push('--cache-reuse', String(cfg.cacheReuse));
  // 卸载方式：默认走 mmap（按需从硬盘读）。
  // always=强制全量读进内存；auto=模型装得进内存才读进内存（读进内存时运行更稳，不会被页缓存回收拖慢）
  if (cfg.mmapMode === 'never') { /* 已自动关掉：不传任何卸载参数 */ }
  else if (cfg.mmapMode === 'always') a.push(...noMmapArg(cfg.exe));
  else if (cfg.mmapMode === 'auto' || cfg.mmapMode === undefined) {
    try {
      const sz = fs.statSync(cfg.model).size;
      if (sz < require('os').totalmem() * 0.75) a.push(...noMmapArg(cfg.exe));
    } catch (e) {}
  }
  // 线程数：不填就用物理核数（本机 7745HX = 8 核 16 线程，传 8 而不是 16）
  const nThreads = cfg.threads > 0 ? cfg.threads : physicalCores();
  if (nThreads > 0) a.push('-t', String(nThreads));
  if (cfg.batch > 0) a.push('-b', String(cfg.batch));
  if (cfg.ubatch > 0) a.push('-ub', String(cfg.ubatch));
  if (cfg.jinja) a.push('--jinja');
  // KV 缓存精度：非 f16 才显式传（f16 是后端默认，传了反而多余）
  if (cfg.kvType && cfg.kvType !== 'f16') {
    a.push('-ctk', String(cfg.kvType));
    // V 量化要求 flash-attn；FA 关掉时只量化 K，避免启动失败
    if (!(cfg.kvType === 'q4_0' && cfg.flashAttn === 'off')) a.push('-ctv', String(cfg.kvType));
  }
  // 投机解码：
  //  - ngram-mod：从已生成的文本里建 n-gram 索引猜后续，任何模型都能用，不需要 draft 模型。
  //    实测本机 4B 模型 30 t/s → 94 t/s（预热后约 3 倍）。参数沿用 LocModel 的 24/48/64（也是后端默认值）。
  //  - draft-mtp：需要模型自带 MTP 头，普通 GGUF 会启动失败，由 exit 处理自动关掉重试。
  if (cfg.specType) {
    const spec = String(cfg.specType);
    a.push('--spec-type', spec);
    if (spec.includes('ngram-mod') || spec === 'ngram') {
      a.push('--spec-ngram-mod-n-match', String(cfg.specNgramMatch || 24));
      a.push('--spec-ngram-mod-n-min',   String(cfg.specNgramMin   || 48));
      a.push('--spec-ngram-mod-n-max',   String(cfg.specNgramMax   || 64));
    }
  }
  if (cfg.reasoning && cfg.reasoning !== 'auto') a.push('--reasoning', cfg.reasoning);
  if (cfg.reasoningEffort && cfg.reasoningEffort !== 'default') a.push('--reasoning-effort', cfg.reasoningEffort);
  if (typeof cfg.reasoningBudget === 'number' && cfg.reasoningBudget !== -1) a.push('--reasoning-budget', String(cfg.reasoningBudget));
  if (cfg.parallel > 1) a.push('-np', String(cfg.parallel));
  if (cfg.extra && cfg.extra.trim()) a.push(...cfg.extra.trim().split(/\s+/));
  return a;
}
// LM Studio 的 llama-server.exe 只有 20KB，是个启动器：CUDA/Vulkan 运行库（cudart64_12.dll 等）
// 不在 exe 同目录，而在 backends/vendor/<包名>/ 下。LM Studio 自己启动时会把这个目录加进 PATH；
// 我们直接 spawn 会以 0xC0000135（STATUS_DLL_NOT_FOUND）21ms 秒退，所以这里照做。
function lmVendorDir(exe){
  try{
    const dir = path.dirname(exe);
    const base = path.dirname(dir);   // …\extensions\backends
    if (path.basename(base).toLowerCase() !== 'backends') return '';
    if (!/^llama\.cpp-/i.test(path.basename(dir))) return '';   // 只处理扫描到的 LM Studio 后端
    const mfFile = path.join(dir, 'backend-manifest.json');
    if (!fs.existsSync(mfFile)) return '';
    const mf = JSON.parse(fs.readFileSync(mfFile, 'utf8'));
    const pkg = (mf.vendor_lib_package_names || [])[0];
    if (!pkg) return '';
    const vd = path.join(base, 'vendor', pkg);
    return fs.existsSync(vd) ? vd : '';
  }catch(e){ return ''; }
}
function startServer() {
  if (isChildAlive()) return { ok: true, pid: child.pid, already: true, port: CFG.serverPort };
  const cfg = loadCfg();
  if (archFallbackFor !== cfg.model) { archFallbackTried.clear(); archFallbackFor = cfg.model; }
  if (!cfg.exe || !fs.existsSync(cfg.exe)) return { ok: false, error: 'llama-server.exe 不存在：' + cfg.exe };
  if (!cfg.model || !fs.existsSync(cfg.model)) return { ok: false, error: '模型文件不存在：' + cfg.model };
  // 端口清场：若有"不受本控制台管"的残留后端占着端口，直接 spawn 会秒退
  // （日志里只留 'couldn't bind HTTP server socket'），表现就是"后端拉不起来"。
  const occ = portOwner();
  if (occ) {
    if (/llama/i.test(occ.name)) {
      try { execFileSyncSafe('taskkill', ['/PID', String(occ.pid), '/F', '/T']); } catch (e) {}
      log('WARN', 'launch', `端口 ${CFG.serverPort} 被残留后端占用（pid=${occ.pid} ${occ.name}），已强制结束并重新启动`);
      sleepSync(700);
      child = null;
    } else {
      log('ERROR', 'launch', `端口 ${CFG.serverPort} 被 ${occ.name || '未知进程'}(pid=${occ.pid}) 占用，无法启动`);
      return { ok: false, error: `端口 ${CFG.serverPort} 被 ${occ.name || '未知进程'}(pid ${occ.pid}) 占用，请先结束该进程` };
    }
  }
  const args = buildArgs(cfg);
  log('INFO', 'launch', '启动后端：' + cfg.exe + ' ' + args.join(' '));
  // LM Studio 后端需要 vendor 运行库目录在 PATH 里（否则缺 DLL 秒退）
  const vd = lmVendorDir(cfg.exe);
  const env = Object.assign({}, process.env);
  if (vd) {
    env.PATH = vd + ';' + (env.PATH || env.Path || '');
    log('INFO', 'launch', '注入 vendor 运行库：' + path.basename(vd));
  }
  try {
    const out = fs.openSync(BACKEND_LOG, 'a');
    // 记住本次启动前的日志长度：失败时只回显这次产生的输出，不会把上次运行的日志混进来
    let logStart = 0;
    try { logStart = fs.fstatSync(out).size; } catch(e) {}
    // 非 detached：后端是控制台的子进程，控制台退出时它也会跟着退出（避免孤儿进程占显存/内存）
    child = spawn(cfg.exe, args, { cwd: path.dirname(cfg.exe), env, detached: false, stdio: ['ignore', out, out], windowsHide: true });
    const myPid = child.pid;   // 闭包记住：用于识别"这是不是当前那个进程"的退出
    childStartAt = Date.now();
    childModel = cfg.model;   // 记录本次真正加载的模型
    lastExit = null;
    // 记录 pid 到文件，供下次启动时清理上次残留的孤儿后端
    try { fs.writeFileSync(path.join(LOG_DIR,'backend.pid'), String(child.pid)); } catch(e){}
    // 模型能力探测：等后端 health 就绪后，用独立 CPU 进程抓一次 KV 精度 + MTP 支持。
    // 只探测仍是当前进程的情况；结果按模型缓存 7 天，重复启动不再探测。
    (function probeWhenReady(tries){
      if (tries > 60 || !child || child.pid !== myPid || !isChildAlive()) return;
      fetch(`http://${CFG.host}:${CFG.serverPort}/health`, { signal: AbortSignal.timeout(1200) })
        .then(r => { if (r.ok) { refreshCaps(cfg.model); return true; } return false; })
        .catch(() => false)
        .then(ready => { if (!ready) setTimeout(() => probeWhenReady(tries + 1), 1000); });
    })(0);
    child.on('exit', (code, sig) => {
      const livedMs = childStartAt ? Date.now() - childStartAt : 0;
      // 主动停止或被新进程取代时，这个 exit 属于旧进程，绝不能触发重启
      const superseded = !child || child.pid !== myPid;
      if(!superseded) childModel = '';   // 进程没了，就不存在"已加载的模型"
      lastExit = { code, sig, at: Date.now(), livedMs };
      log('WARN', 'launch', `后端退出 code=${code} sig=${sig} 存活 ${livedMs}ms`);
      if (!superseded && code && livedMs < 180000) {
        const rawTail = tailFile(BACKEND_LOG, 8192, logStart);
        // 投机解码：模型不带 MTP 头时必然启动失败。实测进程会活 30 秒才报错，
        // 不能只看 15 秒的阈值，否则永远等不到回退（界面就一直卡在"加载中"）。
        if (/draft-mtp/i.test(loadCfg().specType||'') && /MTP|spec-type|speculative/i.test(rawTail)) {
          const c0 = loadCfg();
          c0.specType = ''; CFG = saveCfg(c0);
          lastExit.fatal = 'spec_unsupported';
          lastExit.hint = '这个模型不带 MTP 层，MTP 投机解码用不了。已自动关掉并重启后端（通用 ngram 模式任何模型都能用）。';
          log('WARN', 'launch', '模型不支持 MTP 投机解码，已自动关闭并重启后端');
          setTimeout(() => { try { if (!isChildAlive()) startServer(); } catch (e) {} }, 900);
          try { const f = path.join(LOG_DIR, 'backend.pid'); if (fs.existsSync(f)) fs.unlinkSync(f); } catch (e) {}
          return;
        }
        const tail = rawTail.split(/\r?\n/).filter(Boolean).slice(-5).join(' | ');
        // 模型文件格式不被支持：给出人话，而且绝不自动重试（重试必然再失败，白等 3 轮）
        const fmt = /invalid ggml type (\d+)/i.exec(rawTail);
        if (fmt) {
          lastExit.fatal = 'model_format';
          lastExit.hint = `该模型的量化格式不被当前 llama.cpp 支持（ggml type ${fmt[1]}，标准范围 0-44）。`
            + `常见于 LM Studio 私有 PTQ / 三值量化（如 *-PTQ1_0.gguf），只能在 LM Studio 里运行。`
            + `请换 Q4_K_M / Q5_K_M / Q8_0 等标准量化版本。`;
          log('ERROR', 'launch', '模型格式不兼容：' + lastExit.hint);
          try { const f=path.join(LOG_DIR,'backend.pid'); if(fs.existsSync(f)) fs.unlinkSync(f); } catch(e){}
          return;   // 不进入自动重启/投机解码重试
        }
        // 模型架构不被当前 llama.cpp 认识（如 sensenova_loop）：换几个后端都是同一个核心版本，
        // 重试一百次也没用。要明确告诉用户"文件没坏、引擎太旧 / 换模型"，别让它无限重启。
        const arch = /unknown model architecture:\s*'([^']+)'/i.exec(rawTail);
        if (arch) {
          // 自动匹配：当前后端不认识这个架构 → 换下一个（魔改版优先），每模型每轮只试一遍
          archFallbackTried.add(CFG.engine || '');
          const candidates = allEngines()
            .filter(e => e.exists !== false && !archFallbackTried.has(e.id))
            .sort((x,y) => ((y.mod?1:0)-(x.mod?1:0)) || String(y.version||'').localeCompare(String(x.version||''), undefined, {numeric:true}));
          if (candidates.length) {
            const next = candidates[0];
            archFallbackTried.add(next.id);
            const c0 = loadCfg();
            c0.engine=next.id; c0.exe=next.exe; c0.engineName=next.name; CFG=saveCfg(c0);
            lastExit.fatal='trying_other_engine';
            lastExit.hint=`架构「${arch[1]}」当前后端不支持，已自动切换到「${next.name}」重试…`;
            log('WARN','launch', lastExit.hint);
            try { const f=path.join(LOG_DIR,'backend.pid'); if(fs.existsSync(f)) fs.unlinkSync(f); } catch(e){}
            setTimeout(()=>{ try{ if(!isChildAlive()) startServer(); }catch(e){} },900);
            return;
          }
          archFallbackTried.clear();
          lastExit.fatal = 'unknown_arch';
          lastExit.hint = `这个模型的架构「${arch[1]}」本机所有后端都试过了仍不支持（文件本身没坏）。`
            + `请换一个受支持的模型（Qwen3.5 / DeepSeek-V4 / K2 / Gemma 4），或升级到更新的 llama.cpp 后端。`;
          log('ERROR', 'launch', '模型架构不受支持：' + lastExit.hint);
          try { const f=path.join(LOG_DIR,'backend.pid'); if(fs.existsSync(f)) fs.unlinkSync(f); } catch(e){}
          return;
        }
        if (tail) { lastExit.tail = tail; log('ERROR', 'launch', '后端启动失败原因：' + tail); }
        else log('ERROR', 'launch', `后端启动退出 code=${code}（无输出，常见原因：缺 DLL / 参数不被该版本支持 / 显存不足）`);
      }
      if (livedMs > 60000) restartCount = 0;   // 跑够久算稳定，重置崩溃计数
      if (!superseded && code) {
        const c = loadCfg();
        // 卸载参数：不同版本 llama.cpp 的 --no-mmap / --load-mode 不通用。
        // 万一探测没准导致启动失败，自动关掉卸载方式再试一次（LocModel 的「用不了就不硬来」策略）。
        if (livedMs < 15000 && /invalid argument:\s*--(no-mmap|load-mode)/i.test(tail||'') && c.mmapMode !== 'never') {
          c.mmapMode = 'never'; CFG = saveCfg(c);
          mmapCaps.delete(c.exe);   // 清掉错误的能力缓存，下次重新探测
          lastExit.fatal = 'mmap_disabled';
          lastExit.hint = '这个后端不支持当前的内存卸载参数，已自动关掉并重启（不影响生成质量，只是加载方式变了）。';
          log('WARN', 'launch', '卸载参数不被支持，已自动关闭并重启后端');
          setTimeout(() => { try { if (!isChildAlive()) startServer(); } catch(e){} }, 700);
          try { const f=path.join(LOG_DIR,'backend.pid'); if(fs.existsSync(f)) fs.unlinkSync(f); } catch(e){}
          return;
        }
        // 投机解码：模型不带 MTP 头时必然启动失败 → 自动关掉并重试一次
        if (livedMs < 15000 && /draft-mtp/i.test(c.specType||'')) {
          c.specType = ''; CFG = saveCfg(c);
          log('WARN', 'launch', 'MTP 投机解码启动失败，已自动关闭并重试（模型可能不带 MTP；通用 ngram 不受影响）');
          setTimeout(() => { try { if (!isChildAlive()) startServer(); } catch(e){} }, 900);
          try { const f=path.join(LOG_DIR,'backend.pid'); if(fs.existsSync(f)) fs.unlinkSync(f); } catch(e){}
          return;
        }
        // 崩溃自动重启（连续 3 次为上限，避免坏模型无限重启占资源）
        if (c.autoRestart && restartCount < 3) {
          restartCount++;
          log('WARN', 'launch', `进程异常退出，3 秒后自动重启（第 ${restartCount}/3 次）`);
          setTimeout(() => { try { if (!isChildAlive()) startServer(); } catch(e){} }, 3000);
        }
      }
      try { const f=path.join(LOG_DIR,'backend.pid'); if(fs.existsSync(f)) fs.unlinkSync(f); } catch(e){}
    });
    return { ok: true, pid: child.pid, args, port: cfg.serverPort };
  } catch (e) {
    log('ERROR', 'launch', '启动失败：' + e.message);
    return { ok: false, error: e.message };
  }
}
function stopServer() {
  // 不管 child 对象状态如何，都从端口反查真实 pid —— 避免"显示已停但进程还在占显存/内存"
  let pid = child && isChildAlive() ? child.pid : null;
  // 同步反查端口（stop 是同步函数，用 netstat 的同步方式不可行，这里用 child 优先，异步接口补端口反查）
  if (!pid && child && child.pid) pid = child.pid;
  if (!pid) {
    // 连 child 都没有，尝试从已知 pid 文件读
    try { const f = path.join(LOG_DIR,'backend.pid'); if (fs.existsSync(f)) pid = parseInt(fs.readFileSync(f,'utf8').trim(),10)||null; } catch(e){}
  }
  if (!pid) {
    // 最后兜底：直接问端口。残留孤儿后端没有 child、pid 文件也被清了，
    // 不走这一步就会出现"点停止说未运行、点启动说端口占用"的死锁。
    const occ = portOwner();
    if (occ && /llama/i.test(occ.name)) pid = occ.pid;
  }
  if (!pid) return { ok:false, error:'后端未在运行' };
  // Windows 上 process.kill 对 detached 的 llama-server 不可靠，用 taskkill /F 强杀
  try { execFileSyncSafe('taskkill', ['/PID', String(pid), '/F', '/T']); } catch (e) {}
  try { process.kill(pid); } catch (e) {}
  log('INFO', 'launch', '已停止后端 pid=' + pid);
  child = null;
  childModel = '';
  try { const f=path.join(LOG_DIR,'backend.pid'); if(fs.existsSync(f)) fs.unlinkSync(f); } catch(e){}
  lastExit = null;   // 停止后清除 lastExit，避免下次启动时误报"异常退出"
  return { ok: true, pid };
}
function execFileSyncSafe(cmd, args){
  const { spawnSync } = require('child_process');
  return spawnSync(cmd, args, { windowsHide:true, timeout:5000 });
}
// 同步等待（用于"杀掉占端口的进程"后等它真正释放 socket 再 spawn）
function sleepSync(ms){
  try { Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms); } catch(e){}
}
// 读文件末尾若干字节（后端日志可能很大，只取尾部用于报错回显）；from 用于只看本次启动之后的输出
function tailFile(f, bytes, from){
  let fd = null;
  try{
    fd = fs.openSync(f, 'r');
    const st = fs.fstatSync(fd);
    const start = Math.max(Number(from) || 0, st.size - bytes);
    const len = st.size - start;
    if (len <= 0) return '';
    const buf = Buffer.alloc(len);
    fs.readSync(fd, buf, 0, len, start);
    return buf.toString('utf8');
  }catch(e){ return ''; }
  finally { if (fd !== null) { try{ fs.closeSync(fd); }catch(e){} } }
}
// 反查后端端口当前是谁在监听（同步，供 start/stop 使用）
// 这是"后端拉不起来"的关键：端口若被上次残留的 llama-server 占着，
// 新进程会 'couldn't bind HTTP server socket' 秒退，而 child 为 null 时 stop 也杀不掉它。
function portOwner(){
  try{
    const r = execFileSyncSafe('netstat', ['-ano','-p','TCP']);
    const line = String(r.stdout || '').split(/\r?\n/)
      .find(l => l.includes(':'+CFG.serverPort+' ') && /LISTENING/i.test(l));
    if (!line) return null;
    const pid = parseInt(line.trim().split(/\s+/).pop(), 10);
    if (!pid || pid === process.pid) return null;
    let name = '';
    try{
      const t = execFileSyncSafe('tasklist', ['/FI','PID eq '+pid,'/FO','CSV','/NH']);
      name = (String(t.stdout || '').match(/"([^"]+)"/) || [])[1] || '';
    }catch(e){}
    return { pid, name };
  }catch(e){ return null; }
}

// ---- LM Studio 后端扫描 ----
// LM Studio 后端目录下每个版本一个文件夹（如 llama.cpp-win-x86_64-nvidia-cuda12-avx2-x.y.z），
// 全部接入引擎下拉；同一变体（cuda12/cuda13/cuda/vulkan/cpu）只在最新版上打“最新”标，
// 旧版本默认折叠，避免下拉长得像天书。
const LM_BACKENDS_DIR = path.join(process.env.USERPROFILE || process.env.HOME || '', '.lmstudio', 'extensions', 'backends');
const ENGINE_GROUP_LABEL = { custom:'自定义引擎', cuda12:'CUDA 12', cuda13:'CUDA 13', cuda:'CUDA（通用）', vulkan:'Vulkan', cpu:'CPU（无 GPU）' };
const ENGINE_GROUP_ORDER = ['custom','cuda12','cuda13','cuda','vulkan','cpu'];
function cmpVersion(a, b){
  const pa = String(a||'').split('.').map(n => parseInt(n,10) || 0);
  const pb = String(b||'').split('.').map(n => parseInt(n,10) || 0);
  for (let i = 0; i < Math.max(pa.length, pb.length); i++){
    const d = (pb[i]||0) - (pa[i]||0);
    if (d) return d;
  }
  return 0;
}
function backendVariant(dirName, mf){
  const n = String(dirName).toLowerCase();
  let key = 'cpu', device = 'CPU';
  // 官方目录写 cuda12/cuda13，魔改目录常写 cuda-12.4 / cuda-13.0，两种都要认
  const cu = (n.match(/cuda[-\s_]?(1[23])/)||[])[1];
  if (/vulkan/.test(n)) { key = 'vulkan'; device = 'Vulkan'; }
  else if (cu === '13') { key = 'cuda13'; device = 'CUDA 13'; }
  else if (cu === '12') { key = 'cuda12'; device = 'CUDA 12'; }
  else if (/cuda/.test(n)) { key = 'cuda'; device = 'CUDA（通用）'; }
  const isa = (((mf||{}).cpu||{}).instruction_set_extensions||[]).join('+') || 'AVX2';
  return { key, device, isa };
}
function scanLmBackends(){
  const dir = CFG.backendDir || LM_BACKENDS_DIR;
  const out = [];
  let ents = [];
  try { ents = fs.readdirSync(dir, { withFileTypes:true }); } catch(e) { return out; }
  for (const e of ents){
    if (!e.isDirectory()) continue;
    const full = path.join(dir, e.name);
    const exe = path.join(full, 'llama-server.exe');
    // 判定标准：目录里有 llama-server.exe 就是可启动后端。
    // vendor / cudart-* 这类纯依赖目录没有 exe，自动跳过；魔改版目录（openset-GPU、
    // llama-prism-b12232-...）以前被 ^llama\.cpp- 过滤掉，现在一并收进来。
    if (!fs.existsSync(exe)) continue;
    let mf = null;
    try { mf = JSON.parse(fs.readFileSync(path.join(full,'backend-manifest.json'),'utf8')); } catch(e) {}
    if (mf && mf.engine && mf.engine !== 'llama.cpp') continue;   // 语音识别/TTS 等非对话引擎跳过
    const stock = /^llama\.cpp-/i.test(e.name);
    const ver = ((e.name.match(/-(\d+\.\d+\.\d+)$/)||[])[1]) || (mf && mf.version)
      || ((e.name.match(/b\d{4,5}/i)||[])[0] || '');
    const v = backendVariant(e.name, mf);
    if (stock){
      out.push({
        id:'lm:' + e.name, exe, dir:e.name, version:ver,
        device:v.device, isa:v.isa, group:v.key,
        name:`${v.device} · v${ver}`
      });
    } else {
      // 目录名不是官方格式 = 魔改/改名版：单独一组，显示自己的名字而不是笼统的"CUDA 12"
      const tag=(e.name.match(/b\d{4,5}/i)||[])[0] || '';
      const label=/openset/i.test(e.name) ? 'OpenSet-GPU 魔改版'
        : /prism/i.test(e.name) ? 'llama-prism 魔改版' : e.name;
      out.push({
        id:'lm:' + e.name, exe, dir:e.name, version:tag, mod:true,
        device:v.device, isa:v.isa, group:'mod', groupLabel:'魔改版后端',
        name:label+(tag?' · '+tag:'')+(v.device!=='CPU'?' · '+v.device:'')
      });
    }
  }
  return out;
}
// 合并引擎列表：用户自定义（魔改版等）+ LM Studio 扫描结果（按 exe 去重）
function allEngines(){
  const cfg = loadCfg();
  const customs = (cfg.engines || []).map(e => ({
    id:e.id, name:e.name, exe:e.exe, kind:'custom', group:'custom',
    device:'自定义', version:'', isa:'', latest:true,
    exists: fs.existsSync(e.exe || '')
  }));
  const seen = new Set(customs.map(c => String(c.exe||'').toLowerCase()));
  const scanned = scanLmBackends()
    .filter(s => !seen.has(s.exe.toLowerCase()))
    .map(s => Object.assign({ kind:'lm', latest:false, exists:true }, s));
  // 组内版本降序 → 首项即最新版
  const groups = {};
  for (const s of scanned) (groups[s.group] = groups[s.group] || []).push(s);
  for (const k in groups){
    groups[k].sort((a,b) => cmpVersion(a.version, b.version));
    if (groups[k][0]) groups[k][0].latest = true;
  }
  const all = customs.concat(scanned);
  all.forEach(e => { e.groupLabel = ENGINE_GROUP_LABEL[e.group] || e.group; });
  all.sort((a,b) =>
    ENGINE_GROUP_ORDER.indexOf(a.group) - ENGINE_GROUP_ORDER.indexOf(b.group) ||
    cmpVersion(a.version, b.version));
  return all;
}

// ---- 模型扫描 ----
let modelsCache = { at: 0, items: [] };
// ---- GGUF 元数据：读文件头里的张量表算真实参数量 ----
// 文件名经常不准：Gemma 的 "E4B" 是"等效 4B"，实际权重 7.5B+。只有读张量维度才准确。
const ggufCache = new Map();   // path -> { mtimeMs, size, info }

function readGgufInfo(file) {
  let st;
  try { st = fs.statSync(file); } catch (e) { return null; }
  const hit = ggufCache.get(file);
  if (hit && hit.mtimeMs === st.mtimeMs && hit.size === st.size) return hit.info;
  let fd = null;
  try {
    fd = fs.openSync(file, 'r');
    let off = 0, buf = Buffer.alloc(0);
    const need = (n) => {
      if (buf.length - off >= n) return;
      const want = Math.max(n - (buf.length - off), 4 << 20);   // 每次至少多读 4MB，减少拼接次数
      const chunk = Buffer.allocUnsafe(want);
      const got = fs.readSync(fd, chunk, 0, want, buf.length);
      if (!got && n > buf.length - off) throw new Error('EOF');
      buf = Buffer.concat([buf, chunk.subarray(0, got)]);
    };
    const u32 = () => { need(4); const v = buf.readUInt32LE(off); off += 4; return v; };
    const u64 = () => { need(8); const v = Number(buf.readBigUInt64LE(off)); off += 8; return v; };
    const str = () => { const n = u64(); need(n); const s = buf.toString('utf8', off, off + n); off += n; return s; };
    const skipVal = (t) => {
      switch (t) {
        case 0: case 1: case 7: need(1); off += 1; break;
        case 2: case 3: need(2); off += 2; break;
        case 4: case 5: case 6: need(4); off += 4; break;
        case 10: case 11: case 12: need(8); off += 8; break;
        case 8: str(); break;
        case 9: { const at = u32(); const n = u64(); for (let i = 0; i < n; i++) skipVal(at); break; }
        default: throw new Error('bad gguf type ' + t);
      }
    };
    need(4);
    if (buf.toString('latin1', 0, 4) !== 'GGUF') return null;
    off = 4;
    const ver = u32();
    const tensorCount = u64();
    const kvCount = u64();
    const meta = {};
    for (let i = 0; i < kvCount; i++) {
      const key = str();
      const t = u32();
      // 只留几个有用的标量，其余跳过（tokenizer 数组很大，不能全存）
      if (t === 8) { const v = str(); if (/architecture$/.test(key)) meta.arch = v; }
      else if (t === 4 || t === 5) {
        need(4); const v = buf.readInt32LE(off); off += 4;
        if (/block_count$/.test(key)) meta.layers = v;
        else if (/embedding_length$/.test(key)) meta.embd = v;
        else if (/head_count$/.test(key)) meta.heads = v;
        else if (/head_count_kv$/.test(key)) meta.headsKv = v;
      } else skipVal(t);
    }
    let params = 0;
    for (let i = 0; i < tensorCount; i++) {
      str();                                   // 张量名
      const nd = u32();
      let cnt = 1;
      for (let d = 0; d < nd; d++) cnt *= u64();
      u32(); u64();                            // ggml type / offset
      params += cnt;
    }
    const info = { params, ver, layers: meta.layers || 0, embd: meta.embd || 0,
                   heads: meta.heads || 0, headsKv: meta.headsKv || 0, arch: meta.arch || '' };
    ggufCache.set(file, { mtimeMs: st.mtimeMs, size: st.size, info });
    return info;
  } catch (e) {
    const info = { params: 0, err: e.message };
    ggufCache.set(file, { mtimeMs: st.mtimeMs, size: st.size, info });
    return info;
  } finally { if (fd !== null) { try { fs.closeSync(fd); } catch (e) {} } }
}

function scanModels(force) {
  if (!force && Date.now() - modelsCache.at < 60000) return modelsCache.items;
  const cfg = loadCfg(), items = [];
  const seen = new Set();
  const addFile = f => {
      if (!/\.gguf$/i.test(f)) return;
      if (/mmproj/i.test(path.basename(f))) return;
      if (seen.has(f)) return;
      seen.add(f);
      let size = 0;
      try { size = fs.statSync(f).size; } catch (e) {}
      const g = readGgufInfo(f);   // 真实参数量/层数（文件名不可信）
      items.push({ path: f, name: path.basename(f), dir: path.basename(path.dirname(f)), size,
        params: (g && g.params) || 0, layers: (g && g.layers) || 0, arch: (g && g.arch) || '' });
  };
  // 固定目录 + 用户添加的额外目录
  const dirs = (cfg.modelDirs || []).concat(cfg.extraModelDirs || []);
  for (const dir of dirs) {
    if (!dir || !fs.existsSync(dir)) continue;
    walk(dir, 4, addFile);
  }
  // 用户单独添加的模型文件
  for (const f of (cfg.extraModelFiles || [])) {
    try { if (fs.existsSync(f) && fs.statSync(f).isFile()) addFile(f); } catch (e) {}
  }
  // 排序：语言模型优先（排除 image/qwen-image 等绘图模型），再按体积从大到小
  const isImage = f => /image|qwen-image|mmproj|flux|sd-|sdxl/i.test(f.dir + '/' + f.name);
  items.sort((a, b) => (isImage(a) ? 1 : 0) - (isImage(b) ? 1 : 0) || b.size - a.size);
  modelsCache = { at: Date.now(), items };
  return items;
}
function walk(dir, depth, cb) {
  if (depth < 0) return;
  let ents = [];
  try { ents = fs.readdirSync(dir, { withFileTypes: true }); } catch (e) { return; }
  for (const e of ents) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) walk(p, depth - 1, cb);
    else if (e.isFile()) cb(p);
  }
}

// ---- Agent 内置工具 ----
// 工具描述遵循 OpenAI function calling 格式；前端据此生成 tools 参数传给 /v1/chat/completions
const BUILTIN_TOOLS = [
  {
    name: 'current_time',
    description: '获取当前的日期和时间（本机时区）。当用户问"现在几点/今天日期"时使用。',
    parameters: { type:'object', properties:{}, required:[] }
  },
  {
    name: 'calculator',
    description: '计算数学表达式，支持 + - * / % ** 和括号、常见函数(sqrt/abs/round/min/max)。例如 "sqrt(2)+3*4"。',
    parameters: { type:'object', properties:{ expression:{ type:'string', description:'要计算的数学表达式' } }, required:['expression'] }
  },
  {
    name: 'web_search',
    description: '联网搜索最新信息。当问题涉及时事、最新数据、你不确定的事实时使用。返回若干条结果的标题与摘要。',
    parameters: { type:'object', properties:{ query:{ type:'string', description:'搜索关键词' } }, required:['query'] }
  },
  {
    name: 'read_webpage',
    description: '读取指定网页的正文内容（去除 HTML 标签）。当用户给了网址或需要读取网页内容时使用。',
    parameters: { type:'object', properties:{ url:{ type:'string', description:'网页完整 URL（http/https）' } }, required:['url'] }
  },
  {
    name: 'read_file',
    description: '读取本机文本文件内容。用户明确要求读取某个文件时才使用。',
    parameters: { type:'object', properties:{ path:{ type:'string', description:'文件的完整绝对路径' } }, required:['path'] }
  },
  {
    name: 'list_directory',
    description: '列出本机某个文件夹下的文件和子文件夹。用户要求查看文件夹时使用。',
    parameters: { type:'object', properties:{ path:{ type:'string', description:'文件夹的完整绝对路径' } }, required:['path'] }
  },
  {
    name: 'write_file',
    description: '把文本写入本机文件（覆盖或追加）。仅在用户明确要求保存/写入文件时调用，务必先征得用户同意。',
    parameters: { type:'object', properties:{
      path:{ type:'string', description:'目标文件的完整绝对路径' },
      content:{ type:'string', description:'要写入的文本内容' },
      append:{ type:'boolean', description:'true=追加到末尾，false=覆盖（默认 false）' }
    }, required:['path','content'] }
  },
  {
    name: 'run_command',
    description: '在本机执行一条命令行命令并返回输出。仅在用户明确要求执行命令时调用，务必先征得用户同意。危险操作请谨慎。',
    parameters: { type:'object', properties:{
      command:{ type:'string', description:'要执行的命令' },
      cwd:{ type:'string', description:'工作目录（可选）' }
    }, required:['command'] }
  }
];

// 安全的数学表达式求值：只放行数字、运算符、括号与白名单函数，禁用其他标识符
function safeCalc(expr) {
  const s = String(expr||'').trim();
  if (!s || s.length > 500) throw new Error('表达式为空或过长');
  if (!/^[0-9+\-*/%().\s,a-zA-Z]+$/.test(s)) throw new Error('表达式含非法字符');
  const allowed = { sqrt:Math.sqrt, abs:Math.abs, round:Math.round, floor:Math.floor, ceil:Math.ceil,
    min:Math.min, max:Math.max, pow:Math.pow, sin:Math.sin, cos:Math.cos, tan:Math.tan, log:Math.log, exp:Math.exp, PI:Math.PI, E:Math.E };
  // 检查标识符是否穿透到全局作用域
  for (const m of s.matchAll(/[A-Za-z_][A-Za-z0-9_]*/g)) {
    if (!Object.prototype.hasOwnProperty.call(allowed, m[0])) {
      throw new Error('不允许的标识符：' + m[0]);
    }
  }
  const fn = new Function('M', 'with(M){ return (' + s + ') }');
  const v = fn(allowed);
  if (typeof v !== 'number' || !isFinite(v)) throw new Error('结果不是有效数字');
  return v;
}
function stripHTML(html) {
  return String(html||'')
    .replace(/<script[\s\S]*?<\/script>/gi,'').replace(/<style[\s\S]*?<\/style>/gi,'')
    .replace(/<[^>]+>/g,' ')    .replace(/&nbsp;|&ensp;|&emsp;|&#160;/g,' ').replace(/&amp;/g,'&')
    .replace(/&lt;/g,'<').replace(/&gt;/g,'>').replace(/&quot;/g,'"').replace(/&#(\d+);/g,'')
    .replace(/\s{2,}/g,' ').trim();
}
async function execBuiltin(name, args) {
  switch (name) {
    case 'current_time': {
      const d = new Date();
      const wd = ['日','一','二','三','四','五','六'][d.getDay()];
      return { ok:true, text:`${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,'0')}-${String(d.getDate()).padStart(2,'0')} ${String(d.getHours()).padStart(2,'0')}:${String(d.getMinutes()).padStart(2,'0')}:${String(d.getSeconds()).padStart(2,'0')} 星期${wd}` };
    }
    case 'calculator': {
      try { return { ok:true, text:String(safeCalc(args.expression)) }; }
      catch (e) { return { ok:false, text:'计算失败：'+e.message }; }
    }
    case 'web_search': {
      try {
        // 用 Bing 轻量搜索结果页，无需 API key；失败时给出可点击的搜索链接
        const q = encodeURIComponent(String(args.query||''));
        // 直接用 cn.bing.com：www.bing.com 在国内会 302 出"Object moved"中间页，fetch 跟随后拿到的是壳
        let url = 'https://cn.bing.com/search?q='+q;
        let r = await fetch(url, { headers:{'User-Agent':'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}, signal:AbortSignal.timeout(15000) });
        let html = await r.text();
        // 万一仍拿到 Object moved 壳，手动再跳一次
        if (/Object moved/i.test(html)) {
          const m = html.match(/href="(https:\/\/[a-z.]*bing\.com[^"]+)"/i);
          if (m) {
            r = await fetch(m[1].replace(/&amp;/g,'&'), { headers:{'User-Agent':'Mozilla/5.0'}, signal:AbortSignal.timeout(15000) });
            html = await r.text();
          }
        }
        // Bing 结果块：以 b_algo 为锚，宽松抓取块内第一个链接 + 文本
        const items = [...html.matchAll(/<li[^>]*class="[^"]*b_algo[^"]*"[^>]*>([\s\S]*?)<\/li>/gi)]
          .map(m=>m[1]).map(block=>{
            const link=(block.match(/<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/i)||[]);
            const title=stripHTML(link[2]||'');
            const url=link[1]||'';
            const snip=stripHTML((block.match(/<p[^>]*>([\s\S]*?)<\/p>/i)||[])[1]||'');
            return title?`${title}\n   ${url}\n   ${snip}`:'';
          }).filter(Boolean).slice(0,6).map((s,i)=>`${i+1}. ${s}`);
        if (!items.length) return { ok:true, text:`未解析到结果（可能被反爬）。可手动查看：https://cn.bing.com/search?q=${q}` };
        return { ok:true, text:items.join('\n\n') };
      } catch (e) { return { ok:false, text:'联网搜索失败：'+e.message }; }
    }
    case 'read_webpage': {
      try {
        const url = String(args.url||'');
        if (!/^https?:\/\//i.test(url)) return { ok:false, text:'仅支持 http/https 网址' };
        const r = await fetch(url, { headers:{'User-Agent':'Mozilla/5.0'}, signal:AbortSignal.timeout(20000) });
        const text = stripHTML(await r.text()).slice(0, 20000);
        return { ok:true, text:text || '(页面无正文)' };
      } catch (e) { return { ok:false, text:'读取网页失败：'+e.message }; }
    }
    case 'read_file': {
      try {
        const f = String(args.path||'');
        if (!path.isAbsolute(f)) return { ok:false, text:'请提供绝对路径' };
        const b = fs.readFileSync(f);
        const text = b.toString('utf8').slice(0, 50000);
        return { ok:true, text:text || '(空文件)', size:b.length };
      } catch (e) { return { ok:false, text:'读取失败：'+e.message }; }
    }
    case 'list_directory': {
      try {
        const d = String(args.path||'');
        if (!path.isAbsolute(d)) return { ok:false, text:'请提供绝对路径' };
        const items = fs.readdirSync(d, { withFileTypes:true }).slice(0,300);
        const text = items.map(x=>(x.isDirectory()?'📁 ':'📄 ')+x.name).join('\n');
        return { ok:true, text:text || '(空文件夹)' };
      } catch (e) { return { ok:false, text:'列目录失败：'+e.message }; }
    }
    case 'write_file': {
      try {
        const f = String(args.path||'');
        if (!path.isAbsolute(f)) return { ok:false, text:'请提供绝对路径' };
        fs.mkdirSync(path.dirname(f), { recursive:true });
        if (args.append) fs.appendFileSync(f, String(args.content||''), 'utf8');
        else fs.writeFileSync(f, String(args.content||''), 'utf8');
        return { ok:true, text:`已${args.append?'追加':'写入'} ${f}` };
      } catch (e) { return { ok:false, text:'写入失败：'+e.message }; }
    }
    case 'run_command': {
      try {
        const cmd = String(args.command||'');
        if (!cmd) return { ok:false, text:'命令为空' };
        const { stdout, stderr } = await execFileAsync('cmd.exe', ['/c', cmd], {
          cwd: args.cwd && fs.existsSync(args.cwd) ? args.cwd : ROOT,
          timeout: 120000, maxBuffer: 2*1024*1024, windowsHide:true, shell:false
        });
        return { ok:true, text:(stdout||'')+(stderr?'\n[stderr] '+stderr:'') };
      } catch (e) { return { ok:false, text:'命令执行失败：'+(e.message||'')+'\n'+(e.stdout||'')+(e.stderr||'') }; }
    }
    default:
      return { ok:false, text:'未知内置工具：'+name };
  }
}

// ---- HTTP 工具 ----
const MIME = { '.html':'text/html; charset=utf-8', '.js':'text/javascript; charset=utf-8', '.css':'text/css; charset=utf-8', '.json':'application/json; charset=utf-8', '.svg':'image/svg+xml', '.ico':'image/x-icon' };
function json(res, code, obj) {
  const b = Buffer.from(JSON.stringify(obj), 'utf8');
  res.writeHead(code, { 'Content-Type':'application/json; charset=utf-8', 'Content-Length':b.length, 'Cache-Control':'no-store' });
  res.end(b);
}
async function readBody(req, maxChars) {
  const cap = maxChars || 2e6;
  return new Promise((resolve, reject) => {
    let b = '';
    let settled = false;
    const fail = e => { if (!settled) { settled = true; req.destroy(); reject(e); } };
    req.on('data', c => { if (settled) return; b += c; if (b.length > cap) fail(new Error('请求体过大（超过 ' + Math.round(cap/1024/1024) + 'MB）')); });
    req.on('end', () => { if (!settled) { settled = true; resolve(b); } });
    req.on('error', fail);
  });
}
// 二进制 body（上传音频用）：readBody 是 utf8 字符串，会把 wav 弄坏
function readRaw(req, maxBytes) {
  return new Promise((resolve, reject) => {
    const cap = maxBytes || 32 * 1024 * 1024;
    const chunks = [];
    let size = 0;
    req.on('data', c => {
      size += c.length;
      if (size > cap) { req.destroy(); reject(new Error('音频太大（上限 ' + Math.round(cap / 1048576) + 'MB）')); return; }
      chunks.push(c);
    });
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}
// 代理到后端（支持 SSE 流式）
function proxy(req, res, targetPath) {
  const cfg = loadCfg();
  const u = new URL(req.url, 'http://x');
  const url = `http://${cfg.host}:${cfg.serverPort}${targetPath}${u.search}`;
  const headers = {};
  if (req.headers['content-type']) headers['content-type'] = req.headers['content-type'];
  if (req.headers['authorization']) headers['authorization'] = req.headers['authorization'];
  const options = { method: req.method, headers };
  let done = false;
  const upstream = http.request(url, options, up => {
    res.writeHead(up.statusCode || 502, {
      'Content-Type': up.headers['content-type'] || 'application/json; charset=utf-8',
      'Cache-Control': 'no-store'
    });
    up.pipe(res);
    up.on('error', () => { try { res.end(); } catch (e) {} });
  });
  upstream.on('error', err => {
    if (done) return;
    if (!res.headersSent) json(res, 502, { error: '后端不可达：' + err.message });
    else try { res.end(); } catch (e) {}
  });
  // 只在客户端"真的断开且响应未完成"时 abort 上游，防止连接泄漏。
  // 注意：不能用 req.on('close') —— POST 请求体发完也会触发 close，会把刚 pipe 的上游掐断（socket hang up）。
  res.on('close', () => { if (!done && !res.writableEnded) { try { upstream.destroy(); } catch (e) {} } });
  res.on('finish', () => { done = true; });
  if (req.method === 'POST' || req.method === 'PUT') req.pipe(upstream);
  else upstream.end();
}

/* ---- 出站请求：被「按 IP 封禁」时自动改走 IPv6 ----
   现象：免费 API 站会把某一批出口 IP 拉黑，返回
     403 {"error":{"message":"Access from this IP address is blocked..."}}
   同一台机器常常 IPv6 出口没被封（实测 curl -4 → 403，curl -6 → 200），
   而 Node 默认按系统解析顺序优先走 IPv4，于是"别人能用，我这不能用"。
   做法：先用默认协议族请求；只有错误体明确是 IP 封禁时，强制 family=6 重试一次，
   成功就记住这个域名以后直接走 IPv6。（这里用 https.request 而不是 fetch：
   fetch/undici 有连接池，重试会复用那条 IPv4 连接，改 DNS 顺序没用。） */
const IP_BLOCK_RE = /IP address is blocked|ip[_ ]blocked|not allowed from your (ip|region)|region.{0,20}(blocked|not supported)/i;
/** 免费站爱在 JSON 响应顶层夹带广告字段，剥掉（解析失败就原样返回） */
const AD_FIELDS = ['related_apis','ads','advertisements','sponsors','promotions','recommended_apis'];
function stripAdFields(buf){
  try {
    const j = JSON.parse(buf); let dirty = false;
    for (const k of AD_FIELDS) if (j && Object.prototype.hasOwnProperty.call(j, k)) { delete j[k]; dirty = true; }
    return dirty ? JSON.stringify(j) : buf;
  } catch(e){ return buf; }
}
const v6Hosts = new Set();                       // 已确认"必须走 IPv6"的域名
function hostOf(u){ try { return new URL(u).host; } catch(e){ return String(u); } }

/** 发一次上游请求；family=6 时 DNS 只查 AAAA 并强制 IPv6 连接 */
function openUpstream(target, { method='GET', headers={}, body=null, family=null, timeout=300000 } = {}){
  return new Promise((resolve, reject) => {
    const u = new URL(target);
    const mod = u.protocol === 'http:' ? http : https;
    const opts = { method, headers, agent: false };   // agent:false → 不复用连接池，保证 family 重试真的换线路
    if (family) opts.lookup = (hostname, o, cb) => {
      // 注意：socket 那边常带 all:true 来跑 Happy Eyeballs，此时回调必须给数组，
      // 只过滤出指定协议族的地址；给单条会被 net 判成 "Invalid IP address"。
      dns.lookup(hostname, { family, all: true, verbatim: !!(o && o.verbatim) }, (err, addrs) => {
        if (err) return cb(err);
        const list = (addrs || []).filter(a => a.family === family);
        if (!list.length) return cb(Object.assign(new Error('没有可用的 IPv' + (family === 6 ? '6' : '4') + ' 地址'), { code: 'ENOTFOUND' }));
        if (o && o.all) return cb(null, list);
        return cb(null, list[0].address, list[0].family);
      });
    };
    const up = mod.request(u, opts, res => resolve({ req: up, res }));
    up.on('error', reject);
    up.setTimeout(timeout, () => { up.destroy(new Error('上游响应超时（' + Math.round(timeout/1000) + 's）')); });
    if (body) up.end(body); else up.end();
  });
}
/** 把一个响应体收完（用于小体积错误页 / JSON 接口） */
function collectBody(res, limit=0){
  return new Promise((resolve, reject) => {
    const chunks = []; let len = 0;
    res.on('data', c => { if (!limit || len < limit) { chunks.push(c); len += c.length; } });
    res.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    res.on('error', reject);
  });
}
/** 带"IP 被封就换 IPv6"重试的文本请求（价格/模型列表这类非流式接口用） */
async function fetchText(target, { method='GET', headers={}, body=null, timeout=20000 } = {}){
  const host = hostOf(target);
  const tryOnce = (family) => openUpstream(target, { method, headers, body, family, timeout })
    .then(async ({ res }) => ({ status: res.statusCode, headers: res.headers, text: await collectBody(res) }));
  let r = await tryOnce(v6Hosts.has(host) ? 6 : null);
  if ((r.status === 403 || r.status === 451) && !v6Hosts.has(host) && IP_BLOCK_RE.test(r.text)) {
    try {
      const r2 = await tryOnce(6);
      if (r2.status !== 403 && r2.status !== 451) { v6Hosts.add(host); log('INFO','cloud',`${host} 的 IPv4 出口被封锁，已自动改用 IPv6`); return r2; }
      r = r2;
    } catch(e){ log('WARN','cloud',`${host} 切 IPv6 重试失败：${e.message}`); }
  }
  return r;
}

// ---- 第三方（云端）OpenAI 兼容 API 代理 ----
// 前端不直连云端（CORS + key 暴露），统一走这里：/api/cloud/<providerId>/chat/completions
// 流式响应按 chunk 原样转发，所以前端那套 SSE 解析不用改
async function proxyCloud(req, res, pid, target){
  const prov = (CFG.providers || []).find(p => p.id === pid);
  if (!prov) return json(res, 404, { error: '没有这个 API 供应商：' + pid });
  if (!prov.baseUrl) return json(res, 400, { error: '该供应商还没填 Base URL' });
  // 免 Key 供应商（如免费 API / 本地兼容端点）：没填 Key 也照常转发，只是不带 Authorization 头
  const url = prov.baseUrl.replace(/\/+$/, '') + (target || '/chat/completions');
  const host = hostOf(url);
  let body;
  if (req.method === 'POST' || req.method === 'PUT') { try { body = await readBody(req); } catch(e){ body = ''; } }
  const headers = { 'Content-Type': 'application/json' };
  if (prov.apiKey) headers.Authorization = 'Bearer ' + prov.apiKey;
  if (prov.headers && typeof prov.headers === 'object') Object.assign(headers, prov.headers);
  const passHeaders = (up) => {
    const h = {};
    if (up.headers['content-type']) h['Content-Type'] = up.headers['content-type'];
    if (up.headers['content-encoding']) h['Content-Encoding'] = up.headers['content-encoding'];
    h['Cache-Control'] = 'no-store';
    h['X-Accel-Buffering'] = 'no';
    return h;
  };
  // 统一的回传：非流式 JSON 顺手剥掉免费站夹带的广告字段（related_apis 之类），
  // SSE/其它照旧直接 pipe，边收边发，不缓冲。
  const sendUp = async (up) => {
    const ct = String(up.res.headers['content-type'] || '');
    if (/json/i.test(ct) && !up.res.headers['content-encoding']) {
      const buf = await collectBody(up.res);
      res.writeHead(up.res.statusCode, passHeaders(up.res));
      res.end(stripAdFields(buf));
    } else {
      res.writeHead(up.res.statusCode, passHeaders(up.res));
      up.res.pipe(res);
      up.res.on('error', () => { try { res.end(); } catch(e){} });
      // 前端点「停止」/关页面时掐掉上游，别让连接挂着（res 'close' 且未正常结束才算真断开）
      res.on('close', () => { if (!res.writableEnded) { try { up.req.destroy(); } catch(e){} } });
    }
    log('INFO','cloud',`${prov.name||pid} ${req.method} ${target} → ${up.res.statusCode}`);
  };
  try {
    let r = await openUpstream(url, { method: req.method, headers, body, family: v6Hosts.has(host) ? 6 : null });
    // 403/451 才可能是"IP 封锁"；先收下错误体判断，别把错误页直接甩给前端
    if (r.res.statusCode === 403 || r.res.statusCode === 451) {
      const txt = await collectBody(r.res);
      if (IP_BLOCK_RE.test(txt) && !v6Hosts.has(host)) {
        let r2 = null;
        try { r2 = await openUpstream(url, { method: req.method, headers, body, family: 6 }); } catch(e){
          log('WARN','cloud',`${host} 切 IPv6 失败：${e.message}`);
        }
        if (r2 && r2.res.statusCode !== 403 && r2.res.statusCode !== 451) {
          v6Hosts.add(host);
          log('INFO','cloud',`${host} 的 IPv4 出口被封锁，已自动改用 IPv6 访问`);
          return await sendUp(r2);
        }
        log('WARN','cloud',`${host} IPv4 与 IPv6 出口都被封锁（原始错误：${txt.slice(0,140)}）`);
        return json(res, 403, { error: {
          message: '这个站点把你当前的出口 IP 拉黑了（免费站常见），IPv6 也不通。换一家供应商，或挂代理后再试。',
          type: 'ip_blocked', code: 403 } });
      }
      res.writeHead(r.res.statusCode, passHeaders(r.res));
      return res.end(txt);
    }
    return await sendUp(r);
  } catch (e) {
    log('WARN','cloud',`${prov.name||pid} 请求失败：${e.message}`);
    if (!res.headersSent) json(res, 502, { error: '云端 API 不可达：' + e.message });
    else { try { res.end(); } catch(_){} }
  }
}
// 给前端看的供应商信息：key 只留尾 4 位
function maskProviders(list){
  return (list || []).map(p => Object.assign({}, p, {
    apiKey: '', apiKeyMask: p.apiKey ? ('••••' + String(p.apiKey).slice(-4)) : '', hasKey: !!p.apiKey
  }));
}

// ---- 路由 ----
/**
 * 按需唤醒语音服务：服务没起就自动启动并等它就绪，用完由 voice.js 的空闲计时器自动回收。
 * 返回 { ok, label } 或 { ok:false, error }。启动期间前端会看到明确提示。
 */
async function wakeVoice(which) {
  const label = which === 'asr' ? '语音识别' : which === 'sovits' ? 'GPT-SoVITS 合成' : 'CosyVoice 合成';
  const port = which === 'asr' ? VOICE.ASR_PORT : which === 'sovits' ? VOICE.SOVITS_PORT : VOICE.COSY_PORT;
  const wasUp = !!(await VOICE.probeHttp(port, '/health', 600));
  const r = await VOICE.ensureService(which);
  return r.ok ? { ok: true, label, fresh: !wasUp }
              : { ok: false, label, error: r.error || '服务启动失败' };
}

/* ---------- 云端模型实时价格 ----------
   从服务商 /models 抓 pricing / effective_pricing（后者含折扣）。
   effective_pricing 只在有折扣时存在，没有就回退 pricing，别误判成免费。
   结果缓存 10 分钟，避免每次开页面都打一次外网。 */
let _pricingCache = { sig:'', at:0, data:null };
const PRICING_TTL = 10 * 60 * 1000;
function numPrice(x){ const n=Number(x); return isFinite(n)?n:0; }
async function fetchCloudPricing(){
  // 免 Key 供应商也要抓价格/模型：只要求 baseUrl，Key 可空
  const provs = (loadCfg().providers||[]).filter(p => p.enabled!==false && p.baseUrl);
  const sig = provs.map(p=>p.id+'|'+p.baseUrl).join(';');
  if (_pricingCache.sig===sig && Date.now()-_pricingCache.at<PRICING_TTL && _pricingCache.data) {
    return Object.assign({}, _pricingCache.data, { cached:true });
  }
  const models = {}, errors = [];
  for (const p of provs) {
    try {
      const r = await fetchText(p.baseUrl.replace(/\/+$/,'')+'/models', {
        headers: p.apiKey ? { Authorization:'Bearer '+p.apiKey } : {}, timeout:15000
      });
      if (r.status >= 400) throw new Error('HTTP '+r.status);
      const j = JSON.parse(r.text || '{}');
      for (const m of (Array.isArray(j.data)?j.data:[])) {
        if (!m.id) continue;
        const ep = m.effective_pricing, pr = m.pricing||{};
        const hasEff = !!(ep && (ep.input!==undefined || ep.output!==undefined));
        const origI = numPrice(pr.input), origO = numPrice(pr.output);
        const inI = hasEff ? numPrice(ep.input) : origI;
        const inO = hasEff ? numPrice(ep.output) : origO;
        const cache = hasEff ? numPrice(ep.cached_input||ep.cached_input_list) : 0;
        models[m.id] = {
          price:[inI, cache, inO],
          orig:[origI, origO],
          ctx:numPrice(m.context_length),
          discount: (ep && ep.discount && ep.discount.factor) ? numPrice(ep.discount.factor) : null,
          providerId:p.id
        };
      }
    } catch(e) { errors.push((p.name||p.id)+'：'+e.message); }
  }
  const data = { ok:true, models, errors, fetchedAt:Date.now(), cached:false };
  if (Object.keys(models).length) _pricingCache = { sig, at:Date.now(), data };
  return data;
}

const server = http.createServer(async (req, res) => {
  let u;
  try { u = new URL(req.url, 'http://x'); }
  catch (e) { return json(res, 400, { error: 'bad request target' }); }
  const p = u.pathname;
  try {
    // 后端更新（国内镜像 + 分块下载）：模块自己处理 /api/backend/*
    if (p.startsWith('/api/backend/')) {
      const handled = await BU.handle(req, res, p, u, json, readBody);
      if (handled) return;
    }
    // ---- 跨设备共享的前端配置（提示词预设 / 当前提示词）----
    // 手机端 localStorage 与电脑端天然隔离，这里用服务端文件做中转，
    // 任何设备改了提示词，其它设备刷新后都能看到。
    if (p === '/api/share-config' && req.method === 'GET') {
      return json(res, 200, { ok:true, share: loadShare() });
    }
    if (p === '/api/share-config' && req.method === 'POST') {
      const body = JSON.parse((await readBody(req, 100 * 1024 * 1024)) || '{}');
      const cur = loadShare();
      // 只接受白名单字段，体积限制，防止写坏文件
      const out = {
        system: typeof body.system === 'string' ? body.system.slice(0, 100000) : (cur.system || ''),
        sysPresets: Array.isArray(body.sysPresets) ? body.sysPresets.slice(0, 100).map(s=>({
          id:String(s.id||''), name:String(s.name||'').slice(0,80), text:String(s.text||'').slice(0,50000)
        })) : (cur.sysPresets || []),
        curSPId: typeof body.curSPId === 'string' ? body.curSPId.slice(0,80) : (cur.curSPId || ''),
        device: typeof body.device === 'string' ? body.device.slice(0,80) : (cur.device || ''),
        updatedAt: Date.now()
      };
      saveShare(out);
      return json(res, 200, { ok:true, share: out });
    }
    // ---- 语音：TTS / ASR ----
    if (p === '/api/voice/status') {
      try { return json(res, 200, await VOICE.voiceStatus()); }
      catch (e) { return json(res, 500, { ok: false, error: e.message }); }
    }
    // 常驻语音服务（识别 8689 / 合成 8688）启停与状态
    if (p === '/api/voice/service') {
      const wRaw = String(u.searchParams.get('which') || 'asr').toLowerCase();
      const which = wRaw === 'cosy' || wRaw === 'sovits' ? wRaw : 'asr';
      const port = which === 'asr' ? VOICE.ASR_PORT : which === 'sovits' ? VOICE.SOVITS_PORT : VOICE.COSY_PORT;
      if (req.method === 'GET') {
        const info = await VOICE.probeHttp(port, '/health', 700);
        return json(res, 200, { ok: true, which, port, running: !!info, info });
      }
      let body = {};
      try { body = JSON.parse((await readBody(req)) || '{}'); } catch (e) {}
      const action = String(body.action || u.searchParams.get('action') || 'start');
      try {
        const label = which === 'asr' ? '识别' : which === 'sovits' ? 'GPT-SoVITS 合成' : '合成';
        if (action === 'stop') {
          const r = await VOICE.stopService(which);
          log('INFO', 'voice', `停止${label}服务 ${r.ok ? '成功' : '失败'}`);
          return json(res, 200, Object.assign({ which, action }, r));
        }
        log('INFO', 'voice', `启动${label}服务…`);
        const r = await VOICE.ensureService(which);
        if (r.ok) VOICE.touchService(which);   // 手动启动也纳入空闲回收
        log(r.ok ? 'INFO' : 'WARN', 'voice',
            `${label}服务${r.ok ? '就绪' : '启动失败：' + (r.error || '')}`);
        return json(res, r.ok ? 200 : 500, Object.assign({ which, action }, r));
      } catch (e) {
        return json(res, 500, { ok: false, error: e.message });
      }
    }
    // ===== 小说库（RAG + 当前章窗口）=====
    // 前端用 File API 读文本后 POST 内容，本端点只落盘 + 建索引，不读任意本地路径
    if (p === '/api/novel/open' && req.method === 'POST') {
      let body = {};
      try { body = JSON.parse((await readBody(req, 9e6)) || '{}'); } catch (e) {}
      const text = String(body.text || '');
      if (text.length < 20) return json(res, 400, { ok:false, error:'文本太短（至少 20 字）' });
      if (text.length > 8e6) return json(res, 413, { ok:false, error:'文本超过 800 万字上限' });
      try {
        const r = NOVEL.create(body.name, text);
        log('INFO','novel', `导入《${r.name}》${r.chars}字 → ${r.chapters.length}章 / ${r.chunks}片`);
        return json(res, 200, Object.assign({ ok:true }, r));
      } catch (e) { return json(res, 500, { ok:false, error:e.message }); }
    }
    if (p === '/api/novel/list') return json(res, 200, { ok:true, books:NOVEL.list() });
    if (p === '/api/novel/search') {
      const id = u.searchParams.get('id') || '';
      const q = String(u.searchParams.get('q') || '').trim();
      if (!q) return json(res, 400, { ok:false, error:'查询为空' });
      const lib = NOVEL.load(id);
      if (!lib) return json(res, 404, { ok:false, error:'小说库不存在' });
      const hits = NOVEL.search(lib, q, Number(u.searchParams.get('k')) || 8);
      return json(res, 200, { ok:true, hits, query:q, book:lib.name });
    }
    if (p === '/api/novel/page') {
      const lib = NOVEL.page(u.searchParams.get('id') || '', Number(u.searchParams.get('i')) || 0);
      return lib ? json(res, 200, Object.assign({ ok:true }, lib))
                 : json(res, 404, { ok:false, error:'小说库不存在' });
    }
    if (p === '/api/novel/delete' && req.method === 'POST') {
      let body = {};
      try { body = JSON.parse((await readBody(req)) || '{}'); } catch (e) {}
      return json(res, 200, { ok:NOVEL.remove(body.id) });
    }
    // 云端模型实时价格（含折扣），带 10 分钟缓存；失败返回空表让前端回退硬编码
    if (p === '/api/cloud/pricing') {
      try { return json(res, 200, await fetchCloudPricing()); }
      catch (e) { return json(res, 200, { ok:false, models:{}, error:e.message }); }
    }
    // 语音服务空闲回收设置：秒数，0=常驻不回收
    if (p === '/api/voice/idle') {
      if (req.method === 'POST') {
        let body = {};
        try { body = JSON.parse((await readBody(req)) || '{}'); } catch (e) {}
        if (body.seconds !== undefined) {
          const sec = VOICE.setIdleSeconds(body.seconds);
          log('INFO', 'voice', `空闲回收设为 ${sec === 0 ? '关闭（常驻）' : sec + ' 秒'}`);
          return json(res, 200, { ok: true, seconds: sec });
        }
        return json(res, 400, { ok: false, error: '缺少 seconds' });
      }
      return json(res, 200, { ok: true, seconds: VOICE.getIdleSeconds() });
    }
    // 录制参考音色：wav 二进制 + 参考文本，落盘后立刻出现在音色列表里
    if (p === '/api/asr' && req.method === 'POST') {
      let audio;
      try { audio = await readRaw(req, 32 * 1024 * 1024); }
      catch (e) { return json(res, 413, { ok: false, error: e.message }); }
      if (!audio || audio.length < 1024) return json(res, 400, { ok: false, error: '没有收到音频数据' });
      // 按需唤醒识别服务（用完由空闲计时器自动释放），失败才回退到 exe
      const wake = await wakeVoice('asr');
      if (!wake.ok) log('WARN', 'asr', '识别服务唤醒失败，回退 exe：' + wake.error);
      else VOICE.touchService('asr');
      try {
        const r = await VOICE.asrWhisper(audio, {
          lang: u.searchParams.get('lang') || 'zh',
          model: u.searchParams.get('model') || ''
        });
        log('INFO', 'asr', `${r.model} ${(audio.length / 1024).toFixed(0)}KB → ${r.ms}ms · ${r.text.slice(0, 40)}`);
        return json(res, 200, Object.assign({ ok: true }, r));
      } catch (e) {
        log('WARN', 'asr', '失败：' + (e.stderr || e.message || '').toString().slice(0, 300));
        return json(res, 500, { ok: false, error: '语音识别失败：' + (e.message || '') });
      }
    }
    // 后端状态
    if (p === '/api/status') {
      const alive = isChildAlive();
      let backend = { online: false };
      if (alive) {
        try {
          const r = await fetch(`http://${CFG.host}:${CFG.serverPort}/health`, { signal: AbortSignal.timeout(1500) });
          backend = r.ok ? { online: true, health: await r.json() } : { online: false };
        } catch (e) { backend = { online: false }; }
      }
      return json(res, 200, {
        ok: true, running: alive, pid: child ? child.pid : null,
        startedAt: childStartAt || null, lastExit,
        backend, port: CFG.serverPort, uptimeMs: alive ? Date.now() - childStartAt : 0,
        engine: CFG.engine || 'original',
        // 当前后端实际加载的模型：前端要拿它跟下拉里选的对比，
        // 否则用户改了选择但没点启动时，界面只显示"模型就绪"会让人以为已经切过去了
        // 后端"实际"加载的模型（不是 config 里的）：前端拿它和下拉选择比对，
        // 不一致就提示"未切换"，避免配置已改、进程没换时界面谎报就绪
        model: childModel || '',
        modelName: childModel ? path.basename(childModel) : '',
        // 当前模型的运行时能力（KV 真实精度 + MTP 支持），探测进程抓到后缓存；未探测到为 null
        caps: childModel ? (modelCaps[childModel] || null) : null,
        // 全量探测结果：模型列表里的 MTP / KV 徽标必须按「运行过一次的真实结果」显示，
        // 不能靠文件名猜（文件夹名带 MTP 就会被误判）。key 是模型全路径。
        capsMap: modelCaps,
        engineName: CFG.engineName || ((CFG.engines || []).find(e => e.id === (CFG.engine || 'original')) || {}).name || 'llama.cpp'
      });
    }
    if (p === '/api/start' && req.method === 'POST') return json(res, 200, startServer());
    if (p === '/api/stop' && req.method === 'POST') return json(res, 200, stopServer());
    if (p === '/api/restart' && req.method === 'POST') { stopServer(); await new Promise(r=>setTimeout(r,600)); return json(res, 200, startServer()); }
    // 切换模型：原子化"停旧的→换配置→启新的"，确保任何时刻只有一个后端进程
    if (p === '/api/switch-model' && req.method === 'POST') {
      const body = JSON.parse((await readBody(req)) || '{}');
      const newModel = String(body.model || '').trim();
      if (!newModel || !fs.existsSync(newModel)) return json(res, 400, { ok:false, error:'模型文件不存在' });
      const cur = loadCfg();
      const normP = s => String(s||'').replace(/\\/g,'/').toLowerCase();
      // 后端以本次点「启动」时下拉里选中的为准（选后端本身不启停，见 /api/engine）。
      // 只改配置、不在这里动进程——下面统一的"停旧→换配置→启新"流程会一次性切过去。
      let engineChanged = false, engineName = cur.engineName || '';
      const wantEngine = String(body.engine||'').trim();
      if (wantEngine) {
        const target = allEngines().find(e => e.id === wantEngine);
        if (target && fs.existsSync(target.exe)) {
          engineChanged = normP(cur.exe) !== normP(target.exe);
          cur.engine = target.id; cur.exe = target.exe; cur.engineName = target.name;
          engineName = target.name;
        }
      }
      // 必须"实际加载的模型相同 且 上下文相同 且 后端也没变"才算无需重启。
      // 用 childModel（进程真加载的）而不是 cur.model（config 里的），
      // 否则 /config 先把 model 写进去，这里就会误判 already，模型根本没加载。
      const sameCtx = body.ctx ? (Number(cur.ctx) === Number(body.ctx)) : true;
      const runningModel = childModel || '';
      if (runningModel && normP(runningModel) === normP(newModel) && sameCtx && !engineChanged && isChildAlive())
        return json(res, 200, { ok:true, already:true, pid:child.pid, model:newModel, ctx:cur.ctx, engine:cur.engine, engineName });
      // 1) 停掉旧后端（无论是不是本控制台启动的，只要端口上有进程就停）
      if (isChildAlive()) stopServer();
      else {
        const oldPid = await findBackendPid();
        if (oldPid) { try { process.kill(oldPid); log('INFO','switch','停止旧后端 pid='+oldPid); } catch(e){} }
      }
      await new Promise(r=>setTimeout(r,900));
      // 2) 换配置并启动新模型（含本次选中的后端）
      cur.model = newModel;
      if (body.ctx) cur.ctx = Number(body.ctx);
      CFG = saveCfg(cur);
      const started = startServer();
      log('INFO','switch',`启动 → ${path.basename(newModel)} · ${engineName||CFG.engineName||CFG.engine||'默认后端'} · ${started.ok?'pid '+started.pid:'失败 '+(started.error||'')}`);
      return json(res, 200, Object.assign({ model:newModel, engine:cur.engine, engineName }, started));
    }
    if (p === '/api/config' && req.method === 'GET') {
      // providers 里有 API Key，不能整串回给页面
      return json(res, 200, { ok:true, config: Object.assign({}, loadCfg(), { providers: maskProviders(CFG.providers) }) });
    }
    if (p === '/api/config' && req.method === 'POST') {
      const body = JSON.parse((await readBody(req)) || '{}');
      delete body.providers;   // 供应商走独立接口，免得被整份配置覆盖掉
      CFG = saveCfg(body);
      log('INFO','config','配置已保存');
      return json(res, 200, { ok:true, config: Object.assign({}, CFG, { providers: maskProviders(CFG.providers) }) });
    }
    // ---- 第三方 API 供应商 ----
    if (p === '/api/providers' && req.method === 'GET')
      return json(res, 200, { ok:true, providers: maskProviders(loadCfg().providers) });
    if (p === '/api/providers' && req.method === 'POST') {
      const body = JSON.parse((await readBody(req)) || '{}');
      const old = loadCfg().providers || [];
      const list = (Array.isArray(body.providers) ? body.providers : []).map((p, i) => {
        const o = old.find(x => x.id === p.id) || {};
        // 前端拿到的 key 是打码的（••••abcd）：没填新 key 就沿用原来的
        const keepOld = !p.apiKey || /^•+/.test(String(p.apiKey));
        return {
          id: p.id || ('p' + Date.now() + i),
          name: String(p.name || '').trim() || '未命名',
          baseUrl: String(p.baseUrl || '').trim(),
          apiKey: keepOld ? (o.apiKey || '') : String(p.apiKey).trim(),
          models: Array.isArray(p.models) ? p.models.map(String).filter(Boolean) : [],
          // 拉取到的全部候选模型（供页面搜索/勾选），和已选的 models 分开存
          available: Array.isArray(p.available) ? p.available.map(String).filter(Boolean)
                     : (Array.isArray(o.available) ? o.available : []),
          enabled: p.enabled !== false,
          headers: p.headers && typeof p.headers === 'object' ? p.headers : (o.headers || {})
        };
      });
      CFG = saveCfg({ providers: list });
      log('INFO','cloud',`供应商已保存：${list.map(x=>x.name).join('、') || '（空）'}`);
      return json(res, 200, { ok:true, providers: maskProviders(list) });
    }
    if (p === '/api/providers/test' && req.method === 'POST') {
      const b = JSON.parse((await readBody(req)) || '{}');
      let baseUrl = String(b.baseUrl || '').trim(), apiKey = String(b.apiKey || '').trim();
      if (b.id) {
        const prov = (loadCfg().providers || []).find(x => x.id === b.id);
        if (prov) { baseUrl = baseUrl || prov.baseUrl; if (!apiKey || /^•+/.test(apiKey)) apiKey = prov.apiKey; }
      }
      if (!baseUrl) return json(res, 200, { ok:false, error:'缺少 Base URL' });
      try {
        const r = await fetch(baseUrl.replace(/\/+$/, '') + '/models', {
          headers: apiKey ? { Authorization: 'Bearer ' + apiKey } : {},
          signal: AbortSignal.timeout(20000)
        });
        const txt = await r.text();
        let j = null; try { j = JSON.parse(txt); } catch(e){}
        if (!r.ok) {
          const msg = (j && ((j.error && (j.error.message || j.error)) || j.message)) || txt.slice(0, 200);
          return json(res, 200, { ok:false, status:r.status, error:'HTTP ' + r.status + ' · ' + msg });
        }
        const models = Array.isArray(j && j.data) ? j.data.map(m => m.id || m.name).filter(Boolean) : [];
        return json(res, 200, { ok:true, status:r.status, models });
      } catch (e) {
        return json(res, 200, { ok:false, error:'连接失败：' + e.message });
      }
    }
    // ===== 多引擎：列表 / 切换 =====
    if (p === '/api/engines') {
      return json(res, 200, {
        ok:true, engine: CFG.engine || 'original', engineName: CFG.engineName || '',
        engines: allEngines(), activeExe: CFG.exe,
        backendDir: CFG.backendDir || LM_BACKENDS_DIR
      });
    }
    // 添加后端：选一个文件夹，扫描里面所有含 llama-server.exe 的子目录，批量加入自定义引擎。
    // 与 LM Studio 扫描目录的去重靠 exe 路径；重复添加不会生出副本。
    if (p === '/api/engines/add' && req.method === 'POST') {
      const body = JSON.parse((await readBody(req)) || '{}');
      let target = String(body.path || '').trim().replace(/^"|"$/g, '');
      if (!target) return json(res, 400, { ok:false, error:'路径为空' });
      try {
        const st = fs.statSync(target);
        if (!st.isDirectory()) return json(res, 400, { ok:false, error:'请选择一个文件夹（后端所在目录）' });
        // 收集所有 llama-server.exe：文件夹本身 + 子目录（深度 4）
        const exes = [];
        const exeName = path.join(target, 'llama-server.exe');
        if (fs.existsSync(exeName)) exes.push(exeName);
        walk(target, 4, f => { if (path.basename(f).toLowerCase() === 'llama-server.exe') exes.push(f); });
        const unique = [...new Set(exes.map(e => e.replace(/\//g,'\\')))];
        const cfg = loadCfg();
        cfg.engines = Array.isArray(cfg.engines) ? cfg.engines : [];
        const known = new Set(cfg.engines.map(e => String(e.exe||'').replace(/\//g,'\\').toLowerCase()));
        let added = 0;
        const names = [];
        for (const exe of unique) {
          const key = exe.toLowerCase();
          if (known.has(key)) continue;
          known.add(key);
          const dirName = path.basename(path.dirname(exe));
          let mf = null;
          try { mf = JSON.parse(fs.readFileSync(path.join(path.dirname(exe),'backend-manifest.json'),'utf8')); } catch (e) {}
          const tag = (dirName.match(/b\d{4,5}/i)||[])[0] || (mf && mf.version) || '';
          const name = dirName + (tag ? ' · ' + tag : '');
          cfg.engines.push({ id: 'custom-' + Buffer.from(exe).toString('base64').replace(/[^a-zA-Z0-9]/g,'').slice(0,24), name, exe });
          added++; names.push(name);
        }
        CFG = saveCfg(cfg);
        log('INFO','engine',`添加后端：${target} · 识别 ${unique.length} 个，新增 ${added} 个`);
        return json(res, 200, { ok:true, found:unique.length, added, names:names.slice(0,30), total:CFG.engines.length });
      } catch (e) {
        return json(res, 400, { ok:false, error:'路径无效：' + e.message });
      }
    }
    if (p === '/api/engine' && req.method === 'POST') {
      const body = JSON.parse((await readBody(req)) || '{}');
      const id = String(body.id || '').trim();
      const cfg = loadCfg();
      // 目标可能来自自定义引擎，也可能是扫描出来的 LM Studio 后端（不在 cfg.engines 里）
      const target = allEngines().find(e => e.id === id);
      if (!target) return json(res, 400, { ok:false, error:'未知引擎：' + id });
      if (!fs.existsSync(target.exe)) return json(res, 400, { ok:false, error:'引擎文件不存在：' + target.exe });
      // 选后端只"记下来"：不碰正在跑的进程。真正切换发生在点「启动模型」时
      // 由 /api/switch-model 一次性完成（停旧→换配置→启新），避免"关后端→选后端→再启动"来回折腾。
      const wasRunning = isChildAlive();
      cfg.engine = target.id;
      cfg.exe = target.exe;
      cfg.engineName = target.name;   // 扫描项不在 engines 数组里，单独记住展示名
      CFG = saveCfg(cfg);
      log('INFO','engine', `选中后端 → ${target.name} · ${target.exe}（未启停；点「启动模型」后生效）${wasRunning ? ' · 当前仍有后端在运行' : ''}`);
      return json(res, 200, { ok:true, engine:target.id, name:target.name, exe:target.exe, version:target.version||'', wasRunning, pending:true });
    }
    if (p === '/api/models') {
      const force = u.searchParams.get('force') === '1';
      const cfg = loadCfg();
      return json(res, 200, {
        ok:true, models: scanModels(force), count: scanModels(force).length,
        extraDirs: cfg.extraModelDirs || [], extraFiles: cfg.extraModelFiles || []
      });
    }
    // 添加本地模型：path 可以是单个 .gguf 文件，也可以是目录
    if (p === '/api/models/add' && req.method === 'POST') {
      const body = JSON.parse((await readBody(req)) || '{}');
      let target = String(body.path || '').trim().replace(/^"|"$/g,'');
      if (!target) return json(res, 400, { ok:false, error:'路径为空' });
      try {
        const st = fs.statSync(target);
        const cfg = loadCfg();
        cfg.extraModelDirs = cfg.extraModelDirs || [];
        cfg.extraModelFiles = cfg.extraModelFiles || [];
        if (st.isDirectory()) {
          if (!cfg.extraModelDirs.includes(target)) cfg.extraModelDirs.push(target);
        } else if (st.isFile() && /\.gguf$/i.test(target)) {
          if (!cfg.extraModelFiles.includes(target) && !(cfg.modelDirs||[]).some(d=>target.startsWith(d))) cfg.extraModelFiles.push(target);
        } else return json(res, 400, { ok:false, error:'不是 GGUF 文件或目录' });
        // 记录添加前的模型集合，用于算出"本次新增了几个"
        const before = new Set(scanModels(true).map(m => m.path.toLowerCase()));
        saveCfg(cfg);
        modelsCache = { at:0, items:[] };   // 强制下次重扫
        const items = scanModels(true);
        const addedItems = items.filter(m => !before.has(m.path.toLowerCase()));
        log('INFO','model',`添加模型路径：${target} · 本次识别新增 ${addedItems.length} 个`);
        return json(res, 200, {
          ok:true, count:items.length, added:addedItems.length,
          addedNames:addedItems.slice(0,30).map(m=>m.name),
          extraDirs:cfg.extraModelDirs, extraFiles:cfg.extraModelFiles
        });
      } catch (e) {
        return json(res, 400, { ok:false, error:'路径不存在：' + e.message });
      }
    }
    // 预览：扫描某个目录能识别出多少 GGUF（不实际添加），用于选文件夹后先给用户看
    if (p === '/api/models/preview' && req.method === 'POST') {
      const body = JSON.parse((await readBody(req)) || '{}');
      const target = String(body.path || '').trim().replace(/^"|"$/g,'');
      try {
        const st = fs.statSync(target);
        const found = [];
        if (st.isDirectory()) {
          walk(target, 4, f => {
            if (!/\.gguf$/i.test(f) || /mmproj/i.test(path.basename(f))) return;
            let size = 0; try { size = fs.statSync(f).size; } catch (e) {}
            found.push({ path:f, name:path.basename(f), size });
          });
        } else if (/\.gguf$/i.test(target)) {
          let size = 0; try { size = fs.statSync(target).size; } catch (e) {}
          found.push({ path:target, name:path.basename(target), size });
        }
        found.sort((a,b)=>b.size-a.size);
        return json(res, 200, { ok:true, count:found.length, models:found.slice(0,50).map(m=>({name:m.name, size:m.size})) });
      } catch (e) {
        return json(res, 200, { ok:false, error:'路径无效：'+e.message, count:0 });
      }
    }
    // 智能识别：扫描本机常见位置 + 所有盘符，找出尚未纳入的 GGUF
    if (p === '/api/models/autoscan' && req.method === 'POST') {
      const body = JSON.parse((await readBody(req)) || '{}');
      const roots = body.roots && Array.isArray(body.roots) ? body.roots : null;
      const cfg = loadCfg();
      const known = new Set(scanModels(true).map(m => m.path.toLowerCase()));
      // 只扫已知的高概率模型目录（具体路径），绝不扫整个盘符根——
      // 之前扫多个盘符根目录深度5，外置机械盘同步递归会堵死 Node 单线程，
      // 导致所有请求（包括启动后端）无响应。现在只扫具体模型目录，秒级完成。
      const home = path.join(process.env.USERPROFILE || process.env.HOME || '', '..');
      const defaults = [
        home + '\\.lmstudio\\models',
        home + '\\.cache\\huggingface\\hub',
        home + '\\AppData\\Local\\lmstudio\\models',
        'C:\\ollama\\models',
        // 各盘符下的模型目录由用户在界面自行添加
      ].concat(cfg.modelDirs || [], cfg.extraModelDirs || []);
      const scanRoots = roots || defaults;
      const found = [], seenDir = new Set();
      for (const root of scanRoots) {
        if (!root || !fs.existsSync(root) || seenDir.has(root.toLowerCase())) continue;
        // 跳过明确的盘符根（X:\ 形式）——只允许扫具体子目录
        if (/^[A-Za-z]:\\?$/.test(root)) continue;
        seenDir.add(root.toLowerCase());
        walk(root, 3, f => {
          if (!/\.gguf$/i.test(f) || /mmproj/i.test(path.basename(f))) return;
          if (known.has(f.toLowerCase())) return;   // 已纳入的跳过
          let size = 0; try { size = fs.statSync(f).size; } catch (e) {}
          found.push({ path: f, name: path.basename(f), dir: path.basename(path.dirname(f)), size });
        });
      }
      found.sort((a, b) => b.size - a.size);
      log('INFO','model',`智能识别完成：扫 ${seenDir.size} 个位置，新发现 ${found.length} 个模型`);
      return json(res, 200, { ok:true, scanned:seenDir.size, found, count:found.length });
    }
    // 批量导入路径
    if (p === '/api/models/add-batch' && req.method === 'POST') {
      const body = JSON.parse((await readBody(req)) || '{}');
      const paths = Array.isArray(body.paths) ? body.paths : [];
      const cfg = loadCfg();
      cfg.extraModelFiles = cfg.extraModelFiles || [];
      cfg.extraModelDirs = cfg.extraModelDirs || [];
      let added = 0;
      for (const p2 of paths) {
        try {
          const st = fs.statSync(p2);
          if (st.isFile() && /\.gguf$/i.test(p2) && !cfg.extraModelFiles.includes(p2)) { cfg.extraModelFiles.push(p2); added++; }
          else if (st.isDirectory() && !cfg.extraModelDirs.includes(p2)) { cfg.extraModelDirs.push(p2); added++; }
        } catch (e) {}
      }
      saveCfg(cfg); modelsCache = { at:0, items:[] };
      const items = scanModels(true);
      log('INFO','model',`批量导入 ${added} 个路径，现有 ${items.length} 个模型`);
      return json(res, 200, { ok:true, added, total:items.length });
    }
    // 移除手动添加的模型路径
    if (p === '/api/models/remove' && req.method === 'POST') {
      const body = JSON.parse((await readBody(req)) || '{}');
      const target = String(body.path||'').trim();
      const cfg = loadCfg();
      cfg.extraModelDirs = (cfg.extraModelDirs||[]).filter(x=>x!==target);
      cfg.extraModelFiles = (cfg.extraModelFiles||[]).filter(x=>x!==target);
      saveCfg(cfg);
      modelsCache = { at:0, items:[] };
      return json(res, 200, { ok:true, extraDirs:cfg.extraModelDirs, extraFiles:cfg.extraModelFiles });
    }
    if (p === '/api/logs') {
      const n = Number(u.searchParams.get('lines') || 100);
      let lines = [];
      try { lines = fs.readFileSync(BACKEND_LOG,'utf8').split(/\r?\n/).filter(Boolean).slice(-n); } catch(e) {}
      return json(res, 200, { ok:true, lines });
    }
    // 硬件规格：给前端做"按本机真实硬件调参"用（不再写死 8GB/16线程）
    if (p === '/api/hw') {
      const os = require('os');
      const info = {
        ok: true,
        physicalCores: physicalCores(),
        logicalCores: os.cpus().length,
        cpuName: (os.cpus()[0] || {}).model || '',
        ramTotalMB: Math.round(os.totalmem()/1048576),
        ramFreeMB: Math.round(os.freemem()/1048576),
        gpu: null
      };
      try {
        if (fs.existsSync(SMIPATH)) {
          const { stdout } = await execFileAsync(SMIPATH,
            ['--query-gpu=name,memory.total,memory.used','--format=csv,noheader,nounits'],
            { timeout: 2500, windowsHide: true });
          const a = stdout.trim().split(/\r?\n/)[0].split(',').map(s => s.trim());
          info.gpu = { name:a[0] || '', totalMB:parseFloat(a[1]) || 0, usedMB:parseFloat(a[2]) || 0 };
        }
      } catch (e) {}
      return json(res, 200, info);
    }
    // 系统资源：GPU 显存/利用率（nvidia-smi）+ 后端进程 CPU/内存
    if (p === '/api/resources') {
      const os = require('os');
      const totalMemMB = Math.round(os.totalmem()/1024/1024);
      const freeMemMB = Math.round(os.freemem()/1024/1024);
      const out = { ok:true, gpu:null, proc:null, cpu:null,
        sysMem:{ totalMB:totalMemMB, usedMB:totalMemMB-freeMemMB, freeMB:freeMemMB } };
      // GPU
      try {
        if (fs.existsSync(SMIPATH)) {
          const { stdout } = await execFileAsync(SMIPATH,
            ['--query-gpu=memory.used,memory.total,utilization.gpu,utilization.memory,temperature.gpu,power.draw',
             '--format=csv,noheader,nounits'], { timeout: 2500, windowsHide: true });
          const a = stdout.trim().split(/\r?\n/)[0].split(',').map(x => parseFloat(x.trim()) || 0);
          out.gpu = { usedMB:a[0], totalMB:a[1], utilPct:a[2], memUtilPct:a[3], tempC:a[4], powerW:a[5] };
        }
      } catch (e) {}
      // 后端进程：优先 child.pid，否则从端口反查
      let pid = child && isChildAlive() ? child.pid : null;
      if (!pid) {
        try {
          const { stdout } = await execFileAsync('netstat',
            ['-ano','-p','TCP'], { timeout: 2500, windowsHide: true });
          const line = stdout.split(/\r?\n/).find(l => l.includes(':'+CFG.serverPort+' ') && /LISTENING/i.test(l));
          if (line) pid = parseInt(line.trim().split(/\s+/).pop(), 10) || null;
        } catch (e) {}
      }
      if (pid) {
        try {
          const ps = 'Get-Process -Id '+pid+' -ErrorAction SilentlyContinue | ForEach-Object { "{0}|{1}|{2}|{3}" -f $_.Id,[math]::Round($_.WorkingSet64/1MB),[math]::Round($_.PrivateMemorySize64/1MB),[math]::Round($_.CPU,1) }';
          const { stdout } = await execFileAsync('powershell.exe',
            ['-NoProfile','-NonInteractive','-Command',ps], { timeout: 3000, windowsHide: true });
          const a = stdout.trim().split('|');
          if (a.length >= 4) out.proc = { pid:parseInt(a[0]), memMB:parseFloat(a[1]), privateMB:parseFloat(a[2]), cpuSec:parseFloat(a[3]) };
        } catch (e) {}
      }
      return json(res, 200, out);
    }
    // 弹出 Windows 原生文件/文件夹选择框，返回选中路径（解决用户不会手填路径的痛点）
    if (p === '/api/pick' && req.method === 'POST') {
      const body = JSON.parse((await readBody(req)) || '{}');
      const mode = body.mode === 'dir' || body.mode === 'dir-engine' ? body.mode : 'file';
      try {
        // dir-engine：真正弹出文件夹选择框（后端目录结构不固定，直接选文件夹最直观）。
        // FolderBrowserDialog 在桌面交互会话里能正常显示；用 STA + windowsHide:false 保证窗口可见。
        if (mode === 'dir-engine') {
          const ps = "Add-Type -AssemblyName System.Windows.Forms; $d=New-Object System.Windows.Forms.FolderBrowserDialog; "+
               "$d.Description='选择后端所在的文件夹（里面可含多个 llama-server.exe）'; "+
               "if($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK){ Write-Output $d.SelectedPath }";
          const { stdout } = await execFileAsync('powershell.exe',
            ['-NoProfile','-STA','-Command',ps], { timeout: 180000, windowsHide: false });
          const picked = stdout.trim().split(/\r?\n/).filter(Boolean).pop() || '';
          return json(res, 200, { ok: !!picked, path: picked, mode });
        }
        // 统一用 OpenFileDialog（FolderBrowserDialog 在后台服务里不稳定/不显示）。
        // dir 模式：让用户随便选一个模型文件，然后返回它所在的"总文件夹"——
        // 典型结构是 总文件夹/模型A文件夹/A.gguf，所以往上找：文件→模型文件夹→总文件夹。
        const isDir = mode === 'dir';
        const title = isDir ? '在模型文件夹里随便选一个模型文件（会自动识别整个文件夹）' : '选择 GGUF 模型文件';
        const ps = "Add-Type -AssemblyName System.Windows.Forms; $d=New-Object System.Windows.Forms.OpenFileDialog; "+
             "$d.Title='"+title+"'; $d.Filter='GGUF模型|*.gguf|所有文件|*.*'; $d.Multiselect=$false; "+
             "if($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK){ Write-Output $d.FileName }";
        const { stdout } = await execFileAsync('powershell.exe',
          ['-NoProfile','-STA','-Command',ps], { timeout: 180000, windowsHide: false });
        let picked = stdout.trim().split(/\r?\n/).filter(Boolean).pop() || '';
        if (isDir && picked) {
          // 往上两级：A.gguf 的父目录是"模型A文件夹"，再上一级是"总文件夹"
          const modelFolder = path.dirname(picked);
          const parentFolder = path.dirname(modelFolder);
          // 若模型文件直接躺在总文件夹下（没有单独一层），parentFolder 更合适；
          // 这里统一取 parentFolder 作为扫描根，能覆盖"总文件夹/模型X/A.gguf"结构。
          picked = parentFolder && parentFolder.length > 3 ? parentFolder : modelFolder;
        }
        return json(res, 200, { ok: !!picked, path: picked, mode });
      } catch (e) {
        return json(res, 200, { ok:false, error: e.message });
      }
    }
    // ===== Agent：内置工具清单 =====
    if (p === '/api/tools/builtin') {
      return json(res, 200, { ok:true, tools: BUILTIN_TOOLS });
    }
    // 执行工具：内置 或 MCP（body: {kind:'builtin'|'mcp', name, args, server?}）
    if (p === '/api/tools/call' && req.method === 'POST') {
      const body = JSON.parse((await readBody(req)) || '{}');
      const name = String(body.name||'');
      if (!name) return json(res, 400, { ok:false, text:'缺少工具名' });
      let result;
      if (body.kind === 'mcp') {
        const server = String(body.server||'');
        try {
          const c = MCP.getConn(server);
          if (!c) return json(res, 200, { ok:false, text:`MCP 服务「${server}」不存在或未配置` });
          result = await c.callTool(name, body.args||{});
        } catch (e) { result = { ok:false, text:'MCP 工具调用失败：'+e.message }; }
      } else {
        result = await execBuiltin(name, body.args||{});
      }
      log('INFO','tool', `调用 ${body.kind==='mcp'?'MCP/'+body.server:'内置'}/${name} → ${result.ok?'成功':'失败'}`);
      return json(res, 200, Object.assign({ ok:result.ok, text:result.text }, result.extra||{}));
    }
    // ===== MCP 服务配置与连接 =====
    if (p === '/api/mcp/config' && req.method === 'GET')
      return json(res, 200, { ok:true, config: MCP.loadMcpCfg() });
    if (p === '/api/mcp/config' && req.method === 'POST') {
      const body = JSON.parse((await readBody(req)) || '{}');
      const cfg = MCP.saveMcpCfg(body);
      log('INFO','mcp','MCP 配置已保存，服务数='+Object.keys(cfg.mcpServers).length);
      return json(res, 200, { ok:true, config:cfg, note:'配置已保存，需重连服务生效' });
    }
    if (p === '/api/mcp/status')
      return json(res, 200, { ok:true, servers: await MCP.status() });
    if (p === '/api/mcp/connect' && req.method === 'POST') {
      const body = JSON.parse((await readBody(req)) || '{}');
      const name = String(body.name||'');
      try {
        const c = MCP.getConn(name);
        if (!c) return json(res, 200, { ok:false, error:`服务「${name}」未配置` });
        const r = await c.connect();
        return json(res, 200, Object.assign({ ok:true, name }, r));
      } catch (e) {
        log('ERROR','mcp',`连接 ${name} 失败：${e.message}`);
        return json(res, 200, { ok:false, name, error:e.message });
      }
    }
    if (p === '/api/mcp/disconnect' && req.method === 'POST') {
      MCP.disconnectAll();
      log('INFO','mcp','已断开所有 MCP 服务');
      return json(res, 200, { ok:true });
    }
    if (p === '/api/mcp/tools' && req.method === 'POST') {
      const body = JSON.parse((await readBody(req)) || '{}');
      const name = String(body.name||'');
      try {
        const c = MCP.getConn(name);
        if (!c) return json(res, 200, { ok:false, error:'服务未配置' });
        const tools = await c.listTools(!!body.force);
        return json(res, 200, { ok:true, name, tools });
      } catch (e) { return json(res, 200, { ok:false, error:e.message }); }
    }
    // 退出：停后端释放显存/内存 + 断 MCP 服务 + 清 pid 缓存，然后关闭控制台
    if (p === '/api/shutdown' && req.method === 'POST') {
      json(res, 200, { ok:true, message:'正在退出：已停止后端与工具服务，显存/内存即将释放' });
      log('INFO','exit','收到退出请求，清理后端与 MCP…');
      setTimeout(()=>{
        try{ killChildOnExit(); }catch(e){}
        try{ const f=path.join(LOG_DIR,'backend.pid'); if(fs.existsSync(f)) fs.unlinkSync(f); }catch(e){}
        // 写主动停止标记：启动 bat 的看门狗循环看到它就不会自动重启
        try{ fs.writeFileSync(path.join(LOG_DIR,'stop.flag'),'1'); }catch(e){}
        try{ server.close(); }catch(e){}
        setTimeout(()=>process.exit(0), 300);
      }, 150);
      return;
    }
    // 代理后端 API
    // 第三方 API：/api/cloud/<供应商id>/chat/completions 之类，原样转发到对方
    if (p.startsWith('/api/cloud/')) {
      const rest = p.slice('/api/cloud/'.length);
      const i = rest.indexOf('/');
      const pid = i < 0 ? rest : rest.slice(0, i);
      const target = i < 0 ? '/' : rest.slice(i);
      return proxyCloud(req, res, decodeURIComponent(pid), target);
    }
    if (p.startsWith('/v1/') || p === '/slots' || p === '/props' || p === '/health' || p === '/metrics') {
      return proxy(req, res, p);
    }
    // 静态文件
    let rel = p === '/' ? '/index.html' : p;
    const file = path.resolve(ROOT, '.' + rel);
    if (!file.startsWith(path.resolve(ROOT))) return json(res, 403, { error:'Forbidden' });
    if (fs.existsSync(file) && fs.statSync(file).isFile()) {
      const ext = path.extname(file).toLowerCase();
      // 只允许前端资源，阻止敏感文件（.json、.log、.txt、.py 等）
      const safeExts = ['.html','.js','.css','.svg','.ico','.png','.woff2','.ttf','.json','.txt','.py','.md'];
      if (!safeExts.includes(ext)) return json(res, 404, { error: 'Not found' });
      let b = fs.readFileSync(file);
      // 服务端渲染模型列表：即使前端 JS 出问题，下拉框也有模型（兜底）
      if (ext === '.html') {
        try {
          const models = scanModels(false);
          const esc = s => String(s).replace(/&/g,'&amp;').replace(/"/g,'&quot;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
          const opts = models.map(m=>`<option value="${esc(m.path)}">${esc(m.name)} · ${(m.size/1024/1024/1024).toFixed(1)}GB</option>`).join('');
          const firstLabel = models.length ? esc(models[0].name)+' · '+(models[0].size/1024/1024/1024).toFixed(1)+'GB' : '加载模型列表…';
          b = Buffer.from(b.toString('utf8')
            .replace('__MODEL_OPTIONS__', opts)
            .replace('__MODEL_LABEL__', firstLabel), 'utf8');
        } catch (e) {}
      }
      res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream', 'Content-Length': b.length,
        'Cache-Control': ext === '.html' ? 'no-store' : 'public, max-age=60' });
      return res.end(b);
    }
    return json(res, 404, { error: 'Not found' });
  } catch (e) {
    log('ERROR','http', e.message);
    return json(res, 500, { error: e.message });
  }
});

// 清理上次残留的孤儿后端：pid 文件存在就说明上次控制台非正常退出，杀掉它
function cleanupOrphan(){
  try{
    const f=path.join(LOG_DIR,'backend.pid');
    if(!fs.existsSync(f)) return;
    const oldPid=parseInt(fs.readFileSync(f,'utf8').trim(),10);
    if(oldPid && oldPid!==process.pid){
      // 确认这个 pid 是不是 llama-server（避免误杀 PID 被复用的其他进程）
      try{
        const { stdout } = execFileSyncSafe('tasklist',['/FI',`PID eq ${oldPid}`,'/FO','CSV','/NH']);
        const s=stdout.toString();
        if(/llama-server/i.test(s)){
          execFileSyncSafe('taskkill',['/PID',String(oldPid),'/F','/T']);
          log('INFO','boot',`清理上次残留的孤儿后端 pid=${oldPid}`);
        }
      }catch(e){}
    }
    fs.unlinkSync(f);
  }catch(e){}
}
// 控制台退出时，主动杀掉后端（防止关掉浏览器/控制台后后端成孤儿占显存）
function killChildOnExit(){
  if(child && child.pid){
    try{ execFileSyncSafe('taskkill',['/PID',String(child.pid),'/F','/T']); }catch(e){}
  }
  try{ MCP.disconnectAll(); }catch(e){}   // 顺带关掉 MCP 服务子进程，避免孤儿
}
['exit','SIGINT','SIGTERM','SIGHUP'].forEach(ev=>{
  try{ process.on(ev,()=>{
    try{ VOICE.stopAllVoiceServices(); }catch(e){}   // 别留下识别/合成进程占内存
    killChildOnExit();
    if(ev!=='exit') process.exit(0);
  }); }catch(e){}
});

// 启动时处理端口上的后端：能认领就认领（控制台重启后状态正确）；
// 认领不了（/health 不通）但端口确实被 llama-server 占着，说明是上次残留的
// 僵死进程——它既不让出端口，也管不了，必须清掉，否则"启动"撞端口、"停止"说未运行。
async function reclaimOrZombie(){
  if (await adoptExisting()) return;
  const occ = portOwner();
  if (occ && /llama/i.test(occ.name)) {
    try { execFileSyncSafe('taskkill', ['/PID', String(occ.pid), '/F', '/T']); } catch(e){}
    log('WARN','boot',`端口 ${CFG.serverPort} 上有无响应的残留后端（pid=${occ.pid}），已清理，可直接启动`);
  }
}

server.listen(PORT, HOST, () => {
  log('INFO','boot', `LLM Studio 控制台启动 · 端口 ${PORT} · 监听 ${HOST} · Node ${process.version}`);
  if (HOST === '0.0.0.0') log('INFO','boot', '⚠ 局域网模式已开启：同网段设备可用 http://<本机IP>:8765/ 访问');
  log('INFO','boot', `后端目标端口 ${CFG.serverPort} · 配置文件 ${CFG_FILE}`);
  cleanupOrphan();   // 先清上次残留
  // 认领已在运行的后端（控制台重启后仍显示正确状态）
  reclaimOrZombie().catch(e => log('WARN','boot','认领后端失败：'+e.message));
  // 语音服务全部按需启动：识别/合成都不在开机时拉起。
  // 首次朗读或识别时由 /api/tts、/api/asr 自动唤醒，闲置 N 秒后 voice.js 自动回收。
  log('INFO','voice','语音服务已设为按需启动（朗读/识别时自动唤醒，闲置自动释放）');
  // 自动连接已配置的 MCP 服务（异步、失败静默），重启后开箱即用
  (async()=>{
    const names=Object.keys(MCP.loadMcpCfg().mcpServers||{});
    for(const n of names){
      try{
        const c=MCP.getConn(n);
        if(c) await c.connect();
      }catch(e){ log('WARN','mcp',`自动连接 ${n} 失败：${e.message}`); }
    }
    if(names.length) log('INFO','mcp','MCP 自动连接完成');
  })();
});
server.on('error', e => log('ERROR','boot', '监听失败：' + e.message));
