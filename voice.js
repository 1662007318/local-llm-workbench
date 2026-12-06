'use strict';
/**
 * 语音模块：TTS（系统语音 / Edge 神经网络音色）+ ASR（本地 faster-whisper）
 * 不引入任何 npm 依赖：SAPI 走 PowerShell，Edge 走 Node 内置 WebSocket，ASR 走现成的 exe。
 */
const fs = require('fs');
const os = require('os');
const path = require('path');
const http = require('http');
const crypto = require('crypto');
const { execFile } = require('child_process');

const ROOT = __dirname;
const SCRIPTS = path.join(ROOT, 'scripts');
const TMP = path.join(os.tmpdir(), 'llm-studio-voice');

// 常驻语音服务端口（scripts/asr_server.py / cosyvoice_server.py）
const ASR_PORT = Number(process.env.ASR_PORT || 8689);
const COSY_PORT = Number(process.env.COSY_PORT || 8688);
const SOVITS_PORT = Number(process.env.SOVITS_PORT || 8690);

// ---------- 小工具 ----------
function ensureTmp() {
  try { fs.mkdirSync(TMP, { recursive: true }); } catch (e) {}
  return TMP;
}
function rid() {
  return Date.now().toString(36) + crypto.randomBytes(3).toString('hex');
}
function run(file, args, opts) {
  return new Promise((resolve, reject) => {
    execFile(file, args, Object.assign({ windowsHide: true, maxBuffer: 8 * 1024 * 1024 }, opts || {}), (err, stdout, stderr) => {
      if (err) { err.stdout = stdout; err.stderr = stderr; return reject(err); }
      resolve({ stdout: String(stdout || ''), stderr: String(stderr || '') });
    });
  });
}
const POWERSHELL = 'powershell.exe';
const PS_ARGS = ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File'];

// ---------- TTS：Windows 系统语音（SAPI） ----------
let sapiCache = { at: 0, voices: null };

async function listSapiVoices(force) {
  if (!force && sapiCache.voices && Date.now() - sapiCache.at < 60000) return sapiCache.voices;
  const script = path.join(SCRIPTS, 'tts_voices.ps1');
  if (!fs.existsSync(script)) return [];
  try {
    const { stdout } = await run(POWERSHELL, PS_ARGS.concat([script]), { timeout: 20000 });
    const voices = stdout.split(/\r?\n/).map(l => l.trim()).filter(Boolean).map(line => {
      const [name, culture, gender, age] = line.split('|');
      return { id: name, name, culture: culture || '', gender: gender || '', age: age || '', engine: 'sapi' };
    }).filter(v => v.name);
    sapiCache = { at: Date.now(), voices };
    return voices;
  } catch (e) {
    return sapiCache.voices || [];
  }
}

async function ttsSapi(text, opt) {
  const o = opt || {};
  const script = path.join(SCRIPTS, 'tts_sapi.ps1');
  if (!fs.existsSync(script)) throw new Error('缺少 scripts/tts_sapi.ps1');
  ensureTmp();
  const id = rid();
  const inFile = path.join(TMP, 'tts_in_' + id + '.txt');
  const outFile = path.join(TMP, 'tts_out_' + id + '.wav');
  fs.writeFileSync(inFile, String(text), 'utf8');
  try {
    const vol = (o.volume === undefined || o.volume === null || o.volume === '') ? 100 : Number(o.volume);
    const args = ['-InFile', inFile, '-Out', outFile,
      '-Rate', String(Math.max(-10, Math.min(10, Number(o.rate) || 0))),
      '-Pitch', String(Math.max(-50, Math.min(50, Number(o.pitch) || 0))),
      '-Volume', String(Math.max(0, Math.min(100, isNaN(vol) ? 100 : vol)))];
    // 空音色别传：PowerShell 会把空串当成"缺参数"直接报错
    if (o.voice) args.push('-Voice', String(o.voice));
    await run(POWERSHELL, PS_ARGS.concat([script]).concat(args), { timeout: 120000 });
    if (!fs.existsSync(outFile)) throw new Error('语音合成没有输出文件');
    const buf = fs.readFileSync(outFile);
    if (!buf.length) throw new Error('语音合成为空');
    return { audio: buf, mime: 'audio/wav', engine: 'sapi' };
  } finally {
    for (const f of [inFile, outFile]) { try { fs.unlinkSync(f); } catch (e) {} }
  }
}

// ---------- ASR：本地 faster-whisper ----------
function firstExisting(list) {
  for (const p of list) { try { if (p && fs.existsSync(p)) return p; } catch (e) {} }
  return '';
}
function whisperPaths() {
  const appdata = process.env.APPDATA || path.join(os.homedir(), 'AppData', 'Roaming');
  const exe = firstExisting([
    process.env.LLM_STUDIO_WHISPER_EXE,
    path.join(appdata, 'PotPlayerMini64', 'Engine', 'Faster-Whisper-XXL', 'faster-whisper-xxl.exe'),
    path.join(ROOT, 'tools', 'faster-whisper-xxl.exe')
  ]);
  const modelDir = exe ? firstExisting([
    process.env.LLM_STUDIO_WHISPER_MODEL_DIR,
    path.join(path.dirname(path.dirname(path.dirname(exe))), 'Model'),   // exe 在 ...\PotPlayerMini64\Engine\Faster-Whisper-XXL\，模型在 ...\PotPlayerMini64\Model
    path.join(ROOT, 'tools', 'models')
  ]) : '';
  return { exe, modelDir };
}
function whisperModels(modelDir) {
  const out = [];
  if (!modelDir || !fs.existsSync(modelDir)) return out;
  let ents = [];
  try { ents = fs.readdirSync(modelDir, { withFileTypes: true }); } catch (e) { return out; }
  for (const e of ents) {
    if (!e.isDirectory()) continue;
    const main = path.join(modelDir, e.name, 'model.bin');
    if (fs.existsSync(main)) {
      let mb = 0;
      try { mb = fs.statSync(main).size / 1048576; } catch (er) {}
      out.push({ id: e.name.replace(/^faster-whisper-/, ''), dir: e.name, sizeMB: Math.round(mb) });
    }
  }
  return out.sort((a, b) => b.sizeMB - a.sizeMB);
}
/* ---------- ASR 通道一：常驻服务（推荐） ----------
 * model 已加载在内存里，每次识别约 1 秒（small）/4 秒（turbo）；
 * 走 CPU int8，零显存占用，不和 llama-server 抢卡。
 */
function asrViaService(audio, opt) {
  const o = opt || {};
  const qs = '?lang=' + encodeURIComponent(o.lang || 'zh') +
             '&model=' + encodeURIComponent(o.model || '');
  return new Promise((resolve, reject) => {
    const req = http.request({
      host: '127.0.0.1', port: ASR_PORT, path: '/asr' + qs, method: 'POST',
      headers: { 'Content-Type': 'audio/wav', 'Content-Length': audio.length },
      timeout: 180000,
    }, res => {
      const chunks = [];
      res.on('data', c => chunks.push(c));
      res.on('end', () => {
        let j = {};
        try { j = JSON.parse(Buffer.concat(chunks).toString('utf8')); } catch (e) {}
        if (res.statusCode !== 200 || !j.ok) {
          const err = new Error(j.error || ('识别服务返回 HTTP ' + res.statusCode));
          err.code = 'ASR_SVC_ERR';
          return reject(err);
        }
        resolve({ text: j.text || '', lang: j.lang || '', ms: j.ms || 0,
                  segments: j.segments || [], model: j.model || '', via: 'service' });
      });
    });
    req.on('timeout', () => { const e = new Error('识别服务超时'); e.code = 'ASR_SVC_DOWN'; req.destroy(e); });
    req.on('error', e => { if (!e.code) e.code = 'ASR_SVC_DOWN'; reject(e); });
    req.end(audio);
  });
}

// 探测常驻服务是否在线（给状态接口用，不加载模型）
function probeAsrService(timeoutMs) {
  return probeHttp(ASR_PORT, '/health', timeoutMs || 800);
}

/* ---------- TTS 通道二：CosyVoice2 神经网络合成（8688） ----------
 * 比系统 SAPI 自然得多，支持：
 *   - zero_shot 克隆（3-10 秒参考音频）
 *   - instruct2 自然语言指令控制音色（"低沉冷静、语速偏慢"）
 * 首次加载模型约 45 秒、占约 2.6GB 显存，所以由控制台显式启停。
 */
/** 列出合成服务里的音色预设（服务没起时返回空数组，不抛错） */
function listCosyVoices() {
  return new Promise(resolve => {
    const req = http.request({
      host: '127.0.0.1', port: COSY_PORT, path: '/voices', method: 'GET', timeout: 1500,
    }, res => {
      const cs = [];
      res.on('data', c => cs.push(c));
      res.on('end', () => {
        try { resolve(JSON.parse(Buffer.concat(cs).toString('utf8')).voices || []); }
        catch (e) { resolve([]); }
      });
    });
    req.on('error', () => resolve([]));
    req.on('timeout', () => { req.destroy(); resolve([]); });
    req.end();
  });
}

/** 把用户录的参考音频存成新音色（服务端落盘 + 立刻可用） */
function saveRef(audio, text) {
  return new Promise((resolve, reject) => {
    const qs = '?text=' + encodeURIComponent(text || '');
    const req = http.request({
      host: '127.0.0.1', port: COSY_PORT, path: '/voice/ref' + qs, method: 'POST',
      headers: { 'Content-Type': 'audio/wav', 'Content-Length': audio.length },
      timeout: 60000,
    }, res => {
      const cs = [];
      res.on('data', c => cs.push(c));
      res.on('end', () => {
        let j = {};
        try { j = JSON.parse(Buffer.concat(cs).toString('utf8')); } catch (e) {}
        if (res.statusCode !== 200) return reject(new Error(j.error || ('HTTP ' + res.statusCode)));
        resolve(j);
      });
    });
    req.on('timeout', () => { const e = new Error('保存超时'); e.code = 'COSY_DOWN'; req.destroy(e); });
    req.on('error', e => { if (!e.code) e.code = 'COSY_DOWN'; reject(e); });
    req.end(audio);
  });
}

function ttsViaCosy(text, opt) {
  const o = opt || {};
  const payload = {
    text: String(text || ''),
    voice: o.voice || '',
    instruct: o.instruct || '',
    speed: Number(o.speed) || 1.0,
  };
  if (o.steps) payload.steps = Number(o.steps);
  const body = Buffer.from(JSON.stringify(payload), 'utf8');
  return new Promise((resolve, reject) => {
    const req = http.request({
      host: '127.0.0.1', port: COSY_PORT, path: '/tts', method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Content-Length': body.length },
      timeout: 300000,
    }, res => {
      const chunks = [];
      res.on('data', c => chunks.push(c));
      res.on('end', () => {
        if (res.statusCode !== 200) {
          let msg = 'HTTP ' + res.statusCode;
          try { msg = JSON.parse(Buffer.concat(chunks).toString('utf8')).error || msg; } catch (e) {}
          const err = new Error(msg); err.code = 'COSY_ERR';
          return reject(err);
        }
        resolve({
          audio: Buffer.concat(chunks),
          mime: 'audio/wav',
          engine: 'cosyvoice2',
          synthMs: Number(res.headers['x-synth-ms'] || 0),
          duration: Number(res.headers['x-duration'] || 0),
        });
      });
    });
    req.on('timeout', () => { const e = new Error('合成超时'); e.code = 'COSY_DOWN'; req.destroy(e); });
    req.on('error', e => { if (!e.code) e.code = 'COSY_DOWN'; reject(e); });
    req.end(body);
  });
}

/* ---------- TTS 通道三：GPT-SoVITS v2Pro（8690） ----------
 * 零样本克隆：参考音频 3-10 秒单句 + 对应文本。比 CosyVoice 更自然、底噪更低。
 * 显存约 3.2GB，首次加载 ~15 秒；与 CosyVoice/文本模型互斥，分时启动。
 */
const SOVITS_PRESETS = [
  { id: 'bzn_c1', label: '标贝女声 · 书刊叙述（推荐）', file: 'bzn_c1' },
  { id: 'bzn_c2', label: '标贝女声 · 生活口语', file: 'bzn_c2' },
  { id: 'bzn_c3', label: '标贝女声 · 文雅书面', file: 'bzn_c3' },
  { id: 'bzn_c4', label: '标贝女声 · 新闻播报', file: 'bzn_c4' },
];

/** 列出 GPT-SoVITS 可用的参考音色：内置预设 + 用户录制的自定义音色 */
function listSovitsVoices() {
  const out = [];
  for (const v of SOVITS_PRESETS) {
    try {
      if (fs.existsSync(path.join(VOICE_DIR, v.file + '.wav')) &&
          fs.existsSync(path.join(VOICE_DIR, v.file + '.txt'))) {
        out.push({ id: v.id, label: v.label });
      }
    } catch (e) {}
  }
  // 用户录制：svc_<时间戳>.wav + 同名 .txt，按时间倒序放前面
  try {
    const custom = fs.readdirSync(VOICE_DIR)
      .filter(f => /^svc_\d+\.wav$/i.test(f))
      .map(f => {
        const id = f.slice(0, -4);
        if (!fs.existsSync(path.join(VOICE_DIR, id + '.txt'))) return null;
        const ts = Number(id.slice(4));
        return { id, label: '🎤 我的音色 · ' + new Date(ts).toLocaleString('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' }), ts };
      })
      .filter(Boolean)
      .sort((a, b) => b.ts - a.ts);
    for (const c of custom) out.push({ id: c.id, label: c.label });
  } catch (e) {}
  return out;
}

/** 保存用户录制的 GPT-SoVITS 参考音色（wav + 对应文本） */
function saveSovitsRef(audio, text) {
  const t = String(text || '').trim();
  if (!t) throw new Error('参考文本不能为空');
  const id = 'svc_' + Date.now();
  fs.writeFileSync(path.join(VOICE_DIR, id + '.wav'), audio);
  fs.writeFileSync(path.join(VOICE_DIR, id + '.txt'), t, 'utf8');
  // 从 wav 头算时长（浏览器录的是 16bit PCM，data 块在 44 字节后）
  let duration = 0;
  try {
    if (audio.slice(0, 4).toString() === 'RIFF') {
      const rate = audio.readUInt32LE(24);
      const bytes = audio.readUInt32LE(40);
      if (rate > 0) duration = bytes / (rate * 2);
    }
  } catch (e) {}
  return { ok: true, id, label: '🎤 我的音色', duration, voices: listSovitsVoices() };
}

function ttsViaSovits(text, opt) {
  const o = opt || {};
  const voiceId = String(o.voice || 'bzn_c1');
  // 自定义音色：svc_<时间戳>；内置预设：bzn_cN。两者都是 wav + 同名 txt。
  const isCustom = /^svc_\d+$/.test(voiceId);
  const builtin = SOVITS_PRESETS.find(v => v.id === voiceId);
  const file = isCustom ? voiceId : (builtin ? builtin.file : 'bzn_c1');
  const wav = path.join(VOICE_DIR, file + '.wav');
  let promptText = '';
  try { promptText = fs.readFileSync(path.join(VOICE_DIR, file + '.txt'), 'utf8').trim(); } catch (e) {}
  if (!promptText) return Promise.reject(new Error('参考音色缺少对应文本，无法克隆'));
  const payload = {
    text: String(text || ''),
    text_lang: 'all_zh',
    ref_audio_path: wav.replace(/\\/g, '/'),
    prompt_text: promptText,
    prompt_lang: 'all_zh',
    top_k: Number(o.topK) || 15,
    top_p: 1,
    temperature: o.temp !== undefined ? Number(o.temp) : 1,
    text_split_method: 'cut0',
    batch_size: 1,
    speed_factor: Number(o.speed) || 1.0,
    streaming_mode: false,
    parallel_infer: true,
    repetition_penalty: o.repPenalty !== undefined ? Number(o.repPenalty) : 1.35,
  };
  const body = Buffer.from(JSON.stringify(payload), 'utf8');
  return new Promise((resolve, reject) => {
    const req = http.request({
      host: '127.0.0.1', port: SOVITS_PORT, path: '/tts', method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Content-Length': body.length },
      timeout: 300000,
    }, res => {
      const chunks = [];
      res.on('data', c => chunks.push(c));
      res.on('end', () => {
        const buf = Buffer.concat(chunks);
        if (res.statusCode !== 200) {
          let msg = 'HTTP ' + res.statusCode;
          try { const j = JSON.parse(buf.toString('utf8')); msg = j.Exception || j.error || j.message || msg; } catch (e) {}
          const err = new Error(msg); err.code = 'SOVITS_ERR';
          return reject(err);
        }
        resolve({ audio: buf, mime: 'audio/wav', engine: 'gpt-sovits' });
      });
    });
    req.on('timeout', () => { const e = new Error('合成超时'); e.code = 'SOVITS_DOWN'; req.destroy(e); });
    req.on('error', e => { if (!e.code) e.code = 'SOVITS_DOWN'; reject(e); });
    req.end(body);
  });
}

async function asrWhisper(audio, opt) {
  const o = opt || {};
  // 1) 先试常驻服务
  try {
    return await asrViaService(audio, o);
  } catch (e) {
    if (e && e.code === 'ASR_SVC_ERR') throw e;   // 服务在跑但报错，别绕远路重跑一遍
    logWarn('常驻识别服务不可用，回退到 exe 方式：' + String((e && e.message) || '').slice(0, 120));
  }
  // 2) 回退：每次起一个 faster-whisper-xxl.exe（慢，但服务没起来时仍能用）
  const { exe, modelDir } = whisperPaths();
  if (!exe) throw new Error('没找到 faster-whisper（可在设置里指定 exe 路径）');
  const models = whisperModels(modelDir);
  const want = String(o.model || '').trim();
  const model = want || (models[0] ? models[0].id : 'large-v3-turbo');
  ensureTmp();
  const id = rid();
  const inFile = path.join(TMP, 'asr_in_' + id + '.wav');
  const outDir = path.join(TMP, 'asr_' + id);
  fs.writeFileSync(inFile, audio);
  try { fs.mkdirSync(outDir, { recursive: true }); } catch (e) {}
  const args = [
    inFile,
    '--model', model,
    '--output_format', 'json',
    '--output_dir', outDir,
    '--beep_off'
  ];
  if (modelDir) args.push('--model_dir', modelDir);
  if (o.lang && o.lang !== 'auto') args.push('--language', String(o.lang));
  if (o.device !== 'cpu') { args.push('--device', 'cuda', '--compute_type', o.computeType || 'float16'); }
  const t0 = Date.now();
  try {
    await run(exe, args, { timeout: 240000, cwd: path.dirname(exe) });
  } catch (e) {
    // 显卡这边出问题（显存被占满/CUDA 不可用）就退回 CPU 再试一次
    if (!/cpu/.test(args.join(' '))) {
      logWarn('whisper CUDA 失败，改用 CPU 重试：' + (e.stderr || e.message).slice(0, 200));
      const cpuArgs = args.filter(a => !/^(--device|--compute_type|cuda|float16)$/.test(a));
      cpuArgs.push('--device', 'cpu', '--compute_type', 'int8');
      await run(exe, cpuArgs, { timeout: 300000, cwd: path.dirname(exe) });
    } else throw e;
  }
  let text = '';
  let lang = '';
  try {
    const files = fs.readdirSync(outDir);
    const jf = files.find(f => f.toLowerCase().endsWith('.json'));
    if (jf) {
      const j = JSON.parse(fs.readFileSync(path.join(outDir, jf), 'utf8'));
      text = String(j.text || '').trim();
      lang = String(j.language || '');
      if (!text && Array.isArray(j.segments)) text = j.segments.map(s => s.text || '').join('').trim();
    }
    if (!text) {
      const tf = files.find(f => f.toLowerCase().endsWith('.txt'));
      if (tf) text = fs.readFileSync(path.join(outDir, tf), 'utf8').replace(/^\[[^\]]*\]\s*/gm, '').trim();
    }
  } finally {
    try { fs.unlinkSync(inFile); } catch (e) {}
    try { fs.rmSync(outDir, { recursive: true, force: true }); } catch (e) {}
  }
  return { text, language: lang, ms: Date.now() - t0, engine: 'whisper', model };
}
function logWarn(msg) {
  try { console.log('[WARN] [voice] ' + msg); } catch (e) {}
}

/* ---------- 常驻语音子进程管理（ASR / CosyVoice） ---------- */
const { spawn: spawnProc } = require('child_process');

const ASR_PY = path.join(ROOT, 'models', '.venv-asr', 'Scripts', 'python.exe');
const ASR_SCRIPT = path.join(SCRIPTS, 'asr_server.py');
const COSY_PY = path.join(ROOT, 'models', '.venv-cosyvoice', 'Scripts', 'python.exe');
const COSY_SCRIPT = path.join(SCRIPTS, 'cosyvoice_server.py');
// GPT-SoVITS：复用同一个 venv，脚本和配置都在 GPT-SoVITS 目录里
const SOVITS_DIR = path.join(ROOT, 'GPT-SoVITS');
const SOVITS_PY = COSY_PY;
const SOVITS_SCRIPT = path.join(SOVITS_DIR, 'api_v2.py');
const SOVITS_CFG = path.join(SOVITS_DIR, 'GPT_SoVITS', 'configs', 'tts_infer_cuda.yaml');
const VOICE_DIR = path.join(ROOT, 'models', 'voice');

const PG = { asr: null, cosy: null, sovits: null };     // 子进程引用

/* ---------- 空闲自动回收：语音服务用完不常驻，闲置 N 秒自动释放显存 ----------
   IDLE.seconds = 0 表示永不回收（保持常驻）；设置面板可改。
   只对「本模块 spawn 的进程」计时，外部手工起的进程不碰。 */
const IDLE = { seconds: 300, timers: {} };
function clearIdleTimer(which) {
  const t = IDLE.timers[which];
  if (t) { clearTimeout(t); delete IDLE.timers[which]; }
}
function armIdleTimer(which) {
  clearIdleTimer(which);
  if (!IDLE.seconds || IDLE.seconds <= 0) return;
  if (!(PG[which] && PG[which].exitCode === null)) return;
  IDLE.timers[which] = setTimeout(() => {
    delete IDLE.timers[which];
    logWarn(`[idle] ${which} 空闲 ${IDLE.seconds}s，自动停止释放显存`);
    stopService(which).catch(() => {});
  }, IDLE.seconds * 1000);
  if (IDLE.timers[which].unref) IDLE.timers[which].unref();   // 不拖住进程退出
}
function touchService(which) { armIdleTimer(which); }
function setIdleSeconds(n) {
  IDLE.seconds = Math.max(0, Number(n) || 0);
  for (const k of Object.keys(IDLE.timers)) armIdleTimer(k);  // 按新时长重排
  return IDLE.seconds;
}
function getIdleSeconds() { return IDLE.seconds; }

function pipeChild(tag, child) {
  const fwd = (d) => {
    String(d).split(/\r?\n/).forEach(line => {
      if (line.trim()) console.log(`[${tag}] ${line}`);
    });
  };
  child.stdout.on('data', fwd);
  child.stderr.on('data', fwd);
  child.on('exit', (code, sig) => {
    console.log(`[${tag}] 进程退出 code=${code} sig=${sig || ''}`);
    if (PG[tag] === child) PG[tag] = null;
  });
}

async function ensureService(which) {
  const isAsr = which === 'asr';
  const isSovits = which === 'sovits';
  const port = isAsr ? ASR_PORT : isSovits ? SOVITS_PORT : COSY_PORT;
  const py = isAsr ? ASR_PY : isSovits ? SOVITS_PY : COSY_PY;
  const script = isAsr ? ASR_SCRIPT : isSovits ? SOVITS_SCRIPT : COSY_SCRIPT;
  const tag = isAsr ? 'asr' : isSovits ? 'sovits' : 'cosy';
  const cwd = isSovits ? SOVITS_DIR : ROOT;
  const args = isSovits ? [script, '-c', 'GPT_SoVITS/configs/tts_infer_cuda.yaml', '-p', String(SOVITS_PORT)] : [script];

  const up = await probeHttp(port, '/health', 700);
  if (up) { touchService(tag); return { ok: true, running: true, info: up }; }

  // 显存只有 8GB：任一时刻只跑一个语音服务。启动前先停掉另外两个。
  for (const other of ['asr', 'cosy', 'sovits']) {
    if (other === tag) continue;
    const otherUp = await probeHttp(
      other === 'asr' ? ASR_PORT : other === 'sovits' ? SOVITS_PORT : COSY_PORT, '/health', 400);
    if (otherUp) await stopService(other);
  }

  if (!fs.existsSync(py)) {
    return { ok: false, error: `缺少 Python 环境：${py}（需要先装依赖）` };
  }
  if (!fs.existsSync(script)) {
    return { ok: false, error: `缺少服务脚本：${script}` };
  }
  if (PG[tag] && PG[tag].exitCode === null) {
    return { ok: true, running: true, starting: true };
  }

  const env = Object.assign({}, process.env, { PYTHONIOENCODING: 'utf-8', PYTHONUNBUFFERED: '1' });
  const child = spawnProc(py, args, {
    cwd, windowsHide: true, env,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  PG[tag] = child;
  pipeChild(tag, child);

  // 等它就绪：ASR 懒加载很快；两个神经引擎都给 3 分钟
  // （实测显存被文本模型占用时，GPT-SoVITS 首次加载含 CUDA graph 会超过 90 秒）
  const deadline = Date.now() + (isAsr ? 15000 : 180000);
  while (Date.now() < deadline) {
    await new Promise(r => setTimeout(r, 400));
    const j = await probeHttp(port, '/health', 600);
    if (j) { touchService(tag); return { ok: true, running: true, info: j, pid: child.pid }; }
    if (child.exitCode !== null) {
      return { ok: false, error: `${tag}服务启动即退出（code=${child.exitCode}），看控制台日志` };
    }
  }
  return { ok: false, error: `${tag}服务启动超时` };
}

async function stopService(which) {
  const tag = which === 'asr' ? 'asr' : which === 'sovits' ? 'sovits' : 'cosy';
  const port = which === 'asr' ? ASR_PORT : which === 'sovits' ? SOVITS_PORT : COSY_PORT;
  clearIdleTimer(tag);   // 手动/空闲停止都要撤掉计时，别重复触发
  // 先请它自己退（释放模型后 os._exit）
  try {
    await new Promise((resolve) => {
      const req = http.request({ host: '127.0.0.1', port, path: '/shutdown', method: 'POST', timeout: 1500 },
        res => { res.resume(); res.on('end', resolve); });
      req.on('timeout', () => { req.destroy(); resolve(); });
      req.on('error', () => resolve());
      req.end();
    });
  } catch (e) {}
  await new Promise(r => setTimeout(r, 600));
  const child = PG[tag];
  if (child && child.exitCode === null) {
    try { child.kill(); } catch (e) {}
  }
  PG[tag] = null;
  const still = await probeHttp(port, '/health', 500);
  return { ok: !still, running: !!still };
}

function stopAllVoiceServices() {
  for (const k of Object.keys(PG)) {
    clearIdleTimer(k);
    const c = PG[k];
    if (c && c.exitCode === null) { try { c.kill(); } catch (e) {} }
    PG[k] = null;
  }
}

// 通用 HTTP 探测（返回解析后的 JSON，失败返回 null）
function probeHttp(port, p, timeoutMs) {
  return new Promise((resolve) => {
    const req = http.request({ host: '127.0.0.1', port, path: p, method: 'GET', timeout: timeoutMs || 800 },
      res => {
        const chunks = [];
        res.on('data', c => chunks.push(c));
        res.on('end', () => {
          try { resolve(JSON.parse(Buffer.concat(chunks).toString('utf8'))); }
          catch (e) { resolve(null); }
        });
      });
    req.on('timeout', () => { req.destroy(); resolve(null); });
    req.on('error', () => resolve(null));
    req.end();
  });
}

// ---------- 汇总状态 ----------
async function voiceStatus() {
  const { exe, modelDir } = whisperPaths();
  const sapi = await listSapiVoices();
  const svc = await probeAsrService(900);   // 常驻服务在线时优先用它
  return {
    ok: true,
    tts: {
      default: 'sapi',
      sapi: { available: sapi.length > 0, voices: sapi }
    },
    asr: {
      available: !!exe || !!svc,
      engine: svc ? 'faster-whisper(常驻)' : 'faster-whisper(exe)',
      mode: svc ? 'service' : 'exe',
      service: svc ? {
        port: ASR_PORT, loaded: svc.loaded, device: svc.device,
        computeType: svc.compute_type, loadedMs: svc.loaded_ms,
        default: svc.default, models: svc.models,
      } : null,
      exe,
      modelDir,
      models: whisperModels(modelDir),
      cuda: true
    }
  };
}

module.exports = {
  voiceStatus, ttsSapi, ttsViaCosy, listCosyVoices, saveRef, asrWhisper, whisperPaths,
  ttsViaSovits, listSovitsVoices, saveSovitsRef,
  asrViaService, probeAsrService, probeHttp,
  ensureService, stopService, stopAllVoiceServices,
  touchService, setIdleSeconds, getIdleSeconds,
  ASR_PORT, COSY_PORT, SOVITS_PORT, ASR_PY, COSY_PY,
};
