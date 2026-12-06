#!/usr/bin/env node
/**
 * 语音合成命令行试听：改参数 → 立即听
 *
 *   node scripts/try_tts.js --text "要念的句子" --voice yujie_a --speed 0.95
 *   node scripts/try_tts.js --text "..." --steps 10 --instruct "用慵懒低音女声说话"
 *
 * 参数：--text --voice --speed --steps --instruct --out --port --noplay
 * 默认走控制台 8765（同源代理），也可 --port 8688 直连合成服务。
 */
const http = require('http');
const fs = require('fs');
const path = require('path');
const { execFile } = require('child_process');

function parseArgs(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i++) {
    const k = argv[i];
    if (!k.startsWith('--')) continue;
    const next = argv[i + 1];
    if (next && !next.startsWith('--')) { out[k.slice(2)] = next; i++; }
    else out[k.slice(2)] = true;
  }
  return out;
}

const a = parseArgs(process.argv.slice(2));
const text = String(a.text || '你好，我是本地语音合成。这样听起来自然吗？');
const port = Number(a.port) || 8765;
const direct = port === 8688;

const payload = {
  text,
  voice: String(a.voice || 'yujie_a'),
  instruct: String(a.instruct || ''),
  speed: Number(a.speed) || 1.0,
  steps: Number(a.steps) || 6,
};
if (!direct) payload.engine = 'cosy';

const outPath = path.resolve(a.out || path.join(__dirname, '_out', 'try.wav'));
fs.mkdirSync(path.dirname(outPath), { recursive: true });

const body = Buffer.from(JSON.stringify(payload), 'utf8');
const t0 = Date.now();

const req = http.request({
  host: '127.0.0.1',
  port,
  path: direct ? '/tts' : '/api/tts',
  method: 'POST',
  headers: { 'Content-Type': 'application/json', 'Content-Length': body.length },
  timeout: 180000,
}, res => {
  const chunks = [];
  res.on('data', c => chunks.push(c));
  res.on('end', () => {
    const ms = Date.now() - t0;
    if (res.statusCode !== 200) {
      let msg = 'HTTP ' + res.statusCode;
      try { msg = JSON.parse(Buffer.concat(chunks).toString('utf8')).error || msg; } catch (e) {}
      console.error('合成失败：' + msg);
      process.exit(2);
    }
    const buf = Buffer.concat(chunks);
    fs.writeFileSync(outPath, buf);
    console.log(`voice=${payload.voice} speed=${payload.speed} steps=${payload.steps}`);
    console.log(`文本「${text.slice(0, 30)}」`);
    console.log(`用时 ${ms}ms ｜ 文件 ${(buf.length / 1024).toFixed(0)}KB → ${outPath}`);
    if (a.instruct) console.log(`语气「${payload.instruct}」`);
    if (!a.noplay) {
      execFile('cmd', ['/c', 'start', '', outPath], () => {});
    }
  });
});

req.on('timeout', () => { console.error('合成超时（服务没起或模型还在加载）'); req.destroy(); process.exit(3); });
req.on('error', e => {
  console.error('连不上 127.0.0.1:' + port + ' —— ' + e.message);
  console.error('先确认控制台在跑（双击 启动LLM-Studio.bat），语音分组里点了「▶ 启动合成」。');
  process.exit(1);
});
req.end(body);
