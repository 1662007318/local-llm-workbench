/**
 * LLM Studio · MCP 客户端（零依赖，Node 内置模块）
 * 通过 stdio 连接 MCP server（npx 启动的 Playwright / filesystem 等），
 * 使用 JSON-RPC 2.0 换行分隔协议：initialize → tools/list → tools/call。
 *
 * 配置独立于 LocModel：J:\LLM-Studio\mcp.json，格式 { "mcpServers": { name: {command,args,env?} } }
 * 权限提醒：MCP 工具由模型发起调用，前端有"调用前询问"开关，此处不做白名单放行。
 */
'use strict';
const fs = require('fs');
const path = require('path');
const { spawn } = require('child_process');

const ROOT = __dirname;
const MCP_FILE = path.join(ROOT, 'mcp.json');
const LOG_DIR = path.join(ROOT, 'logs');
try { fs.mkdirSync(LOG_DIR, { recursive: true }); } catch (e) {}

function log(msg) {
  const d = new Date();
  const day = `${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,'0')}-${String(d.getDate()).padStart(2,'0')}`;
  const ts = `${String(d.getHours()).padStart(2,'0')}:${String(d.getMinutes()).padStart(2,'0')}:${String(d.getSeconds()).padStart(2,'0')}`;
  try { fs.appendFileSync(path.join(LOG_DIR, day + '.log'), `[${ts}] [MCP] ${msg}\n`); } catch (e) {}
}

function loadMcpCfg() {
  try {
    const j = JSON.parse(fs.readFileSync(MCP_FILE, 'utf8'));
    return j && j.mcpServers && typeof j.mcpServers === 'object' ? j : { mcpServers: {} };
  } catch (e) { return { mcpServers: {} }; }
}
function saveMcpCfg(j) {
  const out = { mcpServers: (j && j.mcpServers && typeof j.mcpServers === 'object') ? j.mcpServers : {} };
  fs.writeFileSync(MCP_FILE, JSON.stringify(out, null, 2), 'utf8');
  return out;
}

// ---- 单个 MCP server 连接 ----
class MCPConn {
  constructor(name, cfg) {
    this.name = name;
    this.cfg = cfg;
    this.proc = null;
    this.nextId = 1;
    this.pending = new Map();
    this.buf = '';
    this.tools = null;
    this.connected = false;
    this.lastError = '';
    this.startAt = 0;
  }
  request(method, params, timeoutMs = 30000) {
    if (!this.proc || this.proc.killed) return Promise.reject(new Error('服务未连接'));
    const id = this.nextId++;
    const line = JSON.stringify({ jsonrpc: '2.0', id, method, params: params || {} }) + '\n';
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(method + ' 超时 (' + timeoutMs + 'ms)'));
      }, timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
      try { this.proc.stdin.write(line); }
      catch (e) { clearTimeout(timer); this.pending.delete(id); reject(e); }
    });
  }
  notify(method, params) {
    if (!this.proc || this.proc.killed) return;
    try { this.proc.stdin.write(JSON.stringify({ jsonrpc: '2.0', method, params: params || {} }) + '\n'); }
    catch (e) {}
  }
  async connect() {
    if (this.connected) return { ok: true, already: true };
    const command = this.cfg.command;
    if (!command) throw new Error('缺少 command');
    // Windows 上 npx 是 npx.cmd，需要 shell 才能解析；shell 模式参数需引号包裹含空格项
    const args = (this.cfg.args || []).map(a => (/\s/.test(String(a)) ? '"' + a + '"' : String(a)));
    const env = Object.assign({}, process.env, this.cfg.env || {});
    log(`连接 ${this.name}: ${command} ${args.join(' ')}`);
    this.proc = spawn(command, args, {
      cwd: ROOT, env, shell: process.platform === 'win32',
      stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true
    });
    this.startAt = Date.now();
    this.proc.stdout.setEncoding('utf8');
    this.proc.stdout.on('data', chunk => {
      this.buf += chunk;
      let i;
      while ((i = this.buf.indexOf('\n')) >= 0) {
        const line = this.buf.slice(0, i).trim();
        this.buf = this.buf.slice(i + 1);
        if (!line) continue;
        let msg;
        try { msg = JSON.parse(line); } catch (e) { continue; }
        if (msg.id != null && this.pending.has(msg.id)) {
          const p = this.pending.get(msg.id);
          this.pending.delete(msg.id);
          clearTimeout(p.timer);
          if (msg.error) p.reject(new Error(msg.error.message || JSON.stringify(msg.error)));
          else p.resolve(msg.result);
        }
      }
    });
    this.proc.stderr.setEncoding('utf8');
    this.proc.stderr.on('data', chunk => {
      const s = String(chunk).trim();
      if (s) { this.lastError = s.slice(0, 500); log(`${this.name} stderr: ${this.lastError}`); }
    });
    this.proc.on('exit', (code, sig) => {
      log(`${this.name} 退出 code=${code} sig=${sig}`);
      this.connected = false;
      for (const p of this.pending.values()) { clearTimeout(p.timer); p.reject(new Error('服务进程已退出')); }
      this.pending.clear();
    });
    this.proc.on('error', e => {
      this.lastError = e.message;
      log(`${this.name} 启动错误: ${e.message}`);
    });
    // MCP 握手
    await this.request('initialize', {
      protocolVersion: '2025-03-26',
      capabilities: {},
      clientInfo: { name: 'LLM-Studio', version: '1.0' }
    }, 30000);
    this.notify('notifications/initialized', {});
    this.connected = true;
    const r = await this.request('tools/list', {}, 30000);
    this.tools = (r && r.tools) || [];
    log(`${this.name} 已连接，${this.tools.length} 个工具`);
    return { ok: true, tools: this.tools.length };
  }
  async listTools(force = false) {
    if (!this.connected) await this.connect();
    if (force || !this.tools) {
      const r = await this.request('tools/list', {}, 30000);
      this.tools = (r && r.tools) || [];
    }
    return this.tools;
  }
  async callTool(name, args, timeoutMs = 120000) {
    if (!this.connected) await this.connect();
    const r = await this.request('tools/call', { name, arguments: args || {} }, timeoutMs);
    // MCP 返回 { content:[{type:'text',text:'...'}], isError?:bool }
    const texts = (r && r.content || []).filter(c => c && c.type === 'text').map(c => c.text).join('\n');
    return { ok: !!(r && !r.isError), text: texts || JSON.stringify(r), raw: r };
  }
  disconnect() {
    if (this.proc && !this.proc.killed) {
      try { this.proc.stdin.end(); } catch (e) {}
      try { this.proc.kill(); } catch (e) {}
    }
    this.connected = false;
    this.tools = null;
  }
}

// ---- 连接池 ----
const conns = new Map();
function getConn(name) {
  if (!conns.has(name)) {
    const cfg = loadMcpCfg().mcpServers[name];
    if (!cfg) return null;
    conns.set(name, new MCPConn(name, cfg));
  }
  return conns.get(name);
}
function disconnectAll() {
  for (const c of conns.values()) c.disconnect();
  conns.clear();
}
async function status() {
  const cfg = loadMcpCfg().mcpServers;
  const out = {};
  for (const name of Object.keys(cfg)) {
    const c = conns.get(name);
    out[name] = {
      connected: !!(c && c.connected),
      tools: c && c.tools ? c.tools.length : 0,
      lastError: c ? c.lastError : ''
    };
  }
  return out;
}

module.exports = {
  MCP_FILE, loadMcpCfg, saveMcpCfg, getConn, disconnectAll, status, log
};
