/**
 * 小说库：本地文本的切片 + BM25 检索（零显存、零外部依赖）
 *  - 前端用 File API 读文本后 POST 内容，本模块只落盘 + 建索引，不读任意路径
 *  - 库文件存 ROOT/novels/<id>.json，重开页面可恢复
 */
'use strict';
const fs = require('fs');
const path = require('path');

const ROOT = __dirname;
const DIR = path.join(ROOT, 'novels');
try { fs.mkdirSync(DIR, { recursive: true }); } catch (e) {}

const CHUNK = 1000;          // 每片约 1000 字（中文）
const OVERLAP = 120;         // 片间重叠，防止句子被切断
const TOPK = 8;              // 默认检索片数
/* 单次可注入模型的正文上限（字）。
   整本书当成一章塞进请求会直接爆上下文（实测 222 万字 ≈ 180 万 token，
   远超 16384），所以「阅读页」必须按字数切：约 9000 字 ≈ 6~7k token，
   给对话历史和回答留足余量。真实章节短于这个数时保持原样不动。 */
const MAX_PAGE = 9000;

/* ---------- 中文分词：二元语法（bigram）+ 英文/数字整词 ---------- */
// BM25 对中文不需要真分词，相邻两字组成的 bigram 足够召回且无需词典
function tokenize(s) {
  const out = [];
  const clean = String(s || '').toLowerCase()
    .replace(/[ \t\r\n]+/g, ' ')
    .replace(/[^\u4e00-\u9fa5a-z0-9 ]/g, ' ');
  // 英文/数字整词
  const words = clean.match(/[a-z0-9]+/g) || [];
  out.push(...words);
  // 汉字 bigram
  const han = clean.replace(/[a-z0-9 ]/g, '');
  for (let i = 0; i < han.length - 1; i++) out.push(han.slice(i, i + 2));
  if (han.length === 1) out.push(han);
  return out;
}

/* ---------- 切片：优先按章节标题断，其次按字数 ---------- */
function splitText(text) {
  const src = String(text || '').replace(/\r\n?/g, '\n');
  const lines = src.split('\n');
  const chapters = [];
  let buf = [], title = '开篇', start = 0, charCount = 0;
  const isHeading = (l) => {
    const t = l.trim();
    if (!t || t.length > 40) return false;
    return /^(第[0-9一二三四五六七八九十百千零〇两]+[章节卷部篇回折集幕])/.test(t)
        || /^(chapter|part|book)\s*\d+/i.test(t)
        || /^卷[0-9一二三四五六七八九十]+/.test(t)
        || /^[（(]?[0-9]{1,3}[))、.]/.test(t);
  };
  const flush = () => {
    const body = buf.join('\n').trim();
    if (body) chapters.push({ title, text: body, chars: body.length });
    buf = [];
  };
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    if (isHeading(l) && buf.join('').length > 80) {
      flush();
      title = l.trim();
    } else {
      buf.push(l);
    }
  }
  flush();
  // 没有章节标题：整篇当一章
  if (!chapters.length && src.trim()) {
    chapters.push({ title: '全文', text: src.trim(), chars: src.trim().length });
  }
  return chapters;
}

function makeChunks(chapters) {
  const chunks = [];
  for (let ci = 0; ci < chapters.length; ci++) {
    const ch = chapters[ci];
    const t = ch.text;
    if (t.length <= CHUNK + OVERLAP) {
      chunks.push({ ch: ci, title: ch.title, text: t });
      continue;
    }
    let pos = 0, n = 0;
    while (pos < t.length) {
      let end = Math.min(pos + CHUNK, t.length);
      if (end < t.length) {
        // 尽量断在句号/换行处
        const tail = t.slice(pos + Math.floor(CHUNK * 0.7), end);
        const cut = Math.max(tail.lastIndexOf('。'), tail.lastIndexOf('\n'), tail.lastIndexOf('！'), tail.lastIndexOf('？'));
        if (cut > 0) end = pos + Math.floor(CHUNK * 0.7) + cut + 1;
      }
      chunks.push({ ch: ci, title: ch.title, part: ++n, text: t.slice(pos, end) });
      if (end >= t.length) break;
      pos = Math.max(pos + 1, end - OVERLAP);
    }
  }
  return chunks;
}

/* ---------- 把切片拼回正文（去掉片间重叠） ---------- */
function joinChunks(list) {
  let out = '';
  for (const c of list) {
    const t = c.text;
    if (!out) { out = t; continue; }
    const max = Math.min(OVERLAP * 2, out.length, t.length);
    let ov = 0;
    for (let k = max; k > 0; k--) {
      if (out.slice(-k) === t.slice(0, k)) { ov = k; break; }
    }
    out += ov ? t.slice(ov) : '\n' + t;
  }
  return out;
}

/* ---------- 阅读页：真实章节太长（或整本书都没分章）时按字数切开 ----------
   目录 toc 保留真实章节标题（检索结果也用它），chapters 是实际翻页单位。 */
function buildPages(toc, chunks) {
  const byCh = new Map();
  chunks.forEach((c, i) => {
    if (!byCh.has(c.ch)) byCh.set(c.ch, []);
    byCh.get(c.ch).push(i);
  });
  const pages = [];
  for (let ci = 0; ci < toc.length; ci++) {
    const ids = byCh.get(ci) || [];
    if (!ids.length) continue;
    const group = [];
    let acc = 0, part = 0;
    const flush = () => {
      if (!group.length) return;
      part++;
      pages.push({ ch: ci, from: group[0], to: group[group.length - 1] + 1, chars: acc, part });
      group.length = 0; acc = 0;
    };
    for (const id of ids) {
      group.push(id);
      acc += chunks[id].text.length;
      if (acc >= MAX_PAGE) flush();
    }
    flush();
    const own = pages.filter((p) => p.ch === ci);
    const base = (toc[ci] && toc[ci].title) || '第 ' + (ci + 1) + ' 章';
    if (own.length > 1) own.forEach((p, i) => { p.title = base + '（' + (i + 1) + '/' + own.length + '）'; });
    else if (own.length === 1) own[0].title = base;
  }
  return pages;
}

/* ---------- BM25 索引 ---------- */
function buildIndex(chunks) {
  const docs = chunks.map((c) => tokenize(c.title + ' ' + c.text));
  const df = new Map();
  for (const d of docs) {
    for (const t of new Set(d)) df.set(t, (df.get(t) || 0) + 1);
  }
  const lens = docs.map((d) => d.length);
  const avg = lens.reduce((a, b) => a + b, 0) / Math.max(1, lens.length);
  const tf = docs.map((d) => {
    const m = new Map();
    for (const t of d) m.set(t, (m.get(t) || 0) + 1);
    return m;
  });
  return { docs, tf, df, lens, avg, N: docs.length };
}

function search(lib, query, topK) {
  const idx = lib.index;
  if (!idx || !idx.N) return [];
  const k = Math.max(1, Math.min(30, Number(topK) || TOPK));
  const qt = tokenize(query);
  if (!qt.length) return [];
  const k1 = 1.5, b = 0.75;
  const scores = new Array(idx.N).fill(0);
  for (const t of qt) {
    const n = idx.df.get(t) || 0;
    if (!n) continue;
    const idf = Math.log(1 + (idx.N - n + 0.5) / (n + 0.5));
    for (let i = 0; i < idx.N; i++) {
      const f = idx.tf[i].get(t) || 0;
      if (!f) continue;
      const norm = f * (k1 + 1) / (f + k1 * (1 - b + b * idx.lens[i] / idx.avg));
      scores[i] += idf * norm;
    }
  }
  return scores.map((s, i) => ({ s, i })).filter((x) => x.s > 0)
    .sort((a, b) => b.s - a.s).slice(0, k)
    .map((x) => Object.assign({ score: +x.s.toFixed(2) }, lib.chunks[x.i]));
}

/* ---------- 索引序列化：Map → 对象（JSON 不保留 Map） ---------- */
function serializeIndex(idx) {
  return {
    docs: idx.docs, N: idx.N, avg: idx.avg, lens: idx.lens,
    df: Object.fromEntries(idx.df),
    tf: idx.tf.map(m => Object.fromEntries(m))
  };
}
function hydrateIndex(idx) {
  if (!idx) return null;
  if (idx.df instanceof Map) return idx;
  return {
    docs: idx.docs, N: idx.N, avg: idx.avg, lens: idx.lens,
    df: new Map(Object.entries(idx.df || {})),
    tf: (idx.tf || []).map(o => new Map(Object.entries(o)))
  };
}

/* ---------- 库文件 ---------- */
const safeId = (id) => /^[a-zA-Z0-9_-]{1,64}$/.test(String(id || '')) ? String(id) : null;
function fileOf(id) { return path.join(DIR, id + '.json'); }

function create(name, text) {
  const chapters = splitText(text);
  if (!chapters.length) throw new Error('文本为空');
  const chunks = makeChunks(chapters);
  const pages = buildPages(chapters, chunks);
  const id = 'n' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
  const lib = {
    id, name: String(name || '未命名').slice(0, 80),
    chars: String(text).length, createdAt: Date.now(),
    toc: chapters.map((c) => ({ title: c.title, chars: c.chars })),
    chapters: pages.map((p) => ({ title: p.title, chars: p.chars })),
    chunks, pagesVersion: 2
  };
  lib.index = serializeIndex(buildIndex(chunks));
  fs.writeFileSync(fileOf(id), JSON.stringify(lib), 'utf8');
  return { id, name: lib.name, chars: lib.chars,
           chapters: lib.chapters, chunks: chunks.length };
}

function load(id) {
  const sid = safeId(id);
  if (!sid) return null;
  try {
    const lib = JSON.parse(fs.readFileSync(fileOf(sid), 'utf8'));
    // 老库修复：之前整本书没分章时只有 1 章，翻开就是 200 万字 → 直接爆上下文。
    // 这里按切片重建阅读页，只做一次（写回 pagesVersion）。
    // 注意：写回时必须用「还没 hydrate 的」原对象，否则 Map 会被序列化成 {}
    if (lib.pagesVersion !== 2) {
      const toc = (lib.toc && lib.toc.length) ? lib.toc : (lib.chapters || []);
      lib.toc = toc.map((c) => ({ title: c.title, chars: c.chars }));
      const pages = buildPages(lib.toc, lib.chunks);
      lib.chapters = pages.map((p) => ({ title: p.title, chars: p.chars }));
      lib.pagesVersion = 2;
      try { fs.writeFileSync(fileOf(sid), JSON.stringify(lib), 'utf8'); } catch (e) {}
    }
    lib.index = hydrateIndex(lib.index) || buildIndex(lib.chunks);
    return lib;
  } catch (e) { return null; }
}

function list() {
  try {
    return fs.readdirSync(DIR).filter((f) => /^n[a-z0-9]+\.json$/i.test(f))
      .map((f) => {
        try {
          const j = JSON.parse(fs.readFileSync(path.join(DIR, f), 'utf8'));
          return { id: j.id, name: j.name, chars: j.chars,
                   chapters: (j.chapters || []).length, createdAt: j.createdAt };
        } catch (e) { return null; }
      }).filter(Boolean).sort((a, b) => (b.createdAt || 0) - (a.createdAt || 0));
  } catch (e) { return []; }
}

function page(id, ci) {
  const lib = load(id);
  if (!lib) return null;
  const pages = buildPages(lib.toc || lib.chapters || [], lib.chunks || []);
  if (!pages.length) return null;
  const i = Math.max(0, Math.min(pages.length - 1, Number(ci) || 0));
  const pg = pages[i];
  const text = joinChunks(lib.chunks.slice(pg.from, pg.to));
  return { i, total: pages.length, title: pg.title,
           text, chars: text.length, pages: pages.map((p) => p.title) };
}

function remove(id) {
  const sid = safeId(id);
  if (!sid) return false;
  try { fs.unlinkSync(fileOf(sid)); return true; } catch (e) { return false; }
}

module.exports = { create, load, list, page, remove, search, splitText };
