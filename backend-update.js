/**
 * 后端更新模块：国内镜像加速 + 分块并行下载 llama.cpp / SenseNova 后端
 * 零第三方依赖，只用 Node 内置 https/fs。
 * 挂载到 server.js：BU.handle(req,res,p,u,json,readBody) 返回 true 表示已处理。
 */
'use strict';
const https = require('https');
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

const ROOT = __dirname;
const ENGINES = [
  path.join(process.env.LOCALAPPDATA || path.join(process.env.USERPROFILE || '', 'AppData', 'Local'), 'LocModelData', 'engines'),
  path.join(process.env.USERPROFILE || process.env.HOME || '', '.lmstudio', 'extensions', 'backends')
];
const CACHE_FILE = path.join(ROOT, 'logs', 'backend-releases-cache.json');
const TMP_DIR = path.join(ROOT, 'logs', '_dl');

// 国内可用镜像：把原始 github URL 前缀替换。按历史测速排序，会自动探测选最快的。
const MIRRORS = [
  { name: 'v6.gh-proxy.org', wrap: u => 'https://v6.gh-proxy.org/' + u },
  { name: 'gh-proxy.com',    wrap: u => 'https://gh-proxy.com/' + u },
  { name: 'ghproxy.net',     wrap: u => 'https://ghproxy.net/' + u },
  { name: '直连 GitHub',      wrap: u => u }
];
const GH_API = 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=12';

function log(msg) { try { fs.appendFileSync(path.join(ROOT,'logs','2026-12-08.log'), `[${new Date().toTimeString().slice(0,8)}] [backend-update] ${msg}\n`); } catch(e){} }

function getJSON(url, timeout=12000){
  return new Promise((resolve,reject)=>{
    const req=https.get(url,{headers:{'User-Agent':'llm-studio-backend-updater','Accept':'application/vnd.github+json'}},res=>{
      if(res.statusCode>=300 && res.statusCode<400 && res.headers.location){
        res.resume(); return getJSON(res.headers.location,timeout).then(resolve,reject);
      }
      if(res.statusCode!==200){ res.resume(); return reject(new Error('HTTP '+res.statusCode)); }
      let b=''; res.setEncoding('utf8');
      res.on('data',c=>{ b+=c; if(b.length>5e6) req.destroy(); });
      res.on('end',()=>{ try{ resolve(JSON.parse(b)); }catch(e){ reject(e); } });
    });
    req.setTimeout(timeout,()=>req.destroy(new Error('超时')));
    req.on('error',reject);
  });
}

// 探测镜像：并发 HEAD 同一个小文件，取响应最快的作为下载源
async function pickMirror(dlUrl){
  const probe=dlUrl.replace(/\/releases\/download\/.+$/, '/releases/download/b13002/llama-b13002-bin-win-cpu-x64.zip');
  const results=await Promise.all(MIRRORS.map(m=>new Promise(res=>{
    const t=Date.now();
    let req;
    try{ req=https.request(m.wrap(probe),{method:'HEAD',headers:{'User-Agent':'Mozilla/5.0'}},r=>{
      r.resume(); res({m, ms:Date.now()-t, ok:r.statusCode===200});
    }); }catch(e){ return res({m,ms:99999,ok:false}); }
    req.setTimeout(6000,()=>req.destroy());
    req.on('error',()=>res({m,ms:99999,ok:false}));
    req.end();
  })));
  const ok=results.filter(r=>r.ok).sort((a,b)=>a.ms-b.ms);
  log('镜像测速: '+results.map(r=>r.m.name+'='+r.ms+'ms'+(r.ok?'':'✗')).join(', '));
  return ok.length?ok[0].m:MIRRORS[MIRRORS.length-1];
}

// 分块并行下载：把文件切成 N 段用 Range 请求并发拉取，写完合并。
// 关键：镜像偶尔会中途挂起（连接不断但不再吐数据），必须"按预期字节数校验 + 空闲超时 + 重试"，
// 否则该块的 Promise 永远不 resolve，进度卡死在 9x%。
function downloadChunk(url, start, end, outFile, onProgress){
  const need=end-start+1;
  return new Promise((resolve,reject)=>{
    let attempt=0, settled=false;
    const fail=err=>{ if(!settled){ settled=true; reject(err); } };
    const ok=n=>{ if(!settled){ settled=true; resolve(n); } };
    const run=()=>{
      if(settled) return;
      attempt++;
      let got=0, idle, chunks=[];
      const resetIdle=()=>{ clearTimeout(idle); idle=setTimeout(()=>{
        log(`分块 ${start}-${end} 空闲超时，重试 ${attempt}`); run();
      },20000); };
      const doReq=(u,redirects)=>{
        if(redirects>5) return fail(new Error('重定向过多'));
        const req=https.get(u,{headers:{'User-Agent':'Mozilla/5.0','Range':`bytes=${start}-${end}`,'Connection':'close'}},res=>{
          if(res.statusCode>=300 && res.statusCode<400 && res.headers.location){
            res.resume(); return doReq(res.headers.location,redirects+1);
          }
          if(res.statusCode!==206 && res.statusCode!==200){
            res.resume(); return fail(new Error('HTTP '+res.statusCode));
          }
          resetIdle();
          // 只收集内存，不 pipe；结束时一次性写盘并校验字节数，避免流竞态
          res.on('data',c=>{ chunks.push(c); got+=c.length; resetIdle(); });
          res.on('end',()=>{
            clearTimeout(idle);
            if(got!==need){
              log(`分块 ${start}-${end} 字节不足 ${got}/${need}，重试 ${attempt}`);
              if(attempt<=4) run(); else fail(new Error(`分块字节数不符 ${got}/${need}`));
              return;
            }
            fs.writeFile(outFile,Buffer.concat(chunks),e=>{
              if(e) return fail(e);
              onProgress(got);   // 只在块完整下载成功后上报一次，避免重试重复计数
              ok(got);
            });
          });
          res.on('error',e=>{ clearTimeout(idle); if(attempt<=4) run(); else fail(e); });
        });
        req.setTimeout(60000,()=>req.destroy());
        req.on('error',e=>{ clearTimeout(idle); if(attempt<=4) run(); else fail(e); });
      };
      doReq(url,0);
    };
    run();
  });
}

async function downloadParallel(url, dest, total, onProgress, chunks=6){
  const size=Math.ceil(total/chunks);
  const parts=[];
  for(let i=0;i<chunks;i++){
    const s=i*size, e=Math.min(total-1,(i+1)*size-1);
    if(s>e) break;
    parts.push({s,e,file:`${dest}.part${i}`});
  }
  let done=0;
  await Promise.all(parts.map(async(p,idx)=>{
    await downloadChunk(url,p.s,p.e,p.file,n=>{ done+=n; onProgress(done); });
  }));
  // 按顺序合并
  const ws=fs.createWriteStream(dest);
  for(const p of parts){
    await new Promise((resolve,reject)=>{
      const rs=fs.createReadStream(p.file);
      rs.on('end',resolve); rs.on('error',reject);
      rs.pipe(ws,{end:false});
    });
  }
  await new Promise(r=>ws.end(r));
  parts.forEach(p=>{ try{ fs.unlinkSync(p.file); }catch(e){} });
}

let jobs={};
function job(id){ return jobs[id]||null; }

const BU = {
  // 返回 true 表示请求已处理
  async handle(req,res,p,u,json,readBody){
    if(p==='/api/backend/releases' && req.method==='GET'){
      try{
        let data=null;
        try{ data=JSON.parse(fs.readFileSync(CACHE_FILE,'utf8')); }catch(e){}
        if(!data || Date.now()-data.at>3600e3){
          const rel=await getJSON(GH_API);
          const list=rel.filter(r=>/^b\d+$/.test(r.tag_name)).slice(0,8).map(r=>({
            tag:r.tag_name,
            assets:r.assets.filter(a=>/^llama-b\d+-bin-win-(cuda-12\.4|cuda-13\.5|vulkan|cpu)-x64\.zip$/.test(a.name)).map(a=>({name:a.name,size:a.size}))
          })).filter(x=>x.assets.length);
          data={at:Date.now(),list};
          try{ fs.writeFileSync(CACHE_FILE,JSON.stringify(data)); }catch(e){}
        }
        return json(res,200,{ok:true,releases:data.list,cached:data.at});
      }catch(e){ return json(res,200,{ok:false,error:'查询版本失败：'+e.message}); }
    }
    if(p==='/api/backend/download' && req.method==='POST'){
      const body=JSON.parse((await readBody(req))||'{}');
      const tag=String(body.tag||'').trim();
      const name=String(body.asset||'').trim();
      // 严格白名单，防止任意 URL 下载
      if(!/^b\d{4,6}$/.test(tag) || !/^llama-b\d+-bin-win-(cuda-12\.4|cuda-13\.5|vulkan|cpu)-x64\.zip$/.test(name))
        return json(res,400,{ok:false,error:'非法版本或文件名'});
      const url=`https://github.com/ggml-org/llama.cpp/releases/download/${tag}/${name}`;
      const id='d'+Date.now();
      jobs[id]={id,state:'probing',pct:0,msg:'正在测速选择最快镜像…',url,name,tag,dir:null};
      (async()=>{
        const j=job(id);
        try{
          if(!fs.existsSync(TMP_DIR)) fs.mkdirSync(TMP_DIR,{recursive:true});
          const mirror=await pickMirror(url);
          j.mirror=mirror.name; j.state='downloading'; j.msg='开始下载（'+mirror.name+'，6 线程）';
          const dlUrl=mirror.wrap(url);
          // 先拿文件大小
          const total=await new Promise((resolve,reject)=>{
            https.get(dlUrl,{headers:{'User-Agent':'Mozilla/5.0'}},r=>{
              if(r.statusCode>=300&&r.statusCode<400&&r.headers.location){ r.resume(); return resolve(null); }
              r.resume(); resolve(Number(r.headers['content-length'])||0);
            }).on('error',reject);
          });
          if(!total) throw new Error('拿不到文件大小，请重试');
          j.total=total;
          const dest=path.join(TMP_DIR,name);
          await downloadParallel(dlUrl,dest,total,(done)=>{ j.pct=Math.min(99,Math.round(done/total*100)); });
          j.state='extracting'; j.pct=100; j.msg='正在解压…';
          const dirName=`llama-${tag}-${name.replace(/^llama-b\d+-bin-win-/,'').replace(/-x64\.zip$/,'').replace(/\./g,'_')}`;
          const target=path.join(ENGINES[0],dirName);
          if(!fs.existsSync(target)) fs.mkdirSync(target,{recursive:true});
          // 用 PowerShell Expand-Archive 解压（零依赖）
          const { execFile }=require('child_process');
          const { promisify }=require('util');
          await promisify(execFile)('powershell',['-NoProfile','-Command',
            `Expand-Archive -LiteralPath '${dest}' -DestinationPath '${target}' -Force`],{timeout:180000});
          try{ fs.unlinkSync(dest); }catch(e){}
          j.state='done'; j.dir=target; j.msg='完成，已加入后端目录';
          log('下载完成: '+tag+' '+name+' → '+target);
        }catch(e){
          j.state='error'; j.msg=e.message; log('下载失败: '+e.message);
        }
      })();
      return json(res,200,{ok:true,id});
    }
    if(p==='/api/backend/progress' && req.method==='GET'){
      const j=job(u.searchParams.get('id')||'');
      if(!j) return json(res,404,{ok:false,error:'任务不存在'});
      return json(res,200,{ok:true,state:j.state,pct:j.pct,msg:j.msg,mirror:j.mirror,total:j.total,dir:j.dir});
    }
    return false;
  }
};
module.exports=BU;
