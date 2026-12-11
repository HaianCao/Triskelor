// chat_page.h - the chat page the server serves at / (server.cpp): one self-contained HTML file,
// no external resources; talks to /v1/chat/completions with streaming, images/video and thinking.
#pragma once

#include <string>

inline const char* chat_page_html() {
  static const std::string html = std::string(R"HTML(<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Triskelor</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<style>
:root{--bg:#ffffff;--bg2:#f7f7f8;--fg:#0f172a;--mut:#64748b;--card:#ffffff;--user:#f1f5f9;--line:#e2e8f0;--acc:#2563eb;--acc2:#7c3aed;--code:#f8fafc;--codeh:#eef2f6;--err:#dc2626;--sh:0 2px 12px rgba(15,23,42,.06)}
@media (prefers-color-scheme:dark){:root{--bg:#131314;--bg2:#1e1f20;--fg:#e3e3e3;--mut:#9aa0a6;--card:#1e1f20;--user:#282a2c;--line:#333538;--acc:#60a5fa;--acc2:#a78bfa;--code:#18191b;--codeh:#25272a;--err:#f87171;--sh:0 2px 16px rgba(0,0,0,.35)}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif;display:flex;flex-direction:column;height:100vh;overflow:hidden}
header{display:flex;align-items:center;justify-content:space-between;padding:10px 20px;border-bottom:1px solid var(--line);flex-shrink:0}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;font-size:15px}
.tag{font:500 12px system-ui,sans-serif;color:var(--mut);background:var(--bg2);border:1px solid var(--line);padding:2px 8px;border-radius:999px}
.btn-ghost{display:inline-flex;align-items:center;gap:6px;background:transparent;color:var(--fg);border:1px solid var(--line);border-radius:999px;padding:6px 12px;font:500 13px inherit;cursor:pointer}
.btn-ghost:hover{background:var(--bg2)}
#log{flex:1;overflow-y:auto;padding:24px 16px 12px}
.wrap{max-width:780px;margin:0 auto;width:100%}
#empty{display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;min-height:54vh;gap:14px}
#empty h1{margin:0;font-size:26px;font-weight:600;letter-spacing:-.02em}
#empty p{margin:0;color:var(--mut);font-size:14px}
.chips{display:flex;flex-wrap:wrap;gap:8px;justify-content:center;margin-top:8px}
.chip{background:var(--bg2);color:var(--fg);border:1px solid var(--line);border-radius:999px;padding:7px 14px;font:13px inherit;cursor:pointer}
.chip:hover{border-color:var(--acc)}
.turn{margin:0 0 22px;display:flex;flex-direction:column}
.turn.user{align-items:flex-end}
.turn.user .bubble{background:var(--user);padding:10px 16px;border-radius:18px;max-width:85%;white-space:pre-wrap;word-wrap:break-word}
.turn.assistant .bubble{width:100%}
.thumbs{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:8px}
.thumbs img,.thumbs video{max-height:140px;max-width:220px;border-radius:10px;border:1px solid var(--line);object-fit:cover}
/* Thinking 1-line ticker + expandable body */
.think{margin:0 0 10px;border-radius:12px;background:var(--bg2);border:1px solid var(--line);overflow:hidden}
.think-bar{display:flex;align-items:center;gap:8px;width:100%;padding:8px 12px;background:none;border:0;color:var(--mut);font:500 13px inherit;cursor:pointer;text-align:left}
.think-bar:hover{color:var(--fg)}
.dot{width:8px;height:8px;border-radius:50%;background:linear-gradient(135deg,var(--acc),var(--acc2));flex-shrink:0}
.think.live .dot{animation:pulse 1.2s ease-in-out infinite}
@keyframes pulse{0%,100%{opacity:.35;transform:scale(.85)}50%{opacity:1;transform:scale(1.15)}}
.think-lbl{flex-shrink:0;font-weight:600}
.think.live .think-lbl{background:linear-gradient(90deg,var(--mut) 0%,var(--fg) 50%,var(--mut) 100%);background-size:200% 100%;-webkit-background-clip:text;background-clip:text;color:transparent;animation:shim 1.8s linear infinite}
@keyframes shim{0%{background-position:200% 0}100%{background-position:-200% 0}}
.think.prep .think-bar{cursor:default}.think.prep .chev,.think.prep .ticker{display:none}
.elap{font:500 12px Consolas,"Cascadia Mono",monospace;color:var(--mut);margin-left:auto;flex-shrink:0}
.ticker{flex:1;min-width:0;overflow:hidden;white-space:nowrap;display:flex;justify-content:flex-end;font:400 13px inherit;color:var(--mut);-webkit-mask-image:linear-gradient(to right,transparent 0%,#000 22%,#000 100%);mask-image:linear-gradient(to right,transparent 0%,#000 22%,#000 100%)}
.ticker span{display:inline-block;padding-left:24px}
.chev{flex-shrink:0;font-size:11px;transition:transform .15s}
.think.open .chev{transform:rotate(90deg)}
.think.open .ticker,.think.done .ticker{display:none}
.think-body{display:none;padding:0 14px 12px;margin-top:2px;color:var(--mut);font-size:13.5px;line-height:1.55;white-space:pre-wrap;word-wrap:break-word;border-top:1px solid var(--line);padding-top:10px;max-height:360px;overflow-y:auto}
.think.open .think-body{display:block}
/* Markdown */
.md p{margin:0 0 10px}.md p:last-child{margin-bottom:0}
.md h1,.md h2,.md h3,.md h4{margin:14px 0 6px;line-height:1.3}.md h1{font-size:20px}.md h2{font-size:17px}.md h3{font-size:15px}.md h4{font-size:14px}
.md hr{border:0;border-top:1px solid var(--line);margin:14px 0}
.md ul,.md ol{margin:6px 0 10px;padding-left:22px}.md li{margin:2px 0}
.md blockquote{margin:8px 0;padding:4px 12px;border-left:3px solid var(--line);color:var(--mut)}
.md table{border-collapse:collapse;margin:10px 0;font-size:13.5px;width:100%}.md th,.md td{border:1px solid var(--line);padding:6px 10px;text-align:left}.md th{background:var(--bg2)}
.md code{background:var(--bg2);padding:1px 5px;border-radius:5px;font:13px Consolas,"Cascadia Mono",monospace}
.cb{margin:10px 0;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:var(--code)}
.cb-h{display:flex;justify-content:space-between;align-items:center;padding:5px 10px;background:var(--codeh);font:12px Consolas,monospace;color:var(--mut)}
.cb-h button{background:none;border:0;color:var(--mut);font:12px system-ui,sans-serif;cursor:pointer;padding:2px 6px;border-radius:5px}
.cb-h button:hover{color:var(--fg);background:var(--line)}
.cb pre{margin:0;padding:12px;overflow-x:auto;font:13px/1.5 Consolas,"Cascadia Mono",monospace}
.cb pre code{background:none;padding:0}
.katex-display{overflow-x:auto;overflow-y:hidden;padding:4px 0;margin:10px 0}
.stat{font-size:12px;color:var(--mut);margin-top:8px}.err{color:var(--err)}
/* Composer */
footer{padding:8px 16px 16px;flex-shrink:0}
.comp{background:var(--card);border:1px solid var(--line);border-radius:22px;padding:10px 12px 8px;box-shadow:var(--sh);transition:border-color .15s}
.comp:focus-within,.comp.drag{border-color:var(--acc)}
#att{display:none;flex-wrap:wrap;gap:8px;margin-bottom:8px}
.ap{position:relative;display:inline-flex}
.ap img,.ap video{height:56px;width:56px;object-fit:cover;border-radius:10px;border:1px solid var(--line)}
.ap button{position:absolute;top:-6px;right:-6px;width:20px;height:20px;border-radius:50%;border:0;background:#0f172a;color:#fff;font-size:12px;line-height:1;cursor:pointer}
textarea{width:100%;border:0;outline:0;background:transparent;color:var(--fg);font:15px/1.5 inherit;resize:none;max-height:200px;min-height:26px;padding:2px 4px}
.bar{display:flex;align-items:center;justify-content:space-between;margin-top:6px;gap:8px}
.bar-l{display:flex;align-items:center;gap:6px}
.icon-btn{width:34px;height:34px;border-radius:50%;border:1px solid var(--line);background:transparent;color:var(--fg);display:inline-flex;align-items:center;justify-content:center;cursor:pointer;font-size:18px}
.icon-btn:hover{background:var(--bg2)}
.pill{appearance:none;background:var(--bg2);color:var(--fg);border:1px solid var(--line);border-radius:999px;padding:6px 28px 6px 12px;font:500 13px inherit;cursor:pointer;background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%2364748b' stroke-width='2.5'%3E%3Cpath d='M6 9l6 6 6-6'/%3E%3C/svg%3E");background-repeat:no-repeat;background-position:right 10px center}
.pill:hover{border-color:var(--acc)}
#go{width:36px;height:36px;border-radius:50%;border:0;background:var(--fg);color:var(--bg);display:inline-flex;align-items:center;justify-content:center;cursor:pointer;font-size:16px;font-weight:700}
#go:disabled{opacity:.3;cursor:default}
#go.stop{background:var(--err);color:#fff}
</style></head><body>)HTML") + R"HTML(
<header>
  <div class="brand">
    <svg width="24" height="24" viewBox="0 0 240 240"><defs><linearGradient id="c1" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#22d3ee"/><stop offset="1" stop-color="#2563eb"/></linearGradient><linearGradient id="c2" x1="1" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#818cf8"/><stop offset="1" stop-color="#7c3aed"/></linearGradient><linearGradient id="c3" x1="0" y1="1" x2="1" y2="0"><stop offset="0" stop-color="#c026d3"/><stop offset="1" stop-color="#f472b6"/></linearGradient></defs><g fill="none" stroke-width="24" stroke-linecap="round"><path d="M120 120C120 82 142 48 180 46 206 45 220 66 214 86" stroke="url(#c1)"/><path d="M120 120C120 82 142 48 180 46 206 45 220 66 214 86" stroke="url(#c2)" transform="rotate(120 120 120)"/><path d="M120 120C120 82 142 48 180 46 206 45 220 66 214 86" stroke="url(#c3)" transform="rotate(240 120 120)"/></g><circle cx="120" cy="120" r="18" fill="#fff" stroke="#4f46e5" stroke-width="8"/></svg>
    <span>Triskelor</span><span class="tag">Qwen4-35B-A3B</span>
  </div>
  <button id="new" class="btn-ghost">+ New chat</button>
</header>
<div id="log"><div class="wrap">
  <div id="empty">
    <svg width="52" height="52" viewBox="0 0 240 240"><g fill="none" stroke-width="22" stroke-linecap="round"><path d="M120 120C120 82 142 48 180 46 206 45 220 66 214 86" stroke="url(#c1)"/><path d="M120 120C120 82 142 48 180 46 206 45 220 66 214 86" stroke="url(#c2)" transform="rotate(120 120 120)"/><path d="M120 120C120 82 142 48 180 46 206 45 220 66 214 86" stroke="url(#c3)" transform="rotate(240 120 120)"/></g><circle cx="120" cy="120" r="18" fill="#fff" stroke="#4f46e5" stroke-width="8"/></svg>
    <h1>How can I help today?</h1>
    <p>Running locally on CPU, Radeon iGPU &amp; XDNA2 NPU · Text, images &amp; video</p>
    <div class="chips">
      <button class="chip">Explain Gated DeltaNet briefly</button>
      <button class="chip">Write a PowerShell script to find large files</button>
      <button class="chip">Compare AVX-512 vs NPU for MoE</button>
    </div>
  </div>
  <div id="msgs"></div>
</div></div>
<footer><div class="wrap">
  <div class="comp" id="comp">
    <div id="att"></div>
    <textarea id="in" rows="1" placeholder="Ask anything, or paste an image..."></textarea>
    <div class="bar">
      <div class="bar-l">
        <input id="file" type="file" accept="image/*,video/*" multiple hidden>
        <button id="addf" class="icon-btn" title="Attach image or video">+</button>
        <select id="eff" class="pill" title="Thinking effort">
          <option value="off">Thinking: Off</option>
          <option value="low">Thinking: Low</option>
          <option value="high" selected>Thinking: High</option>
          <option value="xhigh">Thinking: XHigh</option>
        </select>
      </div>
      <button id="go" title="Send" disabled>&#8593;</button>
    </div>
  </div>
</div></footer>
<script>
const $=id=>document.getElementById(id);
let hist=[],atts=[],ctl=null,apiKey=localStorage.getItem('triskelor_key')||'';
function esc(s){return s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function tex(e,disp){
  if(window.katex){try{return katex.renderToString(e.trim(),{displayMode:disp,throwOnError:false,strict:false})}catch(_){}}
  return disp?'<div class="cb"><pre><code>'+esc(e.trim())+'</code></pre></div>':'<code>'+esc(e.trim())+'</code>';
}
function inl(s){
  const tok=[];
  const put=h=>{tok.push(h);return '\x01T'+(tok.length-1)+'\x01'};
  s=s.replace(/`([^`\n]+)`/g,(_,c)=>put('<code>'+esc(c)+'</code>'));
  s=s.replace(/\\\((.+?)\\\)/g,(_,m)=>put(tex(m,false)));
  s=s.replace(/(^|[^\\$])\$(?!\s)([^$\n]+?)(?<!\s)\$(?!\$)/g,(_,pre,m)=>pre+put(tex(m,false)));
  s=esc(s).replace(/\*\*([^*\n]+)\*\*/g,'<b>$1</b>').replace(/\*([^*\n]+)\*/g,'<i>$1</i>');
  return s.replace(/\x01T(\d+)\x01/g,(_,i)=>tok[+i]);
}
function splitRow(r){
  r=r.trim().replace(/^\||\|$/g,'');
  const out=[];let cur='',inC=0,inD=0,inP=0;
  for(let i=0;i<r.length;i++){
    const c=r[i];
    if(c=='\\'&&i+1<r.length){const n=r[i+1];if(!inC&&n=='(')inP=1;else if(!inC&&n==')')inP=0;cur+=c+n;i++;continue}
    if(c=='`')inC^=1;
    else if(!inC&&c=='$')inD^=1;
    else if(!inC&&!inD&&!inP&&c=='|'){out.push(cur.trim());cur='';continue}
    cur+=c;
  }
  out.push(cur.trim());return out;
}
function md(s){
  const parts=s.split(/```/);let out='';
  for(let i=0;i<parts.length;i++){
    if(i%2){
      const nl=parts[i].indexOf('\n');
      const lang=(nl>=0&&/^[\w+#.-]{0,20}$/.test(parts[i].slice(0,nl).trim()))?parts[i].slice(0,nl).trim():'';
      const code=lang||(nl>=0&&parts[i].slice(0,nl).trim()==='')?parts[i].slice(nl+1):parts[i];
      out+='<div class="cb"><div class="cb-h"><span>'+(esc(lang)||'code')+'</span><button onclick="cp(this)">Copy</button></div><pre><code>'+esc(code)+'</code></pre></div>';
    }else{
      const blk=[];
      const seg=parts[i].replace(/\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]/g,(_,a,b)=>{blk.push(tex(a??b,true));return '\n\x01B'+(blk.length-1)+'\x01\n'});
      const lines=seg.split('\n');let inUl=0,inOl=0,tbl=[];
      const flushList=()=>{if(inUl){out+='</ul>';inUl=0}if(inOl){out+='</ol>';inOl=0}};
      const flushTbl=()=>{
        if(!tbl.length)return;
        const cols=splitRow(tbl[0]).length;
        out+='<table>';
        tbl.forEach((r,idx)=>{
          if(idx==1&&/^[\s|:-]+$/.test(r))return;
          const cells=splitRow(r);
          while(cells.length<cols)cells.push('');
          const t=idx==0?'th':'td';
          out+='<tr>'+cells.map(c=>'<'+t+'>'+inl(c)+'</'+t+'>').join('')+'</tr>';
        });
        out+='</table>';tbl=[];
      };
      for(const ln of lines){
        const bm=ln.trim().match(/^\x01B(\d+)\x01$/);
        if(bm){flushList();flushTbl();out+=blk[+bm[1]];continue}
        if(/^\s*\|.+\|\s*$/.test(ln)){flushList();tbl.push(ln);continue}
        flushTbl();
        if(/^\s*([-*_])(?:\s*\1){2,}\s*$/.test(ln)){flushList();out+='<hr>';continue}
        const hm=ln.match(/^(#{1,4})\s+(.*)$/);if(hm){flushList();out+='<h'+hm[1].length+'>'+inl(hm[2])+'</h'+hm[1].length+'>';continue}
        const ul=ln.match(/^\s*[-*]\s+(.*)$/);if(ul){if(inOl){out+='</ol>';inOl=0}if(!inUl){out+='<ul>';inUl=1}out+='<li>'+inl(ul[1])+'</li>';continue}
        const ol=ln.match(/^\s*\d+\.\s+(.*)$/);if(ol){if(inUl){out+='</ul>';inUl=0}if(!inOl){out+='<ol>';inOl=1}out+='<li>'+inl(ol[1])+'</li>';continue}
        flushList();
        const bq=ln.match(/^>\s?(.*)$/);if(bq){out+='<blockquote>'+inl(bq[1])+'</blockquote>';continue}
        if(ln.trim())out+='<p>'+inl(ln)+'</p>';
      }
      flushList();flushTbl();
    }
  }
  return out;
}
window.cp=btn=>{const c=btn.closest('.cb').querySelector('code').textContent;navigator.clipboard.writeText(c);btn.textContent='Copied';setTimeout(()=>btn.textContent='Copy',1200)};
function resize(){const el=$('in');el.style.height='auto';el.style.height=Math.min(el.scrollHeight,200)+'px';updBtn()}
function updBtn(){if(ctl)return;$('go').disabled=!$('in').value.trim()&&!atts.length}
function renderAtts(){
  const box=$('att');box.innerHTML='';box.style.display=atts.length?'flex':'none';
  atts.forEach((a,i)=>{const d=document.createElement('div');d.className='ap';
    d.innerHTML=(a.kind=='video'?'<video src="'+a.url+'" muted></video>':'<img src="'+a.url+'">')+'<button>&times;</button>';
    d.querySelector('button').onclick=()=>{atts.splice(i,1);renderAtts();updBtn()};box.append(d)});
}
function addFiles(files){
  for(const f of files){if(!f.type.startsWith('image/')&&!f.type.startsWith('video/'))continue;
    const r=new FileReader();r.onload=()=>{atts.push({kind:f.type.startsWith('video/')?'video':'image',url:r.result});renderAtts();updBtn()};r.readAsDataURL(f)}
}
function addTurn(role){
  $('empty').style.display='none';
  const d=document.createElement('div');d.className='turn '+role;
  const b=document.createElement('div');b.className='bubble';d.append(b);
  if(role=='assistant'){
    const th=document.createElement('div');th.className='think live prep';th.style.display='none';
    th.innerHTML='<button class="think-bar" type="button"><span class="dot"></span><span class="think-lbl">Thinking</span><span class="ticker"><span></span></span><span class="elap"></span><span class="chev">&#9656;</span></button><div class="think-body"></div>';
    th.querySelector('.think-bar').onclick=()=>{if(!th.classList.contains('prep'))th.classList.toggle('open')};
    const body=document.createElement('div');body.className='md';
    const st=document.createElement('div');st.className='stat';
    b.append(th,body,st);$('msgs').append(d);
    return{th,lbl:th.querySelector('.think-lbl'),tick:th.querySelector('.ticker span'),elap:th.querySelector('.elap'),tb:th.querySelector('.think-body'),body,st};
  }
  $('msgs').append(d);return{b};
}
function scroll(){const l=$('log');if(l.scrollHeight-l.scrollTop-l.clientHeight<140)l.scrollTop=l.scrollHeight}
async function send(){
  if(ctl){ctl.abort();return}
  const text=$('in').value.trim();if(!text&&!atts.length)return;
  const media=atts.slice();atts=[];renderAtts();$('in').value='';resize();
  const u=addTurn('user');
  if(media.length){const th=document.createElement('div');th.className='thumbs';media.forEach(m=>{th.innerHTML+=m.kind=='video'?'<video src="'+m.url+'" controls></video>':'<img src="'+m.url+'">'});u.b.append(th)}
  if(text){const sp=document.createElement('div');sp.textContent=text;u.b.append(sp)}
  const content=media.length?[...(text?[{type:'text',text}]:[]),...media.map(m=>m.kind=='video'?{type:'video_url',video_url:{url:m.url}}:{type:'image_url',image_url:{url:m.url}})]:text;
  hist.push({role:'user',content});
  const a=addTurn('assistant');let reas='',cont='',t0=performance.now(),tf=0,tThinkEnd=0,n=0,usage=null;
  const hasVid=media.some(m=>m.kind=='video'),hasImg=media.some(m=>m.kind=='image');
  a.th.style.display='';
  a.lbl.textContent=hasVid?'Uploading & decoding video…':hasImg?'Uploading & decoding image…':'Reading prompt…';
  const timer=setInterval(()=>{if(!tf)a.elap.textContent=((performance.now()-t0)/1e3).toFixed(1)+'s'},100);
  ctl=new AbortController();$('go').disabled=false;$('go').classList.add('stop');$('go').innerHTML='&#9632;';$('go').title='Stop';$('log').scrollTop=1e9;
  const goReq=async()=>{
    const h={'Content-Type':'application/json'};if(apiKey)h['Authorization']='Bearer '+apiKey;
    return fetch('/v1/chat/completions',{method:'POST',headers:h,signal:ctl.signal,body:JSON.stringify({model:'local',messages:hist,stream:true,cache_prompt:true,stream_options:{include_usage:true},reasoning_effort:$('eff').value})});
  };
  try{
    let r=await goReq();
    if(r.status==401){const k=prompt('Server requires an API key:');if(k){apiKey=k.trim();localStorage.setItem('triskelor_key',apiKey);r=await goReq()}}
    if(!r.ok){throw new Error(r.status+' '+await r.text())}
    const rd=r.body.getReader(),dec=new TextDecoder();let buf='';
    for(;;){const{value,done}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});let i;
      while((i=buf.indexOf('\n'))>=0){const line=buf.slice(0,i).trim();buf=buf.slice(i+1);
        if(line.startsWith(': status ')){
          if(!tf){
            const s=line.slice(9).trim();
            if(s=='encoding_video')a.lbl.textContent='Encoding video…';
            else if(s=='encoding_image')a.lbl.textContent='Encoding image…';
            else if(s.startsWith('prefill ')){
              const rest=s.slice(8),sl=rest.indexOf('/');
              if(sl>=0){const d=+rest.slice(0,sl),t=+rest.slice(sl+1);a.lbl.textContent=d>0?'Prefilling '+d.toLocaleString()+' / '+t.toLocaleString()+' tokens…':'Prefilling '+t.toLocaleString()+' tokens…'}
              else{a.lbl.textContent='Prefilling '+(+rest).toLocaleString()+' tokens…'}
            }
          }
          continue;
        }
        if(!line.startsWith('data:'))continue;const p=line.slice(5).trim();if(p=='[DONE]')continue;
        const j=JSON.parse(p);if(j.usage)usage=j.usage;const dl=j.choices&&j.choices[0]&&j.choices[0].delta;if(!dl)continue;
        if(dl.reasoning_content){
          if(!tf){tf=performance.now();clearInterval(timer);a.th.classList.remove('prep');a.elap.textContent='';a.lbl.textContent='Thinking'}
          n++;reas+=dl.reasoning_content;
          a.tick.textContent=reas.slice(-360).replace(/\s+/g,' ');
          a.tb.textContent=reas;
          if(a.th.classList.contains('open'))a.tb.scrollTop=a.tb.scrollHeight;
        }
        if(dl.content){
          if(!tf){tf=performance.now();clearInterval(timer);a.elap.textContent='';a.th.style.display='none'}
          if(reas&&!tThinkEnd){tThinkEnd=performance.now();a.th.classList.remove('live');a.th.classList.add('done');a.lbl.textContent='Thought for '+((tThinkEnd-tf)/1e3).toFixed(1)+'s'}
          n++;cont+=dl.content;a.body.innerHTML=md(cont);
        }
        scroll();
      }
    }
    clearInterval(timer);
    if(reas&&!tThinkEnd){a.th.classList.remove('live');a.th.classList.add('done');a.lbl.textContent='Thought for '+((performance.now()-tf)/1e3).toFixed(1)+'s'}
    else if(!reas){a.th.style.display='none'}
    hist.push({role:'assistant',content:cont,reasoning_content:reas||undefined});
    const t1=performance.now(),toks=usage?usage.completion_tokens:n;
    a.st.textContent='TTFT '+((tf-t0)/1e3).toFixed(2)+'s \u00b7 '+toks+' tok \u00b7 '+(toks/Math.max(1e-3,(t1-tf)/1e3)).toFixed(1)+' tok/s'+(usage?' \u00b7 '+usage.prompt_tokens+' prompt tok':'');
  }catch(e){
    clearInterval(timer);
    a.th.classList.remove('live');
    if(!reas)a.th.style.display='none';
    if(e.name=='AbortError'){hist.push({role:'assistant',content:cont,reasoning_content:reas||undefined});a.st.textContent='Stopped'}
    else{a.st.innerHTML='<span class="err">'+esc(String(e.message))+'</span>';hist.pop()}
  }
  ctl=null;$('go').classList.remove('stop');$('go').innerHTML='&#8593;';$('go').title='Send';updBtn();$('in').focus();
}
$('go').onclick=send;
$('new').onclick=()=>{if(ctl)ctl.abort();hist=[];atts=[];renderAtts();$('msgs').innerHTML='';$('empty').style.display='flex';$('in').focus()};
$('addf').onclick=()=>$('file').click();
$('file').onchange=e=>{addFiles(e.target.files);e.target.value=''};
$('in').oninput=resize;
$('in').onkeydown=e=>{if(e.key=='Enter'&&!e.shiftKey){e.preventDefault();send()}};
$('in').onpaste=e=>{const fs=[...(e.clipboardData?.files||[])];if(fs.length){addFiles(fs);e.preventDefault()}};
const cpEl=$('comp');
cpEl.ondragover=e=>{e.preventDefault();cpEl.classList.add('drag')};
cpEl.ondragleave=()=>cpEl.classList.remove('drag');
cpEl.ondrop=e=>{e.preventDefault();cpEl.classList.remove('drag');addFiles(e.dataTransfer.files)};
document.querySelectorAll('.chip').forEach(c=>c.onclick=()=>{$('in').value=c.textContent;resize();send()});
$('in').focus();
</script></body></html>)HTML";
  return html.c_str();
}
