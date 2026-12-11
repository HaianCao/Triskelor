// chat_page.h - the chat page the server serves at / (server.cpp): one HTML file, no external
// resources; it talks to /v1/chat/completions with streaming. The conversation lives in the page.
#pragma once

inline const char* chat_page_html() {
  return R"HTML(<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen4 local chat</title>
<style>
:root{--bg:#f6f6f4;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--line:#e2e2dc;--acc:#2f6f5e;--code:#f0f0ec}
@media (prefers-color-scheme:dark){:root{--bg:#1b1c1d;--fg:#e8e8e4;--mut:#9a9a94;--card:#242526;--line:#35363a;--acc:#6cc4a8;--code:#2c2d30}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,"Segoe UI",sans-serif;display:flex;flex-direction:column;height:100vh}
header{display:flex;gap:10px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);flex-wrap:wrap}
header b{margin-right:auto}select,input,button,textarea{font:inherit;color:inherit;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 10px}
button{cursor:pointer}button.pri{background:var(--acc);color:#fff;border-color:var(--acc)}button:disabled{opacity:.5;cursor:default}
#log{flex:1;overflow-y:auto;padding:16px}.wrap{max-width:820px;margin:0 auto}
.msg{margin:0 0 14px;padding:10px 14px;border-radius:10px;background:var(--card);border:1px solid var(--line);white-space:pre-wrap;word-wrap:break-word}
.user{background:transparent;border-style:dashed}.role{font-size:12px;color:var(--mut);margin-bottom:4px}
details{margin-bottom:6px;color:var(--mut);font-size:14px}summary{cursor:pointer}
pre{background:var(--code);padding:10px;border-radius:8px;overflow-x:auto;white-space:pre}code{background:var(--code);padding:1px 4px;border-radius:4px;font:13px Consolas,monospace}pre code{padding:0;background:none}
.stat{font-size:12px;color:var(--mut);margin-top:6px}.err{color:#c0392b}
footer{border-top:1px solid var(--line);padding:10px 16px}footer .wrap{display:flex;gap:8px}textarea{flex:1;resize:none;height:64px}
</style></head><body>
<header><b>Qwen4 local chat</b>
<label>Suy ngh&#297; <select id="eff"><option value="off">t&#7855;t</option><option value="low">th&#7845;p</option><option value="high" selected>cao</option><option value="xhigh">r&#7845;t cao</option></select></label>
<label>Max token <input id="max" type="number" value="4096" min="16" style="width:90px"></label>
<input id="key" type="password" placeholder="API key (n&#7871;u c&#243;)" style="width:150px">
<button id="new">Chat m&#7899;i</button></header>
<div id="log"><div class="wrap" id="msgs"></div></div>
<footer><div class="wrap"><textarea id="in" placeholder="Nh&#7853;p tin nh&#7855;n (Enter g&#7917;i, Shift+Enter xu&#7889;ng d&#242;ng)"></textarea>
<button id="send" class="pri">G&#7917;i</button><button id="stop" disabled>D&#7915;ng</button></div></footer>
<script>
const $=id=>document.getElementById(id);let hist=[],ctl=null;
$('key').value=localStorage.getItem('qkey')||'';$('key').onchange=()=>localStorage.setItem('qkey',$('key').value);
function esc(s){return s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function md(s){const parts=s.split(/```/);return parts.map((p,i)=>{if(i%2){const nl=p.indexOf('\n');return '<pre><code>'+esc(nl>=0&&/^[\w+-]*$/.test(p.slice(0,nl))?p.slice(nl+1):p)+'</code></pre>'}
return esc(p).replace(/`([^`\n]+)`/g,'<code>$1</code>').replace(/\*\*([^*\n]+)\*\*/g,'<b>$1</b>')}).join('')}
function add(role){const d=document.createElement('div');d.className='msg '+role;d.innerHTML='<div class="role">'+(role=='user'?'B\u1ea1n':'Qwen4')+'</div>';
const th=document.createElement('details'),sm=document.createElement('summary'),tb=document.createElement('div');sm.textContent='Suy ngh\u0129';th.append(sm,tb);th.style.display='none';
const body=document.createElement('div'),st=document.createElement('div');st.className='stat';d.append(th,body,st);$('msgs').append(d);return{th,tb,body,st,sm}}
function scroll(){const l=$('log');if(l.scrollHeight-l.scrollTop-l.clientHeight<120)l.scrollTop=l.scrollHeight}
async function send(){const text=$('in').value.trim();if(!text||ctl)return;$('in').value='';
const u=add('user');u.body.innerHTML=md(text);hist.push({role:'user',content:text});
const a=add('assistant');let reas='',cont='',t0=performance.now(),tf=0,n=0,usage=null;
ctl=new AbortController();$('send').disabled=true;$('stop').disabled=false;$('log').scrollTop=1e9;
const h={'Content-Type':'application/json'};if($('key').value)h['Authorization']='Bearer '+$('key').value;
try{const r=await fetch('/v1/chat/completions',{method:'POST',headers:h,signal:ctl.signal,body:JSON.stringify({model:'local',messages:hist,stream:true,cache_prompt:true,
stream_options:{include_usage:true},reasoning_effort:$('eff').value,max_tokens:+$('max').value})});
if(!r.ok){const e=await r.text();throw new Error(r.status+' '+e)}
const rd=r.body.getReader(),dec=new TextDecoder();let buf='';
for(;;){const{value,done}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});let i;
while((i=buf.indexOf('\n'))>=0){const line=buf.slice(0,i).trim();buf=buf.slice(i+1);if(!line.startsWith('data:'))continue;const p=line.slice(5).trim();if(p=='[DONE]')continue;
const j=JSON.parse(p);if(j.usage)usage=j.usage;const dl=j.choices&&j.choices[0]&&j.choices[0].delta;if(!dl)continue;
if(dl.reasoning_content){if(!tf)tf=performance.now();n++;reas+=dl.reasoning_content;a.th.style.display='';a.tb.textContent=reas}
if(dl.content){if(!tf)tf=performance.now();n++;cont+=dl.content;a.body.innerHTML=md(cont)}scroll()}}
hist.push({role:'assistant',content:cont,reasoning_content:reas||undefined});
const t1=performance.now(),toks=usage?usage.completion_tokens:n;
a.st.textContent='ch\u1edd token \u0111\u1ea7u '+((tf-t0)/1e3).toFixed(2)+' s \u00b7 '+toks+' token \u00b7 '+(toks/Math.max(1e-3,(t1-tf)/1e3)).toFixed(1)+' tok/s'+(usage?' \u00b7 prompt '+usage.prompt_tokens+' token':'');
if(reas)a.sm.textContent='Suy ngh\u0129 ('+((tf?t1-tf:0)/1e3).toFixed(1)+' s)'}
catch(e){if(e.name=='AbortError'){hist.push({role:'assistant',content:cont,reasoning_content:reas||undefined});a.st.textContent='\u0111\u00e3 d\u1eebng'}else{a.st.innerHTML='<span class="err">'+esc(String(e.message))+'</span>';hist.pop()}}
ctl=null;$('send').disabled=false;$('stop').disabled=true;$('in').focus()}
$('send').onclick=send;$('stop').onclick=()=>ctl&&ctl.abort();$('new').onclick=()=>{if(ctl)ctl.abort();hist=[];$('msgs').innerHTML=''};
$('in').onkeydown=e=>{if(e.key=='Enter'&&!e.shiftKey){e.preventDefault();send()}};$('in').focus();
</script></body></html>)HTML";
}
