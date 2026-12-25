/* A worker owns one pinned set of weights until the user unloads it. */
'use strict';
importScripts('./core.js');
const wasm = {url:'./engine.wasm', bytes:3571972, sha:'ef2e21c6f4632d81aebb198703d43e1236b82ca111f874543286c9e75dfd1f2a'};
const say = (type,extra={})=>postMessage({type,...extra});
let engine, lines=[], busy=false;
function stop(code) { const e=new Error(); e.reason=code; throw e; }

async function readFile(file,spec) {
  if(file.size!==spec.bytes) stop('size');
  return new Uint8Array(await file.arrayBuffer());
}
async function download(spec, isModel) {
  const options={credentials:'omit',referrerPolicy:'no-referrer'};
  if(isModel) options.cache='no-store';
  const response=await fetch(spec.url, options);
  if(!response.ok || response.status!==200 || !response.body) stop(isModel?'network':'engine');
  const bytes=new Uint8Array(spec.bytes), reader=response.body.getReader();
  let length=0, sent=0;
  try {
    for(;;) {
      const part=await reader.read();
      if(part.done) break;
      if(part.value.length>bytes.length-length) stop('size');
      bytes.set(part.value,length);
      length+=part.value.length;
      if(isModel && length-sent>=1000000) {
        sent=length;
        say('receiving',{length});
      }
    }
  } finally { await reader.cancel().catch(()=>{}); }
  return bytes;
}
async function verify(bytes,spec,fail) {
  if(bytes.length!==spec.bytes) stop(fail);
  const digest=new Uint8Array(await crypto.subtle.digest('SHA-256',bytes));
  const hex=Array.from(digest,b=>b.toString(16).padStart(2,'0')).join('');
  if(hex!==spec.sha) stop(fail);
}
async function load(data) {
  const spec=CachePair.models[data.index];
  if(!spec || engine || typeof spec.url!=='string') stop('config');
  if(!self.crypto?.subtle || !self.WebAssembly) stop('features');
  const file=data.file;
  if(file && (!(file instanceof Blob) || file.size!==spec.bytes)) stop('size');
  say('starting');
  const binary=await download(wasm,false);
  await verify(binary,wasm,'engine');
  importScripts('./engine.js');
  const app=await LoadChoices({wasmBinary:binary,print:l=>lines.push(l),printErr:()=>{}});
  say(file?'reading':'receiving',{length:0});
  let bytes;
  try {
    bytes=file?await readFile(file,spec):await download(spec,true);
  } catch(e) { stop(e.reason||(file?'file':'network')); }
  say('verifying');
  await verify(bytes,spec,'digest');
  say('loading');
  app.FS.mkdir('/weights');
  // Give MEMFS the exact buffer we hashed. Never reopen the source file.
  const path='/weights/smol.gguf';
  app.FS.writeFile(path,bytes,{canOwn:true});
  try { if(app._load_model()!==0) stop('load'); }
  finally { app.FS.unlink(path); }
  engine=app;
  say('ready',{index:data.index});
}

function score(data) {
  if(!engine) stop('config');
  const parts=CachePair.clean(data.parts), results=[];
  const path='/input.tsv';
  engine.FS.writeFile(path,CachePair.tsv(parts));
  try {
    for(let i=0;i<3;i++) {
      say('scoring',{index:i});
      lines=[];
      const code=engine._compare_pair(i);
      if(code===2) stop('length');
      if(code===3) stop('boundary');
      if(code!==0) stop('decode');
      results.push(CachePair.parse(lines,parts[3]));
    }
    say('scores',{results:CachePair.check(results,parts)});
  } finally { lines=[]; engine.FS.unlink(path); }
}

onmessage=async({data})=>{
  if(busy) return;
  busy=true;
  try {
    if(data.type==='load') await load(data);
    else if(data.type==='score') score(data);
    else stop('config');
  } catch(e) {
    say('failed',{reason:e.reason || (engine?'decode':'engine')});
  } finally { busy=false; }
};
