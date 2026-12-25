/* Interpret b13638 MCT1 traces in memory. An omitted lookup cannot be reconstructed. */
function makeReplay() {
  'use strict';
  const MiB=1048576, limit=16*MiB, maxRecords=500000;
  function check(ok,reason) {
    if(!ok) {
      const error=new Error(reason);
      error.publicMessage=reason;
      throw error;
    }
  }
  const int=(x,lo,hi)=>Number.isSafeInteger(x)&&x>=lo&&x<=hi;
  const sum=values=>values.reduce((n,x)=>n+x,0);
  const bytesError='The trace ends inside a lookup or a header. Stop llama.cpp cleanly before opening the file.';
  const groupError='Invalid or unsupported expert group. Use a little-endian MCT1 trace from llama.cpp b13638.';
  function parse(bytes, {inkling=false,headerOnly=false}={}) {
    check(bytes instanceof Uint8Array&&bytes.byteLength<=limit,'Choose a routing trace up to 16 MiB. Keep the model on disk.');
    const d=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
    let at=0;
    const take=n=>{
      check(at+n<=d.byteLength,bytesError);
      at+=n;
      return at-n;
    };
    const u32=()=>d.getUint32(take(4),true);
    const u64=()=>{
      const i=take(8);
      const n=d.getUint32(i,true)+d.getUint32(i+4,true)*4294967296;
      check(int(n,1,2**45),groupError);
      return n;
    };
    const f64=()=>d.getFloat64(take(8),true);
    check(d.byteLength>=16&&u32()===0x3154434d,'Open an MCT1 file created by LLAMA_MOE_CACHE_TRACE. A log and a GGUF have different formats.');
    const layers=u32(), top=u32(), count=u32();
    check(int(layers,1,4096)&&int(top,1,64)&&int(count,1,layers),groupError);
    check(!inkling||(layers===48&&top===8),'The Inkling 2 Mini map needs its 48-layer, eight-expert configuration.');
    const groups=[], devices=new Map(), owner=new Map();
    let states=0, splitSum;
    for(let i=0;i<count;i++) {
      const device=u32(), experts=u32(), size=u32();
      check(device<4096&&int(experts,top,8192)&&int(size,1,layers),groupError);
      if(inkling) check(experts===128,'Expected 128 experts per physical layer for Inkling 2 Mini.');
      states+=experts*size;
      check(states<=524288,'This trace needs more than 524,288 expert slots. Try a smaller model or fewer CPU layers.');
      const positions=Array.from({length:size},()=>u32());
      const split=f64(), weight=f64(), host=u64(), deviceHost=u64(), alignment=u64(), n=u32();
      check(Number.isFinite(weight)&&weight>0&&Number.isFinite(split)&&split>=0&&split<=weight&&
        (i===0||weight===splitSum)&&deviceHost>=host&&int(n,1,8)&&
        alignment<=MiB&&Number.isInteger(Math.log2(alignment)),groupError);
      splitSum=weight;
      const tensors=Array.from({length:n},()=>u64());
      const payload=sum(tensors);
      const expertBytes=host/(size*experts);
      check(Number.isSafeInteger(expertBytes)&&expertBytes>=payload&&expertBytes<=2**31,groupError);
      const scale=expertBytes-payload;
      // The header counts row scale bytes in host but omits their individual
      // alignment. Refuse to invent a layout. The IQ4_XS group was checked in GGUF.
      if(scale) {
        check(inkling&&scale===8&&positions.every(n=>n<20)&&
          tensors.length===2&&tensors[0]===2985984&&tensors[1]===1492992,
          'This layout includes extra scale data. For Inkling 2 Mini UD-IQ4_XS select its layer map and open the trace again. Other scale layouts are unsupported.');
        tensors.push(4,4);
      }
      const dev=devices.get(device)||{split,deviceHost,total:0};
      check(dev.split===split&&dev.deviceHost===deviceHost,groupError);
      dev.total+=host;
      devices.set(device,dev);
      const g={device,experts,positions,split,weight,host,deviceHost,alignment,tensors,expertBytes,offsets:[]};
      for(const [index,layer] of positions.entries()) {
        check(layer<layers&&!owner.has(layer)&&(!inkling||layer<24),groupError);
        owner.set(layer,{g,index});
      }
      groups.push(g);
    }
    const devicesList=[...devices.values()];
    check(devicesList.every(v=>v.total===v.deviceHost)&&
      Math.abs(sum(devicesList.map(v=>v.split))/splitSum-1)<1e-6,groupError);
    const physical=owner.size;
    if(inkling) {
      // Only when explicitly selected. Inkling revisits [6, 18) on passes 2 and 3.
      for(let il=24;il<48;il++) {
        const original=6+(il-24)%12;
        if(owner.has(original)) owner.set(il,owner.get(original));
      }
    }
    const headerBytes=at, usedLayers=new Set();
    let records=0, selections=0, single=0, peak=0;
    for(const g of groups) g.required=top;
    while(at<d.byteLength) {
      const offset=at, layer=u32(), used=u32(), n=u32();
      const entry=owner.get(layer);
      check(entry,'A lookup refers to a layer outside the physical groups. If this is Inkling 2 Mini, select its layer map first.');
      const {g}=entry;
      check(used>0&&used<=64&&used<=g.experts&&n>0&&n%used===0&&n<=used*32,
        'Invalid experts per token or microbatch size in the routing trace.');
      check(++records<=maxRecords,'This reader supports up to 500,000 lookups per trace.');
      check(n*4<=d.byteLength-at,bytesError);
      for(let i=0;i<n;i++) check(u32()<g.experts,'The trace contains an expert ID outside its group.');
      g.required=Math.max(g.required,Math.min(n,g.experts));
      g.offsets.push(offset);
      usedLayers.add(layer);
      selections+=n;
      if(n===used) single++;
      peak=Math.max(peak,n/used);
    }
    check(!headerOnly||records===0,'Expected just a trace header for this allocation check.');
    check(headerOnly||records>0,'There is a cache header but no lookups. Run inference with small batches and close the program cleanly.');
    return {d,layers,top,groups,owner,records,selections,physical,single,peak,visits:usedLayers.size,inkling,
      headerBytes,host:sum(groups.map(g=>g.host)),devices:devices.size};
  }

  // Match the alignment and extra look-ahead slot in alloc_size. CPU
  // computation reserves up to 64 additional zero slots in each group.
  function allocation(trace,mib,share=0) {
    check(int(mib,1,1048576),'Choose a whole number of MiB from 1 to 1,048,576.');
    check(Number.isFinite(share)&&share>=0&&share<=1,'Choose a CPU share from zero to one.');
    const zero=Math.fround(share)>0?Math.min(trace.top,64):0;
    const groups=trace.groups.map(g=>{
      const budget=Math.floor(mib*MiB*g.split/g.weight*g.host/g.deviceHost);
      const size=n=>sum(g.tensors.map(bytes=>Math.ceil(bytes*(n+zero+1)/g.alignment)*g.alignment));
      const total=g.experts*g.positions.length;
      let lo=0,hi=total;
      while(lo<hi) {
        const mid=Math.ceil((lo+hi)/2);
        if(size(mid)<=budget) lo=mid;
        else hi=mid-1;
      }
      const slots=lo>=trace.top?lo:0;
      return {budget,slots,total,required:g.required,bytes:slots?size(slots):0,
        preload:slots*g.expertBytes};
    });
    return {mib,share,zero,groups,slots:sum(groups.map(g=>g.slots)),total:sum(groups.map(g=>g.total)),bytes:sum(groups.map(g=>g.bytes)),
      preload:sum(groups.map(g=>g.preload))};
  }
  // Minimum integer budget to replay every recorded lookup, and to hold all
  // experts. A device with a zero split may make either target impossible.
  function limits(trace,share=0) {
    const find=key=>{
      const enough=n=>allocation(trace,n,share).groups.every(g=>g.slots>=g[key]);
      let lo=1,hi=1048576;
      if(!enough(hi)) return null;
      while(lo<hi) {
        const mid=Math.floor((lo+hi)/2);
        if(enough(mid)) hi=mid;
        else lo=mid+1;
      }
      return lo;
    };
    return {complete:find('required'),full:find('total')};
  }
  async function engine(wasm) {
    // errno=8 (BADF). This module has no filesystem or console access.
    const closed=()=>8;
    const {instance}=await WebAssembly.instantiate(wasm,{
      wasi_snapshot_preview1:{fd_write:closed,fd_close:closed,fd_seek:closed}
    });
    const m=instance.exports;
    m._initialize();
    return {m,input:new Int32Array(m.memory.buffer,m.input_ids(),2048),
      output:new Uint32Array(m.memory.buffer,m.output_counts(),4)};
  }
  const blank=()=>({records:0,skipped:0,skippedIds:0,hits:0,misses:0,cpu:0,cpuBytes:0,copies:0,uploaded:0});
  function add(a,b) {for(const k of Object.keys(a)) a[k]+=b[k];}
  function replay(runtime,trace,mib,{share=0,warm=false,cpuMax=31}={}) {
    check(typeof warm==='boolean'&&int(cpuMax,0,32),'Check the preload setting and CPU cutoff.');
    const {m,input,output}=runtime;
    const plan=allocation(trace,mib,share);
    const q=Math.round(Math.fround(Math.fround(share)*65536));
    const {d,owner}=trace;
    const carry=new Int32Array(trace.layers);
    const small=blank(),large=blank(),total=blank();
    for(const [j,g] of trace.groups.entries()) {
      const {slots}=plan.groups[j];
      if(slots) check(m.start_group(g.positions.length,g.experts,slots,warm?1:0)===1,groupError);
      for(const offset of g.offsets) {
        const layer=d.getUint32(offset,true),used=d.getUint32(offset+4,true),n=d.getUint32(offset+8,true);
        const stats=n<=8*trace.top?small:large;
        stats.records++;
        if(!slots||Math.min(n,g.experts)>slots) {
          stats.skipped++;
          stats.skippedIds+=n;
          continue;
        }
        for(let i=0;i<n;i++) input[i]=d.getUint32(offset+12+4*i,true);
        check(m.route(owner.get(layer).index,used,n,plan.zero,n<=used*cpuMax?q:0,carry[layer])===1,'The cache rejected this lookup.');
        const [hits,copies,cpu,rem]=output;
        carry[layer]=rem;
        stats.hits+=hits;
        stats.copies+=copies;
        stats.misses+=copies+cpu;
        stats.cpu+=cpu;
        stats.cpuBytes+=cpu*g.expertBytes;
        stats.uploaded+=copies*g.expertBytes;
      }
    }
    add(total,small);
    add(total,large);
    check(total.records===trace.records&&Number.isSafeInteger(total.uploaded)&&Number.isSafeInteger(total.cpuBytes),'Incomplete cache replay.');
    return {plan,warm,cpuMax,small,large,total};
  }
  function csv(rows) {
    const header=['budget_mib','cpu_share','preloaded','cpu_max_tokens','slots','bank_bytes','initial_preload_bytes','bucket','lookups','skipped','skipped_ids','hits','misses','cpu','cpu_expert_bytes','copies','uploaded_bytes'];
    const result=[header.join(',')];
    for(const row of rows) {
      const p=row.plan;
      for(const bucket of ['small','large','total']) {
        const s=row[bucket];
        result.push([p.mib,p.share,Number(row.warm),row.cpuMax,p.slots,p.bytes,row.warm?p.preload:0,bucket,s.records,s.skipped,s.skippedIds,s.hits,s.misses,s.cpu,s.cpuBytes,s.copies,s.uploaded].join(','));
      }
    }
    return result.join('\r\n')+'\r\n';
  }
  return {parse,allocation,limits,engine,replay,csv,limit,maxRecords};
}
const Replay=makeReplay();
if(typeof module!=='undefined') module.exports=Replay;
