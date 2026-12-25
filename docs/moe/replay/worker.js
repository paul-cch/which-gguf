/* This worker has no network calls. Only aggregate counts go back to the page. */
function cacheWorker(R) {
  self.onmessage=async({data})=>{
    const report=payload=>self.postMessage(payload);
    try {
      const t=R.parse(data.bytes,{inkling:data.inkling});
      const {share,warm,mib,compare,cpuMax}=data;
      const limits=R.limits(t,share);
      const full=limits.full||Math.min(1048576,Math.max(1,Math.ceil(t.host/1048576)));
      const step=full<=1024?64:full<=16000?1024:full<=120000?4096:32768;
      const base=full<=1024?[128,192,256,320,384,448,512]:
        [1,2,3,4,6,8,12,16].map(k=>k*step);
      const sizes=new Set([mib,compare,...base.filter(n=>n<full)]);
      if(limits.complete) sizes.add(limits.complete);
      if(limits.full) sizes.add(limits.full);
      const array=[...sizes].sort((a,b)=>a-b);
      const info={layers:t.layers,top:t.top,groups:t.groups.length,devices:t.devices,visits:t.visits,
        physical:t.physical,host:t.host,records:t.records,single:t.single,peak:t.peak,
        selections:t.selections,limits};
      const engine=await R.engine(data.engine);
      const rows=[];
      // Try the selected settings first. Feeding the same observations to each
      // independent run keeps the expert choices fixed across the comparisons.
      for(const size of [mib,...array.filter(n=>n!==mib)]) {
        const row=R.replay(engine,t,size,{share,warm,cpuMax});
        rows.push(row);
        report({progress:rows.length,count:array.length});
      }
      rows.sort((a,b)=>a.plan.mib-b.plan.mib);
      report({done:true,rows,info});
    } catch (e) {
      report({error:e.publicMessage||'Could not replay this trace. Check the file format and WebAssembly support.'});
    }
  };
}

function cacheTask() {
  const code='('+cacheWorker.toString()+')(('+makeReplay.toString()+')());';
  const url=URL.createObjectURL(new Blob([code],{type:'text/javascript'}));
  try {return new Worker(url);} finally {URL.revokeObjectURL(url);}
}

function expandSample(sample) {
  const decode=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
  const header=decode(sample.header), ids=decode(sample.ids), order=Uint8Array.from(sample.order);
  const bytes=new Uint8Array(sample.bytes);
  const view=new DataView(bytes.buffer);
  bytes.set(header);
  let at=header.length,p=0;
  const word=v=>{view.setUint32(at,v,true);at+=4;};
  for(let i=0;i<sample.records;i++) {
    // All public traces have eight selections per token. For the two
    // CPU captures per model the layer sequence repeats every position.
    const il=order.length?order[i%order.length]:ids[p++];
    const n=order.length?8:ids[p++]*8;
    word(il);word(8);word(n);
    for(let k=0;k<n;k++) word(ids[p++]);
  }
  if(p!==ids.length||at!==bytes.length) throw Error('Invalid public example');
  return bytes;
}
if(typeof module!=='undefined') module.exports={cacheWorker,expandSample};
