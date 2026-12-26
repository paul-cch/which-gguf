/* Read two one-row JSON reports in memory. Never return paths, device or build strings. */
'use strict';
const LocalPair = (reader => {
  const limit=128*1024;
  const fail = reason=>{throw Error(reason);};
  const expect = (ok,reason)=>{if(!ok) fail(reason);};
  const bad='Use one complete JSON array from llama-bench -o json for each side.';
  const changed={
    depth:['n_depth'], kv:['type_k','type_v'], cpu_moe:['n_cpu_moe'], gpu_layers:['n_gpu_layers'],
    quant:['model_filename','model_type','model_size'],
  };
  const out=['avg_ts','avg_ns','stddev_ts','stddev_ns','samples_ns','samples_ts','test_time'];
  const positive=x=>Number.isSafeInteger(x)&&x>0;
  const near=(a,b)=>Math.abs(a-b)<0.00000053;
  function one(text,expected,side) {
    expect(typeof text==='string' && text.length<=limit && text.trim().startsWith('['),bad);
    let list,point;
    try {
      list=JSON.parse(text);
      if (Array.isArray(list) && list.length===1) point=reader.parse(text).series[0].points[0];
    } catch {fail(bad);}
    expect(point,bad);
    const r=list[0];
    expect(['n_prompt','n_gen','n_depth','avg_ts','stddev_ts'].every(k=>Number.isFinite(r[k])),bad);
    expect(point.pp===0 && point.tg===expected.generation && point.depth===expected.depth,
      side+' needs tg'+expected.generation+' at depth '+expected.depth+'.');
    expect(point.repeats===3 && r.samples_ns?.length===3 && r.samples_ts?.length===3,
      'Use all three recorded times and rates from -r 3.');
    const rates=r.samples_ns.map(t=>point.tg*1e9/t);
    const mean=rates.reduce((a,b)=>a+b)/3;
    const spread=Math.sqrt(rates.reduce((a,v)=>a+(v-mean)**2,0)/2);
    expect(near(mean,point.rate) && near(spread,point.sd),'The average or standard deviation differs from the three timings.');
    expect(['model_filename','model_type','build_commit','backends','cpu_info','type_k','type_v'].every(
      k=>typeof r[k]==='string' && r[k].length>0 && r[k].length<=4096),'Use a complete llama-bench report with build and model fields.');
    expect(['n_batch','n_ubatch','n_threads','model_size','model_n_params'].every(k=>positive(r[k])) &&
      Number.isInteger(r.n_gpu_layers) && r.n_gpu_layers>=-1 && Number.isInteger(r.n_cpu_moe) && r.n_cpu_moe>=0 &&
      ['devices','gpu_info','flash_attn','fit_target','split_mode','tensor_buft_overrides','repack','build_number'].every(k=>Object.hasOwn(r,k)),
    'This comparison needs full llama-bench settings. Try b13638.');
    expect(r.fit_target===0 && r.embeddings===false && r.tensor_buft_overrides==='none',
      'Disable auto fit, embedding mode and buffer overrides.');
    expect(r.n_cpu_moe===expected.cpu_moe && r.n_gpu_layers===expected.gpu_layers,
      side+' has different placement flags. Check -ngl and --n-cpu-moe.');
    expect(r.flash_attn===(expected.flash_attention==='on'?1:-1) &&
      (expected.batch===null||r.n_batch===expected.batch) &&
      (expected.ubatch===null||r.n_ubatch===expected.ubatch),
      side+' has different Flash Attention, batch or microbatch settings. Check the command.');
    if (expected.kv!=='Unreported') {
      expect(r.type_k===expected.kv && r.type_v===expected.kv,side+' has a different cache format.');
    }
    return r;
  }

  function compare(pair,aText,bText) {
    const axis=pair.group.axis;
    const a=one(aText,pair.a,'A'),b=one(bText,pair.b,'B');
    const ignore=new Set([...out,...changed[axis]]);
    const keys=new Set([...Object.keys(a),...Object.keys(b)]);
    for (const k of keys) {
      if (!ignore.has(k) && a[k]!==b[k]) fail('The two runs differ in an extra setting. Check the build, model, backend, threads and command flags.');
    }
    if (axis==='quant') {
      expect(a.model_filename!==b.model_filename && a.model_size!==b.model_size,
        'Use two different model files with the same parameter count.');
    }
    const expectedNames=[pair.a,pair.b].map(x=>x.filename);
    const actual=[a,b].map(x=>x.model_filename.split(/[\\/]/).at(-1));
    expect(axis!=='quant'||!actual.every((v,i)=>v===expectedNames[1-i]),'The filenames appear reversed. Put the first model in A.');
    const item=r=>({tps:r.avg_ts,sd:r.stddev_ts});
    return {a:item(a),b:item(b),namesMatch:actual.every((v,i)=>v===expectedNames[i])};
  }

  return {limit,compare};
})(typeof module==='undefined' ? Bench : require('../bench.js'));
if (typeof module!=='undefined') module.exports=LocalPair;
