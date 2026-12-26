'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const {join}=require('node:path');
const vm=require('node:vm');
const root=join(__dirname,'../docs/llama-bench/results');
const c=require(join(root,'core.js'));
const local=require(join(root,'local.js'));
const data=vm.runInNewContext(fs.readFileSync(join(root,'data.js'),'utf8')+'\nSpeedPairsData;');
const db=c.build(data);

test('one recorded setting changes, with no duplicate pair in either direction',()=>{
  assert.equal(db.groups.length,628);
  assert.equal(db.pairs.size,1661);
  assert.equal(db.rows.length,947);
  const matched=new Set(),counts={};
  for(const [id,p] of db.pairs) {
    const {group:g,a,b}=p;
    const reversed=b.run_id+'.'+a.run_id;
    assert.equal(db.get(id),p);
    assert.ok(!db.pairs.has(reversed));
    assert.equal(db.get(reversed).a,b);
    assert.equal(db.get(reversed).b,a);
    assert.equal(c.link(p).split('#')[1],id);
    assert.equal(a.filename!==b.filename,g.axis==='quant');
    const changed=[...data.controls,...data.axes].filter(k=>a[k]!==b[k]);
    assert.deepEqual(changed,[g.axis]);
    assert.equal(a.source,b.source);
    assert.equal(a.params_b,b.params_b);
    assert.ok(c.order(g.axis,a[g.axis],b[g.axis])<0);
    counts[g.axis]=(counts[g.axis]||0)+1;
    matched.add(a.run_id);
    matched.add(b.run_id);
  }
  assert.equal(matched.size,943);
  assert.equal(db.get('k107.k113'),null);
  assert.deepEqual(counts,{depth:972,cpu_moe:172,quant:413,gpu_layers:52,kv:52});
  for(const k of ['k199.k199','k199.a021','k199.k200.additional','constructor',null]) assert.equal(db.get(k),null);
  const bad=structuredClone(data);
  bad.runs.push(bad.runs[0]);
  assert.throws(()=>c.build(bad));
});

test('public exports retain credit, the source revision, direction and limits',()=>{
  for(const p of db.pairs.values()) {
    const src=db.sources[p.a.source];
    const csv=c.csv(p,src),md=c.markdown(p,src);
    assert.equal(csv.trimEnd().split('\r\n').length,3);
    for(const text of [md,csv]) {
      for(const field of [src.author,src.homepage,src.license_url,src.source_url,c.link(p)]) assert.ok(text.includes(field));
    }
    assert.equal(md.includes('KV type unreported'),p.a.kv==='Unreported');
    assert.equal(md.includes('exceeds 10%'),p.a.high_spread||p.b.high_spread);
    assert.ok(csv.includes('"peak_scope"'));
  }
  const {a,b}=db.get('k199.k200');
  assert.equal(a.peak_vram_mib-b.peak_vram_mib,5428);
  assert.equal(c.delta(c.pct(a.tps,b.tps)),'46.0% slower');
  assert.equal(c.delta(c.pct(b.tps,a.tps)),'85.2% faster');
  assert.equal(c.percent(-.002),'≈0%');
  assert.equal(c.percent(0),'0%');
});

test('M5 Ultra matrix uses all eight files, six depths and both cache types',()=>{
  const {rows,depths}=c.matrix(db);
  assert.equal(rows.length,8);
  assert.deepEqual(depths,[512,4096,16384,32768,65536,131072]);
  for(const row of rows) {
    assert.equal(new Set(row.pairs.map(p=>p.a.filename)).size,1);
    row.pairs.forEach(({a,b},i)=>{
      assert.equal(a.depth,depths[i]);
      assert.equal(a.kv,'f16');
      assert.equal(b.kv,'q8_0');
      assert.equal(a.device,'Apple M5 Ultra');
      assert.equal(a.timings,true);
      assert.equal(a.model,row.name);
    });
  }
  const faster=({a,b})=>a.tps<b.tps;
  assert.equal(rows.flatMap(r=>r.pairs).filter(faster).length,10);
  assert.equal(rows.map(r=>r.pairs.at(-1)).filter(faster).length,3);
});

test('commands use a local filename, omit unreported cache types and preserve expert counts',()=>{
  for(const r of db.rows) {
    const cmd=c.command(r);
    assert.ok(cmd.startsWith('llama-bench --offline -m ./'+r.filename+' '));
    assert.ok(cmd.endsWith('-p 0 -n '+r.generation+' -d '+r.depth+' -r 3 -o json'));
    assert.equal(cmd.includes('-ctk '),r.kv!=='Unreported');
    assert.equal(cmd.includes('-ngl '),r.gpu_layers>=0);
    assert.equal(cmd.includes('--device none'),r.backend==='CPU');
    assert.equal(cmd.includes('--n-cpu-moe '),r.cpu_moe>0);
    if(r.cpu_moe) assert.ok(cmd.includes('--n-cpu-moe '+r.cpu_moe+' '));
  }
  assert.throws(()=>c.command({...db.rows[0],filename:'../unsafe.gguf'}));
  assert.throws(()=>c.command({...db.rows[0],filename:'one;two.gguf'}));
  assert.throws(()=>c.command({...db.rows[0],depth:'user text'}));
});

// Synthetic JSON structure only. Speeds are derived from three exact durations.
function mock(row) {
  const ns=[1e9,2e9,4e9], rates=ns.map(t=>row.generation*1e9/t);
  const mean=rates.reduce((a,b)=>a+b)/3;
  const sd=Math.sqrt(rates.reduce((s,n)=>s+(n-mean)**2,0)/2);
  return {
    n_prompt:0,n_gen:row.generation,n_depth:row.depth,n_gpu_layers:row.gpu_layers,n_cpu_moe:row.cpu_moe,
    model_type:'mock',model_filename:'private-name/'+row.filename,model_size:1000,model_n_params:198,
    n_batch:row.batch||2048,n_ubatch:row.ubatch||512,flash_attn:row.flash_attention==='on'?1:-1,
    n_threads:2,devices:'auto',build_number:13638,build_commit:'example',cpu_info:'private-cpu',gpu_info:'',
    type_k:row.kv==='Unreported'?'f16':row.kv,type_v:row.kv==='Unreported'?'f16':row.kv,
    embeddings:false,backends:'CPU',split_mode:'layer',tensor_buft_overrides:'none',fit_target:0,repack:true,
    samples_ns:ns,samples_ts:rates,avg_ts:mean,stddev_ts:sd,
  };
}
const asFile=x=>JSON.stringify([x]);
test('local reader accepts all five changes and returns no local identifiers',()=>{
  for(const id of ['a018.a021','k029.k030','a033.a034','u037.u043','k001.k002']) {
    const p=db.get(id),a=mock(p.a),b=mock(p.b);
    if(p.group.axis==='quant') b.model_size++;
    const out=local.compare(p,asFile(a),asFile(b));
    assert.deepEqual(out,{a:{tps:a.avg_ts,sd:a.stddev_ts},b:{tps:b.avg_ts,sd:b.stddev_ts},namesMatch:true});
    assert.throws(()=>local.compare(p,asFile(b),asFile(a)));
    a.model_filename='other/model-A.gguf';
    b.model_filename=p.group.axis==='quant'?'other/model-B.gguf':a.model_filename;
    assert.equal(local.compare(p,asFile(a),asFile(b)).namesMatch,false);
  }
});

test('reject missing repetitions, wrong rates, changed controls and extra tests',()=>{
  const p=db.get('u037.u043'),a=mock(p.a),b=mock(p.b);
  for(const diff of [
    {n_threads:7},{stddev_ts:0},{n_cpu_moe:1},{fit_target:256},{n_depth:25},{embeddings:true},
    {samples_ns:[1e9]},{avg_ts:String(b.avg_ts)},{n_ubatch:111},{type_k:'q4_0'},
    {type_v:'f16'},{build_commit:'other'},{samples_ts:[1,2,3]},{model_filename:'other.gguf'},
    {extra_setting:true},{flash_attn:0}
  ]) {
    assert.throws(()=>local.compare(p,asFile(a),asFile({...b,...diff})));
  }
  for(const text of ['','[{}]',JSON.stringify([b,b]),' '.repeat(local.limit)+asFile(b)]) {
    assert.throws(()=>local.compare(p,asFile(a),text));
  }
});
