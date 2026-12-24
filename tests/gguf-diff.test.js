'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs'), path = require('node:path'), zlib = require('node:zlib');
const hash = data => require('node:crypto').createHash('sha256').update(data).digest('hex');
const gg = require('../docs/gguf-diff/diff.js');
const read = p => fs.readFileSync(path.join(__dirname,'..',p));
const report = JSON.parse(read('data/tensor-layouts.json'));
const bytes = zlib.gunzipSync(read('docs/gguf-diff/layouts.bin'));
const index = gg.index(JSON.parse(bytes));

test('all file offsets, parameter counts and storage formats reconcile with the catalog',() => {
  const cat = read('docs/catalog.json'), formats = read('docs/tensor-types.json');
  assert.equal(hash(bytes),report.uncompressed_index_sha256);
  assert.equal(hash(cat),report.catalog_sha256);
  assert.equal(hash(formats),report.mixes_sha256);
  const mixes=JSON.parse(formats);
  let rows=0, builds=0, entries=0, parts=0;
  const seen=new Set();
  for (const s of JSON.parse(cat).sources) for (const v of s.variants) {
    const key=s.repo+':'+v.quant;
    const b=index.open(key);
    assert.equal(b.model,s.name);
    assert.equal(b.arch,v.architecture);
    assert.equal(b.revision,s.revision);
    assert.equal(b.elements,v.parameters);
    assert.equal(b.bytes,b.overhead+b.payload);
    assert.deepEqual(b.files.map(({sha,path,bytes})=>({sha256:sha,path,bytes})),v.files);
    const ends=b.files.map(()=>0);
    for(const f of b.files)seen.add(f.sha);
    for(const t of b.tensors.values()) {
      assert.ok(t.offset>=ends[t.part-1]);
      ends[t.part-1]=t.offset+t.size;
      assert.ok(ends[t.part-1]<=b.files[t.part-1].bytes);
    }
    for (const [type,size,num,count] of mixes[key]) {
      assert.deepEqual(b.types.get(type),{type,elements:num,bytes:size,tensors:count});
    }
    assert.equal(b.types.size,mixes[key].length);
    builds++;
    rows+=b.tensors.size;
    entries+=b.elements;
    parts+=b.files.length;
  }
  assert.equal(builds,report.builds);
  assert.equal(index.models.size,report.model_names);
  assert.equal(seen.size,report.unique_files);
  assert.equal(rows,report.tensor_rows);
  assert.equal(entries,report.elements_including_repeats);
  assert.equal(parts,report.parts);
});
test('all adjacent pairs preserve signed byte deltas and count only matching shapes',() => {
  let pairs=0,added=0,removed=0;
  for (const group of index.models.values()) {
    let a;
    for (const info of group) {
      const b=index.open(info.key);
      if (a) {
        const d=gg.compare(a,b);
        assert.equal(d.delta,b.bytes-a.bytes);
        assert.equal(d.delta,d.changes.reduce((s,v)=>s+v.delta,d.overhead));
        assert.equal(d.matched,d.changes.filter(x=>['changed','same'].includes(x.status)).reduce((s,v)=>s+v.toElements,0));
        assert.equal(d.rows.length,a.tensors.size+d.counts.added);
        assert.equal(d.rows.length,b.tensors.size+d.counts.removed);
        assert.equal(d.changed,d.changes.filter(x=>x.status==='changed').reduce((s,v)=>s+v.toElements,0));
        added+=d.counts.added; removed+=d.counts.removed; pairs++;
      }
      a=b;
    }
  }
  assert.equal(pairs,report.builds-report.model_names);
  assert.ok(added && removed);
});
test('Nano, Qwen4 and Glimmer comparisons include quantization blocks and metadata',() => {
  function pair(repo,a,b) {
    const open=q=>index.open('unsloth/'+repo+'-GGUF:'+q);
    return gg.compare(open(a),open(b));
  }
  const n=pair('NemoChonk-Nano-95B-A7B-Preview','UD-Q4_K_XL','UD-Q8_K_XL');
  assert.equal(n.counts.changed,394);
  assert.equal(n.changed,4951375872);
  assert.equal(n.delta,4641914880);
  assert.equal(n.changes[0].from,'Q8_0');
  assert.equal(n.changes[0].to,'BF16');
  assert.ok(n.rows.filter(r=>r.category==='experts').every(r=>r.status==='same'&&r.left.type==='MXFP4'));
  const q=pair('Qwen4-35B-A3B','UD-Q4_K_XL','UD-Q5_K_XL');
  assert.equal(q.rows[0].name,'per_layer_token_embd.weight');
  assert.equal(q.rows[0].delta,3840086016);
  assert.equal(q.rows[0].left.part,2);
  assert.equal(q.rows[0].left.offset,192);
  assert.equal(q.rows[0].left.type,'IQ4_NL');
  assert.equal(q.rows[0].right.type,'Q5_1');
  const g=pair('Muse-Glimmer-1.5-30B','UD-IQ4_XS','UD-Q4_K_XL');
  assert.equal(g.delta,7506752);
  assert.equal(g.counts.changed,221);
  assert.equal(g.overhead,-14528);
  assert.ok(g.changes.some(x=>x.delta<0)&&g.changes.some(x=>x.delta>0));
  const all=gg.compare(g.b,g.b);
  assert.equal(all.delta,0);
  assert.equal(all.changed,0);
  assert.ok(all.full && all.counts.same);
});
const head = '1\t192\t32\t0\t1\t1\ttest';
const item = 'blk.1.ffn_down_exps.weight\tq4_K\t256\t0\t144\t256\t1\t1\t1\t256\t144';
const file={bytes:352,read:192};
test('shard counts and shapes handle zero tensor prefixes and older single files',()=>{
  const legacy=gg.read([head.replace('0\t1\t1','0\t0\t1'),item],[file]);
  const a=gg.read(['0\t81\t32\t0\t2\t1\ttest','1\t192\t32\t1\t2\t1\t-',item],[{bytes:96,read:96},file]);
  assert.equal(gg.compare(a,legacy).counts.same,1);
  const b=gg.read([head,item.replace('256\t0\t144\t256\t1','512\t0\t288\t256\t2')],[{bytes:480,read:192}]);
  const d=gg.compare(a,b);
  assert.deepEqual([d.counts.shape,d.matched,d.changed,d.full],[1,0,0,false]);
  assert.equal(d.rows[0].category,'experts');
  const csv=gg.csv(d.rows).trim().split('\n');
  assert.equal(csv[0].split(',').length,csv[1].split(',').length);
  assert.match(csv[1],/^blk\.1\.ffn_down_exps\.weight,shape,experts,144,/);
});
test('reject incomplete files, duplicate names, wrong storage sizes and untrusted CSV cells',()=>{
  for (const lines of [
    [head],[head,item,item],[head,item.replace('q4_K','Q8_0,=x')],
    [head.replace('0\t1\t1','1\t2\t1'),item],[head,item.replace('blk.1','=1+2')],
    [head,item.replace('256\t0','255\t0')],[head,item.replace('0\t144','32\t144')],
    [head,item.slice(0,-1)],[head.replace('1\t192','2\t192').replace('1\t1\ttest','1\t2\ttest'),item,item.replace('256\t0','256\t160')]
  ])assert.throws(()=>gg.read(lines,[file]));
  for (const f of [{bytes:335,read:192},{bytes:352,read:191},{bytes:368,read:192}])assert.throws(()=>gg.read([head,item],[f]));
});
