const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const Files = require('../docs/saved-files.js');
const GGUFIndex = require('../docs/identify/lookup.js');
const Input = require('../docs/inspect-core.js');

const text=fs.readFileSync(require.resolve('../docs/identify/catalog.js'),'utf8');
const load=Files.decode(text,GGUFIndex);

test('check the catalog before unpacking it',async()=>{
  await assert.rejects(Files.decode(text.slice(1),GGUFIndex),/Wrong file/);
  const tampered=text.slice(0,40)+(text[40]==='a'?'b':'a')+text.slice(41);
  await assert.rejects(Files.decode(tampered,GGUFIndex),/checksum/);
});

test('each file belongs to one set within its repository and revision',async()=>{
  const index=await load;
  const rows=Files.find(index,{});
  const found=new Set();
  for (const row of rows) {
    for (const part of row.parts) {
      const key=GGUFIndex.link(part.path);
      assert.ok(!found.has(key));
      found.add(key);
      assert.equal(part.path.repo,row.target.repo);
      assert.equal(part.path.revision,row.target.revision);
      assert.equal(index.files.get(part.sha).size,part.size);
    }
    if (row.count>row.parts.length) {
      assert.equal(row.bytes,null);
      assert.equal(Files.inspect(row,Input),null);
    } else {
      assert.equal(row.parts.length,row.count);
      assert.equal(row.bytes,row.parts.reduce((n,f)=>n+f.size,0));
    }
  }
  assert.equal(found.size,index.paths);
  assert.equal(rows.filter(row=>row.bytes===null).length,72);
});

test('queries preserve the exact shard, revision and directory',async()=>{
  const index=await load;
  const source=require('../docs/catalog.json').sources.find(src=>src.repo==='unsloth/Qwen4-35B-A3B-GGUF');
  const build=source.variants.find(b=>b.quant==='UD-Q4_K_M');
  const query={repo:source.repo.toUpperCase(),revision:source.revision,path:build.files.at(-1).path};
  const results=Files.find(index,query);
  assert.equal(results.length,1);
  const [row]=results;
  assert.equal(row.bytes,build.files.reduce((n,f)=>n+f.bytes,0));
  assert.deepEqual(row.parts.map(x=>x.sha),build.files.map(x=>x.sha256));
  assert.deepEqual(Files.inspect(row,Input),{...query,repo:source.repo});
  assert.equal(Files.find(index,{...query,revision:'f'.repeat(40)}).length,0);
  assert.equal(Files.find(index,{...query,path:query.path.toLowerCase()}).length,0);
  assert.equal(Files.find(index,{repo:source.repo,folder:'UD-Q4_K'}).length,0);
  const rows=Files.find(index,{repo:source.repo,folder:'UD-Q4_K_M'});
  assert.equal(rows.length,1);
  assert.equal(rows[0].bytes,row.bytes);
  const duplicate=Files.find(index,{name:'Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf'});
  assert.ok(new Set(duplicate.map(r=>r.target.repo)).size>1);
});

test('all separately named tables match verified publisher layouts, sizes and links',async()=>{
  const text=fs.readFileSync(require.resolve('../docs/reuse/catalog.js'),'utf8');
  const data=JSON.parse(text.trim().slice('window.tableCatalog='.length,-1));
  const catalog=require('../docs/reuse/core.js').load(data);
  const expected=new Set(data.builds.filter(b=>b.layout==='separate').map(b=>b.id));
  assert.equal(expected.size,19);
  const index=await load;
  for (const row of Files.find(index,{})) for (const t of row.tables) {
    assert.ok(expected.delete(t.id));
    const build=catalog.builds.get(t.id);
    assert.deepEqual(catalog.decode('#to='+t.id),[null,t.id]);
    assert.equal(t.path.repo,build.target.repo);
    assert.equal(t.path.revision,build.target.revision);
    assert.equal(t.path.name,build.target.path);
    assert.equal(t.sha,build.target.sha256);
    assert.equal(t.format,build.target.record.format);
    assert.equal(t.size,build.target.record.size);
    assert.deepEqual(row.parts.map(({sha,path,size})=>({sha256:sha,path:path.name,bytes:size})),build.files);
    assert.equal(t.total,build.needed+t.size);
    assert.equal(Files.inspect(row,Input),null);
  }
  assert.equal(expected.size,0);
});

test('avoid suggesting a projector or a lookup table as a text model',async()=>{
  const index=await load;
  const files=Files.find(index,{repo:'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF'});
  assert.equal(files.length,11);
  assert.equal(files.filter(row=>row.bytes!==null).length,3);
  assert.ok(files.every(row=>Files.inspect(row,Input)===null));
  for (const name of ['adapter.gguf','refusal-projection.unit.gguf','qwen-tokenizer-12hz-F32.gguf']) {
    const matches=Files.find(index,{name});
    assert.ok(matches.length>0 && matches.every(row=>Files.inspect(row,Input)===null));
  }
  assert.equal(Files.find(index,{name:'missing-file-Q4.gguf'}).length,0);
});
