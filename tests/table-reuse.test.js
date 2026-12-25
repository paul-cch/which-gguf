const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const {join}=require('node:path');
const T=require('../docs/reuse/core.js');
const raw=fs.readFileSync(join(__dirname,'../docs/reuse/catalog.js'),'utf8');
const index=JSON.parse(raw.slice('window.tableCatalog='.length,-2));
const evidence=require('../data/gguf-table-measurements.json');
const proof=require('../data/gguf-table-proof.json');
const db=T.load(index);

test('links from the RAM calculator open the selected destination without assuming a source',()=>{
  const Fit=require('../docs/engine.js');
  const {sources}=require('../docs/catalog.json');
  let count=0;
  for(const s of sources)for(const v of s.variants) {
    const url=Fit.tableGuide(s,v);
    if(!url)continue;
    const [a,b]=db.decode(new URL(url).hash);
    assert.equal(a,null);
    const target=db.builds.get(b);
    assert.equal(target.target.repo,s.repo);
    assert.equal(target.target.revision,s.revision);
    const hashes=[...target.files.map(f=>f.sha256),target.target.sha256];
    assert.deepEqual(hashes.sort(),v.files.map(f=>f.sha256).sort());
    assert.equal(Fit.tableGuide({...s,revision:'main'},v),null);
    assert.ok([...db.files.keys()].some(id=>T.family(id)===T.family(b)&&db.compare(id,b).allowed));
    count++;
  }
  assert.equal(count,34);
  assert.equal(db.decode('#to=deepseek/unsloth/UD-IQ1_S&to=x'),null);
  assert.equal(db.decode('#to=qwen4/magnitudedev/NVFP4'),null);
});

test('all offered downloads reproduce a measured llama.cpp case in both modes',()=>{
  let different=0,cross=0;
  const checks=new Map(evidence.rows.map(([from,to,...row])=>[from+' '+to,row]));
  assert.equal(checks.size,1054);
  for(const id of db.files.keys()) {
    const {matches,others}=db.alternatives(id);
    for(const c of matches) {
      const pair=[id,c.want.id], key=pair.join(' ');
      assert.equal(c.allowed,true);
      assert.deepEqual(checks.get(key),[...c.want.repack_print,...c.want.mib]);
      checks.delete(key);
      const cmd=db.command(...pair), preview=db.command(...pair,true);
      assert.ok(cmd.includes(c.have.sha256) && cmd.includes('--ple "$table"'));
      assert.ok(cmd.includes('--revision '+c.target.revision));
      assert.ok(preview.endsWith('--dry-run') && !preview.includes('llama-fit-params'));
      assert.ok(!preview.includes(c.target.path));
      for(const f of c.want.files) assert.ok(preview.includes(f.path));
      assert.equal(c.total,c.saved+c.needed);
      assert.deepEqual(db.decode(T.encode(...pair)),pair);
      if (!c.sameFile)different++;
      if (id.split('/')[1]!==c.want.id.split('/')[1])cross++;
    }
    for(const c of others) {
      assert.equal(db.command(id,c.want.id),null);
      assert.equal(db.command(id,c.want.id,true),null);
    }
  }
  assert.equal(checks.size,0);
  assert.equal(different,651);
  assert.equal(cross,620);
});

test('same file, another header, and different data yield different answers',()=>{
  assert.equal(db.compare(...T.examples.qwen4).reason,'file');
  assert.equal(db.compare(...T.examples.bf16).reason,'tensor');
  const cIsta=db.compare(...T.examples.ista);
  assert.equal(cIsta.needed,5779751+39822993184+39185697280+38856356416+20934862400);
  assert.equal(cIsta.saved,110595290720);
  const c=db.compare(...T.examples.different);
  assert.equal(c.reason,'data');
  assert.equal(c.have.record.format,c.target.record.format);
  assert.equal(c.target.record.size,c.have.record.size);
  assert.equal(c.allowed,false);
});

test('all 33 rejected same-format pairs differ in the first 32 KiB',()=>{
  assert.equal(proof.prefix_bytes,32768);
  const prefixes=new Map();
  for(const [hash,value] of Object.entries(proof.prefix_sha256)) {
    const {group}=db.records[hash];
    assert.match(value,/^[a-f0-9]{64}$/);
    if(prefixes.has(group))assert.equal(prefixes.get(group),value);
    prefixes.set(group,value);
  }
  const records=Object.values(db.records);
  let different=0,matching=0;
  for(const [i,a] of records.entries())for(const b of records.slice(i+1)) {
    if(a.format!==b.format || a.shape.join()!==b.shape.join())continue;
    if(a.group===b.group){ matching++; continue; }
    assert.ok(prefixes.has(a.group) && prefixes.has(b.group));
    assert.notEqual(prefixes.get(a.group),prefixes.get(b.group));
    different++;
  }
  assert.deepEqual([matching,different],[48,33]);
});

test('picker labels distinguish all sources and target layouts',()=>{
  for(const group of [db.files,db.builds]) {
    const labels=[...group.keys()].map(id=>[T.family(id),T.formatTitle(id)].join(' '));
    assert.equal(new Set(labels).size,group.size);
  }
  const sources=[...db.files.keys()];
  assert.equal(sources.filter(id=>db.alternatives(id).matches.length).length,80);
  assert.equal(sources.filter(id=>id.includes('/table-')).length,17);
  assert.equal([...db.builds.values()].filter(b=>b.layout==='separate').length,19);
  assert.equal([...db.builds.values()].filter(b=>!b.mib).length,3);
});

test('all paths to a matching tensor are supported by complete coverage records',()=>{
  const edges=new Map(Object.keys(db.records).map(h=>[h,new Set()]));
  function link(a,b){
    assert.notEqual(a,b);
    assert.equal(db.records[a].group,db.records[b].group);
    edges.get(a).add(b);
    edges.get(b).add(a);
  }
  for(const v of proof.term_checks) {
    let n=0,last=0;
    for(const r of v.ranges) {
      assert.ok(r.offset>=last && r.end>r.offset && /^[a-f0-9]{64}$/.test(r.sha256));
      n+=r.end-r.offset;last=r.end;
    }
    assert.equal(n,v.compared_bytes);
    assert.equal(n+v.aligned_bytes,db.records[v.left].payload_bytes);
    link(v.left,v.right);
  }
  for(const v of proof.subtree_checks){
    const [a,...rest]=v.files;
    assert.equal(v.checked_payload_prefix_bytes+v.remaining_bytes,db.records[a].payload_bytes);
    assert.ok(v.checked_payload_prefix_bytes>=v.requested_payload_prefix_bytes);
    for (const b of rest)link(a,b);
  }
  for(const [h,r] of Object.entries(db.records)) {
    const found=new Set([h]);
    for(const seen of found)for(const edge of edges.get(seen))found.add(edge);
    assert.deepEqual([...found].sort(),[...db.groups.get(r.group)].sort());
  }
  const old=proof.negative_examples.filter(f=>f.repo.includes('1017'));
  assert.equal(old.length,9);
  for (const record of old)assert.notEqual(record.prefix_sha256,record.other_prefix_sha256);
});

test('invalid selectors and malformed indexes cannot generate download commands',()=>{
  assert.equal(db.decode('#from=a&to=b'),null);
  const [a,b]=T.examples.qwen4;
  assert.equal(db.decode(T.encode(a,b)+'&to=x'),null);
  assert.equal(db.decode(T.encode(a,T.examples.deepseek[1])),null);
  assert.throws(()=>db.command('wrong',b));
  assert.equal(db.lookup('not a sha256').length,0);
  for(const edit of [
    z=>{z.files[0].path='../../outside';},
    z=>{z.builds[0].files[0].path='unsafe;exit.gguf';},
    z=>{z.files[0].revision='main';},
    z=>{z.flags.push('--other');},
    z=>{Object.values(z.records)[0].size++;},
    z=>{z.files.pop();}
  ]){
    const data=structuredClone(index);
    edit(data);
    assert.throws(()=>T.load(data));
  }
});
