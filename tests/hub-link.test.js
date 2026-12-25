'use strict';
const assert = require('node:assert/strict');
const test = require('node:test');
const vm = require('node:vm');
const HubLink = require('../docs/hub-link.js');
const input = require('../docs/inspect-core.js');
const Fit = require('../docs/engine.js');
const index = Fit.catalog(require('../docs/catalog.json'));
const s = index.decode('memory=16&reserve=3&ctx=16384&kv=q8_0&pin=unsloth/Qwen3.5-9B-GGUF:Q4_K_M');
const open = text => HubLink.resolve(index,s,text,input);

test('Every indexed path, including every later shard, selects the requested build even over budget',()=>{
  let paths=0,shards=0,over=0;
  for (const source of index.data.sources) {
    const home = 'https://huggingface.co/'+source.repo;
    assert.equal(open(home).source,source);
    assert.equal(open(home+'/tree/'+source.revision).build,index.choose(source,s));
    for (const build of source.variants) for (const f of build.files) {
      for (const route of ['/blob/main/','/resolve/'+source.revision+'/']) {
        const r=open(home+route+f.path+'?download=true&token=omit#value');
        assert.equal(r.kind,'file');
        assert.equal(r.source,source);
        assert.equal(r.build,build);
        assert.equal(r.query.path,f.path);
        assert.ok(!input.publicURL(r.query).includes('omit'));
      }
      ++paths;
      if (build.files.length>1) ++shards;
      if (index.plan(build,s)?.spare<0) ++over;
    }
  }
  assert.ok(paths>=2640 && shards>=654 && over>0);
});

const search = inputText => HubLink.search(index,s,inputText,input);

test('the picker and bookmark open the same unique folder or exact shard',()=>{
  let exact=0;
  for (const source of index.data.sources) {
    const groups=new Map();
    for (const build of source.variants) {
      const file=build.files.at(-1);
      const uri='hf://models/'+source.repo+'@'+source.revision+'/'+file.path;
      assert.equal(search(uri).build,build);
      assert.equal(search(source.repo+':'+build.quant.toLowerCase()).build,build);
      const parent=file.path.split('/').slice(0,-1).join('/');
      if (!parent) continue;
      if (!groups.has(parent)) groups.set(parent,[]);
      groups.get(parent).push(build);
    }
    for (const [name,builders] of groups) {
      const url='https://hf.co/'+source.repo+'/tree/'+source.revision+'/'+name;
      const all=source.variants.filter(v=>v.files.every(f=>f.path.startsWith(name+'/')));
      const found=search(url);
      assert.equal(found.kind,open(url).kind);
      if (all.length===1) {
        assert.equal(found.kind,'folder');
        assert.equal(found.build,builders[0]);
        exact++;
      } else {
        assert.equal(found.kind,'inspect');
      }
    }
  }
  assert.ok(exact>50);
  const source=index.repos.get('unsloth/Qwen4-35B-A3B-GGUF');
  const build=source.variants.find(b=>b.quant==='UD-Q4_K_M');
  const part=build.files.at(-1).path;
  for (const name of [part,part.split('/').at(-1)]) {
    const result=search(name);
    assert.equal(result.kind,'filename');
    assert.ok(result.matches.some(pair=>pair.source===source&&pair.build===build));
  }
  assert.equal(search('unlisted.gguf').matches.length,0);
  const example=index.data.sources[0];
  const two={...example,variants:example.variants.slice(0,2).map((b,i)=>({...b,files:[{path:'set/'+i+'.gguf'}]}))};
  const alt={data:{sources:[two]}};
  assert.equal(HubLink.resolve(alt,s,'https://hf.co/'+two.repo+'/tree/main/set',input).kind,'inspect');
  assert.equal(open('https://hf.co/'+example.base_model+'/tree/main/unknown').kind,'inspect');
});

test('pasting a bad address cannot turn into a model search or send a private query',()=>{
  const repo='unsloth/Qwen4-35B-A3B-GGUF', root='https://hf.co/'+repo;
  for (const address of [root+'/tree/old',root+'/tree/main/missing','https://hf.co/Qwen/Qwen4-35B-A3B/tree/old',
    repo+':not-a-quant','-hf example/model','owner/unlisted']) {
    assert.equal(search(address).kind,'inspect');
  }
  for (const address of [root+'/blob/main/README.md',root+'/resolve/main/../bad.gguf',
      'https://user:password@hf.co/a/b','http://hf.co/a/b','https://other.invalid/'+repo,
      '-hf '+repo+' --port 8080','-hf '+repo+'; echo','-hfr foo/test:xx\n--listen']) {
    assert.deepEqual(search(address),{kind:'invalid'},address);
  }
  for(const flag of ['-hf ','-hfr ','--hf-repo=','']) {
    const result=search(flag+repo+':ud-q4_k_m');
    assert.equal(result.kind,'label');
    assert.equal(result.build.quant,'UD-Q4_K_M');
  }
  for(const term of ['gemma','SmolLM2','Qwen3.5 & Qwen4','']) assert.equal(search(term),null);
});

test('Model cards suggest conversions from that base only',()=>{
  for (const base of new Set(index.data.sources.map(r=>r.base_model).filter(Boolean))) {
    const result = open(base);
    const candidates=index.data.sources.filter(r=>r.base_model===base);
    assert.equal(result.kind,'base');
    assert.equal(result.source.base_model,base);
    assert.equal(result.publishers,candidates.length);
    assert.ok(result.source.variants.includes(result.build));
    const pick=index.summary(candidates,s);
    const expected=pick.recommended??pick.smallest;
    if (expected) assert.equal(result.build,expected.build);
  }
  assert.equal(open('https://hf.co/qwen/qwen4-35b-a3b').publishers,4);
});

test('A missing build or different revision never opens an unrelated plan',()=>{
  const src=index.data.sources[0];
  const path=src.variants[0].files[0].path;
  const root='https://huggingface.co/';
  for (const x of [src.repo+'/blob/main/no.gguf',src.repo+'/blob/v2/'+path,
        src.repo+'/tree/release',src.base_model+'/blob/main/'+path,src.base_model+'/tree/pinned',
        'example/unlisted','example/unlisted/resolve/main/new.gguf']) {
    const result=open(root+x);
    assert.equal(result.kind,'inspect');
    assert.equal(result.build,undefined);
  }
  for (const x of ['','junk','https://example.com/a/b','https://user:password@hf.co/a/b',
                 root+'spaces/demo/model',root+'datasets/a/b',root+'a/b/blob/main/file.py']) {
    assert.throws(()=>open(x));
  }
});

test('The bookmark keeps setup only and discards queries, fragments and credentials',()=>{
  const mark=HubLink.bookmark(s);
  assert.match(mark,/^javascript:/);
  const calls=[];
  const location={origin:'https://huggingface.co',pathname:'/Qwen/Qwen4-35B-A3B',
    hash:'#private',search:'?token=omit',username:'alice',password:'secret'};
  const run=()=>vm.runInNewContext(mark.slice(11),{location,window:{open:(...args)=>calls.push(args)}});
  run();
  assert.equal(calls.length,1);
  assert.equal(calls[0][1],'_blank');
  assert.equal(calls[0][2],'noopener,noreferrer');
  const url=new URL(calls[0][0]);
  assert.equal(url.origin,'https://paul-cch.github.io');
  assert.equal(url.search,'');
  const params=new URLSearchParams(url.hash.slice(1));
  assert.deepEqual([...params.keys()],['device','memory','reserve','ctx','kv','open']);
  for (const k of ['device','memory','reserve','ctx','kv']) assert.equal(params.get(k),String(s[k]));
  assert.equal(params.get('open'),location.origin+location.pathname);
  assert.doesNotMatch(url.href,/private|token|secret|alice|unsloth|pin/);
  location.origin='https://huggingface.co.example.com';run();
  assert.equal(calls.length,1);
});
