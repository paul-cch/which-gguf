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
