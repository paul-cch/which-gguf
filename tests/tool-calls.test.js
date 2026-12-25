'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const {gzipSync} = require('node:zlib');
const page = path.join(__dirname, '../docs/tool-calls');
const api = require(path.join(page, 'check.js'));
const data = require(path.join(page, 'data.js'));
const loader = require(path.join(page, 'engine.js'));
const example = Buffer.from(data.example);
const u32 = n => { const b=Buffer.alloc(4); b.writeUInt32LE(n); return b; };
const u64 = n => Buffer.concat([u32(n),u32(0)]);
const bytes = b => Buffer.concat([u64(b.length),Buffer.from(b)]);
const field = (name, value, type=8) => Buffer.concat([bytes(name),u32(type),value]);
const name = 'tokenizer.chat_template';
const chat = field(name,bytes(example));
const gguf = (...entries) => Buffer.concat([Buffer.from('GGUF'),u32(3),u64(0),u64(entries.length),...entries]);
const raw = x => Buffer.from(x.buffer,x.byteOffset,x.byteLength);

test('the sample keeps the exact upstream bytes and uses one checked edit', async () => {
  const match=await api.identify(data, example);
  assert.equal(match.current,data.example);
  assert.equal(match.sha,'a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715');
  assert.equal(match.spec.override,'ea6ab6ae9561d9449ca5fa023446f3a8d6326425e972c8a35138170a1f5c3046');
  const [old, replacement]=data.rules[match.spec.rule];
  assert.equal(match.alternative,data.example.replace(old,replacement));
  const checked=await api.identify(data, Buffer.from(match.alternative));
  assert.equal(checked.applied,true);
  assert.equal(checked.alternative,null);
});

test('GGUF metadata skips tokenizer arrays and accepts an empty first shard', () => {
  const marker=field('tokenizer.ggml.tokens', Buffer.concat([u32(8),u64(2),bytes(chat),bytes('other')]),9);
  const a=field('counts',Buffer.concat([u32(5),u64(3),u32(1),u32(2),u32(3)]),9);
  const record=gguf(marker,a,chat,field('enabled',Buffer.from([1]),7));
  const aligned=Buffer.concat([Buffer.of(1),record]).subarray(1);
  assert.deepEqual(raw(api.extract(aligned).bytes),example);
  assert.throws(()=>api.extract(gguf(marker)), /No chat template/);
  assert.throws(()=>api.extract(record.subarray(0,-1)),/Incomplete/);
  assert.throws(()=>api.extract(gguf(chat,chat)),/Incomplete/);
});

test('a named tool_use template takes priority over a default hash', async () => {
  const tool=field(name+'.tool_use', bytes('{% set value = 5 %}'));
  const match=await api.identify(data, gguf(chat,tool));
  assert.equal(match.field,name+'.tool_use');
  assert.equal(match.spec,null);
  assert(!match.alternative);
});

test('malformed directories cannot trigger a fallback to raw Jinja', () => {
  const directory=gguf(chat);
  for (const n of [4,10,23,24,51,directory.length-1]) assert.throws(()=>api.extract(directory.subarray(0,n)));
  const corrupt=Buffer.from(directory);
  corrupt[28]=1;
  assert.throws(()=>api.extract(corrupt));
  assert.throws(()=>api.extract(gguf(field(name,bytes(example),0))));
  assert.throws(()=>api.extract(gguf(field('tokens',Buffer.concat([u32(9),u64(999999)]),9),chat)));
  assert.throws(()=>api.extract(gguf(field('tokens',Buffer.concat([u32(8),u64(1200001)]),9),chat)));
  assert.throws(()=>api.extract(gguf(field('enabled',Buffer.of(4),7),chat)));
  assert.throws(()=>api.extract(gzipSync(example)));
  assert.throws(()=>api.extract(Buffer.alloc(api.maxPrefix+1)));
});

test('similar text cannot get an override or enter the engine', async () => {
  const match=await api.identify(data,Buffer.concat([example,Buffer.from('  ')]));
  assert(match.knownLine && !match.spec && !match.alternative);
  await assert.rejects(api.audit(null,data,match),/Unknown/);
  const fake=JSON.parse(JSON.stringify(data));
  fake.rules.json[1]='unverified';
  await assert.rejects(api.identify(fake,example),/verify/);
});

test('values, key order and types are checked separately', () => {
  assert(api.equal({a:false,b:null},{b:null,a:false}));
  assert(!api.equal({v:true},{v:1}));
  assert(!api.equal([false],{0:false}));
  assert(!api.equal([null],['null']));
  assert(!api.equal('true',true));
  const fn=args=>({calls:[{name:'preview',arguments:JSON.stringify(args)}]});
  assert.equal(api.score(data.tests.true,fn({value:true})),'same');
  assert.equal(api.score(data.tests.true,fn({value:1})),'changed');
  assert.equal(api.score(data.tests.true,{calls:[{name:'preview',arguments:'True'}]}),'invalid');
  assert.equal(api.score(data.tests.true,{calls:[]}),'lost');
});

test('the custom field is bounded and keeps markup out of the replay', () => {
  for (const v of ['<','"\\u003ctool_call>"','1e9999','"\\ud800"','{"__proto__":123}',
    '{"x.y":"z"}','[[[[[[[0]]]]]]]','0'.repeat(2049),JSON.stringify(Array(130).fill(1))]) {
    assert.throws(()=>api.custom(data,v,false));
  }
  assert.deepEqual(api.custom(data,'null',true).tools[0].function.parameters.properties.value.type,['string','null']);
  assert.equal(api.custom(data,'false',false).tools[0].function.parameters.properties.value.type,'boolean');
  assert.equal(api.custom(data,'"false"',false).tools[0].function.parameters.properties.value.type,'string');
});

test('Wasm reproduces the native digest and exposes the remaining null ambiguity', async () => {
  globalThis.self = {location:{href:'https://test.invalid/engine.js'}};
  const b=fs.readFileSync(path.join(page,'engine.wasm'));
  await assert.rejects(api.engine(loader,data,b.subarray(0,-1)),/differs/);
  const mod=await api.engine(loader,data,b);
  const match=await api.identify(data,gguf(chat));
  const seen=await api.audit(mod,data,match);
  assert.deepEqual(seen,[match.spec.before.check,match.spec.after.check]);
  for (const [v,nullable,status] of [
    ['true',false,['lost','same']],['null',true,['changed','same']],
    ['"null"',false,['same','same']],['"null"',true,['changed','changed']],
    ['{"id":-5,"list":[false,null]}',false,['same','same']]
  ]) {
    const {rows}=api.customCheck(mod,data,match,v,nullable,false);
    assert.deepEqual(rows.map(r=>r.outcome),status);
  }
  const changed={...match, current:match.current+' '};
  await assert.rejects(api.audit(mod,data,changed), /verify/);
});

test('published coverage counts publishers and unique templates independently', () => {
  const files=data.sources.filter(r=>r.path.endsWith('.gguf'));
  assert.equal(files.length,213);
  assert.equal(new Set(files.map(r=>r.repo)).size,58);
  assert.equal(new Set(files.map(r=>r.template)).size,19);
  assert.equal(data.templates.length,26);
  assert.equal(data.templates.filter(t=>t.override).length,18);
  const counts=files.map(r=>data.templates.find(t=>t.sha===r.template)).map(t=>api.summary(data,t.before).same);
  assert.deepEqual([14,16,21].map(v=>counts.filter(x=>x===v).length),[2,201,10]);
});
