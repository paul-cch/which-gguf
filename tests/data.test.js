const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {join} = require('node:path');
const {createHash} = require('node:crypto');
require('../docs/data/catalog.js');
require('../docs/data/filters.js');

const data=globalThis.GGUF_DATA;
const {presets,fromHash,toHash,sql,clean,tableFor,predicate,compare} = globalThis.TableQuery;

test('one catalog entry per pinned Parquet table',()=>{
  const keys=new Set();
  for(const meta of data.tables){
    assert(!keys.has(meta.id));
    keys.add(meta.id);
    assert.match(meta.path,/^data\/[\w-]+\.parquet$/);
    const file=fs.readFileSync(join(__dirname,'..',meta.path));
    assert.equal(file.byteLength,meta.size);
    assert.equal(createHash('sha256').update(file).digest('hex'),meta.sha256);
    assert(meta.rows>0 && meta.visible>0 && meta.visible<=Object.keys(meta.fields).length);
  }
  assert.equal(keys.size,51);
  assert.equal(data.rows,2810511);
  assert.equal(data.tables.find(t=>t.id==='coding_offload').rows,145530);
  assert.equal(data.tables.find(t=>t.id==='coding_cache').rows,592);
  assert.equal(data.tables.reduce((n,t)=>n+t.rows,0),data.rows);
  assert.equal(data.tables.reduce((n,t)=>n+t.size,0),data.size);
});

test('share links keep the example, page, order and values including punctuation',()=>{
  for(const preset of presets){
    const state=clean(preset);
    assert.deepEqual(fromHash('#example='+preset.id),state);
    assert.deepEqual(fromHash(toHash(state)),state);
  }
  const odd=clean({table:'default', filters:[['repo_id','contains',"a:b&+ /?%'# 東京"]],sort:'file_bytes',desc:true,page:2});
  assert.deepEqual(fromHash(toHash(odd)),odd);
  assert.equal(fromHash('#table=default').filters.length,0);
  assert.equal(fromHash('').filters.length,4);
});

test('only known tables, columns and typed comparisons pass validation',()=>{
  for (const hash of [
    '#table=unknown', '#example=wrong', '#table=default&sort=__proto__', '#table=default&sort=files',
    '#table=default&where=total_bytes:ge:1.9', '#table=default&where=total_bytes:eq:9007199254740993',
    '#table=default&where=total_gib:le:Infinity', '#table=default&where=total_gib:le:1e400',
    '#table=default&where=total_bytes:eq:0%20OR%201=1', '#table=default&where=repo_id:eq:%0Dtest',
    '#table=default&where=repo_id:foo:one', '#table=default&where=files:contains:xyz',
    '#table=default&where=flash_attention:eq:no', '#table=default&where=toString:eq:yes',
    '#table=default&where=missing:eq:a', '#table=default&page=0', '#table=three_codes&page=2',
    '#table=default'+'&where=quant:eq:Q8'.repeat(7),
  ]) assert.throws(()=>fromHash(hash),hash);
  assert.throws(()=>tableFor('constructor'));
});

test('units preserve exact bounds and reject rounding',()=>{
  const laptop=fromHash('#table=default&where=total_bytes:le:12.5+GiB&where=context_tokens:eq:32K');
  assert.deepEqual(laptop.filters,[['total_bytes','le','13421772800'],['context_tokens','eq','32768']]);
  assert.deepEqual(fromHash('#table=apple_metal&where=upper_mib:le:12GiB').filters,[['upper_mib','le','12288']]);
  assert.deepEqual(fromHash('#table=default&where=total_bytes:le:6GB').filters,[['total_bytes','le','6000000000']]);
  assert.throws(()=>fromHash('#table=default&where=total_bytes:le:1.123GiB'));
  assert.throws(()=>fromHash('#table=default&where=total_bytes:le:1K'));
  assert.throws(()=>fromHash('#table=default&where=context_tokens:eq:32GB'));
  assert.throws(()=>fromHash('#table=apple_metal&where=upper_mib:eq:1GB'));
});

test('null and false remain distinct and null sorts last in both directions',()=>{
  assert.equal(predicate('empty','')(null),true);
  assert.equal(predicate('filled','')(false),true);
  assert.equal(predicate('eq',false)(null),false);
  assert.equal(predicate('ne',false)(null),false);
  assert.equal(predicate('eq',false)(false),true);
  assert.equal(predicate('contains','q4_k')('Q4_K_M'),true);
  assert.equal(predicate('contains','%')('Q4_K_M'),false);
  for(const desc of [true,false]){
    assert(compare(null,0,desc)>0);
    assert(compare(1,null,desc)<0);
  }
});

test('DuckDB quotes user data as literals and uses fixed revision and source paths',()=>{
  const state={table:'default',filters:[['repo_id','contains',"O'Brien %_"],['flash_attention','eq','false']],sort:'total_bytes'};
  const remote=sql(state), local=sql(state,true);
  assert(remote.includes(data.git+'/data/gguf.parquet'));
  assert(local.includes("read_parquet('data/gguf.parquet'"));
  assert(local.includes("lower('O''Brien %_')"));
  assert(local.includes('"flash_attention" = false'));
  assert(local.endsWith('ORDER BY "total_bytes" ASC NULLS LAST, file_row_number;'));
  assert(!local.includes('https:'));
});
