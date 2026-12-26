// Optional integration test after npm ci. Compare with the original Parquet files.
import { readFile } from 'node:fs/promises';
import { strict as assert } from 'node:assert';
import { open, select } from './reader.mjs';
import '../../docs/data/catalog.js';

const { tables }=globalThis.GGUF_DATA;
const { presets, clean, sql, pageSize }=globalThis.TableQuery;
const emit = process.argv.includes('--json');
let tested=0;
for (const meta of tables) {
  const b=await readFile(new URL('../../'+meta.path,import.meta.url));
  const file=b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
  const db=open(meta,file);
  const state={table:meta.id,filters:[]};
  const cases=[
    state,
    {...state,page:Math.ceil(meta.rows/pageSize)},
    ...presets.filter(p=>p.table===meta.id),
  ];
  if(meta.id==='tensor_layouts'){
    cases.push({
      ...state, filters:[['storage_type','eq','IQ3_XXS'], ['repo_id','contains','flash-1214'],
        ['quant','eq','UD-Q3_K_XL'],['tensor_name','contains','exps']], sort:'tensor_name',desc:true,
    });
  }
  if(meta.id==='default'){
    cases.push(
      {...state, filters:[['total_gib','lt','6.75'], ['flash_attention','eq','true']],sort:'model'},
      {...state, filters:[['model','contains',"O'Brien %_; SELECT 123"]]},
      {...state, filters:[['quant','eq','Q4_K_M']],sort:'total_bytes',page:2}
    );
  }
  if(meta.id==='kv_choices'){
    cases.push({...state, filters:[['f16_correct','empty',''],['q8_vs_f16','ne','lost']], sort:'q4_0_correct', desc:true});
  }
  if(meta.id==='kv_choices_mixed'){
    cases.push({...state, filters:[['q8k_q4v_correct','empty',''],['q4k_q8v_vs_q8k_q4v','eq','same']], sort:'q4k_q8v_mib', desc:true});
    const swap=clean(presets.find(p=>p.id==='keys'));
    const result=await select(db,swap,true);
    assert.equal(result.total,510);
    const rows=(await result.blob.text()).trim().split('\n').map(s=>JSON.parse(s));
    assert.equal(rows.filter(r=>r.q4k_q8v_vs_q8k_q4v==='gained').length,221);
    assert.equal(rows.filter(r=>r.q4k_q8v_vs_q8k_q4v==='lost').length,289);
    assert(rows.every(r=>r.q8k_q4v_mib===9.75&&r.q4k_q8v_mib===9.75&&r.q8k_q4v_correct!==r.q4k_q8v_correct));
  }
  if(meta.id==='coding_offload'){
    const swap=clean(presets.find(p=>p.id==='kvram'));
    const result=await select(db,swap,true);
    assert.equal(result.total,2);
    const rows=(await result.blob.text()).trim().split('\n').map(s=>JSON.parse(s));
    assert.deepEqual(rows.map(r=>[r.no_kv_offload,r.gpu_bytes,r.host_bytes]),[
      [false,9284583424,1172800512], [true,3501422080,7078380544]
    ]);
    assert.equal(rows[1].gpu_context_bytes,0);
    assert.equal(rows[0].gpu_context_bytes,rows[1].host_context_bytes);
  }
  if(meta.id==='coding_cache') cases.push({...state,filters:[['repo_id','contains','inkling']]});
  if(meta.id==='gguf_files') cases.push({...state,filters:[['trending_rank','filled','']],sort:'trending_rank'});
  for(const sample of cases){
    const query=clean(sample);
    const result=await select(db,query);
    assert(result.rows.length<=pageSize);
    if(!query.filters.length) assert.equal(result.total,meta.rows);
    if(!query.filters.length && !query.sort && query.page===result.pages) {
      assert.equal(result.rows.at(-1).index,meta.rows-1);
    }
    const report={state:query,query:sql(query,true),result};
    if(sample.id){
      const exported=await select(db,query,true);
      report.download=(await exported.blob.text()).trim().split('\n').map(s=>JSON.parse(s));
      assert.equal(report.download.length,result.total);
      assert.deepEqual(report.download.slice(0,pageSize),result.rows.map(r=>r.values));
    }
    if(emit) console.log(JSON.stringify(report));
    tested++;
  }
}
console.error('Checked',tested,'queries across',tables.length,'tables');
