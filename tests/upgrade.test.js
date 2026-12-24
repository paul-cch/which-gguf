const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {gunzipSync} = require('node:zlib');
const M = require('../docs/moe/plan.js');
const U = require('../docs/moe/ram-or-vram/compare.js');

const root = path.join(__dirname,'../docs/moe');
const catalog = M.index(JSON.parse(gunzipSync(fs.readFileSync(path.join(root,'plans.json.gz')))));
const result = U.compare(catalog,U.base);

test('the 8 GiB example agrees with the independent Parquet export, including missing fits and zero requests', () => {
  assert.equal(U.csv(result,U.base),fs.readFileSync(path.join(root,'ram-or-vram/example.csv'),'utf8'));
  assert.deepEqual(result.totals,{
    now:{fit:163,names:13,added:0,larger:0,large:109},
    ram:{fit:246,names:20,added:83,larger:0,large:162},
    vram:{fit:163,names:13,added:0,larger:117,large:132},
  });
  assert.deepEqual([result.planned,result.under,result.misleading,result.overRam,result.overVram],
    [614,269,106,106,0]);
  assert.equal(U.filter(result.rows,'changed','').length,200);
  assert.equal(U.filter(result.rows,'sum','').length,106);
  const [ink]=U.filter(result.rows,'ram','Inkling 2 IQ4_XS');
  assert.equal(ink.now,null);
  assert.equal(ink.vram,null);
  assert.equal(ink.ram.mib,4096);
  assert.equal(ink.ram.ram,15115240576);
  const [oss]=U.filter(result.rows,'cache','unsloth gpt-oss-20b Q8_0');
  assert.equal(oss.now.mib,5120);
  assert.equal(oss.vram.mib,8192);
  assert.equal(oss.vram.gpu-oss.now.gpu,3212265600);
});

test('the more useful upgrade can switch, and context limits stay distinct from budget failures', () => {
  const other=U.compare(catalog,U.presets.small);
  assert.deepEqual(U.scenarios.map(k=>other.totals[k].fit),[226,267,296]);
  const f16=U.compare(catalog,U.presets.long);
  const q8=U.compare(catalog,{...U.presets.long,kv:'q8_0'});
  assert.equal(f16.planned,598);
  assert.equal(U.filter(f16.rows,'missing','').length,16);
  assert.equal(U.filter(f16.rows,'over','').some(r=>!r.ref),false);
  assert.deepEqual([f16.totals.now.fit,q8.totals.now.fit],[141,163]);
  assert.deepEqual(f16.rows.filter(r=>r.vram).map(r=>r.file.id),q8.rows.filter(r=>r.now).map(r=>r.file.id));
});

test('links preserve each budget, the selected build and the planner’s exact cache choice', () => {
  const settings={...U.base,ram:14.25,vram:6.5,add:8,kv:'q4_0'};
  const data=U.compare(catalog,settings);
  for (const row of data.rows) {
    const pick=row.file.id;
    assert.deepEqual(U.parse(catalog,U.encode(settings,'all',pick)),{settings,view:'all',pick,invalid:false});
    for (const k of U.scenarios) {
      const hash=U.planner(row,data.budgets[k]).split('#')[1];
      const {state,invalid}=M.parse(catalog,hash);
      assert.deepEqual(invalid,[]);
      assert.equal(M.key(state),pick);
      assert.deepEqual(M.lookup(row.file,state).best,row[k]);
    }
  }
});

test('invalid links fall back as a unit and a missing cache request stays distinct from a zero request', () => {
  for (const hash of ['#vram=0&ram=Infinity','#ram=-1','#ctx=32769','#vram=4093','#add=3','#kv=q3',
                      '#pick=unknown','#view=missing%3B','#ram=']) {
    const item=U.parse(catalog,hash);
    assert.ok(item.invalid);
    assert.deepEqual(item.settings,U.base);
  }
  const empty=U.compare(catalog,{...U.base,vram:0,ram:0});
  assert.equal(empty.totals.now.fit,0);
  assert.equal(U.filter(empty.rows,'over','').length,614);
  const row=U.filter(result.rows,'ram','Inkling IQ4_XS')[0];
  const exact={...U.base,vram:row.ref.gpu/M.GiB,ram:row.ref.ram/M.GiB};
  const only=s=>U.compare(catalog,s).rows.find(r=>r.file===row.file);
  assert.equal(only(exact).now.mib,0);
  for (const k of ['ram','vram']) assert.equal(only({...exact,[k]:exact[k]-1/M.GiB}).now,null);
});
