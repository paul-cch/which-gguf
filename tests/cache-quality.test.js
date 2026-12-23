'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {compare,MiB} = require('../docs/cache-vs-weights/quality.js');
const {models} = JSON.parse(fs.readFileSync(require.resolve('../docs/cache-vs-weights/quality.json')));
test('The closest setting meets the requested saving even at the exact byte boundary', () => {
  assert.equal(models.length,6);
  for (const model of models) {
    const rows = Object.values(model.profiles);
    assert.equal(rows.length,4);
    for (const [j,prefix] of ['all','1024','2048','4096'].entries()) {
      const stats = r => j ? r.bands[j-1] : r.all;
      for (const row of rows) {
        for (const need of [row.saved/MiB,(row.saved+1)/MiB]) {
          const result = compare(model,need,prefix);
          const allowed = rows.filter(r => r.saved >= need*MiB);
          if (!allowed.length) assert.equal(result.best,undefined);
          else {
            assert.ok(allowed.includes(result.best.p));
            assert.equal(result.best.stats.kl,Math.min(...allowed.map(r => stats(r).kl)));
          }
          for (const r of [result.base,...result.choices]) {
            assert.equal(r.stats.n,[7168,1024,2048,4096][j]);
            assert.equal(r.windows.length,8);
            assert.ok(Math.abs(r.windows.reduce((a,b) => a+b)/8-r.stats.kl) < 1e-12);
          }
        }
      }
    }
  }
});
test('Reject invalid input instead of making a recommendation', () => {
  for (const bad of [NaN,Infinity,-1,10000,'1',null]) {
    assert.throws(() => compare(models[0],bad,'all'),RangeError);
  }
  assert.throws(() => compare(models[0],10,'8192'),RangeError);
});
