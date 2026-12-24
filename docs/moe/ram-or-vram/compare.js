/* The same pinned single-GPU plans as the main calculator, with one budget changed at a time. */
const Upgrade = (M => {
  'use strict';
  const base = {vram:7,ram:13,add:4,ctx:32768,kv:'f16'};
  const steps = [1,2,4,8,12,16,24,32,64];
  const scenarios = ['now','ram','vram'];
  const views = ['changed','ram','vram','cache','fits','sum','over','missing','all'];
  const presets = {
    desktop:base,
    small:{...base,vram:3,ram:20},
    long:{...base,vram:5,ctx:65536},
  };
  const clean = s => s.toLowerCase().replace(/[^a-z0-9]+/g,'');
  const valid = s => [s.ram,s.vram].every(n=>M.budgetOK(n) && n+s.add<=4096) &&
    M.types.includes(s.kv) && M.contexts.includes(s.ctx) && steps.includes(s.add);
  function parse(catalog,hash) {
    const params = new URLSearchParams(hash.replace(/^[#?]/,''));
    const s = {...base};
    for (const k of Object.keys(base)) {
      if (!params.has(k)) continue;
      const str = params.get(k);
      s[k] = k === 'kv' ? str : /^(0|[1-9]\d*)(\.\d+)?(e[-+]?\d+)?$/i.test(str) ? Number(str) : NaN;
    }
    const pick = params.get('pick') || '';
    const view = params.get('view') || (pick ? 'all' : 'changed');
    if (!valid(s) || !views.includes(view) || (pick && !catalog.files.has(pick))) {
      return {settings:{...base},view:'changed',pick:'',invalid:true};
    }
    return {settings:s,view,pick,invalid:false};
  }
  function encode(s,view,pick) {
    const params = new URLSearchParams();
    for (const k of Object.keys(base)) params.set(k,s[k]);
    if (view) params.set('view',view);
    if (pick) params.set('pick',pick);
    return '#' + params.toString().replaceAll('%2F','/');
  }
  function compare(catalog,s) {
    if (!valid(s)) throw Error('Check memory settings.');
    const now = {vram:s.vram,ram:s.ram,ctx:s.ctx,kv:s.kv,cache:'auto'};
    const budgets = {now,ram:{...now,ram:s.ram+s.add},vram:{...now,vram:s.vram+s.add}};
    const rows = [];
    let planned = 0, under = 0;
    for (const file of catalog.files.values()) {
      const current = M.lookup(file,now);
      const ref = current.rows.find(p=>p.mib===0);
      if (current.rows.length && !ref) throw Error('Missing zero-cache reference.');
      const item = {file,ref,now:current.best,ram:M.lookup(file,budgets.ram).best,
        vram:M.lookup(file,budgets.vram).best};
      item.newRam = !item.now && !!item.ram;
      item.newVram = !item.now && !!item.vram;
      item.moreRam = !!item.now && item.ram.mib>item.now.mib;
      item.moreVram = !!item.now && item.vram.mib>item.now.mib;
      item.changed = item.newRam || item.newVram || item.moreRam || item.moreVram;
      item.withinSum = !!ref && file.build.bytes<=Math.floor(now.vram*M.GiB)+Math.floor(now.ram*M.GiB);
      if (item.withinSum) under++;
      if (ref) planned++;
      rows.push(item);
    }
    const totals = {};
    for (const k of scenarios) {
      const fit = rows.filter(r=>r[k]);
      const names = new Set(fit.map(r=>r.file.source.name));
      const larger = fit.filter(r=>r.now && r[k].mib>r.now.mib);
      totals[k] = {fit:fit.length,names:names.size,added:fit.filter(r=>!r.now).length,
        larger:larger.length,large:fit.filter(r=>r[k].mib>=4096).length};
    }
    const over = rows.filter(r=>r.withinSum && !r.now);
    return {budgets,rows,totals,planned,under,misleading:over.length,
      overRam:over.filter(r=>r.ref.free<0).length,overVram:over.filter(r=>r.ref.spare<0).length};
  }
  function filter(rows,view,query) {
    const words = query.slice(0,200).split(/\s+/).map(clean).filter(Boolean);
    return rows.filter(r=>{
      const match = {changed:r.changed,ram:r.newRam,vram:r.newVram,cache:r.moreVram||r.moreRam,
        fits:r.now,sum:r.withinSum&&!r.now,over:r.ref&&!r.now&&!r.ram&&!r.vram,
        missing:!r.ref,all:true};
      if (!match[view]) return false;
      const label = clean(r.file.source.name+r.file.id+r.file.build.files[0].path);
      return words.every(w=>label.includes(w));
    }).sort((a,b)=>(view==='changed' ? Number(!!a.now)-Number(!!b.now) : 0) ||
      a.file.build.bytes-b.file.build.bytes || (a.file.id<b.file.id ? -1 : a.file.id>b.file.id ? 1 : 0));
  }
  function planner(row,budget) {
    return '../index.html'+M.encode({...budget,repo:row.file.source.repo,quant:row.file.build.quant});
  }
  function csv(result,s) {
    const header = ['repo_id','quant','revision','file_bytes','context_tokens','kv','vram_gib','ram_gib','add_gib',
      'zero_device_bytes','zero_host_bytes'];
    for (const k of scenarios) {
      for (const label of ['requested_mib','device_bytes','host_bytes']) header.push(k+'_'+label);
    }
    const output = [header.join(',')];
    for (const row of result.rows) {
      // Only validated catalog IDs and typed settings. Neither URL text nor searches enter a cell.
      const {source,build} = row.file;
      const fields = [source.repo,build.quant,source.revision,build.bytes,s.ctx,s.kv,s.vram,s.ram,s.add,
        row.ref?.gpu,row.ref?.ram];
      for (const k of scenarios) fields.push(row[k]?.mib,row[k]?.gpu,row[k]?.ram);
      output.push(fields.join(','));
    }
    return output.join('\n')+'\n';
  }
  return {base,steps,scenarios,views,presets,valid,parse,encode,compare,filter,planner,csv};
})(typeof module !== 'undefined' ? require('../plan.js') : MoeFit);
if (typeof module !== 'undefined') module.exports = Upgrade;
