/* Keep the public benchmark separate from the CPU plan and the user's settings. */
'use strict';

const Coding = (fit => {
  const snapshot = '14e1cde3c9543cfb0d2be61bc378939a9a8b7964';
  const base = 'https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/raw/' + snapshot + '/';
  const hashes = {
    'tb21.json': '1bf8be570fe34eff7d3c96544a02343cefb65228acf9b15aa141bd6873d8216f',
    'index.json': '2a047dc63fc82dd88195bece6725e195b3112c1cccfb4dac4b29b0ac11d0e1c8',
    'tb41.json': 'c3c2fadf1f00055f0d8001212a890c5b88c553b26292ce9aff8e85b0bffb8a90',
    'ple.json': '2bc17f025c430165442a170680d294a21530a494a79b257bcb986b61e6b4b63f',
  };
  const labels = {index:'Combined', deepswe:'DeepSWE', tb21:'Terminal-Bench 2.1', tb41:'Terminal-Bench 4.1', ple:'PLE'};
  const coverage = ['complete','official','all'];

  async function load(name, signal) {
    const response = await fetch(base + name, {
      signal, mode:'cors', credentials:'omit', referrerPolicy:'no-referrer'
    });
    if (!response.ok) throw Error('Score table unavailable');
    const data = await response.arrayBuffer();
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', data));
    if (Array.from(digest, n => n.toString(16).padStart(2,'0')).join('') !== hashes[name])
      throw Error('Score table digest mismatch');
    return JSON.parse(new TextDecoder().decode(data)).rows;
  }

  function match(catalog, terminal, combined) {
    const scores = new Map(), byName = new Map(combined.map(row => [row.model,row]));
    if (byName.size !== combined.length) throw Error('Duplicate score row');
    // The DeepSWE display label in index.json can add a Pi suffix.
    const name = text => text.replace(/, Pi\)$/,')');
    for (const test of terminal) {
      if (test.engine !== 'llama.cpp') continue;
      const key = test.repo + ':' + test.quant;
      const row = byName.get(test.model);
      if (!catalog.keys.has(key) || scores.has(key) || !row ||
          test.harness !== 'Pi' || test.tb21_status !== 'done' ||
          name(row.deepswe_model) !== name(test.deepswe_model) || row.tb21 !== test.tb21_score ||
          row.tb21_total !== 88 || row.deepswe_total !== 113 ||
          row.tb21_scored !== test.tb21_scored || ![87,88].includes(row.tb21_scored) ||
          row.deepswe_scored !== 113 || (row.status === 'official' && row.deepswe_harness !== 'Pi') || !['official','provisional'].includes(row.status))
        throw Error('Benchmark row mismatch');
      for (const k of ['index','deepswe','tb21']) {
        const [lo,mid,hi] = [row[k+'_ci_low'],row[k],row[k+'_ci_high']];
        if (![lo,mid,hi].every(Number.isFinite) || !(0 <= lo && lo <= mid && mid <= hi && hi <= 100))
          throw Error('Invalid score or interval');
      }
      scores.set(key,{...row,serving:test.serving});
    }
    if (scores.size !== catalog.keys.size) throw Error('Incomplete mapping');
    return scores;
  }

  // Match the exact scored model label. In particular, "max" and "default"
  // can refer to the same GGUF with different reasoning settings.
  function extend(scores, metric, tests) {
    if (!['tb41','ple'].includes(metric)) throw Error('Unknown evaluation');
    const lookup = new Map(tests.map(t => [t.model,t]));
    if (lookup.size !== tests.length) throw Error('Duplicate evaluation');
    const result = new Map(scores);
    for (const [key,row] of scores) {
      const t = lookup.get(row.model);
      if (!t) continue;
      const scored = t[metric+'_scored'], total = t[metric+'_total'];
      const value = t[metric+'_score'];
      if (metric === 'tb41') {
        if (t.engine !== 'llama.cpp' || t.harness !== 'Pi' || key !== t.repo + ':' + t.quant ||
            total !== 50 || (t.tb41_status === 'done') !== (value !== null))
          throw Error('Wrong Terminal-Bench run');
      } else if (t.ple_run !== 'ple-' + key.replace('/','-').replace(':','-') || total !== 29) {
        throw Error('Wrong PLE run');
      }
      if (value === null) continue;
      const lo = t[metric+'_ci_low'], hi = t[metric+'_ci_high'];
      if (![lo,value,hi].every(Number.isFinite) || !(0 <= lo && lo <= value && value <= hi && hi <= 100) ||
          !Number.isInteger(scored) || scored < total - 2 || scored > total)
        throw Error('Invalid evaluation score');
      const entry = {...row, [metric]:value, [metric+'_ci_low']:lo, [metric+'_ci_high']:hi,
        [metric+'_scored']:scored, [metric+'_total']:total};
      if (metric === 'tb41') {
        const {tb41_scored_r1:first, tb41_scored_r2:second, tb41_r2_running:running} = t;
        if (![first,second].every(Number.isInteger) || first < 48 || first > scored ||
            second < 0 || second > scored || typeof running !== 'boolean' ||
            ![1,2].includes(t.tb41_attempts) || (t.tb41_attempts === 1 && (second || running)))
          throw Error('Invalid attempt counts');
        Object.assign(entry,{first,second,running});
      }
      result.set(key,entry);
    }
    return result;
  }

  function eligible(row, metric, coverage) {
    if (!Number.isFinite(row[metric])) return false;
    if (coverage === 'all') return true;
    if (metric === 'ple') return row.ple_scored === 29;
    if (metric === 'tb41')
      return !row.running && (coverage === 'official' || row.tb41_scored === 50);
    return row.status === 'official' && (coverage === 'official' || row.tb21_scored === 88);
  }

  async function retrieve(catalog, signal) {
    const [terminal,combined,tb41,ple] = await Promise.all([
      load('tb21.json',signal), load('index.json',signal),
      load('tb41.json',signal).catch(() => null), load('ple.json',signal).catch(() => null)
    ]);
    let scores = match(catalog, terminal, combined);
    for (const [metric,tests] of [['tb41',tb41],['ple',ple]]) {
      if (!tests) continue;
      try { scores = extend(scores,metric,tests); }
      catch { /* Keep independent verified scores. The missing tab is flagged in the UI. */ }
    }
    return scores;
  }

  function decode(text, catalog) {
    const p = new URLSearchParams(text.replace(/^[?#]/,''));
    const memory = fit.parseNum(p.get('memory'),32,1,2048);
    const reserve = fit.parseNum(p.get('reserve'),fit.reserveFor('cpu',memory),0,memory-0.25);
    const select = (name,options,defaultValue) => options.includes(p.get(name)) ? p.get(name) : defaultValue;
    const metric = select('metric',Object.keys(labels),'index');
    return {
      memory,reserve,device:'cpu',
      kv:select('kv',fit.caches,'f16'),
      ctx:Number(select('ctx',fit.contexts.map(String),'32768')),
      metric,coverage:select('coverage',metric === 'ple' ? ['complete','all'] : coverage,'complete'),
      common:p.get('common')==='1',
      showAll:p.get('all')==='1',
      frontier:p.get('frontier')==='1',
      focus:catalog.keys.has(p.get('pick')) ? p.get('pick') : '',
      query:(p.get('q') || '').slice(0,70)
    };
  }

  function encode(s) {
    const p = new URLSearchParams();
    for (const key of ['memory','reserve','ctx','kv','metric','coverage']) p.set(key,s[key]);
    if (s.showAll) p.set('all','1');
    if (s.frontier) p.set('frontier','1');
    if (s.common) p.set('common','1');
    if (s.focus) p.set('pick',s.focus);
    if (s.query) p.set('q',s.query);
    return p.toString().replaceAll('%2F','/').replaceAll('%3A',':');
  }

  function rank(catalog, scores, s) {
    const norm = t => t.toLowerCase().replace(/[-_ /.:]/g,'');
    const terms = s.query.trim().split(/\s+/).map(norm);
    const options = [];
    for (const [key, {source,build}] of catalog.keys) {
      const row = scores?.get(key);
      if (scores && (!row || !eligible(row,s.metric,s.coverage))) continue;
      if (scores && s.common && !['index','tb41','ple'].every(m => eligible(row,m,'complete'))) continue;
      const name = norm(key + ' ' + source.name);
      if (!terms.every(s => name.includes(s))) continue;
      const plan = catalog.plan(build,s);
      if (!plan) continue;
      options.push({key,source,build,row,...plan,points:row?.[s.metric] ?? 0});
    }
    // With no score table, only compare memory. Do not assign a quality rank.
    const byRAM = (a,b) => a.total - b.total || b.points - a.points || a.key.localeCompare(b.key);
    options.sort(byRAM);
    const nearest = options[0];
    let best = -Infinity;
    for (const item of options) {
      item.frontier = item.points > best;
      best = Math.max(best,item.points);
    }
    options.sort((a,b) => b.points - a.points || byRAM(a,b));
    const fits = options.filter(x => x.spare >= 0);
    const filtered = options.filter(x => !scores || !s.frontier || x.frontier);
    const visible = s.showAll ? filtered : filtered.filter(x => x.spare >= 0);
    const pick = visible.find(x => x.key === s.focus) || fits[0] || nearest;
    const maximum = fits[0];
    return {options,visible,fits,pick,nearest,maximum};
  }

  function command(item,s) {
    const {source,build} = item;
    if (s.device !== 'cpu') throw Error('CPU plans only');
    const pinned = fit.command(source,build,s,true);
    const base = 'gguf-' + source.revision.slice(0,8) + '/';
    const extra = build.files.find(f => f.local_name);
    const first = '-m ' + base + build.files[0].path;
    const table = extra ? ' --ple ' + base + extra.path : '';
    return pinned.replace(first,first+table+' --offline --no-mmproj --fit off --repack -t 2 -tb 2');
  }
  return {labels,snapshot,base,hashes,match,extend,eligible,retrieve,decode,encode,rank,command};
})(typeof module === 'undefined' ? Fit : require('../engine.js'));

if (typeof module !== 'undefined') module.exports = Coding;
