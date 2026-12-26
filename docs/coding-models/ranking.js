/* Keep the public benchmark separate from the CPU plan and the user's settings. */
'use strict';

const Coding = (fit => {
  const snapshot = '497784eade9e6d78981d7e984f1685b213d29513';
  const base = 'https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/raw/' + snapshot + '/';
  const hashes = {
    'tb21.json': 'fac87f8a16fc71549137bfa121da353094520f486f760e62498708b9a525db70',
    'index.json': 'c02805af00b0202c05eef7edeac52488da96a31a862868162ca4f9ca7cc9ba83',
    'tb41.json': '9d16c2e5e2051bd7d23b45d43b46d3b9065b1a0adfd81883f3a641d8c955f699',
    'ple.json': 'b9fd67a7e6770d4ce8c32943f30886004e44a08b138fa1fff9ce614548a894ee',
    'speed.json': '813377598cc13ae0fcd57d1bb5aa8774f7f4ad2710b3ac1d462acfdf71633e7a',
    'results.json': '85aaaab7bf53a9762dd945f1c3c408ed460405d3bcaa784f3f477a4458f433fc',
    'ties.json': '0579ad28c00cf687fff57ac5a6e23116cc2da726b146b85b433967228a0b8292',
  };
  const labels = {index:'Combined', deepswe:'DeepSWE', tb21:'Terminal-Bench 2.1', tb41:'Terminal-Bench 4.1', ple:'PLE'};
  const coverage = ['complete','official','all'];
  const deepseek = 'ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF';
  const localTables = ['standalone','UD-IQ1_S','UD-IQ1_M'];

  async function load(name, signal) {
    if (!Object.hasOwn(hashes,name)) throw Error('Unknown score table');
    const response = await fetch(base + name, {
      signal, mode:'cors', credentials:'omit', referrerPolicy:'no-referrer'
    });
    if (!response.ok) throw Error('Score table unavailable');
    const data = await response.arrayBuffer();
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', data));
    if (Array.from(digest, n => n.toString(16).padStart(2,'0')).join('') !== hashes[name])
      throw Error('Score table digest mismatch');
    const json = JSON.parse(new TextDecoder().decode(data));
    return name === 'index.json' ? json : json.rows;
  }

  function checkBenchmark(row, metric, total, minimum) {
    const attempts = row[metric+'_attempts'];
    const counts = row[metric+'_attempt_scored'], results = row[metric+'_attempt_scores'];
    const graded = row[metric+'_graded_tasks'];
    if (row[metric+'_total'] !== total || !Number.isInteger(graded) || graded > total ||
        row[metric+'_unscored_tasks'] !== total - graded ||
        !Array.isArray(counts) || !Array.isArray(results) || counts.length !== 3 || results.length !== 3 ||
        counts[0] !== row[metric+'_scored'] || counts[0] < minimum || counts[0] > graded ||
        counts.some(n => !Number.isInteger(n) || n < 0 || n > total) ||
        counts.filter(n => n >= minimum).length !== attempts ||
        !Number.isFinite(results[0]) || (attempts === 1 && row[metric] !== results[0]))
      throw Error('Invalid coverage or attempt count');
  }

  function match(catalog, terminal, combined, unranked = []) {
    const scores = new Map(), byName = new Map(combined.map(row => [row.model,row]));
    const pending = new Map(unranked.map(row => [row.model,row]));
    if (byName.size !== combined.length || pending.size !== unranked.length ||
        unranked.some(row => byName.has(row.model))) throw Error('Duplicate score row');
    const name = text => text.replace(/, Pi\)$/,')');
    for (const test of terminal) {
      if (test.engine !== 'llama.cpp') continue;
      const row = byName.get(test.model);
      if (!row && test.tb21_status === 'queued' && test.tb21_score === null) continue;
      // Some completed terminal runs still lack an official combined score.
      // Only exclude runs the combined table explicitly lists as incomplete.
      const partial = pending.get(test.model);
      if (!row && partial?.status === 'incomplete' && test.harness === 'Pi' &&
          partial.deepswe_harness === test.harness && partial.tb21_scored === test.tb21_scored &&
          partial.tb21_attempt_scores?.[0] === test.tb21_score) continue;
      // Two publishers include the method in the leaderboard's quantization label.
      const gsq = test.repo === 'AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF' &&
        test.quant === 'GSQ-RCO IQ2_XXS_S';
      const nemo = test.repo === 'ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF' &&
        ['GSQ-RCO IQ3_S','GSQ-RCO IQ2_XXS'].includes(test.quant);
      const key = test.repo + ':' + (gsq || nemo ? test.quant.slice(8) : test.quant);
      if (!catalog.keys.has(key) || scores.has(key) || !row ||
          test.harness !== 'Pi' || test.tb21_status !== 'done' ||
          name(row.deepswe_model) !== name(test.deepswe_model) ||
          row.tb21_scored !== test.tb21_scored || row.deepswe_harness !== 'Pi' ||
          row.status !== 'official') throw Error('Benchmark row mismatch');
      checkBenchmark(row,'tb21',88,85);
      checkBenchmark(row,'deepswe',113,110);
      // The single-attempt table identifies the file. The index incorporates retries.
      if (row.tb21_attempt_scores[0] !== test.tb21_score) throw Error('First attempt mismatch');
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

  // Keep the original pairs. Filtering first would create comparisons the source never made.
  function paired(scores, tests) {
    const lookup = new Map([...scores].map(([key,row]) => [row.model,key]));
    const all = new Map(tests.map(t => [t.model,t]));
    if (all.size !== tests.length) throw Error('Duplicate paired result');
    for (const [model,key] of lookup) {
      const row = scores.get(key), test = all.get(model);
      if (!test || test.index !== row.index || test.base_model !== row.base_model ||
          test.rank !== row.rank || test.status !== row.status) throw Error('Paired model mismatch');
    }
    const result = new Map(scores);
    for (const [i,test] of tests.entries()) {
      if (test.rank !== i+1) throw Error('Unexpected rank');
      const p = test.vs_next_same_base;
      const next = tests.slice(i+1).find(t => t.base_model === test.base_model);
      if (!p && !next) continue;
      if (!next || p?.model !== next.model) throw Error('Unexpected paired run');
      const first = lookup.get(test.model), second = lookup.get(p.model);
      if (!first || !second) continue;
      const {diff,ci_low:low,ci_high:high,verdict} = p;
      if (![low,diff,high].every(Number.isFinite) || low < -100 || high > 100 ||
          low > diff || diff > high || high < 0 || p.provisional ||
          verdict !== (low > 0 ? 'ahead' : 'tied')) throw Error('Invalid paired interval');
      result.set(first,{...result.get(first),pair:{second,diff,low,high,verdict}});
    }
    return result;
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
            total !== 50 || t.tb41_graded_tasks !== scored || (t.tb41_status === 'done') !== (value !== null))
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
    return coverage === 'official' || (row.tb21_graded_tasks === 88 && row.deepswe_graded_tasks === 113);
  }

  async function retrieve(catalog, signal) {
    const [terminal,combined,tb41,ple,ties] = await Promise.all([
      load('tb21.json',signal), load('index.json',signal),
      load('tb41.json',signal).catch(() => null), load('ple.json',signal).catch(() => null),
      load('ties.json',signal).catch(() => null)
    ]);
    let scores = match(catalog, terminal, combined.rows, combined.unranked);
    for (const [metric,tests] of [['tb41',tb41],['ple',ple]]) {
      if (!tests) continue;
      try { scores = extend(scores,metric,tests); }
      catch { /* Keep independent verified scores. The missing tab is flagged in the UI. */ }
    }
    if (ties) {
      try { scores = paired(scores,ties); }
      catch { /* The individual scores remain useful without paired intervals. */ }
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
      table:select('table',localTables,''),
      metric,coverage:select('coverage',metric === 'ple' ? ['complete','all'] : coverage,
        metric === 'ple' || metric === 'tb41' ? 'complete' : 'official'),
      pair:catalog.keys.has(p.get('pair')) ? p.get('pair') : '',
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
    if (localTables.includes(s.table)) p.set('table',s.table);
    if (s.pair) p.set('pair',s.pair);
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

  // The download command puts both builds under the same revision directory.
  // Count a reusable file only when identity and the destination both match.
  function transfer(a,b) {
    const shared = a.source.repo === b.source.repo && a.source.revision === b.source.revision
      ? a.build.files.filter(f => b.build.files.some(g =>
          f.path === g.path && f.bytes === g.bytes && f.sha256 === g.sha256))
      : [];
    const saved = shared.reduce((n,f) => n + f.bytes,0);
    return {shared,saved,addA:fit.size(a.build)-saved,addB:fit.size(b.build)-saved,
      both:fit.size(a.build)+fit.size(b.build)-saved};
  }

  function canReuse({source,build}) {
    const table = build.files.at(-1);
    return source.repo === deepseek && source.revision === '02631ea947c2548e52b520d72a8fe63d43804bf5' &&
      ['IQ1_S','IQ1_M','IQ2_XXS'].includes(build.quant) && build.files.length === 6 &&
      table?.path === 'DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf' && build.ple === table.path &&
      table.bytes === 110595290720 &&
      table.sha256 === 'ddac0174e07f396ddf1933e651b6e595681cadee1bb8719179ccae79fd3c214a';
  }

  function download(item,s) {
    const {source,build} = item;
    if ((build.ple !== undefined || source.repo === deepseek) && !canReuse(item))
      throw Error('Invalid Engram table');
    if (!canReuse(item) || !s.table) return {build,bytes:fit.size(build)};
    // Share only the preset. Never put a user path in a link or the command.
    if (!localTables.includes(s.table)) throw Error('Unknown local table');
    const standalone = s.table === 'standalone';
    const local = {
      repo:'unsloth/DeepSeek-V4.1-Flash-1214-GGUF',
      revision:'d84dcdef7b153330554f89c54070152486b12b8f',
      path:standalone ? 'engram/DeepSeek-V4.1-Flash-1214-engram-IQ4_NL.gguf_file' :
        s.table+'/DeepSeek-V4.1-Flash-1214-'+s.table+'-00005-of-00005.gguf',
      bytes:110595290592,
      sha256:standalone ? '256e73f36ac06c9c8b72888e13665dada6b0fa4e563d5f63a2740a8e9eb724c2' :
        '64315411878314acf0910127e2c8693ad854d37517953218bf9570ac8bff5371'
    };
    const main = {...build,files:build.files.slice(0,-1)};
    return {build:main,bytes:fit.size(main),local};
  }

  function command(item,s) {
    const {source} = item;
    if (s.device !== 'cpu') throw Error('CPU plans only');
    const {build,local} = download(item,s);
    const pinned = fit.command(source,build,s,true);
    const base = 'gguf-' + source.revision.slice(0,8) + '/';
    const extra = canReuse(item) ? build.files.at(-1) : build.files.find(f => f.local_name);
    const first = '-m ' + base + build.files[0].path;
    const table = local ? ' --ple "$table"' : extra ? ' --ple ' + base + extra.path : '';
    const check = local ? "table='./" + local.path + "'\n" +
      "printf '%s  %s\\n' '" + local.sha256 + "' \"$table\" | sha256sum --check - &&\n" : '';
    return check + pinned.replace(first,first+table+' --offline --no-mmproj --fit off --repack -t 2 -tb 2');
  }
  return {labels,snapshot,base,hashes,load,match,paired,extend,eligible,retrieve,decode,encode,rank,transfer,canReuse,download,command};
})(typeof module === 'undefined' ? Fit : require('../engine.js'));

if (typeof module !== 'undefined') module.exports = Coding;
