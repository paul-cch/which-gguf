/* Integer-byte plans for one sequence, one text build and a matching vision file. */
const Vision = ((fit) => {
  const featured = 'unsloth/Qwen4-35B-A3B-GGUF';
  const fallback = 'repo=' + featured + '&quant=UD-Q3_K_XL&ctx=32768&memory=32&reserve=2&kv=f16&device=cpu';
  const sha = s => /^[a-f0-9]{64}$/.test(s);
  const number = n => Number.isSafeInteger(n) && n > 0;
  const validSource = p => fit.pathOK(p.repo) && p.repo.split('/').length === 2 &&
    /^[a-f0-9]{40}$/.test(p.revision) && fit.pathOK(p.path) && p.path.endsWith('.gguf') && sha(p.sha256);
  const validChoice = (key, tuple) => {
    if (!['0', '256', '512', '1024', '2048'].includes(key) || !Array.isArray(tuple) || tuple.length !== 3) return false;
    const [cap, total, ub] = tuple;
    return (key === '0' ? Number.isSafeInteger(cap) && (cap === -1 || cap > 0) : cap === Number(key)) &&
      number(total) && [128,512,1024,2048].includes(ub);
  };
  function catalog(index, data) {
    if (data.schema !== 1 || data.snapshot !== index.data.snapshot || !data.files?.length || !data.batches) {
      throw Error('Incompatible vision index');
    }
    const byRepo = new Map();
    for (const p of data.files) {
      if (!validSource(p) || !number(p.weight_bytes) || !number(p.bytes) || !number(p.width) ||
          !Array.isArray(p.text_repos) || !p.text_repos.length || !p.choices?.[0] ||
          Object.entries(p.choices).some(([k,t]) => !validChoice(k,t) || t[1] <= p.weight_bytes) ||
          !Object.entries(p.types).every(([k,n]) => /^[a-z0-9_]+$/.test(k) && number(n))) {
        throw Error('Invalid projector');
      }
      for (const repo of p.text_repos) {
        const source = index.repos.get(repo);
        if (!source || (repo === p.repo && source.revision !== p.revision)) throw Error('Unmatched snapshot');
        if (!byRepo.has(repo)) byRepo.set(repo,[]);
        const list = byRepo.get(repo);
        if (list.some(x => x.sha256 === p.sha256)) throw Error('Duplicate projector');
        list.push(p);
      }
    }
    for (const list of byRepo.values()) list.sort((a,b) => a.bytes - b.bytes || a.path.localeCompare(b.path));
    function decode(text) {
      const params = new URLSearchParams(text.replace(/^[?#]/, ''));
      const source = index.repos.get(params.get('repo'));
      const valid = source && byRepo.has(source.repo);
      const s = index.decode(valid ? text : fallback);
      if (s.device === 'gpu') {
        s.memory = fit.defaults.memory;
        s.reserve = fit.defaults.reserve;
      }
      s.device = 'cpu';
      s.pins = [];
      const list = byRepo.get(s.repo);
      const file = (valid && list.find(p => p.sha256 === params.get('vision'))) || list[0];
      s.vision = file.sha256;
      const cap = params.get('cap');
      s.cap = valid && Object.hasOwn(file.choices, cap) ? Number(cap) : 0;
      return s;
    }
    function selection(s) {
      const pair = index.keys.get(s.repo + ':' + s.quant);
      const files = byRepo.get(s.repo);
      const file = files?.find(p => p.sha256 === s.vision);
      if (!pair || !file) throw Error('Unmatched vision selection');
      return {...pair, file, files};
    }
    function plan(s) {
      const {build, file} = selection(s);
      const choice = file.choices[s.cap];
      if (!choice || !validChoice(String(s.cap),choice)) return null;
      const [limit, vision, ub] = choice;
      const normal = index.plan(build,s);
      if (!normal) return null;
      const text = ub === 128 ? [normal.state, normal.work] : data.batches[build.profile]?.[ub]?.[s.kv]?.[s.ctx];
      if (!text) return null;
      const [state, work] = text;
      if (!Number.isSafeInteger(state) || state < 0 || !number(work)) throw Error('Invalid text plan');
      const delta = state + work - normal.state - normal.work;
      const total = build.model_bytes + state + work + vision;
      if (delta < 0 || !number(total)) throw Error('Invalid allocation');
      return {
        limit, ub, batch:Math.max(512,ub), state, work, delta, vision, visionWork:vision-file.weight_bytes,
        text:normal.total, extra:vision+delta, total, spare:fit.available(s)-total, status:fit.memoryState(total,s),
        disk:fit.size(build)+file.bytes, nearLimit:limit > 0 && limit + 256 > s.ctx
      };
    }
    function command(s) {
      const {source, build, file} = selection(s);
      const p = plan(s);
      if (!p || !validSource(file) || !fit.contexts.includes(s.ctx) ||
          !fit.caches.includes(s.kv) || !Number.isSafeInteger(s.cap) || s.device !== 'cpu' ||
          !fit.pathOK(source.repo) || !/^[a-f0-9]{40}$/.test(source.revision) ||
          build.files.some(f => !fit.pathOK(f.path) || !f.path.endsWith('.gguf'))) {
        throw Error('Invalid command fields');
      }
      const dir = entry => 'gguf-' + entry.revision.slice(0,8);
      const download = (entry, paths) => 'hf download ' + entry.repo + ' ' + paths.join(' ') +
        ' --revision ' + entry.revision + ' --local-dir ' + dir(entry);
      const paths = build.files.map(f => f.path);
      const cmds = source.repo === file.repo && source.revision === file.revision ?
        [download(source,[...paths,file.path])] : [download(source,paths), download(file,[file.path])];
      const prompt = ' --image ./photo.jpg -p "Describe this image." -n 128 --single-turn';
      const flags = ' --fit off -ngl 0 --no-mmproj-offload -fa on -t 2 -tb 2 -c ' + s.ctx +
        ' -b ' + p.batch + ' -ub ' + p.ub + ' -ctk ' + s.kv + ' -ctv ' + s.kv +
        (s.cap ? ' --image-max-tokens ' + s.cap : '');
      cmds.push('llama-cli -m ' + dir(source) + '/' + paths[0] + ' --mmproj ' + dir(file) + '/' + file.path + flags + prompt);
      return cmds.join(' &&\n');
    }
    return {byRepo, data, decode, selection, plan, command};
  }
  function encode(s) { return fit.encode(s) + '&vision=' + s.vision + '&cap=' + s.cap; }
  function label(file) {
    const types = Object.entries(file.types).sort((a,b) => b[1]-a[1]);
    return types.filter(([name,bytes],i) => !i || (name !== 'f32' && bytes > file.bytes/10))
      .map(([name]) => name.toUpperCase()).join(' + ');
  }
  return {catalog, encode, label, featured};
})(typeof module === 'undefined' ? Fit : require('./engine.js'));
if (typeof module !== 'undefined') module.exports = Vision;
