/* Parse user input without sending search terms, credentials or arbitrary URLs. */
const GGUFInput = (() => {
  const block = 1024 * 1024;
  const maxParts = 32;
  const partPattern = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/i;
  const safePath = name => typeof name === 'string' && name.length <= 512 &&
    name.split('/').every(part => /^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$/.test(part));
  const sizeOK = n => Number.isSafeInteger(n) && n >= 24 && n < 2**40;
  const validRepo = name => safePath(name) && name.split('/').length === 2 &&
    !/^(?:spaces|datasets|buckets)\//i.test(name);
  const error = message => { throw new Error(message); };
  function parseLink(input) {
    const raw = input.trim();
    const bad = 'Paste a public Hugging Face model link, a GGUF file link or owner/repository.';
    if (raw.length>4096 || /[\x00-\x1f\x7f]/.test(raw)) error(bad);
    if (validRepo(raw)) return {repo:raw, revision:'main', path:''};
    if (raw.startsWith('hf://')) {
      const parts = raw.slice(5).replace(/^models\//,'').replace(/\/$/,'').split('/');
      const [owner, model, ...rest] = parts;
      const match = /^([^@]+)(?:@(main|[a-f0-9]{40}))?$/.exec(model || '');
      const repo = owner + '/' + match?.[1];
      const path = rest.join('/');
      if (!match || !validRepo(repo) || /^models\//i.test(repo) ||
          (rest.length && (!safePath(path) || !/\.gguf$/i.test(path)))) error(bad);
      return {repo,revision:match[2] || 'main',path};
    }
    const address=raw.split(/[?#]/,1)[0];
    if (address.includes('\\') || /\/(?:\.|%2e){1,2}(?:\/|$)/i.test(address)) error(bad);
    let u;
    try { u = new URL(raw); } catch { error(bad); }
    if (!['huggingface.co','hf.co','www.huggingface.co'].includes(u.hostname) ||
        u.protocol !== 'https:' || u.port || u.username || u.password) error(bad);
    let path;
    try { path = decodeURIComponent(u.pathname.slice(1).replace(/\/$/, '')); } catch { error(bad); }
    if (!safePath(path)) error(bad);
    const [owner, model, route, revision, ...rest] = path.split('/');
    const repo = owner + '/' + model;
    if (!model || !validRepo(repo)) error(bad);
    if (!route) return {repo, revision:'main', path:''};
    if (route === 'tree' && revision) {
      const folder = rest.join('/');
      return folder ? {repo,revision,path:'',folder} : {repo,revision,path:''};
    }
    if (!['resolve','blob'].includes(route) || !revision || !/\.gguf$/i.test(rest.at(-1) || '')) error(bad);
    return {repo, revision, path:rest.join('/')};
  }
  function publicURL(query) {
    const {repo,revision,path,folder} = query;
    const root = 'https://huggingface.co/' + repo;
    return path ? root + '/blob/' + revision + '/' + path :
      root + '/tree/' + revision + (folder ? '/' + folder : '');
  }
  function parts(name) {
    const match = name.match(partPattern);
    if (!match) return [name];
    const count = Number(match[3]);
    if (count < 1 || count > maxParts || Number(match[2]) < 1 || Number(match[2]) > count) {
      error('Use a complete GGUF with no more than 32 parts.');
    }
    return Array.from({length:count}, (_,i) =>
      match[1] + '-' + String(i+1).padStart(5,'0') + '-of-' + match[3] + name.slice(-5));
  }
  function localFiles(files) {
    if (!files.length || files.length > maxParts ||
        files.some(f => !/\.gguf$/i.test(f.name) || !sizeOK(f.size))) {
      error('Choose one GGUF file or up to 32 numbered parts of one model.');
    }
    const group = parts(files[0].name);
    const byName = new Map(files.map(f => [f.name, f]));
    if (group.length !== files.length || group.some(name => !byName.has(name))) {
      error('Select all numbered parts together. Check for missing parts or unrelated files.');
    }
    return group.map(name => byName.get(name));
  }
  function manifest(info, query) {
    if (!validRepo(info.id) || info.id.toLowerCase() !== query.repo.toLowerCase() ||
        !/^[0-9a-f]{40}$/.test(info.sha) || info.private || info.gated ||
        !Array.isArray(info.siblings)) error('Choose a public, ungated model repository.');
    if (/^[0-9a-f]{40}$/i.test(query.revision) && info.sha !== query.revision.toLowerCase()) {
      error('The Hub returned a different revision. Check the original link.');
    }
    const sizes = new Map();
    // Keep full models named e.g. Family-Q4_K_M-MTP.gguf. A draft sidecar
    // usually starts with mtp- or lives in an MTP/ directory. The worker
    // inspects the actual directory before reporting an embedded block.
    const sidecar = /mmproj|projector|vocoder|imatrix|(?:^|[/_.-])draft(?:[/_.-]|$)|(?:^|\/)(?:mtp|dflash2?|dspark|eagle3)(?:[/_.-]|$)/i;
    for (const f of info.siblings) {
      if (safePath(f.rfilename) && /\.gguf$/i.test(f.rfilename) && sizeOK(f.size) &&
          !sidecar.test(f.rfilename)) sizes.set(f.rfilename, f.size);
    }
    const groups = new Map();
    for (const path of sizes.keys()) {
      if (query.path && query.path !== path) continue;
      if (query.folder && !path.startsWith(query.folder + '/')) continue;
      const shard = path.match(partPattern);
      if (!query.path && shard && Number(shard[2]) !== 1) continue;
      let group;
      try { group = parts(path); } catch { continue; }
      if (!group.every(file => sizes.has(file))) continue;
      const files = group.map(path => ({path, bytes:sizes.get(path)}));
      groups.set(group[0],{repo:info.id,revision:info.sha,files});
    }
    if (!groups.size) error('No complete text GGUF found at this revision. Try the repository link or select the files locally.');
    return [...groups.values()];
  }
  function remoteBudget(parts) {
    return parts.map((p,i) => Math.min(p.bytes, i === 0 ? 20 * block : block / 4));
  }
  async function limitedBody(response, limit) {
    if (Number(response.headers.get('content-length')) > limit || !response.body) {
      await response.body?.cancel();
      error('The reply exceeds the size limit. Try local files.');
    }
    const reader = response.body.getReader();
    const bytes = new Uint8Array(limit);
    let length = 0;
    try {
      for (;;) {
        const {value,done} = await reader.read();
        if (done) return bytes.subarray(0,length);
        if (length + value.length > limit) error('The reply exceeds the size limit. Try local files.');
        bytes.set(value,length);
        length += value.length;
      }
    } finally { await reader.cancel().catch(() => {}); }
  }
  async function fetchManifest(query, signal) {
    if (!validRepo(query.repo) || !safePath(query.revision) || query.revision.includes('/')) error('Invalid repository or revision.');
    const url = 'https://huggingface.co/api/models/' + query.repo + '/revision/' + query.revision + '?blobs=true';
    const r = await fetch(url,{signal,credentials:'omit',referrerPolicy:'no-referrer'});
    if (!r.ok) error('The Hub could not open this public repository or revision (HTTP ' + r.status + ').');
    const data = await limitedBody(r,4*block);
    return manifest(JSON.parse(new TextDecoder().decode(data)),query);
  }
  async function prefix(build, i, signal) {
    const {path,bytes} = build.files[i];
    const end = remoteBudget(build.files)[i] - 1;
    if (!validRepo(build.repo) || !/^[a-f0-9]{40}$/.test(build.revision) ||
        !safePath(path) || !sizeOK(bytes) || !/\.gguf$/i.test(path)) error('Invalid file details.');
    const url = 'https://huggingface.co/' + build.repo + '/resolve/' + build.revision + '/' + path;
    const r = await fetch(url,{headers:{Range:'bytes=0-' + end},signal,credentials:'omit',referrerPolicy:'no-referrer'});
    if (r.status !== 206 || r.headers.get('content-range') !== 'bytes 0-' + end + '/' + bytes) {
      await r.body?.cancel();
      error('The host did not return the requested byte range. Try the local file option.');
    }
    const data = await limitedBody(r,end+1);
    if (data.length !== end+1) error('The file header was cut short. Try again or use a local file.');
    return data.buffer;
  }
  async function matchingWeights(parts, registry) {
    // Nothing about the input is sent to a service. A length alone is insufficient.
    const identity = parts.map(p => p.size).join('-');
    const candidates = registry?.[identity];
    if (!candidates || !globalThis.crypto?.subtle) return null;
    for (const [browser,linux,headers] of candidates) {
      if (headers.length !== parts.length) continue;
      let ok = true;
      for (const [i,[length,expected]] of headers.entries()) {
        if (length < 24 || parts[i].bytes.byteLength < length) { ok=false; break; }
        const digest = await crypto.subtle.digest('SHA-256',new Uint8Array(parts[i].bytes,0,length));
        const hex = Array.from(new Uint8Array(digest),n => n.toString(16).padStart(2,'0')).join('');
        if (hex !== expected) { ok=false; break; }
      }
      if (ok) return {browser,linux};
    }
    return null;
  }
  const formats = ['f16','q8_0','q4_0'];
  const cachePairs = [...formats,'q5_1',...formats.flatMap(k => formats.filter(v => v !== k).map(v => k + ':' + v)),'q8_0:q5_1'];
  function deviceCommand(model, selected, extension = false, range = false, pick = false) {
    const {ctx,kv} = selected;
    if (!Number.isInteger(model.layers) || model.layers < 1 || model.layers > 999 ||
        !Number.isInteger(ctx) || ctx < 512 || ctx > 1048576 || ctx%256 ||
        !cachePairs.includes(kv) || !model.plans.some(p => p.ctx === ctx && p.kv === kv)) {
      error('Choose a supported context and cache first.');
    }
    const start = extension ? 'hf gguf fit' : 'python3 -I which-gguf-device.pyz';
    const middle = Math.floor(model.layers/2);
    const sweep = range ? '0..' + Math.min(128,model.layers+1) : middle ? '0,' + middle + ',all' : '0,all';
    let file, placeholder = false;
    if (model.remote) {
      // Only the pinned public identity enters the command. Do not copy the query,
      // requested fragment, browser path, budget or repository metadata strings.
      const {repo,revision,files} = model.remote;
      if (!validRepo(repo) || !/^[0-9a-f]{40}$/.test(revision) ||
          !safePath(files[0].path) || !/\.gguf$/i.test(files[0].path)) {
        error('Check the file revision and name.');
      }
      file = '--hub ' + publicURL({repo,revision,path:files[0].path});
    } else {
      placeholder = !safePath(model.name) || model.name.includes('/') || !/\.gguf$/i.test(model.name);
      file = '--file ./' + (placeholder ? 'model.gguf' : model.name) + ' --offline';
    }
    return {placeholder,command:start + ' ' + file + ' -c ' + ctx + ' --kv ' + kv.replace(':','/') +
      (pick ? ' --pick' : '') + (pick && !range ? '' : ' --gpu-layers ' + sweep) + ' --save fit.json'};
  }
  function decodePlan(lines) {
    const [meta,...rows] = lines;
    if (!meta || !rows.length || rows.length > cachePairs.length * 8) error('No supported text plan for this GGUF.');
    const [architecture,limit,parameters,layers,lazy] = meta.split(' ');
    const plans = [];
    const key = new Set();
    if (meta.split(' ').length !== 5 || !/^[\w-]{1,100}$/.test(architecture) ||
        ![limit,parameters,layers,lazy].every(v => /^\d+$/.test(v) && Number.isSafeInteger(+v))) error('Unsupported model metadata.');
    for (const line of rows) {
      const [kv,...values] = line.split(' ');
      const [ctx,model,state,compute,repacked] = values.map(Number);
      const total = model + state + compute;
      if (values.length !== 5 || !values.every(v => /^\d+$/.test(v)) || !cachePairs.includes(kv) ||
          ctx<2048 || ctx>262144 || ctx>Number(limit) || (ctx & (ctx-1)) ||
          ![ctx,model,state,compute,repacked,total].every(n => Number.isSafeInteger(n) && n>=0) ||
          model === 0 || compute === 0 || repacked > model || key.has(kv+ctx)) error('Inconsistent plan output.');
      key.add(kv+ctx);
      plans.push({kv,ctx,model,state,compute,total});
    }
    return {architecture,limit:Number(limit),parameters:Number(parameters),layers:Number(layers),plans};
  }
  function decodeNextn(line, layers, fileBytes) {
    if (typeof line !== 'string' || line.length > 200) return null;
    const [tag,status,...values] = line.split(' ');
    if (tag !== 'nextn' || !['none','empty','embedded','partial','unexpected','unresolved'].includes(status) ||
        values.length !== 12 || !values.every(v => /^\d+$/.test(v) && Number.isSafeInteger(+v)) ||
        !values.slice(4).every(v => v === '0' || v === '1')) return null;
    const [blocks,count,tensors,bytes,trunk,projection,enorm,hnorm,ownEmbedding,ownNorm,ownOutput,other] = values.map(Number);
    if (blocks < 1 || blocks > 65536 || count > blocks || bytes > fileBytes ||
        tensors > bytes || (!tensors !== !bytes)) return null;
    if (status === 'none' && (count || other || tensors || projection)) return null;
    if (status === 'empty' && (count !== 1 || tensors || projection || other || blocks !== layers + 1)) return null;
    if (status === 'embedded' && (count !== 1 || blocks !== layers + 1 || tensors < 3 ||
        !trunk || !projection || !enorm || !hnorm || other)) return null;
    return {status, count, tensors, bytes, ownEmbedding:!!ownEmbedding, ownNorm:!!ownNorm, ownOutput:!!ownOutput};
  }
  return {parseLink, publicURL, localFiles, manifest, fetchManifest, remoteBudget, prefix,
    matchingWeights, decodePlan, decodeNextn, safePath, cachePairs, deviceCommand};
})();
if (typeof module !== 'undefined') module.exports = GGUFInput;
