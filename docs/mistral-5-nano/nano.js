/* Each setting points to a recorded CPU measurement. No interpolation or file uploads. */
((root, factory) => {
  const api = factory();
  if (typeof module !== 'undefined') module.exports = api;
  else root.Nano = api;
})(globalThis, () => {
  'use strict';
  const gi = 2 ** 30;
  const publisher = b => b.repo.split('/')[0];
  const id = b => publisher(b) + '/' + b.quant;
  const size = b => b.parts.reduce((n,f) => n + f.bytes, 0);
  const title = b => publisher(b) + ' · ' + b.quant;
  const context = n => n === 1048576 ? '1M' : (n / 1024) + 'K';
  const precision = f => {
    if (f.path.endsWith('-Mixed-Q4_K_M.gguf')) return 'Mixed';
    const m = f.path.match(/-(Q8_0|BF16|F16|MXFP4|Q4_K_M)\.gguf$/);
    if (!m) throw Error('Unknown file');
    return m[1];
  };
  const draftLabel = d => d.mode === 'embedded' ? 'Built in' :
    d.mode === 'separate' ? precision(d.file) + ' · separate' : 'Off';
  const hex = bytes => Array.from(new Uint8Array(bytes), x => x.toString(16).padStart(2,'0')).join('');

  async function identify(file, builds) {
    // Read one bounded slice. A header can match more than one release.
    const options = builds.filter(b => b.parts[0].bytes === file.size);
    if (!options.length) return [];
    const lengths = [...new Set(options.map(b => b.header_bytes))];
    if (lengths.some(n => !Number.isSafeInteger(n) || n < 4 || n > 32*2**20)) throw Error('Unexpected header length');
    const end = Math.max(...lengths);
    const bytes = await file.slice(0,end).arrayBuffer();
    if (bytes.byteLength !== end) throw Error('Incomplete file');
    const hashes = new Map();
    for (const n of lengths) {
      const digest = await crypto.subtle.digest('SHA-256',new Uint8Array(bytes,0,n));
      hashes.set(n,hex(digest));
    }
    return options.filter(b => b.header_sha256 === hashes.get(b.header_bytes));
  }

  function parse(checks, plans, search) {
    const p = new URLSearchParams(search);
    const i = checks.builds.findIndex(b => id(b) === (p.get('build') || 'Xylolabs/IQ1_S'));
    if (i < 0) return null;
    const findNum = (k,fallback,a,b) => {
      if (!p.has(k)) return fallback;
      const raw = p.get(k);
      return /^\d{1,4}(?:\.\d{1,2})?$/.test(raw) && +raw >= a && +raw <= b ? +raw : NaN;
    };
    const get = (k,options,fallback) => p.has(k) ? options.find(x => String(x) === p.get(k)) : fallback;
    const option = get('draft',plans.models[i].map((_,j)=>j),0);
    const config = {
      i, option, ctx:get('ctx',plans.windows,32768), kv:get('kv',plans.caches,'f16'),
      max:get('max',plans.limits,2), vision:get('vision',[-1,...plans.vision.map((_,j)=>j)],-1),
      cap:get('cap',plans.caps,256), ram:findNum('ram',32,1,8192), reserve:findNum('reserve',3,0,8192)
    };
    return Object.values(config).some(x => x === undefined || Number.isNaN(x)) ? null : config;
  }
  function encode(checks,s) {
    const p = new URLSearchParams({build:id(checks.builds[s.i]),ctx:s.ctx,kv:s.kv,ram:s.ram,reserve:s.reserve});
    if (s.option) { p.set('draft',s.option); p.set('max',s.max); }
    if (s.vision >= 0) { p.set('vision',s.vision); p.set('cap',s.cap); }
    return '?' + p;
  }
  function measure(checks,plans,s) {
    const b = checks.builds[s.i];
    const options = plans.models[s.i];
    if (!b || !options) throw Error('Invalid model');
    if (!options.length) return null;
    const mode = options[s.option];
    const image = plans.vision[s.vision];
    const cache = plans.caches.indexOf(s.kv);
    const ctx = plans.windows.indexOf(s.ctx);
    const limit = plans.limits.indexOf(s.max);
    const cap = plans.caps.indexOf(s.cap);
    if (!mode || Math.min(cache,ctx,limit,cap)<0 || (s.vision!==-1&&!image)) throw Error('Invalid plan');
    const at = cache * plans.windows.length + ctx;
    const row = plans.profiles[mode.profile][s.option ? at*plans.limits.length+limit : at];
    const [state,compute,draftState,draftCompute,overlap] = row;
    const total = mode.weights + mode.draftWeights + state + compute + draftState + draftCompute - overlap;
    const base = options[0];
    const [baseState,baseCompute] = plans.profiles[base.profile][at];
    const vision = image ? image.bytesAtLimit[cap] : 0;
    const amount = total + vision;
    const disk = size(b) + (mode.file?.bytes || 0) + (image?.bytes || 0);
    const room = Math.floor((s.ram - s.reserve)*gi) - amount;
    const imageOK = !image || (s.cap || 2116) < s.ctx;
    return {
      total:amount, disk, weights:base.weights, state:baseState, compute:baseCompute,
      draft: total-base.weights-baseState-baseCompute, vision, room, imageOK, fits:imageOK && room>=0
    };
  }
  function evidence(plans, selection) {
    const images = plans.comparison.images.filter((v,i) =>
      selection === 'all' || (selection === 'photos' && v.group === 'scikit-image') ||
      (selection === 'charts' && v.group === 'ChartQA') || selection === 'one-' + i);
    if (!images.length) throw Error('Unknown image');
    const mean = col => images.reduce((sum,v) => sum + v.cosines[col],0) / images.length;
    return {bf16:1, q8:mean(0), fit:mean(1), count:images.length,
      patches:images.reduce((sum,v) => sum + v.patches,0)};
  }
  function commands(checks,plans,s) {
    if (!measure(checks,plans,s)) return null;
    const b = checks.builds[s.i];
    const mode = plans.models[s.i][s.option];
    const image = plans.vision[s.vision];
    const files = [];
    function part(src,f,kind) {
      if (!/^[\w][\w.-]*\/[\w][\w.-]*$/.test(src.repo) || !/^[a-f0-9]{40}$/.test(src.revision) ||
          !/^[a-f0-9]{64}$/.test(f.sha256) ||
          !f.path.split('/').every(k => /^[\w][\w.-]*$/.test(k))) throw Error('Unsafe path');
      const dir = './nano-' + src.revision.slice(0,10);
      const path = dir + '/' + f.path;
      const link = 'https://huggingface.co/' + src.repo + '/blob/' + src.revision + '/' + f.path;
      const download = 'hf download ' + src.repo + ' ' + f.path + ' --revision ' + src.revision + ' --local-dir ' + dir;
      files.push({path,kind,link,download,sha256:f.sha256,bytes:f.bytes});
      return path;
    }
    b.parts.forEach((f,i)=>part(b,f,b.parts.length>1 ? 'Part '+(i+1) : 'Model'));
    let cmd = 'llama-server -m ' + files[0].path;
    if (mode.file) cmd += ' -md ' + part(b,mode.file,'Draft');
    cmd += ' --offline --host 127.0.0.1 --port 8080 -ngl 0 --fit off --no-repack -fa on --parallel 1 -t 4 -tb 4 -b 512 -ub 128 ' +
      '-c ' + s.ctx + ' -ctk ' + s.kv + ' -ctv ' + s.kv + ' --no-cache-prompt --cache-ram 0';
    if (s.option) cmd += ' --spec-type draft-mtp --spec-draft-n-max ' + s.max + ' -ngld 0 -td 4 -tbd 4 -ctkd f16 -ctvd f16';
    if (image) {
      cmd += ' --mmproj ' + part(image,image,'Vision') + ' --no-mmproj-offload';
      if (s.cap) cmd += ' --image-max-tokens ' + s.cap;
    } else cmd += ' --no-mmproj';
    cmd += ' --jinja';
    if (!b.template) cmd += ' --chat-template-file mistralai-NemoChonk.jinja';
    return {files,cmd,download:files.map(f=>f.download).join('\n')};
  }

  return {gi,publisher,title,id,size,context,precision,draftLabel,identify,parse,encode,measure,evidence,commands};
});
