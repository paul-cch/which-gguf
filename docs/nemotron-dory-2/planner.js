/* Only pinned filenames and validated menu choices can enter a command. */
'use strict';
class DoryPlanner {
  constructor(data) {
    this.data = data;
    this.gi = 2 ** 30;
    this.canonical = 'https://paul-cch.github.io/which-gguf/nemotron-dory-2/';
    this.initial = Object.freeze({file:'maternion/Q4_K_M', ctx:131072, loops:4, mode:'last_loop', kv:'f16', ram:8, reserve:2});
    const {schema, pin, contexts, modes, caches, models, profiles} = data;
    if (schema !== 2 || !/^[a-f0-9]{40}$/.test(pin) ||
        contexts.join() !== '2048,4096,8192,16384,32768,65536,131072,262144' ||
        modes.join() !== 'per_loop,last_loop' || caches.join() !== 'f16,q8_0,q4_0' ||
        profiles.length !== 192 || profiles.some(v => v.length !== 5 ||
          v.some(n => !Number.isSafeInteger(n) || n < 0) || !v[0] || !v[2] || !v[3] || v[4] < v[3])) {
      throw Error('Invalid memory profiles');
    }
    this.files = new Map();
    for (const f of models) {
      const key = f.repo.split('/')[0] + '/' + f.name;
      if (!/^[\w][\w.-]*\/[\w][\w.-]*$/.test(f.repo) || !/^[\w][\w.-]*$/.test(f.name) ||
          !/^[\w][\w.-]*\.gguf$/.test(f.path) || !/^[a-f0-9]{40}$/.test(f.revision) ||
          !/^[a-f0-9]{64}$/.test(f.sha256) || !/^[a-f0-9]{64}$/.test(f.header) ||
          ![3,4].includes(f.loops) || !modes.includes(f.mode) || f.bytes - f.weights > 8 * 2 ** 20 ||
          ![f.bytes, f.weights].every(n => Number.isSafeInteger(n) && n > 0) ||
          f.bytes <= f.weights || this.files.has(key)) throw Error('Invalid model entry');
      this.files.set(key, f);
    }
    if (!this.files.has(this.initial.file)) throw Error('Missing default file');
  }
  matches(bytes, header) {
    return [...this.files].filter(([, f]) => f.bytes === bytes && f.header === header).map(([key]) => key);
  }
  async identify(file) {
    const sizes = new Set([...this.files.values()].filter(f => f.bytes === file.size).map(f => f.bytes - f.weights));
    if (!sizes.size) return [];
    if (!globalThis.crypto?.subtle) throw Error('Secure browser required');
    const head = await file.slice(0, Math.max(...sizes)).arrayBuffer();
    for (const n of sizes) {
      if (head.byteLength < n) throw Error('Short header');
      const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', head.slice(0, n)));
      const hex = Array.from(digest, x => x.toString(16).padStart(2, '0')).join('');
      const keys = this.matches(file.size, hex);
      if (keys.length) return keys;
    }
    return [];
  }
  parse(query) {
    const s = {...this.initial}, q = new URLSearchParams(query);
    const invalid = [];
    for (const key of Object.keys(s)) {
      if (!q.has(key)) continue;
      const raw = q.get(key);
      const n = /^(?:0|[1-9]\d*)(?:\.\d{1,2})?$/.test(raw) ? Number(raw) : NaN;
      const valid = {
        file:this.files.has(raw), mode:this.data.modes.includes(raw), kv:this.data.caches.includes(raw),
        ctx:this.data.contexts.includes(n), loops:[1,2,3,4].includes(n),
        ram:n >= 1 && n <= 2048, reserve:n >= 0 && n <= 2048
      }[key];
      if (!valid || q.getAll(key).length !== 1) invalid.push(key);
      else s[key] = typeof s[key] === 'number' ? n : raw;
    }
    if (s.reserve >= s.ram) {
      invalid.push('reserve');
      s.reserve = Math.min(this.initial.reserve, Math.floor(50 * s.ram) / 100);
    }
    return {state:s, invalid};
  }
  url(s) {
    return this.canonical + '?' + new URLSearchParams(s);
  }
  measure(s) {
    const {ctx, mode, loops, kv, file, ram, reserve} = s;
    const {contexts, modes, caches, profiles} = this.data;
    const c = contexts.indexOf(ctx), k = caches.indexOf(kv), m = modes.indexOf(mode);
    const f = this.files.get(file);
    if (!f || c < 0 || k < 0 || m < 0 || ![1,2,3,4].includes(loops) ||
        !Number.isFinite(ram) || !Number.isFinite(reserve) || ram < 1 || ram > 2048 ||
        reserve < 0 || reserve >= ram) throw Error('Invalid setup');
    const index = (((loops-1)*modes.length + m)*contexts.length + c)*caches.length + k;
    const [attention, rotations, recurrent, compute, fitCompute] = profiles[index];
    const context = attention + rotations + recurrent;
    const total = f.weights + context + compute;
    const budget = Math.round((ram - reserve) * this.gi);
    return {f, budget, context, attention, rotations, recurrent, compute, fitCompute, total,
      fitTotal:f.weights + context + fitCompute, left:budget - total, fits:total <= budget};
  }
  limit(s) {
    return this.data.contexts.filter(ctx => this.measure({...s,ctx}).fits).pop() || 0;
  }
  commands(s) {
    const {f} = this.measure(s);
    const pin = this.data.pin;
    const build = [
      'git clone --filter=blob:none --no-checkout https://github.com/shan18/llama.cpp.git llama.cpp-dory &&',
      'git -C llama.cpp-dory checkout --detach ' + pin + ' &&',
      'cmake -S llama.cpp-dory -B llama.cpp-dory/build -DCMAKE_BUILD_TYPE=Release \\',
      '  -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DGGML_METAL=OFF -DLLAMA_BUILD_SERVER=ON \\',
      '  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=OFF \\',
      '  -DLLAMA_CONNECT=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_LLGUIDANCE=OFF &&',
      'cmake --build llama.cpp-dory/build --target llama-server llama-fit-params -j 2'
    ].join('\n');
    const download = [
      'hf download ' + f.repo + ' \\',
      '  ' + f.path + ' \\',
      '  --revision ' + f.revision + ' --local-dir ./weights &&',
      "(cd weights && printf '%s  %s\\n' \\",
      '  ' + f.sha256 + ' \\',
      '  ' + f.path + ' | sha256sum --check -)'
    ].join('\n');
    const overrides = '--override-kv "dory2.num_loops=int:' + s.loops +
      ',dory2.recurrent_kv_cache_mode=str:' + s.mode + '"';
    const common = [
      '  -m ./weights/' + f.path + ' \\',
      '  --offline --no-repack -ngl 0 -fa on -t 2 -b 512 -ub 512 \\',
      '  -c ' + s.ctx + ' -ctk ' + s.kv + ' -ctv ' + s.kv + ' \\',
      '  ' + overrides
    ];
    const server = [
      './llama.cpp-dory/build/bin/llama-server \\',
      '  --alias dory --host 127.0.0.1 --port 8080 --no-webui \\',
      '  --fit off --load-mode mmap --parallel 1 -tb 2 --cache-ram 0 \\',
      '  --no-context-shift --jinja --reasoning off \\',
      '  --temp 1 --top-p 0.95 --top-k 0 --min-p 0 --repeat-penalty 1 \\',
      ...common
    ].join('\n');
    const fit = ['./llama.cpp-dory/build/bin/llama-fit-params --fit-print on -dev none \\',...common].join('\n');
    const source = 'https://huggingface.co/' + f.repo + '/blob/' + f.revision + '/' + f.path;
    return {build,download,server,fit,overrides,source};
  }
}
if (typeof module !== 'undefined' && module.exports) module.exports = DoryPlanner;
