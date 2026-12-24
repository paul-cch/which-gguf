/* The only sources of command fragments are pinned entries and fixed choices. */
'use strict';
class EngramPlanner {
  constructor(data) {
    this.data = data;
    this.builds = Object.keys(data.builds);
    this.tables = Object.keys(data.tables);
    if (!this.builds.length || this.tables.includes('MXFP8') ||
        data.plans !== this.builds.length * this.tables.length * data.contexts.length * data.caches.length) {
      throw new Error('Incomplete memory plans');
    }
    this.source(data);
    for (const [q, build] of Object.entries(data.builds)) {
      if (!/^[\w.-]+$/.test(q) || build.slot < 2 || build.slot > build.parts.length) throw new Error('Unexpected split');
      for (const p of build.parts) this.file(p, q + '/');
    }
    for (const item of Object.values(data.tables)) {
      this.file(item, '');
      if (item.repo !== undefined || item.revision !== undefined) this.source(item);
    }
    this.initial = {build:'UD-Q4_K_XL', table:'IQ4_NL', ctx:32768, kv:'f16', have:false};
  }
  source(item) {
    if (!/^[\w-]+\/[\w-][\w.-]*$/.test(item.repo) || !/^[0-9a-f]{40}$/.test(item.revision)) {
      throw new Error('Invalid Hub source');
    }
  }
  file(item, prefix) {
    if (!item.path.startsWith(prefix) || !/^[\w-][\w.-]*(\/[\w-][\w.-]*)?$/.test(item.path) ||
        !/^[a-f0-9]{64}$/.test(item.sha256) || !Number.isSafeInteger(item.bytes) || item.bytes <= 0) {
      throw new Error('Unexpected file metadata');
    }
  }
  parse(hash) {
    const params = new URLSearchParams(hash.replace(/^#/, ''));
    const z = {...this.initial};
    const values = {build:this.builds, table:this.tables, kv:this.data.caches, ctx:this.data.contexts.map(String), have:['0','1']};
    const keys = new Set();
    for (const [k,v] of params) {
      if (!Object.hasOwn(values,k) || !values[k].includes(v) || keys.has(k)) throw new Error('Unknown plan');
      keys.add(k);
      z[k] = k === 'ctx' ? Number(v) : k === 'have' ? v === '1' : v;
    }
    if (!keys.has('table') && keys.has('build')) z.table = this.defaultTable(z.build);
    return z;
  }
  defaultTable(q) {
    const code = this.data.builds[q].table;
    return code === 'MXFP8' ? 'Q8_0' : code;
  }
  link(z) {
    const hash = new URLSearchParams({build:z.build,table:z.table,ctx:z.ctx,kv:z.kv,have:Number(z.have)});
    return 'https://paul-cch.github.io/which-gguf/deepseek-v4-1-flash/#' + hash;
  }
  disk(z, free, reserve) {
    // Count only whole available bytes. Never spend a fraction of the reserve.
    const bytes = (s,round) => {
      if (!/^(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)$/.test(s)) throw new Error('Invalid GiB');
      const n = round(Number(s) * 2**30);
      if (!Number.isSafeInteger(n)) throw new Error('Invalid GiB');
      return n;
    };
    const budget = bytes(free.trim(),Math.floor) - bytes(reserve.trim() || '0',Math.ceil);
    const choices = this.tables.map(table => this.plan({...z,table}))
      .filter(p => p.need <= budget).sort((a,b) => a.need - b.need);
    return {remaining:budget - this.plan(z).need,choices};
  }
  plan(z) {
    const {build:q,table:code,ctx,kv,have} = z;
    const d = this.data;
    const c = d.contexts.indexOf(ctx), k = d.caches.indexOf(kv);
    if (c < 0 || k < 0 || !this.builds.includes(q) || !this.tables.includes(code) || typeof have !== 'boolean') {
      throw new Error('Missing plan');
    }
    const b = d.builds[q], old = b.parts[b.slot - 1], bundled = b.table === code;
    const table = bundled ? old : d.tables[code];
    const main = b.parts.filter(p => p !== old);
    const files = bundled ? b.parts.slice() : main.concat([table]);
    const mainBytes = main.reduce((v,p) => v + p.bytes, 0);
    const full = mainBytes + table.bytes;
    const saved = old.bytes - table.bytes;
    const need = have ? (bundled ? 0 : table.bytes) : full;
    const [weights,lazy,profile] = d.models[q][code];
    const [state,compute] = d.profiles[profile][c*d.caches.length + k];
    const all = weights + state + compute;
    if (![weights,lazy,state,compute].every(n => Number.isSafeInteger(n) && n > 0) || lazy >= weights) throw new Error('Bad allocation');
    const base = 'https://huggingface.co/' + d.repo + '/blob/' + d.revision + '/';
    const target = table.repo || d.repo, rev = table.revision || d.revision;
    const tableUrl = 'https://huggingface.co/' + target + '/blob/' + rev + '/' + table.path;
    const list = files.map(f => f.sha256 + '  ' + f.path + '\n').join('');
    const setup = 'dir="./DeepSeek-1214"';
    const download = [];
    if (!have) {
      download.push('hf download ' + d.repo + ' \\\n' +
        '  --revision ' + d.revision + ' \\\n' +
        '  --include "' + q + '/*.gguf" \\\n' +
        (bundled ? '' : '  --exclude "' + old.path + '" \\\n') +
        '  --local-dir "$dir"');
    }
    if (!bundled) {
      download.push('hf download ' + target + ' \\\n' +
        '  --revision ' + rev + ' \\\n' +
        '  "' + table.path + '" \\\n' +
        '  --local-dir "$dir"');
    }
    const model = '  -m "$dir/' + main[0].path + '" \\\n' +
      (bundled ? '' : '  --ple "$dir/' + table.path + '" \\\n');
    const flags = '  --offline --no-repack -dev none -ngl 0 -fa on \\\n' +
      '  -c ' + ctx + ' -ctk ' + kv + ' -ctv ' + kv + ' -b 512 -ub 128';
    const server = 'llama-server \\\n' + model + flags + ' \\\n  -t 4 -np 1 --jinja --host 127.0.0.1';
    const fit = 'llama-fit-params \\\n' + model + flags + ' \\\n  -t 2 --fit-print on';
    return {q,code,b,ctx,kv,have,bundled,old,table,main,files,full,mainBytes,need,saved,weights,lazy,state,compute,all,
      original:mainBytes + old.bytes,base,tableUrl,list,setup,download,server,fit,
      script:[setup,...download,server].join(' &&\n')};
  }
}
if (typeof module !== 'undefined') module.exports = EngramPlanner;
