/* Shared by the browser, Parquet worker, release packer and Node tests. */
(() => {
  'use strict';
  const pageSize = 25;
  const maxFilters = 6;
  const ops = {
    contains:'contains', eq:'equals', ne:'does not equal', gt:'>', ge:'≥', lt:'<', le:'≤',
    empty:'is null', filled:'is present'
  };
  const presets = [
    {id:'laptop', label:'16 GiB laptop', table:'default', filters:[
      ['quant','eq','Q4_K_M'], ['context_tokens','eq','32768'],
      ['kv_type','eq','f16'], ['total_bytes','le','13958643712']
    ], sort:'total_bytes', desc:true,
    note:'Q4_K_M files at 32K with F16 KV. Up to 13 GiB for llama.cpp leaves 3 GiB free.'},
    {id:'mac',label:'16 GiB Mac',table:'apple_metal',filters:[
      ['quant','eq','Q4_K_M'], ['context_tokens','eq','32768'],
      ['kv_type','eq','f16'], ['upper_mib','le','12288']
    ],sort:'upper_mib',desc:true,
    note:'Apple M3 plans at 32K. The model and buffers get 12 GiB, leaving 4 GiB free.'},
    {id:'split',label:'7 GiB VRAM + 20 GiB RAM',table:'moe_plans',filters:[
      ['context_tokens','eq','32768'], ['kv','eq','f16'],
      ['device_bytes','le','7516192768'], ['host_bytes','le','21474836480']
    ], sort:'requested_mib',desc:true,
    note:'Software Vulkan plans at 32K. A build can fit with several expert cache sizes.'},
    {id:'kvram',label:'Move KV to RAM',table:'coding_offload',filters:[
      ['repo_id','eq','Nanbeige/Nanbeige4.3-3B-GGUF'], ['quant','eq','Q8_0'],
      ['context','eq','32768'], ['kv','eq','f16'], ['gpu_layers','eq','all'], ['cpu_moe','eq','false']
    ], sort:'gpu_bytes',desc:true,
    note:'Nanbeige 4.3 3B Q8_0 at 32K on software Vulkan. The row with no_kv_offload enabled keeps KV in RAM. VRAM drops from 8.65 to 3.26 GiB as RAM rises from 1.09 to 6.59 GiB.'},
    {id:'reuse',label:'Save 100 GB',table:'gguf_switches',filters:[
      ['saved_bytes','ge','100000000000']
    ], sort:'saved_bytes',desc:true,
    note:'Reuse a compatible table you already have to save at least 100 GB of downloads.'},
    {id:'recall',label:'1M token lookup',table:'three_codes',filters:[], sort:'prompt_tokens', desc:true,
    note:'Puli 1.5 on an A100. We used the same three codes once at each length.'},
    {id:'keys',label:'Swap Q8 keys for Q8 values',table:'kv_choices_mixed',filters:[
      ['file_id','eq','mixed-qwen25-05-q3'], ['q4k_q8v_vs_q8k_q4v','ne','same']
    ], sort:'row_id', desc:false,
    note:'Qwen2.5 0.5B Q3_K_M. Both caches used 9.75 MiB. Moving Q8 from keys to values changed 510 answers, gaining 221 and losing 289.'},
    {id:'dory',label:'Dory tool calls',table:'tool_history',filters:[
      ['runtime','eq','shan18 Dory'], ['thinking','eq','false'], ['outcome','ne','same']
    ], note:'Calls that the parser lost or changed with thinking off. These are text replays.'},
  ];

  function operators(kind) {
    const choices = {integer:['eq','le','ge','lt','gt','ne'], number:['eq','le','ge','lt','gt','ne'],
      text:['contains','eq','ne'], boolean:['eq'], list:[]};
    return [...choices[kind], 'empty', 'filled'];
  }
  // Accept exact memory units without rounding a file or silently changing a bound.
  function normalize(field, raw) {
    const m=/^(\d+(?:\.\d+)?)\s*(GiB|MiB|GB|MB|K)$/i.exec(raw.trim());
    if (!m) return raw;
    const suffix=m[2].toLowerCase();
    const scale={gib:2**30, mib:2**20, gb:1e9, mb:1e6, k:1024};
    const base=field.endsWith('_bytes') ? 1 : field.endsWith('_mib') ? 2**20 : 0;
    const window=field.endsWith('tokens') || field==='context';
    if (!(suffix==='k' ? window : base)) return raw;
    if (m[1].length>40) throw Error('Use a shorter number.');
    const [whole,fraction='']=m[1].split('.');
    const num=BigInt(whole+fraction)*BigInt(scale[suffix]);
    const den=BigInt(base||1)*10n**BigInt(fraction.length);
    if(num%den) throw Error('Choose a size that gives a whole number in this column.');
    return String(num/den);
  }
  function readable(field, raw) {
    if (!/^\d+$/.test(raw)) return raw;
    const n=Number(raw);
    const bytes=field.endsWith('_bytes') ? n : field.endsWith('_mib') ? n*2**20 : 0;
    if (bytes && !(bytes%(2**30))) return bytes/2**30+' GiB';
    if (bytes && !(bytes%1e9)) return bytes/1e9+' GB';
    if (bytes && !(bytes%(2**20))) return bytes/2**20+' MiB';
    if ((field.endsWith('tokens') || field==='context') && n && !(n%1024)) return n/1024+'K';
    return raw;
  }
  function parseFilter(table, test) {
    if (!Array.isArray(test) || test.length !== 3 || !test.every(t => typeof t === 'string')) throw Error('Invalid filter.');
    const [field, op, text] = test;
    if (!Object.hasOwn(table.fields,field)) throw Error('Choose a field from this table.');
    const kind = table.fields[field];
    if (!operators(kind).includes(op)) throw Error('Choose a comparison for this column.');
    if (op === 'empty' || op === 'filled') return [field,op,''];
    const raw = kind==='integer' ? normalize(field,text) : text;
    if (!raw.trim() || raw.length > 200 || /[\u0000-\u001f\u007f]/u.test(raw)) throw Error('Enter a value up to 200 characters on one line.');
    let value = raw;
    if (kind === 'integer' || kind === 'number') {
      if (!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(raw) || !Number.isFinite(Number(raw))) throw Error('Use a number without commas or units.');
      if (kind === 'integer' && (!/^[+-]?\d+$/.test(raw) || !Number.isSafeInteger(Number(raw)))) throw Error('Use a whole number without commas.');
      value = Number(raw);
    } else if (kind === 'boolean') {
      if (!['true','false'].includes(raw)) throw Error('Choose true or false.');
      value = raw === 'true';
    }
    return [field,op,value];
  }

  function tableFor(id) {
    const item = globalThis.GGUF_DATA.tables.find(t => t.id === id);
    if (!item) throw Error('Unknown table.');
    return item;
  }
  function clean(input) {
    const meta = tableFor(input.table);
    const sort = input.sort ?? '';
    if (sort && (!Object.hasOwn(meta.fields,sort) || meta.fields[sort] === 'list')) throw Error('Choose a sortable column.');
    if (!Array.isArray(input.filters) || input.filters.length > maxFilters) throw Error('Use up to six filters.');
    const filters = input.filters.map(f => {
      const [k,o,v] = parseFilter(meta,f);
      return [k,o,String(v)];
    });
    const page = input.page ?? 1;
    if (!Number.isSafeInteger(page) || page < 1 || page > Math.ceil(meta.rows/pageSize)) throw Error('Page outside this table.');
    return {table:meta.id, filters, sort, desc:Boolean(sort && input.desc), page};
  }
  function presetFor(state) {
    return presets.find(p => p.table===state.table && JSON.stringify(p.filters)===JSON.stringify(state.filters) &&
      (p.sort||'')===state.sort && !!p.desc===state.desc);
  }
  function fromHash(hash) {
    if (!hash || hash === '#') return clean(presets[0]);
    if (hash.length > 14000) throw Error('Link too long.');
    const params = new URLSearchParams(hash.replace(/^#/,''));
    const page = Number(params.get('page') ?? '1');
    if (params.has('example')) {
      const p = presets.find(x => x.id === params.get('example'));
      if (!p) throw Error('Unknown example.');
      return clean({...p,page});
    }
    const filters = params.getAll('where').map(s => {
      const [a,b,...rest] = s.split(':');
      return [a,b,rest.join(':')];
    });
    return clean({table:params.get('table'),filters,page,sort:params.get('sort'),desc:params.get('dir')==='desc'});
  }
  function toHash(state) {
    const q = new URLSearchParams();
    const p = presetFor(state);
    if (p) q.set('example', p.id);
    else {
      q.set('table',state.table);
      for (const f of state.filters) q.append('where', f.join(':'));
      if (state.sort) q.set('sort',state.sort);
      if (state.desc) q.set('dir','desc');
    }
    if (state.page > 1) q.set('page',String(state.page));
    return '#'+q;
  }
  function predicate(op,value) {
    if (op==='empty') return v => v == null;
    if (op==='filled') return v => v != null;
    const tests = {
      contains: v => v.toLowerCase().includes(folded),
      eq:v=>v===value, ne:v=>v!==value, lt:v=>v<value, gt:v=>v>value, le:v=>v<=value, ge:v=>v>=value
    };
    const folded = op==='contains' ? value.toLowerCase() : '';
    return v => v != null && tests[op](v);
  }
  function compare(a,b,descending) {
    if (a === b) return 0;
    if (a == null || b == null) return a == null ? 1 : -1;
    return (a < b ? -1 : 1) * (descending ? -1 : 1);
  }
  function rawURL(meta) {
    return 'https://raw.githubusercontent.com/paul-cch/which-gguf/'+globalThis.GGUF_DATA.git+'/'+meta.path;
  }
  function sql(input, local=false) {
    const state = clean(input);
    const meta = tableFor(state.table);
    const quote = s => "'" + s.replaceAll("'","''") + "'";
    const col = s => '"' + s.replaceAll('"','""') + '"';
    const clauses = state.filters.map(f => {
      const [key,op,value] = parseFilter(meta,f);
      const name = col(key);
      if (op==='empty') return name+' IS NULL';
      if (op==='filled') return name+' IS NOT NULL';
      if (op==='contains') return 'contains(lower('+name+'), lower('+quote(value)+'))';
      const symbol = {eq:'=',ne:'<>',lt:'<',gt:'>',ge:'>=',le:'<='}[op];
      const literal = typeof value==='string' ? quote(value) : String(value);
      return name + ' ' + symbol + ' ' + (meta.fields[key]==='number' ? 'CAST('+literal+' AS DOUBLE)' : literal);
    });
    const order = state.sort ? col(state.sort) + (state.desc?' DESC':' ASC') + ' NULLS LAST, ' : '';
    return ['SELECT * EXCLUDE (file_row_number)',
      'FROM read_parquet('+quote(local?meta.path:rawURL(meta))+', file_row_number = true)',
      ...(clauses.length ? ['WHERE '+clauses.join('\n  AND ')] : []),
      'ORDER BY '+order+'file_row_number;'].join('\n');
  }
  globalThis.TableQuery = {presets, pageSize, maxFilters, ops, operators, tableFor, clean, fromHash, toHash,
    predicate, compare, parseFilter, presetFor, sql, rawURL, readable};
})();
