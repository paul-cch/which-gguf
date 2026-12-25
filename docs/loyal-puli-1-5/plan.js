/* Integer byte counts come from the original CSV. Never place file or URL text in a command. */
const PuliPlan = (() => {
  'use strict';
  const unit = 2 ** 30;
  const contexts = [2048,4096,8192,16384,32768,65536,131072];
  const caches = ['f16','q8_0','q4_0'];
  const defaults = {layout:'packed',ram:16,reserve:3,ctx:2048,kv:'f16',files:'download',run:'chat'};
  const official = ['Q4_K_M','Q5_K_M','Q6_K','Q8_0'];
  const mixed = caches.flatMap(k=>caches.filter(v=>v!==k).map(v=>k+':'+v));
  const revision = '1942c4667ec1ac4ba2c64513739f3b99390ab983';
  const choices = {layout:['packed','gguf','TQ1_G',...official],kv:[...caches,...mixed],files:['download','folder','cache'],run:['chat','check','api','plan']};
  const wheel = 'https://github.com/paul-cch/which-gguf/releases/download/puli-cpu-v0.3.1/which_gguf_puli_cpu-0.3.1-cp312-cp312-linux_x86_64.whl#sha256=90c86902c953bf9de97eb8170aa449920af0368569511dba93b557b905a46c4d';
  const name = 'Loyal-Puli-1.5-30B-Q4_K_M.gguf';
  const repo = 'paulccg/Loyal-Puli-1.5-30B-GGUF';
  const credit = 'Based on Loyal Puli 1.5 by Loyal (https://loyal.ai). Converted to mixed Q4_K_M GGUF by Which GGUF?';
  function valid(key,value) {
    if (key === 'ram' || key === 'reserve') {
      return Number.isFinite(value) && value >= (key === 'ram' ? 1 : 0) && value <= 4096;
    }
    return key === 'ctx' ? contexts.includes(value) : choices[key]?.includes(value) === true;
  }
  function parse(hash) {
    const params = new URLSearchParams(hash.replace(/^#/, ''));
    const state = {...defaults}, invalid = [];
    for (const key of Object.keys(defaults)) {
      if (!params.has(key)) continue;
      const raw = params.get(key);
      const value = typeof defaults[key] === 'number' ? Number(raw) : raw;
      if (params.getAll(key).length !== 1 || !raw.trim() || !valid(key,value)) invalid.push(key);
      else state[key] = value;
    }
    if (state.layout !== 'TQ1_G' && mixed.includes(state.kv)) {
      state.kv = defaults.kv;
      invalid.push('kv');
    }
    if (state.layout !== 'packed' && state.files === 'cache') {
      state.files = 'folder';
      invalid.push('files');
    }
    if (state.layout !== 'TQ1_G' && state.run === 'plan') {
      state.run = 'check';
      invalid.push('run');
    }
    if (official.includes(state.layout) && state.run === 'api') {
      state.run = 'check';
      invalid.push('run');
    }
    if (state.layout === 'gguf' && state.run === 'api') {
      for (const key of ['ctx','kv']) {
        if (state[key] !== defaults[key]) invalid.push(key);
        state[key] = defaults[key];
      }
    }
    return {state,invalid};
  }
  function validate(s) {
    return Object.keys(defaults).every(key => valid(key,s[key])) &&
      (s.layout === 'TQ1_G' || (!mixed.includes(s.kv) && s.run !== 'plan')) &&
      s.reserve < s.ram && !(s.layout !== 'packed' && s.files === 'cache') &&
      !(official.includes(s.layout) && s.run === 'api') &&
      !(s.layout === 'gguf' && s.run === 'api' && (s.ctx !== 2048 || s.kv !== 'f16'));
  }
  function budget(s, data) {
    if (!validate(s)) throw Error('Check the RAM, reserve and launch options.');
    const available = Math.floor((s.ram - s.reserve) * unit);
    const source = s.layout === 'TQ1_G' || official.includes(s.layout) ? data.official[s.layout] : data;
    const [weights,kv,compute] = source.plans[s.kv][s.ctx];
    const plan = weights + kv + compute;
    const target = s.layout === 'packed' ? (s.run === 'api' ? 10 : 8) * unit : plan;
    return {available,weights,kv,compute,plan,target,margin:available-target};
  }
  // Loyal's packed chat.py uses the configured maximum, including the prompt.
  // Only 13 of the 52 layers reserve keys and values for that entire budget.
  function cuda(prompt, cap) {
    const maximum = 1048576;
    if (!Number.isSafeInteger(prompt) || prompt < 1 || prompt >= maximum ||
        (cap !== null && (!Number.isSafeInteger(cap) || cap < 1 || cap > maximum))) {
      throw Error('Check the input length and reply cap.');
    }
    const positions = cap === null ? maximum : Math.min(maximum, prompt + cap);
    const bytes = 13 * 2 * 2 * 128 * 2;
    return {positions, bytes:positions*bytes, saved:(maximum-positions)*bytes,
      reply:positions-prompt, above:positions>131072, clipped:cap!==null && prompt+cap>maximum};
  }
  function cudaCommand(prompt, cap, chunk=1024, sample=false) {
    const plan = cuda(prompt,cap);
    if (plan.above) return '';
    if (![128,1024,2048].includes(chunk) || typeof sample!=='boolean' ||
        (sample && ![512,2048,130560].includes(prompt))) throw Error('Check the prefill size and example.');
    const input = sample ? '--file puli-'+prompt+'.txt' :
      prompt === 157 ? "'Why does ice float?'" : '--file prompt.txt';
    return "printf '%s\\n' 'Powered by Loyal Puli 1.5 by Loyal (https://loyal.ai).' >&2\n" +
      'python3 Puli1.5/chat.py '+input+' --strength low --prefill '+chunk+' --max-tokens '+cap;
  }
  // Stream.advance replays a partially filled 2048-token block from its start.
  // Restrict this calculation to the three chunk sizes checked against Loyal's code.
  function prefill(n, chunk) {
    if (!Number.isSafeInteger(n) || n < 1 || n >= 1048576 || ![128,1024,2048].includes(chunk)) {
      throw Error('Check the input length and prefill size.');
    }
    const completed = Math.floor(n / 2048), tail = n % 2048;
    const cost = length => {
      const steps = Math.floor(length / chunk);
      return chunk * steps * (steps + 1) / 2 + (length % chunk ? length : 0);
    };
    return completed * cost(2048) + cost(tail);
  }
  function ternaryCommand(s,data) {
    const file = 'Loyal-Puli-1.5-30B-TQ1_G.gguf';
    const installer = 'setup-puli-1.0.0.py';
    const src = 'https://github.com/paul-cch/which-gguf/releases/download/puli-tq1g-v1.0.0/setup_puli.py';
    if (data.revision !== revision || data.official.TQ1_G.sha256 !== 'e6005c21f57c8383d57fb9cb3c44c972dde7b3c69545af1fd8d9f3ce4c52182c' ||
        data.installer !== '4dc6f299d7855f8532ebed4cfb6fe5bdc4f438632d5b4d42647dc4aab8b4c264') throw Error('Check the TQ1_G release.');
    const download = s.files === 'download';
    const local = (download ? './Puli/' : './Loyal-GGUF/') + file;
    const plan = 'CTX='+s.ctx+' KV='+s.kv+' ';
    const parts = [
      '(test -f '+installer+' || (\n'+
      '  tmp=$(mktemp ./.setup-puli.XXXXXXXX) || exit 1\n'+
      '  trap \'rm -f -- "$tmp"\' EXIT\n'+
      '  curl -fsSL --proto =https --proto-redir =https '+src+' -o "$tmp" &&\n'+
      '  ln -T -- "$tmp" '+installer+'\n'+
      '))',
      "echo '"+data.installer+'  '+installer+"' | sha256sum --check -",
      plan+'python3 -I '+installer+(s.run === 'plan' ? '' : download ? ' --weights' : ' --existing '+local)
    ];
    if (s.run === 'chat' || s.run === 'api') {
      const serve = s.run === 'api';
      parts.push(plan+(serve ? 'PORT=8123 ' : '')+'MODEL='+local+' ./Puli/puli-tq1g-linux-avx2/puli'+(serve ? ' --server' : ''));
    }
    return parts.join(' &&\n');
  }
  function command(s, data) {
    if (!validate(s)) throw Error('Invalid settings');
    if (s.layout === 'TQ1_G') return ternaryCommand(s,data);
    const api = s.run === 'api', parts = [];
    if (api) parts.push(
      '(test -e puli-server-0.2.0.pyz || curl -fsSL https://github.com/paul-cch/which-gguf/releases/download/puli-api-v0.2.0/puli-server.pyz -o puli-server-0.2.0.pyz)',
      "echo 'b27d7733580cb7452b165b67a8d9902bf60a702de79f28b87f89689cefdcba9f  puli-server-0.2.0.pyz' | sha256sum --check -"
    );
    if (s.layout === 'packed') {
      const flags = {download:' --download',folder:' --model-dir ./Puli1.5',cache:''};
      parts.push("wheel='" + wheel + "'");
      const start = api ? 'uv run --no-project --python 3.12 --with "$wheel" python3 -I puli-server-0.2.0.pyz' :
        'uvx --python 3.12 --from "$wheel" puli-cpu';
      const mode = {chat:'--compact -i',check:'--check',api:'--compact'};
      parts.push(start + ' --release 1.5' + flags[s.files] + ' ' + mode[s.run]);
      return parts.join(' &&\n');
    }
    const loyal = official.includes(s.layout);
    const digest = loyal ? data.official[s.layout].sha256 : data.gguf;
    if (typeof digest !== 'string' || !/^[a-f0-9]{64}$/.test(digest) ||
        (loyal && data.revision !== revision)) throw Error('Check release and checksum.');
    const model = loyal ? 'LoyalAI/Loyal-Puli-1.5-30B-GGUF' : repo;
    const filename = loyal ? 'Loyal-Puli-1.5-30B-'+s.layout+'.gguf' : name;
    // The two Q4_K_M files have identical names and different contents.
    const dest = loyal ? 'Loyal-GGUF' : 'Puli-GGUF';
    const local = dest+'/'+filename;
    const tag = loyal ? revision : 'v1.0';
    if (s.files === 'download') parts.push(
      'hf download ' + model + ' ' + filename + ' --revision ' + tag + ' --local-dir ' + dest
    );
    if (api) {
      // The server verifies the complete file before invoking llama-server.
      parts.push('python3 -I puli-server-0.2.0.pyz --release 1.5 --gguf "Puli-GGUF/' + name + '"');
      return parts.join(' &&\n');
    }
    parts.push("printf '%s\\n' '" + digest + '  ' + local + "' | sha256sum -c -");
    if (s.run === 'chat') {
      const attribution = loyal ? 'Powered by Loyal Puli 1.5 by Loyal (https://loyal.ai).' : credit;
      parts.push("printf '%s\\n' '" + attribution + "' >&2");
      parts.push('llama-cli -m ' + local + ' --offline --no-repack --fit off -ngl 0 ' +
        '-c ' + s.ctx + ' -fa on -t 4 -tb 4 -b 512 -ub 128 -ctk ' + s.kv + ' -ctv ' + s.kv +
        ' --temp 0 --seed 44 --chat-template-kwargs \'{"reasoning_effort":"low"}\'');
    }
    return parts.join(' &&\n');
  }
  // Restrict both the work and the information the file picker can disclose.
  async function identify(file, data, cryptoAPI) {
    const possible = data.signatures.filter(([n]) => file.size === n);
    if (!possible.length) return null;
    if (!cryptoAPI?.subtle) throw Error('Open the secure version of this page to check files.');
    const limit = Math.min(file.size,65536);
    const bytes = await file.slice(0,limit).arrayBuffer();
    if (bytes.byteLength !== limit) throw Error('The local file could not be read completely.');
    const hash = new Uint8Array(await cryptoAPI.subtle.digest('SHA-256',bytes));
    const digest = Array.from(hash,x=>x.toString(16).padStart(2,'0')).join('');
    const match = possible.find(row => row[1] === digest);
    if (!match) return null;
    const [,,release,layout,kind] = match;
    return {release,layout,kind,prefixOnly:file.size > limit};
  }
  return {unit,contexts,caches,defaults,parse,validate,budget,command,identify,cuda,cudaCommand,official,prefill,mixed};
})();
if (typeof module !== 'undefined') module.exports = PuliPlan;
