/* Integer byte counts come from the original CSV. Never place file or URL text in a command. */
const PuliPlan = (() => {
  'use strict';
  const unit = 2 ** 30;
  const contexts = [2048,4096,8192,16384,32768,65536,131072];
  const caches = ['f16','q8_0','q4_0'];
  const defaults = {layout:'packed',ram:16,reserve:3,ctx:2048,kv:'f16',files:'download',run:'chat'};
  const choices = {layout:['packed','gguf'],kv:caches,files:['download','folder','cache'],run:['chat','check','api']};
  const wheel = 'https://github.com/paul-cch/which-gguf/releases/download/puli-cpu-v0.3.0/which_gguf_puli_cpu-0.3.0-cp312-cp312-linux_x86_64.whl#sha256=bdd1571ab0d02cabd235ae6320b5d50f8e5fb1cac0967e07520b4cf6e2a7e6ea';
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
    if (state.layout === 'gguf' && state.files === 'cache') {
      state.files = 'folder';
      invalid.push('files');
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
      s.reserve < s.ram && !(s.layout === 'gguf' && s.files === 'cache') &&
      !(s.layout === 'gguf' && s.run === 'api' && (s.ctx !== 2048 || s.kv !== 'f16'));
  }
  function budget(s, data) {
    if (!validate(s)) throw Error('Check the RAM, reserve and launch options.');
    const available = Math.floor((s.ram - s.reserve) * unit);
    const [weights,kv,compute] = data.plans[s.kv][s.ctx];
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
  function cudaCommand(prompt, cap) {
    const plan = cuda(prompt,cap);
    if (plan.above) return '';
    const input = prompt === 157 ? "'Why does ice float?'" : '--file prompt.txt';
    return "printf '%s\\n' 'Powered by Loyal Puli 1.5 by Loyal (https://loyal.ai).' >&2\n" +
      'python3 Puli1.5/chat.py '+input+' --strength low --max-tokens '+cap;
  }
  function command(s, data) {
    if (!validate(s)) throw Error('Invalid settings');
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
    if (!/^[a-f0-9]{64}$/.test(data.gguf)) throw Error('Missing checksum');
    if (s.files === 'download') parts.push(
      'hf download ' + repo + ' ' + name + ' --revision v1.0 --local-dir Puli-GGUF'
    );
    if (api) {
      // The server verifies the complete file before invoking llama-server.
      parts.push('python3 -I puli-server-0.2.0.pyz --release 1.5 --gguf "Puli-GGUF/' + name + '"');
      return parts.join(' &&\n');
    }
    parts.push("printf '%s\\n' '" + data.gguf + '  Puli-GGUF/' + name + "' | sha256sum -c -");
    if (s.run === 'chat') {
      parts.push("printf '%s\\n' '" + credit + "' >&2");
      parts.push('llama-cli -m Puli-GGUF/' + name + ' --offline --no-repack --fit off -ngl 0 ' +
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
  return {unit,contexts,caches,defaults,parse,validate,budget,command,identify,cuda,cudaCommand};
})();
if (typeof module !== 'undefined') module.exports = PuliPlan;
