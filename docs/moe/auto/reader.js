/* Read allocation numbers and a bounded set of b13638 options. Neither raw
   messages nor model paths ever reach the page, clipboard or CSV. */
const ExpertFit = (() => {
  'use strict';
  const Device = typeof module === 'undefined' ? DeviceReport : require('../../device/report.js');
  const mib = 2 ** 20;
  const maxBytes = Device.maxBytes;
  const statusText = {
    picked: 'Cache selected',
    fits: 'Initial plan fit',
    no_room: 'No room for a cache',
    no_offload: 'Too little device memory',
    no_layer: 'No eligible layer',
    failed: 'Measurement failed',
    unchanged: 'No cache selected',
    no_device: 'No offload device',
    no_experts: 'No routed experts',
    tensor: 'Unsupported split',
  };
  const hints = {
    fits: 'The fitter kept the original placement. Check the host weights before assuming everything is on your GPU.',
    no_room: 'The fitter couldn’t add a cache with these settings. Try a shorter context, a smaller microbatch or a lower precision KV cache.',
    no_offload: 'Even after moving the experts to RAM, the other buffers and reserve did not fit. Try a smaller model or fewer GPU layers.',
    no_layer: 'A layer needs all its experts in host memory to use the cache. Check for an existing placement override.',
    failed: 'At least one memory trial failed. Check the startup log for the operation or setting the backend rejected.',
    unchanged: 'The fitter kept the starting settings. Inspect the log for an explanation.',
    no_device: 'Check the output of llama-server --list-devices and select a GPU.',
    no_experts: 'This model has no routed experts. The expert cache cannot help here.',
    tensor: 'The expert cache in b13638 does not support tensor parallelism.',
  };
  const publicId = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}\/[a-zA-Z0-9][a-zA-Z0-9._-]{0,159}:[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/;
  const deviceId = /^(?:Vulkan|CUDA)(?:0|[1-9]\d?)$/;
  function expect(ok, error='Incomplete or inconsistent expert cache report. Use the original JSON file.') {
    if (!ok) throw Error(error);
  }
  function count(n, max=2**31, min=0) {
    expect(Number.isSafeInteger(n) && n >= min && n <= max);
    return n;
  }
  function flag(x) {
    expect(typeof x === 'boolean');
    return x;
  }
  function choice(key, options) {
    expect(typeof key === 'string' && options.includes(key));
    return key;
  }
  function pool(rows, bytes) {
    const device = rows.filter(r => r.kind === 'device');
    const host = rows.filter(r => r.kind === 'host');
    expect(device.length && host.length === 1);
    const rest = rows.filter(r => r.kind === 'buffer' || r.kind === 'buffer_type');
    function sum(rows) {
      const result = {};
      let sum = 0;
      for (const k of ['model','context','compute']) {
        const part = rows.reduce((v,r) => v+count(r[k],bytes ? 2**50 : 2**30),0);
        sum += part;
        result[k] = bytes ? Math.floor(part/mib) : part;
      }
      expect(Number.isSafeInteger(sum));
      result.total = bytes ? Math.floor(sum/mib) : rows.reduce((n,r) => n+r.self,0);
      return result;
    }
    const result = {device:sum(device),host:sum([...host,...rest]),devices:device.length,extra:rest.length};
    if (bytes) {
      expect(device.length === 1);
      result.total = count(device[0].total_mib);
      result.free = count(device[0].free_mib,result.total);
    }
    return result;
  }
  function plan(p) {
    expect(Array.isArray(p?.rows) && p.rows.length >= 2 && p.rows.length <= 64);
    for (const row of p.rows) choice(row?.kind,['device','host','buffer']);
    const batch = count(p.batch,8192,1);
    const cacheBytes = count(p.cache_bytes,2**50);
    return {
      batch,ubatch:count(p.ubatch,batch,1),cpu:flag(p.cpu_moe),
      cache:Math.floor(cacheBytes/mib),cacheBytes,mode:choice(p.load_mode,['auto','none','dio']),
      ...pool(p.rows,true),
    };
  }
  function preview(data) {
    expect(data.schema === 'which-gguf-moe-fit/1' && data.engine === 'b13638');
    expect(typeof data.build === 'string' && publicId.test(data.build) && !data.build.includes('..'));
    expect(typeof data.device === 'string' && deviceId.test(data.device));
    expect(typeof data.kv_type === 'string' && /^(?:f16|q8_0|q4_0)(?:\/(?:f16|q8_0|q4_0))?$/.test(data.kv_type));
    expect(typeof data.revision === 'string' && /^[a-f0-9]{40}$/.test(data.revision));
    choice(data.package,data.device.startsWith('Vulkan') ? ['vulkan'] : ['cuda-12.8','cuda-13.5']);
    expect(Array.isArray(data.probes) && data.probes.length >= 1 && data.probes.length <= 8);
    const cpu = flag(data.cpu_moe);
    const fixed = data.fixed_ubatch;
    expect(fixed === null || [128,256,512].includes(fixed));
    const seen = new Set();
    const runs = data.probes.map(test => {
      const ctx = count(test?.context_tokens,1048576,512);
      expect(ctx % 256 === 0 && !seen.has(ctx));
      seen.add(ctx);
      const before = plan(test.before), after = plan(test.after);
      const status = choice(test.status,['picked','fits','no_room','no_offload','no_layer','unchanged','failed']);
      expect(before.cpu === cpu && !before.cacheBytes && (!cpu || after.cpu));
      expect((status === 'picked') === (after.cacheBytes > 0) && (!after.cacheBytes || after.cpu));
      expect(!fixed || (before.ubatch === fixed && after.ubatch === fixed));
      return {ctx,status,before,after,software:flag(test.software),integrated:flag(test.integrated)};
    });
    return {type:'preview',build:data.build,revision:data.revision,device:data.device,kv:data.kv_type,
      reserve:count(data.reserve_mib,1048576),threads:count(data.threads,512,1),fixed,cpu,runs};
  }

  const reasons = [
    [/^the model fits in the device memory\b/,'fits'],
    [/^the devices have no room for a MoE cache\b/,'no_room'],
    [/^the model does not fit in the device memory\b/,'no_offload'],
    [/^no layer keeps all of its experts\b/,'no_layer'],
    [/^failed to measure the memory use\b/,'failed'],
    [/^no device to offload to\b/,'no_device'],
    [/^the model has no experts\b/,'no_experts'],
    [/^the MoE cache does not support tensor parallelism\b/,'tensor'],
  ];
  function selected(text) {
    const a = text.match(/^same as: (-cmoe )?--moe-cache-mib (\d{1,9}) --moe-cache-cpu-share ([01](?:\.\d{1,6})?) -lm (auto|none|mmap|mmap\+mlock|mlock|dio) -t (\d{1,5}) -tb (\d{1,5}) -ub (\d{1,7})(?: -b (\d{1,7}))?(?: --spec-draft-n-ubatch (\d{1,7}))?$/);
    expect(a,'The “same as” line is incomplete or from a different version. Include a complete b13638 selection.');
    expect(+a[3] <= 1);
    return {status:'picked',cache:count(+a[2]),share:+a[3],mode:a[4],moved:!!a[1],
      threads:count(+a[5],65536,1),batchThreads:count(+a[6],65536,1),ubatch:count(+a[7],1048576,1),
      batch:a[8] ? count(+a[8],1048576,1) : null,draft:a[9] ? count(+a[9],1048576,1) : null};
  }
  function extract(text) {
    const lines = text.split('\n');
    expect(lines.length <= 100000,'Use a shorter excerpt from one server start.');
    let last = null, countRuns = 0, size = null, budget = null, kept = false;
    let message = false, header = false, tableStart = -1, standalone = false;
    let software = false;
    for (let i=0;i<lines.length;i++) {
      if (lines[i].length > 65536) continue;
      let line = lines[i].trim();
      if (line.startsWith('{')) {
        let obj;
        try { obj=JSON.parse(line); } catch { continue; }
        if (obj?.type === 'fit_memory_breakdown' && obj.data?.unit === 'MiB') {
          if (last) tableStart=i;
          if (Array.isArray(obj.data.rows) && obj.data.rows.some(r => r?.kind === 'device' &&
            typeof r.description === 'string' && /\b(?:llvmpipe|lavapipe)\b/i.test(r.description))) software=true;
          continue;
        }
        if (obj?.type !== 'log' || typeof obj.msg !== 'string') continue;
        line=obj.msg.trim();
      }
      if (line.length>2048) continue;
      line=line.replace(/\x1b\[[\d;]*m/g,'').trim();
      if (last && /\|\s*memory breakdown \[MiB\]\s*\|/.test(line)) tableStart=i;
      if (/\bllama_fit_params:/.test(line)) standalone=true;
      if (/\bggml_vulkan:.*\b(?:llvmpipe|lavapipe)\b/i.test(line)) software=true;
      const marker=line.match(/^(?:[0-9:.+\- ]{1,32}\s+)?(?:[IEWDTF]\s+)?common_moe_cache_fit:\s*(.{1,1600})$/);
      if (!marker) continue;
      const value=marker[1].trim().replace(/\s+/g,' ');
      message=true;
      if (value.startsWith('MoE cache arguments,')) {
        expect(!header && !last,'Include just one server start at a time.');
        header=true;
      }
      if (value.startsWith('same as:')) {
        last=selected(value);
        expect(size===null || last.cache===size,'The cache size and “same as” line disagree.');
        countRuns++;
      } else if (value.startsWith('--moe-cache-mib')) {
        const spec=value.match(/^--moe-cache-mib\s*:\s*(\d{1,9})\b/);
        expect(spec && size===null && !last,'Include one complete cache selection.');
        size=count(+spec[1]);
        kept=value.endsWith('kept as given');
        const detail=value.match(/\((\d+) free - (\d+) model - (\d+) context - (\d+) compute - (\d+) margin - (\d+), at most the (\d+) MiB of host weights\)$/);
        if (detail) {
          const [free,model,context,compute,margin,extra,cap]=detail.slice(1).map(n=>count(+n));
          budget={free,model,context,compute,margin,extra,cap};
        }
      } else {
        const reason=reasons.find(([pattern])=>pattern.test(value));
        if (reason) {
          if (last?.status === 'failed' && reason[1] !== 'failed') continue;
          last={status:reason[1],cache:null};
          countRuns++;
        }
      }
    }
    expect(countRuns<=1,'Several cache decisions found. Include just one server start at a time.');
    if (!last && standalone) throw Error('This is a llama-fit-params report. In b13638 it skips automatic cache selection. Use the local preview or a llama-server startup log.');
    if (!last && message) throw Error('Include the final “same as” line or the message saying why no cache was chosen.');
    expect(last,'Open a local preview JSON or a startup log with common_moe_cache_fit lines. Run llama-server with --moe-cache-fit.');
    let memory=null, incomplete=false;
    if (tableStart>=0) {
      try {
        const section=lines[tableStart].trim().startsWith('{') ? lines[tableStart] : lines.slice(tableStart,tableStart+70).join('\n');
        const parsed=Device.parse(section);
        memory=pool(parsed.runs[0].rows,false);
      } catch {
        incomplete=true;
      }
    }
    return {type:'log',runs:[{...last,software,kept,budget,memory,incomplete}]};
  }
  function parse(text) {
    expect(typeof text==='string' && text.length <= maxBytes &&
      new TextEncoder().encode(text).length <= maxBytes,'Choose a file or log excerpt up to 5 MiB.');
    const input=text.trim();
    if (input.startsWith('{')) {
      let obj;
      try { obj=JSON.parse(input); } catch { /* JSONL or text can start with one object. */ }
      if (obj?.schema) return preview(obj);
    }
    return extract(input);
  }
  function flags(data, run) {
    expect(data.type==='preview' && data.runs.includes(run));
    const [key,val=key]=data.kv.split('/');
    const ub=data.fixed ? ' -ub '+data.fixed : '';
    return '-dev '+data.device+' -ngl all -np 1 --fit off --fit-target '+data.reserve+
      ' -c '+run.ctx+' -fa on -ctk '+key+' -ctv '+val+' --no-repack -t '+data.threads+' -tb '+
      data.threads+(data.cpu ? ' --cpu-moe' : '')+ub+' --moe-cache-fit';
  }
  function csv(data) {
    const result=[['context_tokens','status','phase','cache_request_mib','ubatch','device_mib','host_other_mib','device_weights_mib','device_context_mib','device_compute_mib','host_weights_mib']];
    function row(run, phase, cache, ubatch, plan) {
      result.push([run.ctx,run.status,phase,cache,ubatch,plan?.device.total,plan?.host.total,
        plan?.device.model,plan?.device.context,plan?.device.compute,plan?.host.model]);
    }
    for (const run of data.runs) {
      if (data.type==='preview') {
        for (const name of ['before','after']) row(run,name,run[name].cache,run[name].ubatch,run[name]);
      } else row(run,'log',run.cache,run.ubatch,run.memory);
    }
    return result.map(r=>r.join(',')+'\n').join('');
  }
  return {parse,csv,flags,statusText,hints,maxBytes};
})();
if (typeof module !== 'undefined') module.exports=ExpertFit;
