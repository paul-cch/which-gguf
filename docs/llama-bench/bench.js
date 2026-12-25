/* Read llama-bench output. Only the numeric fields in share() can leave the page. */
'use strict';

const Bench = (csv => {
  const byteLimit = 4 * 1024 * 1024, rowLimit = 2000;
  const fail = message => { throw Error(message); };
  const clean = label => typeof label === 'string' ?
    label.replace(/[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]/g,'').trim().slice(0,110) : '';
  const tokenCount = n => Number.isSafeInteger(n) && n >= 0 && n <= 1e9;
  const speed = rate => Number.isFinite(rate) && rate > 0 && rate <= 1e9;
  const numeric = v => typeof v === 'string' && /^(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?$/.test(v) ? Number(v) : v;
  const title = r => (r.pp ? 'pp'+r.pp : '') + (r.pp && r.tg ? '+' : '') + (r.tg ? 'tg'+r.tg : '');
  const kind = r => r.tg ? r.pp ? 'combined' : 'generation' : 'prompt';
  const skip = new Set(['test_time','samples_ns','samples_ts','avg_ts','avg_ns','stddev_ts','stddev_ns','n_depth']);
  const checkDepth = n => n === null || tokenCount(n);
  const close = (x,y) => Math.abs(x-y) <= 0.000002 + Math.abs(y)*0.000012;

  function validate(r) {
    if (!tokenCount(r.pp) || !tokenCount(r.tg) || r.pp+r.tg===0 ||
        !checkDepth(r.depth) || !speed(r.rate) || !(r.sd===null ||
        (Number.isFinite(r.sd) && r.sd>=0 && r.sd<=1e9)))
      fail('A token count, depth or rate is invalid. Use the original llama-bench report.');
    return r;
  }

  function row(raw) {
    if (!raw || typeof raw!=='object' || Array.isArray(raw) || Object.keys(raw).length>128)
      fail('Expected one object per benchmark row.');
    if (raw.embeddings && !['0','false'].includes(raw.embeddings))
      fail('Embedding speed does not measure text generation. Choose a text benchmark.');
    const r = validate({pp:numeric(raw.n_prompt),tg:numeric(raw.n_gen),
      depth:Object.hasOwn(raw,'n_depth') && raw.n_depth!=='' ? numeric(raw.n_depth) : null,
      rate:numeric(raw.avg_ts),sd:raw.stddev_ts===undefined || raw.stddev_ts==='' ? null : numeric(raw.stddev_ts)});
    const ns = raw.samples_ns, ts = raw.samples_ts;
    const valid = a => Array.isArray(a) && a.length>0 && a.length<=10000;
    if ((ns!==undefined && (!valid(ns) || !ns.every(n => Number.isSafeInteger(n) && n>0))) ||
        (ts!==undefined && (!valid(ts) || !ts.every(speed))) ||
        (ns && ts && ns.length!==ts.length))
      fail('The sample durations or rates are incomplete.');
    // llama-bench averages the individual rates, not the durations.
    if (ns || ts) {
      const rates = ns ? ns.map(n => (r.pp+r.tg)*1e9/n) : ts;
      if (!close(rates.reduce((a,b)=>a+b,0)/rates.length,r.rate) ||
          ts && rates.some((n,i)=>!close(n,ts[i]))) fail('Sample rates disagree with the reported average.');
      r.repeats = rates.length;
    }
    return r;
  }

  function columns(table) {
    const [names,...body] = table;
    if (names.length>128 || names.some(k => !/^[a-zA-Z_]\w*$/.test(k)) || new Set(names).size!==names.length)
      fail('Use a llama-bench CSV with distinct column names.');
    return body.map(fields => {
      if (fields.length!==names.length) fail('A CSV row has the wrong number of columns.');
      return Object.fromEntries(names.map((k,i)=>[k,fields[i]]));
    });
  }

  function markdown(text) {
    const cells = s => s.replace(/^\||\|$/g,'').split('|').map(t=>t.trim());
    const lines = text.split(/\r?\n/).map(s=>s.trim());
    const top = lines.findIndex(s=>s.startsWith('|') && cells(s).includes('test') && cells(s).includes('t/s'));
    if (top<0) fail('Include the llama-bench table header with test and t/s.');
    const headers=cells(lines[top]);
    if (new Set(headers).size!==headers.length || headers.length>128) fail('Check the Markdown column names.');
    const data=[];
    for (const line of lines.slice(top+1)) {
      if (!line.startsWith('|')) continue;
      const fields=cells(line);
      if (fields.every(x=>/^:?-+:?$/.test(x))) continue;
      const values = Object.fromEntries(headers.map((h,i)=>[h,fields[i]]));
      const match = /^(?:pp(\d+)(?:\+tg(\d+))?|tg(\d+))(?:\s+@\s*d(\d+))?$/.exec(values.test);
      const time = /^(\d+(?:\.\d+)?)(?:\s*(?:±|\+\/-)\s*(\d+(?:\.\d+)?))?$/.exec(values['t/s']);
      if (fields.length!==headers.length || !match || !time)
        fail('Use one intact llama-bench table. Keep the test and t/s columns.');
      delete values.test;
      delete values['t/s'];
      data.push({model_type:values.model,backends:values.backend,displayed:JSON.stringify(values),
        n_prompt:Number(match[1]||0),n_gen:Number(match[2]||match[3]||0),n_depth:Number(match[4]||0),
        avg_ts:Number(time[1]),stddev_ts:time[2]===undefined ? undefined : Number(time[2])});
      if (data.length>rowLimit) fail('Choose at most 2,000 tests.');
    }
    return data;
  }

  function parse(text) {
    if (typeof text!=='string' || text.length>byteLimit || new TextEncoder().encode(text).length>byteLimit)
      fail('Choose a report up to 4 MiB.');
    const body = text.trim();
    if (!body) fail('The report is empty.');
    let data,format;
    if (body[0]==='[' || body[0]==='{') {
      try {
        data=JSON.parse(body);
        if (!Array.isArray(data)) data=[data];
        format='JSON';
      } catch {
        const lines=body.split(/\r?\n/).filter(s=>s.trim());
        if (lines.length>rowLimit) fail('Choose at most 2,000 tests.');
        try {data=lines.map(s=>JSON.parse(s));format='JSONL';}
        catch {fail('The JSON is incomplete. Wait for llama-bench to finish writing the file.');}
      }
    } else if (body.split('\n',1)[0].trim().split(',').includes('n_prompt')) {
      const parsed=csv.parse(body,{delimiter:',',skipEmptyLines:true,preview:rowLimit+2});
      if (parsed.errors.length) fail('Check the commas and quotes in the CSV.');
      data=columns(parsed.data);format='CSV';
    } else {data=markdown(body);format='Markdown';}
    if (!data.length || data.length>rowLimit) fail('Choose between 1 and 2,000 tests.');
    const groups=new Map();
    for (const raw of data) {
      const r=row(raw);
      const fields=Object.keys(raw).filter(key=>!skip.has(key)).sort();
      if (fields.some(k=>typeof raw[k]==='object'&&raw[k]!==null)) fail('Unexpected benchmark settings.');
      // Different files, devices, cache types, thread counts or token lengths stay separate.
      const id=JSON.stringify(fields.map(k=>[k,raw[k]]));
      if (!groups.has(id)) {
        const filename=clean(typeof raw.model_filename==='string' ? raw.model_filename.split(/[\\/]/).pop() : '');
        const threads=numeric(raw.n_threads),layers=Number(raw.n_gpu_layers);
        const info=[clean(raw.backends),tokenCount(threads) && threads ? threads+' thread'+(threads===1?'':'s'):'',
          Number.isInteger(layers)&&layers>=-1&&layers<1e6 ? 'ngl '+layers : '',
          clean(raw.type_k) && clean(raw.type_v) ? clean(raw.type_k)+' / '+clean(raw.type_v) : ''];
        groups.set(id,{name:filename || clean(raw.model_type) || 'Unnamed model',info:info.filter(Boolean).join(' · '),points:[]});
      }
      groups.get(id).points.push(r);
    }
    const series=[...groups.values()];
    for (const group of series) group.points.sort((a,b)=>(a.depth??-1)-(b.depth??-1));
    return {series,format,rows:data.length};
  }

  function timing(tokens,rate,minutes) {
    if (!tokenCount(tokens) || !tokens || !speed(rate) || !Number.isFinite(minutes) ||
        minutes<0.1 || minutes>10080) fail('Check the token count, generation speed and time budget.');
    return {seconds:tokens/rate,required:tokens/(60*minutes),budget:rate*minutes*60};
  }

  // Only test sizes, starting depths, rates and their reported standard deviations.
  function share(points) {
    if (!Array.isArray(points) || !points.length || points.length>20) fail('Share 1–20 readings at once.');
    const t=title(validate(points[0]));
    const cells=points.map(point=>{
      if (title(validate(point))!==t) fail('Select one test size to share.');
      return [point.depth??'x',point.rate,point.sd??'x'].join(',');
    });
    return '#bench=1&pp='+points[0].pp+'&tg='+points[0].tg+'&data='+cells.join('_');
  }

  function shared(hash) {
    if (typeof hash!=='string'||hash.length>2048||!hash.startsWith('#bench=1&')) fail('This shared link is invalid.');
    const p=new URLSearchParams(hash.slice(1));
    const cells=p.get('data')?.split('_')||[];
    const points=cells.map(cell=>{
      const [d,n,v]=cell.split(',');
      return validate({pp:numeric(p.get('pp')),tg:numeric(p.get('tg')),depth:d==='x'?null:numeric(d),
        rate:numeric(n),sd:v==='x'?null:numeric(v)});
    });
    if (share(points)!==hash) fail('This shared link is invalid.');
    return {format:'Shared',rows:points.length,series:[{name:'Shared figures',info:'Unverified · model and device omitted',points}]};
  }
  return {parse,kind,title,timing,share,shared,byteLimit,rowLimit};
})(typeof module==='undefined' ? Papa : require('./papaparse.min.js'));

if (typeof module!=='undefined') module.exports=Bench;
