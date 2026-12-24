/* GGUF layout comparison. Equal names, shapes and types cannot establish equal weights. */
'use strict';
const GGUFDelta = (() => {
  const orderNames = new Intl.Collator('en',{numeric:true}).compare;
  const nameOK = /^[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}$/;
  const valid = x => Number.isSafeInteger(x) && x >= 0;
  const integer = x => valid(x) && x > 0;
  const same = (a,b) => a.length === b.length && a.every((x,i) => x === b[i]);
  const require = (ok,reason) => { if (!ok) throw Error(reason || 'The tensor directory did not pass its size checks.'); };
  const roles = [
    ['experts','Routed expert matrices'], ['shared','Shared expert matrices'],
    ['attention','Attention'], ['token','Input embedding'], ['head','Output weight'],
    ['lookup','Per-layer embedding'], ['other','Other tensors']
  ];
  function role(name) {
    if (name === 'token_embd.weight') return 'token';
    if (name === 'output.weight') return 'head';
    if (name === 'per_layer_token_embd.weight') return 'lookup';
    if (/^blk\.\d+\.ffn_(gate_up|gate|up|down)_exps\.weight$/.test(name)) return 'experts';
    if (/^blk\.\d+\.ffn_(gate_up|gate|up|down)_shexp\.weight$/.test(name)) return 'shared';
    if (/^blk\.\d+\.attn_/.test(name)) return 'attention';
    return 'other';
  }
  function tensor(name,shape,format,part,offset) {
    const [type,block,stored] = format;
    require(nameOK.test(name) && /^[A-Z0-9_]{1,30}$/.test(type));
    require(shape.length === 4 && shape.every(integer) && integer(block) && integer(stored) && shape[0] % block === 0);
    const elements = shape.reduce((x,y) => x*y,1), size = elements / block * stored;
    require(integer(elements) && integer(size) && integer(part) && valid(offset) && valid(offset+size));
    return {name,shape,type,elements,size,part,offset};
  }
  function arrange(info,parts) {
    const tensors = new Map(), types = new Map();
    let bytes = 0, payload = 0, elements = 0;
    require(parts.length >= 1 && parts.length <= 32);
    for (const [i,part] of parts.entries()) {
      const {start,alignment,size,items} = part;
      require(valid(start) && start >= 24 && start <= size && integer(size) && size < 2**40);
      require(integer(alignment) && alignment <= 65536 && (alignment & (alignment-1)) === 0);
      require(items.length === 0 || start % alignment === 0);
      let end = start;
      for (const item of items) {
        const offset = Math.ceil(end / alignment)*alignment;
        const row = tensor(item.name,item.shape,item.format,i+1,offset);
        if ('offset' in item) require(item.offset === offset && item.size === row.size && item.elements === row.elements);
        require(!tensors.has(row.name),'Two tensors have the same name. Check the parts.');
        tensors.set(row.name,row);
        end = offset + row.size;
        elements += row.elements;
        payload += row.size;
        const total = types.get(row.type) || {type:row.type,bytes:0,elements:0,tensors:0};
        total.bytes += row.size;
        total.elements += row.elements;
        total.tensors++;
        types.set(row.type,total);
      }
      require(end <= size && size - end < alignment,'File size disagrees with the directory. Check for an incomplete download.');
      bytes += size;
    }
    require(tensors.size && integer(elements) && integer(bytes) && payload <= bytes);
    return {...info,tensors,types,bytes,payload,elements,overhead:bytes-payload};
  }

  function index(doc) {
    require(doc.schema === 1 && doc.types.length < 256);
    const builds = new Map(), models = new Map();
    for (const [model,repo,revision,quant,arch,tags] of doc.builds) {
      const key = repo+':'+quant;
      require(!builds.has(key) && /^[\w.-]+\/[\w.-]+$/.test(repo) && /^[a-f0-9]{40}$/.test(revision));
      const files = tags.map(([sha,path]) => {
        require(/^[a-f0-9]{64}$/.test(sha) && Object.hasOwn(doc.parts,sha) && typeof path === 'string');
        return {sha,path,bytes:doc.parts[sha][2]};
      });
      const bytes = files.reduce((s,f) => s+f.bytes,0);
      const info = {model,repo,revision,quant,arch,files,key,bytes,source:'catalog'};
      builds.set(key,info);
      if (!models.has(model)) models.set(model,[]);
      models.get(model).push(info);
    }
    for (const list of models.values()) list.sort((a,b) => a.bytes-b.bytes || a.key.localeCompare(b.key));
    function open(key) {
      const info = builds.get(key);
      require(info,'This build is missing from this snapshot.');
      const parts = info.files.map(f => {
        const [start,alignment,size,ids] = doc.parts[f.sha];
        const items = ids.map(id => {
          require(valid(id) && doc.types[id%256] && doc.shapes[Math.floor(id/256)]);
          const [name,...shape] = doc.shapes[Math.floor(id/256)];
          return {name,shape,format:doc.types[id%256]};
        });
        return {start,alignment,size,items};
      });
      return arrange(info,parts);
    }
    return {builds,models,open,snapshot:doc.snapshot};
  }

  // Parse only the bounded tabular output of the isolated GGUF reader.
  function read(lines,files) {
    let pos = 0, actual = 0, arch = '';
    const counts = [];
    const number = s => {
      require(/^(?:0|[1-9]\d*)$/.test(s) && valid(Number(s)));
      return Number(s);
    };
    const parts = files.map(({bytes,read},i) => {
      const fields = lines[pos++].split('\t');
      require(fields.length===7);
      const [count,start,alignment,part,n] = fields.slice(0,5).map(number);
      require((actual+=count) <= 100000 && start <= read && read <= bytes);
      require(part===i && (n===files.length || (n===0 && files.length===1)),'The split numbers disagree. Select one complete model.');
      if (fields[5] !== '-1') counts.push(number(fields[5]));
      if (fields[6] !== '-') {
        require(nameOK.test(fields[6]) && (!arch || arch===fields[6]),'The files report different model architectures.');
        arch=fields[6];
      }
      const items = [];
      for (let j=0;j<count;j++) {
        const [name,kind,...raw] = lines[pos++].split('\t');
        require(raw.length===9);
        const [elements,offset,size,d0,d1,d2,d3,block,stored] = raw.map(number);
        items.push({name,shape:[d0,d1,d2,d3],format:[kind.toUpperCase(),block,stored],
                    elements,offset:start+offset,size});
      }
      return {start,alignment,size:bytes,items};
    });
    require(pos===lines.length && counts.every(c => c===actual),'Total tensor count disagrees with the shard headers.');
    return arrange({arch,files,source:'local'},parts);
  }

  function compare(a,b) {
    const rows = [], changes = new Map();
    const counts = {same:0,changed:0,shape:0,added:0,removed:0};
    let matched = 0, changed = 0, extra = 0;
    for (const name of new Set([...a.tensors.keys(),...b.tensors.keys()])) {
      const left = a.tensors.get(name), right = b.tensors.get(name);
      const status = !left ? 'added' : !right ? 'removed' : !same(left.shape,right.shape) ? 'shape' :
        left.type === right.type ? 'same' : 'changed';
      const delta = (right?.size||0) - (left?.size||0);
      const id = [status,left?.type||'',right?.type||''].join('/');
      const category = role(name);
      const row = {name,left,right,status,delta,id,category};
      counts[status]++;
      rows.push(row);
      extra += delta;
      const group = changes.get(id) || {id,from:left?.type,to:right?.type,status,count:0,delta:0,fromElements:0,toElements:0,fromBytes:0,toBytes:0};
      group.count++;
      group.delta += delta;
      group.fromBytes += left?.size||0;
      group.toBytes += right?.size||0;
      group.fromElements += left?.elements||0;
      group.toElements += right?.elements||0;
      changes.set(id,group);
      if (status === 'same' || status === 'changed') matched += left.elements;
      if (status === 'changed') changed += left.elements;
    }
    const overhead = b.overhead - a.overhead;
    require(extra+overhead===b.bytes-a.bytes && matched<=Math.min(a.elements,b.elements));
    const order = (x,y) => Math.abs(y.delta)-Math.abs(x.delta);
    rows.sort((x,y) => order(x,y) || ((y.left?.size||y.right.size)-(x.left?.size||x.right.size)) || orderNames(x.name,y.name));
    const transitions = [...changes.values()].sort((x,y) => order(x,y) || (y.fromBytes+y.toBytes)-(x.fromBytes+x.toBytes));
    return {a,b,rows,changes:transitions,counts,matched,changed,overhead,delta:b.bytes-a.bytes,
            full:matched===a.elements && matched===b.elements};
  }
  function csv(rows) {
    const columns = ['tensor_name','comparison','category','change_bytes'];
    for (const side of ['a','b']) {
      for (const key of ['type','ne0','ne1','ne2','ne3','elements','tensor_bytes','part','file_offset']) columns.push(side+'_'+key);
    }
    const fields = tensor => tensor ? [tensor.type,...tensor.shape,tensor.elements,tensor.size,tensor.part,tensor.offset] : Array(9).fill('');
    // Name, status and category fields have an allowlisted alphabet. Paths are omitted.
    const lines = rows.map(r => [r.name,r.status,r.category,r.delta,...fields(r.left),...fields(r.right)].join(','));
    return [columns.join(','),...lines,''].join('\n');
  }
  return {index,read,compare,role,roles,csv};
})();
if (typeof module !== 'undefined') module.exports = GGUFDelta;
