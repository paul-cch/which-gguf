const test = require('node:test');
const assert = require('node:assert/strict');
const Input = require('../docs/inspect-core.js');
const Fit = require('../docs/engine.js');

const repo = 'publisher/example-GGUF', revision = 'a'.repeat(40);
const first = 'Q4/file-00001-of-00002.gguf', second = first.replace('00001','00002');
const manifest = {
  id:repo, sha:revision, private:false, gated:false, siblings:[
    {rfilename:first, size:3000000000}, {rfilename:second, size:1200000000},
    {rfilename:'weights.gguf',size:123456789}, {rfilename:'mmproj.gguf',size:123456},
    {rfilename:'mtp/model-Q8_0.gguf',size:123456}, {rfilename:'model-draft.gguf',size:123456},
    {rfilename:'x;other.gguf',size:1000}, {rfilename:'--option.gguf',size:2000},
    {rfilename:'../unsafe.gguf',size:1000}, {rfilename:'README.md',size:50},
    {rfilename:'miss-00001-of-00002.gguf',size:2222},
  ]
};

test('accept only public Hub routes and drop query strings and fragments', () => {
  const clean = 'https://huggingface.co/' + repo + '/blob/' + revision + '/' + second;
  const u = Input.parseLink(clean.replace('/blob/','/resolve/') + '?download=1&token=discard#foo');
  assert.deepEqual(u,{repo,revision,path:second});
  assert.equal(Input.publicURL(u),clean);
  assert.deepEqual(Input.parseLink(repo),{repo,revision:'main',path:''});
  assert.deepEqual(Input.parseLink('https://hf.co/'+repo+'/tree/branch/Q4'),{repo,revision:'branch',path:'',folder:'Q4'});
  for (const bad of ['file:///tmp/x.gguf','http://huggingface.co/'+repo,'https://hf.co.bad.example/'+repo,
    'https://user@hf.co/'+repo,'https://hf.co:8443/'+repo, 'spaces/x','datasets/y',
    'https://hf.co/foo/bar/resolve/main/%2D%2Doption.gguf', 'https://hf.co/foo/bar/blob/main/a%20b.gguf',
    'https://hf.co/foo/bar/resolve/main/file.zip','https://hf.co/datasets/foo/bar']) {
    assert.throws(() => Input.parseLink(bad));
  }
});

test('parse model hf:// URIs without forwarding paths or credentials to a different host', () => {
  for (const prefix of ['hf://','hf://models/']) {
    assert.deepEqual(Input.parseLink(prefix+repo+'/'), {repo,revision:'main',path:''});
    for (const path of [first,second, 'path/file.GGUF']) {
      const file = Input.parseLink(prefix+repo+'@'+revision+'/'+path);
      assert.deepEqual(file,{repo,revision,path});
      assert.equal(Input.publicURL(file),'https://huggingface.co/'+repo+'/blob/'+revision+'/'+path);
    }
    for (const bad of [repo+'@dev',repo+'@',repo+'@'+revision.toUpperCase(),repo+'//',
      repo+'/../f.gguf',repo+'/%2E%2E/f.gguf',repo+'/x.txt',repo+'/x.gguf?secret',
      'buckets/'+repo+'/x.gguf','spaces/'+repo,'datasets/'+repo, 'user:pass@'+repo]) {
      assert.throws(() => Input.parseLink(prefix+bad));
    }
  }
  for (const bad of ['buckets/example','https://hf.co/buckets/example',
    'https://huggingface.co/buckets/example/resolve/main/a.gguf','hf://models/foo']) {
    assert.throws(() => Input.parseLink(bad));
  }
});

test('folder URLs stay in the requested revision and directory when reading a Hub manifest',()=>{
  const url='https://huggingface.co/'+repo+'/tree/'+revision+'/Q4';
  const query=Input.parseLink(url+'?download=true#discard');
  assert.equal(Input.publicURL(query),url);
  const extended={...manifest,siblings:[...manifest.siblings,{rfilename:'Q4X/other.gguf',size:98765}]};
  const found=Input.manifest(extended,query);
  assert.equal(found.length,1);
  assert.deepEqual(found[0].files.map(f=>f.path),[first,second]);
  assert.throws(()=>Input.manifest(extended,{...query,folder:'Q4/missing'}),/No complete/);
  assert.throws(()=>Input.manifest({...extended,sha:'b'.repeat(40)},query),/different revision/);
  assert.equal(Input.publicURL(Input.parseLink(url+'/part')),url+'/part');
});

test('accept a single local file or a complete numbered set and sort by shard', () => {
  const files = [second,first].map(s => ({name:s.split('/')[1],size:99}));
  assert.deepEqual(Input.localFiles(files),[files[1],files[0]]);
  assert.equal(Input.localFiles([{name:'family model v4.gguf',size:50}]).length,1);
  assert.equal(Input.safePath('family model v4.gguf'),false);
  for (const bad of [[],[files[0]], [files[0],files[0]], [{name:'a.txt',size:25}], [{name:'a.gguf',size:8}],
    [{name:'a-00001-of-00033.gguf',size:25}], [{name:'a-00000-of-00001.gguf',size:25}]]) {
    assert.throws(() => Input.localFiles(bad));
  }
});

test('select a complete split build from a link to part two and pin every file', () => {
  const query = {repo,revision:'main',path:second};
  const [build] = Input.manifest(manifest,query);
  assert.equal(build.revision,revision);
  assert.deepEqual(build.files.map(f => f.path),[first,second]);
  assert.deepEqual(Input.remoteBudget(build.files),[20*2**20,256*1024]);
  const cmd = Fit.command(build,build,Fit.defaults,true);
  assert.ok(cmd.includes(first+' '+second+' --revision '+revision));
  assert.ok(cmd.includes('llama-cli -m gguf-aaaaaaaa/'+first));
  assert.equal(Input.manifest(manifest,{repo,path:''}).length,2);
  for (const bad of [{private:true},{gated:'manual'},{sha:'main'},{id:'other/repo'},{siblings:[]}]) {
    assert.throws(() => Input.manifest({...manifest,...bad},query));
  }
});

test('URL inspection omits credentials and refuses full, incorrect or unbounded file responses', async t => {
  const build = {repo,revision,files:[{path:'model.gguf',bytes:32}]};
  const range = {'content-range':'bytes 0-31/32'};
  let response;
  const request = t.mock.method(globalThis,'fetch',async () => response);
  response = new Response(new Uint8Array(32),{status:206,headers:range});
  assert.equal((await Input.prefix(build,0)).byteLength,32);
  const [url,opts] = request.mock.calls[0].arguments;
  assert.equal(url,'https://huggingface.co/'+repo+'/resolve/'+revision+'/model.gguf');
  assert.equal(opts.headers.Range,'bytes=0-31');
  assert.equal(opts.credentials,'omit');
  assert.equal(opts.referrerPolicy,'no-referrer');
  for (const r of [
    new Response(new Uint8Array(32),{status:200}),
    new Response(new Uint8Array(32),{status:206,headers:{'content-range':'bytes 0-31/44'}}),
    new Response(new Uint8Array(31),{status:206,headers:range}),
    new Response(new Uint8Array(33),{status:206,headers:range}),
    new Response(new Uint8Array(32),{status:206,headers:{...range,'content-length':'33'}}),
  ]) { response = r; await assert.rejects(Input.prefix(build,0)); }
  const bad = {...build,files:[{path:'../private.gguf',bytes:32}]};
  await assert.rejects(Input.prefix(bad,0));
  assert.equal(request.mock.callCount(),6);
});

test('parse only consistent planner rows and never display an invented context', () => {
  const meta = 'llama 4096 3612000 24 0';
  const valid = 'q8_0 2048 100 200 300 50';
  const report = Input.decodePlan([meta,valid]);
  assert.deepEqual(report.plans,[{kv:'q8_0',ctx:2048,model:100,state:200,compute:300,total:600}]);
  for (const bad of [[meta], [meta,valid,valid], [meta,valid.replace('2048','8192')],
    [meta,valid.replace('2048','3072')], [meta,valid.replace('q8_0','x')],
    [meta,valid.replace(' 50',' 150')], [meta,valid.replace('200','-1')],
    [meta,valid.replace('100','9007199254740991')], ['<script> 4096 100 1 0',valid]]) {
    assert.throws(() => Input.decodePlan(bad));
  }
});

test('nine cache pairs retain the order of the llama.cpp flags, including split downloads', () => {
  const rows = ['qwen3 262144 4000000000 36 0'];
  const names = ['f16','q8_0','q4_0'];
  for (const k of names) for (const v of names) {
    const kv = k === v ? k : k + ':' + v;
    assert.deepEqual(Fit.cachePair(kv),[k,v]);
    const cmd = Fit.command({repo,revision},{files:[{path:first},{path:second}]},{...Fit.defaults,kv},true);
    assert.ok(cmd.includes(first + ' ' + second + ' --revision ' + revision));
    assert.ok(cmd.includes(' -ctk ' + k + ' -ctv ' + v + ' '));
    for (const n of Fit.contexts) rows.push([kv,n,100,200,300,0].join(' '));
  }
  const {plans} = Input.decodePlan(rows);
  assert.equal(plans.length,72);
  assert.equal(new Set(plans.map(p => p.kv)).size,9);
  for (const bad of [null,'','q4_0:q4_0','q4_0:','q4_0:q5_0','q4_0:q8_0:f16','q8_0:q4_0;pwd','q8_0:q4_0\n']) {
    assert.throws(() => Fit.cachePair(bad));
    assert.throws(() => Input.decodePlan([rows[0],bad + ' 2048 100 200 300 0']));
  }
  assert.throws(() => Input.decodePlan([...rows,rows[2]]));
});

test('model-card badges point to the public setup and reject other URLs', () => {
  const host = 'https://paulccg-which-gguf.static.hf.space/';
  const app = host + '#' + Fit.encode({...Fit.defaults,quant:'Q4_K_M'});
  const inspector = host + 'inspect.html#' + new URLSearchParams({
    url: Input.publicURL({repo,revision,path:first}), ctx:8192, kv:'q8_0', memory:16, reserve:3,
  });
  for (const link of [app,inspector]) assert.ok(Fit.badge(link).endsWith(']('+link+')'));
  const mixed = 'https://paul-cch.github.io/which-gguf/inspect.html#ctx=2048&kv=q8_0%3Aq4_0';
  assert.ok(Fit.badge(mixed).endsWith(']('+mixed+')'));
  assert.throws(() => Fit.badge(mixed.replace('/which-gguf/', '/other/')));
  assert.throws(() => Fit.badge('https://example.com/'));
  assert.throws(() => Fit.badge(app+') [other](https://example.com/'));
});

test('weight comparison requires matching lengths and header digests for every shard', async () => {
  const {createHash} = require('node:crypto');
  const bytes = new Uint8Array(64).buffer;
  const digest = createHash('sha256').update(new Uint8Array(32)).digest('hex');
  const registry = {'4096-2048':[[3000,3500,[[32,digest],[32,digest]]]]};
  const parts = [{size:4096,bytes},{size:2048,bytes}];
  assert.deepEqual(await Input.matchingWeights(parts,registry),{browser:3000,linux:3500});
  assert.equal(await Input.matchingWeights(parts.slice(0,1),registry),null);
  const changed = bytes.slice(0);
  new Uint8Array(changed)[0] = 1;
  assert.equal(await Input.matchingWeights([parts[0],{size:2048,bytes:changed}],registry),null);
  assert.equal(await Input.matchingWeights([parts[0],{size:2048,bytes:bytes.slice(0,31)}],registry),null);
});

test('combined MTP files remain selectable without listing known draft sidecars', () => {
  const full = 'Family-6GB-TQ1_0-MTP.gguf';
  const names = [full, 'mtp-Model-Q4_0.gguf', 'MTP/weights.gguf', 'dflash2-model.gguf',
    'DSpark-model.gguf', 'eagle3-draft.gguf', 'other/model-draft.gguf', 'mmproj-Q8_0.gguf'];
  const files = names.map(rfilename => ({rfilename, size:6440000000}));
  const query = {repo, path:'', revision:'main'};
  const list = Input.manifest({...manifest, siblings:files}, query);
  assert.deepEqual(list.map(b => b.files[0].path), [full]);
  assert.equal(Input.manifest({...manifest, siblings:files}, {...query,path:full}).length,1);
});

test('distinguish embedded NextN weights, empty declarations and unsupported reports', () => {
  const line = 'nextn embedded 65 1 15 238983168 1 1 1 1 0 1 0 0';
  const read = s => Input.decodeNextn(s,64,6402709280);
  assert.deepEqual(read(line), {status:'embedded', count:1, tensors:15, bytes:238983168,
    ownEmbedding:false, ownNorm:true, ownOutput:false});
  assert.equal(read('nextn empty 65 1 0 0 1 0 0 0 0 0 0 0').status, 'empty');
  assert.equal(read('nextn none 64 0 0 0 1 0 0 0 0 0 0 0').status, 'none');
  assert.equal(read('nextn partial 65 1 12 3000 1 1 0 1 0 1 0 0').status, 'partial');
  for (const bad of [undefined, '', line + ' 0', line.replace('65','64'), line.replace('15','1'),
    line.replace('238983168','99999999999'), line.replace('238983168','-1'),
    line.replace(' 1 1 1 1 ',' 0 1 1 1 '), line.replace(' 1 1 1 1 ',' 1 1 0 1 '),
    line.replace('embedded','<script>'), line.replace('embedded','empty'), line.replace(/0$/,'2')]) {
    assert.equal(read(bad),null);
  }
});

test('the Nanbeige targets and the offload range survive the inspector and command builder', () => {
  const model = Input.decodePlan(['nanbeige 524288 4170000000 44 0',
    'q5_1 16384 100 200 300 0','q8_0:q5_1 16384 100 220 301 0']);
  model.name='model.gguf';
  for (const p of model.plans) {
    const [k,v] = Fit.cachePair(p.kv);
    assert.equal(v,'q5_1');
    assert.equal(k,p.kv.split(':')[0]);
    const cmd = Input.deviceCommand(model,p,true,true).command;
    assert.ok(cmd.includes(' --kv '+p.kv.replace(':','/')+' --gpu-layers 0..45 --save fit.json'));
    assert.match(Input.deviceCommand({...model,layers:200},p,false,true).command,/--gpu-layers 0\.\.128 /);
  }
});

test('GPU command pins a complete build and carries every cache pair into the device tool', () => {
  const [remote] = Input.manifest(manifest, {repo,revision,path:second});
  const plans = Input.cachePairs.map(kv => ({ctx:32768,kv}));
  for (const plan of plans) {
    const model = {layers:41,remote,plans,name:'ignored;wrong.gguf'};
    for (const extension of [false,true]) {
      const result = Input.deviceCommand(model,plan,extension);
      const exe = extension ? 'hf gguf fit' : 'python3 -I which-gguf-device.pyz';
      assert.equal(result.command,exe+' --hub https://huggingface.co/'+repo+'/blob/'+revision+'/'+first+
        ' -c 32768 --kv '+plan.kv.replace(':','/')+' --gpu-layers 0,20,all --save fit.json');
      assert.equal(result.placeholder,false);
      for (const range of [false,true]) {
        const picked=Input.deviceCommand(model,plan,extension,range,true);
        const arg=range ? '--pick --gpu-layers 0..42' : '--pick';
        assert.equal(picked.command,result.command.replace('--gpu-layers 0,20,all',arg));
      }
    }
    for (const changed of [{repo:'file:///tmp/x'}, {revision:'main'}, {files:[{path:'bad;file.gguf'}]}]) {
      assert.throws(()=>Input.deviceCommand({...model,remote:{...remote,...changed}},plan));
    }
    assert.throws(()=>Input.deviceCommand(model,{...plan,ctx:4096}));
  }
});

test('local GPU command never sends names or accepts shell punctuation', () => {
  const selected = {ctx:2048,kv:'q4_0:q8_0'};
  for (const name of ['bad;command.gguf','a/b.gguf','line\nbreak.gguf','--weird-name.gguf','-arg.gguf','my file.gguf',first]) {
    const line = Input.deviceCommand({layers:1,name,plans:[selected]},selected);
    assert.deepEqual(line,{placeholder:true,command:'python3 -I which-gguf-device.pyz --file ./model.gguf --offline -c 2048 --kv q4_0/q8_0 --gpu-layers 0,all --save fit.json'});
  }
  const ok = Input.deviceCommand({layers:16,name:'my-model.gguf',plans:[selected]},selected,true);
  assert.equal(ok.command,'hf gguf fit --file ./my-model.gguf --offline -c 2048 --kv q4_0/q8_0 --gpu-layers 0,8,all --save fit.json');
});
