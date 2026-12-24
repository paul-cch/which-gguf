/* Each row is an independently pinned file, even when two rows share a digest. */
'use strict';
const Projectors = (() => {
  const size = 902802368;
  const digest = /^[a-f0-9]{64}$/;
  function index(rows) {
    const byKey = new Map(), bySHA = new Map(), lengths = new Set();
    for (const [repo,rev,path,bytes,sha,order] of rows) {
      const key = repo + '/' + path;
      if (!/^[\w.-]+\/[\w.-]+$/.test(repo) || !/^[a-f0-9]{40}$/.test(rev) ||
          !path.split('/').every(part => /^[\w][\w.-]*$/.test(part)) ||
          !path.endsWith('.gguf') || !digest.test(sha) || !['A','B'].includes(order) ||
          !Number.isSafeInteger(bytes) || bytes <= size || bytes > size+65536 ||
          byKey.has(key)) throw Error('Check the file index');
      const header = bytes-size;
      const link = 'https://huggingface.co/'+repo+'/blob/'+rev+'/'+path;
      const item = {key,repo,rev,path,bytes,sha,order,header,link};
      const records = bySHA.get(sha) || [];
      if (records.some(r => r.bytes !== bytes || r.order !== order)) throw Error('Conflicting file entries');
      byKey.set(key,item);
      records.push(item);
      bySHA.set(sha,records);
      lengths.add(bytes);
    }
    function lookup(hash,bytes) {
      const normalized = hash.trim().toLowerCase();
      if (!digest.test(normalized)) throw Error('Enter all 64 characters of the SHA-256.');
      const rows = bySHA.get(normalized) || [];
      return rows.filter(x => bytes === undefined || x.bytes === bytes);
    }
    const match = repo => [...byKey.values()].find(x => x.repo === repo);
    const unsloth = match('unsloth/Qwen4-35B-A3B-GGUF');
    const examples = {
      main:[match('ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF'),unsloth],
      layout:[unsloth,match('magnitudedev/Qwen4-35B-A3B-GGUF')],
      copy:[match('AtomicChat/Qwen4-35B-A3B-GGUF'),match('AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF')]
    };
    function decode(hash) {
      const params = new URLSearchParams(hash.replace(/^#/,''));
      const a = byKey.get(params.get('a')), b = byKey.get(params.get('b'));
      return a && b ? [a,b] : examples.main;
    }
    return {byKey,bySHA,lengths,lookup,decode,examples};
  }
  function encode(a,b) {
    return new URLSearchParams({a:a.key,b:b.key}).toString().replaceAll('%2F','/');
  }
  function compare(a,b) {
    const exact = a.sha === b.sha;
    const reordered = a.order !== b.order;
    const delta = Math.abs(a.header-b.header);
    const longer = a.header > b.header ? 'A' : 'B';
    const change = delta ? 'File '+longer+' has a header that’s '+delta.toLocaleString('en-US')+' bytes longer.' :
      'The two headers have the same length but different contents.';
    const result = a.key === b.key ? 'Both selectors point to the same file.' :
      exact ? 'These two downloads match byte for byte, including the header.' :
      reordered ? 'The same tensors appear in a different order. '+change :
      'The data after the header is identical. '+change;
    return {exact,reordered,delta,result};
  }
  return {index,encode,compare,size};
})();
if (typeof module !== 'undefined') module.exports = Projectors;
