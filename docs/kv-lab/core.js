/* Shared by the worker, the example viewer and the offline checks. */
const CachePair = (() => {
  'use strict';
  const base = 'https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF';
  const revision = '9e6855bc4be717fca1ef21360a1db4b29d5c559a';
  const models = [
    {quant:'Q4_K_M', bytes:105454144, sha:'ed5fa30c487b282ec156c29062f1222e5c20875a944ac98289dbd242e947f747'},
    {quant:'Q3_K_M', bytes:93510208, sha:'3e8e1ce198396779d5a8e60e20c469ad5e064624f4e99790af40de57b46fec95'}
  ].map(m => {
    const name = 'SmolLM2-135M-Instruct-' + m.quant + '.gguf';
    return Object.freeze({...m, name, url:base+'/resolve/'+revision+'/'+name});
  });
  const formats = ['F16','Q8_0','Q4_0'];
  const labels = ['Opening','Choice A','Choice B','Ending'];
  function guard(ok, message='Check the score data.') { if (!ok) throw Error(message); }
  function clean(parts) {
    guard(Array.isArray(parts) && parts.length===4,'Provide an opening, two choices and an ending.');
    const result = parts.map((p,i)=>{
      guard(typeof p==='string' && !/[\u0000-\u001f\u007f\u2028\u2029]/.test(p),labels[i]+' must be on one line.');
      const text = p.trim();
      guard(text && text.length <= (i===1 || i===2 ? 80 : 320), 'Check the length of '+labels[i].toLowerCase()+'.');
      guard(new TextDecoder().decode(new TextEncoder().encode(text))===text, 'Check the characters in '+labels[i].toLowerCase()+'.');
      return text;
    });
    guard(result[1]!==result[2], 'Use two different choices.');
    return result;
  }
  function tsv(parts) {
    const [opening,a,b,end]=clean(parts);
    return opening+' '+a+'\t'+opening+' '+b+'\t'+end+'\n';
  }
  function decode(hex) {
    guard(/^(?:[0-9a-f]{2})+$/.test(hex));
    return new TextDecoder('utf-8',{fatal:true}).decode(Uint8Array.from(hex.match(/../g),v=>parseInt(v,16)));
  }
  const whole=(n,lo,hi)=>Number.isSafeInteger(n) && n>=lo && n<=hi;
  const validLoss=n=>Number.isFinite(n) && n>=0 && n<1e6;
  function verify(row, ending) {
    guard(whole(row.bytes,1,536870912) && row.sides.length===2);
    for(const s of row.sides) {
      guard(whole(s.prefix,1,128) && whole(s.tokens.length,1,129-s.prefix) && validLoss(s.nll));
      guard(s.tokens.every(t=>whole(t.id,0,49151) && validLoss(t.nll) && /^(?:[0-9a-f]{2}){1,1024}$/.test(t.hex)));
      const sum=s.tokens.reduce((n,t)=>n+t.nll,0);
      guard(Math.abs(sum-s.nll)<1e-8);
      guard(decode(s.tokens.map(t=>t.hex).join(''))===' '+ending, 'The scored text differs from the ending.');
    }
    const [a,b]=row.sides;
    guard(a.tokens.length===b.tokens.length && a.tokens.every((v,i)=>v.id===b.tokens[i].id && v.hex===b.tokens[i].hex));
    return row;
  }
  function parse(lines, ending) {
    const row={bytes:0,sides:[{tokens:[]},{tokens:[]}]};
    for (const line of lines) {
      const [what,...p]=line.split(' ');
      if(what==='context') {
        guard(!row.bytes && p.length===1);
        row.bytes=Number(p[0]);
        continue;
      }
      const s=row.sides[Number(p[0])-1];
      guard(s && p.length===4 && s.nll===undefined);
      if(what==='token') s.tokens.push({id:Number(p[1]),nll:Number(p[2]),hex:p[3]});
      else {
        guard(what==='total' && s.tokens.length===Number(p[2]));
        s.prefix=Number(p[1]);
        s.nll=Number(p[3]);
      }
    }
    return verify(row,ending);
  }
  function check(results,parts) {
    const end=clean(parts)[3];
    guard(results.length===3);
    const signature=row=>JSON.stringify(row.sides.map(s=>[s.prefix,s.tokens.map(t=>t.id)]));
    for (const r of results) {
      verify(r,end);
      guard(signature(r)===signature(results[0]));
    }
    return results;
  }
  function compare(r) {
    const [a,b]=r.sides;
    const gap=b.nll-a.nll;
    const delta=a.tokens.map((t,i)=>b.tokens[i].nll-t.nll);
    return {winner:gap>0 ? 1 : gap<0 ? 2 : 0, gap, share:1/(1+Math.exp(-gap)), delta};
  }
  function pieces(row) {
    // A Unicode character may span several tokens. Keep its scores together.
    const groups=[];
    let hex='', start=0;
    for(const [i,t] of row.sides[0].tokens.entries()) {
      hex+=t.hex;
      let text;
      try { text=decode(hex); } catch { continue; }
      groups.push({start,stop:i+1,text});
      hex=''; start=i+1;
    }
    guard(!hex);
    return groups;
  }
  return {models:Object.freeze(models),formats:Object.freeze(formats),base,revision,clean,tsv,parse,check,compare,pieces};
})();
if (typeof module!=='undefined') module.exports=CachePair;
