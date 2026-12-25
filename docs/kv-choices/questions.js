/* This parser accepts only the 155,325-byte, SHA-256-pinned validation CSV. */
const ChoiceText = (() => {
  'use strict';
  const size=155325;
  const url='https://huggingface.co/datasets/ikawrakow/winogrande-eval-for-llama.cpp/resolve/93f7fb0697ca6cd2c7e5727dcba3b7200fa4014c/winogrande-debiased-eval.csv';
  const source='https://huggingface.co/datasets/allenai/winogrande/viewer/winogrande_debiased/validation?row=';
  const invalid='Use the original 155,325-byte CSV from the KV Choices guide.';
  function check(ok,msg=invalid) {
    if (!ok) {
      const error=new Error(msg);
      error.publicMessage=msg;
      throw error;
    }
  }
  async function decode(data,expected) {
    check(data instanceof Uint8Array && data.byteLength===size);
    check(globalThis.crypto?.subtle,'This browser cannot verify the question file. Use HTTPS or open the offline reader in a recent browser.');
    // Copy before awaiting the digest so the parsed bytes are exactly the checked bytes.
    const raw=new Uint8Array(data);
    const digest=new Uint8Array(await crypto.subtle.digest('SHA-256',raw));
    check(Array.from(digest,b=>b.toString(16).padStart(2,'0')).join('')===expected,
      'The question file failed its SHA-256 check. Use the original CSV.');
    const lines=new TextDecoder('utf-8',{fatal:true}).decode(raw).split('\n');
    check(lines.pop()===''&&lines.pop()===''&&lines.length===1267);
    const rows=lines.map((line,i)=>{
      const m=/^(\d+),(?:"([^"]+)"|([^",]+)),([^",]+),([^",]+),([12])$/.exec(line);
      check(m&&m[1]===String(i)&&m[4]!==m[5]);
      const sentence=(m[2]||m[3]).split('_');
      check(sentence.length===2);
      return {sentence,options:[m[4],m[5]],gold:Number(m[6])-1};
    });
    check(rows.filter(r=>r.gold===0).length===628);
    return rows;
  }
  async function open(file,expected) {
    check(file.size===size);
    return decode(new Uint8Array(await file.arrayBuffer()),expected);
  }
  async function load(signal,expected) {
    const response=await fetch(url,{signal,credentials:'omit',referrerPolicy:'no-referrer'});
    check(response.ok&&response.body,'The CSV is unavailable. Try again later or open a local copy.');
    const reader=response.body.getReader(),raw=new Uint8Array(size);
    let offset=0;
    try {
      while(true) {
        const {done,value}=await reader.read();
        if (done) break;
        check(offset+value.length<=size);
        raw.set(value,offset);
        offset+=value.length;
      }
    } finally { await reader.cancel().catch(()=>{}); }
    check(offset===size);
    return decode(raw,expected);
  }
  return {size,url,source,open,load,decode};
})();
if (typeof module!=='undefined') module.exports=ChoiceText;
