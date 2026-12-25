import { open, select } from './reader.mjs';
let db;
let chain=Promise.resolve();
self.onmessage = ({data}) => {
  chain=chain.then(async()=>{
    const {meta,file,state,download,token}=data;
    if (file) {
      globalThis.GGUF_DATA={tables:[meta]};
      db=open(meta,file);
    }
    const result=await select(db,state,download);
    postMessage({token,result});
  }).catch(error=>postMessage({token:data.token,error:error.message}));
};
