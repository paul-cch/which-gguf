/* Validate the synthetic ggml MUL_MAT_ID timing grid before showing any result. */
'use strict';
const ExpertTimes = (() => {
  const formats=['MXFP4','IQ2_XXS','IQ2_XS','IQ2_S','IQ3_XXS','IQ3_S','Q2_K','Q3_K','Q4_K'];
  const stride=[136,66,74,82,98,110,84,110,144];
  const order=[0,1,8,2,7,3,6,4,5];
  const shapes=['gate_up','down'];
  const header='shape,round,position,rep,type,cols,rows,active,slots,bytes,cpu_ns,wall_ns,minor_faults,major_faults,voluntary,involuntary';
  const need=(valid,message)=>{if(!valid)throw Error(message);};
  function parse(raw){
    need(typeof raw==='string' && raw.length<=2**21,'Choose a timing CSV from the Linux benchmark (up to 2 MiB).');
    const lines=raw.trim().split(/\r?\n/);
    need(lines.shift()===header,'Choose timings.csv from the expert CPU benchmark.');
    need(lines.length===10368,'This run is incomplete. Expected all 10,368 calls.');
    const buckets={};
    for(const shape of shapes) {
      buckets[shape]=Object.fromEntries(formats.map(t=>[t,{cpu:[],wall:[],zeros:0,major:0}]));
    }
    let zeros=0,major=0;
    for(let i=0;i<lines.length;i++) {
      const row=lines[i].split(',');
      const block=Math.floor(i/16),round=Math.floor(block/9)%36,pos=block%9;
      const shape=shapes[Math.floor(block/324)];
      const offset=Math.floor(round/2)+(round>=18 ? 4 : 0);
      const slot=(order[round%2 ? 8-pos : pos]+offset)%9;
      const format=formats[slot],bytes=stride[slot]*276480;
      const expected=[shape,round,pos,i%16,format,...(shape==='gate_up'?[5120,2304,6,1]:[2304,5120,6,6]),bytes];
      need(row.length===16 && row.slice(0,10).join(',').toUpperCase()===expected.join(',').toUpperCase(),
        'The format order, shapes or byte counts differ from the benchmark.');
      need(row.slice(10).every(n=>/^\d{1,12}$/.test(n)) && +row[11]>0,'Invalid timing or counter.');
      const data=buckets[shape][format];
      if(!(i%16)){
        data.bytes=bytes;
        data.cpu.push(0);data.wall.push(0);
      }
      data.cpu[round]+=Number(row[10]);
      data.wall[round]+=Number(row[11]);
      if(+row[10]===0){data.zeros++;zeros++;}
      data.major+=Number(row[13]);major+=Number(row[13]);
      if(i%16===15){
        need(data.cpu[round]>0,'A whole block has no CPU time.');
        data.cpu[round]/=16e6;data.wall[round]/=16e6;
      }
    }
    return {buckets,zeros,major};
  }
  function quantile(values,f=.5){
    const sorted=values.slice().sort((x,y)=>x-y);
    const i=f*(sorted.length-1),lo=Math.floor(i);
    return sorted[lo]+(sorted[Math.ceil(i)]-sorted[lo])*(i-lo);
  }
  function compare(data,shape,clock,ref) {
    need(shapes.includes(shape) && ['cpu','wall'].includes(clock) && formats.includes(ref),'Unknown setting.');
    const grid=data.buckets[shape],base=grid[ref][clock];
    return formats.map(format=>{
      const row=grid[format],values=row[clock];
      const ratios=values.map((v,i)=>v/base[i]);
      return {format,bytes:row.bytes,major:row.major,zeros:row.zeros,values,
        low:quantile(values,.25),median:quantile(values),high:quantile(values,.75),
        ratio:quantile(ratios),faster:ratios.filter(x=>x<1).length,slower:ratios.filter(x=>x>1).length};
    }).sort((a,b)=>a.median-b.median);
  }
  return {parse,compare,formats,shapes,quantile};
})();
if(typeof module!=='undefined')module.exports=ExpertTimes;
