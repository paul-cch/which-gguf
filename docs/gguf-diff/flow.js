'use strict';
const GGUFChart = (() => {
  const tones = ['#176254','#534787','#b24b2c','#205893','#834776','#406d31','#895616','#157186','#7a3438','#365471','#614126','#50576b'];
  const count = n => n.toLocaleString('en-US');
  const short = n => {
    const [f,suffix] = n>=1e12 ? [1e12,'T'] : n>=1e9 ? [1e9,'B'] : n>=1e6 ? [1e6,'M'] : n>=1000 ? [1000,'K'] : [1,''];
    return (n/f).toLocaleString('en-US',{maximumFractionDigits:2})+suffix;
  };
  function size(num,signed=false) {
    const n=Math.abs(num), sign=num<0?'−':signed&&num>0?'+':'';
    const [f,suffix] = n>=1e12 ? [1e12,'TB'] : n>=1e9 ? [1e9,'GB'] : n>=1e6 ? [1e6,'MB'] : n>=1000 ? [1000,'kB'] : [1,'B'];
    return sign+(n/f).toLocaleString('en-US',{minimumFractionDigits:f===1?0:2,maximumFractionDigits:2})+' '+suffix;
  }
  function percentage(n,total) {
    if (!total) return '—';
    if (n===0 || n===total) return n===total?'100%':'0%';
    if (n/total<0.0005) return '<0.1%';
    if (n/total>=0.9995) return '>99.9%';
    return (n/total*100).toFixed(1)+'%';
  }
  function colors(d) {
    const sums=new Map();
    for(const f of [d.a,d.b]) for(const [type,info] of f.types) sums.set(type,(sums.get(type)||0)+info.bytes);
    const order=[...sums.keys()].sort((a,b)=>sums.get(b)-sums.get(a)||a.localeCompare(b));
    return new Map(order.map((t,i)=>[t,tones[i%tones.length]]));
  }
  const format = (n,mode) => mode==='bytes' ? size(n) : short(n);
  function tracks(d,mode,palette,width) {
    const field=mode==='bytes'?'payload':'elements', scale=width/Math.max(d.a[field],d.b[field]);
    const [a,b] = [d.a,d.b].map(file=>{
      const groups=new Map();
      let x=0;
      for(const type of palette.keys()){
        if(!file.types.has(type)) continue;
        const n=file.types.get(type)[mode==='bytes'?'bytes':'elements'];
        groups.set(type,{x,w:n*scale,edge:x,n});
        x+=n*scale;
      }
      return groups;
    });
    function span(group,n){
      if(!group)return null;
      const pos=group.edge;
      group.edge+=n*scale;
      return [pos,group.edge];
    }
    const bands=d.changes.map(g=>({
      source:span(a.get(g.from),mode==='bytes'?g.fromBytes:g.fromElements),
      target:span(b.get(g.to),mode==='bytes'?g.toBytes:g.toElements),group:g
    }));
    return {a,b,bands};
  }

  function svgNode(name,attrs={},text) {
    const element=document.createElementNS('http://www.w3.org/2000/svg',name);
    for(const [k,v] of Object.entries(attrs))element.setAttribute(k,String(v));
    if(text!==undefined) element.textContent=text;
    return element;
  }
  function diagram(d,mode,palette,width,hover,choose) {
    const bar=width<420?32:34, y1=30,y2=width<420?115:132, height=y2+bar+26;
    const desc=mode==='bytes'?'Tensor storage in bytes, excluding headers and padding':'Number of stored values';
    const svg=svgNode('svg',{xmlns:'http://www.w3.org/2000/svg',viewBox:'0 0 '+width+' '+height,role:'img','aria-label':desc+'. See the breakdown table below.',width,height});
    const {a,b,bands}=tracks(d,mode,palette,width);
    const defs=svgNode('defs');svg.append(defs);
    const mid=(y1+bar+y2)/2;
    const font={'font-family':'Inter, Arial, sans-serif','font-size':width<420?12:13,'font-weight':590};
    bands.forEach(({source,target,group:g},i)=>{
      if(!source || !target)return;
      const id='ribbon'+i;
      const gradient=svgNode('linearGradient',{id,x1:0,x2:0,y1:0,y2:1});
      for (const [offset,t] of [[0,g.from],[1,g.to]]) gradient.append(svgNode('stop',{offset,'stop-color':palette.get(t)}));
      defs.append(gradient);
      const [x0,x1]=source,[x2,x3]=target;
      const y=y1+bar;
      const path=['M',x0,y,'H',x1,'C',x1,mid,x3,mid,x3,y2,'H',x2,'C',x2,mid,x0,mid,x0,y,'Z'].join(' ');
      const group=svgNode('g',{class:'band'});
      const label=g.from+' → '+g.to+' · '+count(g.count)+' tensors · '+size(g.delta,true);
      group.append(svgNode('title',{},label),svgNode('path',{d:path,fill:'url(#'+id+')','fill-opacity':g.from===g.to ? .17 : .32}));
      if(hover){
        group.addEventListener('pointerenter',()=>hover(label));
        group.addEventListener('pointerleave',()=>hover(''));
        group.addEventListener('click',()=>choose(g.id));
      }
      svg.append(group);
    });
    for(const [groups,y,label,file] of [[a,y1,'A',d.a],[b,y2,'B',d.b]]){
      const base=label==='A'?y-10:y+bar+19;
      const total=mode==='bytes'?size(file.bytes):short(file.elements)+' values';
      const code=file.quant || (file.source==='local'?'Local GGUF':'Hub file');
      const available=width-total.length*8.6-38;
      const name=code.length*8<available?code:code.slice(0,Math.max(3,Math.floor(available/8)-1))+'…';
      svg.append(svgNode('text',{x:0,y:base,...font,fill:'#203f35'},label+'  ·  '+name));
      svg.append(svgNode('text',{x:width,y:base,...font,fill:'#203f35','text-anchor':'end'},total));
      const clipId='rail'+label, clip=svgNode('clipPath',{id:clipId});
      clip.append(svgNode('rect',{x:0,y,width,height:bar,rx:5}));
      defs.append(clip);
      const rail=svgNode('g',{'clip-path':'url(#'+clipId+')'});
      rail.append(svgNode('rect',{x:0,y,width,height:bar,fill:'#ecf0ea'}));
      for(const [type,v] of groups){
        const title=type+' · '+format(v.n,mode);
        const area=svgNode('rect',{x:v.x,y,width:v.w,height:bar,fill:palette.get(type)});
        area.append(svgNode('title',{},title));
        rail.append(area);
        const label=v.w>title.length*7+22?title:v.w>type.length*7.7+12?type:'';
        if(label)rail.append(svgNode('text',{x:v.x+v.w/2,y:y+bar/2+4.4,...font,fill:'white','text-anchor':'middle'},label));
      }
      svg.append(rail);
    }
    return svg;
  }
  async function picture(d,palette,title,text,origin){
    const c=document.createElement('canvas');
    c.width=1600;c.height=960;
    const g=c.getContext('2d');
    g.scale(4/3,4/3);
    const write=(value,x,y,font,color,max=1060)=>{
      g.font=font;g.fillStyle=color;
      let s=value;
      while(s.length>2 && g.measureText(s).width>max)s=s.slice(0,-2)+'…';
      g.fillText(s,x,y);
    };
    g.fillStyle='#f4f6f2';g.fillRect(0,0,1200,720);
    g.fillStyle='#113c36';g.fillRect(0,0,1200,236);
    write('Which GGUF?    /    GGUF Diff',60,61,'600 23px Inter, sans-serif','#d0f675');
    write(title,60,130,'730 50px Inter, sans-serif','#ffffff');
    write(text,60,188,'520 26px Inter, sans-serif','#e0f6ec');
    const chart=diagram(d,'bytes',palette,650);
    const svg=new XMLSerializer().serializeToString(chart);
    const img=new Image();
    img.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(svg);
    await img.decode();
    g.drawImage(img,60,252,1080,192*1080/650);
    const label=file=>file.source==='catalog' ? file.repo.split('/')[0]+' / '+file.quant : file.source==='local'?'Local GGUF':file.repo;
    write('A   '+label(d.a)+'     •     B   '+label(d.b),60,609,'570 22px Inter, sans-serif','#193c34');
    write('Storage types only. Matching formats can contain different weights.',60,661,'470 19px Inter, sans-serif','#425b51');
    write(origin,60,691,'540 17px Inter, sans-serif','#16604f');
    return new Promise((ok,fail)=>c.toBlob(blob=>blob?ok(blob):fail(Error()),'image/png'));
  }
  return {diagram,picture,tracks,colors,count,short,size,percentage};
})();
if (typeof module !== 'undefined') module.exports = GGUFChart;
