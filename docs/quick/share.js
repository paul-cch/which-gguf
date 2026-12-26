/* Share a checked memory estimate. Render only fields from the saved plan. */
const QuickShare = ((quick, fit) => {
  'use strict';
  const labels = ['F16','Q8_0','Q4_0'];
  const github = 'https://github.com/paul-cch/which-gguf';
  function describe(index, choice, settings) {
    const {source,build} = choice;
    const plan = quick.plan(index,choice,settings);
    if (!plan.selected) throw Error('Select a context with a memory plan.');
    const device = settings.device === 'mac' ? 'Apple M3' : 'CPU';
    const rows = plan.grid.flatMap((cells,i) => {
      if (!cells.some(Boolean)) return [];
      return [{
        label:quick.ctxLabel(fit.contexts[i]),
        cells:cells.map(item=>item && ({
          label:quick.gib(item.bytes), fits:item.fits, selected:item === plan.selected
        }))
      }];
    });
    let runtime = 'llama.cpp';
    if (source.guide === 'trellis') runtime = 'Custom AVX2 build for Linux';
    if (source.guide === 'neutrino') runtime = 'Stock llama.cpp b13638';
    if (build.lazy_bytes) runtime += ' · Full lookup table included';
    const at = quick.ctxLabel(settings.ctx) + ' · ' + settings.kv.toUpperCase();
    const available = Number(quick.gib(plan.total));
    return {
      repo:source.repo, rev:source.revision, quant:build.quant, device, at, runtime,
      disk:quick.gib(plan.size), budget:available, memory:settings.memory, reserve:settings.reserve,
      caption:at + ' · ' + quick.gib(plan.selected.bytes) + ' GiB',
      credit:source.credit || '', rows, url:plan.url, files:plan.files.length,
      repoURL:'https://huggingface.co/' + source.repo + '/tree/' + source.revision,
      filename:source.repo.split('/')[1] + '-' + build.quant + '-' + device.replace(' ','-') + '.png'
    };
  }
  function markdown(data) {
    const lines = [
      '**' + data.quant + ' · ' + data.device + ' memory estimates in GiB**',
      '',
      '[`' + data.repo + '` at `' + data.rev.slice(0,8) + '`](' + data.repoURL + ') · ' +
        data.disk + ' GiB on disk · ' + data.runtime,
      '',
      '| Context | F16 | Q8_0 | Q4_0 |',
      '| ---: | ---: | ---: | ---: |',
      ...data.rows.map(row=>'| ' + [row.label,...row.cells.map(cell=>cell ? cell.label : '—')].join(' | ') + ' |'),
      '',
      'Text only. Includes weights, context and work buffers. Leave extra memory for runtime overhead. ' +
        '1K = 1,024 tokens. A dash means no estimate.',
    ];
    if (data.credit) lines.push('',data.credit);
    lines.push('','[Check your own RAM](' + data.url + ') · [Which GGUF?](' + github + ')');
    return lines.join('\n') + '\n';
  }
  function picture(data) {
    const canvas = document.createElement('canvas');
    const g = canvas.getContext('2d');
    if (!g) throw Error('Canvas unavailable');
    const unit = 60;
    const bottom = 304 + data.rows.length*unit;
    canvas.width = 1200;
    canvas.height = bottom + (data.credit ? 204 : 166);
    const ink = '#102f2a', muted = '#4d665f', green = '#005744', red = '#903a28';
    const paper = '#f6f7f2', lime = '#d9f884';
    function block(x,y,w,h,colour,radius=0) {
      g.fillStyle = colour;
      g.beginPath();
      g.roundRect(x,y,w,h,radius);
      g.fill();
    }
    function label(value,x,y,px,weight,colour,width,align='left',face='Inter') {
      g.font = weight+' '+px+'px '+face+', sans-serif';
      g.textAlign = align;
      g.fillStyle = colour;
      g.fillText(value,x,y,width);
    }
    block(0,0,1200,canvas.height,paper);
    block(0,0,1200,76,ink);
    for (let i=2;i>=0;i--) {
      g.fillStyle = [lime,'#b1e3cc','#7cc7bc'][i];
      const y = 16+i*10;
      g.beginPath();
      g.moveTo(48,y+11); g.lineTo(69,y); g.lineTo(90,y+11); g.lineTo(69,y+22);
      g.closePath(); g.fill();
    }
    label('Which GGUF?',106,49,32,720,paper,290);
    label(data.device+' · Planned memory in GiB',1152,49,29,640,lime,720,'right');
    label(data.repo,48,128,34,720,ink,1098);
    label(data.quant+'  ·  '+data.disk+' GiB on disk  ·  '+data.runtime,48,171,26,550,muted,1102);
    label(data.memory+' GiB RAM − '+data.reserve+' reserved = '+data.budget+' GiB available',48,223,29,680,ink,728);
    label(data.caption,1152,223,24,600,green,360,'right');
    label('Context',48,284,25,630,muted,182);
    labels.forEach((v,i)=>label(v,388+304*i,284,26,660,ink,246,'center'));
    data.rows.forEach((row,i)=>{
      const y = 304+i*unit;
      label(row.label,48,y+37,28,600,ink,176);
      row.cells.forEach((cell,j)=>{
        const x = 244+j*304;
        const c = !cell ? muted : cell.fits ? green : red;
        block(x,y,288,52,!cell ? '#e5e9e5' : cell.fits ? '#d9efdf' : '#f8e5da',9);
        if (cell?.selected) {
          g.strokeStyle = c; g.lineWidth = 3; g.stroke();
        }
        label(cell ? cell.label : '—',x+166,y+36,29,500,c,150,'right','Plex');
        if (cell) label(cell.fits ? 'fits' : 'over',x+190,y+34,22,650,c,80);
      });
    });
    label('Text only. Allow extra RAM for runtime overhead. 1K = 1,024 tokens. A dash means no estimate.',
      48,bottom+37,22,500,muted,1104);
    if (data.credit) label(data.credit,48,bottom+74,21,560,ink,1104);
    const foot = canvas.height-70;
    block(48,foot-24,1104,2,'#cedad4');
    label('Revision '+data.rev.slice(0,12)+' · '+data.files+(data.files===1?' file':' files'),
      48,foot+25,22,500,muted,494,'left','Plex');
    label('paul-cch.github.io/which-gguf/quick/',1152,foot+25,24,560,green,588,'right','Plex');
    return canvas;
  }
  return {describe,markdown,picture};
})(...(typeof module === 'undefined' ? [Quick,Fit] : [require('./matrix.js'),require('../engine.js')]));
if (typeof module !== 'undefined') module.exports = QuickShare;
