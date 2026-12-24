'use strict';

const fs = require('node:fs');
const path = require('node:path');
const esbuild = require('esbuild');

const built = esbuild.buildSync({
  // Keep dependency paths relative to this project, including linked node_modules.
  preserveSymlinks:true,
  absWorkingDir:__dirname, entryPoints:['server.cjs'], platform:'node', target:'node20',
  define:{
    MOE_ARCHIVE:JSON.stringify(fs.readFileSync(path.join(__dirname,'../docs/moe/plans.json.gz')).toString('base64')),
    METAL_ARCHIVE:JSON.stringify(fs.readFileSync(path.join(__dirname,'../docs/apple-metal.json.gz')).toString('base64')),
  },
  format:'cjs', bundle:true, metafile:true, write:false, charset:'utf8',
});
const imports=Object.values(built.metafile.outputs).flatMap(o=>o.imports);
if (imports.some(i => !['node:process','node:zlib'].includes(i.path))) throw Error('Review new external imports.');
const notices=[fs.readFileSync(path.join(__dirname,'../LICENSE'),'utf8'),
  fs.readFileSync(path.join(__dirname,'../data/LICENSE.md'),'utf8')];
const libraries=new Set();
for (const input of Object.keys(built.metafile.inputs)) {
  if (!input.startsWith('node_modules/')) continue;
  const root=input.slice(0,input.lastIndexOf('node_modules/')+'node_modules/'.length);
  const parts=input.slice(root.length).split('/');
  libraries.add(root+parts.slice(0,parts[0].startsWith('@')?2:1).join('/'));
}
for (const name of Object.keys(require('./package.json').dependencies)) {
  if (!libraries.has('node_modules/'+name)) throw Error('Missing bundled dependency notice for '+name);
}
for (const lib of [...libraries].sort()) {
  const pkg=path.join(__dirname,lib);
  const {name,version}=JSON.parse(fs.readFileSync(path.join(pkg,'package.json'),'utf8'));
  notices.push(name + '@' + version + '\n' + fs.readFileSync(path.join(pkg,'LICENSE'),'utf8'));
}
const footer=notices.join('\n\n').replace(/^/gm,'// ');
const dist=path.resolve(__dirname,'../dist');
fs.mkdirSync(dist,{recursive:true});
const file=path.join(dist,'which-gguf-mcp.cjs');
fs.writeFileSync(path.join(dist,'MCP-NOTICES.txt'),notices.slice(2).join('\n\n').trimEnd()+'\n');
fs.writeFileSync(file,built.outputFiles[0].text+'\n'+footer+'\n');
console.log(path.basename(file),fs.statSync(file).size,'bytes with',libraries.size,'dependency notices');
