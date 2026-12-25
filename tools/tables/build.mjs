import {build} from 'esbuild';
import {readFile, writeFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
process.chdir(fileURLToPath(new URL('.',import.meta.url)));
const output='../../docs/data/';
const packages = ['hyparquet','fzstd'];
const credits = ['The GGUF data browser includes these libraries.', ''];
for (const name of packages) {
  const dir='node_modules/'+name+'/';
  const info=JSON.parse(await readFile(dir+'package.json','utf8'));
  credits.push(name+' '+info.version, info.repository.url.replace(/^git\+/,'').replace(/\.git$/,''),
    '', (await readFile(dir+'LICENSE','utf8')).trimEnd(), '');
}
await writeFile(output+'notices.txt',credits.join('\n'));
await build({
  entryPoints:['worker.mjs'],
  bundle:true, format:'iife', platform:'browser', target:'es2022',
  minify:true, legalComments:'inline',
  banner:{js:'/* Run npm run build in tools/tables. See notices.txt for library licenses. */'},
  outfile:output+'reader.js',
});
