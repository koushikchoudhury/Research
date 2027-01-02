// SPDX-License-Identifier: GPL-3.0-or-later
// Builds the page into dist/. Needs Node 18+, and clang with the wasm32 target for the solver.
//   npm install && npm run build && npm start
import fs from 'node:fs';import path from 'node:path';import {gzipSync} from 'node:zlib';import {createHash} from 'node:crypto';import {execFileSync} from 'node:child_process';import {fileURLToPath} from 'node:url';import {build} from 'esbuild';
const root=path.dirname(fileURLToPath(import.meta.url)),at=(...p)=>path.join(root,...p),pkg=at('node_modules/@loumalouomega/gmsh-wasm/dist'),gm=at('src/gmsh'),out=at('dist');
fs.rmSync(out,{recursive:true,force:true});for(const d of [gm,path.join(out,'lib')])fs.mkdirSync(d,{recursive:true});

// 1. Gmsh 0.4.0 for WebAssembly, changed on 2 January 2027 to run on one thread, so that it needs no shared memory (GitHub Pages can't offer it)
let js=fs.readFileSync(path.join(pkg,'gmsh-core.mjs'),'utf8');
for(const [a,b] of [
  ['maximum:65536,shared:true','maximum:65536'],
  ['var pthreadPoolSize=typeof navigator!=="undefined"&&navigator.hardwareConcurrency||4;','var pthreadPoolSize=0;'],
  ['if(data instanceof SharedArrayBuffer)','if(false)'],
  ['if(typeof Atomics.waitAsync==="function")','if(false)'],
  ['return new URL("gmsh-core.wasm",import.meta.url).href','try{return new URL("gmsh-core.wasm",import.meta.url).href}catch{return"gmsh-core.wasm"}'],
]){if(js.split(a).length!=2)throw Error('Gmsh loader has changed: '+a);js=js.replace(a,b)}
fs.writeFileSync(path.join(gm,'gmsh-core.mjs'),js);for(const f of ['runtime.mjs','gmsh-descriptor.mjs'])fs.copyFileSync(path.join(pkg,f),path.join(gm,f));
fs.writeFileSync(path.join(gm,'gmsh.mjs'),`import createCore from './gmsh-core.mjs';
import { buildApi } from './runtime.mjs';
import descriptor from './gmsh-descriptor.mjs';
export async function initialize(o={}){const M=await createCore(o),a=buildApi(M,descriptor);a.FS=M.FS;a.module=M;return a}
`);
const wasm=fs.readFileSync(path.join(pkg,'gmsh-core.wasm')),put=(i,from,to)=>{if(wasm.subarray(i,i+from.length).toString('hex')!=Buffer.from(from).toString('hex'))throw Error('Gmsh build has changed at byte '+i);wasm.set(to,i)};
put(20873,[3],[1]); // memory import: shared -> not shared
for(const i of [0x14aefc,0x1c9a6d8])put(i,[0xfe,0x01,0x02,0x00],[0x50,0x1b,0x45,0x01]); // memory.atomic.wait32 -> returns at once; nothing else runs that could wake it
if(!WebAssembly.validate(wasm))throw Error('The changed Gmsh module is not valid.');

// 2. the solver
execFileSync('clang',['--target=wasm32','-O3','-ffast-math','-msimd128','-mbulk-memory','-nostdlib','-Wno-gnu-statement-expression','-Wl,--no-entry','-Wl,--max-memory=4294967296','-Wl,-z,stack-size=524288','-o',path.join(gm,'fem.wasm'),at('src/fem.c')],{stdio:'inherit'});

// 3. the page. The modules go out as base64 text in pieces, because some hosts limit file size or refuse .wasm
await build({entryPoints:[at('src/worker.mjs')],bundle:true,format:'esm',platform:'browser',external:['module','worker_threads'],minify:true,outfile:path.join(out,'worker.js')});
fs.writeFileSync(path.join(out,'lib/fem.txt'),fs.readFileSync(path.join(gm,'fem.wasm')).toString('base64'));
const z=gzipSync(wasm,{level:9}),n=Math.ceil(z.length/3e6);for(let i=0;i<n;i++)fs.writeFileSync(path.join(out,`lib/gmsh-${i+1}.txt`),z.subarray(i*3e6,(i+1)*3e6).toString('base64'));
if(n!=4)throw Error(`app.js expects 4 Gmsh pieces, got ${n}`);
for(const [f,o] of [['index.html'],['app.js'],['parts.cjs','parts.js']])fs.copyFileSync(at('src',f),path.join(out,o??f));fs.copyFileSync(at('LICENSE'),path.join(out,'LICENSE.txt'));
const ver=createHash('sha256');for(const f of ['app.js','parts.js','worker.js','lib/fem.txt'])ver.update(fs.readFileSync(path.join(out,f)));const v=ver.digest('hex').slice(0,10),page=path.join(out,'index.html');
fs.writeFileSync(page,fs.readFileSync(page,'utf8').replace(/src="(parts|app)\.js"/g,`src="$1.js?v=${v}"`));
console.log('Built dist/');
