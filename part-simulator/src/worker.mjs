// SPDX-License-Identifier: GPL-3.0-or-later
import {initialize} from './gmsh/gmsh.mjs';import * as P from './model.mjs';import {MAKE} from './makeparts.mjs';
let g=null,S=null,M=null,femw=null;const post=(m,t)=>postMessage(m,t||[]);
const inflate=async u=>new Uint8Array(await new Response(new Blob([u]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
const plain=()=>({b0:S.b0,b1:S.b1,size:S.size,diag:S.diag,vol:S.vol,parts:S.vols.length,stl:S.stl,faces:S.faces.map(F=>({kind:F.kind,r:F.r,area:F.area,n:F.n,c:F.c,flat:F.flat})),pos:S.view.pos,fid:S.view.fid});
const why=(e,c)=>{const m=String(e&&e.message||e);if(c=='open'&&!/^(No solid|Use a)/.test(m))return'This file could not be read as one closed solid. Export it again from your CAD program, as STEP if you can.';return/memory|Array buffer allocation|out of bounds|abort/i.test(m)?'The browser ran out of memory. Close other tabs, or use a coarser mesh.':m};
onmessage=async({data:a})=>{const say=async(t,v)=>{post({say:t,v});await new Promise(r=>{const c=new MessageChannel();c.port1.onmessage=()=>{c.port1.close();r()};c.port2.postMessage(0)})};
  try{
    if(a.cmd=='init'){femw=a.fem;g=await initialize({wasmBinary:await inflate(a.gmsh),print(){},printErr(){}});post({done:'init'})}
    if(a.cmd=='open'){await say('Reading the file',.3);M=null;S=P.openFile(g,a.bytes,a.name);post({done:'open',S:plain()})}
    if(a.cmd=='make'){await say('Building the shape',.3);M=null;S=P.makePart(g,MAKE[a.id],a.d,a.id);post({done:'make',S:plain()})}
    if(a.cmd=='mesh'){const t=performance.now();await say('Meshing',.05);M=P.meshPart(S,a.o,(t,v)=>post({say:t,v}));if(M.tooBig){const n=M.tooBig;M=null;post({done:'mesh',tooBig:n});return}
      if(S.stl)post({faces:S.faces.length});post({done:'mesh',ms:performance.now()-t,m:{type:M.type,nn:M.nn,ne:M.ne,xy:M.xy,face:M.face,nf:M.nf,tf:M.tf}})}
    if(a.cmd=='solve'){const L=P.setLoads(M,a.sup,a.lds);if(L.rank<6)throw Error('The part can still move freely. Add a support, or hold it in more directions.');if(!L.F.some(v=>v))throw Error('The loads add up to nothing. Give at least one load a size.');
      const r=await P.solvePart(femw,M,L,a.mats,a.o,say);let fx=[0,0,0];for(let i=0;i<M.nn;i++)for(let d=0;d<3;d++)fx[d]+=L.F[3*i+d];r.Fsum=fx;post({done:'solve',r})}
  }catch(e){console.error(e);post({err:why(e,a.cmd),cmd:a.cmd})}};
