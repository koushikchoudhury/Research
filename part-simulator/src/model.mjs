// SPDX-License-Identifier: GPL-3.0-or-later
// Geometry in, mesh out, loads and supports on it, and the solution steps. Runs in the page's worker and in Node tests.
export const LIM={parts:1,len:300,faces:500,nodes:150000,brickNodes:300000,mb:10};
const pairs=a=>{const r=[];for(let i=0;i<a.length;i+=2)r.push(a[i+1]);return r};
const sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]],cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],len=a=>Math.hypot(...a);
// element types: solver number, nodes, corner nodes, nodes on a face, and finished nodes per corner node of the tetrahedra they start from
export const TYPES={t4:{k:0,npe:4,nv:4,nf:3,per:1},t10:{k:1,npe:10,nv:4,nf:6,per:7.3},h8:{k:2,npe:8,nv:8,nf:4,per:20},h20:{k:3,npe:20,nv:8,nf:8,per:77}};
const ET=[[0,1],[1,2],[0,2],[0,3],[2,3],[1,3]],EH=[[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
// ---- opening a file, or making one of the ready-made parts ----
function begin(g){const o=g.option;try{g.finalize()}catch(e){}g.initialize();
  for(const [k,v] of [['General.Terminal',0],['General.NumThreads',1],['Mesh.MaxNumThreads1D',1],['Mesh.MaxNumThreads2D',1],['Mesh.MaxNumThreads3D',1],['Mesh.ElementOrder',1],['Mesh.MeshSizeExtendFromBoundary',0],['Mesh.MeshSizeFromPoints',0],['Mesh.Optimize',1],['Mesh.Binary',1],['Mesh.LcIntegrationPrecision',1e-3]])o.setNumber(k,v);
  g.model.add('part')}
export function makePart(g,build,d,name){begin(g);build(g,d);const o=g.model.occ;o.synchronize();const x=pairs(g.model.getEntities(2).dimTags).filter(t=>!pairsUp(g,t).length);if(x.length){o.remove(x.flatMap(t=>[2,t]),true);o.synchronize()}return describe(g,name,null)}
export function openFile(g,bytes,name){
  const ext=(name.match(/\.([^.]+)$/)||[])[1]?.toLowerCase(),o=g.option,f='/in.'+ext;begin(g);g.FS.writeFile(f,bytes);let stl=false;
  if(ext=='step'||ext=='stp'){o.setString('Geometry.OCCTargetUnit','MM');g.model.occ.importShapes(f);g.model.occ.synchronize();
    if(!g.model.getEntities(3).dimTags.length&&g.model.getEntities(2).dimTags.length){g.model.occ.healShapes(g.model.getEntities(2).dimTags,1e-3,true,true,true,true);g.model.occ.synchronize()}}
  else if(ext=='stl'){stl=true;g.merge(f);g.model.mesh.classifySurfaces(35*Math.PI/180,true,true,Math.PI);g.model.mesh.createGeometry();const s=pairs(g.model.getEntities(2).dimTags);g.model.geo.addVolume([g.model.geo.addSurfaceLoop(s)]);g.model.geo.synchronize()}
  else throw Error('Use a STEP (.step, .stp) or STL (.stl) file.');
  g.FS.unlink(f);return describe(g,name,stl?bytes:null)}
function describe(g,name,src){const o=g.option,stl=!!src,vols=pairs(g.model.getEntities(3).dimTags);if(!vols.length)throw Error('No solid body was found in this file. It may hold only surfaces.');
  const bb=g.model.getBoundingBox(-1,-1),b0=[bb.xmin,bb.ymin,bb.zmin],b1=[bb.xmax,bb.ymax,bb.zmax],size=sub(b1,b0),diag=len(size);
  const faces=pairs(g.model.getEntities(2).dimTags).map(t=>{const F={tags:[t],kind:'Surface',r:0,vol:pairsUp(g,t)};
    if(!stl){const ty=g.model.getType(2,t);F.kind=(ty.entityType||ty)+'';F.area=g.model.occ.getMass(2,t).mass;
      try{const p=g.model.getParametrizationBounds(2,t),c=[];for(const u of [.2,.5,.8])for(const v of [.2,.5,.8])c.push(p.min[0]+u*(p.max[0]-p.min[0]),p.min[1]+v*(p.max[1]-p.min[1]));
        const k=Math.max(...g.model.getCurvature(2,t,c).curvatures.map(Math.abs));F.r=k>1e-6?1/k:0}catch(e){}}
    return F});
  // triangles for the picture and for picking faces
  const S={g,stl,src,name,vols,b0,b1,size,diag,faces,vol:stl?0:vols.reduce((a,t)=>a+g.model.occ.getMass(3,t).mass,0)};
  o.setNumber('Mesh.MeshSizeMax',stl?diag/60:diag/18);o.setNumber('Mesh.MeshSizeFromCurvature',stl?0:20);o.setNumber('Mesh.MeshSizeMin',diag/(stl?2000:400));g.model.mesh.generate(2);S.view=surface(S);
  if(stl)S.vol=S.view.volume;else bounds(S);S.view.faces.forEach((q,i)=>{const F=faces[i];F.area=q.area;F.n=q.n;F.c=q.c;F.flat=q.flat});join(S);return S}
// The CAD kernel's own box is loose on turned shapes, so the outermost points of the picture are moved along their faces to the true extremes.
function bounds(S){const g=S.g,{pos,fid}=S.view,B=[[],[]];for(const s of [0,1])for(let d=0;d<3;d++){let k=d;for(let i=d;i<pos.length;i+=3)if(s?pos[i]>pos[k]:pos[i]<pos[k])k=i;let best=pos[k];const at=new Map();for(let i=d;i<pos.length&&at.size<6;i+=3)if(Math.abs(pos[i]-pos[k])<1e-4&&!at.has(fid[Math.floor(i/9)]))at.set(fid[Math.floor(i/9)],i);for(const [f,i0] of at)try{const t=S.faces[f].tags[0],b=g.model.getParametrizationBounds(2,t),q=3*Math.floor(i0/3),r=g.model.getParametrization(2,t,[pos[q],pos[q+1],pos[q+2]]);let u=[...(r.parametricCoord||r)].slice(0,2),w=[0,1].map(i=>(b.max[i]-b.min[i])/16);
      for(let n=0;n<48;n++){let m=null;for(const [x,y] of [[1,0],[-1,0],[0,1],[0,-1]]){const c=[u[0]+x*w[0],u[1]+y*w[1]];if(c.some((v,i)=>v<b.min[i]||v>b.max[i]))continue;const z=g.model.getValue(2,t,c),v=(z.coord||z)[d];if((s?v>best+1e-9:v<best-1e-9)&&g.model.isInside(2,t,c,true)){best=v;m=c}}if(m)u=m;else w=w.map(v=>v/2)}}catch(e){}B[s][d]=Math.abs(best)<1e-6?0:best}
  if(B[0].every((v,d)=>v>=S.b0[d]-1e-3&&B[1][d]<=S.b1[d]+1e-3)){S.b0=B[0];S.b1=B[1];S.size=sub(B[1],B[0])}}
// One hole often arrives as two half cylinders, and an STL as many patches: join neighbours that meet smoothly.
function join(S){const {pos,fid}=S.view,E=new Map(),q=v=>Math.round(v/S.diag*2e6),n=S.faces.length,up=S.faces.map((_,i)=>i),root=i=>up[i]==i?i:up[i]=root(up[i]),sum=new Map();
  for(let i=0;i<fid.length;i++){const p=[0,1,2].map(j=>[pos[9*i+3*j],pos[9*i+3*j+1],pos[9*i+3*j+2]]),w=cross(sub(p[1],p[0]),sub(p[2],p[0])),l=len(w)||1,N=w.map(v=>v/l),K=p.map(a=>a.map(q).join());for(let j=0;j<3;j++){const a=K[j],b=K[(j+1)%3],k=a<b?a+'|'+b:b+'|'+a,o=E.get(k);if(!o)E.set(k,[fid[i],N]);else if(o[0]!=fid[i]){const A=Math.min(o[0],fid[i]),B=Math.max(o[0],fid[i]),z=sum.get(A*n+B)||[0,0];z[0]++;if(Math.abs(o[1][0]*N[0]+o[1][1]*N[1]+o[1][2]*N[2])>(S.stl?.8:.95))z[1]++;sum.set(A*n+B,z)}}}
  for(const [k,[a,b]] of sum){const A=S.faces[Math.floor(k/n)],B=S.faces[k%n];if(b<.8*a)continue;if(!S.stl&&!(A.kind==B.kind&&A.kind=='Cylinder'&&Math.abs(A.r-B.r)<.01*A.r&&A.vol.join()==B.vol.join()))continue;up[root(k%n)]=root(Math.floor(k/n))}
  const id=new Map(),out=[];S.faces.forEach((F,i)=>{const t=root(i);if(!id.has(t)){id.set(t,out.length);out.push({...F,tags:[],area:0,c:[0,0,0],n:[0,0,0]})}const o=out[id.get(t)];o.tags.push(...F.tags);o.area+=F.area;for(let d=0;d<3;d++){o.c[d]+=F.c[d]*F.area;o.n[d]+=F.n[d]*F.area*(F.flat?1:0)}if(o.tags.length>1)o.flat=o.flat&&F.flat});
  for(const o of out){o.c=o.c.map(v=>v/o.area);const l=len(o.n);o.n=l?o.n.map(v=>v/l):[0,0,0];if(o.flat&&o.tags.length>1&&l<.9999*o.area)o.flat=false}
  for(let i=0;i<fid.length;i++)fid[i]=id.get(root(fid[i]));S.faces=out;
  if(S.stl)for(const k in out){const F=out[k];F.kind=F.flat?'Plane':'Curved';if(!F.flat)F.r=fitRadius(S,+k)}}
// radius from how fast the normal turns along a patch (STL only)
function fitRadius(S,k){const {pos,fid}=S.view,a=[],E=new Map();for(let i=0;i<fid.length;i++)if(fid[i]==k){const p=[0,1,2].map(j=>[pos[9*i+3*j],pos[9*i+3*j+1],pos[9*i+3*j+2]]),w=cross(sub(p[1],p[0]),sub(p[2],p[0])),l=len(w)||1,N=w.map(v=>v/l),c=[0,1,2].map(d=>(p[0][d]+p[1][d]+p[2][d])/3);for(let j=0;j<3;j++){const A=p[j].join(),B=p[(j+1)%3].join(),e=A<B?A+B:B+A,o=E.get(e);if(!o)E.set(e,[N,c]);else{const t=Math.acos(Math.max(-1,Math.min(1,N[0]*o[0][0]+N[1]*o[0][1]+N[2]*o[0][2])));a.push(t/Math.max(len(sub(c,o[1])),1e-9))}}}
  a.sort((x,y)=>x-y);const v=a[Math.floor(a.length*.8)]||0;return v>1e-3?1/v:0}
const pairsUp=(g,t)=>{try{return [...g.model.getAdjacencies(2,t).upward]}catch(e){return[]}};
// boundary triangles by face, with area, mean normal and centre
function surface(S){const g=S.g,{nodeTags:nt,coord}=g.model.mesh.getNodes(),id=new Map();nt.forEach((t,i)=>id.set(t,i));const pos=[],fid=[],info=[];let volume=0;
  S.faces.forEach((F,k)=>{const t=F.tags.flatMap(q=>Array.from(g.model.mesh.getElementsByType(2,q).nodeTags));let A=0,n=[0,0,0],c=[0,0,0];const ns=[];
    for(let i=0;i<t.length;i+=3){const p=[0,1,2].map(j=>{const q=3*id.get(t[i+j]);return[coord[q],coord[q+1],coord[q+2]]}),w=cross(sub(p[1],p[0]),sub(p[2],p[0])),a=len(w)/2;A+=a;for(let d=0;d<3;d++){n[d]+=w[d]/2;c[d]+=a*(p[0][d]+p[1][d]+p[2][d])/3}ns.push([w,a]);volume+=(p[0][0]*w[0]+p[0][1]*w[1]+p[0][2]*w[2])/6;pos.push(...p[0],...p[1],...p[2]);fid.push(k)}
    const l=len(n)||1;info.push({area:A,n:n.map(v=>v/l),flat:l/A>.9999,c:c.map(v=>v/A)})});
  return{pos:Float32Array.from(pos),fid:Int32Array.from(fid),faces:info,volume:Math.abs(volume)}}
// ---- volume mesh: `h` in general, `hf` on small curved faces (holes, fillets) and on faces picked for loads and supports ----
// With `hot` given (x, y, z, size of stressed points), the fine mesh goes around those points, and small and picked faces elsewhere get the coarser `hf1`.
// Bricks are made by splitting each tetrahedron into four, which halves its edges, so they start from tetrahedra of twice the size.
export function meshPart(S,{h,hf,fine=[],hot=null,hf1=hf,type='t10'},say=()=>{}){const g=S.g,o=g.option,brick=type[0]=='h',per=TYPES[type].per;if(brick){h*=2;hf*=2;hf1*=2;if(hot)hot=hot.map((v,i)=>i%4==3?2*v:v)}if(S.stl){if(S.used){const z=openFile(g,S.src,S.name);Object.assign(S,z)}S.used=true}else g.model.mesh.clear(); // an STL's shape lives in its mesh, so it is opened again and not cleared
  
  // target size on a grid: small in the cells that the fine faces pass through, growing away from them
  const V=S.view;let any=false;S.faces.forEach((F,k)=>{const pick=fine.includes(k);F.fine=pick||F.r>0&&F.r<=S.diag/6&&!F.flat;const z=hot?hf1:hf;F.hs=F.fine?(F.r>0&&!F.flat?Math.min(z,Math.max(F.r/3,z/3)):z):0;any||=F.fine});any||=!!hot?.length;g.model.mesh.removeSizeCallback();
  if(hf<h&&any){let lo=hf;for(let i=3;hot&&i<hot.length;i+=4)lo=Math.min(lo,hot[i]);const D=Math.max(Math.cbrt(S.size[0]*S.size[1]*S.size[2]/6e5),S.diag/400,lo*.7),N=S.size.map(v=>Math.ceil(v/D)+3),[nx,ny,nz]=N,G=new Float32Array(nx*ny*nz).fill(h),c=(v,d)=>Math.max(0,Math.min(N[d]-1,Math.round((v-S.b0[d])/D)+1)),gr=3.2;
    for(let i=0;i<V.fid.length;i++){const F=S.faces[V.fid[i]];if(!F.fine)continue;const q=[0,1,2].map(j=>[V.pos[9*i+3*j],V.pos[9*i+3*j+1],V.pos[9*i+3*j+2]]),n=Math.max(1,Math.ceil(Math.max(len(sub(q[0],q[1])),len(sub(q[1],q[2])),len(sub(q[2],q[0])))/(.7*D)));
      for(let a=0;a<=n;a++)for(let b=0;a+b<=n;b++){const p=[0,1,2].map(d=>q[0][d]+(q[1][d]-q[0][d])*a/n+(q[2][d]-q[0][d])*b/n),k=(c(p[2],2)*ny+c(p[1],1))*nx+c(p[0],0);if(F.hs<G[k])G[k]=F.hs}}
    for(let i=0;hot&&i<hot.length;i+=4){const k=(c(hot[i+2],2)*ny+c(hot[i+1],1))*nx+c(hot[i],0);if(hot[i+3]<G[k])G[k]=hot[i+3]}
    const nb=[];for(let z=-1;z<=0;z++)for(let y=-1;y<=(z?1:0);y++)for(let x=-1;x<=(z||y?1:-1);x++)nb.push([x,y,z,Math.hypot(x,y,z)*D/gr]);
    for(let r=0;r<2;r++)for(const s of [1,-1])for(let z=s>0?0:nz-1;z>=0&&z<nz;z+=s)for(let y=s>0?0:ny-1;y>=0&&y<ny;y+=s)for(let x=s>0?0:nx-1;x>=0&&x<nx;x+=s){const k=(z*ny+y)*nx+x;let v=G[k];for(const [a,b,e,w] of nb){const X=x+s*a,Y=y+s*b,Z=z+s*e;if(X<0||Y<0||Z<0||X>=nx||Y>=ny||Z>=nz)continue;const t=G[(Z*ny+Y)*nx+X]+w;if(t<v)v=t}G[k]=v}
    g.model.mesh.setSizeCallback((dim,tag,x,y,z,lc)=>{const X=(x-S.b0[0])/D+1,Y=(y-S.b0[1])/D+1,Z=(z-S.b0[2])/D+1,i=Math.max(0,Math.min(nx-2,Math.floor(X))),j=Math.max(0,Math.min(ny-2,Math.floor(Y))),k=Math.max(0,Math.min(nz-2,Math.floor(Z))),a=X-i,b=Y-j,e=Z-k,q=(k*ny+j)*nx+i,A=nx,B=nx*ny;
      const v=(1-e)*((1-b)*((1-a)*G[q]+a*G[q+1])+b*((1-a)*G[q+A]+a*G[q+A+1]))+e*((1-b)*((1-a)*G[q+B]+a*G[q+B+1])+b*((1-a)*G[q+A+B]+a*G[q+A+B+1]));return Math.min(v,lc,h)})}
  o.setNumber('Mesh.MeshSizeMax',h);o.setNumber('Mesh.MeshSizeMin',Math.min(hf,h)/4);o.setNumber('Mesh.MeshSizeFromCurvature',S.stl?0:brick?hot&&type=='h20'?5:7:hot?8:14);o.setNumber('Mesh.ElementOrder',1);o.setNumber('Mesh.SecondOrderLinear',S.stl?1:0);
  say('Meshing the surface',.1);try{g.model.mesh.generate(1);g.model.mesh.generate(2);say('Filling the solid',.35);g.model.mesh.generate(3)}catch(e){if(/memory|allocation|bounds/i.test(e.message))throw e;console.warn(e.message);throw Error('The part could not be filled with elements at these sizes. Try a smaller general size.')}say('Adding mid-edge nodes',.8);
  const nv=g.model.mesh.getNodes().nodeTags.length;if(nv*per*.85>(brick?LIM.brickNodes:LIM.nodes)*1.6)return{tooBig:Math.round(nv*per*.96)};
  if(type!='t4')g.model.mesh.setOrder(2);say(brick?'Splitting into bricks':'Reading the mesh',.9);return read(S,type)}
function read(S,type){const g=S.g,np=type=='t4'?4:10,nf=type=='t4'?3:6,{nodeTags:nt,coord}=g.model.mesh.getNodes(),mx=nt.reduce((a,b)=>Math.max(a,b),0),id=new Int32Array(mx+1).fill(-1);
  const E=[],M=[];S.vols.forEach((v,k)=>{const t=g.model.mesh.getElementsByType(np==4?4:11,v).nodeTags;for(let i=0;i<t.length;i++)E.push(t[i]);for(let i=0;i<t.length/np;i++)M.push(k)});
  const ne=E.length/np;if(!ne)throw Error('The solid could not be filled with elements. Check that it is closed.');const pos=new Int32Array(mx+1).fill(-1);nt.forEach((t,i)=>pos[t]=i);
  // number nodes element by element in a spatial order, which keeps neighbours close in memory
  const key=new Float64Array(ne),s=S.diag/64;for(let e=0;e<ne;e++){const p=3*pos[E[np*e]],q=d=>Math.max(0,Math.min(63,Math.floor((coord[p+d]-S.b0[d])/s)));let k=0;for(let b=5;b>=0;b--)for(let d=0;d<3;d++)k=k*2+(q(d)>>b&1);key[e]=k}
  const or=Int32Array.from({length:ne},(_,i)=>i).sort((a,b)=>key[a]-key[b]),conn=new Int32Array(np*ne),mat=new Int32Array(ne),xyz=[];let nn=0;
  or.forEach((e,i)=>{mat[i]=M[e];for(let j=0;j<np;j++){const t=E[np*e+j];if(id[t]<0){id[t]=nn++;const p=3*pos[t];xyz.push(coord[p],coord[p+1],coord[p+2])}conn[np*i+j]=id[t]}});
  const tri=[],tf=[],xy=Float64Array.from(xyz);S.faces.forEach((F,k)=>{const t=F.tags.flatMap(q=>Array.from(g.model.mesh.getElementsByType(nf==3?2:9,q).nodeTags));for(let i=0;i<t.length;i+=nf){for(let j=0;j<nf;j++)tri.push(id[t[i+j]]);tf.push(k)}});
  // outward orientation: compare with the element behind each triangle
  const T=Int32Array.from(tri),own=new Map(),P=j=>[xy[3*j],xy[3*j+1],xy[3*j+2]];for(let e=0;e<ne;e++)for(const [a,b,c,d] of [[0,1,2,3],[0,1,3,2],[0,2,3,1],[1,2,3,0]]){const v=[conn[np*e+a],conn[np*e+b],conn[np*e+c]].sort((x,y)=>x-y);own.set(v[0]*4e10+v[1]*2e5+v[2],conn[np*e+d])}
  for(let i=0;i<T.length;i+=nf){const v=[T[i],T[i+1],T[i+2]],w=[...v].sort((x,y)=>x-y),d=own.get(w[0]*4e10+w[1]*2e5+w[2]);if(d===undefined)continue;const a=P(v[0]),n=cross(sub(P(v[1]),a),sub(P(v[2]),a)),q=sub(P(d),a);if(n[0]*q[0]+n[1]*q[1]+n[2]*q[2]>0){T[i+1]=v[2];T[i+2]=v[1];if(nf==6){const m=T[i+3];T[i+3]=T[i+5];T[i+5]=m}}}
  const m={type,npe:np,nf,nn,ne,conn,mat,xy,face:T,tf:Int32Array.from(tf)};if(np==10)unfold(m);return finish(type[0]=='h'?bricks(m,type=='h20'):m)}
// A curved edge can fold a coarse element over itself. Where an element shrinks below a quarter of its straight volume anywhere, its mid-edge nodes move back towards straight.
function unfold(m){const {conn,xy,ne}=m,l4=[0,1,2,3],at=[...l4.map(i=>l4.map(j=>+(i==j))),...ET.map(([a,b])=>l4.map(i=>i==a||i==b?.5:0)),[.25,.25,.25,.25]].map(l=>{const r=l4.map(j=>l4.map(i=>i==j?4*l[j]-1:0));for(const [a,b] of ET){const v=[0,0,0,0];v[a]=4*l[b];v[b]=4*l[a];r.push(v)}return r.flatMap(v=>[v[1]-v[0],v[2]-v[0],v[3]-v[0]])}),J=new Float64Array(9);
  const det=()=>J[0]*(J[4]*J[8]-J[5]*J[7])-J[1]*(J[3]*J[8]-J[5]*J[6])+J[2]*(J[3]*J[7]-J[4]*J[6]);let list=null;for(let pass=0;pass<8;pass++){const bad=[];for(let k=0,n=list?list.length:ne;k<n;k++){const q=10*(list?list[k]:k),o=3*conn[q];for(let a=0;a<3;a++)for(let d=0;d<3;d++)J[3*a+d]=xy[3*conn[q+a+1]+d]-xy[o+d];const V=det();let lo=1e9;
      for(const D of at){J.fill(0);for(let j=0;j<10;j++){const p=3*conn[q+j];for(let a=0;a<3;a++){const w=D[3*j+a];J[3*a]+=w*xy[p];J[3*a+1]+=w*xy[p+1];J[3*a+2]+=w*xy[p+2]}}lo=Math.min(lo,det()/V)}if(lo<.25)bad.push(q/10)}
    if(!bad.length)break;const done=new Set(),near=new Set();for(const e of bad)ET.forEach(([a,b],j)=>{const v=conn[10*e+4+j];if(done.has(v))return;done.add(v);for(let d=0;d<3;d++){const s=(xy[3*conn[10*e+a]+d]+xy[3*conn[10*e+b]+d])/2;xy[3*v+d]=pass>5?s:s+.5*(xy[3*v+d]-s)}});for(let e=0;e<ne;e++)for(let j=4;j<10;j++)if(done.has(conn[10*e+j])){near.add(e);break}list=[...near]}}
// Each tetrahedron becomes four bricks that meet at its centre. New nodes sit on the curved 10-node shape, so neighbours agree on them.
function bricks(m,quad){const FT=[[0,1,2],[0,1,3],[0,2,3],[1,2,3]],C=[0,1,2,3].map(i=>[0,1,2,3].map(j=>+(i==j))),mid=(a,b)=>a.map((v,i)=>(v+b[i])/2),LP=[...C,...ET.map(([a,b])=>mid(C[a],C[b])),...FT.map(f=>C[0].map((_,i)=>f.includes(i)?1/3:0)),[.25,.25,.25,.25]];
  const em=(a,b)=>4+ET.findIndex(e=>e.includes(a)&&e.includes(b)),fm=(...v)=>10+FT.findIndex(f=>v.every(x=>f.includes(x))),H=[[0,1,2,3],[1,0,3,2],[2,0,1,3],[3,0,2,1]].map(([i,j,k,l])=>[i,em(i,j),fm(i,j,k),em(i,k),em(i,l),fm(i,j,l),14,fm(i,k,l)]);
  const shape=l=>[...l.map(v=>v*(2*v-1)),...ET.map(([a,b])=>4*l[a]*l[b])],NP=LP.map(shape),NM=H.map(h=>EH.map(([a,b])=>shape(mid(LP[h[a]],LP[h[b]])))),npe=quad?20:8,nh=4*m.ne,conn=new Int32Array(npe*nh),mat=new Int32Array(nh),xyz=[],nid=new Int32Array(m.nn).fill(-1),fc=new Map(),ed=new Map(),par=[],pw=[],cor=new Int32Array(4*nh),{cn,nc}=corners(m),LM=H.map(h=>EH.map(([a,b])=>mid(LP[h[a]],LP[h[b]])));let nn=0;
  const tie=(e,l)=>{for(let j=0;j<4;j++){par.push(cn[m.conn[10*e+j]]);pw.push(l[j])}},at=(e,N,l)=>{tie(e,l);const p=[0,0,0];for(let j=0;j<10;j++){const q=3*m.conn[10*e+j];for(let d=0;d<3;d++)p[d]+=N[j]*m.xy[q+d]}xyz.push(...p);return nn++},fk=(a,b,c)=>{const v=[a,b,c].sort((x,y)=>x-y);return v[0]*4e10+v[1]*2e5+v[2]},ek=(a,b)=>a<b?a*67108864+b:b*67108864+a;
  for(let e=0;e<m.ne;e++){const g=[];const get=p=>{if(g[p]!==undefined)return g[p];if(p<10){const b=m.conn[10*e+p];if(nid[b]<0){if(p<4){par.push(cn[b],0,0,0);pw.push(1,0,0,0)}else tie(e,LP[p]);nid[b]=nn++;xyz.push(m.xy[3*b],m.xy[3*b+1],m.xy[3*b+2])}return g[p]=nid[b]}if(p<14){const k=fk(...FT[p-10].map(i=>m.conn[10*e+i]));let v=fc.get(k);if(v===undefined)fc.set(k,v=at(e,NP[p],LP[p]));return g[p]=v}return g[p]=at(e,NP[p],LP[p])};
    H.forEach((h,i)=>{const q=npe*(4*e+i);mat[4*e+i]=m.mat[e];for(let j=0;j<4;j++)cor[4*(4*e+i)+j]=cn[m.conn[10*e+j]];for(let j=0;j<8;j++)conn[q+j]=get(h[j]);if(quad)EH.forEach(([a,b],j)=>{const k=ek(conn[q+a],conn[q+b]);let v=ed.get(k);if(v===undefined)ed.set(k,v=at(e,NM[i][j],LM[i][j]));conn[q+8+j]=v})})}
  const face=[],tf=[];for(let i=0;i<m.tf.length;i++){const t=m.face.subarray(6*i,6*i+6),c=fc.get(fk(t[0],t[1],t[2])),n=[...t].map(v=>nid[v]);for(const q of [[n[0],n[3],c,n[5]],[n[1],n[4],c,n[3]],[n[2],n[5],c,n[4]]]){face.push(...q);if(quad)for(let j=0;j<4;j++)face.push(ed.get(ek(q[j],q[(j+1)%4])));tf.push(m.tf[i])}}
  return{type:m.type,npe,nf:quad?8:4,nn,ne:nh,conn,mat,xy:Float64Array.from(xyz),face:Int32Array.from(face),tf:Int32Array.from(tf),nc,cor,par:Int32Array.from(par),pw:Float64Array.from(pw)}}
// For the solver's multigrid: numbers for the corners of the tetrahedra, and every node as a mix of four of them
function corners(m){const cn=new Int32Array(m.nn).fill(-1);let nc=0;for(let e=0;e<m.ne;e++)for(let j=0;j<4;j++){const v=m.conn[m.npe*e+j];if(cn[v]<0)cn[v]=nc++}return{cn,nc}}
function finish(m){const {npe,nn,ne,conn,xy,face:T,tf,nf}=m,nv=TYPES[m.type].nv;
  if(!m.cor){const {cn,nc}=corners(m),par=new Int32Array(4*nn),pw=new Float64Array(4*nn),cor=new Int32Array(4*ne);for(let e=0;e<ne;e++){for(let j=0;j<4;j++){const v=conn[npe*e+j];cor[4*e+j]=par[4*v]=cn[v];pw[4*v]=1}for(let j=4;j<npe;j++){const v=conn[npe*e+j];ET[j-4].forEach((a,k)=>{par[4*v+k]=cn[conn[npe*e+a]];pw[4*v+k]=.5})}}Object.assign(m,{nc,cor,par,pw})}
  // sharp inside corners: edges between two faces that close in by more than 20 degrees, where stress has no true peak
  const sharp=new Uint8Array(nn),eg=new Map(),P=j=>[xy[3*j],xy[3*j+1],xy[3*j+2]],dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],edge=[],nk=nf%3?4:3;for(let i=0;i<T.length;i+=nf)for(let j=0;j<nk;j++){const a=T[i+j],b=T[i+(j+1)%nk],k=Math.min(a,b)*67108864+Math.max(a,b),o=eg.get(k);if(o===undefined){eg.set(k,i);continue}if(tf[o/nf]==tf[i/nf])continue;
    const A=P(a),n=cross(sub(P(T[o+1]),P(T[o])),sub(P(T[o+2]),P(T[o]))),c=[0,0,0];for(let q=0;q<nk;q++)P(T[i+q]).forEach((v,d)=>c[d]+=v/nk);const q=sub(c,A),e=sub(P(b),A),h=len(cross(e,q))/len(e);if(dot(n,q)/len(n)>(nk==4?.5:.34)*h)edge.push(a,b)}
  const on=new Uint8Array(nn);for(const i of edge)on[i]=1;if(edge.length)for(let e=0;e<ne;e++){let h=0;for(let j=0;j<nv;j++)h|=on[conn[npe*e+j]];if(h)for(let j=0;j<npe;j++)sharp[conn[npe*e+j]]=1}
  return Object.assign(m,{sharp})}
// ---- loads and supports ----
// integration over a face patch: [u, v, weight] and shape functions with their slopes, for 3-, 6-, 4- and 8-node patches
const Q=Math.sqrt(.6),G2=[-1,1].map(v=>v/Math.sqrt(3)),TQ=[[1/6,1/6,1/6],[2/3,1/6,1/6],[1/6,2/3,1/6]],QR={3:TQ,6:TQ,4:G2.flatMap(u=>G2.map(v=>[u,v,1])),8:[[-Q,5/9],[0,8/9],[Q,5/9]].flatMap(([u,a])=>[[-Q,5/9],[0,8/9],[Q,5/9]].map(([v,b])=>[u,v,a*b]))};
const QC=[[-1,-1],[1,-1],[1,1],[-1,1]],patch=(nf,u,v)=>{const w=1-u-v;if(nf==3)return[[w,u,v],[-1,1,0],[-1,0,1]];if(nf==6)return[[w*(2*w-1),u*(2*u-1),v*(2*v-1),4*w*u,4*u*v,4*v*w],[1-4*w,4*u-1,0,4*(w-u),4*v,-4*v],[1-4*w,0,4*v-1,-4*u,4*u,4*(w-v)]];
  if(nf==4)return[QC.map(([a,b])=>(1+a*u)*(1+b*v)/4),QC.map(([a,b])=>a*(1+b*v)/4),QC.map(([a,b])=>b*(1+a*u)/4)];
  return[[...QC.map(([a,b])=>(1+a*u)*(1+b*v)*(a*u+b*v-1)/4),(1-u*u)*(1-v)/2,(1+u)*(1-v*v)/2,(1-u*u)*(1+v)/2,(1-u)*(1-v*v)/2],[...QC.map(([a,b])=>a*(1+b*v)*(2*a*u+b*v)/4),-u*(1-v),(1-v*v)/2,-u*(1+v),-(1-v*v)/2],[...QC.map(([a,b])=>b*(1+a*u)*(2*b*v+a*u)/4),-(1-u*u)/2,-v*(1+u),(1-u*u)/2,-v*(1-u)]]};
function faceInt(m,faces,fn){const s=new Set(faces),F=new Float64Array(3*m.nn),R=[0,0,0],nf=m.nf,rule=QR[nf].map(([u,v,w])=>[w,...patch(nf,u,v)]);for(let i=0;i<m.tf.length;i++)if(s.has(m.tf[i])){const t=m.face.subarray(nf*i,nf*i+nf);for(const [w,N,a,b] of rule){const p=[0,0,0],q=[0,0,0];
      for(let j=0;j<nf;j++)for(let d=0;d<3;d++){const x=m.xy[3*t[j]+d];p[d]+=a[j]*x;q[d]+=b[j]*x}const n=cross(p,q),l=len(n),tr=fn(n.map(x=>x/l)),c=l*w;for(let j=0;j<nf;j++)for(let d=0;d<3;d++){const f=N[j]*tr[d]*c;F[3*t[j]+d]+=f;R[d]+=f}}}return{F,R}}
export function setLoads(m,sup,lds){const fix=new Uint8Array(3*m.nn),F=new Float64Array(3*m.nn),isSup=new Uint8Array(m.nn),sid=new Int32Array(m.nn).fill(-1);
  sup.forEach((s,k)=>{const f=new Set(s.faces);for(let i=0;i<m.tf.length;i++)if(f.has(m.tf[i]))for(let j=0;j<m.nf;j++){const v=m.face[m.nf*i+j];if(s.x)fix[3*v]=1;if(s.y)fix[3*v+1]=1;if(s.z)fix[3*v+2]=1;isSup[v]=1;sid[v]=k}});
  for(const l of lds){if(l.type=='pressure'){const r=faceInt(m,l.faces,n=>n.map(x=>-x*l.p));for(let i=0;i<F.length;i++)F[i]+=r.F[i];continue}
    const mag=len(l.f);if(!mag)continue;const e=l.f.map(x=>x/mag);let r,k;if(l.pin){r=faceInt(m,l.faces,n=>{const c=Math.max(0,-(n[0]*e[0]+n[1]*e[1]+n[2]*e[2]));return n.map(x=>-c*x)});k=mag/(r.R[0]*e[0]+r.R[1]*e[1]+r.R[2]*e[2])}else{r=faceInt(m,l.faces,()=>e);k=mag/(r.R[0]*e[0]+r.R[1]*e[1]+r.R[2]*e[2])}
    if(!isFinite(k))throw Error('A load can’t push on the face it is on in that direction.');for(let i=0;i<F.length;i++)F[i]+=k*r.F[i]}
  // do the supports stop all six rigid motions?
  const A=Array.from({length:6},()=>new Float64Array(6)),c=[0,0,0];let n=0,sc=0;for(let i=0;i<m.nn;i++)if(fix[3*i]||fix[3*i+1]||fix[3*i+2]){n++;for(let d=0;d<3;d++)c[d]+=m.xy[3*i+d]}for(let d=0;d<3;d++)c[d]/=n||1;for(let i=0;i<m.nn;i++)for(let d=0;d<3;d++)sc=Math.max(sc,Math.abs(m.xy[3*i+d]-c[d]));
  for(let i=0;i<m.nn;i++){const [x,y,z]=[0,1,2].map(d=>(m.xy[3*i+d]-c[d])/sc),R=[[1,0,0,0,z,-y],[0,1,0,-z,0,x],[0,0,1,y,-x,0]];for(let d=0;d<3;d++)if(fix[3*i+d])for(let a=0;a<6;a++)for(let b=0;b<6;b++)A[a][b]+=R[d][a]*R[d][b]/n}
  let rank=0;const W=A.map(r=>[...r]);for(let s=0;s<6;s++){let p=-1,b=1e-7;for(let i=s;i<6;i++)if(W[i][i]>b){b=W[i][i];p=i}if(p<0)break;rank++;[W[s],W[p]]=[W[p],W[s]];for(const r of W)[r[s],r[p]]=[r[p],r[s]];for(let i=s+1;i<6;i++){const q=W[i][s]/W[s][s];for(let j=s;j<6;j++)W[i][j]-=q*W[s][j]}}
  return{fix,F,isSup,sid,rank,nsup:sup.length}}
// yield, tensile strength and the plastic strain there give a Ramberg-Osgood curve
export function curve({E,sy,su,eu}){if(!(su>sy)||!(eu>.004))return null;const n=Math.log(eu/.002)/Math.log(su/sy),q=[.002,.003,.005,.01,.02,.03,.05,.07,.1,.15,.2,.3].filter(e=>e<eu*.999).concat(eu,eu*1.3).map(e=>{const s=sy*(e/.002)**(1/n),t=e+s/E,S=s*(1+t);return[S,Math.log(1+t)-S/E]}),o=[sy,0];q.slice(1).forEach(([s,e])=>o.push(s,e-q[0][1]));o.push(q[q.length-1][0]*1.01,1);return Float64Array.from(o)}
// ---- solution: linear at 1x the loads, or load steps up to `top` times the loads ----
export async function solvePart(wasm,m,L,mats,{nl=false,top=1,steps=10},say=async()=>{}){
  const x=(await WebAssembly.instantiate(wasm,{})).instance.exports,put=a=>{const p=x.alloc(a.byteLength);if(!p)throw Error('memory');new a.constructor(x.memory.buffer,p,a.length).set(a);return p},t0=performance.now();
  const mp=new Float64Array(mats.flatMap(a=>[a.E/3/(1-2*a.nu),a.E/2/(1+a.nu)])),cs=new Int32Array(mats.length+1),cv=[];mats.forEach((a,i)=>{const c=nl?curve(a):null;if(c)cv.push(...c);cs[i+1]=cv.length/2});
  await say('Building the model',.02);const e=x.setup(TYPES[m.type].k,m.nn,m.ne,m.nc,mats.length,put(m.conn),put(m.par),put(m.pw),put(m.cor),put(m.mat),put(m.xy),put(L.fix),put(L.F),put(mp),put(cs),put(Float64Array.from(cv.length?cv:[0])));if(e>0||x.prep())throw Error('memory');
  let cg=0,its=0,note='Solving',frac=.1;const mk=async()=>{const r=x.precond();if(r)throw Error(r==1?'memory':'The mesh could not be solved. Try a slightly different size.')};
  const lin=async tol=>{x.start();for(let i=0;;){const rn=x.steps(3);i+=3;cg+=3;if(!(rn<1e30))throw Error('The solution ran away. Check the supports.');await say(note,nl?frac:Math.min(.97,.15+.8*Math.log(rn)/Math.log(tol)));if(rn<=tol)return i;if(i>1500)throw Error('The solution did not settle. Check the supports.')}};
  const yv=mats.map(a=>a.sy),nmat=new Int32Array(m.nn);for(let i=0;i<m.conn.length;i++)nmat[m.conn[i]]=m.mat[i/m.npe|0];
  const np=m.npe,take=(lam,k=1)=>{const sp=x.nodal(),S=new Float64Array(x.memory.buffer,sp,9*m.nn),U=new Float64Array(x.memory.buffer,x.disp(),3*m.nn),R=new Float64Array(x.memory.buffer,x.force(),3*m.nn),vm=new Float32Array(m.nn),pe=new Float32Array(m.nn),uu=new Float32Array(3*m.nn),r={lam,R:Array.from({length:L.nsup},()=>[0,0,0])};let w=0,d=0,a=-1,b=-1,c=-1,q=-1;
    for(let i=0;i<m.nn;i++){const o=9*i,[s0,s1,s2,s3,s4,s5]=[S[o],S[o+1],S[o+2],S[o+3],S[o+4],S[o+5]],v=k*Math.sqrt(.5*((s0-s1)**2+(s1-s2)**2+(s2-s0)**2)+3*(s3*s3+s4*s4+s5*s5));vm[i]=v;pe[i]=Math.max(0,S[o+6])*100;for(let j=0;j<3;j++){uu[3*i+j]=U[3*i+j]*k;w+=U[3*i+j]*k*L.F[3*i+j]}
      const un=Math.hypot(uu[3*i],uu[3*i+1],uu[3*i+2]);if(un>d||c<0){d=un;c=i}if(a<0||v>vm[a])a=i;if(!L.near[i]&&(b<0||v>vm[b]))b=i;if(q<0||pe[i]>pe[q])q=i;if(L.sid[i]>=0)for(let j=0;j<3;j++)r.R[L.sid[i]][j]+=R[3*i+j]*k}
    const spread=i=>{let z=0;for(let e=0;e<m.ne;e++){let h=0;for(let j=0;j<np;j++)h|=m.conn[np*e+j]==i;if(h)for(let j=0;j<np;j++){const o=9*m.conn[np*e+j];z=Math.max(z,(S[o+7]-S[o+8])*k)}}return z}; // largest jump between elements around a node
    const pt=i=>i<0?null:{i,x:[m.xy[3*i],m.xy[3*i+1],m.xy[3*i+2]],s:vm[i],own:(S[9*i+7]-S[9*i+8])*k/Math.max(vm[i],1e-9),sp:spread(i)/Math.max(vm[i],1e-9),sharp:!!m.sharp[i],mat:nmat[i]};let sf=1e9,si=-1,sn=1e9,ni=-1;for(let i=0;i<m.nn;i++){const z=yv[nmat[i]]/Math.max(vm[i],1e-9);if(z<sf){sf=z;si=i}if(!L.near[i]&&z<sn){sn=z;ni=i}}
    return Object.assign(r,{vm,pe,u:uu,d,dAt:pt(c),peak:pt(a),away:pt(b),pmax:pe[q],pAt:pt(q),work:w/2,sf,sfAt:pt(si),sfAway:sn,sfAwayAt:pt(ni)})};
  // nodes within about two elements of a support, where a perfectly rigid hold makes false peaks
  L.near=new Uint8Array(L.isSup);for(let p=0;p<2;p++){const z=new Uint8Array(L.near);for(let e=0;e<m.ne;e++){let h=0;for(let j=0;j<np;j++)h|=L.near[m.conn[np*e+j]];if(h)for(let j=0;j<np;j++)z[m.conn[np*e+j]]=1}L.near=z}
  x.residual(1,0);await say('Preparing the solver',.06);await mk();const first=await lin(1e-7);x.update(1);x.residual(1,0);const el=take(1),out={nl,el,frames:[],cg,its:0,first,bad:e<0?-e:0,vol:mats.map((_,i)=>x.volume(i)),levels:[0,1,2,3,4].map(i=>x.levels(i)).filter(Boolean)};
  if(nl){const ly=.9*el.sf;out.ly=el.sf;let lam=Math.min(ly,top),prev=lam,stop=0,why='';
    if(top>ly){x.scale(ly);x.residual(ly,1);x.commit();const T=[];for(let i=1;i<=steps;i++){const t=top*i/steps;if(t>ly)T.push(t)}const eu=mats.map(a=>a.eu);
      go:for(const t of T){let step=Math.min(t-lam,.25*ly);while(t-lam>1e-9*top){const to=Math.min(t,lam+step);note=`Load ${(100*to).toFixed(0)}%`;frac=.1+.88*(to/top)**2;x.predict((to-lam)/prev);let rr=x.residual(to,1),ok=rr<1e-4,best=rr;
          for(let i=0;i<14&&!ok;i++){its++;if(i==0||i%5==4)await mk();await lin(Math.max(5e-4,Math.min(.02,.1*rr)));x.update(1);let n=x.residual(to,1),a=1;for(let h=0;h<4&&!(n<rr*1.5);h++){x.update(-a/2);a/=2;n=x.residual(to,1)}rr=n;ok=rr<1e-4;if(!(rr<1e6)||i>6&&rr>best)break;best=Math.min(best,rr)}
          if(ok){const f=take(to),q=nmat[f.pAt.i];f.listed=t-to<=1e-9*top;if(f.pmax/100>eu[q]){stop=to;why='strain';break go}x.commit();prev=to-lam;lam=to;out.frames.push(f);step=Math.min(t-lam,prev*1.5,.25*ly)}else{step=(to-lam)/2;if(step<.004*ly){stop=lam;why='collapse';break go}}}}}
    Object.assign(out,{stop,why,top:lam})}
  out.cg=cg;out.its=its;out.ms=performance.now()-t0;out.mem=x.mem();return out}
