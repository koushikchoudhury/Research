// SPDX-License-Identifier: GPL-3.0-or-later
// Solid models of the ready-made parts, built with Gmsh's Open CASCADE kernel from the sizes in parts.cjs
import P from './parts.cjs';const {GEAR,KEY,camKey}=P;
const tags=r=>(r.outDimTags??r).slice(0,2),only=(r,d)=>{const t=r.outDimTags,o=[];for(let i=0;i<t.length;i+=2)if(t[i]==d)o.push(d,t[i+1]);return o};
const box=(o,...a)=>[3,o.addBox(...a)],cyl=(o,...a)=>[3,o.addCylinder(...a)],face=(o,c)=>o.addPlaneSurface([o.addCurveLoop(c)]);
// a turned part: [x, radius, fillet to the next point] around the X axis
function turned(o,P){const pt=(x,r)=>o.addPoint(x,0,r),L=[],q=[[P[0][0],0],...P,[P[P.length-1][0],0]];const first=pt(...q[0]);let p=first;
  for(let i=1;i<q.length;i++){const [x,r,f]=q[i];if(!f){const n=pt(x,r);L.push(o.addLine(p,n));p=n;continue}const a=q[i-1],b=q[i+1],u=[Math.sign(a[0]-x),Math.sign(a[1]-r)],v=[Math.sign(b[0]-x),Math.sign(b[1]-r)],s=pt(x+u[0]*f,r+u[1]*f),e=pt(x+v[0]*f,r+v[1]*f),c=pt(x+(u[0]+v[0])*f,r+(u[1]+v[1])*f);L.push(o.addLine(p,s),o.addCircleArc(s,c,e));p=e}
  L.push(o.addLine(p,first));return only(o.revolve([2,face(o,L)],0,0,0,1,0,0,2*Math.PI),3)}
// a slot with round ends along X, centred at x, cut down from z to z+h
const slot=(o,x,l,w,z,h)=>{const a=x-l/2+w/2,b=x+l/2-w/2;return tags(o.fuse(box(o,a,-w/2,z,b-a,w,h),[...cyl(o,a,0,z,0,0,h,w/2),...cyl(o,b,0,z,0,0,h,w/2)]))};
export const MAKE={
angle_bracket(g,d){const o=g.model.occ,{t,W,L,H,b,h,r,rib}=d,y=(W-b)/2;let v=tags(o.fuse(box(o,0,0,0,L,W,t),box(o,0,0,0,t,W,H)));
  const p=[[t-1,t-1],[t+rib,t-1],[t+rib,t],[t,t+rib],[t-1,t+rib]].map(([x,z])=>o.addPoint(x,y,z)),w=o.extrude([2,face(o,p.map((a,i)=>o.addLine(a,p[(i+1)%5])))],0,b,0);v=tags(o.fuse(v,only(w,3)));o.synchronize();
  if(r>0){const E=[],e=g.model.getEntities(1).dimTags;for(let i=0;i<e.length;i+=2){const q=g.model.getBoundingBox(1,e[i+1]),on=(a,b)=>Math.abs(a-b)<1e-3,inY=q.ymin>y-.01&&q.ymax<y+b+.01;
      if(on(q.xmin,t)&&on(q.xmax,t)&&q.zmin>t-.01&&(on(q.zmax,t)||inY&&q.zmax<t+rib+.01)||on(q.zmin,t)&&on(q.zmax,t)&&q.xmin>t-.01&&inY&&q.xmax<t+rib+.01)E.push(e[i+1])}v=tags(o.fillet([v[1]],E,[r],true))}
  const a=1.5*h,k=[];for(const q of[a,W-a])k.push(...cyl(o,-1,q,H-a,t+2,0,0,h/2),...cyl(o,L-a,q,-1,0,0,t+2,h/2));o.cut(v,k)},
flange(g,d){const o=g.model.occ,v=turned(o,[[0,d.D/2],[d.t,d.D/2],[d.t,d.Dh/2,d.r],[d.H,d.Dh/2]]);o.rotate(v,0,0,0,0,1,0,-Math.PI/2);const h=cyl(o,0,0,-1,0,0,d.H+2,d.bore/2);for(let i=0;i<d.n;i++){const a=2*Math.PI*i/d.n;h.push(...cyl(o,d.pcd/2*Math.cos(a),d.pcd/2*Math.sin(a),-1,0,0,d.t+2,d.h/2))}o.cut(v,h)},
shaft(g,d){const o=g.model.occ,a=d.l1,b=a+d.l2;const v=turned(o,[[0,d.d1/2],[a,d.d1/2,d.r],[a,d.d2/2],[b,d.d2/2],[b,d.d3/2,d.r],[b+d.l3,d.d3/2]]);o.cut(v,slot(o,a+d.l2/2,d.kl,d.kw,d.d2/2-d.kd,d.kd+2))},
tangent_camshaft(g,d){const o=g.model.occ,s=d.ls/2,a=s+d.lj,w=d.w/2,R=d.ds/2,f=d.rf,rs=Math.min(.8,(d.ds-d.dj)/4),rd=Math.min(1,(d.dj-d.dd)/4),c=1;
  let v=turned(o,[[-a-d.ld,d.dd/2-c],[-a-d.ld+c,d.dd/2],[-a,d.dd/2,rd],[-a,d.dj/2],[-s,d.dj/2,rs],[-s,R],[-w,R,f],[-w,R+f+.5],[w,R+f+.5],[w,R,f],[s,R],[s,d.dj/2,rs],[a-c,d.dj/2],[a,d.dj/2-c]]);
  const e=d.rb+d.lift-d.rn,q=Math.acos((d.rb-d.rn)/e),S=Math.sin(q),C=Math.cos(q),P=(y,z)=>o.addPoint(-w,y,z),O=P(0,0),N=P(0,e),p1=P(d.rb*S,d.rb*C),p2=P(d.rn*S,e+d.rn*C),p3=P(0,e+d.rn),p4=P(-d.rn*S,e+d.rn*C),p5=P(-d.rb*S,d.rb*C),p6=P(0,-d.rb);
  const cam=o.extrude([2,face(o,[o.addLine(p1,p2),o.addCircleArc(p2,N,p4),o.addLine(p4,p5),o.addCircleArc(p5,O,p6),o.addCircleArc(p6,O,p1)])],d.w,0,0);v=tags(o.fuse(v,only(cam,3)));
  const k=camKey(d);o.cut(v,slot(o,-a-d.ld/2,k.l,k.w,d.dd/2-k.h,k.w+2))},
spur_gear(g,d){const o=g.model.occ,K=KEY(d.bore),{rb,ra,rr,th,rf:ro}=GEAR(d),z0=-d.b/2,pt=(r,t)=>o.addPoint(r*Math.cos(t),r*Math.sin(t),z0),O=o.addPoint(0,0,z0);
  // the flank is a radial line below the base circle and an involute above it; the root fillet touches it and the root circle
  const P=r=>{const t=th(r);return[r*Math.cos(t),r*Math.sin(t)]},nrm=r=>{const e=1e-4*r,a=P(Math.max(r-e,rr*.99)),b=P(r+e),l=Math.hypot(b[0]-a[0],b[1]-a[1]);return[-(b[1]-a[1])/l,(b[0]-a[0])/l]},off=r=>{const p=P(r),n=nrm(r);return Math.hypot(p[0]+ro*n[0],p[1]+ro*n[1])-(rr+ro)};
  let a=rr,b=ra;for(let i=0;i<60;i++){const m=(a+b)/2;off(m)<0?a=m:b=m}const rt=(a+b)/2,pc=P(rt),n=nrm(rt),cx=pc[0]+ro*n[0],cy=pc[1]+ro*n[1],tc=Math.atan2(cy,cx),rc=Math.hypot(cx,cy),rs=ra-.75*d.m,tip=th(ra),line=rt<rb-1e-3*d.m,r0=line?rb:rt;
  const fl=(u,v,k)=>Array.from({length:k},(_,i)=>u+(v-u)*i/(k-1)),low=fl(r0,rs,6),top=fl(rs,ra,4),C=[];let prev=null,first=null;
  const pitch=2*Math.PI/d.z;for(let i=0;i<d.z;i++){const q=i*pitch,side=s=>{const m=(r,t)=>pt(r,q+s*t),foot=m(rr,tc),cen=m(rc,tc),t0=m(rt,th(rt)),b0=line?m(rb,th(rb)):t0,mid=low.slice(1,-1).map(r=>m(r,th(r))),sp=m(rs,th(rs)),up=top.slice(1,-1).map(r=>m(r,th(r))),e=m(ra,tip);return{foot,cen,t0,b0,mid,sp,up,e}},A=side(-1),B=side(1);
    if(prev)C.push(o.addCircleArc(prev,O,A.foot));else first=A.foot;
    C.push(o.addCircleArc(A.foot,A.cen,A.t0));if(line)C.push(o.addLine(A.t0,A.b0));C.push(o.addSpline([A.b0,...A.mid,A.sp]),o.addSpline([A.sp,...A.up,A.e]),o.addCircleArc(A.e,O,B.e),o.addSpline([B.e,...B.up.reverse(),B.sp]),o.addSpline([B.sp,...B.mid.reverse(),B.b0]));if(line)C.push(o.addLine(B.b0,B.t0));C.push(o.addCircleArc(B.t0,B.cen,B.foot));prev=B.foot}
  C.push(o.addCircleArc(prev,O,first));const v=only(o.extrude([2,face(o,C)],0,0,d.b),3);o.cut(v,tags(o.fuse(cyl(o,0,0,z0-1,0,0,d.b+2,d.bore/2),box(o,-K[1]/2,0,z0-1,K[1],d.bore/2+K[2],d.b+2))))}};
