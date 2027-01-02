// SPDX-License-Identifier: GPL-3.0-or-later
// 4- and 10-node tetrahedra, 8-node bricks (mean dilatation) and 20-node bricks (reduced integration).
// Small strain, linear or J2 plasticity with isotropic hardening, several materials.
// Conjugate gradients on the matrix-free operator; preconditioner = 3x3 node blocks + smoothed-aggregation
// multigrid (rigid-body modes) on a linear tetrahedron stiffness. Every node is a mix of its tetrahedron's four corners.
typedef unsigned char u8; typedef double D; typedef unsigned long ul;
#define X(n) __attribute__((export_name(#n)))
extern u8 __heap_base; static ul top=0,mark=0,peak=0;
void*memset(void*p,int c,ul n){u8*q=p;while(n--)*q++=c;return p;}
void*memcpy(void*a,const void*b,ul n){u8*x=a;const u8*y=b;while(n--)*x++=*y++;return a;}
static void zero(void*p,ul n){__builtin_memset(p,0,n);}
static int oom=0;
X(alloc) void*alloc(ul n){if(!top)top=((ul)&__heap_base+63)&~63ul;n=(n+63)&~63ul;if(top+n<top){oom=1;return 0;}ul e=top+n,h=__builtin_wasm_memory_size(0)*65536ul;
  if(h&&e>h&&__builtin_wasm_memory_grow(0,(e-h+65535)/65536)==(ul)-1){oom=1;return 0;}void*p=(void*)top;top=e;if(top>peak)peak=top;return p;}
static D*vec(ul n){D*p=alloc(n*8);if(p)zero(p,n*8);return p;}
static int*ivec(ul n){int*p=alloc(n*4);if(p)zero(p,n*4);return p;}
#define SQ __builtin_sqrt
#define AB __builtin_fabs
#define INL static inline __attribute__((always_inline))
static int TY,NN,NG,NV,NM; // element type, nodes, integration points, corners, mid-edge nodes
static int nn,ne,N,nc,nm,*conn,*par,*cor,*mat;static D*xy,*pw; // par, pw: each node's four corners and shares; cor: each element's corners
static u8*fix;static D*F;static D*mp;static int*cs;static D*cv; // mp: K,G per material; cs: curve start
static D*dN,*dB,*wg,*ep,*al,*epn,*aln,*sg,*tg,*u,*uc,*up,*d,*r,*z,*p,*Ap,*Fi,*M;static D rz,r0;static D ex[10][4];static u8*pl;
static const int ET[6][2]={{0,1},{1,2},{0,2},{0,3},{2,3},{1,3}}; // gmsh order of the mid-edge nodes
static const signed char HX[20][3]={{-1,-1,-1},{1,-1,-1},{1,1,-1},{-1,1,-1},{-1,-1,1},{1,-1,1},{1,1,1},{-1,1,1},{0,-1,-1},{1,0,-1},{0,1,-1},{-1,0,-1},{0,-1,1},{1,0,1},{0,1,1},{-1,0,1},{-1,-1,0},{1,-1,0},{1,1,0},{-1,1,0}};
static void grad(D x,D y,D w,D(*g)[3]){ // shape function gradients in the element's own coordinates
  if(TY<2){D l[4]={1-x-y-w,x,y,w};static const D gl[4][3]={{-1,-1,-1},{1,0,0},{0,1,0},{0,0,1}};
    for(int a=0;a<4;a++)for(int k=0;k<3;k++)g[a][k]=(TY?4*l[a]-1:1)*gl[a][k];
    for(int a=0;a<NM;a++){int i=ET[a][0],j=ET[a][1];for(int k=0;k<3;k++)g[4+a][k]=4*(l[i]*gl[j][k]+l[j]*gl[i][k]);}return;}
  D c[3]={x,y,w};for(int a=0;a<NN;a++){D f[3],h[3];int m=-1;for(int k=0;k<3;k++){int q=HX[a][k];if(!q){m=k;f[k]=1-c[k]*c[k];h[k]=-2*c[k];}else{f[k]=1+q*c[k];h[k]=q;}}
    D e[3]={h[0]*f[1]*f[2],f[0]*h[1]*f[2],f[0]*f[1]*h[2]};if(m>=0)for(int k=0;k<3;k++)g[a][k]=e[k]/4;else if(TY==2)for(int k=0;k<3;k++)g[a][k]=e[k]/8;
    else{D t=HX[a][0]*x+HX[a][1]*y+HX[a][2]*w-2;for(int k=0;k<3;k++)g[a][k]=e[k]*(t+f[k])/8;}}}
X(setup) int setup(int ty,int nn_,int ne_,int nc_,int nm_,int*co,int*pa,D*pw_,int*cr,int*ma,D*xy_,u8*fx,D*F_,D*m_,int*cs_,D*cv_){
  TY=ty;NN=(int[]){4,10,8,20}[ty];NG=(int[]){1,4,8,8}[ty];NV=ty<2?4:8;NM=NN-NV;
  nn=nn_;ne=ne_;nc=nc_;nm=nm_;conn=co;par=pa;pw=pw_;cor=cr;mat=ma;xy=xy_;fix=fx;F=F_;mp=m_;cs=cs_;cv=cv_;N=3*nn;ul g=(ul)ne*NG;int S=3*NN;
  dN=vec(g*S);dB=ty==2?vec((ul)ne*S):0;wg=vec(g);ep=vec(g*6);al=vec(g);epn=vec(g*6);aln=vec(g);sg=vec(g*6);tg=vec(g*8);pl=alloc(g);
  u=vec(N);uc=vec(N);up=vec(N);d=vec(N);r=vec(N);z=vec(N);p=vec(N);Ap=vec(N);Fi=vec(N);M=vec(3ul*N);if(oom)return 1;zero(pl,g);
  static const D a=.5854101966249685,b=.1381966011250105,h=.5773502691896258;int bad=0;
  for(int i=0;i<NN&&ty<2;i++){if(ty==0)ex[i][0]=1;else if(ty==1){D l[4]={0};if(i<4)l[i]=1;else l[ET[i-4][0]]=l[ET[i-4][1]]=.5;for(int k=0;k<4;k++)ex[i][k]=(l[k]-b)/(a-b);}
}
  for(int k=0;k<NG;k++){D x,y,w,W;if(ty==0){x=y=w=.25;W=1./6;}else if(ty==1){x=k==1?a:b;y=k==2?a:b;w=k==3?a:b;W=1./24;}else{x=k&1?h:-h;y=k&2?h:-h;w=k&4?h:-h;W=1;}
    D gr[20][3];grad(x,y,w,gr);
    for(int e=0;e<ne;e++){D J[3][3]={{0}},I[3][3];
      for(int i=0;i<NN;i++){const D*q=xy+3ul*conn[NN*e+i];for(int j=0;j<3;j++)for(int c=0;c<3;c++)J[j][c]+=gr[i][j]*q[c];}
      for(int i=0;i<3;i++)for(int j=0;j<3;j++){int i1=(i+1)%3,i2=(i+2)%3,j1=(j+1)%3,j2=(j+2)%3;I[j][i]=J[i1][j1]*J[i2][j2]-J[i1][j2]*J[i2][j1];}
      D det=J[0][0]*I[0][0]+J[0][1]*I[1][0]+J[0][2]*I[2][0];if(!(det>0)){bad++;det=det==0?1e-12:AB(det);}
      D*o=dN+((ul)e*NG+k)*S;for(int i=0;i<NN;i++)for(int c=0;c<3;c++)o[3*i+c]=(I[c][0]*gr[i][0]+I[c][1]*gr[i][1]+I[c][2]*gr[i][2])/det;wg[(ul)e*NG+k]=det*W;}}
  if(dB)for(int e=0;e<ne;e++){D v=0,*m=dB+(ul)e*S;for(int k=0;k<NG;k++){D W=wg[(ul)e*NG+k];const D*o=dN+((ul)e*NG+k)*S;v+=W;for(int i=0;i<S;i++)m[i]+=W*o[i];}for(int i=0;i<S;i++)m[i]/=v;}
  return bad?-bad:0;}
static void hard(int m,D a,D*s,D*h){const D*c=cv+2*cs[m];int n=cs[m+1]-cs[m],i=0;while(i<n-2&&a>c[2*i+3])i++;D t=(c[2*i+2]-c[2*i])/(c[2*i+3]-c[2*i+1]);*h=t;*s=c[2*i]+t*(a-c[2*i+1]);}
// mb: mean gradients of an 8-node brick, which replace the volume change at each point so that bending and yielding don't lock
INL void strain(int n,const D*o,const D*mb,const D*ue,D*t){D h0=0,h1=0,h2=0,h3=0,h4=0,h5=0,h6=0,h7=0,h8=0;
  for(int i=0;i<n;i++){D a=o[3*i],b=o[3*i+1],c=o[3*i+2],x=ue[3*i],y=ue[3*i+1],w=ue[3*i+2];h0+=a*x;h1+=b*x;h2+=c*x;h3+=a*y;h4+=b*y;h5+=c*y;h6+=a*w;h7+=b*w;h8+=c*w;}
  if(mb){D q=0;for(int i=0;i<3*n;i++)q+=mb[i]*ue[i];q=(q-h0-h4-h8)/3;h0+=q;h4+=q;h8+=q;}
  t[0]=h0;t[1]=h4;t[2]=h8;t[3]=.5*(h1+h3);t[4]=.5*(h5+h7);t[5]=.5*(h2+h6);}
INL void back(int n,const D*o,const D*mb,const D*s,D W,D*fe){D m=mb?(s[0]+s[1]+s[2])/3:0,xx=W*(s[0]-m),yy=W*(s[1]-m),zz=W*(s[2]-m),xy_=W*s[3],yz=W*s[4],xz=W*s[5];
  for(int i=0;i<n;i++){D a=o[3*i],b=o[3*i+1],c=o[3*i+2];fe[3*i]+=xx*a+xy_*b+xz*c;fe[3*i+1]+=xy_*a+yy*b+yz*c;fe[3*i+2]+=xz*a+yz*b+zz*c;}
  if(mb){m*=W;for(int i=0;i<3*n;i++)fe[i]+=m*mb[i];}}
#define GATHER(v) D ue[60],fe[60];for(int i=0;i<3*n;i++)fe[i]=0;const int*c_=conn+n*e;const D*mb=bb?dB+3ul*n*e:0;for(int i=0;i<n;i++){const D*q_=v+3ul*c_[i];ue[3*i]=q_[0];ue[3*i+1]=q_[1];ue[3*i+2]=q_[2];}
#define SCATTER(o) for(int i=0;i<n;i++){D*q_=o+3ul*c_[i];q_[0]+=fe[3*i];q_[1]+=fe[3*i+1];q_[2]+=fe[3*i+2];}
#define BYTYPE(f,...) switch(TY){case 0:f(4,1,0,##__VA_ARGS__);break;case 1:f(10,4,0,##__VA_ARGS__);break;case 2:f(8,8,1,##__VA_ARGS__);break;default:f(20,8,0,##__VA_ARGS__);}
INL void stress(int n,int ng,int bb,int plastic){
  for(int e=0;e<ne;e++){GATHER(u)int m=mat[e];D K=mp[2*m],G=mp[2*m+1];int hard_=plastic&&cs[m+1]>cs[m];
    for(int g=0;g<ng;g++){ul k=(ul)e*ng+g;const D*o=dN+k*3*n;D t[6];strain(n,o,mb,ue,t);const D*pe=ep+6*k;D tr=t[0]+t[1]+t[2],mm=tr/3,s[6];for(int i=0;i<6;i++)s[i]=2*G*(t[i]-pe[i]-(i<3?mm:0));
      D J=SQ(s[0]*s[0]+s[1]*s[1]+s[2]*s[2]+2*(s[3]*s[3]+s[4]*s[4]+s[5]*s[5])),qt=1.224744871391589*J,a=al[k],sy=1e300,h=0,dg=0;D*T=tg+8*k;T[0]=1;T[1]=0;pl[k]=0;if(hard_)hard(m,a,&sy,&h);
      if(qt>sy*(1+1e-10)){for(int it=0;it<50;it++){hard(m,a+dg,&sy,&h);D f=qt-3*G*dg-sy,dd=f/(3*G+h);dg+=dd;if(dg<0)dg=0;if(AB(dd)<1e-14)break;}
        hard(m,a+dg,&sy,&h);D be=1-3*G*dg/qt,ga=3*G/(3*G+h)-(1-be);for(int i=0;i<6;i++)T[2+i]=s[i]/J;T[0]=be;T[1]=ga;pl[k]=1;for(int i=0;i<6;i++)s[i]*=be;}
      aln[k]=a+dg;for(int i=0;i<6;i++)epn[6*k+i]=pe[i]+(dg>0?1.224744871391589*dg*T[2+i]:0);
      for(int i=0;i<3;i++)s[i]+=K*tr;for(int i=0;i<6;i++)sg[6*k+i]=s[i];back(n,o,mb,s,wg[k],fe);}
    SCATTER(Fi)}}
X(residual) D residual(D lam,int plastic){zero(Fi,8ul*N);BYTYPE(stress,plastic)
  D a=0,b=0;for(int i=0;i<N;i++){D f=lam*F[i];if(fix[i])r[i]=0;else{r[i]=f-Fi[i];a+=r[i]*r[i];b+=f*f;}}return SQ(a/b);}
static inline void tang(ul k,D K,D G,const D*t,D*s){const D*T=tg+8*k;D tr=t[0]+t[1]+t[2],m=tr/3,g=2*G*T[0];for(int i=0;i<3;i++)s[i]=g*(t[i]-m)+K*tr;for(int i=3;i<6;i++)s[i]=g*t[i];
  if(pl[k]){const D*n=T+2;D c=2*G*T[1]*(n[0]*t[0]+n[1]*t[1]+n[2]*t[2]+2*(n[3]*t[3]+n[4]*t[4]+n[5]*t[5]));for(int i=0;i<6;i++)s[i]-=c*n[i];}}
INL void mul(int n,int ng,int bb,const D*v,D*o_){
  for(int e=0;e<ne;e++){GATHER(v)D K=mp[2*mat[e]],G=mp[2*mat[e]+1];for(int g=0;g<ng;g++){ul k=(ul)e*ng+g;const D*o=dN+k*3*n;D t[6],s[6];strain(n,o,mb,ue,t);tang(k,K,G,t,s);back(n,o,mb,s,wg[k],fe);}SCATTER(o_)}}
static void matvec(const D*v,D*o_){zero(o_,8ul*N);BYTYPE(mul,v,o_)for(int i=0;i<N;i++)if(fix[i])o_[i]=0;}
static void unit(D a,D b,D c,int k,D*t){for(int i=0;i<6;i++)t[i]=0;if(k==0){t[0]=a;t[3]=b/2;t[5]=c/2;}else if(k==1){t[1]=b;t[3]=a/2;t[4]=c/2;}else{t[2]=c;t[4]=b/2;t[5]=a/2;}}
static inline D dot6(const D*t,const D*s){return t[0]*s[0]+t[1]*s[1]+t[2]*s[2]+2*(t[3]*s[3]+t[4]*s[4]+t[5]*s[5]);}
// ---- multigrid ----
typedef struct{int n,b,*ia,*ja;D*a,*di;int nc,*pi,*pj;D*pv;D*B,*x,*f,*t;}Lv; // A: n x n blocks of b x b; P: blocks of b x 6
static Lv lv[12];static int nl,cn;static D*ch;
static int chol(D*a,int n){for(int i=0;i<n;i++)for(int j=0;j<=i;j++){D s=a[i*n+j];for(int k=0;k<j;k++)s-=a[i*n+k]*a[j*n+k];if(j<i)a[i*n+j]=s/a[j*n+j];else{if(!(s>1e-300))return 1;a[i*n+i]=SQ(s);}}return 0;}
static int inv(const D*a,D*o,int b){D c[36];for(int i=0;i<b*b;i++)c[i]=a[i];if(chol(c,b)){for(int i=0;i<b*b;i++)o[i]=0;for(int i=0;i<b;i++)o[i*b+i]=a[i*b+i]>0?1/a[i*b+i]:1;return 1;}
  for(int k=0;k<b;k++){D x[6]={0};x[k]=1;for(int i=0;i<b;i++){for(int j=0;j<i;j++)x[i]-=c[i*b+j]*x[j];x[i]/=c[i*b+i];}for(int i=b-1;i>=0;i--){for(int j=i+1;j<b;j++)x[i]-=c[j*b+i]*x[j];x[i]/=c[i*b+i];}for(int i=0;i<b;i++)o[i*b+k]=x[i];}return 0;}
static void sortrow(int*a,int n){for(int i=1;i<n;i++){int v=a[i],j=i-1;while(j>=0&&a[j]>v){a[j+1]=a[j];j--;}a[j+1]=v;}}
static int find(const int*a,int n,int v){int l=0,h=n-1;while(l<=h){int m=(l+h)/2;if(a[m]==v)return m;if(a[m]<v)l=m+1;else h=m-1;}return -1;}
static void spmv(const Lv*L,const D*x,D*y){int b=L->b;for(int i=0;i<L->n;i++){D s[6]={0};for(int k=L->ia[i];k<L->ia[i+1];k++){const D*m=L->a+(ul)k*b*b,*v=x+L->ja[k]*b;for(int r_=0;r_<b;r_++)for(int c=0;c<b;c++)s[r_]+=m[r_*b+c]*v[c];}for(int c=0;c<b;c++)y[i*b+c]=s[c];}}
static int coarsen(int l){Lv*A=lv+l,*C=lv+l+1;int n=A->n,b=A->b,bb=b*b;int*ag=ivec(n);D*dn=vec(n);if(oom)return 1;
  #define NRM(m) ({D s_=0;for(int q_=0;q_<bb;q_++)s_+=(m)[q_]*(m)[q_];s_;})
  for(int i=0;i<n;i++){ag[i]=-1;int k=A->ia[i]+find(A->ja+A->ia[i],A->ia[i+1]-A->ia[i],i);dn[i]=SQ(NRM(A->a+(ul)k*bb));}
  D th=l?.0064:.0064; // strength: |Aij| > .08 sqrt(|Aii||Ajj|)
  #define STR(k,i) (A->ja[k]!=i&&NRM(A->a+(ul)(k)*bb)>th*dn[i]*dn[A->ja[k]])
  int na=0;u8*iso=alloc(n);if(!iso)return 1;zero(iso,n);
  for(int i=0;i<n;i++){int any=0;for(int k=A->ia[i];k<A->ia[i+1]&&!any;k++)any=STR(k,i);if(!any)iso[i]=1;}
  for(int i=0;i<n;i++)if(ag[i]<0&&!iso[i]){int ok=1;for(int k=A->ia[i];k<A->ia[i+1]&&ok;k++)if(STR(k,i)&&ag[A->ja[k]]>=0)ok=0;if(!ok)continue;for(int k=A->ia[i];k<A->ia[i+1];k++)if(STR(k,i))ag[A->ja[k]]=na;ag[i]=na++;}
  int nf=na;int*a2=ivec(n);if(oom)return 1;for(int i=0;i<n;i++)a2[i]=ag[i];
  for(int i=0;i<n;i++)if(ag[i]<0&&!iso[i]){D w=0;int t=-1;for(int k=A->ia[i];k<A->ia[i+1];k++)if(STR(k,i)&&a2[A->ja[k]]>=0){D v=NRM(A->a+(ul)k*bb)/(dn[A->ja[k]]*dn[A->ja[k]]);if(v>w){w=v;t=a2[A->ja[k]];}}if(t>=0)ag[i]=t;}
  for(int i=0;i<n;i++)if(ag[i]<0&&!iso[i]){ag[i]=na;int c=1;for(int k=A->ia[i];k<A->ia[i+1];k++)if(STR(k,i)&&ag[A->ja[k]]<0){ag[A->ja[k]]=na;c++;}na++;}
  (void)nf;if(!na||na>n*.7)return 2;
  // tentative prolongator: orthonormal rigid-body modes on each aggregate
  D*T=vec((ul)n*b*6),*Bc=vec((ul)na*36);int*cnt=ivec(na+1),*mem=ivec(n);if(oom)return 1;for(int i=0;i<n;i++)if(ag[i]>=0)cnt[ag[i]+1]++;for(int i=0;i<na;i++)cnt[i+1]+=cnt[i];{int*q=ivec(na);if(oom)return 1;for(int i=0;i<n;i++)if(ag[i]>=0)mem[cnt[ag[i]]+q[ag[i]]++]=i;}
  for(int g=0;g<na;g++){for(int i=cnt[g];i<cnt[g+1];i++)for(int c=0;c<b*6;c++)T[(ul)mem[i]*b*6+c]=A->B[(ul)mem[i]*b*6+c];D*R=Bc+36*g;
    for(int c=0;c<6;c++){D n0=0;for(int i=cnt[g];i<cnt[g+1];i++)for(int r_=0;r_<b;r_++){D v=T[((ul)mem[i]*b+r_)*6+c];n0+=v*v;}
      for(int ps=0;ps<2;ps++)for(int k=0;k<c;k++){D s=0;for(int i=cnt[g];i<cnt[g+1];i++)for(int r_=0;r_<b;r_++){D*v=T+((ul)mem[i]*b+r_)*6;s+=v[c]*v[k];}R[6*k+c]+=s;for(int i=cnt[g];i<cnt[g+1];i++)for(int r_=0;r_<b;r_++){D*v=T+((ul)mem[i]*b+r_)*6;v[c]-=s*v[k];}}
      D n1=0;for(int i=cnt[g];i<cnt[g+1];i++)for(int r_=0;r_<b;r_++){D v=T[((ul)mem[i]*b+r_)*6+c];n1+=v*v;}
      D q=n1>1e-12*n0&&n1>0?1/SQ(n1):0;R[6*c+c]=q?SQ(n1):0;for(int i=cnt[g];i<cnt[g+1];i++)for(int r_=0;r_<b;r_++)T[((ul)mem[i]*b+r_)*6+c]*=q;}}
  // largest eigenvalue of D^-1 A by power iteration
  D lam=1;{D*x=vec((ul)n*b),*y=vec((ul)n*b);if(oom)return 1;unsigned s=7;for(ul i=0;i<(ul)n*b;i++){s=s*1103515245u+12345u;x[i]=(D)(s>>16&1023)/512-1;}
    for(int it=0;it<12;it++){spmv(A,x,y);D m=0;for(int i=0;i<n;i++){D v[6];for(int r_=0;r_<b;r_++){v[r_]=0;for(int c=0;c<b;c++)v[r_]+=A->di[(ul)i*bb+r_*b+c]*y[i*b+c];}for(int c=0;c<b;c++)x[i*b+c]=v[c],m+=v[c]*v[c];}m=SQ(m);lam=m;for(ul i=0;i<(ul)n*b;i++)x[i]/=m;}}
  D om=4./3/(lam*1.05);
  // P = (I - om D^-1 A) T
  int*pi=ivec(n+1),*mk=ivec(na);if(oom)return 1;for(int i=0;i<na;i++)mk[i]=-1;
  for(int i=0;i<n;i++){int c=0;for(int k=A->ia[i];k<A->ia[i+1];k++){int g=ag[A->ja[k]];if(g>=0&&mk[g]!=i){mk[g]=i;c++;}}pi[i+1]=pi[i]+c;}
  int*pj=ivec(pi[n]);D*pv=vec((ul)pi[n]*b*6);if(oom)return 1;for(int i=0;i<na;i++)mk[i]=-1;
  for(int i=0;i<n;i++){int c=pi[i];for(int k=A->ia[i];k<A->ia[i+1];k++){int g=ag[A->ja[k]];if(g>=0&&(mk[g]<pi[i])){mk[g]=c;pj[c++]=g;}}
    sortrow(pj+pi[i],c-pi[i]);for(int k=pi[i];k<c;k++)mk[pj[k]]=k;
    for(int k=A->ia[i];k<A->ia[i+1];k++){int j=A->ja[k],g=ag[j];if(g<0)continue;D*o=pv+(ul)mk[g]*b*6;const D*m=A->a+(ul)k*bb,*t=T+(ul)j*b*6;D w[36]={0};for(int r_=0;r_<b;r_++)for(int s=0;s<b;s++){D v=m[r_*b+s];if(v!=0)for(int q=0;q<6;q++)w[r_*6+q]+=v*t[s*6+q];}
      const D*di=A->di+(ul)i*bb;for(int r_=0;r_<b;r_++)for(int s=0;s<b;s++){D v=om*di[r_*b+s];for(int q=0;q<6;q++)o[r_*6+q]-=v*w[s*6+q];}}
    if(ag[i]>=0){D*o=pv+(ul)mk[ag[i]]*b*6;const D*t=T+(ul)i*b*6;for(int q=0;q<b*6;q++)o[q]+=t[q];}}
  A->nc=na;A->pi=pi;A->pj=pj;A->pv=pv;
  // Galerkin product, row by row: first AP, then P^T (AP)
  int*qi=ivec(n+1);for(int i=0;i<na;i++)mk[i]=-1;if(oom)return 1;
  for(int i=0;i<n;i++){int c=0;for(int k=A->ia[i];k<A->ia[i+1];k++){int j=A->ja[k];for(int t=pi[j];t<pi[j+1];t++)if(mk[pj[t]]!=i){mk[pj[t]]=i;c++;}}qi[i+1]=qi[i]+c;}
  int*qj=ivec(qi[n]);D*qv=vec((ul)qi[n]*b*6);if(oom)return 1;for(int i=0;i<na;i++)mk[i]=-1;
  for(int i=0;i<n;i++){int c=qi[i];for(int k=A->ia[i];k<A->ia[i+1];k++){int j=A->ja[k];const D*m=A->a+(ul)k*bb;for(int t=pi[j];t<pi[j+1];t++){int g=pj[t];if(mk[g]<qi[i]){mk[g]=c;qj[c++]=g;}D*o=qv+(ul)mk[g]*b*6;const D*v=pv+(ul)t*b*6;for(int r_=0;r_<b;r_++)for(int s=0;s<b;s++){D w=m[r_*b+s];if(w!=0)for(int q=0;q<6;q++)o[r_*6+q]+=w*v[s*6+q];}}}}
  int*ti=ivec(na+1);if(oom)return 1;for(int k=0;k<pi[n];k++)ti[pj[k]+1]++;for(int i=0;i<na;i++)ti[i+1]+=ti[i];int*tr=ivec(pi[n]),*tk=ivec(pi[n]),*q0=ivec(na);if(oom)return 1;
  for(int i=0;i<n;i++)for(int k=pi[i];k<pi[i+1];k++){int g=pj[k],w=ti[g]+q0[g]++;tr[w]=i;tk[w]=k;}
  int*ia=ivec(na+1);if(oom)return 1;for(int i=0;i<na;i++)mk[i]=-1;
  for(int g=0;g<na;g++){int c=0;for(int w=ti[g];w<ti[g+1];w++)for(int k=qi[tr[w]];k<qi[tr[w]+1];k++)if(mk[qj[k]]!=g){mk[qj[k]]=g;c++;}ia[g+1]=ia[g]+c;}
  int*ja=ivec(ia[na]);D*a=vec((ul)ia[na]*36);if(oom)return 1;for(int i=0;i<na;i++)mk[i]=-1;
  for(int g=0;g<na;g++){int c=ia[g];for(int w=ti[g];w<ti[g+1];w++)for(int k=qi[tr[w]];k<qi[tr[w]+1];k++)if(mk[qj[k]]<ia[g]){mk[qj[k]]=c;ja[c++]=qj[k];}
    sortrow(ja+ia[g],c-ia[g]);for(int k=ia[g];k<c;k++)mk[ja[k]]=k;
    for(int w=ti[g];w<ti[g+1];w++){int i=tr[w];const D*v=pv+(ul)tk[w]*b*6;for(int k=qi[i];k<qi[i+1];k++){D*o=a+(ul)mk[qj[k]]*36;const D*m=qv+(ul)k*b*6;for(int s=0;s<b;s++)for(int r_=0;r_<6;r_++){D y=v[s*6+r_];if(y!=0)for(int q=0;q<6;q++)o[r_*6+q]+=y*m[s*6+q];}}}}
  C->n=na;C->b=6;C->ia=ia;C->ja=ja;C->a=a;C->B=Bc;return 0;}
static int finish(Lv*L){int b=L->b,bb=b*b,n=L->n;L->di=vec((ul)n*bb);L->x=vec((ul)n*b);L->f=vec((ul)n*b);L->t=vec((ul)n*b);if(oom)return 1;
  for(int i=0;i<n;i++){int k=L->ia[i]+find(L->ja+L->ia[i],L->ia[i+1]-L->ia[i],i);D*m=L->a+(ul)k*bb,mx=0;for(int c=0;c<b;c++)if(m[c*b+c]>mx)mx=m[c*b+c];for(int c=0;c<b;c++)if(m[c*b+c]<=1e-13*mx||mx==0)m[c*b+c]=mx>0?mx:1;inv(m,L->di+(ul)i*bb,b);}return 0;}
#define CORNER(i) (pw[4*(i)]==1)
// corner stiffness, node blocks and multigrid hierarchy for the current tangent
X(precond) int precond(void){if(!mark)mark=top;top=mark;zero(M,24ul*N);Lv*A=lv;
  int*ct=ivec(nc+1);if(oom)return 1;for(int e=0;e<4*ne;e++)ct[cor[e]+1]++;for(int i=0;i<nc;i++)ct[i+1]+=ct[i];int*el=ivec(ct[nc]),*q=ivec(nc),*mk=ivec(nc);if(oom)return 1;
  for(int e=0;e<4*ne;e++)el[ct[cor[e]]+q[cor[e]]++]=e/4;
  for(int i=0;i<nc;i++)mk[i]=-1;int*ia=ivec(nc+1);if(oom)return 1;for(int i=0;i<nc;i++){int c=0;for(int k=ct[i];k<ct[i+1];k++)for(int j=0;j<4;j++){int v=cor[4*el[k]+j];if(mk[v]!=i){mk[v]=i;c++;}}ia[i+1]=ia[i]+c;}
  int*ja=ivec(ia[nc]);D*a=vec((ul)ia[nc]*9);if(oom)return 1;for(int i=0;i<nc;i++)mk[i]=-1;for(int i=0;i<nc;i++){int c=ia[i];for(int k=ct[i];k<ct[i+1];k++)for(int j=0;j<4;j++){int v=cor[4*el[k]+j];if(mk[v]!=i){mk[v]=i;ja[c++]=v;}}sortrow(ja+ia[i],c-ia[i]);}
  u8*cf=alloc(3ul*nc);D*B=vec(18ul*nc);if(oom)return 1;D cm[3]={0};for(int i=0;i<nn;i++)if(CORNER(i)){int c=par[4*i];for(int k=0;k<3;k++){cf[3*c+k]=fix[3*i+k];cm[k]+=xy[3*i+k]/nc;}}
  D sc=0;for(int i=0;i<nn;i++)for(int k=0;k<3;k++){D v=AB(xy[3*i+k]-cm[k]);if(v>sc)sc=v;}
  for(int i=0;i<nn;i++)if(CORNER(i)){D*o=B+18ul*par[4*i],x=(xy[3*i]-cm[0])/sc,y=(xy[3*i+1]-cm[1])/sc,w=(xy[3*i+2]-cm[2])/sc;D m[18]={1,0,0,0,w,-y, 0,1,0,-w,0,x, 0,0,1,y,-x,0};for(int k=0;k<18;k++)o[k]=cf[3*par[4*i]+k/6]?0:m[k];}
  for(int e=0;e<ne;e++){int m=mat[e];D K=mp[2*m],G=mp[2*m+1],Ke[12][12]={{0}},sh[20][4];const int*c=conn+NN*e,*cc=cor+4*e;const D*mb=dB?dB+3ul*NN*e:0;
    for(int i=0;i<NN;i++)for(int j=0;j<4;j++){sh[i][j]=0;for(int k=0;k<4;k++)if(par[4*c[i]+k]==cc[j])sh[i][j]+=pw[4*c[i]+k];}
    for(int g=0;g<NG;g++){ul k=(ul)e*NG+g;const D*o=dN+k*3*NN;D W=wg[k],cg[4][3]={{0}};
      for(int i=0;i<NN;i++)for(int j=0;j<4;j++)if(sh[i][j]!=0)for(int x=0;x<3;x++)cg[j][x]+=sh[i][j]*o[3*i+x];
      for(int i=0;i<NN;i++){D t[3][6],s[3][6];for(int x=0;x<3;x++){unit(o[3*i],o[3*i+1],o[3*i+2],x,t[x]);if(mb){D v=(mb[3*i+x]-o[3*i+x])/3;t[x][0]+=v;t[x][1]+=v;t[x][2]+=v;}tang(k,K,G,t[x],s[x]);}D*b=M+9ul*c[i];for(int x=0;x<3;x++)for(int y=0;y<3;y++)b[3*x+y]+=W*dot6(t[x],s[y]);}
      D t[12][6],s[12][6];for(int i=0;i<4;i++)for(int x=0;x<3;x++){unit(cg[i][0],cg[i][1],cg[i][2],x,t[3*i+x]);tang(k,K,G,t[3*i+x],s[3*i+x]);}
      for(int i=0;i<12;i++)for(int j=0;j<12;j++)Ke[i][j]+=W*dot6(t[i],s[j]);}
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){D*b=a+9ul*(ia[cc[i]]+find(ja+ia[cc[i]],ia[cc[i]+1]-ia[cc[i]],cc[j]));for(int x=0;x<3;x++)for(int y=0;y<3;y++)if(!cf[3*cc[i]+x]&&!cf[3*cc[j]+y])b[3*x+y]+=Ke[3*i+x][3*j+y];}}
  for(int i=0;i<nc;i++){int k=ia[i]+find(ja+ia[i],ia[i+1]-ia[i],i);D*b=a+9ul*k;D mx=0;for(int x=0;x<3;x++)if(b[4*x]>mx)mx=b[4*x];for(int x=0;x<3;x++)if(cf[3*i+x])b[4*x]=mx>0?mx:1;}
  for(int i=0;i<nn;i++){D*m=M+9ul*i,o[9];for(int k=0;k<3;k++)if(fix[3*i+k]){for(int j=0;j<3;j++)m[3*k+j]=m[3*j+k]=0;m[4*k]=1;}inv(m,o,3);for(int k=0;k<9;k++)m[k]=o[k];}
  A->n=nc;A->b=3;A->ia=ia;A->ja=ja;A->a=a;A->B=B;nl=1;if(finish(A))return 1;
  while(nl<11&&lv[nl-1].n*lv[nl-1].b>450){int e=coarsen(nl-1);if(oom)return 1;if(e)break;nl++;if(finish(lv+nl-1))return 1;}
  Lv*L=lv+nl-1;cn=L->n*L->b;if(cn>4000)return 3;ch=vec((ul)cn*cn);if(oom)return 1;int b=L->b;for(int i=0;i<L->n;i++)for(int k=L->ia[i];k<L->ia[i+1];k++)for(int x=0;x<b;x++)for(int y=0;y<b;y++)ch[(ul)(i*b+x)*cn+L->ja[k]*b+y]=L->a[(ul)k*b*b+x*b+y];
  D mx=0;for(int i=0;i<cn;i++)if(ch[(ul)i*cn+i]>mx)mx=ch[(ul)i*cn+i];for(int i=0;i<cn;i++)ch[(ul)i*cn+i]+=1e-12*mx;return chol(ch,cn)?2:0;}
static void sweep(const Lv*L,int fw){int b=L->b,bb=b*b,n=L->n;D*x=L->x;const D*f=L->f;for(int q=0;q<n;q++){int i=fw?q:n-1-q;D s[6];for(int c=0;c<b;c++)s[c]=f[i*b+c];
    for(int k=L->ia[i];k<L->ia[i+1];k++){const D*m=L->a+(ul)k*bb,*v=x+L->ja[k]*b;for(int r_=0;r_<b;r_++)for(int c=0;c<b;c++)s[r_]-=m[r_*b+c]*v[c];}
    const D*di=L->di+(ul)i*bb;for(int r_=0;r_<b;r_++)for(int c=0;c<b;c++)x[i*b+r_]+=di[r_*b+c]*s[c];}}
static void cyc(int l){Lv*L=lv+l;int b=L->b;if(l==nl-1){D*x=L->x;for(int i=0;i<cn;i++){D s=L->f[i];const D*m=ch+(ul)i*cn;for(int j=0;j<i;j++)s-=m[j]*x[j];x[i]=s/m[i];}for(int i=cn-1;i>=0;i--){const D*m=ch+(ul)i*cn;D s=x[i]/=m[i];for(int j=0;j<i;j++)x[j]-=m[j]*s;}return;}
  zero(L->x,8ul*L->n*b);sweep(L,1);spmv(L,L->x,L->t);Lv*C=L+1;zero(C->f,48ul*C->n);
  for(int i=0;i<L->n;i++){D v[6];for(int c=0;c<b;c++)v[c]=L->f[i*b+c]-L->t[i*b+c];for(int k=L->pi[i];k<L->pi[i+1];k++){D*o=C->f+6ul*L->pj[k];const D*m=L->pv+(ul)k*b*6;for(int c=0;c<b;c++)for(int q=0;q<6;q++)o[q]+=m[c*6+q]*v[c];}}
  cyc(l+1);for(int i=0;i<L->n;i++)for(int k=L->pi[i];k<L->pi[i+1];k++){const D*v=C->x+6ul*L->pj[k],*m=L->pv+(ul)k*b*6;for(int c=0;c<b;c++)for(int q=0;q<6;q++)L->x[i*b+c]+=m[c*6+q]*v[q];}
  sweep(L,0);}
static void apply(const D*a,D*o){Lv*L=lv;zero(L->f,24ul*nc);for(int i=0;i<nn;i++)for(int k=0;k<4;k++){D w=pw[4*i+k];if(w==0)continue;D*c=L->f+3ul*par[4*i+k];for(int x=0;x<3;x++)c[x]+=w*a[3*i+x];}
  for(int i=0;i<nn;i++)if(CORNER(i))for(int x=0;x<3;x++)if(fix[3*i+x])L->f[3*par[4*i]+x]=0;
  cyc(0);for(int i=0;i<nn;i++){const D*m=M+9ul*i,*v=a+3ul*i;D*t=o+3ul*i;for(int x=0;x<3;x++)t[x]=m[3*x]*v[0]+m[3*x+1]*v[1]+m[3*x+2]*v[2];for(int k=0;k<4;k++){D w=pw[4*i+k];if(w==0)continue;const D*c=L->x+3ul*par[4*i+k];for(int x=0;x<3;x++)t[x]+=w*c[x];}}
  for(int i=0;i<N;i++)if(fix[i])o[i]=0;}
static D dot(const D*a,const D*b){D s=0;for(int i=0;i<N;i++)s+=a[i]*b[i];return s;}
X(levels) int levels(int l){return l<nl?lv[l].n:0;}
X(start) void start(void){zero(d,8ul*N);apply(r,z);for(int i=0;i<N;i++)p[i]=z[i];rz=dot(r,z);r0=rz;}
X(steps) D steps(int n){while(n--){if(!(rz>0))return 0;matvec(p,Ap);D a=rz/dot(p,Ap);for(int i=0;i<N;i++){d[i]+=a*p[i];r[i]-=a*Ap[i];}apply(r,z);D t=dot(r,z),b=t/rz;rz=t;for(int i=0;i<N;i++)p[i]=z[i]+b*p[i];}return SQ(rz/r0);}
X(update) void update(D a){for(int i=0;i<N;i++)u[i]+=a*d[i];}
X(commit) void commit(void){for(int i=0;i<N;i++){up[i]=uc[i];uc[i]=u[i];}ul g=(ul)ne*NG;for(ul i=0;i<6*g;i++)ep[i]=epn[i];for(ul i=0;i<g;i++)al[i]=aln[i];}
X(predict) void predict(D s){for(int i=0;i<N;i++)u[i]=uc[i]+s*(uc[i]-up[i]);}
X(scale) void scale(D s){for(int i=0;i<N;i++)u[i]*=s;}
X(disp) D*disp(void){return u;}
X(force) D*force(void){return Fi;}
X(mem) ul mem(void){return peak;}
// Nodal averages of stress (6) and plastic strain, then the largest and smallest element values of von Mises stress at the node.
// The four bricks of one tetrahedron share a fit over their 32 points, which is steadier at the nodes than stretching each brick's own 8.
static D*ns=0,*nct,(*R4)[32];
X(prep) int prep(void){ns=vec(9ul*nn);nct=vec(nn);if(TY<2||oom)return oom;
  R4=(D(*)[32])vec(4ul*NN*32);if(oom)return 1;int nb=TY==2?4:10;const D h=.5773502691896258;D l[4][20][4],A[32][10],At[100]={0};
  #define BASIS(q,o) {int m_=0;if(nb==4)for(int a_=0;a_<4;a_++)(o)[a_]=(q)[a_];else for(int a_=0;a_<4;a_++)for(int b_=a_;b_<4;b_++)(o)[m_++]=(q)[a_]*(q)[b_];}
  for(int e=0;e<4;e++)for(int i=0;i<NN;i++)for(int j=0;j<4;j++){int c=conn[NN*e+i];l[e][i][j]=0;for(int k=0;k<4;k++)if(par[4*c+k]==cor[4*e+j])l[e][i][j]+=pw[4*c+k];}
  for(int e=0;e<4;e++)for(int g=0;g<8;g++){D q[4]={0};for(int i=0;i<8;i++){D n=(1+HX[i][0]*(g&1?h:-h))*(1+HX[i][1]*(g&2?h:-h))*(1+HX[i][2]*(g&4?h:-h))/8;for(int j=0;j<4;j++)q[j]+=n*l[e][i][j];}BASIS(q,A[8*e+g])}
  for(int a=0;a<nb;a++)for(int b=0;b<nb;b++)for(int g=0;g<32;g++)At[a*nb+b]+=A[g][a]*A[g][b];if(chol(At,nb))return 1;
  for(int e=0;e<4;e++)for(int i=0;i<NN;i++){D v[10],x[10];BASIS(l[e][i],v)for(int a=0;a<nb;a++){x[a]=v[a];for(int b=0;b<a;b++)x[a]-=At[a*nb+b]*x[b];x[a]/=At[a*nb+a];}for(int a=nb-1;a>=0;a--){for(int b=a+1;b<nb;b++)x[a]-=At[b*nb+a]*x[b];x[a]/=At[a*nb+a];}
    for(int g=0;g<32;g++){D t=0;for(int a=0;a<nb;a++)t+=x[a]*A[g][a];R4[NN*e+i][g]=t;}}
  return 0;}
X(nodal) D*nodal(void){if(!ns)return 0;zero(ns,72ul*nn);zero(nct,8ul*nn);for(int i=0;i<nn;i++)ns[9*i+8]=1e300;
  for(int e=0;e<ne;e++){ul g0=TY<2?(ul)e*NG:(ul)(e&~3)*NG;int ng=TY<2?NG:32;for(int i=0;i<NN;i++){const D*w=TY<2?ex[i]:R4[NN*(e&3)+i];D s[7]={0};for(int g=0;g<ng;g++){ul k=g0+g;for(int j=0;j<6;j++)s[j]+=w[g]*sg[6*k+j];s[6]+=w[g]*aln[k];}
    D*o=ns+9ul*conn[NN*e+i],v=SQ(.5*((s[0]-s[1])*(s[0]-s[1])+(s[1]-s[2])*(s[1]-s[2])+(s[2]-s[0])*(s[2]-s[0]))+3*(s[3]*s[3]+s[4]*s[4]+s[5]*s[5]));nct[conn[NN*e+i]]+=1;for(int j=0;j<7;j++)o[j]+=s[j];if(v>o[7])o[7]=v;if(v<o[8])o[8]=v;}}
  for(int i=0;i<nn;i++)if(nct[i]>0)for(int j=0;j<7;j++)ns[9ul*i+j]/=nct[i];return ns;}
X(volume) D volume(int m){D v=0;for(int e=0;e<ne;e++)if(m<0||mat[e]==m)for(int g=0;g<NG;g++)v+=wg[(ul)e*NG+g];return v;}
