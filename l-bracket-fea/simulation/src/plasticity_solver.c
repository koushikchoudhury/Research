// Small-strain J2 plasticity with isotropic hardening on an extruded mesh. Newton iterations, matrix-free
// conjugate gradients, preconditioned by 3x3 node blocks plus a banded Cholesky solve on the plan-view corner nodes.
typedef unsigned char u8; typedef double D;
#define X(n) __attribute__((export_name(#n)))
extern u8 __heap_base; static unsigned long top=0;
static void zero(void*p,unsigned long n){__builtin_memset(p,0,n);}
void*memset(void*p,int c,unsigned long n){u8*q=p;while(n--)*q++=c;return p;}
void*memcpy(void*a,const void*b,unsigned long n){u8*x=a;const u8*y=b;while(n--)*x++=*y++;return a;}
X(alloc) void*alloc(unsigned long n){if(!top)top=((unsigned long)&__heap_base+63)&~63ul;n=(n+63)&~63ul;if(top+n<top)return 0;unsigned long e=top+n,h=__builtin_wasm_memory_size(0)*65536ul;
  if(h&&e>h){if(__builtin_wasm_memory_grow(0,(e-h+65535)/65536)==(unsigned long)-1)return 0;}void*p=(void*)top;top=e;return p;}
static D*vec(unsigned long n){D*p=alloc(n*8);if(p)zero(p,n*8);return p;}
static int kind,nn,ng,ne,L,np,npc,nlev,bw,nc,q,N,nC,pc,cb;
static int*conn,*cell,*ends;static D*xy,*zl;static u8*fix;static D*F;
static D K,G;static int ncv;static D*cv;
static D*dN,*dB,*wg;              // gradients, mean gradients (8-node brick), weights
static D*ep,*al,*epn,*aln,*sg,*tg; // committed and trial plastic strain, stress, tangent (beta, gamma, n)
static D*u,*uc,*up,*d,*r,*z,*p,*Ap,*Fi,*M,*cA,*cx,*zw;static D rz,r0;
static D gpN[8][20],ex[20][8];
static void shape(D x,D y,D w,D*n,D(*g)[3]){
  if(kind<2){D l[4]={1-x-y-w,x,y,w};static const D gl[4][3]={{-1,-1,-1},{1,0,0},{0,1,0},{0,0,1}};
    if(kind==0){for(int a=0;a<4;a++){n[a]=l[a];for(int k=0;k<3;k++)g[a][k]=gl[a][k];}return;}
    static const int e[6][2]={{0,1},{1,2},{0,2},{0,3},{1,3},{2,3}};
    for(int a=0;a<4;a++){n[a]=l[a]*(2*l[a]-1);for(int k=0;k<3;k++)g[a][k]=(4*l[a]-1)*gl[a][k];}
    for(int a=0;a<6;a++){int i=e[a][0],j=e[a][1];n[4+a]=4*l[i]*l[j];for(int k=0;k<3;k++)g[4+a][k]=4*(l[i]*gl[j][k]+l[j]*gl[i][k]);}return;}
  static const D s[20][3]={{-1,-1,-1},{1,-1,-1},{1,1,-1},{-1,1,-1},{-1,-1,1},{1,-1,1},{1,1,1},{-1,1,1},{0,-1,-1},{1,0,-1},{0,1,-1},{-1,0,-1},{0,-1,1},{1,0,1},{0,1,1},{-1,0,1},{-1,-1,0},{1,-1,0},{1,1,0},{-1,1,0}};
  D c[3]={x,y,w};
  for(int a=0;a<nn;a++){D f[3],h[3];int m=-1;for(int k=0;k<3;k++){if(s[a][k]==0){m=k;f[k]=1-c[k]*c[k];h[k]=-2*c[k];}else{f[k]=1+s[a][k]*c[k];h[k]=s[a][k];}}
    if(m>=0){n[a]=f[0]*f[1]*f[2]/4;g[a][0]=h[0]*f[1]*f[2]/4;g[a][1]=f[0]*h[1]*f[2]/4;g[a][2]=f[0]*f[1]*h[2]/4;}
    else if(nn==8){n[a]=f[0]*f[1]*f[2]/8;g[a][0]=h[0]*f[1]*f[2]/8;g[a][1]=f[0]*h[1]*f[2]/8;g[a][2]=f[0]*f[1]*h[2]/8;}
    else{D t=s[a][0]*x+s[a][1]*y+s[a][2]*w-2;n[a]=f[0]*f[1]*f[2]*t/8;
      g[a][0]=s[a][0]*f[1]*f[2]*(t+f[0])/8;g[a][1]=s[a][1]*f[0]*f[2]*(t+f[1])/8;g[a][2]=s[a][2]*f[0]*f[1]*(t+f[2])/8;}}}
X(setup) int setup(int kd,int ne_,int L_,int np_,int npc_,int bw_,int*co,int*ce,D*xy_,D*zl_,int*en,u8*fx,D*F_,D E,D nu,int nv,D*curve){
  kind=kd;nn=(int[]){4,10,8,20}[kd];ng=(int[]){1,4,8,8}[kd];ne=ne_;L=L_;np=np_;npc=npc_;bw=bw_;conn=co;cell=ce;xy=xy_;zl=zl_;ends=en;fix=fx;F=F_;ncv=nv;cv=curve;
  nc=kd<2?3:4;q=kd==1||kd==3?2:1;nlev=q*L+1;N=3*np*nlev;nC=kd<2?ne/3:ne;K=E/3/(1-2*nu);G=E/2/(1+nu);pc=3*npc;cb=3*bw+3;
  unsigned long gp=(unsigned long)ne*ng,gl=gp*L;
  dN=vec(gp*nn*3);wg=vec(gp);dB=kd==2?vec((unsigned long)ne*nn*3):0;ep=vec(gl*6);al=vec(gl);epn=vec(gl*6);aln=vec(gl);sg=vec(gl*6);tg=vec(gl*8);
  u=vec(N);uc=vec(N);up=vec(N);d=vec(N);r=vec(N);z=vec(N);p=vec(N);Ap=vec(N);Fi=vec(N);M=vec(3ul*N);cA=vec((unsigned long)pc*cb);cx=vec(pc);zw=vec(nlev);
  if(!dN||!wg||!tg||!sg||!aln||!cA||!zw||!M||!Fi)return 1;
  for(int l=0;l<nlev;l++)zw[l]=1-zl[l]/zl[nlev-1];
  static const D a=.5854101966249685,b=.1381966011250105,h=.5773502691896258;
  for(int e=0;e<ne;e++){D vol=0;for(int g=0;g<ng;g++){D x,y,w,wt;
      if(kd==0){x=y=w=.25;wt=1./6;}else if(kd==1){x=g==1?a:b;y=g==2?a:b;w=g==3?a:b;wt=1./24;}else{x=g&1?h:-h;y=g&2?h:-h;w=g&4?h:-h;wt=1;}
      D n[20],gr[20][3],J[3][3]={{0}};shape(x,y,w,n,gr);for(int i=0;i<nn;i++)gpN[g][i]=n[i];
      for(int i=0;i<nn;i++){int id=conn[e*nn+i],P=id/nlev;D c[3]={xy[2*P],xy[2*P+1],zl[id%nlev]};for(int j=0;j<3;j++)for(int k=0;k<3;k++)J[j][k]+=gr[i][j]*c[k];}
      D I[3][3];for(int i=0;i<3;i++)for(int j=0;j<3;j++){int i1=(i+1)%3,i2=(i+2)%3,j1=(j+1)%3,j2=(j+2)%3;I[j][i]=J[i1][j1]*J[i2][j2]-J[i1][j2]*J[i2][j1];}
      D det=J[0][0]*I[0][0]+J[0][1]*I[1][0]+J[0][2]*I[2][0];if(det==0||(kd>1&&det<0))return 2;
      D*o=dN+((unsigned long)e*ng+g)*nn*3;for(int i=0;i<nn;i++)for(int k=0;k<3;k++)o[3*i+k]=(I[k][0]*gr[i][0]+I[k][1]*gr[i][1]+I[k][2]*gr[i][2])/det;
      D W=wg[e*ng+g]=wt*(det<0?-det:det);vol+=W;if(dB)for(int i=0;i<3*nn;i++)dB[(unsigned long)e*nn*3+i]+=W*o[i];}
    if(dB)for(int i=0;i<3*nn;i++)dB[(unsigned long)e*nn*3+i]/=vol;}
  // extrapolation from integration points to nodes
  for(int i=0;i<nn;i++){if(kd==0)ex[i][0]=1;else if(kd==1){static const int ed[6][2]={{0,1},{1,2},{0,2},{0,3},{1,3},{2,3}};D l[4]={0};if(i<4)l[i]=1;else l[ed[i-4][0]]=l[ed[i-4][1]]=.5;for(int g=0;g<4;g++)ex[i][g]=(l[g]-b)/(a-b);}
    else{static const signed char s[20][3]={{-1,-1,-1},{1,-1,-1},{1,1,-1},{-1,1,-1},{-1,-1,1},{1,-1,1},{1,1,1},{-1,1,1},{0,-1,-1},{1,0,-1},{0,1,-1},{-1,0,-1},{0,-1,1},{1,0,1},{0,1,1},{-1,0,1},{-1,-1,0},{1,-1,0},{1,1,0},{-1,1,0}};
      for(int g=0;g<8;g++)ex[i][g]=(1+(g&1?1:-1)*s[i][0]/h)*(1+(g&2?1:-1)*s[i][1]/h)*(1+(g&4?1:-1)*s[i][2]/h)/8;}}
  return 0;}
static void hard(D a,D*s,D*h){int i=0;while(i<ncv-2&&a>cv[2*i+3])i++;D t=(cv[2*i+2]-cv[2*i])/(cv[2*i+3]-cv[2*i+1]);*h=t;*s=cv[2*i]+t*(a-cv[2*i+1]);}
#define GATHER(v) D ue[60];int nd[20];for(int i=0;i<nn;i++){int m=3*(conn[e*nn+i]+q*l);nd[i]=m;ue[3*i]=v[m];ue[3*i+1]=v[m+1];ue[3*i+2]=v[m+2];}
static inline void strain(const D*o,const D*mb,const D*ue,D*t){D h0=0,h1=0,h2=0,h3=0,h4=0,h5=0,h6=0,h7=0,h8=0;
  for(int i=0;i<nn;i++){D a=o[3*i],b=o[3*i+1],c=o[3*i+2],x=ue[3*i],y=ue[3*i+1],w=ue[3*i+2];h0+=a*x;h1+=b*x;h2+=c*x;h3+=a*y;h4+=b*y;h5+=c*y;h6+=a*w;h7+=b*w;h8+=c*w;}
  if(mb){D tr=0;for(int i=0;i<3*nn;i++)tr+=mb[i]*ue[i];tr=(tr-h0-h4-h8)/3;h0+=tr;h4+=tr;h8+=tr;}
  t[0]=h0;t[1]=h4;t[2]=h8;t[3]=.5*(h1+h3);t[4]=.5*(h5+h7);t[5]=.5*(h2+h6);}
static inline void back(const D*o,const D*mb,const D*s,D W,D*fe){D pm=0,a0=s[0],a1=s[1],a2=s[2];if(mb){pm=W*(a0+a1+a2)/3;a0-=pm/W;a1-=pm/W;a2-=pm/W;}
  D xx=W*a0,yy=W*a1,zz=W*a2,xy_=W*s[3],yz=W*s[4],xz=W*s[5];
  for(int i=0;i<nn;i++){D a=o[3*i],b=o[3*i+1],c=o[3*i+2];fe[3*i]+=xx*a+xy_*b+xz*c;fe[3*i+1]+=xy_*a+yy*b+yz*c;fe[3*i+2]+=xz*a+yz*b+zz*c;}
  if(mb)for(int i=0;i<3*nn;i++)fe[i]+=pm*mb[i];}
// stresses, tangent and out-of-balance force at the current displacement; returns the relative residual
X(residual) D residual(D lam){zero(Fi,8ul*N);
  for(int e=0;e<ne;e++)for(int l=0;l<L;l++){GATHER(u);D fe[60];for(int i=0;i<3*nn;i++)fe[i]=0;const D*mb=dB?dB+(unsigned long)e*nn*3:0;
    for(int g=0;g<ng;g++){unsigned long i0=(unsigned long)e*ng+g,k=((unsigned long)e*L+l)*ng+g;const D*o=dN+i0*nn*3;D t[6];strain(o,mb,ue,t);
      const D*pe=ep+6*k;D tr=t[0]+t[1]+t[2],m=tr/3,s[6];for(int i=0;i<6;i++)s[i]=2*G*(t[i]-pe[i]-(i<3?m:0));
      D J=__builtin_sqrt(s[0]*s[0]+s[1]*s[1]+s[2]*s[2]+2*(s[3]*s[3]+s[4]*s[4]+s[5]*s[5])),qt=1.224744871391589*J,a=al[k],sy,h;D*T=tg+8*k;hard(a,&sy,&h);
      T[0]=1;T[1]=0;D dg=0;
      if(qt>sy*(1+1e-10)){for(int it=0;it<50;it++){hard(a+dg,&sy,&h);D f=qt-3*G*dg-sy,dd=f/(3*G+h);dg+=dd;if(dg<0)dg=0;if((dd<0?-dd:dd)<1e-14)break;}
        hard(a+dg,&sy,&h);D be=1-3*G*dg/qt,ga=3*G/(3*G+h)-(1-be);for(int i=0;i<6;i++)T[2+i]=s[i]/J;T[0]=be;T[1]=ga;for(int i=0;i<6;i++)s[i]*=be;}
      aln[k]=a+dg;for(int i=0;i<6;i++)epn[6*k+i]=pe[i]+(dg>0?1.224744871391589*dg*T[2+i]:0);
      for(int i=0;i<3;i++)s[i]+=K*tr;for(int i=0;i<6;i++)sg[6*k+i]=s[i];back(o,mb,s,wg[i0],fe);}
    for(int i=0;i<nn;i++)for(int k=0;k<3;k++)Fi[nd[i]+k]+=fe[3*i+k];}
  D a=0,b=0;for(int i=0;i<N;i++){D f=lam*F[i];if(fix[i])r[i]=0;else{r[i]=f-Fi[i];a+=r[i]*r[i];b+=f*f;}}return __builtin_sqrt(a/b);}
static inline void tang(const D*T,const D*t,D*s){D tr=t[0]+t[1]+t[2],m=tr/3,g=2*G*T[0];for(int i=0;i<3;i++)s[i]=g*(t[i]-m)+K*tr;for(int i=3;i<6;i++)s[i]=g*t[i];
  if(T[1]!=0){const D*n=T+2;D c=2*G*T[1]*(n[0]*t[0]+n[1]*t[1]+n[2]*t[2]+2*(n[3]*t[3]+n[4]*t[4]+n[5]*t[5]));for(int i=0;i<6;i++)s[i]-=c*n[i];}}
static void matvec(const D*v,D*o_){zero(o_,8ul*N);
  for(int e=0;e<ne;e++){const D*mb=dB?dB+(unsigned long)e*nn*3:0;for(int l=0;l<L;l++){GATHER(v);D fe[60];for(int i=0;i<3*nn;i++)fe[i]=0;
    for(int g=0;g<ng;g++){unsigned long i0=(unsigned long)e*ng+g;const D*o=dN+i0*nn*3;D t[6],s[6];strain(o,mb,ue,t);tang(tg+8*(((unsigned long)e*L+l)*ng+g),t,s);back(o,mb,s,wg[i0],fe);}
    for(int i=0;i<nn;i++)for(int k=0;k<3;k++)o_[nd[i]+k]+=fe[3*i+k];}}
  for(int i=0;i<N;i++)if(fix[i])o_[i]=0;}
static void unit(D a,D b,D c,int k,D*t){for(int i=0;i<6;i++)t[i]=0;if(k==0){t[0]=a;t[3]=b/2;t[5]=c/2;}else if(k==1){t[1]=b;t[3]=a/2;t[4]=c/2;}else{t[2]=c;t[4]=b/2;t[5]=a/2;}}
static D dot6(const D*t,const D*s){return t[0]*s[0]+t[1]*s[1]+t[2]*s[2]+2*(t[3]*s[3]+t[4]*s[4]+t[5]*s[5]);}
X(precond) int precond(void){zero(M,24ul*N);zero(cA,8ul*pc*cb);
  for(int e=0;e<ne;e++){const int*c=cell+(kind<2?e/3:e)*nc;D wt[20][4];int pl[20];for(int i=0;i<nn;i++){int P=conn[e*nn+i]/nlev;pl[i]=conn[e*nn+i]%nlev;for(int j=0;j<nc;j++)wt[i][j]=.5*((ends[2*P]==c[j])+(ends[2*P+1]==c[j]));}
    for(int l=0;l<L;l++){D A[12][12]={{0}};
    for(int g=0;g<ng;g++){unsigned long i0=(unsigned long)e*ng+g;const D*o=dN+i0*nn*3;const D*T=tg+8*(((unsigned long)e*L+l)*ng+g);D W=wg[i0],cg[4][2][3]={{{0}}};
      for(int i=0;i<nn;i++){D zf=zw[pl[i]+q*l];for(int j=0;j<nc;j++)if(wt[i][j]!=0)for(int k=0;k<3;k++){cg[j][0][k]+=wt[i][j]*o[3*i+k];cg[j][1][k]+=wt[i][j]*zf*o[3*i+k];}
        D t[3][6],s[3][6];for(int k=0;k<3;k++){unit(o[3*i],o[3*i+1],o[3*i+2],k,t[k]);tang(T,t[k],s[k]);}D*m=M+9ul*(conn[e*nn+i]+q*l);for(int a=0;a<3;a++)for(int b=0;b<3;b++)m[3*a+b]+=W*dot6(t[a],s[b]);}
      D t[12][6],s[12][6];for(int j=0;j<nc;j++)for(int k=0;k<3;k++){D*v=cg[j][k==2];unit(v[0],v[1],v[2],k,t[3*j+k]);tang(T,t[3*j+k],s[3*j+k]);}
      for(int a=0;a<3*nc;a++)for(int b=0;b<3*nc;b++)A[a][b]+=W*dot6(t[a],s[b]);}
    for(int a=0;a<3*nc;a++)for(int b=0;b<3*nc;b++){int i=3*c[a/3]+a%3,j=3*c[b/3]+b%3;if(j<=i)cA[(unsigned long)i*cb+j-i+cb-1]+=A[a][b];}}}
  for(int i=0;i<N/3;i++){D*m=M+9ul*i;for(int k=0;k<3;k++)if(fix[3*i+k]){for(int j=0;j<3;j++)m[3*k+j]=m[3*j+k]=0;m[4*k]=1;}
    D a=m[0],b=m[1],c=m[2],e=m[4],f=m[5],h=m[8],A=e*h-f*f,B=c*f-b*h,C=b*f-c*e,t=1/(a*A+b*B+c*C);m[0]=A*t;m[1]=m[3]=B*t;m[2]=m[6]=C*t;m[4]=(a*h-c*c)*t;m[5]=m[7]=(b*c-a*f)*t;m[8]=(a*e-b*b)*t;}
  // clamped corner nodes
  for(int P=0;P<npc;P++)if(fix[3*P*nlev])for(int k=0;k<3;k++){int i=3*P+k;for(int j=0;j<cb;j++)cA[(unsigned long)i*cb+j]=0;for(int j=i+1;j<pc&&j-i<cb;j++)cA[(unsigned long)j*cb+i-j+cb-1]=0;cA[(unsigned long)i*cb+cb-1]=1;}
  for(int i=0;i<pc;i++){D*a=cA+(unsigned long)i*cb+cb-1-i;int j0=i-cb+1;if(j0<0)j0=0;
    for(int j=j0;j<=i;j++){D*b=cA+(unsigned long)j*cb+cb-1-j;int k0=j-cb+1;if(k0<j0)k0=j0;D s=a[j];for(int k=k0;k<j;k++)s-=a[k]*b[k];if(j<i)a[j]=s/b[j];else{if(!(s>0))return 1;a[i]=__builtin_sqrt(s);}}}
  return 0;}
static void apply(const D*a,D*o){zero(cx,8ul*pc);
  for(int P=0;P<np;P++){D s0=0,s1=0,s2=0;const D*v=a+3ul*P*nlev;for(int l=0;l<nlev;l++){s0+=v[3*l];s1+=v[3*l+1];s2+=zw[l]*v[3*l+2];}for(int k=0;k<2;k++){D*c=cx+3*ends[2*P+k];c[0]+=.5*s0;c[1]+=.5*s1;c[2]+=.5*s2;}}
  for(int P=0;P<npc;P++)if(fix[3*P*nlev])cx[3*P]=cx[3*P+1]=cx[3*P+2]=0;
  for(int i=0;i<pc;i++){D*m=cA+(unsigned long)i*cb+cb-1-i;int j0=i-cb+1;if(j0<0)j0=0;D s=cx[i];for(int j=j0;j<i;j++)s-=m[j]*cx[j];cx[i]=s/m[i];}
  for(int i=pc-1;i>=0;i--){D*m=cA+(unsigned long)i*cb+cb-1-i;int j0=i-cb+1;if(j0<0)j0=0;D s=cx[i]/=m[i];for(int j=j0;j<i;j++)cx[j]-=m[j]*s;}
  for(int P=0;P<np;P++){const D*c=cx+3*ends[2*P],*b=cx+3*ends[2*P+1];D x=.5*(c[0]+b[0]),y=.5*(c[1]+b[1]),w=.5*(c[2]+b[2]);
    for(int l=0;l<nlev;l++){unsigned long i=(unsigned long)P*nlev+l;const D*m=M+9*i,*v=a+3*i;D*t=o+3*i;t[0]=m[0]*v[0]+m[1]*v[1]+m[2]*v[2]+x;t[1]=m[3]*v[0]+m[4]*v[1]+m[5]*v[2]+y;t[2]=m[6]*v[0]+m[7]*v[1]+m[8]*v[2]+zw[l]*w;}}
  for(int i=0;i<N;i++)if(fix[i])o[i]=0;}
static D dot(const D*a,const D*b){D s=0;for(int i=0;i<N;i++)s+=a[i]*b[i];return s;}
X(start) void start(void){zero(d,8ul*N);apply(r,z);for(int i=0;i<N;i++)p[i]=z[i];rz=dot(r,z);r0=rz;}
X(steps) D steps(int n){while(n--){matvec(p,Ap);D a=rz/dot(p,Ap);for(int i=0;i<N;i++){d[i]+=a*p[i];r[i]-=a*Ap[i];}apply(r,z);D t=dot(r,z),b=t/rz;rz=t;for(int i=0;i<N;i++)p[i]=z[i]+b*p[i];}return __builtin_sqrt(rz/r0);}
X(update) void update(D a){for(int i=0;i<N;i++)u[i]+=a*d[i];}
X(commit) void commit(void){for(int i=0;i<N;i++){up[i]=uc[i];uc[i]=u[i];}unsigned long g=(unsigned long)ne*ng*L;for(unsigned long i=0;i<6*g;i++)ep[i]=epn[i];for(unsigned long i=0;i<g;i++)al[i]=aln[i];}
X(predict) void predict(D s){for(int i=0;i<N;i++)u[i]=uc[i]+s*(uc[i]-up[i]);}
X(scale) void scale(D s){for(int i=0;i<N;i++)u[i]*=s;}
X(disp) D*disp(void){return u;}
X(force) D*force(void){return Fi;}
static D*ns=0;static D*ct;
X(nodal) D*nodal(void){unsigned long n=N/3;if(!ns){ns=vec(7*n);ct=vec(n);if(!ns||!ct)return 0;}zero(ns,56*n);zero(ct,8*n);
  for(int e=0;e<ne;e++)for(int l=0;l<L;l++){unsigned long k=((unsigned long)e*L+l)*ng;for(int i=0;i<nn;i++){unsigned long m=conn[e*nn+i]+q*l;ct[m]+=1;for(int g=0;g<ng;g++){for(int j=0;j<6;j++)ns[7*m+j]+=ex[i][g]*sg[6*(k+g)+j];ns[7*m+6]+=ex[i][g]*aln[k+g];}}}
  for(unsigned long i=0;i<n;i++)if(ct[i]>0)for(int j=0;j<7;j++)ns[7*i+j]/=ct[i];return ns;}
X(volume) D volume(void){D v=0;for(unsigned long i=0;i<(unsigned long)ne*ng;i++)v+=wg[i];return v*L;}
