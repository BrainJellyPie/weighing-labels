/* Marginal likelihood of sums, with analytic gradient.
   Model: z_r = sum_{i in pool r} y_i + e_r,  y = f + eta,  f ~ GP(0,K),
   K = a0*exp(-|w*(x-x')|^2/2) + 0.1*a1*(1+<w*x,w*x'>),  Var(eta)=0.05*a2,  Var(e_r)=R[r].
   G = S K S' + diag(R + 0.05*a2*size) ; the caller factorises G (LAPACK) and passes M = dL/dG back. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef float f32;
/* A = X*w (n x d, row major).  K1, K2 are n x n work arrays. SKS: m x m double output */
void forward(int n,int d,int m,const f32*A,const int*ptr,const int*idx,double a0,double a1,f32*K1,f32*P,double*SKS){
  f32 c=(f32)(0.1*a1), v0=(f32)a0;
  f32*q=(f32*)malloc(n*sizeof(f32)); f32*L=(f32*)malloc(n*sizeof(f32));
  for(int i=0;i<n;i++){f32 s=0;for(int k=0;k<d;k++)s+=A[i*d+k]*A[i*d+k];q[i]=s;}
  /* K1 holds inner products on entry (filled by BLAS syrk in the caller) */
  memset(P,0,sizeof(f32)*(size_t)m*n);               /* P = S (K1+K2) */
  for(int i=0;i<n;i++){
    f32*r=K1+(size_t)i*n; f32 qi=q[i];
    for(int j=0;j<n;j++){L[j]=c*(1.f+r[j]); f32 e=-0.5f*(qi+q[j]-2.f*r[j]); e=e>0?0:e; r[j]=v0*expf(e);}
    /* rows needing example i are handled through the transposed index lists */
    for(int t=ptr[i];t<ptr[i+1];t++){f32*p=P+(size_t)idx[t]*n; for(int j=0;j<n;j++)p[j]+=r[j]+L[j];}
  }
  for(int a=0;a<m*m;a++)SKS[a]=0;
  for(int r=0;r<m;r++){const f32*p=P+(size_t)r*n; for(int j=0;j<n;j++){ if(ptr[j]==ptr[j+1])continue; double v=p[j]; for(int t=ptr[j];t<ptr[j+1];t++)SKS[(size_t)r*m+idx[t]]+=v;}}
  free(q); free(L);
}
/* gradient terms: W = S' M S is applied row by row, and V = W*K1 is written over K1. rowsum = V 1, t0 = sum of V. */
void backward(int n,int m,const f32*MS,const int*ptr,const int*idx,f32*K1,f32*rowsum,double*t0){
  double tot=0; f32*w=(f32*)malloc(n*sizeof(f32));
  for(int i=0;i<n;i++){
    f32*r=K1+(size_t)i*n;
    if(ptr[i]==ptr[i+1]){memset(r,0,n*sizeof(f32));rowsum[i]=0;continue;}
    memset(w,0,n*sizeof(f32));
    for(int t=ptr[i];t<ptr[i+1];t++){const f32*p=MS+(size_t)idx[t]*n; for(int j=0;j<n;j++)w[j]+=p[j];}
    f32 s=0; for(int j=0;j<n;j++){r[j]*=w[j];s+=r[j];}
    rowsum[i]=s; tot+=s;
  }
  *t0=tot; free(w);
}
