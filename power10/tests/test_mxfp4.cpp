// POWER10 mxfp4_4x4 repack kernels vs an exact integer / fp64 reference
#include "ggml-common.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "repack.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <random>
#include <chrono>
static std::mt19937 rng(7);
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static const int KV[16]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
int main(){ ggml_cpu_init(); int fails=0,cases=0; double worst=0,wg=0;
  auto q8=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
  for(int mode=0;mode<5;mode++){ int k=1024; std::vector<float>x(4*k); std::normal_distribution<float>nd;
    for(auto&v:x) v= mode==0?nd(rng): mode==1?0.f: mode==2?(rng()%2?1.5f:-1.5f): mode==3?((int)(rng()%509)-254)*0.5f: -3.f;
    if(mode==3)for(int i=0;i<4*k;i+=32)x[i]=127.f;
    if(mode==3)for(auto&v:x)if(fabs(v)>127)v=126.5f;
    std::vector<block_q8_0x4>a(k/32),b(k/32); ggml_quantize_mat_q8_0_4x4(x.data(),a.data(),k); ggml_quantize_mat_q8_0_4x4_generic(x.data(),b.data(),k);
    bool ok=!memcmp(a.data(),b.data(),a.size()*sizeof a[0]); cases++; if(!ok){fails++;printf("FAIL quant mode=%d\n",mode);} }
  for(int mode=0;mode<3;mode++)for(int k:{32,96,2880,4096})for(int nc:{4,8,16,20,28,64})for(int nr:{1,4,8,12,20}){
    int nb=k/32; std::vector<block_mxfp4x4>W(nc/4*nb); for(auto&b:W){for(auto&q:b.qs)q=mode==2?0x77:rng(); for(auto&e:b.e)e=mode==1?100+rng()%40:118+rng()%6;}
    std::vector<float>x(nr*k); std::normal_distribution<float>nd; for(auto&v:x)v=mode==2?-5.f:nd(rng);
    int bs=nc+3; std::vector<float>s(nr*bs,777.f),G(nr*bs); std::vector<block_q8_0>v(nb); std::vector<block_q8_0x4>a(nr/4*nb+1);
    if(nr==1){q8(x.data(),v.data(),k); ggml_gemv_mxfp4_4x4_q8_0(k,s.data(),bs,W.data(),v.data(),1,nc);}
    else{for(int y=0;y<nr/4;y++)ggml_quantize_mat_q8_0_4x4(x.data()+y*4*k,a.data()+y*nb,k); ggml_gemm_mxfp4_4x4_q8_0(k,s.data(),bs,W.data(),a.data(),nr,nc);}
    if(nr==1)ggml_gemv_mxfp4_4x4_q8_0_generic(k,G.data(),bs,W.data(),v.data(),1,nc);else ggml_gemm_mxfp4_4x4_q8_0_generic(k,G.data(),bs,W.data(),a.data(),nr,nc);
    bool pad=true; double em=0; for(int r=0;r<nr;r++)for(int c=0;c<bs;c++){ float u=s[r*bs+c]; if(c>=nc){pad&=u==777.f;continue;} double ref=0,mag=0;
      for(int l=0;l<nb;l++){auto&w=W[c/4*nb+l];int j=c%4;long dot=0;for(int i=0;i<32;i++){int q=w.qs[((i%16)/4)*16+j*4+i%4];q=i<16?q&15:q>>4;int av=nr==1?v[l].qs[i]:a[r/4*nb+l].qs[(i/4)*16+(r%4)*4+i%4];dot+=KV[q]*av;}
        double d=(double)ggml_fp16_to_fp32(nr==1?v[l].d:a[r/4*nb+l].d[r%4])*GGML_E8M0_TO_FP32_HALF(w.e[j])*dot; ref+=d;mag+=fabs(d);}
      double e=fabs(u-ref)/(mag+1e-30); if(!(u==u))e=INFINITY; em=fmax(em,e); wg=fmax(wg,fabs(G[r*bs+c]-ref)/(mag+1e-30));} worst=fmax(worst,em);
    const double tol=(nb+3)*ldexp(1.0,-24); bool ok=pad&&em<=tol; /* standard bound for an fp32 running sum */ cases++; if(!ok){fails++;printf("FAIL k=%d nr=%d nc=%d mode=%d pad=%d err=%.2e\n",k,nr,nc,mode,pad,em);} }
  printf("worst error vs exact: new %.2e, generic %.2e\nRESULT %d/%d PASS\n",worst,wg,cases-fails,cases);
  for(int rep=0;rep<2;rep++){int k=2880,nc=2880,nr=64,nb=k/32; std::vector<block_mxfp4x4>W(nc/4*nb);for(auto&b:W){for(auto&q:b.qs)q=rng();for(auto&e:b.e)e=120;}
    std::vector<float>x(nr*k),s(nr*nc);for(auto&v:x)v=(rng()%1000)*1e-3f-.5f; std::vector<block_q8_0x4>a(nr/4*nb);std::vector<block_q8_0>v(nb);
    auto T=[&](auto f,int it){f();double t=now();for(int i=0;i<it;i++)f();return(now()-t)/it;};
    for(int y=0;y<nr/4;y++)ggml_quantize_mat_q8_0_4x4(x.data()+y*4*k,a.data()+y*nb,k); q8(x.data(),v.data(),k);
    double tm=T([&]{ggml_gemm_mxfp4_4x4_q8_0(k,s.data(),nc,W.data(),a.data(),nr,nc);},10),tv=T([&]{ggml_gemv_mxfp4_4x4_q8_0(k,s.data(),nc,W.data(),v.data(),1,nc);},50);
    std::vector<block_mxfp4>P((size_t)nc*nb);for(auto&b:P){b.e=120;for(auto&q:b.qs)q=rng();} auto vd=ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot;
    double td=T([&]{for(int r=0;r<nc;r++)vd(k,&s[r],0,&P[(size_t)r*nb],0,v.data(),0,1);},50);
    printf("gemm %.1f | gemv %.1f | vec_dot today %.1f GOP/s\n",2e-9*k*nc*nr/tm,2e-9*k*nc/tv,2e-9*k*nc/td);}
  return fails!=0; }
