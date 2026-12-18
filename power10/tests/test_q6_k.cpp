// compares the POWER10 q6_K_8x4 repack kernels with an exact integer reference and with the generic C++ code
#include "ggml-common.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include "repack.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <random>
#include <chrono>
static std::mt19937 rng(42);
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static int fails=0, cases=0; static double worst_new=0,worst_gen=0;
static void check(bool ok,const char*w,int k,int nr,int nc,int mode,double e){cases++; if(!ok)fails++; printf("%s %-5s k=%d nr=%d nc=%d mode=%d err=%.2e\n",ok?"PASS":"FAIL",w,k,nr,nc,mode,e);}
// mode 0 random, 1 random, 2 all quants 63 and scales -128, 3 all quants 0 and scales 127
static void fill_w(std::vector<block_q6_Kx8>&W,int mode){
  for(auto&b:W){ for(auto&c:b.ql)c=mode==2?0xFF:mode==3?0:rng(); for(auto&c:b.qh)c=mode==2?0xFF:mode==3?0:rng(); for(auto&c:b.scales)c=mode==2?-128:mode==3?127:(int8_t)rng();
    for(int i=0;i<8;i++)b.d[i]=ggml_fp32_to_fp16((1+rng()%1000)*1e-5f); } }
// quant e (0..255) of row j, straight from the Q6_K definition and the 4-byte interleave
static int q6(const block_q6_Kx8&w,int j,int e){ int hf=e/128,o=e%128,lb=hf*64+o%64, hb=hf*32+o%32;
  int qlb=w.ql[(lb/4)*32+j*4+lb%4], qhb=w.qh[(hb/4)*32+j*4+hb%4];
  int nib=o<64?qlb&15:qlb>>4; return (nib|(((qhb>>((o/32)*2))&3)<<4))-32; }
int main(int argc,char**argv){
  ggml_cpu_init();
  auto q8=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
  for(int mode=0;mode<4;mode++) for(int k:{256,768,2048,4096}) for(int nc:{8,16,24,64}) for(int nr:{1,4,8,12,20}){
    int nb=k/256; std::vector<block_q6_Kx8>W(nc/8*nb); fill_w(W,mode);
    std::vector<float>x(nr*k); std::normal_distribution<float>nd; for(auto&v:x)v=mode==0?nd(rng):mode>=2?(mode==2?3.f:-3.f):(rng()%2?1.f:-1.f)*(float)(rng()%100);
    int bs=nc+5; std::vector<float>s(nr*bs,777.f),g(nr*bs,777.f);
    if(nr==1){ std::vector<block_q8_K>a(nb); q8(x.data(),a.data(),k);
      ggml_gemv_q6_K_8x4_q8_K(k,s.data(),bs,W.data(),a.data(),1,nc); ggml_gemv_q6_K_8x4_q8_K_generic(k,g.data(),bs,W.data(),a.data(),1,nc);
    } else { std::vector<block_q8_Kx4>a(nr/4*nb); for(int y=0;y<nr/4;y++)ggml_quantize_mat_q8_K_4x4(x.data()+y*4*k,a.data()+y*nb,k);
      ggml_gemm_q6_K_8x4_q8_K(k,s.data(),bs,W.data(),a.data(),nr,nc); ggml_gemm_q6_K_8x4_q8_K_generic(k,g.data(),bs,W.data(),a.data(),nr,nc); }
    std::vector<block_q8_K>row(nb); std::vector<block_q8_Kx4>pk(nb);
    double e_new=0,e_gen=0; bool pad=true;
    for(int r=0;r<nr;r++){
      if(nr==1) q8(x.data(),row.data(),k); else ggml_quantize_mat_q8_K_4x4(x.data()+(r/4)*4*k,pk.data(),k);
      for(int c=0;c<bs;c++){ float u=s[r*bs+c],v=g[r*bs+c]; if(c>=nc){pad&=u==777.f;continue;}
        double ref=0,mag=0; for(int l=0;l<nb;l++){ auto&w=W[c/8*nb+l]; int j=c%8; long is=0,ma=0;
          for(int e=0;e<256;e++){ int av= nr==1? row[l].qs[e] : pk[l].qs[(e/4)*16+(r%4)*4+e%4]; long t=(long)w.scales[(e/16)*8+j]*q6(w,j,e)*av; is+=t; ma+=labs(t); }
          double da=nr==1?row[l].d:pk[l].d[r%4]; double D=(double)ggml_fp16_to_fp32(w.d[j])*da; ref+=D*is; mag+=fabs(D)*ma; }
        if(!(u==u))e_new=INFINITY; e_new=fmax(e_new,fabs(u-ref)/(mag+1e-30)); e_gen=fmax(e_gen,fabs(v-ref)/(mag+1e-30)); } }
    worst_new=fmax(worst_new,e_new); worst_gen=fmax(worst_gen,e_gen);
    check(pad&&e_new<5e-7&&e_gen<1e-4,nr==1?"gemv":"gemm",k,nr,nc,mode,e_new); }
  printf("worst error vs exact: new %.2e, generic %.2e\n",worst_new,worst_gen);
  printf("RESULT %d/%d PASS\n",cases-fails,cases);
  for(int rep=0;rep<2&&argc<2;rep++){ int k=2048,nc=2048,nr=128,nb=k/256; std::vector<block_q6_Kx8>W(nc/8*nb); fill_w(W,0);
    std::vector<float>x(nr*k,0.5f),s(nr*nc); for(auto&v:x)v=(rng()%1000)*1e-3f-.5f; std::vector<block_q8_Kx4>a(nr/4*nb); std::vector<block_q8_K>v(nb);
    auto T=[&](auto f,int it){f();double t=now();for(int i=0;i<it;i++)f();return (now()-t)/it;};
    for(int y=0;y<nr/4;y++)ggml_quantize_mat_q8_K_4x4(x.data()+y*4*k,a.data()+y*nb,k);
    double tm=T([&]{ggml_gemm_q6_K_8x4_q8_K(k,s.data(),nc,W.data(),a.data(),nr,nc);},10);
    q8(x.data(),v.data(),k); double tv=T([&]{ggml_gemv_q6_K_8x4_q8_K(k,s.data(),nc,W.data(),v.data(),1,nc);},100);
    std::vector<block_q6_K>P((size_t)nc*nb); for(size_t i=0;i<P.size()*sizeof P[0];i++)((uint8_t*)P.data())[i]=rng(); auto vd=ggml_get_type_traits_cpu(GGML_TYPE_Q6_K)->vec_dot;
    double td=T([&]{for(int r=0;r<nc;r++)vd(k,&s[r],0,&P[(size_t)r*nb],0,v.data(),0,1);},100);
    printf("gemm %.1f GOP/s | gemv %.1f GOP/s | vec_dot today %.1f GOP/s\n",2e-9*k*nc*nr/tm,2e-9*k*nc/tv,2e-9*k*nc/td); }
  return fails!=0;
}
