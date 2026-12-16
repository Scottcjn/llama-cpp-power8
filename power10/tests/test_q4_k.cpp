// compares the POWER10 q4_K_8x4 repack kernels with the generic C++ reference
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
static void fill_w(std::vector<block_q4_Kx8>&W,int mode){
  for(auto&b:W){ for(size_t i=0;i<sizeof b.qs;i++)b.qs[i]=mode==2?0xFF:rng(); for(auto&c:b.scales)c=mode==2?0xFF:rng();
    for(int i=0;i<8;i++){b.d[i]=ggml_fp32_to_fp16((1+rng()%1000)*1e-5f);b.dmin[i]=ggml_fp32_to_fp16((1+rng()%1000)*1e-5f);} } }
int main(int argc,char**argv){
  ggml_cpu_init();
  auto q8=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
  // quantizer: must be bit-identical to generic (incl. +/- ties, zeros, constants)
  for(int mode=0;mode<5;mode++){ int k=2048; std::vector<float>x(4*k); std::normal_distribution<float>nd;
    for(auto&v:x) v= mode==0?nd(rng): mode==1?0.f: mode==2?(rng()%2?1.5f:-1.5f): mode==3?((int)(rng()%255)-127)*0.5f: -3.f;
    if(mode==0) for(int j=0;j<256;j++) x[j]=0;
    std::vector<block_q8_Kx4>a(k/256),b(k/256); memset(a.data(),0,a.size()*sizeof a[0]); memset(b.data(),0,b.size()*sizeof b[0]);
    ggml_quantize_mat_q8_K_4x4(x.data(),a.data(),k); ggml_quantize_mat_q8_K_4x4_generic(x.data(),b.data(),k);
    check(!memcmp(a.data(),b.data(),a.size()*sizeof a[0]),"quant",k,4,0,mode,0); }
  for(int mode=0;mode<3;mode++) for(int k:{256,768,2048,4096}) for(int nc:{8,16,24,64}) for(int nr:{1,4,8,12,20}){
    int nb=k/256; std::vector<block_q4_Kx8>W(nc/8*nb); fill_w(W,mode);
    std::vector<float>x(nr*k); std::normal_distribution<float>nd; for(auto&v:x)v=mode==0?nd(rng):mode==2?3.f:(rng()%2?1.f:-1.f)*(float)(rng()%100);
    int bs=nc+5; std::vector<float>s(nr*bs,777.f),g(nr*bs,777.f),mag(1);
    if(nr==1){ std::vector<block_q8_K>a(nb); q8(x.data(),a.data(),k);
      ggml_gemv_q4_K_8x4_q8_K(k,s.data(),bs,W.data(),a.data(),1,nc); ggml_gemv_q4_K_8x4_q8_K_generic(k,g.data(),bs,W.data(),a.data(),1,nc);
    } else { std::vector<block_q8_Kx4>a(nr/4*nb); for(int y=0;y<nr/4;y++)ggml_quantize_mat_q8_K_4x4(x.data()+y*4*k,a.data()+y*nb,k);
      ggml_gemm_q4_K_8x4_q8_K(k,s.data(),bs,W.data(),a.data(),nr,nc); ggml_gemm_q4_K_8x4_q8_K_generic(k,g.data(),bs,W.data(),a.data(),nr,nc); }
    // exact reference: integer sums, fp64 scaling. Error is normalised by the sum of |terms|.
    std::vector<block_q8_K>row(nb); std::vector<block_q8_Kx4>pk(nb);
    double e_new=0,e_gen=0; bool pad=true;
    for(int r=0;r<nr;r++){
      if(nr==1) q8(x.data(),row.data(),k); else ggml_quantize_mat_q8_K_4x4(x.data()+(r/4)*4*k,pk.data(),k);
      for(int c=0;c<bs;c++){ float u=s[r*bs+c],v=g[r*bs+c]; if(c>=nc){pad&=u==777.f;continue;}
        double ref=0,mag=0; for(int l=0;l<nb;l++){ auto&w=W[c/8*nb+l]; int j=c%8; long is=0,ms=0;
          for(int sb=0;sb<8;sb++){ const uint8_t*z=w.scales+sb*12; int sc,mn; if(j<4){sc=z[j]&63;mn=z[4+j]&63;}else{int q=j-4;sc=(z[8+q]&15)|((z[q]>>6)<<4);mn=(z[8+q]>>4)|((z[4+q]>>6)<<4);}
            long dot=0,sum=0; for(int i=0;i<32;i++){ int qb=w.qs[(sb/2)*256+(i/4)*32+j*4+i%4]; int q=sb%2?qb>>4:qb&15;
              int av= nr==1? row[l].qs[sb*32+i] : pk[l].qs[(sb/2)*256+(sb%2)*128+(i/4)*16+(r%4)*4+i%4]; dot+=q*av; sum+=av; }
            is+=sc*dot; ms+=mn*sum; }
          double da=nr==1?row[l].d:pk[l].d[r%4]; double A=(double)ggml_fp16_to_fp32(w.d[j])*da*is,B=(double)ggml_fp16_to_fp32(w.dmin[j])*da*ms; ref+=A-B; mag+=fabs(A)+fabs(B); }
        if(!(u==u))e_new=INFINITY; e_new=fmax(e_new,fabs(u-ref)/(mag+1e-30)); e_gen=fmax(e_gen,fabs(v-ref)/(mag+1e-30)); } }
    worst_new=fmax(worst_new,e_new); worst_gen=fmax(worst_gen,e_gen);
    check(pad&&e_new<5e-7,nr==1?"gemv":"gemm",k,nr,nc,mode,e_new); }
  printf("worst error vs exact: new %.2e, generic %.2e\n",worst_new,worst_gen);
  printf("RESULT %d/%d PASS\n",cases-fails,cases);
  // single-thread throughput
  for(int rep=0;rep<2;rep++){ int k=2048,nc=2048,nr=128,nb=k/256; std::vector<block_q4_Kx8>W(nc/8*nb); fill_w(W,0);
    std::vector<float>x(nr*k,0.5f),s(nr*nc); for(auto&v:x)v=(rng()%1000)*1e-3f-.5f; std::vector<block_q8_Kx4>a(nr/4*nb); std::vector<block_q8_K>v(nb);
    auto T=[&](auto f,int it){f();double t=now();for(int i=0;i<it;i++)f();return (now()-t)/it;};
    double tq=T([&]{for(int y=0;y<nr/4;y++)ggml_quantize_mat_q8_K_4x4(x.data()+y*4*k,a.data()+y*nb,k);},20);
    double tqg=T([&]{for(int y=0;y<nr/4;y++)ggml_quantize_mat_q8_K_4x4_generic(x.data()+y*4*k,a.data()+y*nb,k);},5);
    double tm=T([&]{ggml_gemm_q4_K_8x4_q8_K(k,s.data(),nc,W.data(),a.data(),nr,nc);},10);
    q8(x.data(),v.data(),k); double tv=T([&]{ggml_gemv_q4_K_8x4_q8_K(k,s.data(),nc,W.data(),v.data(),1,nc);},100);
    // today's path: plain vec_dot on un-repacked rows
    std::vector<block_q4_K>P((size_t)nc*nb); for(size_t i=0;i<P.size()*sizeof P[0];i++)((uint8_t*)P.data())[i]=rng(); auto vd=ggml_get_type_traits_cpu(GGML_TYPE_Q4_K)->vec_dot;
    double td=T([&]{for(int r=0;r<nc;r++)vd(k,&s[r],0,&P[(size_t)r*nb],0,v.data(),0,1);},100);
    printf("gemm %.1f GOP/s | gemv %.1f GOP/s | vec_dot today %.1f GOP/s | quant %.3f ms vs generic %.3f ms\n",2e-9*k*nc*nr/tm,2e-9*k*nc/tv,2e-9*k*nc/td,tq*1e3,tqg*1e3); }
  return fails!=0;
}
