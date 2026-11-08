#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>
// Counts host-blocking CUDA calls by call stack (first 6 frames outside libcudart/libcuda/this shim).
typedef struct { uint64_t key; int kind; uint64_t n; double ms; void *fr[6]; int nf; } Ent;
#define CAP 8192
static Ent tab[CAP]; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; static int on = 0;
static double now_ms(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3+t.tv_nsec/1e6; }
static void rec(int kind, double ms){
  if(!on) return;
  void *bt[24]; int n = backtrace(bt, 24);
  void *fr[6]; int nf=0; uint64_t h=1469598103934665603ULL;
  for(int i=1;i<n && nf<6;i++){
    Dl_info di; if(!dladdr(bt[i],&di)||!di.dli_fname) continue;
    if(strstr(di.dli_fname,"libcudart")||strstr(di.dli_fname,"libcuda.")||strstr(di.dli_fname,"syncshim")||strstr(di.dli_fname,"libc.so")) continue;
    uint64_t off=(uint64_t)bt[i]-(uint64_t)di.dli_fbase; // module-relative
    fr[nf++]=(void*)off; h=(h^off)*1099511628211ULL; for(const char*p=di.dli_fname;*p;p++) h=(h^(unsigned char)*p)*1099511628211ULL;
  }
  h^=kind;
  pthread_mutex_lock(&mu);
  int idx=h%CAP; for(int k=0;k<CAP;k++,idx=(idx+1)%CAP){
    if(tab[idx].n==0){ tab[idx].key=h; tab[idx].kind=kind; tab[idx].nf=nf; memcpy(tab[idx].fr,fr,sizeof(fr)); }
    if(tab[idx].key==h){ tab[idx].n++; tab[idx].ms+=ms; break; }
  }
  pthread_mutex_unlock(&mu);
}
static void dump(int sig){
  (void)sig; FILE*f=fopen("/tmp/syncshim.out","w"); if(!f) return;
  pthread_mutex_lock(&mu);
  for(int i=0;i<CAP;i++) if(tab[i].n){ fprintf(f,"%d %lu %.3f",tab[i].kind,(unsigned long)tab[i].n,tab[i].ms); for(int j=0;j<tab[i].nf;j++) fprintf(f," %lx",(unsigned long)tab[i].fr[j]); fprintf(f,"\n"); }
  pthread_mutex_unlock(&mu); fclose(f);
}
static void start(int sig){ (void)sig; pthread_mutex_lock(&mu); memset(tab,0,sizeof(tab)); on=1; pthread_mutex_unlock(&mu); }
static void stop(int sig){ (void)sig; on=0; dump(0); }
__attribute__((constructor)) static void init(void){ signal(SIGUSR1,start); signal(SIGUSR2,stop); if(getenv("SYNCSHIM_ON")) on=1; }
#define WRAP(ret,name,args,call,kind) \
 ret name args { static ret(*real)args; if(!real) real=dlsym(RTLD_NEXT,#name); double t=now_ms(); ret r=real call; rec(kind,now_ms()-t); return r; }
WRAP(int,cudaStreamSynchronize,(void*s),(s),1)
WRAP(int,cudaDeviceSynchronize,(void),(),2)
WRAP(int,cudaMemcpy,(void*d,const void*s,size_t n,int k),(d,s,n,k),3)
WRAP(int,cudaEventSynchronize,(void*e),(e),4)
