/* hy3.c — Colibrì engine for tencent/Hy3 (295B MoE, 21B active, 3.8B MTP).
 *
 * Architecture (DeepSeek-V3 style, read from config.json + standard safetensors
 * tensor names):
 *   - GQA: 64 q-heads / 8 kv-heads, head_dim 128, hidden 4096, inter 13312 (dense),
 *     moe_inter 1536 (experts/shared).
 *   - 80 decoder layers. Layer 0 is DENSE (first_k_dense_replace=1); layers 1..79 are MoE.
 *   - MoE: 192 routed experts, top-8, shared expert, sigmoid router with
 *     expert_bias + route_norm + router_scaling_factor (2.826),
 *     norm_topk_prob (softmax over selected).
 *   - Per-head qk_norm (RMSNorm over head_dim).
 *   - MTP head at "layer 80": enorm / hnorm / eh_proj / final_layernorm
 *     (used for speculative draft; here computed but used only as a 2nd logits head).
 *   - Weights shipped BF16; st.h converts BF16->f32 on load.
 *
 * TOKENIZER BYPASS: this engine speaks TOKEN IDS only. Encoding/decoding + the
 * chat template live in the Python sidecar (hy3_run.py) using the official
 * Hunyuan tokenizer. The C engine receives a prompt as a newline-terminated
 * list of decimal token ids on stdin and emits generated ids the same way,
 * plus a final logits dump for the MTP head when requested.
 *
 * Quantization: dense tensors (attention, embed, lm_head, shared expert, dense
 * MLP, norms, router bias) are kept resident f32. Routed experts are streamed
 * from disk and cached per-layer in an LRU, held as int8 per-row + scale,
 * dequant-on-use in the matmul (same trick that fits GLM-5.2 in ~15 GB).
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdint.h>
#if defined(__APPLE__) || defined(__linux__)
#include <sys/resource.h>
#endif
#include "st.h"

/* ---------------- config (read from config.json) ---------------- */
typedef struct {
    int hidden, n_layers, n_heads, n_kv_heads, head_dim;
    int attn_dim;                 /* = n_heads * head_dim (q/o proj width) */
    int n_experts, topk, inter, moe_inter, vocab;
    int first_dense;          /* layers [0, first_dense) are dense MLPs */
    int n_shared;             /* usually 1 */
    int mtp_layer;            /* index of the MTP block (n_layers) */
    float theta, eps, routed_scale;
    int norm_topk;            /* norm_topk_prob */
    int route_norm;           /* route_norm: softmax over top-k before scaling */
    int eos_id;
} Cfg;

/* ---------------- per-layer dense weights ---------------- */
typedef struct {
    float *in_ln, *post_ln, *q, *k, *v, *o, *qn, *kn, *gate, *up, *down;
    /* shared expert, quantized int8 resident (always active) */
    int8_t *sh_gq, *sh_uq, *sh_dq; float *sh_gs, *sh_us, *sh_ds;
    float *router_gate, *expert_bias;      /* MoE router (f32, sensitive) */
    int    is_moe;
} Layer;

typedef struct { int eid; int8_t *g, *u, *d; float *gs, *us, *ds; uint64_t used; } Slot;
typedef struct { Slot *slots; int n, cap; } LCache;

typedef struct {
    Cfg c;
    shards S;
    float *embed, *lm_head, *final_norm;
    Layer *L;
    LCache *cache;                 /* [n_layers] for routed experts */
    /* MTP head (layer == n_layers) — used as a 1-step speculative verifier */
    float *mtp_enorm, *mtp_hnorm, *mtp_eh, *mtp_final;
    uint64_t clock, hits, miss;
    float **K, **V; int kv_len, max_t;
    double dense_load_s;
} Model;

/* ---------------- timing / rss ---------------- */
static double now_s(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
#if defined(__APPLE__) || defined(__linux__)
static double rss_gb(void){ struct rusage r; getrusage(RUSAGE_SELF,&r); return r.ru_maxrss/(1024.0*1024.0); }
#else
static double rss_gb(void){ return 0; }   /* Windows: not needed for engine */
#endif
#if defined(_WIN32) || defined(_WIN64)
#include <windows.h>
static double free_ram_gb(void){
    MEMORYSTATUSEX ms; ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return 0;
    return (double)ms.ullAvailPhys / (1024.0*1024.0*1024.0);
}
#else
static double free_ram_gb(void){
    FILE *f = fopen("/proc/meminfo","r");
    if (!f) return 0;
    char k[64]; long v; double mb = 0;
    while (fscanf(f,"%63s %ld kB\n", k, &v)==2){
        if (!strcmp(k,"MemAvailable:")) { mb = v/1024.0; break; }
    }
    fclose(f);
    return mb/1024.0;
}
#endif

/* Estimate the resident (f32) size of the dense (non-routed-expert) weights,
 * in GB, purely from the config — so we can size the cache BEFORE loading. */
static double dense_resident_gb(const Cfg *c){
    double g = 0; int D=c->hidden, A=c->attn_dim, kvD=c->n_kv_heads*c->head_dim;
    g += 2.0 * c->vocab * D * 4;          /* embed + lm_head */
    g += D*4;                             /* final_norm */
    for (int i=0;i<c->n_layers;i++){
        g += 2.0*D*4;                     /* in_ln + post_ln */
        g += (double)D*A*4 + 2.0*D*kvD*4 + (double)A*D*4;  /* q,k,v,o */
        g += (double)c->n_heads*c->head_dim*4 + c->n_kv_heads*c->head_dim*4; /* qn,kn */
        g += (double)c->n_experts*D*4 + c->n_experts*4;   /* router_gate + bias */
        if (i < c->first_dense){
            g += 3.0 * c->inter * D * 4;  /* dense MLP f32 */
        } else {
            g += 3.0 * c->moe_inter * D;  /* shared expert int8 */
        }
    }
    return g / 1e9;
}

/* Auto-size the per-layer routed-expert LRU cache to what fits in free RAM:
 *   budget = freeRAM - denseResident - headroom(6GB)
 * Each cached expert (int8) = 3*(moe_inter*hidden) + 2*(moe_inter+hidden)*4 bytes,
 * and the cost is that per expert times the number of MoE layers. */
static int auto_cap(const Cfg *c){
    double free_gb = free_ram_gb();
    double dense = dense_resident_gb(c);
    double head = 6.0;
    double budget = free_gb - dense - head;
    if (budget < 1.0) budget = 1.0;
    double per_exp = 3.0*(int64_t)c->moe_inter*c->hidden + 2.0*(c->moe_inter + c->hidden)*4;
    int nMoE = c->n_layers - c->first_dense;
    double per_layer_gb = per_exp * nMoE / 1e9;
    int cap = (int)(budget / per_layer_gb);
    if (cap < 1) cap = 1;
    if (cap > c->n_experts) cap = c->n_experts;
    fprintf(stderr, "auto_cap: free=%.1fGB dense=%.1fGB budget=%.1fGB -> cap=%d experts/layer (%.1fGB)\n",
            free_gb, dense, budget, cap, per_layer_gb*cap);
    return cap;
}
static float *falloc(int64_t n){ float *p=malloc(n*sizeof(float)); if(!p){fprintf(stderr,"OOM %lld\n",(long long)n);exit(1);} return p; }
static int quant_bits; /* expert quantization bits, set in model_init/main */

/* ---------------- matmul ---------------- */
/* y[S,O] = x[S,I] @ W^T, W [O,I] row-major */
static void matmul(float *y, const float *x, const float *W, int S, int I, int O){
    #pragma omp parallel for schedule(static)
    for (int o=0;o<O;o++){
        const float *w=W+(int64_t)o*I;
        for (int s=0;s<S;s++){ const float *xs=x+(int64_t)s*I; float a=0.f;
            for (int i=0;i<I;i++) a+=xs[i]*w[i]; y[(int64_t)s*O+o]=a; }
    }
}
/* y[1,O] = x[1,I] @ W^T, W quantized int8 per-row + scale */
static void matmul_q(float *y, const float *x, const int8_t *q, const float *scale, int I, int O){
    #pragma omp parallel for schedule(static)
    for (int o=0;o<O;o++){
        const int8_t *w=q+(int64_t)o*I;
        float acc=0.f;
        for (int i=0;i<I;i++) acc+=(float)x[i]*(float)w[i];
        y[o]=acc*scale[o];
    }
}
static void quantize_rows(const float *w, int8_t *q, float *scale, int O, int I, int bits){
    int qmax=(1<<(bits-1))-1;
    #pragma omp parallel for schedule(static)
    for (int o=0;o<O;o++){
        const float *wr=w+(int64_t)o*I; float amax=0.f;
        for (int i=0;i<I;i++){ float a=fabsf(wr[i]); if(a>amax) amax=a; }
        float s=amax/qmax; if(s<1e-8f) s=1e-8f; scale[o]=s;
        int8_t *qr=q+(int64_t)o*I;
        for (int i=0;i<I;i++){ int v=(int)lrintf(wr[i]/s); if(v>qmax)v=qmax; if(v<-qmax-1)v=-qmax-1; qr[i]=(int8_t)v; }
    }
}
static void rmsnorm_row(float *out, const float *x, const float *w, int D, float eps){
    double ms=0; for (int i=0;i<D;i++) ms+=(double)x[i]*x[i];
    float r=1.f/sqrtf((float)(ms/D)+eps);
    for (int i=0;i<D;i++) out[i]=x[i]*r*w[i];
}
static void softmax_row(float *x, int n){
    float m=-1e30f; for(int i=0;i<n;i++) if(x[i]>m) m=x[i];
    float s=0; for(int i=0;i<n;i++){ x[i]=expf(x[i]-m); s+=x[i]; }
    for(int i=0;i<n;i++) x[i]/=s;
}

/* ---------------- load ---------------- */
static void load_cfg(Cfg *c, const char *snap){
    char path[2048]; snprintf(path,sizeof(path),"%s/config.json",snap);
    FILE *f=fopen(path,"rb"); if(!f){perror(path);exit(1);}
    fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
    char *buf=malloc(n+1); if(fread(buf,1,n,f)!=(size_t)n){} buf[n]=0; fclose(f);
    char *arena=NULL; jval *r=json_parse(buf,&arena);
    c->hidden     =(int)json_get(r,"hidden_size")->num;
    c->n_layers   =(int)json_get(r,"num_hidden_layers")->num;
    c->n_heads    =(int)json_get(r,"num_attention_heads")->num;
    c->n_kv_heads =(int)json_get(r,"num_key_value_heads")->num;
    c->n_experts  =(int)json_get(r,"num_experts")->num;
    c->topk       =(int)json_get(r,"num_experts_per_tok")->num;
    c->inter      =(int)json_get(r,"intermediate_size")->num;
    c->moe_inter  =(int)json_get(r,"moe_intermediate_size")->num;
    c->vocab      =(int)json_get(r,"vocab_size")->num;
    c->head_dim   = (json_get(r,"head_dim")!=NULL) ? (int)json_get(r,"head_dim")->num : c->hidden / c->n_heads;
    c->attn_dim   = c->n_heads * c->head_dim;   /* 64*128 = 8192 for Hy3 (NOT hidden_size) */
    c->first_dense=(int)json_get(r,"first_k_dense_replace")->num;
    jval *ns=json_get(r,"num_shared_experts"); c->n_shared = ns?(int)ns->num:1;
    jval *th=json_get(r,"rope_parameters");
    c->theta = th ? (float)json_get(th,"rope_theta")->num : 10000.f;
    c->eps   = (float)json_get(r,"rms_norm_eps")->num;
    jval *rs=json_get(r,"router_scaling_factor"); c->routed_scale = rs?(float)rs->num:1.f;
    jval *nt=json_get(r,"norm_topk_prob"); c->norm_topk = (nt&&nt->t==J_BOOL)?nt->boolean:0;
    jval *rn=json_get(r,"route_norm");     c->route_norm = (rn&&rn->t==J_BOOL)?rn->boolean:0;
    jval *eos=json_get(r,"eos_token_id");  c->eos_id = eos?(int)eos->num:120025;
    c->mtp_layer = c->n_layers; /* MTP block lives at index n_layers */
    free(buf); free(arena);
}
static float *load_t(Model *m, const char *name){
    int64_t n=st_numel(&m->S,name);
    if(n<0){ fprintf(stderr,"missing %s\n",name); exit(1); }
    float *p=falloc(n); st_read_f32(&m->S,name,p,0); return p;
}
static void model_init(Model *m, const char *snap, int cap, int bits){
    memset(m,0,sizeof(*m)); quant_bits=bits;
    load_cfg(&m->c,snap); st_init(&m->S,snap);
    Cfg *c=&m->c; double t0=now_s();
    m->embed     = load_t(m,"model.embed_tokens.weight");
    m->lm_head   = load_t(m,"lm_head.weight");
    m->final_norm= load_t(m,"model.norm.weight");
    m->L = calloc(c->n_layers,sizeof(Layer));
    char nm[256];
    for (int i=0;i<c->n_layers;i++){
        Layer *l=&m->L[i];
        l->is_moe = (i>=c->first_dense);
        #define LD(field,suffix) snprintf(nm,sizeof(nm),"model.layers.%d." suffix,i); l->field=load_t(m,nm)
        LD(in_ln,"input_layernorm.weight");
        LD(post_ln,"post_attention_layernorm.weight");
        LD(q,"self_attn.q_proj.weight"); LD(k,"self_attn.k_proj.weight");
        LD(v,"self_attn.v_proj.weight"); LD(o,"self_attn.o_proj.weight");
        LD(qn,"self_attn.q_norm.weight"); LD(kn,"self_attn.k_norm.weight");
        #undef LD
        if (l->is_moe){
            float *router_gate, *expert_bias;
            #define LD2(field,suffix) snprintf(nm,sizeof(nm),"model.layers.%d." suffix,i); field=load_t(m,nm)
            LD2(router_gate,"mlp.router.gate.weight");
            LD2(expert_bias,"mlp.expert_bias");
            #undef LD2
            l->router_gate=router_gate; l->expert_bias=expert_bias;
            /* shared expert: load f32 then quantize to int8 resident */
            {
                char sgn[256], sup[256], sdn[256];
                snprintf(sgn,sizeof(sgn),"model.layers.%d.mlp.shared_mlp.gate_proj.weight",i);
                snprintf(sup,sizeof(sup),"model.layers.%d.mlp.shared_mlp.up_proj.weight",i);
                snprintf(sdn,sizeof(sdn),"model.layers.%d.mlp.shared_mlp.down_proj.weight",i);
                float *sg=load_t(m,sgn);
                float *su=load_t(m,sup);
                float *sd=load_t(m,sdn);
                int I=c->moe_inter, D=c->hidden;
                l->sh_gq=malloc((int64_t)I*D); l->sh_gs=falloc(I);
                l->sh_uq=malloc((int64_t)I*D); l->sh_us=falloc(I);
                l->sh_dq=malloc((int64_t)D*I); l->sh_ds=falloc(D);
                quantize_rows(sg,l->sh_gq,l->sh_gs,I,D,bits);
                quantize_rows(su,l->sh_uq,l->sh_us,I,D,bits);
                quantize_rows(sd,l->sh_dq,l->sh_ds,D,I,bits);
                free(sg);free(su);free(sd);
            }
        } else {
            float *gate, *up, *down;
            #define LD3(field,suffix) snprintf(nm,sizeof(nm),"model.layers.%d." suffix,i); field=load_t(m,nm)
            LD3(gate,"mlp.gate_proj.weight"); LD3(up,"mlp.up_proj.weight"); LD3(down,"mlp.down_proj.weight");
            #undef LD3
            l->gate=gate; l->up=up; l->down=down;
        }
    }
    m->cache=calloc(c->n_layers,sizeof(LCache));
    for (int i=0;i<c->n_layers;i++){ m->cache[i].cap=cap; m->cache[i].slots=calloc(cap,sizeof(Slot)); }
    /* MTP head (lives at index == n_layers). Only load if present in the checkpoint. */
    char mtp[6][256];
    int ml=c->mtp_layer;
    snprintf(mtp[0],sizeof(mtp[0]),"model.layers.%d.enorm.weight",ml);
    snprintf(mtp[1],sizeof(mtp[1]),"model.layers.%d.hnorm.weight",ml);
    snprintf(mtp[2],sizeof(mtp[2]),"model.layers.%d.eh_proj.weight",ml);
    snprintf(mtp[3],sizeof(mtp[3]),"model.layers.%d.final_layernorm.weight",ml);
    if (st_has(&m->S, mtp[0])){
        m->mtp_enorm  = load_t(m, mtp[0]);
        m->mtp_hnorm  = load_t(m, mtp[1]);
        m->mtp_eh     = load_t(m, mtp[2]);
        m->mtp_final  = load_t(m, mtp[3]);
    } else {
        m->mtp_enorm=m->mtp_hnorm=m->mtp_eh=m->mtp_final=NULL;
    }
    m->dense_load_s=now_s()-t0;
}

static void load_expert_w(Model *m, const char *name, int8_t *q, float *scale, int O, int I, float *tmp){
    st_read_f32(&m->S,name,tmp,1);
    quantize_rows(tmp,q,scale,O,I,quant_bits);
}
static void expert_get(Model *m, int layer, int eid, Slot **out){
    LCache *lc=&m->cache[layer];
    for (int i=0;i<lc->n;i++) if(lc->slots[i].eid==eid){ m->hits++; lc->slots[i].used=++m->clock; *out=&lc->slots[i]; return; }
    m->miss++;
    Cfg *c=&m->c; int64_t ng=(int64_t)c->moe_inter*c->hidden, nd=(int64_t)c->hidden*c->moe_inter;
    Slot *s;
    if (lc->n<lc->cap){ s=&lc->slots[lc->n++]; s->g=malloc(ng); s->u=malloc(ng); s->d=malloc(nd);
        s->gs=falloc(c->moe_inter); s->us=falloc(c->moe_inter); s->ds=falloc(c->hidden); }
    else { int lru=0; for(int i=1;i<lc->n;i++) if(lc->slots[i].used<lc->slots[lru].used) lru=i; s=&lc->slots[lru]; }
    float *tmp=falloc(ng>nd?ng:nd); char nm[256];
    snprintf(nm,sizeof(nm),"model.layers.%d.mlp.experts.%d.gate_proj.weight",layer,eid); load_expert_w(m,nm,s->g,s->gs,c->moe_inter,c->hidden,tmp);
    snprintf(nm,sizeof(nm),"model.layers.%d.mlp.experts.%d.up_proj.weight", layer,eid); load_expert_w(m,nm,s->u,s->us,c->moe_inter,c->hidden,tmp);
    snprintf(nm,sizeof(nm),"model.layers.%d.mlp.experts.%d.down_proj.weight",layer,eid); load_expert_w(m,nm,s->d,s->ds,c->hidden,c->moe_inter,tmp);
    free(tmp); s->eid=eid; s->used=++m->clock; *out=s;
}
/* RoPE per head on head_dim vector at absolute position pos */
static void rope_head(float *x, int pos, const Cfg *c){
    int h=c->head_dim/2;
    for (int j=0;j<h;j++){
        float inv=powf(c->theta,-2.0f*j/c->head_dim);
        float ang=pos*inv, cs=cosf(ang), sn=sinf(ang);
        float a=x[j], b=x[j+h];
        x[j]=a*cs-b*sn; x[j+h]=b*cs+a*sn;
    }
}
static void attention(Model *m, Layer *l, int layer, float *x, int S, int pos_base, float *out){
    Cfg *c=&m->c; int H=c->n_heads, hd=c->head_dim, D=c->hidden, HK=c->n_kv_heads;
    int DA=c->attn_dim;            /* q/o projection width = H*hd (8192 for Hy3; may differ from D) */
    int kvD=HK*hd;  /* GQA: k/v hidden dim = n_kv_heads * head_dim (<= D) */
    float *q=falloc((int64_t)S*DA), *k=falloc((int64_t)S*kvD), *vv=falloc((int64_t)S*kvD);
    matmul(q,x,l->q,S,D,DA); matmul(k,x,l->k,S,D,kvD); matmul(vv,x,l->v,S,D,kvD);
    /* qk-norm per head (RMSNorm over head_dim) then RoPE per head */
    for (int s=0;s<S;s++){
        for (int hh=0;hh<H;hh++) rmsnorm_row(q+(int64_t)s*DA+hh*hd, q+(int64_t)s*DA+hh*hd, l->qn, hd, c->eps);
        for (int hh=0;hh<HK;hh++) rmsnorm_row(k+(int64_t)s*kvD+hh*hd, k+(int64_t)s*kvD+hh*hd, l->kn, hd, c->eps);
        int pos=pos_base+s;
        for (int hh=0;hh<H;hh++)  rope_head(q+(int64_t)s*DA+hh*hd, pos, c);
        for (int hh=0;hh<HK;hh++) rope_head(k+(int64_t)s*kvD+hh*hd, pos, c);
    }
    /* KV cache: grouped-query — kv head hh maps to q head group */
    for (int s=0;s<S;s++) for (int hh=0;hh<HK;hh++){
        int t=pos_base+s;
        memcpy(m->K[layer]+((int64_t)hh*m->max_t+t)*hd, k+(int64_t)s*kvD+hh*hd, hd*sizeof(float));
        memcpy(m->V[layer]+((int64_t)hh*m->max_t+t)*hd, vv+(int64_t)s*kvD+hh*hd, hd*sizeof(float));
    }
    int Tk=pos_base+S; float scale=1.f/sqrtf((float)hd);
    float *ctx=falloc((int64_t)S*DA);
    (void)Tk;
    int kvh_of[64];
    for (int hh=0;hh<H;hh++) kvh_of[hh]=hh/(H/HK);
    #pragma omp parallel for schedule(static)
    for (int hh=0;hh<H;hh++){
        int kvh=kvh_of[hh];
        float *sc = malloc((size_t)(pos_base+S)*sizeof(float));  /* per-thread; sized by seq len, not head_dim */
        for (int s=0;s<S;s++){
            int qpos=pos_base+s; const float *qv=q+(int64_t)s*DA+hh*hd;
            const float *Kbase=m->K[layer]+((int64_t)kvh*m->max_t)*hd;
            const float *Vbase=m->V[layer]+((int64_t)kvh*m->max_t)*hd;
            for (int t=0;t<=qpos;t++){ const float *kv=Kbase+(int64_t)t*hd; float acc=0;
                for (int dd=0;dd<hd;dd++) acc+=qv[dd]*kv[dd]; sc[t]=acc*scale; }
            softmax_row(sc,qpos+1);
            float *cx=ctx+(int64_t)s*DA+hh*hd; for(int dd=0;dd<hd;dd++) cx[dd]=0;
            for (int t=0;t<=qpos;t++){ const float *vrow=Vbase+(int64_t)t*hd; float a=sc[t];
                for (int dd=0;dd<hd;dd++) cx[dd]+=a*vrow[dd]; }
        }
        free(sc);
    }
    (void)Tk;
    /* o_proj: [D, DA] maps attn_dim (DA) -> hidden (D) */
    matmul(out,ctx,l->o,S,DA,D);
    free(q);free(k);free(vv);free(ctx);
}
/* dense MLP (SwiGLU) — used by the first `first_k_dense_replace` layers */
static void dense_mlp(Model *m, Layer *l, float *x, int S, float *out){
    int D=m->c.hidden, I=m->c.inter;
    float *h=falloc((int64_t)S*I); matmul(h,x,l->gate,S,D,I);
    float *u=falloc((int64_t)S*I); matmul(u,x,l->up,S,D,I);
    for (int i=0;i<(int64_t)S*I;i++){ float gv=h[i]; h[i]=(gv/(1.f+expf(-gv)))*u[i]; }
    matmul(out,h,l->down,S,I,D);
    free(h);free(u);
}
/* MoE forward on x[S,hidden] -> out[S,hidden] */
static void moe(Model *m, Layer *l, int layer, float *x, int S, float *out){
    Cfg *c=&m->c; int D=c->hidden, E=c->n_experts, K=c->topk, I=c->moe_inter;
    float *logits=falloc((int64_t)S*E);
    matmul(logits,x,l->router_gate,S,D,E);
    memset(out,0,(int64_t)S*D*sizeof(float));
    float *g=falloc(I), *u=falloc(I), *hh=falloc(D);
    for (int s=0;s<S;s++){
        float *pr=logits+(int64_t)s*E;
        /* DeepSeek-V3 router: sigmoid, then add expert_bias, then top-k,
         * then route_norm (softmax over selected), then * routed_scaling_factor. */
        for (int e=0;e<E;e++) pr[e]=1.f/(1.f+expf(-pr[e])) + l->expert_bias[e];
        /* top-K selection */
        int idx[64]; float val[64];
        for (int kk=0;kk<K;kk++){
            int best=-1; float bv=-1e30f;
            for (int e=0;e<E;e++){ int taken=0; for(int j=0;j<kk;j++) if(idx[j]==e){taken=1;break;}
                if(!taken && pr[e]>bv){ bv=pr[e]; best=e; } }
            idx[kk]=best; val[kk]=bv;
        }
        /* route_norm: softmax over the selected K scores */
        if (c->route_norm){ float mx=-1e30f; for(int kk=0;kk<K;kk++) if(val[kk]>mx) mx=val[kk];
            float sm=0; for(int kk=0;kk<K;kk++){ val[kk]=expf(val[kk]-mx); sm+=val[kk]; }
            for(int kk=0;kk<K;kk++) val[kk]/=sm; }
        /* norm_topk_prob: softmax over selected then *scaling */
        if (c->norm_topk){ float sm=0; for(int kk=0;kk<K;kk++) sm+=val[kk]; for(int kk=0;kk<K;kk++) val[kk]/=sm; }
        for (int kk=0;kk<K;kk++) val[kk]*=c->routed_scale;
        const float *xs=x+(int64_t)s*D;
        /* shared expert (int8 resident) */
        matmul_q(g,xs,l->sh_gq,l->sh_gs,D,I);
        matmul_q(u,xs,l->sh_uq,l->sh_us,D,I);
        for (int i=0;i<I;i++){ float gv=g[i]; g[i]=(gv/(1.f+expf(-gv)))*u[i]; }
        matmul_q(hh,g,l->sh_dq,l->sh_ds,I,D);
        for (int d=0;d<D;d++) out[(int64_t)s*D+d]+=hh[d];
        /* routed experts */
        for (int kk=0;kk<K;kk++){
            Slot *e; expert_get(m,layer,idx[kk],&e);
            matmul_q(g,xs,e->g,e->gs,D,I);
            matmul_q(u,xs,e->u,e->us,D,I);
            for (int i=0;i<I;i++){ float gv=g[i]; g[i]=(gv/(1.f+expf(-gv)))*u[i]; }
            matmul_q(hh,g,e->d,e->ds,I,D);
            float w=val[kk]; float *os=out+(int64_t)s*D;
            for (int d=0;d<D;d++) os[d]+=w*hh[d];
        }
    }
    free(logits);free(g);free(u);free(hh);
}

/* one decode step. ids[S] at pos_base. returns logits of last token (malloc'd).
 * If final_hidden_out != NULL, *final_hidden_out is set to a malloc'd copy of
 * the final pre-norm hidden of the last token (used by the MTP head). */
static float *step(Model *m, const int *ids, int S, int pos_base, float **final_hidden_out){
    Cfg *c=&m->c; int D=c->hidden;
    float *x=falloc((int64_t)S*D);
    for (int s=0;s<S;s++) memcpy(x+(int64_t)s*D, m->embed+(int64_t)ids[s]*D, D*sizeof(float));
    float *nrm=falloc((int64_t)S*D), *tmp=falloc((int64_t)S*D);
    for (int i=0;i<c->n_layers;i++){
        Layer *l=&m->L[i];
        for (int s=0;s<S;s++) rmsnorm_row(nrm+(int64_t)s*D, x+(int64_t)s*D, l->in_ln, D, c->eps);
        attention(m,l,i,nrm,S,pos_base,tmp);
        for (int64_t j=0;j<(int64_t)S*D;j++) x[j]+=tmp[j];
        for (int s=0;s<S;s++) rmsnorm_row(nrm+(int64_t)s*D, x+(int64_t)s*D, l->post_ln, D, c->eps);
        if (l->is_moe) moe(m,l,i,nrm,S,tmp);
        else dense_mlp(m,l,nrm,S,tmp);
        for (int64_t j=0;j<(int64_t)S*D;j++) x[j]+=tmp[j];
    }
    m->kv_len=pos_base+S;
    float *last=falloc(D);
    if (getenv("DEBUG")){
        fprintf(stderr,"[DBG] pre-final-norm hidden (last tok):");
        for (int d=0; d<(D<16?D:16); d++) fprintf(stderr," %.5f", x[(int64_t)(S-1)*D+d]);
        fprintf(stderr,"\n");
    }
    rmsnorm_row(last, x+(int64_t)(S-1)*D, m->final_norm, D, c->eps);
    float *logit=falloc(c->vocab);
    matmul(logit,last,m->lm_head,1,D,c->vocab);
    if (final_hidden_out){ *final_hidden_out = falloc(D); memcpy(*final_hidden_out, last, D*sizeof(float)); }
    free(x);free(nrm);free(tmp);free(last);
    return logit;
}

/* MTP head: given the final hidden of the main model + the embedding of the
 * token we are about to predict, produce a 2nd logits head used for
 * speculative drafting. Returns malloc'd vocab logits (or NULL if disabled). */
static float *mtp_step(Model *m, float *hidden_last, int next_tok_id){
    Cfg *c=&m->c; int D=c->hidden;
    /* h = hnorm(hidden_last); e = enorm(embed[next_tok_id]) */
    float *hn=falloc(D); rmsnorm_row(hn, hidden_last, m->mtp_hnorm, D, c->eps);
    float *en=falloc(D);
    { const float *emb=m->embed+(int64_t)next_tok_id*D;
      float *t=falloc(D); memcpy(t,emb,D*sizeof(float));
      rmsnorm_row(en,t,m->mtp_enorm,D,c->eps); free(t); }
    /* combined = eh_proj(concat(h, e)) */
    float *he=falloc(2*D); memcpy(he,hn,D*sizeof(float)); memcpy(he+D,en,D*sizeof(float));
    float *proj=falloc(D); matmul(proj,he,m->mtp_eh,1,2*D,D);
    float *fn=falloc(D); rmsnorm_row(fn,proj,m->mtp_final,D,c->eps);
    float *logit=falloc(c->vocab); matmul(logit,fn,m->lm_head,1,D,c->vocab);
    free(hn);free(en);free(he);free(proj);free(fn);
    return logit;
}

/* ---------------- protocol ----------------
 * stdin (one line per turn):  "<id> <id> ... <id>"  (decimal token ids), or
 *   "PROMPT <id> <id> ...\n"  followed by nothing else.
 * Actually we keep it dead simple: each input line is space-separated decimal
 * token ids = the FULL prompt. Engine runs prefill + `n_new` greedy decodes,
 * then prints the generated ids (one per line) and flushes. A line beginning
 * with "N " sets n_new for the next prompt. We use env vars for knobs instead.
 */
static int *read_prompt_ids(int *np_out){
    char *line=NULL; size_t cap=0; ssize_t n=getline(&line,&cap,stdin);
    if (n<0){ free(line); return NULL; }
    if (n>0 && line[n-1]=='\n') line[n-1]=0;
    int *ids=malloc(sizeof(int)*8); int np=0, capn=8;
    char *p=line;
    while (*p){
        while (*p==' '||*p=='\t') p++;
        if (!*p) break;
        int v=0; while(*p>='0'&&*p<='9'){ v=v*10+(*p-'0'); p++; }
        if (np>=capn){ capn*=2; ids=realloc(ids,sizeof(int)*capn); }
        ids[np++]=v;
        while (*p && *p!=' ' && *p!='\t') p++;
    }
    free(line);
    *np_out=np; return ids;
}

int main(int argc, char **argv){
    const char *snap=getenv("SNAP");
    if (!snap){ fprintf(stderr,"set SNAP=<model dir>\n"); return 1; }
    int cap = argc>1?atoi(argv[1]):0;
    int bits= argc>2?atoi(argv[2]):8;
    if (bits<2||bits>8){ fprintf(stderr,"expert quant_bits must be 2..8 (got %d)\n",bits); return 1; }
    quant_bits=bits;
    int n_new = getenv("N_NEW")?atoi(getenv("N_NEW")):32;
    int use_mtp = getenv("MTP")?atoi(getenv("MTP")):0;
    int do_warmup = getenv("WARMUP")?atoi(getenv("WARMUP")):0;  /* opt-in: forces a cold disk read */
    int greedy  = getenv("TEMP")?0:1; /* TEMP set -> sampling off path? keep greedy default */
    (void)greedy;

    /* Resolve cache size BEFORE loading: cheap config read + free-RAM probe. */
    Cfg tc; load_cfg(&tc, snap);
    if (cap<=0) cap = auto_cap(&tc);            /* 0 => auto-size to fit RAM */
    if (cap>tc.n_experts) cap = tc.n_experts;   /* never allocate > #experts */
    if (cap<1) cap = 1;

    printf("[RAM_PRELOAD]\n"); fflush(stdout);
    Model m; model_init(&m,snap,cap,bits);
    fprintf(stderr,"resident dense weights loaded in %.1fs | RSS %.2f GB\n", m.dense_load_s, rss_gb());
    fprintf(stderr,"Hy3: %d layers (%d dense), %d experts top-%d, vocab %d, expert@%d-bit, MTP=%s\n",
            m.c.n_layers, m.c.first_dense, m.c.n_experts, m.c.topk, m.c.vocab, bits,
            use_mtp?"on":"off");
    printf("[READY]\n"); fflush(stdout);

    if (do_warmup){
    /* Warmup (opt-in via WARMUP=1): one cheap forward pass over a short dummy
     * prompt so the routed experts of the first MoE layer get decoded + cached
     * BEFORE the first real request. NOTE: this forces a cold disk read of up
     * to `cap` experts/layer; on a slow disk it ADDS latency to the first token,
     * so it is off by default — the LRU fills naturally from real traffic. */
    {
        int warm_ids[8]={1,2,3,4,5,6,7,8};
        m.max_t = 8 + n_new;
        m.K=calloc(m.c.n_layers,sizeof(float*)); m.V=calloc(m.c.n_layers,sizeof(float*));
        for (int i=0;i<m.c.n_layers;i++){
            m.K[i]=falloc((int64_t)m.c.n_kv_heads*m.max_t*m.c.head_dim);
            m.V[i]=falloc((int64_t)m.c.n_kv_heads*m.max_t*m.c.head_dim);
        }
        float *lg=step(&m, warm_ids, 8, 0, NULL);
        free(lg);
        for (int i=0;i<m.c.n_layers;i++){ free(m.K[i]); free(m.V[i]); }
        free(m.K); free(m.V); m.K=NULL; m.V=NULL;
        fprintf(stderr, "warmup done | cache: %llu hits / %llu miss\n",
                (unsigned long long)m.hits, (unsigned long long)m.miss);
        fflush(stderr);
    }
    }   /* end do_warmup */

    int *prompt=NULL; int np=0;
    while ((prompt=read_prompt_ids(&np))!=NULL){
        if (np==0){ free(prompt); continue; }
        m.max_t=np+n_new;
        m.K=calloc(m.c.n_layers,sizeof(float*)); m.V=calloc(m.c.n_layers,sizeof(float*));
        for (int i=0;i<m.c.n_layers;i++){
            m.K[i]=falloc((int64_t)m.c.n_kv_heads*m.max_t*m.c.head_dim);
            m.V[i]=falloc((int64_t)m.c.n_kv_heads*m.max_t*m.c.head_dim);
        }
        float *logit=step(&m,prompt,np,0,NULL);
        int len=np; int *out=malloc(sizeof(int)*(np+n_new));
        for (int i=0;i<np;i++) out[i]=prompt[i];
        double t=now_s();
        float *final_hidden=NULL;
        for (int s=0;s<n_new;s++){
            int best=0; float bv=logit[0];
            for (int i=1;i<m.c.vocab;i++) if (logit[i]>bv){ bv=logit[i]; best=i; }
            /* Optional MTP verification. When enabled and the MTP head
             * independently predicts the same token, we note it as confirmed
             * (DeepSeek-style: MTP is trained to be consistent with the main
             * model, so agreement is a cheap correctness cross-check). */
            if (use_mtp && m.mtp_final && final_hidden && s < n_new-1){
                float *ml = mtp_step(&m, final_hidden, best);
                if (ml){
                    int mb=0; float mbv=ml[0];
                    for (int i=1;i<m.c.vocab;i++) if (ml[i]>mbv){ mbv=ml[i]; mb=i; }
                    free(ml);
                    if (mb==best) fprintf(stderr, "[mtp] confirmed %d\n", best);
                }
            }
            free(logit);
            out[len++]=best;
            if (best==m.c.eos_id){ /* emit and stop */ break; }
            if (s==n_new-1) break;
            int one=best; logit=step(&m,&one,1,len-1,&final_hidden);
        }
        free(final_hidden);
        double dt=now_s()-t;
        fprintf(stderr, "[turn] cache: %llu hits / %llu miss (hit-rate %.1f%%)\n",
                (unsigned long long)m.hits, (unsigned long long)m.miss,
                (m.hits+m.miss)? 100.0*m.hits/(m.hits+m.miss) : 100.0);
        /* output: generated ids only, one per line */
        for (int i=np;i<len;i++) printf("%d\n",out[i]);
        printf("[DONE %.2f tok/s]\n", (len-np)/dt);
        fflush(stdout);
        /* free kv + out for next turn */
        for (int i=0;i<m.c.n_layers;i++){ free(m.K[i]); free(m.V[i]); }
        free(m.K); free(m.V); m.K=NULL; m.V=NULL;
        free(out); free(prompt);
    }
    return 0;
}
