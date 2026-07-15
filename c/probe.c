#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include "st.h"
int main(int argc, char**argv){
    shards S; st_init(&S, argv[1]);
    const char *name = argc>2?argv[2]:"model.embed_tokens.weight";
    int64_t n = st_numel(&S, name);
    printf("numel=%lld\n", (long long)n);
    float *buf = malloc(n*sizeof(float));
    st_read_f32(&S, name, buf, 0);
    for (int i=0;i<6;i++) printf("%.6f ", buf[i]);
    printf("\n");
    return 0;
}
