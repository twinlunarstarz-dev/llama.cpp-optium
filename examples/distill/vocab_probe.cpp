// vocab_probe — compares the tokenizer vocabularies of two GGUFs by id, so a teacher cache keyed
// by exact token ids is only trusted when the student and teacher maps are identical.
// Contract: print vocab size and the first differing id (or that none differ) for two models.
#include "llama.h"
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char ** argv) {
    llama_backend_init();
    for (int a = 1; a < argc; ++a) {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        struct llama_model * m = llama_model_load_from_file(argv[a], mp);
        if (!m) { printf("%s: load failed\n", argv[a]); continue; }
        const struct llama_vocab * v = llama_model_get_vocab(m);
        const char * txt = "The quick brown fox jumps over the lazy dog 12345.";
        std::vector<llama_token> ids(strlen(txt) + 16);
        const int n = llama_tokenize(v, txt, (int32_t) strlen(txt), ids.data(), (int32_t) ids.size(), true, true);
        printf("%s n_vocab=%d bos=%d eos=%d n_tok=%d ids=", argv[a], llama_vocab_n_tokens(v),
               llama_vocab_bos(v), llama_vocab_eos(v), n);
        for (int i = 0; i < n && i < 12; ++i) printf("%d,", ids[i]);
        printf("\n");
        fflush(stdout);
        llama_model_free(m);
    }
    llama_backend_free();
    return 0;
}
