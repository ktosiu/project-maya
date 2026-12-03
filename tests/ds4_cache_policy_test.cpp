#include "ds4/ds4_cache_policy.hpp"
#include "ds4/ds4_dspark_ctx.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
int main(){
    setenv("DS4_CACHE_POLICY","recent",1);
    assert(maya::ds4::cache_admit(9.0f, 6.5f, 4, 1.25f, 1.0f));
    assert(!maya::ds4::cache_admit(9.0f, 8.5f, 1, 1.25f, 1.0f));
    setenv("MAYA_DS4_DSPARK_CTX","1",1);
    assert(maya::ds4::dspark_context_cut(0.5f, 131072) > 0.5f);
    assert(maya::ds4::dspark_context_cut(0.5f, 100) >= 0.5f);
    std::puts("cache policy tests: ok"); return 0;
}
