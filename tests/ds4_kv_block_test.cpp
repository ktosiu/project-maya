#include "ds4/ds4_kv_block.hpp"
#include <cassert>
#include <cstdio>
int main(){
    maya::ds4::KvBlockHeader a{1,2,100,200,11,22,40,0}, b=a;
    assert(maya::ds4::kv_block_safe(a,b));
    b.context_hash=23; assert(!maya::ds4::kv_block_safe(a,b));
    b=a; b.token_hash=12; assert(!maya::ds4::kv_block_safe(a,b));
    const char x[]="abc"; assert(maya::ds4::kv_hash64(x,3)!=maya::ds4::kv_hash64(x,2));
    std::puts("kv block metadata: ok"); return 0;
}
