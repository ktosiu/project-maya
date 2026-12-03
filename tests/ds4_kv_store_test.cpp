#include "ds4/ds4_kv_store.hpp"
#include <cassert>
#include <cstdio>
int main(){
    maya::ds4::KvBlockStore s(6);
    maya::ds4::KvBlock a; a.window={1,2,3,4}; a.header.start_token=0; a.header.end_token=4;
    assert(s.put(1,a)); assert(s.get(1)); assert(s.used()==4);
    maya::ds4::KvBlock b; b.window={1,2,3,4}; assert(s.put(2,b)); assert(s.size()==1); assert(!s.get(1)); assert(s.get(2));
    std::puts("kv block store: ok"); return 0;
}
