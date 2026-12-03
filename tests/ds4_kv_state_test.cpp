#include "ds4/ds4_kv_state.hpp"
#include <cassert>
#include <cstdio>
int main(){
    maya::ds4::KvBlockStateStore s(64);
    maya::ds4::KvBlockState a; a.header.end_token=4; a.kv.window={1,2}; a.hidden.push_back({0,0,{1,2,3}});
    assert(s.put(1,a)); assert(s.get(1)); assert(s.size()==1);
    maya::ds4::KvBlockState b=a; assert(s.put(2,b)); assert(s.size()==2);
    assert(s.used()==2*(2 + 3*sizeof(float)));
    std::puts("kv block state store: ok"); return 0;
}
