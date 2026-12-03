#include "ds4/ds4_kv_hidden.hpp"
#include <cassert>
#include <cstdio>
int main(){
    maya::ds4::HiddenStore s(16);
    maya::ds4::TokenHidden a; a.pos=3; a.layer=7; a.h={1,2}; assert(s.put(a));
    auto* p=s.get(3,7); assert(p && p->h.size()==2 && p->h[1]==2);
    maya::ds4::TokenHidden b; b.pos=4; b.layer=7; b.h={3,4}; assert(s.put(b));
    assert(s.size()==2 && s.used()==16);
    std::puts("kv hidden store: ok"); return 0;
}
