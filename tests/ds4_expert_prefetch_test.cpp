#include "ds4/ds4_expert_prefetch.hpp"
#include <cassert>
#include <cstdio>
int main(){
    setenv("DS4_EXPERT_PREFETCH","1",1);
    auto& p = maya::ds4::expert_prefetch();
    const int e[3]={4,9,2}; p.observe(123, 3, e, 3);
    auto v=p.plan(123,3,2); assert(v.size()==2 && v[0]==4 && v[1]==9);
    assert(p.plan(999,3,2).empty());
    std::puts("expert prefetch planner: ok"); return 0;
}
