#include "ds4_prefix_replay.hpp"

#include <cassert>
#include <cstdio>

using namespace maya::ds4;

int main() {
    KvBlockState s;
    s.header.end_token = 3;
    s.tokens = {10, 20, 30};
    PrefixReplayKey k{prefix_hash(s.tokens, 3), 3};
    assert(PrefixReplay::matches(s, k));

    PrefixReplayKey wrong_end{prefix_hash(s.tokens, 2), 2};
    assert(!PrefixReplay::matches(s, wrong_end));

    PrefixReplayKey wrong_hash{k.prefix_hash ^ 1ull, 3};
    assert(!PrefixReplay::matches(s, wrong_hash));

    s.tokens.resize(2);
    assert(!PrefixReplay::matches(s, k));

    std::printf("prefix replay key: ok\n");
    return 0;
}
