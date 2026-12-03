#include "ds4_prefix_replay.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>

using namespace maya::ds4;

int main() {
    PrefixReplayResult r;
    std::string e;
    unsetenv("DS4_KV_REPLAY_FAULT");
    assert(!PrefixReplay::injected(r, e));

    setenv("DS4_KV_REPLAY_FAULT", "miss", 1);
    assert(PrefixReplay::injected(r, e) && r == PrefixReplayResult::Miss);

    setenv("DS4_KV_REPLAY_FAULT", "hash", 1);
    assert(PrefixReplay::injected(r, e) && r == PrefixReplayResult::RejectedMismatch);

    setenv("DS4_KV_REPLAY_FAULT", "busy", 1);
    assert(PrefixReplay::injected(r, e) && r == PrefixReplayResult::RejectedBusy);

    setenv("DS4_KV_REPLAY_FAULT", "restore", 1);
    assert(PrefixReplay::injected(r, e) && r == PrefixReplayResult::RejectedError);

    setenv("DS4_KV_REPLAY_FAULT", "store_full", 1);
    assert(!PrefixReplay::injected(r, e));

    std::printf("prefix replay faults: ok\n");
    return 0;
}
