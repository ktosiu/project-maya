#include "ds4_prefix_replay.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

using namespace maya::ds4;

int main() {
    setenv("DS4_KV_STATS_FILE", "/tmp/ds4-kv-stats-test", 1);
    PrefixReplay p(1024);
    p.note(PrefixReplayResult::Hit);
    p.note(PrefixReplayResult::Miss);
    p.note(PrefixReplayResult::RejectedBusy);
    std::ifstream in("/tmp/ds4-kv-stats-test");
    std::string s((std::istreambuf_iterator<char>(in)), {});
    assert(s.find("\"hits\":1") != std::string::npos);
    assert(s.find("\"misses\":1") != std::string::npos);
    assert(s.find("\"rejected\":1") != std::string::npos);
    std::printf("prefix replay stats: ok\n");
    return 0;
}
