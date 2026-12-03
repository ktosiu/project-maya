// tests/ds4_prefix_replay_find_test.cpp: PrefixReplay::find - the longest stored prefix a prompt begins with, found
// in one pass over the prompt; a key whose block the store gave up is dropped; a prompt no key matches is counted.
//
//     g++ -std=c++20 -O2 -Wall -Wextra -Isrc/ds4 tests/ds4_prefix_replay_find_test.cpp -o /tmp/ds4_find_test
//     /tmp/ds4_find_test
#include "ds4_prefix_replay.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace maya::ds4;

static std::string read(const std::string& p) {
    std::ifstream in(p);
    return std::string((std::istreambuf_iterator<char>(in)), {});
}

static KvBlockState block(const std::vector<int32_t>& tokens, uint32_t end, size_t pad) {
    KvBlockState s;
    s.header.end_token = end;
    s.tokens.assign(tokens.begin(), tokens.begin() + end);
    s.slot.assign(pad, 1);
    return s;
}

int main() {
    const std::string stats = "/tmp/ds4-kv-find-test-stats";
    setenv("DS4_KV_STATS_FILE", stats.c_str(), 1);
    unsetenv("DS4_KV_REPLAY_FAULT");
    unsetenv("DS4_KV_REPLAY_FAULT_FILE");
    unsetenv("DS4_KV_LOG");
    const std::vector<int32_t> toks = {1, 2, 3, 4, 5, 6, 7, 8};
    const auto key = [&](uint32_t end) { return PrefixReplayKey{prefix_hash(toks, end), end}; };
    const auto first = [&](size_t n) { return std::vector<int>(toks.begin(), toks.begin() + (long) n); };
    PrefixReplayKey k;

    {   // the longest stored prefix the prompt begins with
        PrefixReplay p(1 << 20);
        assert(p.keep(key(2), block(toks, 2, 100)));
        assert(p.keep(key(6), block(toks, 6, 100)));
        assert(p.keep(key(4), block(toks, 4, 100)));
        assert(p.size() == 3 && p.keys() == 3);
        assert(p.find(first(8), k) && k.end_token == 6);
        std::vector<int> prompt = first(8);
        prompt[5] = 99;                                    // it parts with the tokens between 4 and 6
        assert(p.find(prompt, k) && k.end_token == 4);
        prompt[2] = 99;                                    // ... and between 2 and 4
        assert(p.find(prompt, k) && k.end_token == 2);
        assert(p.find(first(5), k) && k.end_token == 4);   // a key at 6 would leave nothing to read after it
        assert(!p.find(std::vector<int>{9, 9, 9, 9, 9, 9, 9, 9}, k));
        assert(!p.find(first(1), k));                      // every key is past the prompt's end
        const std::string s = read(stats);
        assert(s.find("\"find_misses\":2") != std::string::npos);
        assert(s.find("\"entries\":3,\"keys\":3") != std::string::npos);
        assert(s.find("\"hits\":0") != std::string::npos);
    }

    {   // a key whose block the store gave up is dropped, and is no candidate after that
        PrefixReplay p(250);                               // two blocks of these sizes at most
        assert(p.keep(key(2), block(toks, 2, 100)));
        assert(p.keep(key(4), block(toks, 4, 100)));
        assert(p.keep(key(6), block(toks, 6, 100)));
        assert(p.keys() == 3 && p.size() == 2);            // the block of 2 gave way; nobody looked yet
        assert(p.find(first(8), k) && k.end_token == 6);
        assert(p.keys() == 2);
        assert(!p.find(first(3), k));                      // the key of 2 is gone: nothing to try
        assert(p.find(first(5), k) && k.end_token == 4);
    }

    {   // one pass over the prompt: the answer of hashing every key's prefix from the start, keys in any order
        const std::vector<PrefixReplayKey> keys{key(7), key(3), key(5)};
        std::vector<PrefixReplayKey> stale;
        assert(PrefixReplay::find_in(first(8), keys, [](const PrefixReplayKey&) { return true; }, k, stale));
        assert(k.end_token == 7 && stale.empty());
        uint32_t calls = 0;
        assert(PrefixReplay::find_in(first(8), keys,
                                    [&](const PrefixReplayKey& q) { ++calls; return q.end_token != 3; }, k, stale));
        assert(k.end_token == 7 && calls == 3 && stale.size() == 1 && stale[0].end_token == 3);
        std::vector<int> prompt = first(6);
        prompt[4] = 99;                                    // 5 and 7 are out, 3 is kept out: nothing
        stale.clear();
        assert(!PrefixReplay::find_in(prompt, keys, [&](const PrefixReplayKey& q) { return q.end_token != 3; }, k,
                                     stale));
        assert(stale.size() == 1 && stale[0].end_token == 3);
    }

    {   // a block too big for the store is not kept, and its key is not remembered
        PrefixReplay p(10);
        assert(!p.keep(key(2), block(toks, 2, 100)));
        assert(p.keys() == 0 && p.size() == 0);
        assert(!p.find(first(8), k));
    }

    {   // re-storing an existing key overwrites the block without appending duplicate keys
        PrefixReplay p(1 << 20);
        assert(p.keep(key(4), block(toks, 4, 100)));
        assert(p.keep(key(4), block(toks, 4, 100)));
        assert(p.keep(key(4), block(toks, 4, 100)));
        assert(p.size() == 1 && p.keys() == 1);
        assert(p.find(first(8), k) && k.end_token == 4);
    }

    std::printf("prefix replay find: ok\n");
    return 0;
}
