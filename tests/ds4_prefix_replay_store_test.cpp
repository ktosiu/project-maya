#include "ds4_kv_state.hpp"

#include <cassert>
#include <cstdio>

using namespace maya::ds4;

static KvBlockState make_state(uint32_t end, size_t payload) {
    KvBlockState s;
    s.header.end_token = end;
    s.header.start_token = 0;
    s.tokens.assign(end, 7);
    s.kv.window.assign(payload, 1);
    return s;
}

int main() {
    {
        KvBlockStateStore store(400);
        KvBlockState a = make_state(2, 100);   // 108 bytes
        assert(store.put(1, std::move(a)));
        assert(store.get(1) != nullptr);
        assert(store.used() == 108);
    }
    {
        KvBlockStateStore store(250);
        assert(store.put(1, make_state(2, 100)));   // 108
        assert(store.put(2, make_state(2, 100)));   // 216
        assert(store.get(1) != nullptr);
        assert(store.get(2) != nullptr);
        assert(store.put(3, make_state(2, 100)));   // evicts the LRU key, 1
        assert(store.get(1) == nullptr);   // least recently used
        assert(store.get(2) != nullptr);
        assert(store.get(3) != nullptr);
        assert(store.used() == 216);
    }
    {
        KvBlockStateStore store(10);
        assert(!store.put(1, make_state(100, 100)));
        assert(store.used() == 0);
        assert(store.size() == 0);
    }
    {
        KvBlockStateStore store(4ull << 30);
        KvBlockState big = make_state(262136, 3u << 20);
        assert(store.put(262136, std::move(big)));
        assert(store.used() > 262136u * 4);
        assert(store.get(262136) != nullptr);
    }
    std::printf("prefix replay store: ok\n");
    return 0;
}
