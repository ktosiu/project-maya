#include "ds4_engram_io.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

using namespace maya::ds4;

int main() {
    const size_t row_b = 132;
    const std::string hot_path = "/tmp/ds4-engram-hot-test.bin";
    std::error_code ec;
    std::filesystem::remove(hot_path, ec);

    {
        EgRowCache c;
        c.init(1024, row_b, 256);   // 1024 clock slots + 256 pinned hot slots
        // Insert 100 hot coding bigrams and hit each 3 times -> promoted to pinned L0!
        for (uint64_t k = 1; k <= 100; ++k) {
            uint8_t* p = c.put(k);
            assert(p != nullptr);
            std::memset(p, (int) (k & 0xff), row_b);
            for (int h = 0; h < 3; ++h) assert(c.find(k) != nullptr);
        }
        assert(c.hot_size() == 100);

        // Now flood the clock cache with 10,000 one-shot long-prompt rows (10x clock capacity!)
        for (uint64_t k = 10000; k < 20000; ++k) {
            uint8_t* p = c.put(k);
            assert(p != nullptr);
            std::memset(p, 0xaa, row_b);
        }

        // Verify ALL 100 hot bigrams SURVIVED the 10x scan flood with exact bytes!
        for (uint64_t k = 1; k <= 100; ++k) {
            const uint8_t* p = c.find(k);
            assert(p != nullptr);
            assert(p[0] == (uint8_t) (k & 0xff) && p[row_b - 1] == (uint8_t) (k & 0xff));
        }
        assert(c.hot_hits() >= 100);
        const size_t saved = c.save_hot(hot_path);
        assert(saved == 100);
        std::printf("test #63 scan-immune pinned hot L0 tier: OK (hot=%zu, hot_hits=%zu, saved=%zu)\n",
                    c.hot_size(), c.hot_hits(), saved);
    }

    // Restart simulation: reload from hot_path into fresh empty cache!
    {
        EgRowCache c2;
        c2.init(1024, row_b, 256);
        const size_t loaded = c2.load_hot(hot_path);
        assert(loaded == 100);
        for (uint64_t k = 1; k <= 100; ++k) {
            const uint8_t* p = c2.find(k);
            assert(p != nullptr && p[0] == (uint8_t) (k & 0xff));
        }
        std::printf("test #63 hot-bigram persistence across restart: OK (loaded=%zu)\n", loaded);
    }

    std::filesystem::remove(hot_path, ec);
    return 0;
}
