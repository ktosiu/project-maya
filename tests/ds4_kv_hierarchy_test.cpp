#include "ds4_kv_state.hpp"
#include "ds4_kv_codec.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

using namespace maya::ds4;

static std::vector<uint8_t> make_fake_slot(const SlotLayout& lay, const std::vector<int32_t>& toks,
                                           uint32_t seed_salt) {
    const std::string id = "maya-ds4-session-2 test-model";
    std::vector<uint8_t> out;
    auto put = [&](const void* src, size_t n) {
        const size_t at = out.size();
        out.resize(at + n);
        if (n > 0) std::memcpy(out.data() + at, src, n);
    };
    auto put64 = [&](uint64_t v) { put(&v, 8); };
    put64(kSlotBlobMagic);
    put64(id.size());
    put(id.data(), id.size());
    put64(toks.size());
    put(toks.data(), toks.size() * 4);
    put64(0);
    for (uint32_t i = 0; i < lay.n_layers; ++i) {
        uint64_t wb = 256;
        put64(wb);
        std::vector<uint8_t> w(wb, (uint8_t) ((i + seed_salt) & 0xff));
        put(w.data(), wb);
        uint64_t cn = (i % 2 == 0) ? 16 : 0;
        put64(cn);
        if (cn > 0) {
            std::vector<uint8_t> c(cn * 8, (uint8_t) ((i * 3 + seed_salt) & 0xff));
            put(c.data(), c.size());
        }
    }
    for (uint32_t s = 0; s < lay.n_srcs; ++s) {
        const uint64_t rows = toks.size() / 2;
        put64(rows);
        std::vector<uint8_t> ckv((size_t) rows * lay.ckv_rb);
        std::vector<uint8_t> ik((size_t) rows * lay.ik_rb);
        for (uint64_t r = 0; r < rows; ++r) {
            const uint8_t pat = (uint8_t) ((r * 13 + s * 7 + (toks[(size_t) r * 2] & 15)) & 0x3f);
            std::memset(ckv.data() + (size_t) r * lay.ckv_rb, pat, lay.ckv_rb);
            ckv[(size_t) r * lay.ckv_rb] = (uint8_t) (r & 0xff);
            std::memset(ik.data() + (size_t) r * lay.ik_rb, pat ^ 0x15, lay.ik_rb);
            ik[(size_t) r * lay.ik_rb] = (uint8_t) ((r + s) & 0xff);
        }
        put(ckv.data(), ckv.size());
        put(ik.data(), ik.size());
    }
    put64(0);
    put64(kSlotBlobMagic);
    return out;
}

int main() {
    assert(Lz4Api::get().ok && "liblz4.so.1 must load on Linux");
    const SlotLayout lay{40, 4, 288, 80};

    std::vector<int32_t> t1(1024), t2(2048), t3(3072);
    for (int i = 0; i < 3072; ++i) {
        int v = 1000 + (i * 37) % 50000;
        if (i < 1024) t1[i] = v;
        if (i < 2048) t2[i] = v;
        t3[i] = v;
    }
    auto s1 = make_fake_slot(lay, t1, 1);
    auto s2 = make_fake_slot(lay, t2, 2);
    auto s3 = make_fake_slot(lay, t3, 3);

    const std::string l2dir = "/tmp/ds4-kv-hierarchy-test-l2";
    std::error_code ec;
    std::filesystem::remove_all(l2dir, ec);

    const uint64_t k1 = 0x1111, k2 = 0x2222, k3 = 0x3333;
    {
        KvBlockStateStore st(10ull << 20);
        st.set_slot_layout(lay);
        st.configure_l2(l2dir, 64ull << 20, true);

        KvBlockState b1; b1.header.end_token = 1024; b1.tokens = t1; b1.slot = s1;
        KvBlockState b2; b2.header.end_token = 2048; b2.tokens = t2; b2.slot = s2;
        KvBlockState b3; b3.header.end_token = 3072; b3.tokens = t3; b3.slot = s3;

        assert(st.put(k1, std::move(b1), 0, 0xaaa1));
        assert(st.put(k2, std::move(b2), k1, 0xaaa2));
        assert(st.put(k3, std::move(b3), k2, 0xaaa3));
        assert(st.delta_entries() == 2);
        assert(st.used() < st.raw_used() / 5);

        std::vector<uint8_t> r1, r2, r3;
        assert(st.materialize_slot(k1, r1) && r1 == s1);
        assert(st.materialize_slot(k2, r2) && r2 == s2);
        assert(st.materialize_slot(k3, r3) && r3 == s3);
        std::printf("test #43+#45 LZ4+delta exactness: OK (raw=%zu B -> packed=%zu B, ratio=%.1fx, deltas=%zu)\n",
                    st.raw_used(), st.used(), (double) st.raw_used() / (double) st.used(), st.delta_entries());

        assert(st.is_pinned(k1));
        assert(st.is_pinned(k2));
        assert(!st.is_pinned(k3));
    }

    // #41: Simulated engine restart!
    {
        KvBlockStateStore st2(10ull << 20);
        st2.set_slot_layout(lay);
        st2.configure_l2(l2dir, 64ull << 20, true);
        assert(st2.size() == 0);
        assert(st2.l2_size() == 3);
        assert(st2.has(k3));
        std::vector<uint8_t> r3_reload;
        assert(st2.materialize_slot(k3, r3_reload));
        assert(r3_reload == s3);
        assert(st2.l2_hits() >= 3);
        std::printf("test #41 NVMe L2 restart reload (2-hop delta chain): OK (l2_hits=%zu, bytes=%zu)\n",
                    st2.l2_hits(), r3_reload.size());
    }

    // #42: Explicit eviction order test (stale leaf evicted BEFORE pinned root!)
    {
        KvBlockStateStore st3(20000);
        auto make_raw = [](uint32_t end, size_t sz, uint8_t v) {
            KvBlockState b;
            b.header.end_token = end;
            b.tokens.assign(end, 42);
            b.slot.resize(sz);
            uint64_t x = 0x9e3779b97f4a7c15ull ^ (uint64_t) v * 0xbf58476d1ce4e5b9ull;
            for (size_t i = 0; i < sz; ++i) { x ^= x >> 12; x ^= x << 25; x ^= x >> 27; b.slot[i] = (uint8_t) (x * 0x2545F4914F6CDD1Dull >> 56); }
            return b;
        };
        assert(st3.put(10, make_raw(10, 8000, 1), 0, 10));
        st3.pin(10);
        assert(st3.put(20, make_raw(20, 8000, 2), 10, 20));
        assert(st3.put(30, make_raw(30, 8000, 3), 10, 30));
        assert(st3.has_ram(10));
        assert(!st3.has_ram(20));
        assert(st3.has_ram(30));
        std::printf("test #42 Radix active-session pinning & leaf-first eviction: OK\n");
    }

    std::filesystem::remove_all(l2dir, ec);
    std::printf("ALL KV HIERARCHY TESTS (#41, #42, #43, #45): PASS\n");
    return 0;
}
