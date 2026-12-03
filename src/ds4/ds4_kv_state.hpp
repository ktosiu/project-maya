#pragma once

#include "ds4_kv_block.hpp"
#include "ds4_kv_codec.hpp"
#include "ds4_kv_hidden.hpp"
#include "ds4_kv_store.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace maya::ds4 {

// A block checkpoint: KV payload plus the per-token hidden states that produced
// it. Hidden states are needed only for a changed-middle replay.
struct KvBlockState {
    KvBlockHeader header;
    std::vector<int32_t> tokens;
    KvBlock kv;
    std::vector<TokenHidden> hidden;
    std::vector<uint8_t> slot;          // uncompressed full slot_save snapshot (when uncompressed)
    std::vector<uint8_t> slot_packed;   // #43/#45: LZ4-compressed (and optionally DS4DLTA1 delta) slot payload
    size_t slot_raw_bytes = 0;          // uncompressed full DS4SLOT2 byte count
    uint64_t parent_key = 0;            // #42/#45: ancestor key in radix tree (0 = root)
    uint32_t parent_end = 0;            // #45: ancestor end_token
    bool is_delta = false;              // #45: true if slot_packed (or slot) holds a DS4DLTA1 delta
    bool is_lz4 = false;                // #43: true if slot_packed is DS4LZ4-compressed
};

// On-disk NVMe L2 record metadata (#41)
struct KvL2Meta {
    uint64_t key = 0;
    uint64_t prefix_hash = 0;
    uint32_t end_token = 0;
    uint64_t parent_key = 0;
    uint32_t parent_end = 0;
    uint64_t slot_raw_bytes = 0;
    uint64_t file_bytes = 0;
    uint8_t flags = 0;   // bit 0: is_lz4, bit 1: is_delta
    std::string path;
};

inline constexpr uint64_t kKvL2Magic = 0x01324c564b345344ull;   // "DS4KVL2\x01"

class KvBlockStateStore {
public:
    explicit KvBlockStateStore(size_t budget_bytes = 0) : budget_(budget_bytes) {
        init_l2_from_env();
    }

    void set_slot_layout(const SlotLayout& lay) { layout_ = lay; }
    const SlotLayout& slot_layout() const { return layout_; }

    // Configure NVMe L2 directory and byte budget explicitly (also auto-read from DS4_KV_L2_DIR / DS4_KV_L2_GB).
    void configure_l2(const std::string& dir, size_t budget_bytes, bool persist_all = true) {
        l2_dir_ = dir;
        l2_budget_ = budget_bytes;
        l2_persist_all_ = persist_all;
        if (!l2_dir_.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(l2_dir_, ec);
            scan_l2();
        }
    }

    // Reload surviving L2 metadata after engine restart (#41).
    std::vector<KvL2Meta> l2_entries_meta() const {
        std::vector<KvL2Meta> out;
        out.reserve(l2_.size());
        for (const auto& kv : l2_) out.push_back(kv.second);
        return out;
    }

    // Explicit active-session pinning (#42)
    void pin(uint64_t key) {
        auto it = map_.find(key);
        if (it != map_.end()) it->second.pinned = true;
        pinned_keys_.insert(key);
    }
    void unpin(uint64_t key) {
        auto it = map_.find(key);
        if (it != map_.end()) it->second.pinned = false;
        pinned_keys_.erase(key);
    }
    bool is_pinned(uint64_t key) const {
        if (pinned_keys_.count(key)) return true;
        auto it = map_.find(key);
        if (it == map_.end()) return false;
        return it->second.pinned || (radix_auto_pin_ && (!it->second.children.empty() || it->second.hits >= 2));
    }

    bool put(uint64_t key, KvBlockState state, uint64_t parent_key = 0, uint64_t prefix_hash_val = 0) {
        // Compute raw size before packing
        const size_t raw_slot_len = state.slot.size();
        if (raw_slot_len > 0) state.slot_raw_bytes = raw_slot_len;

        // #45: Try incremental delta against parent_key if enabled, layout valid, and parent slot can be materialized
        std::vector<uint8_t> work_slot;
        bool encoded_delta = false;
        if (parent_key != 0 && parent_key != key && raw_slot_len > 0 && kv_delta_enabled() && layout_.valid() &&
            has(parent_key)) {
            // Bound delta chain depth (<= 8 hops) so restore stays fast (<150 ms)
            if (delta_depth(parent_key) < 8) {
                std::vector<uint8_t> parent_raw;
                if (materialize_slot(parent_key, parent_raw) && !parent_raw.empty()) {
                    if (slot_delta_encode(parent_raw.data(), parent_raw.size(),
                                          state.slot.data(), state.slot.size(),
                                          layout_, parent_key, work_slot) &&
                        work_slot.size() < state.slot.size()) {
                        encoded_delta = true;
                        state.parent_key = parent_key;
                        if (auto pit = map_.find(parent_key); pit != map_.end())
                            state.parent_end = (uint32_t) pit->second.state.header.end_token;
                        else if (auto lit = l2_.find(parent_key); lit != l2_.end())
                            state.parent_end = lit->second.end_token;
                        state.is_delta = true;
                    }
                }
            }
        }
        if (!encoded_delta && parent_key != 0 && parent_key != key) {
            state.parent_key = parent_key;
        }

        // #43: Compress slot (or delta) with LZ4 if enabled
        const uint8_t* payload_src = encoded_delta ? work_slot.data() : state.slot.data();
        const size_t payload_len = encoded_delta ? work_slot.size() : state.slot.size();
        if (payload_len >= 16384 && kv_compress_enabled()) {
            std::vector<uint8_t> comp;
            if (lz4_compress_buf(payload_src, payload_len, comp) && comp.size() < payload_len) {
                state.slot_packed = std::move(comp);
                state.is_lz4 = true;
                state.slot.clear();
                state.slot.shrink_to_fit();
            } else if (encoded_delta) {
                state.slot_packed = std::move(work_slot);
                state.is_lz4 = false;
                state.slot.clear();
                state.slot.shrink_to_fit();
            }
        } else if (encoded_delta) {
            state.slot_packed = std::move(work_slot);
            state.is_lz4 = false;
            state.slot.clear();
            state.slot.shrink_to_fit();
        }

        const size_t bytes = entry_bytes(state);
        if (budget_ != 0 && bytes > budget_) return false;

        // Replace existing entry cleanly
        auto it = map_.find(key);
        if (it != map_.end()) {
            unlink_parent(key, it->second.state.parent_key);
            used_ -= it->second.bytes;
            raw_used_ -= it->second.raw_bytes;
            if (it->second.state.is_delta) --delta_count_;
            lru_.erase(it->second.pos);
            map_.erase(it);
        }

        // #42: Radix-aware eviction: evict unpinned stale leaves FIRST, preserving shared roots & active sessions!
        while (budget_ != 0 && used_ + bytes > budget_ && !lru_.empty()) {
            uint64_t victim = pick_victim(parent_key);
            if (victim == 0) break;
            evict_one(victim);
        }
        if (budget_ != 0 && used_ + bytes > budget_) return false;

        const size_t rbytes = raw_entry_bytes(state);
        lru_.push_front(key);
        Entry e;
        e.state = std::move(state);
        e.bytes = bytes;
        e.raw_bytes = rbytes;
        e.prefix_hash = prefix_hash_val;
        e.pinned = pinned_keys_.count(key) != 0;
        e.pos = lru_.begin();
        const bool is_d = e.state.is_delta;
        const uint64_t pkey = e.state.parent_key;
        auto [ins, _] = map_.emplace(key, std::move(e));
        used_ += bytes;
        raw_used_ += rbytes;
        if (is_d) ++delta_count_;

        // Link radix parent -> child (and auto-pin shared root if it now has children!)
        if (pkey != 0) {
            auto pit = map_.find(pkey);
            if (pit != map_.end()) {
                pit->second.children.insert(key);
                if (is_d) ++pit->second.delta_refs;
            }
        }

        // #41: Write-through persistence to NVMe L2 so snapshots survive engine restarts & model swaps!
        if (!l2_dir_.empty() && l2_persist_all_) {
            write_l2(key, ins->second);
        }
        return true;
    }

    // Legacy get(): returns cached KvBlockState* (promotes from NVMe L2 if absent from L1 RAM).
    // Note: if the entry is LZ4/delta-packed, callers should prefer materialize_slot() so L1 stays compressed.
    const KvBlockState* get(uint64_t key) {
        auto it = map_.find(key);
        if (it == map_.end()) {
            if (!load_from_l2(key)) return nullptr;
            it = map_.find(key);
            if (it == map_.end()) return nullptr;
            ++l2_hits_;
        }
        lru_.erase(it->second.pos);
        lru_.push_front(key);
        it->second.pos = lru_.begin();
        ++it->second.hits;
        return &it->second.state;
    }

    // Materialize the exact uncompressed DS4SLOT2 byte vector for `key` (decompressing LZ4 and applying any
    // ancestor delta chain transparently from L1 RAM or L2 NVMe, without expanding L1 RAM footprint!).
    bool materialize_slot(uint64_t key, std::vector<uint8_t>& out, int depth = 0) {
        if (depth > 16) return false;
        const KvBlockState* st = get(key);
        if (st == nullptr) return false;
        // Fast path: already uncompressed full slot
        if (!st->is_delta && !st->is_lz4 && !st->slot.empty()) {
            out = st->slot;
            return true;
        }
        // Step 1: decompress LZ4 if packed
        std::vector<uint8_t> unpacked;
        const uint8_t* raw_ptr = nullptr;
        size_t raw_len = 0;
        if (st->is_lz4) {
            if (!lz4_decompress_buf(st->slot_packed.data(), st->slot_packed.size(), unpacked)) return false;
            raw_ptr = unpacked.data();
            raw_len = unpacked.size();
        } else if (!st->slot_packed.empty()) {
            raw_ptr = st->slot_packed.data();
            raw_len = st->slot_packed.size();
        } else if (!st->slot.empty()) {
            raw_ptr = st->slot.data();
            raw_len = st->slot.size();
        } else {
            return false;
        }
        // Step 2: if full slot, done!
        if (!st->is_delta) {
            if (st->is_lz4) out = std::move(unpacked);
            else out.assign(raw_ptr, raw_ptr + raw_len);
            return true;
        }
        // Step 3: delta -> materialize parent first (keep local copy of delta bytes in case L2 promotion evicts)
        const uint64_t pkey = st->parent_key;
        std::vector<uint8_t> delta_copy;
        if (st->is_lz4) delta_copy = std::move(unpacked);
        else delta_copy.assign(raw_ptr, raw_ptr + raw_len);
        std::vector<uint8_t> parent_raw;
        if (pkey == 0 || !materialize_slot(pkey, parent_raw, depth + 1)) return false;
        return slot_delta_apply(parent_raw.data(), parent_raw.size(), delta_copy.data(), delta_copy.size(), out);
    }

    size_t used() const { return used_; }
    size_t raw_used() const { return raw_used_; }
    size_t size() const { return map_.size(); }
    size_t l2_size() const { return l2_.size(); }
    size_t l2_bytes() const { return l2_used_; }
    size_t l2_hits() const { return l2_hits_; }
    size_t delta_entries() const { return delta_count_; }
    size_t pinned_entries() const {
        size_t n = 0;
        for (const auto& kv : map_)
            if (kv.second.pinned || (radix_auto_pin_ && (!kv.second.children.empty() || kv.second.hits >= 2))) ++n;
        return n;
    }
    bool has_ram(uint64_t key) const { return map_.count(key) != 0; }
    bool has(uint64_t key) const { return map_.count(key) != 0 || l2_.count(key) != 0; }

private:
    struct Entry {
        KvBlockState state;
        size_t bytes = 0;
        size_t raw_bytes = 0;
        uint64_t prefix_hash = 0;
        uint32_t hits = 0;
        uint32_t delta_refs = 0;
        bool pinned = false;
        std::unordered_set<uint64_t> children;
        std::list<uint64_t>::iterator pos;
    };

    static size_t entry_bytes(const KvBlockState& s) {
        size_t bytes = s.kv.window.size() + s.kv.compressed.size() + s.kv.source.size() +
                       s.tokens.size() * sizeof(int32_t) + s.slot.size() + s.slot_packed.size();
        for (const auto& h : s.hidden) bytes += h.h.size() * sizeof(float);
        return bytes;
    }

    static size_t raw_entry_bytes(const KvBlockState& s) {
        size_t bytes = s.kv.window.size() + s.kv.compressed.size() + s.kv.source.size() +
                       s.tokens.size() * sizeof(int32_t) + std::max(s.slot.size(), s.slot_raw_bytes);
        for (const auto& h : s.hidden) bytes += h.h.size() * sizeof(float);
        return bytes;
    }

    int delta_depth(uint64_t key) const {
        int d = 0;
        uint64_t cur = key;
        while (cur != 0 && d < 16) {
            auto it = map_.find(cur);
            if (it != map_.end()) {
                if (!it->second.state.is_delta) break;
                cur = it->second.state.parent_key;
                ++d;
            } else {
                auto lit = l2_.find(cur);
                if (lit == l2_.end() || (lit->second.flags & 2) == 0) break;
                cur = lit->second.parent_key;
                ++d;
            }
        }
        return d;
    }

    void unlink_parent(uint64_t key, uint64_t pkey) {
        if (pkey == 0) return;
        auto pit = map_.find(pkey);
        if (pit != map_.end()) {
            pit->second.children.erase(key);
            auto it = map_.find(key);
            if (it != map_.end() && it->second.state.is_delta && pit->second.delta_refs > 0)
                --pit->second.delta_refs;
        }
    }

    // #42: Radix-tree victim selection:
    //   Tier 0 (evict first): unpinned leaf with no children & no delta_refs (LRU oldest)
    //   Tier 1: unpinned non-leaf without in-RAM delta_refs (or with L2 backup)
    //   Tier 2: oldest entry except `protect_key` (never evict the parent we are currently delta-encoding against!)
    uint64_t pick_victim(uint64_t protect_key) const {
        // Tier 0: unpinned leaf, oldest LRU
        for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) {
            const uint64_t k = *it;
            if (k == protect_key) continue;
            const auto mit = map_.find(k);
            if (mit == map_.end()) continue;
            const Entry& e = mit->second;
            const bool prot = e.pinned || (radix_auto_pin_ && (!e.children.empty() || e.hits >= 2));
            if (!prot && e.children.empty() && e.delta_refs == 0) return k;
        }
        // Tier 1: unpinned entry (even with children, if L2 can hold base or no delta_refs)
        for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) {
            const uint64_t k = *it;
            if (k == protect_key) continue;
            const auto mit = map_.find(k);
            if (mit == map_.end()) continue;
            const Entry& e = mit->second;
            if (!e.pinned && (e.delta_refs == 0 || !l2_dir_.empty())) return k;
        }
        // Tier 2: oldest leaf (even if pinned)
        for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) {
            const uint64_t k = *it;
            if (k == protect_key) continue;
            const auto mit = map_.find(k);
            if (mit == map_.end()) continue;
            if (mit->second.delta_refs == 0 || !l2_dir_.empty()) return k;
        }
        // Tier 3: absolute fallback
        for (auto it = lru_.rbegin(); it != lru_.rend(); ++it)
            if (*it != protect_key) return *it;
        return 0;
    }

    void evict_one(uint64_t victim) {
        auto o = map_.find(victim);
        if (o == map_.end()) return;
        // #41: Spill to NVMe L2 before dropping from L1 RAM (if not already persisted)
        if (!l2_dir_.empty() && l2_.count(victim) == 0) {
            write_l2(victim, o->second);
        }
        unlink_parent(victim, o->second.state.parent_key);
        used_ -= o->second.bytes;
        raw_used_ -= o->second.raw_bytes;
        if (o->second.state.is_delta) --delta_count_;
        lru_.erase(o->second.pos);
        map_.erase(o);
    }

    // ---- NVMe L2 persistence (#41) ----
    void init_l2_from_env() {
        const char* rp = std::getenv("DS4_KV_RADIX_PIN");
        radix_auto_pin_ = rp == nullptr || std::atoi(rp) != 0;
        const char* dir = std::getenv("DS4_KV_L2_DIR");
        if (dir == nullptr || dir[0] == '\0') return;
        size_t gb = 64;
        if (const char* g = std::getenv("DS4_KV_L2_GB")) {
            const int v = std::atoi(g);
            gb = v > 0 ? (size_t) v : 0;
        }
        const char* p_all = std::getenv("DS4_KV_L2_PERSIST");
        const bool persist_all = p_all == nullptr || std::atoi(p_all) != 0;
        if (gb > 0) configure_l2(dir, gb << 30, persist_all);
    }

    std::string l2_path_for(uint64_t key) const {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%016llx.kv2", (unsigned long long) key);
        return l2_dir_ + "/" + buf;
    }

    bool write_l2(uint64_t key, const Entry& e) {
        if (l2_dir_.empty() || l2_budget_ == 0) return false;
        const KvBlockState& st = e.state;
        const std::vector<uint8_t>& payload = !st.slot_packed.empty() ? st.slot_packed : st.slot;
        if (payload.empty()) return false;

        // Compress tokens too (small, fast)
        std::vector<uint8_t> tok_buf(st.tokens.size() * sizeof(int32_t));
        if (!tok_buf.empty()) std::memcpy(tok_buf.data(), st.tokens.data(), tok_buf.size());
        std::vector<uint8_t> tok_out;
        uint8_t tok_lz4 = 0;
        if (!tok_buf.empty() && kv_compress_enabled() && lz4_compress_buf(tok_buf.data(), tok_buf.size(), tok_out) &&
            tok_out.size() < tok_buf.size()) {
            tok_lz4 = 1;
        } else {
            tok_out = std::move(tok_buf);
        }

        const size_t total_file_bytes = 80 + sizeof(KvBlockHeader) + tok_out.size() + payload.size();
        if (total_file_bytes > l2_budget_) return false;

        // Evict oldest L2 files if exceeding disk budget
        while (l2_used_ + total_file_bytes > l2_budget_ && !l2_lru_.empty()) {
            const uint64_t oldk = l2_lru_.back();
            l2_lru_.pop_back();
            auto it = l2_.find(oldk);
            if (it != l2_.end()) {
                std::error_code ec;
                std::filesystem::remove(it->second.path, ec);
                l2_used_ -= (size_t) it->second.file_bytes;
                l2_.erase(it);
            }
        }

        const std::string final_path = l2_path_for(key);
        const std::string tmp_path = final_path + ".tmp";
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out) return false;

        const uint8_t flags = (st.is_lz4 ? 1u : 0u) | (st.is_delta ? 2u : 0u) | (tok_lz4 ? 4u : 0u);
        const uint32_t end_tok = (uint32_t) st.header.end_token;
        const uint64_t phash = e.prefix_hash;
        const uint64_t pkey = st.parent_key;
        const uint32_t pend = st.parent_end;
        const uint64_t raw_b = st.slot_raw_bytes;
        const uint64_t tok_n = (uint64_t) st.tokens.size();
        const uint64_t tok_b = (uint64_t) tok_out.size();
        const uint64_t pay_b = (uint64_t) payload.size();
        uint64_t flags64 = flags;

        auto wr = [&](const void* p, size_t n) { out.write(reinterpret_cast<const char*>(p), (std::streamsize) n); };
        wr(&kKvL2Magic, 8);
        wr(&key, 8);
        wr(&phash, 8);
        wr(&end_tok, 4);
        wr(&pend, 4);
        wr(&pkey, 8);
        wr(&raw_b, 8);
        wr(&flags64, 8);
        wr(&tok_n, 8);
        wr(&tok_b, 8);
        wr(&pay_b, 8);
        wr(&st.header, sizeof(KvBlockHeader));
        if (!tok_out.empty()) wr(tok_out.data(), tok_out.size());
        wr(payload.data(), payload.size());
        out.flush();
        if (!out.good()) {
            out.close();
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
        out.close();
        std::error_code ec;
        std::filesystem::rename(tmp_path, final_path, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }

        auto existing = l2_.find(key);
        if (existing != l2_.end()) {
            l2_used_ -= (size_t) existing->second.file_bytes;
            l2_lru_.remove(key);
        }
        KvL2Meta meta;
        meta.key = key;
        meta.prefix_hash = phash;
        meta.end_token = end_tok;
        meta.parent_key = pkey;
        meta.parent_end = pend;
        meta.slot_raw_bytes = raw_b;
        meta.file_bytes = total_file_bytes;
        meta.flags = flags;
        meta.path = final_path;
        l2_[key] = std::move(meta);
        l2_lru_.push_front(key);
        l2_used_ += total_file_bytes;
        return true;
    }

    void scan_l2() {
        l2_.clear();
        l2_lru_.clear();
        l2_used_ = 0;
        std::error_code ec;
        for (const auto& de : std::filesystem::directory_iterator(l2_dir_, ec)) {
            if (!de.is_regular_file()) continue;
            const std::string p = de.path().string();
            if (p.size() < 4 || p.substr(p.size() - 4) != ".kv2") continue;
            std::ifstream in(p, std::ios::binary);
            if (!in) continue;
            uint64_t magic = 0, key = 0, phash = 0, pkey = 0, raw_b = 0, flags64 = 0, tok_n = 0, tok_b = 0, pay_b = 0;
            uint32_t end_tok = 0, pend = 0;
            auto rd = [&](void* dst, size_t n) -> bool {
                in.read(reinterpret_cast<char*>(dst), (std::streamsize) n);
                return in.good();
            };
            if (!rd(&magic, 8) || magic != kKvL2Magic) continue;
            if (!rd(&key, 8) || !rd(&phash, 8) || !rd(&end_tok, 4) || !rd(&pend, 4) || !rd(&pkey, 8) ||
                !rd(&raw_b, 8) || !rd(&flags64, 8) || !rd(&tok_n, 8) || !rd(&tok_b, 8) || !rd(&pay_b, 8))
                continue;
            const uint64_t fsz = (uint64_t) std::filesystem::file_size(de.path(), ec);
            if (ec || fsz != 80 + sizeof(KvBlockHeader) + tok_b + pay_b) continue;
            KvL2Meta meta{key, phash, end_tok, pkey, pend, raw_b, fsz, (uint8_t) flags64, p};
            l2_[key] = std::move(meta);
            l2_lru_.push_back(key);
            l2_used_ += (size_t) fsz;
        }
    }

    bool load_from_l2(uint64_t key) {
        auto lit = l2_.find(key);
        if (lit == l2_.end()) return false;
        std::ifstream in(lit->second.path, std::ios::binary);
        if (!in) return false;
        uint64_t magic = 0, fkey = 0, phash = 0, pkey = 0, raw_b = 0, flags64 = 0, tok_n = 0, tok_b = 0, pay_b = 0;
        uint32_t end_tok = 0, pend = 0;
        KvBlockState st;
        auto rd = [&](void* dst, size_t n) -> bool {
            in.read(reinterpret_cast<char*>(dst), (std::streamsize) n);
            return in.good();
        };
        if (!rd(&magic, 8) || magic != kKvL2Magic) return false;
        if (!rd(&fkey, 8) || fkey != key || !rd(&phash, 8) || !rd(&end_tok, 4) || !rd(&pend, 4) || !rd(&pkey, 8) ||
            !rd(&raw_b, 8) || !rd(&flags64, 8) || !rd(&tok_n, 8) || !rd(&tok_b, 8) || !rd(&pay_b, 8))
            return false;
        if (!rd(&st.header, sizeof(KvBlockHeader))) return false;
        std::vector<uint8_t> tok_raw((size_t) tok_b);
        if (tok_b > 0 && !rd(tok_raw.data(), (size_t) tok_b)) return false;
        if ((flags64 & 4u) != 0) {
            std::vector<uint8_t> tok_dec;
            if (!lz4_decompress_buf(tok_raw.data(), tok_raw.size(), tok_dec) ||
                tok_dec.size() != (size_t) tok_n * sizeof(int32_t))
                return false;
            st.tokens.resize((size_t) tok_n);
            if (tok_n > 0) std::memcpy(st.tokens.data(), tok_dec.data(), tok_dec.size());
        } else {
            if (tok_raw.size() != (size_t) tok_n * sizeof(int32_t)) return false;
            st.tokens.resize((size_t) tok_n);
            if (tok_n > 0) std::memcpy(st.tokens.data(), tok_raw.data(), tok_raw.size());
        }
        st.is_lz4 = (flags64 & 1u) != 0;
        st.is_delta = (flags64 & 2u) != 0;
        st.parent_key = pkey;
        st.parent_end = pend;
        st.slot_raw_bytes = (size_t) raw_b;
        if (st.is_lz4 || st.is_delta) {
            st.slot_packed.resize((size_t) pay_b);
            if (pay_b > 0 && !rd(st.slot_packed.data(), (size_t) pay_b)) return false;
        } else {
            st.slot.resize((size_t) pay_b);
            if (pay_b > 0 && !rd(st.slot.data(), (size_t) pay_b)) return false;
        }

        // Insert promoted entry into L1 RAM without re-writing L2
        const size_t bytes = entry_bytes(st);
        const size_t rbytes = raw_entry_bytes(st);
        if (budget_ != 0 && bytes > budget_) return false;
        while (budget_ != 0 && used_ + bytes > budget_ && !lru_.empty()) {
            uint64_t victim = pick_victim(pkey);
            if (victim == 0) break;
            evict_one(victim);
        }
        if (budget_ != 0 && used_ + bytes > budget_) return false;

        lru_.push_front(key);
        Entry e;
        e.state = std::move(st);
        e.bytes = bytes;
        e.raw_bytes = rbytes;
        e.prefix_hash = phash;
        e.pinned = pinned_keys_.count(key) != 0;
        e.pos = lru_.begin();
        const bool is_d = e.state.is_delta;
        map_.emplace(key, std::move(e));
        used_ += bytes;
        raw_used_ += rbytes;
        if (is_d) ++delta_count_;
        if (pkey != 0) {
            auto pit = map_.find(pkey);
            if (pit != map_.end()) {
                pit->second.children.insert(key);
                if (is_d) ++pit->second.delta_refs;
            }
        }
        l2_lru_.remove(key);
        l2_lru_.push_front(key);
        return true;
    }

    size_t budget_ = 0;
    size_t used_ = 0;
    size_t raw_used_ = 0;
    size_t delta_count_ = 0;
    bool radix_auto_pin_ = true;
    SlotLayout layout_;
    std::list<uint64_t> lru_;
    std::unordered_map<uint64_t, Entry> map_;
    std::unordered_set<uint64_t> pinned_keys_;

    // NVMe L2 state (#41)
    std::string l2_dir_;
    size_t l2_budget_ = 0;
    size_t l2_used_ = 0;
    size_t l2_hits_ = 0;
    bool l2_persist_all_ = true;
    std::list<uint64_t> l2_lru_;
    std::unordered_map<uint64_t, KvL2Meta> l2_;
};

}  // namespace maya::ds4
