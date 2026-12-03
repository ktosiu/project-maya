#pragma once

#include "ds4_kv_state.hpp"
#include "ds4_model.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace maya::ds4 {

// One replay candidate: the exact prefix boundary the block was captured at.
// A caller must derive this from the prompt, never from the block alone.
struct PrefixReplayKey {
    uint64_t prefix_hash = 0;
    uint32_t end_token = 0;
    bool operator==(const PrefixReplayKey& o) const {
        return prefix_hash == o.prefix_hash && end_token == o.end_token;
    }
};

enum class PrefixReplayResult {
    Hit,
    Miss,
    RejectedMismatch,
    RejectedBusy,
    RejectedError
};

inline constexpr uint64_t kFnvBasis = 1469598103934665603ull;
inline constexpr uint64_t kFnvPrime = 1099511628211ull;

inline uint64_t prefix_hash(const std::vector<int32_t>& tokens, uint32_t end) {
    uint64_t h = kFnvBasis;
    const uint32_t n = std::min<uint32_t>(end, (uint32_t) tokens.size());
    for (uint32_t i = 0; i < n; ++i) {
        h ^= (uint64_t) (uint32_t) tokens[i];
        h *= kFnvPrime;
    }
    h ^= end;
    h *= kFnvPrime;
    return h;
}

class PrefixReplay {
public:
    void note(PrefixReplayResult r) {
        switch (r) {
            case PrefixReplayResult::Hit: ++hits_; break;
            case PrefixReplayResult::Miss: ++misses_; break;
            case PrefixReplayResult::RejectedMismatch:
            case PrefixReplayResult::RejectedBusy: ++rejected_; break;
            case PrefixReplayResult::RejectedError: ++errors_; break;
            default: break;
        }
        write_stats();
    }

    explicit PrefixReplay(size_t budget_bytes = 0) : store_(budget_bytes) {
        reload_l2_keys();
    }

    // Explicitly configure NVMe L2 spill directory (also auto-configured from DS4_KV_L2_DIR / DS4_KV_L2_GB).
    void configure_l2(const std::string& dir, size_t budget_bytes, bool persist_all = true) {
        store_.configure_l2(dir, budget_bytes, persist_all);
        reload_l2_keys();
    }

    void set_slot_layout(const SlotLayout& lay) { store_.set_slot_layout(lay); }
    void pin(const PrefixReplayKey& key) { store_.pin(key_key(key)); }
    void unpin(const PrefixReplayKey& key) { store_.unpin(key_key(key)); }

    bool capture(Model& model, uint32_t start, uint32_t end, std::string& err) {
        if (fault_name() == "store_full") { err = "fault: store full"; return false; }
        sync_layout(model);
        KvBlockState state;
        if (!model.capture_block_state(start, end, state, err, false)) return false;
        if (state.header.end_token != end || state.tokens.size() < end) {
            err = "prefix replay: captured block boundary mismatch";
            return false;
        }
        model.slot_unhold();
        std::string se;
        if (!model.capture_sync(se)) {
            err = "prefix replay: " + se;
            return false;
        }
        if (model.slot_save(state.slot, se) == 0) {
            err = "prefix replay: slot_save failed: " + se;
            return false;
        }
        return put(end, state);
    }

    bool capture_at(Model& model, uint32_t start, uint32_t end, std::string& err) {
        if (fault_name() == "store_full") { err = "fault: store full"; return false; }
        sync_layout(model);
        KvBlockState state;
        if (!model.capture_block_state(start, end, state, err, false)) return false;
        if (state.header.end_token != end || state.tokens.size() < end) {
            err = "prefix replay: captured block boundary mismatch";
            return false;
        }
        std::string se;
        if (model.slot_save_at(end, state.slot, se) == 0) {
            err = "prefix replay: slot_save_at failed: " + se;
            return false;
        }
        return put(end, state);
    }

    bool put(uint32_t end, KvBlockState& state) {
        const PrefixReplayKey key{prefix_hash(state.tokens, end), end};
        // #42/#45: Find longest stored strict ancestor in the radix tree (for delta encoding + shared-root pinning)
        uint64_t parent_k = 0;
        {
            std::vector<int> prompt(state.tokens.begin(), state.tokens.begin() + std::min<size_t>(end, state.tokens.size()));
            PrefixReplayKey anc;
            std::vector<PrefixReplayKey> stale;
            std::lock_guard<std::mutex> lk(store_mu_);
            if (find_in(prompt, keys_, [&](const PrefixReplayKey& k) { return store_.has(key_key(k)); }, anc, stale) &&
                anc.end_token < end) {
                parent_k = key_key(anc);
            }
        }
        const bool stored = keep(key, std::move(state), parent_k);
        if (std::getenv("DS4_KV_LOG"))
            std::fprintf(stderr,
                         "ds4 kv-replay: store put=%d entries=%zu ram_bytes=%zu raw_bytes=%zu deltas=%zu pinned=%zu l2=%zu(%zuB)\n",
                         (int) stored, store_.size(), store_.used(), store_.raw_used(), store_.delta_entries(),
                         store_.pinned_entries(), store_.l2_size(), store_.l2_bytes());
        return stored;
    }

    bool keep(const PrefixReplayKey& key, KvBlockState&& state, uint64_t parent_key = 0) {
        const bool stored = store_.put(key_key(key), std::move(state), parent_key, key.prefix_hash);
        if (stored) {
            std::lock_guard<std::mutex> lk(store_mu_);
            if (std::find(keys_.begin(), keys_.end(), key) == keys_.end()) keys_.push_back(key);
        }
        return stored;
    }

    static bool matches(const KvBlockState& state, const PrefixReplayKey& key) {
        return state.header.end_token == key.end_token && state.tokens.size() >= key.end_token &&
               prefix_hash(state.tokens, key.end_token) == key.prefix_hash;
    }

    static std::string fault_name() {
        if (const char* f = std::getenv("DS4_KV_REPLAY_FAULT")) return f;
        if (const char* path = std::getenv("DS4_KV_REPLAY_FAULT_FILE")) {
            std::ifstream in(path);
            std::string line;
            if (std::getline(in, line)) return line;
        }
        return {};
    }

    static bool injected(PrefixReplayResult& result, std::string& err) {
        const std::string fn = fault_name();
        const char* f = fn.empty() ? nullptr : fn.c_str();
        if (f == nullptr) return false;
        if (std::strcmp(f, "miss") == 0) { result = PrefixReplayResult::Miss; return true; }
        if (std::strcmp(f, "hash") == 0) { result = PrefixReplayResult::RejectedMismatch; err = "fault: hash"; return true; }
        if (std::strcmp(f, "busy") == 0) { result = PrefixReplayResult::RejectedBusy; err = "fault: busy"; return true; }
        if (std::strcmp(f, "restore") == 0) { result = PrefixReplayResult::RejectedError; err = "fault: restore"; return true; }
        return false;
    }

    PrefixReplayResult restore(Model& model, const PrefixReplayKey& key, std::string& err) {
        PrefixReplayResult fr;
        if (injected(fr, err)) return fr;
        std::unique_lock<std::mutex> gate(gate_, std::try_to_lock);
        if (!gate.owns_lock()) {
            err = "prefix replay: another replay is active";
            return PrefixReplayResult::RejectedBusy;
        }
        sync_layout(model);
        const uint64_t k = key_key(key);
        const KvBlockState* state = store_.get(k);
        if (state == nullptr) {
            err = "prefix replay: no matching block";
            return PrefixReplayResult::Miss;
        }
        if (!matches(*state, key)) {
            err = "prefix replay: block key mismatch";
            return PrefixReplayResult::RejectedMismatch;
        }
        // Materialize uncompressed DS4SLOT2 (handles LZ4 decompression + delta chain + L2 ancestor promotion)
        std::vector<uint8_t> mat_slot;
        const bool has_slot_payload = !state->slot.empty() || !state->slot_packed.empty();
        if (has_slot_payload) {
            if (!store_.materialize_slot(k, mat_slot)) {
                err = "prefix replay: failed to materialize compressed/delta slot";
                return PrefixReplayResult::RejectedError;
            }
        }
        if (!model.cache_freeze()) {
            err = "prefix replay: cache freeze timeout";
            return PrefixReplayResult::RejectedBusy;
        }
        bool restored = false;
        if (!mat_slot.empty()) {
            restored = model.slot_load(mat_slot.data(), mat_slot.size(), key.end_token, err);
        } else {
            restored = model.restore_block(*state, err);
        }
        model.cache_unfreeze();
        if (!restored) {
            err = "prefix replay: " + err;
            return PrefixReplayResult::RejectedError;
        }
        return PrefixReplayResult::Hit;
    }

    PrefixReplayResult replay(Model& model, const PrefixReplayKey& key, const int* suffix, int n,
                              int logits_rows, std::string& err) {
        std::unique_lock<std::mutex> gate(gate_, std::try_to_lock);
        if (!gate.owns_lock()) {
            err = "prefix replay: another replay is active";
            return PrefixReplayResult::RejectedBusy;
        }
        if (n < 0 || (n > 0 && suffix == nullptr)) {
            err = "prefix replay: bad suffix";
            return PrefixReplayResult::RejectedMismatch;
        }
        const KvBlockState* state = store_.get(key_key(key));
        if (state == nullptr) {
            err = "prefix replay: no matching block";
            return PrefixReplayResult::Miss;
        }
        if (state->header.end_token != key.end_token || state->tokens.size() < key.end_token) {
            err = "prefix replay: block boundary mismatch";
            return PrefixReplayResult::RejectedMismatch;
        }
        if (!model.cache_freeze()) {
            err = "prefix replay: cache freeze timeout";
            return PrefixReplayResult::RejectedBusy;
        }
        const bool restored = model.restore_block(*state, err);
        model.cache_unfreeze();
        if (!restored) {
            err = "prefix replay: " + err;
            return PrefixReplayResult::RejectedError;
        }
        if (!model.feed(suffix, n, logits_rows, err)) {
            err = "prefix replay feed: " + err;
            return PrefixReplayResult::RejectedError;
        }
        return PrefixReplayResult::Hit;
    }

    bool find(const std::vector<int>& prompt, PrefixReplayKey& out) {
        std::lock_guard<std::mutex> lk(store_mu_);
        std::vector<PrefixReplayKey> stale;
        const bool any = find_in(prompt, keys_, [&](const PrefixReplayKey& k) { return store_.has(key_key(k)); }, out,
                                 stale);
        for (const PrefixReplayKey& s : stale)
            keys_.erase(std::remove(keys_.begin(), keys_.end(), s), keys_.end());
        if (!any) ++find_misses_;
        write_stats();
        if (std::getenv("DS4_KV_LOG"))
            std::fprintf(stderr, "ds4 kv-replay: find keys=%zu prompt=%zu best=%u l2=%zu\n", keys_.size(), prompt.size(),
                         any ? out.end_token : 0, store_.l2_size());
        return any;
    }

    static bool find_in(const std::vector<int>& prompt, const std::vector<PrefixReplayKey>& keys,
                        const std::function<bool(const PrefixReplayKey&)>& kept, PrefixReplayKey& out,
                        std::vector<PrefixReplayKey>& stale) {
        const size_t n = prompt.size();
        uint32_t top = 0;
        for (const PrefixReplayKey& k : keys)
            if (k.end_token != 0 && k.end_token < n) top = std::max(top, k.end_token);
        std::vector<uint64_t> hash_at((size_t) top + 1, 0);
        uint64_t h = kFnvBasis;
        for (uint32_t i = 0; i < top; ++i) {
            hash_at[i] = h;
            h ^= (uint64_t) (uint32_t) prompt[i];
            h *= kFnvPrime;
        }
        hash_at[top] = h;
        bool any = false;
        for (const PrefixReplayKey& k : keys) {
            if (k.end_token == 0 || k.end_token >= n) continue;
            if (!kept(k)) {
                stale.push_back(k);
                continue;
            }
            if (((hash_at[k.end_token] ^ (uint64_t) k.end_token) * kFnvPrime) != k.prefix_hash) continue;
            if (!any || k.end_token > out.end_token) {
                out = k;
                any = true;
            }
        }
        return any;
    }

    bool materialize_slot(const PrefixReplayKey& key, std::vector<uint8_t>& out) {
        return store_.materialize_slot(key_key(key), out);
    }

    size_t used() const { return store_.used(); }
    size_t raw_used() const { return store_.raw_used(); }
    size_t size() const { return store_.size(); }
    size_t keys() const { return keys_.size(); }
    size_t l2_size() const { return store_.l2_size(); }
    size_t l2_bytes() const { return store_.l2_bytes(); }
    size_t l2_hits() const { return store_.l2_hits(); }
    size_t delta_entries() const { return store_.delta_entries(); }
    size_t pinned_entries() const { return store_.pinned_entries(); }

private:
    static uint64_t key_key(const PrefixReplayKey& k) {
        return k.prefix_hash ^ ((uint64_t) k.end_token << 32) ^ (uint64_t) k.end_token;
    }

    void sync_layout(const Model& model) {
        if (!store_.slot_layout().valid()) {
            SlotLayout lay;
            model.slot_layout(lay.n_layers, lay.n_srcs, lay.ckv_rb, lay.ik_rb);
            if (lay.valid()) store_.set_slot_layout(lay);
        }
    }

    void reload_l2_keys() {
        const auto metas = store_.l2_entries_meta();
        if (metas.empty()) return;
        std::lock_guard<std::mutex> lk(store_mu_);
        for (const auto& m : metas) {
            const PrefixReplayKey pk{m.prefix_hash, m.end_token};
            if (pk.end_token > 0 && std::find(keys_.begin(), keys_.end(), pk) == keys_.end())
                keys_.push_back(pk);
        }
        if (std::getenv("DS4_KV_LOG") || !metas.empty())
            std::fprintf(stderr, "ds4 kv-replay: reloaded %zu NVMe L2 prefix key(s) (%.1f MB on disk)\n",
                         metas.size(), (double) store_.l2_bytes() / 1048576.0);
    }

    KvBlockStateStore store_;
    std::mutex gate_;
    std::mutex store_mu_;
    std::vector<PrefixReplayKey> keys_;
    size_t hits_ = 0, misses_ = 0, rejected_ = 0, errors_ = 0;
    size_t find_misses_ = 0;

    void write_stats() const {
        const char* path = std::getenv("DS4_KV_STATS_FILE");
        if (path == nullptr) return;
        const std::string tmp = std::string(path) + ".tmp";
        std::ofstream out(tmp, std::ios::trunc);
        if (!out) return;
        out << "{\"hits\":" << hits_ << ",\"misses\":" << misses_
            << ",\"rejected\":" << rejected_ << ",\"errors\":" << errors_
            << ",\"find_misses\":" << find_misses_ << ",\"entries\":" << store_.size()
            << ",\"keys\":" << keys_.size() << ",\"bytes\":" << store_.used()
            << ",\"raw_bytes\":" << store_.raw_used()
            << ",\"deltas\":" << store_.delta_entries()
            << ",\"pinned\":" << store_.pinned_entries()
            << ",\"l2_entries\":" << store_.l2_size()
            << ",\"l2_bytes\":" << store_.l2_bytes()
            << ",\"l2_hits\":" << store_.l2_hits() << "}";
        out.close();
        std::rename(tmp.c_str(), path);
    }
};

}  // namespace maya::ds4
