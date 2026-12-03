#pragma once

#include <array>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace maya::ds4 {

// Token-conditioned expert history for draft-guided prefetch. A draft token's
// previously observed experts are advisory prefetch candidates; unknown tokens
// produce no plan. No effect on model computation.
class ExpertPrefetch {
public:
    static constexpr int kExperts = 8;
    static constexpr size_t kMaxEntries = 200000;   // bounded: ~tokens x layers seen

    bool on() const { return on_; }

    void observe(uint32_t token, int layer, const int* experts, int n) {
        if (!on_ || layer < 0 || experts == nullptr || n <= 0) return;
        const uint64_t key = ((uint64_t) token << 8) | (uint32_t) (layer & 0xff);
        std::lock_guard<std::mutex> lk(mu_);
        if (map_.size() >= kMaxEntries) map_.clear();
        Entry& e = map_[key];
        e.n = 0;
        for (int i = 0; i < n && i < kExperts; ++i) e.experts[(size_t) e.n++] = experts[i];
    }

    std::vector<int> plan(uint32_t token, int layer, int max_n) const {
        std::vector<int> out;
        if (!on_ || max_n <= 0 || layer < 0) return out;
        const uint64_t key = ((uint64_t) token << 8) | (uint32_t) (layer & 0xff);
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) return out;
        for (int i = 0; i < it->second.n && (int) out.size() < max_n; ++i)
            out.push_back(it->second.experts[(size_t) i]);
        return out;
    }

    struct Entry {
        int n = 0;
        std::array<int, kExperts> experts{};
    };
    ExpertPrefetch() {
        const char* e = std::getenv("DS4_EXPERT_PREFETCH");
        on_ = e != nullptr && std::atoi(e) != 0;
    }
private:
    bool on_ = false;
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, Entry> map_;
};

inline ExpertPrefetch& expert_prefetch() {
    static ExpertPrefetch p;
    return p;
}

}  // namespace maya::ds4
