#pragma once

#include <cstdint>
#include <list>
#include <unordered_map>
#include <vector>

namespace maya::ds4 {

// Per-token hidden state at a layer boundary. Stored only when the
// non-contiguous runtime is explicitly enabled; the default path never
// allocates it.
struct TokenHidden {
    uint32_t pos = 0;
    uint32_t layer = 0;
    std::vector<float> h;   // exact hidden rows at the layer boundary
};

class HiddenStore {
public:
    explicit HiddenStore(size_t budget_bytes = 0) : budget_(budget_bytes) {}

    bool put(TokenHidden value) {
        const size_t bytes = value.h.size() * sizeof(float);
        if (budget_ != 0 && bytes > budget_) return false;
        const uint64_t key = ((uint64_t) value.pos << 16) | (value.layer & 0xffffu);
        auto it = map_.find(key);
        if (it != map_.end()) {
            used_ -= it->second.bytes;
            lru_.erase(it->second.pos);
        }
        while (budget_ != 0 && used_ + bytes > budget_ && !lru_.empty()) {
            const uint64_t old = lru_.back();
            lru_.pop_back();
            auto o = map_.find(old);
            if (o != map_.end()) {
                used_ -= o->second.bytes;
                map_.erase(o);
            }
        }
        lru_.push_front(key);
        map_[key] = Entry{std::move(value), bytes, lru_.begin()};
        used_ += bytes;
        return true;
    }

    const TokenHidden* get(uint32_t pos, uint32_t layer) {
        const uint64_t key = ((uint64_t) pos << 16) | (layer & 0xffffu);
        auto it = map_.find(key);
        if (it == map_.end()) return nullptr;
        lru_.erase(it->second.pos);
        lru_.push_front(key);
        it->second.pos = lru_.begin();
        return &it->second.value;
    }

    void collect(uint32_t pos_start, uint32_t pos_end, std::vector<TokenHidden>& out) const {
        out.clear();
        for (const auto& kv : map_)
            if (kv.second.value.pos >= pos_start && kv.second.value.pos < pos_end)
                out.push_back(kv.second.value);
    }

    size_t used() const { return used_; }
    size_t size() const { return map_.size(); }

private:
    struct Entry {
        TokenHidden value;
        size_t bytes = 0;
        std::list<uint64_t>::iterator pos;
    };
    size_t budget_ = 0;
    size_t used_ = 0;
    std::list<uint64_t> lru_;
    std::unordered_map<uint64_t, Entry> map_;
};

}  // namespace maya::ds4
