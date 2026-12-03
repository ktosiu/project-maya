#pragma once

#include "ds4_kv_block.hpp"

#include <cstddef>
#include <cstdint>
#include <list>
#include <unordered_map>
#include <vector>

namespace maya::ds4 {

// Stage A: bounded block store. It does not touch the engine yet.
struct KvBlock {
    KvBlockHeader header;
    std::vector<uint8_t> window;
    std::vector<uint8_t> compressed;
    std::vector<uint8_t> source;
};

class KvBlockStore {
public:
    explicit KvBlockStore(size_t budget_bytes = 0) : budget_(budget_bytes) {}

    bool put(uint64_t key, KvBlock block) {
        const size_t bytes = block.window.size() + block.compressed.size() + block.source.size();
        if (budget_ != 0 && bytes > budget_) return false;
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
        map_[key] = Entry{std::move(block), bytes, lru_.begin()};
        used_ += bytes;
        return true;
    }

    const KvBlock* get(uint64_t key) {
        auto it = map_.find(key);
        if (it == map_.end()) return nullptr;
        lru_.erase(it->second.pos);
        lru_.push_front(key);
        it->second.pos = lru_.begin();
        return &it->second.block;
    }

    size_t used() const { return used_; }
    size_t size() const { return map_.size(); }

private:
    struct Entry {
        KvBlock block;
        size_t bytes = 0;
        std::list<uint64_t>::iterator pos;
    };
    size_t budget_ = 0;
    size_t used_ = 0;
    std::list<uint64_t> lru_;
    std::unordered_map<uint64_t, Entry> map_;
};

}  // namespace maya::ds4
