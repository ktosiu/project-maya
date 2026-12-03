#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::ds4 {

// Phase 1 metadata for an attention-KV block. It is not used by the engine
// yet; a block may be reused only after context-hash validation.
struct KvBlockHeader {
    uint32_t version = 1;
    uint32_t block_index = 0;
    uint64_t start_token = 0;
    uint64_t end_token = 0;
    uint64_t token_hash = 0;
    uint64_t context_hash = 0;
    uint32_t layer_count = 0;
    uint32_t flags = 0;
};

inline uint64_t kv_hash64(const void* data, size_t bytes, uint64_t seed = 1469598103934665603ull) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// A block is safe to reuse only when both the token block and the causal
// context hash match. Equal token hashes alone are not sufficient.
inline bool kv_block_safe(const KvBlockHeader& a, const KvBlockHeader& b) {
    return a.version == b.version && a.start_token == b.start_token && a.end_token == b.end_token &&
           a.token_hash == b.token_hash && a.context_hash == b.context_hash;
}

}  // namespace maya::ds4
