#pragma once

#include <algorithm>
#include <cstdlib>
#include <string>

namespace maya::ds4 {

// Opt-in expert-cache admission. Legacy: heat_in > heat_out * margin + bonus.
// Recent: a short-window reuse term is added, so an expert hit several times in
// the current routing window wins over a slightly hotter stale expert.
class CachePolicy {
public:
    static CachePolicy& get() {
        static thread_local CachePolicy s;
        return s;
    }

    bool on() const { return on_; }

    bool admit(float heat_in, float heat_out, int recent_hits, float margin, float bonus) const {
        if (!on_) return heat_in > heat_out * margin + bonus;
        const float recent = 0.15f * (float) std::min(recent_hits, 4);
        return heat_in + recent > heat_out * margin + bonus;
    }

private:
    CachePolicy() {
        const char* e = std::getenv("DS4_CACHE_POLICY");
        on_ = e != nullptr && std::string(e) == "recent";
    }
    bool on_ = false;
};

inline bool cache_admit(float heat_in, float heat_out, int recent_hits, float margin, float bonus) {
    return CachePolicy::get().admit(heat_in, heat_out, recent_hits, margin, bonus);
}

}  // namespace maya::ds4
