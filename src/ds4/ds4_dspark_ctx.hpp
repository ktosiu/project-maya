#pragma once

#include <algorithm>
#include <cstdlib>

namespace maya::ds4 {

// Context-aware DSpark cut. The number of verified drafts is reduced as the
// context grows, where late drafts are less likely to be kept. Opt-in:
// MAYA_DS4_DSPARK_CTX=1. No effect on which tokens are produced.
class DSparkCtx {
public:
    static DSparkCtx& get() {
        static thread_local DSparkCtx s;
        return s;
    }

    bool on() const { return on_; }

    float cut(float base, long long pos) const {
        if (!on_) return base;
        float c = base;
        if (pos >= 131072) c += 0.10f;
        else if (pos >= 32768) c += 0.06f;
        else if (pos >= 8192) c += 0.03f;
        if (ema_accept_ > 0.0f && ema_accept_ < 0.35f) c += 0.05f;
        else if (ema_accept_ > 0.65f) c -= 0.03f;
        return std::clamp(c, 0.20f, 0.90f);
    }

    void observe(int offered, int accepted) {
        if (!on_ || offered <= 0) return;
        const float a = (float) accepted / (float) offered;
        ema_accept_ = ema_accept_ > 0.0f ? 0.90f * ema_accept_ + 0.10f * a : a;
    }

private:
    DSparkCtx() {
        const char* e = std::getenv("MAYA_DS4_DSPARK_CTX");
        on_ = e != nullptr && std::atoi(e) != 0;
    }
    bool on_ = false;
    float ema_accept_ = 0.0f;
};

inline float dspark_context_cut(float base, long long pos) {
    return DSparkCtx::get().cut(base, pos);
}

inline void dspark_context_observe(int offered, int accepted) {
    DSparkCtx::get().observe(offered, accepted);
}

}  // namespace maya::ds4
