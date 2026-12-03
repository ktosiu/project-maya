#pragma once

#include <cstdint>

namespace mm3::k {

// Async device-to-host routing mailbox for maya-mm3 decode (eliminates per-layer cudaStreamSynchronize across
// all 57 MoE layers while keeping exact bit-for-bit VRAM + CPU-lane results).
constexpr int kMboxRing = 128;      // >= 2x MoE layers (57) in flight
constexpr int kMboxWin  = 16;       // matches kWin (max decode/verify window rows)
constexpr int kMboxK    = 8;        // max routed experts per token
constexpr int kMboxDim  = 6144;     // MiniMax-M3.1 hidden_size (guard: g.dim <= kMboxDim)

struct MboxReq {
    unsigned seq;                   // written LAST after __threadfence_system()
    int T;
    int K;
    int dim;
    int has_miss;                   // 1 if any token routed to a CPU-lane expert (tab[x] == 0), else 0
    int pad[3];
    int top[kMboxWin][kMboxK];
    float w[kMboxWin][kMboxK];
    float x[kMboxWin][kMboxDim];    // copied by GPU ONLY when has_miss != 0 (saves PCIe bandwidth on ~70% of layers!)
};

struct MboxResp {
    unsigned seq;                   // written LAST after __threadfence_system() (by GPU self-answer or host serve_lane)
    int pad[3];
    int cpu[kMboxWin];              // 1 if part[t] holds CPU lane's weighted sum for token t, else 0
    float part[kMboxWin][kMboxDim];
};

}  // namespace mm3::k
