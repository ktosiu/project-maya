#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace maya::ds4 {

// ============================================================================
// #43: Dynamic LZ4 Fast Frame Codec (uses system liblz4.so.1 at ~3-5 GB/s on
// Zen 3 with zero build-time -dev dependency; fails closed with raw fallback).
// ============================================================================
struct Lz4Api {
    using BoundFn = int (*)(int);
    using FastFn = int (*)(const char*, char*, int, int, int);
    using DecompFn = int (*)(const char*, char*, int, int);
    BoundFn bound = nullptr;
    FastFn compress_fast = nullptr;
    DecompFn decompress_safe = nullptr;
    bool ok = false;

    static const Lz4Api& get() {
        static const Lz4Api api = [] {
            Lz4Api a;
#if !defined(_WIN32)
            void* h = ::dlopen("liblz4.so.1", RTLD_LAZY);
            if (!h) h = ::dlopen("/usr/lib/x86_64-linux-gnu/liblz4.so.1", RTLD_LAZY);
            if (h) {
                a.bound = reinterpret_cast<BoundFn>(::dlsym(h, "LZ4_compressBound"));
                a.compress_fast = reinterpret_cast<FastFn>(::dlsym(h, "LZ4_compress_fast"));
                a.decompress_safe = reinterpret_cast<DecompFn>(::dlsym(h, "LZ4_decompress_safe"));
                a.ok = a.bound && a.compress_fast && a.decompress_safe;
            }
#endif
            return a;
        }();
        return api;
    }
};

inline constexpr uint64_t kLz4FrameMagic = 0x0001345a4c345344ull;   // "DS4LZ4\x01\0"
inline constexpr uint32_t kLz4ChunkBytes = 16u << 20;               // 16 MiB frames (L3-friendly on Zen 3)

inline bool kv_compress_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_KV_COMPRESS");
        if (e != nullptr && std::atoi(e) == 0) return false;
        return Lz4Api::get().ok;
    }();
    return on;
}

inline int kv_lz4_accel() {
    static const int a = [] {
        const char* e = std::getenv("DS4_KV_LZ4_ACCEL");
        const int v = e ? std::atoi(e) : 1;
        return v >= 1 && v <= 64 ? v : 1;
    }();
    return a;
}

inline bool lz4_compress_buf(const uint8_t* src, size_t len, std::vector<uint8_t>& out) {
    out.clear();
    if (len == 0) return true;
    const Lz4Api& lz = Lz4Api::get();
    if (!lz.ok) return false;
    const uint32_t nframes = (uint32_t) ((len + kLz4ChunkBytes - 1) / kLz4ChunkBytes);
    const int accel = kv_lz4_accel();
    // Header: magic (8) + raw_bytes (8) + nframes (4) + pad (4)
    out.reserve(24 + len / 2);
    auto append_u64 = [&](uint64_t v) {
        const size_t at = out.size();
        out.resize(at + 8);
        std::memcpy(out.data() + at, &v, 8);
    };
    auto append_u32 = [&](uint32_t v) {
        const size_t at = out.size();
        out.resize(at + 4);
        std::memcpy(out.data() + at, &v, 4);
    };
    append_u64(kLz4FrameMagic);
    append_u64((uint64_t) len);
    append_u32(nframes);
    append_u32(0u);
    std::vector<char> tmp;
    for (uint32_t f = 0; f < nframes; ++f) {
        const size_t off = (size_t) f * kLz4ChunkBytes;
        const uint32_t flen = (uint32_t) std::min<size_t>(kLz4ChunkBytes, len - off);
        const int cap = lz.bound((int) flen);
        if (cap <= 0) return false;
        if ((int) tmp.size() < cap) tmp.resize((size_t) cap);
        const int clen = lz.compress_fast(reinterpret_cast<const char*>(src + off), tmp.data(), (int) flen, cap, accel);
        if (clen > 0 && (uint32_t) clen < flen) {
            append_u32(flen);
            append_u32((uint32_t) clen);
            const size_t at = out.size();
            out.resize(at + (size_t) clen);
            std::memcpy(out.data() + at, tmp.data(), (size_t) clen);
        } else {
            // Incompressible chunk: store raw with comp_len == 0 sentinel
            append_u32(flen);
            append_u32(0u);
            const size_t at = out.size();
            out.resize(at + (size_t) flen);
            std::memcpy(out.data() + at, src + off, (size_t) flen);
        }
    }
    return true;
}

inline bool lz4_decompress_buf(const uint8_t* src, size_t len, std::vector<uint8_t>& out) {
    out.clear();
    if (len < 24) return false;
    uint64_t magic = 0, raw_bytes = 0;
    uint32_t nframes = 0;
    std::memcpy(&magic, src, 8);
    std::memcpy(&raw_bytes, src + 8, 8);
    std::memcpy(&nframes, src + 16, 4);
    if (magic != kLz4FrameMagic) return false;
    if (raw_bytes == 0) return true;
    const Lz4Api& lz = Lz4Api::get();
    if (!lz.ok) return false;
    out.resize((size_t) raw_bytes);
    size_t in_off = 24, out_off = 0;
    for (uint32_t f = 0; f < nframes; ++f) {
        if (in_off + 8 > len) return false;
        uint32_t flen = 0, clen = 0;
        std::memcpy(&flen, src + in_off, 4);
        std::memcpy(&clen, src + in_off + 4, 4);
        in_off += 8;
        if (out_off + flen > (size_t) raw_bytes) return false;
        if (clen == 0) {
            if (in_off + flen > len) return false;
            std::memcpy(out.data() + out_off, src + in_off, flen);
            in_off += flen;
        } else {
            if (in_off + clen > len) return false;
            const int got = lz.decompress_safe(reinterpret_cast<const char*>(src + in_off),
                                               reinterpret_cast<char*>(out.data() + out_off), (int) clen, (int) flen);
            if (got != (int) flen) return false;
            in_off += clen;
        }
        out_off += flen;
    }
    return out_off == (size_t) raw_bytes && in_off == len;
}

// ============================================================================
// #45: Incremental Delta-Only DS4SLOT2 Codec
// Splits a DS4SLOT2 snapshot into its small tail (header + rings + compressors
// + checks) and its dominant per-source [ckv | ik] arrays, storing ONLY the
// new source rows [parent_rows[s] .. child_rows[s]) and new token suffix.
// Reconstruction produces the EXACT byte-for-byte DS4SLOT2 payload!
// ============================================================================
inline constexpr uint64_t kSlotBlobMagic  = 0x32544f4c53345344ull;   // "DS4SLOT2"
inline constexpr uint64_t kSlotDeltaMagic = 0x3141544c44345344ull;   // "DS4DLTA1"

struct SlotLayout {
    uint32_t n_layers = 0;
    uint32_t n_srcs = 0;
    uint32_t ckv_rb = 0;
    uint32_t ik_rb = 0;
    bool valid() const { return n_layers > 0 && n_srcs > 0 && ckv_rb > 0; }
};

struct ParsedSlot {
    std::string id;
    uint64_t n_toks = 0;
    size_t toks_off = 0;
    size_t pics_off = 0, pics_bytes = 0;
    size_t layers_off = 0, layers_bytes = 0;
    struct SrcSpan {
        uint64_t rows = 0;
        size_t ckv_off = 0, ckv_bytes = 0;
        size_t ik_off = 0, ik_bytes = 0;
    };
    std::vector<SrcSpan> srcs;
    size_t tail_off = 0, tail_bytes = 0;
};

inline bool kv_delta_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_KV_DELTA");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

// Parse a DS4SLOT2 blob using known SlotLayout; fails closed on any mismatch.
inline bool parse_ds4_slot(const uint8_t* data, size_t len, const SlotLayout& lay, ParsedSlot& p) {
    if (!lay.valid() || len < 48) return false;
    size_t off = 0;
    auto rd64 = [&](uint64_t& v) -> bool {
        if (off + 8 > len) return false;
        std::memcpy(&v, data + off, 8);
        off += 8;
        return true;
    };
    uint64_t magic = 0, il = 0;
    if (!rd64(magic) || magic != kSlotBlobMagic) return false;
    if (!rd64(il) || off + il > len) return false;
    p.id.assign(reinterpret_cast<const char*>(data + off), (size_t) il);
    off += (size_t) il;
    if (!rd64(p.n_toks) || off + p.n_toks * 4 > len) return false;
    p.toks_off = off;
    off += (size_t) p.n_toks * 4;
    p.pics_off = off;
    uint64_t np = 0;
    if (!rd64(np) || off + np * 24 > len) return false;
    off += (size_t) np * 24;
    p.pics_bytes = off - p.pics_off;
    p.layers_off = off;
    for (uint32_t i = 0; i < lay.n_layers; ++i) {
        uint64_t wb = 0, cn = 0;
        if (!rd64(wb) || off + wb > len) return false;
        off += (size_t) wb;
        if (!rd64(cn) || off + cn * 8 > len) return false;
        off += (size_t) cn * 8;
    }
    p.layers_bytes = off - p.layers_off;
    p.srcs.resize(lay.n_srcs);
    for (uint32_t s = 0; s < lay.n_srcs; ++s) {
        uint64_t rows = 0;
        if (!rd64(rows)) return false;
        const size_t cb = (size_t) rows * lay.ckv_rb;
        const size_t ib = (size_t) rows * lay.ik_rb;
        if (off + cb + ib > len) return false;
        p.srcs[s] = ParsedSlot::SrcSpan{rows, off, cb, off + cb, ib};
        off += cb + ib;
    }
    p.tail_off = off;
    if (len < off + 16) return false;
    uint64_t trail = 0;
    std::memcpy(&trail, data + len - 8, 8);
    if (trail != kSlotBlobMagic) return false;
    p.tail_bytes = len - off;   // includes nc, checks, and trailing kSlotBlobMagic
    return true;
}

// Encode child DS4SLOT2 as an incremental delta relative to parent DS4SLOT2.
// Stores ONLY tokens[parent.n_toks..child.n_toks) and per-source ckv/ik rows [parent.rows[s]..child.rows[s]).
inline bool slot_delta_encode(const uint8_t* parent, size_t parent_len,
                              const uint8_t* child, size_t child_len,
                              const SlotLayout& lay, uint64_t parent_key,
                              std::vector<uint8_t>& out) {
    out.clear();
    ParsedSlot pp, cp;
    if (!parse_ds4_slot(parent, parent_len, lay, pp) || !parse_ds4_slot(child, child_len, lay, cp)) return false;
    if (pp.id != cp.id || cp.n_toks <= pp.n_toks) return false;
    // Verify prefix token bytes match exactly (fail-closed!)
    if (std::memcmp(parent + pp.toks_off, child + cp.toks_off, (size_t) pp.n_toks * 4) != 0) return false;
    for (uint32_t s = 0; s < lay.n_srcs; ++s)
        if (cp.srcs[s].rows < pp.srcs[s].rows) return false;

    auto put = [&](const void* src, size_t b) {
        const size_t at = out.size();
        out.resize(at + b);
        if (b > 0) std::memcpy(out.data() + at, src, b);
    };
    auto put64 = [&](uint64_t v) { put(&v, 8); };
    auto put32 = [&](uint32_t v) { put(&v, 4); };

    put64(kSlotDeltaMagic);
    put64(parent_key);
    put32(lay.n_layers);
    put32(lay.n_srcs);
    put32(lay.ckv_rb);
    put32(lay.ik_rb);
    put64(pp.n_toks);
    put64(cp.n_toks);
    // Token suffix only
    const size_t new_tok_bytes = (size_t) (cp.n_toks - pp.n_toks) * 4;
    put(child + cp.toks_off + (size_t) pp.n_toks * 4, new_tok_bytes);
    // Pics, layers (rings + compressors), and tail checks
    put64((uint64_t) cp.pics_bytes);
    put(child + cp.pics_off, cp.pics_bytes);
    put64((uint64_t) cp.layers_bytes);
    put(child + cp.layers_off, cp.layers_bytes);
    // Incremental source rows only!
    for (uint32_t s = 0; s < lay.n_srcs; ++s) {
        const uint64_t pr = pp.srcs[s].rows, cr = cp.srcs[s].rows, dr = cr - pr;
        put64(pr);
        put64(cr);
        if (dr > 0) {
            put(child + cp.srcs[s].ckv_off + (size_t) pr * lay.ckv_rb, (size_t) dr * lay.ckv_rb);
            if (lay.ik_rb > 0)
                put(child + cp.srcs[s].ik_off + (size_t) pr * lay.ik_rb, (size_t) dr * lay.ik_rb);
        }
    }
    put64((uint64_t) cp.tail_bytes);
    put(child + cp.tail_off, cp.tail_bytes);
    put64(kSlotDeltaMagic);
    return true;
}

// Reconstruct exact byte-for-byte child DS4SLOT2 from parent DS4SLOT2 + delta payload.
inline bool slot_delta_apply(const uint8_t* parent, size_t parent_len,
                             const uint8_t* delta, size_t delta_len,
                             std::vector<uint8_t>& out) {
    out.clear();
    if (delta_len < 64) return false;
    size_t off = 0;
    auto rd64 = [&](uint64_t& v) -> bool {
        if (off + 8 > delta_len) return false;
        std::memcpy(&v, delta + off, 8);
        off += 8;
        return true;
    };
    auto rd32 = [&](uint32_t& v) -> bool {
        if (off + 4 > delta_len) return false;
        std::memcpy(&v, delta + off, 4);
        off += 4;
        return true;
    };
    uint64_t magic = 0, parent_key = 0, p_toks = 0, c_toks = 0;
    SlotLayout lay;
    if (!rd64(magic) || magic != kSlotDeltaMagic) return false;
    if (!rd64(parent_key) || !rd32(lay.n_layers) || !rd32(lay.n_srcs) || !rd32(lay.ckv_rb) || !rd32(lay.ik_rb))
        return false;
    if (!rd64(p_toks) || !rd64(c_toks) || c_toks <= p_toks) return false;

    ParsedSlot pp;
    if (!parse_ds4_slot(parent, parent_len, lay, pp) || pp.n_toks != p_toks) return false;

    const size_t suffix_tok_bytes = (size_t) (c_toks - p_toks) * 4;
    if (off + suffix_tok_bytes > delta_len) return false;
    const uint8_t* suffix_toks = delta + off;
    off += suffix_tok_bytes;

    uint64_t pics_bytes = 0, layers_bytes = 0;
    if (!rd64(pics_bytes) || off + pics_bytes > delta_len) return false;
    const uint8_t* pics_ptr = delta + off;
    off += (size_t) pics_bytes;

    if (!rd64(layers_bytes) || off + layers_bytes > delta_len) return false;
    const uint8_t* layers_ptr = delta + off;
    off += (size_t) layers_bytes;

    struct DeltaSrc {
        uint64_t pr = 0, cr = 0;
        const uint8_t* dckv = nullptr;
        const uint8_t* dik = nullptr;
    };
    std::vector<DeltaSrc> dsrcs(lay.n_srcs);
    size_t total_src_bytes = 0;
    for (uint32_t s = 0; s < lay.n_srcs; ++s) {
        if (!rd64(dsrcs[s].pr) || !rd64(dsrcs[s].cr)) return false;
        if (dsrcs[s].pr != pp.srcs[s].rows || dsrcs[s].cr < dsrcs[s].pr) return false;
        const uint64_t dr = dsrcs[s].cr - dsrcs[s].pr;
        const size_t dcb = (size_t) dr * lay.ckv_rb, dib = (size_t) dr * lay.ik_rb;
        if (off + dcb + dib > delta_len) return false;
        dsrcs[s].dckv = delta + off;
        dsrcs[s].dik = delta + off + dcb;
        off += dcb + dib;
        total_src_bytes += 8 + (size_t) dsrcs[s].cr * ((size_t) lay.ckv_rb + lay.ik_rb);
    }
    uint64_t tail_bytes = 0;
    if (!rd64(tail_bytes) || off + tail_bytes + 8 != delta_len) return false;
    const uint8_t* tail_ptr = delta + off;
    off += (size_t) tail_bytes;
    uint64_t trail = 0;
    if (!rd64(trail) || trail != kSlotDeltaMagic) return false;

    // Reassemble exact DS4SLOT2
    out.reserve(24 + pp.id.size() + (size_t) c_toks * 4 + (size_t) pics_bytes + (size_t) layers_bytes +
                total_src_bytes + (size_t) tail_bytes);
    auto put = [&](const void* src, size_t b) {
        const size_t at = out.size();
        out.resize(at + b);
        if (b > 0) std::memcpy(out.data() + at, src, b);
    };
    auto put64 = [&](uint64_t v) { put(&v, 8); };

    put64(kSlotBlobMagic);
    put64((uint64_t) pp.id.size());
    put(pp.id.data(), pp.id.size());
    put64(c_toks);
    put(parent + pp.toks_off, (size_t) p_toks * 4);
    put(suffix_toks, suffix_tok_bytes);
    put(pics_ptr, (size_t) pics_bytes);
    put(layers_ptr, (size_t) layers_bytes);
    for (uint32_t s = 0; s < lay.n_srcs; ++s) {
        put64(dsrcs[s].cr);
        if (dsrcs[s].cr == 0) continue;
        // ckv: [parent prefix | delta suffix]
        const size_t pcb = (size_t) dsrcs[s].pr * lay.ckv_rb;
        const size_t dcb = (size_t) (dsrcs[s].cr - dsrcs[s].pr) * lay.ckv_rb;
        put(parent + pp.srcs[s].ckv_off, pcb);
        put(dsrcs[s].dckv, dcb);
        // ik: [parent prefix | delta suffix]
        if (lay.ik_rb > 0) {
            const size_t pib = (size_t) dsrcs[s].pr * lay.ik_rb;
            const size_t dib = (size_t) (dsrcs[s].cr - dsrcs[s].pr) * lay.ik_rb;
            put(parent + pp.srcs[s].ik_off, pib);
            put(dsrcs[s].dik, dib);
        }
    }
    put(tail_ptr, (size_t) tail_bytes);
    return true;
}

}  // namespace maya::ds4
