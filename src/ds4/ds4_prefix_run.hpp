// A prompt read in runs, its snapshots kept (DS4_PREFIX_RUN with DS4_PREFIX_SEGMENT): where the piece that starts at
// `done` ends, and the boundaries it keeps on the way.
//
// Without runs a read is cut at every boundary of DS4_PREFIX_SEGMENT tokens (2048 by default) and takes its
// snapshot there: every cut drains the pipeline and fills it again.  With runs a piece reads on to its run's end and
// keeps the boundaries inside it as points on the way (Model::feed_marks with `own`); each is saved in place from its
// point after the read (Model::slot_save_at).  The state in the model does not go back for it: going back drops the
// points past where it went.
//
// A read's result depends on how it was chunked: the replay is exact because the cold read's last piece and the replay's
// suffix read are the same call with the same chunks.  So a run stops at the last boundary inside the prompt and the rest
// is a piece of its own - unless the rest may ride in the run (`through_end`): then the run reads on to the prompt's end,
// keeps that boundary as its last point, and chunks the rows from it exactly as the piece of their own would be, the call
// the replay makes from that boundary (Model::feed_marks's `tail_at`) - the same rows in the same chunks, so the replay's
// own case is exact either way, and one boundary fewer is paid for (every piece fills and drains the pipeline again).
// `through_end` is the caller's to say: the model reads that call in chunks only from a length it decides.  A run's end is
// a boundary, or the prompt's end under `through_end`.
//
// Which chunks a run reads with is DS4_PREFIX_RUN_CHUNK's (ds4_main.cpp): with the cuts' own, the read in runs is the
// read with cuts bit for bit; with the prompt's own chunks, it is another rounding - and the replay's own case is exact
// with either, since it is that one call from that one saved state.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace maya::ds4 {

// the points a read keeps on the way at most (the layers' snapshot sets, less the one before the read's last row)
constexpr int kPointsCap = 7;

struct RunPlan {
    int64_t upto = 0;               // the piece reads [done, upto)
    std::vector<int64_t> points;    // the boundaries it keeps on the way, in order
    bool run = false;              // false: a cut at the next boundary, as without runs (points is empty then)
};

// the boundaries a piece that starts at `done` and reads n tokens keeps on the way: the multiples of `segment` that
// lie at least two rows inside it (a point is past the first token and short of the last), in order
inline std::vector<int64_t> run_points(int64_t done, int64_t n, int64_t segment) {
    std::vector<int64_t> v;
    if (segment <= 0) return v;
    for (int64_t p = (done / segment + 1) * segment; p + 1 < done + n; p += segment) v.push_back(p);
    return v;
}

// The piece of a read that starts at `done` of a prompt of `total` tokens.  Without runs (`run` 0): to the next
// boundary, or the prompt's end.  With runs: to its run's end and the boundaries inside it kept on the way, so long as
// there is one (a run of one boundary is a cut).  A run ends on a boundary - its length is shortened to the last whole
// number of segments in `run`, and a length under two segments keeps no run at all - or, under `through_end`, at the
// prompt's end.  No run reads past the last boundary
// inside the prompt (a prompt that ends on a boundary keeps its last segment whole): the rest is a piece of its own,
// as without runs - unless `through_end`: the rest rides in the run, which then ends at the prompt's end, that boundary
// its last point.  `limit`: a stop the read has to take before the
// run's end (the request's next restore point, the piece's own size; at or before `done`: none) - the piece ends
// there, the boundaries before it on the way; a boundary one row before that end could not be a point, so the piece
// ends at it, as a cut does.  At most `max_points` are kept: the piece ends at the boundary after the last of them.
inline RunPlan prefix_run_plan(int64_t done, int64_t total, int64_t segment, int64_t run, int max_points, int64_t limit,
                               bool through_end = false) {
    RunPlan p;
    if (segment <= 0 || done < 0 || total <= done) return p;
    const int64_t next = (done / segment + 1) * segment;
    p.upto = std::min(total, next);
    const int64_t r = (run / segment) * segment;   // a run's length in whole segments (0: none)
    if (r <= 0 || max_points <= 0) return p;
    // the last boundary inside the prompt: a replay restores from the longest boundary short of its end, and the piece
    // after it must be the call the replay makes.  The run stops there and the rest is a piece of its own (a prompt that
    // ends on a boundary keeps its last segment whole) - or, the rest riding in it, reads on to the prompt's end with
    // that boundary its last point
    const int64_t last = (total - 1) / segment * segment;
    int64_t end = (done / r + 1) * r;
    if (end > total) end = total;
    if (end > last && !through_end) end = last;
    if (limit > done && limit < end) end = limit;
    if (end > next && (end - 1) % segment == 0) --end;
    if (end <= next + 1) return p;
    if (run_points(done, end - done, segment).size() > (size_t) max_points) end = next + (int64_t) max_points * segment;
    p.points = run_points(done, end - done, segment);
    if (p.points.empty()) return p;
    p.upto = end;
    p.run = true;
    return p;
}

// Tiered prefix-replay capture policy (DS4_KV_SPARSE_CAPTURE=1):
// When milestone <= 0, every segment boundary is stored (legacy behavior).
// When milestone > 0 (e.g. 16384), keep all 2K boundaries in the first `milestone` tokens (shared starts),
// all 2K boundaries within `milestone` tokens of the prompt tail (dense active growth), and `milestone` multiples
// across the middle. Cuts 192K RAM footprint ~4x while keeping exact 2K granularity at head and tail.
inline bool kv_should_capture(int64_t pos, int64_t total, int64_t milestone) {
    if (milestone <= 0) return true;
    if (pos <= milestone) return true;
    if (total > pos && (total - pos) <= milestone) return true;
    return (pos % milestone) == 0;
}

}  // namespace maya::ds4
