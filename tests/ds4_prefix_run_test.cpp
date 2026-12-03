// tests/ds4_prefix_run_test.cpp: a prompt read in runs (DS4_PREFIX_RUN with DS4_PREFIX_SEGMENT) - where a piece ends and
// the boundaries it keeps on the way; a run that is one boundary is a cut; a run ends on a boundary and never past the
// last boundary inside the prompt - or, the prompt's rest riding in it, at the prompt's end with that boundary its last
// point; a boundary at the last token's own position ends the piece there; a stop the read must take ends the run; at
// most kPointsCap points a run.
//
//     g++ -std=c++20 -O2 -Wall -Wextra -Isrc/ds4 tests/ds4_prefix_run_test.cpp -o /tmp/ds4_prefix_run_test
//     /tmp/ds4_prefix_run_test
#include "ds4_prefix_run.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

using namespace maya::ds4;

static const std::vector<int64_t> all = {2048, 4096, 6144, 8192, 10240, 12288, 14336};

int main() {
    const int64_t S = 2048, R = 16384;
    {   // the boundaries a piece keeps: at least two rows inside it
        assert((run_points(0, 16384, S) == all));
        assert((run_points(0, 4096, S) == std::vector<int64_t>{2048}));
        assert(run_points(0, 2049, S).empty());                 // 2048 is the last token's own position: not a point
        assert((run_points(0, 2050, S) == std::vector<int64_t>{2048}));
        assert((run_points(10000, 1215, S) == std::vector<int64_t>{10240}));   // a piece that starts inside a segment
        assert(run_points(0, 16384, 0).empty());
    }
    {   // a run keeps the seven boundaries inside it and ends at its own end
        RunPlan p = prefix_run_plan(0, 101215, S, R, kPointsCap, 0);
        assert(p.run && p.upto == 16384 && (p.points == all));
        p = prefix_run_plan(16384, 101215, S, R, kPointsCap, 0);
        assert(p.run && p.upto == 32768);
        assert((p.points == std::vector<int64_t>{18432, 20480, 22528, 24576, 26624, 28672, 30720}));
        p = prefix_run_plan(2048, 101215, S, R, kPointsCap, 0);        // a piece that starts on a boundary
        assert(p.run && p.upto == 16384);
    }
    {   // no run past the prompt's last boundary: the rest is a piece of its own, as without runs
        RunPlan p = prefix_run_plan(32768, 40000, S, R, kPointsCap, 0);   // the last boundary is 38912
        assert(p.run && p.upto == 38912 && (p.points == std::vector<int64_t>{34816, 36864}));
        p = prefix_run_plan(38912, 40000, S, R, kPointsCap, 0);
        assert(!p.run && p.upto == 40000 && p.points.empty());
        p = prefix_run_plan(98304, 101215, S, R, kPointsCap, 0);        // the last boundary at the run's end: a cut
        assert(!p.run && p.upto == 100352 && p.points.empty());
        p = prefix_run_plan(100352, 101215, S, R, kPointsCap, 0);
        assert(!p.run && p.upto == 101215 && p.points.empty());
    }
    {   // a prompt that ends on a boundary: the last segment is a piece of its own - a replay restores from the last
        // boundary inside the prompt, and the piece after it must be the call the replay makes
        RunPlan p = prefix_run_plan(0, 10240, S, R, kPointsCap, 0);
        assert(p.run && p.upto == 8192);
        assert((p.points == std::vector<int64_t>{2048, 4096, 6144}));
        p = prefix_run_plan(8192, 10240, S, R, kPointsCap, 0);
        assert(!p.run && p.upto == 10240 && p.points.empty());
        p = prefix_run_plan(16384, 24576, S, R, kPointsCap, 0);       // the check's own prompt: twelve segments
        assert(p.run && p.upto == 22528 && (p.points == std::vector<int64_t>{18432, 20480}));
        p = prefix_run_plan(22528, 24576, S, R, kPointsCap, 0);
        assert(!p.run && p.upto == 24576 && p.points.empty());
        p = prefix_run_plan(0, 10241, S, R, kPointsCap, 0);             // one token more: the boundary is inside
        assert(p.run && p.upto == 10240);
        assert((p.points == std::vector<int64_t>{2048, 4096, 6144, 8192}));
        p = prefix_run_plan(10240, 10241, S, R, kPointsCap, 0);         // ... and the last token is a piece of its own
        assert(!p.run && p.upto == 10241 && p.points.empty());
    }
    {   // the prompt's rest after its last boundary rides in the run that reaches it (`through_end`): the run ends at the
        // prompt's end, that boundary its last point; without it, the same prompts as before
        const int64_t C = kPointsCap;
        RunPlan p = prefix_run_plan(0, 2702, S, R, C, 0, true);                 // one boundary, then 654 tokens
        assert(p.run && p.upto == 2702 && (p.points == std::vector<int64_t>{2048}));
        p = prefix_run_plan(0, 2702, S, R, C, 0);                                // as before: a cut, and the rest alone
        assert(!p.run && p.upto == 2048 && p.points.empty());
        p = prefix_run_plan(0, 10240, S, R, C, 0, true);                          // five segments: four points, the last one's
        assert(p.run && p.upto == 10240);                                        // tail riding in the run
        assert((p.points == std::vector<int64_t>{2048, 4096, 6144, 8192}));
        p = prefix_run_plan(0, 10240, S, R, C, 0);
        assert(p.run && p.upto == 8192 && (p.points == std::vector<int64_t>{2048, 4096, 6144}));
        p = prefix_run_plan(0, 24576, S, R, C, 0, true);                          // twelve segments: two runs, the second through
        assert(p.run && p.upto == 16384 && p.points.size() == 7);                 // the end
        p = prefix_run_plan(16384, 24576, S, R, C, 0, true);
        assert(p.run && p.upto == 24576 && (p.points == std::vector<int64_t>{18432, 20480, 22528}));
        p = prefix_run_plan(22528, 24576, S, R, C, 0, true);                      // (the last boundary itself: no run)
        assert(!p.run && p.upto == 24576 && p.points.empty());
        p = prefix_run_plan(0, 4097, S, R, C, 0, true);                           // one token past a boundary: as before, the
        assert(p.run && p.upto == 4096 && (p.points == std::vector<int64_t>{2048}));   // last token a piece of its own
        p = prefix_run_plan(0, 10240, S, R, C, 5000, true);                       // a stop the read must take: the run ends there
        assert(p.run && p.upto == 5000 && (p.points == std::vector<int64_t>{2048, 4096}));
        p = prefix_run_plan(0, 10240, S, R, C, 5000);
        assert(p.run && p.upto == 5000 && (p.points == std::vector<int64_t>{2048, 4096}));
        p = prefix_run_plan(32768, 40000, S, R, C, 0, true);                       // the run's own end past the prompt: to the
        assert(p.run && p.upto == 40000);                                        // prompt's end, three points in
        assert((p.points == std::vector<int64_t>{34816, 36864, 38912}));
        p = prefix_run_plan(32768, 40000, S, R, C, 0);
        assert(p.run && p.upto == 38912 && (p.points == std::vector<int64_t>{34816, 36864}));
        p = prefix_run_plan(0, 2048, S, R, C, 0, true);                           // (no boundary inside: a piece, as ever)
        assert(!p.run && p.upto == 2048 && p.points.empty());
        p = prefix_run_plan(16384, 17000, S, R, C, 0, true);                       // (the last boundary at the piece's start)
        assert(!p.run && p.upto == 17000 && p.points.empty());
    }
    {   // a run of one boundary, or of none, is a cut
        RunPlan p = prefix_run_plan(0, 3000, S, S, kPointsCap, 0);
        assert(!p.run && p.upto == 2048 && p.points.empty());
        p = prefix_run_plan(0, 2000, S, R, kPointsCap, 0);
        assert(!p.run && p.upto == 2000 && p.points.empty());          // the prompt is shorter than a boundary
        p = prefix_run_plan(0, 101215, S, 0, kPointsCap, 0);
        assert(!p.run && p.upto == 2048);                              // no runs asked for
        p = prefix_run_plan(0, 101215, S, R, 0, 0);
        assert(!p.run && p.upto == 2048);                              // the model keeps no points
    }
    {   // a stop the read must take ends the run there, the boundaries before it on the way
        RunPlan p = prefix_run_plan(0, 101215, S, R, kPointsCap, 10000);
        assert(p.run && p.upto == 10000);
        assert((p.points == std::vector<int64_t>{2048, 4096, 6144, 8192}));
        p = prefix_run_plan(0, 101215, S, R, kPointsCap, 4096);        // the stop on a boundary: the one before it kept
        assert(p.run && p.upto == 4096 && (p.points == std::vector<int64_t>{2048}));
        p = prefix_run_plan(0, 101215, S, R, kPointsCap, 2049);        // ... one row after a boundary: the boundary
        assert(!p.run && p.upto == 2048 && p.points.empty());           // is where the piece ends: a cut
        p = prefix_run_plan(2048, 101215, S, R, kPointsCap, 2048);
        assert(p.run && p.upto == 16384);                              // a limit at or before the start: none
    }
    {   // at most the points the model keeps: the piece ends at the boundary after the last of them
        RunPlan p = prefix_run_plan(0, 101215, S, R, 4, 0);
        assert(p.run && p.upto == 10240);
        assert((p.points == std::vector<int64_t>{2048, 4096, 6144, 8192}));
        p = prefix_run_plan(10000, 101215, S, R, 1, 0);                 // a piece that starts inside a segment
        assert(p.run && p.upto == 12288 && (p.points == std::vector<int64_t>{10240}));
    }
    {   // a run ends on a boundary: its length in whole segments, never between two
        RunPlan p = prefix_run_plan(0, 20000, S, 4096, kPointsCap, 0);
        assert(p.run && p.upto == 4096 && (p.points == std::vector<int64_t>{2048}));
        p = prefix_run_plan(0, 101215, S, 6500, kPointsCap, 0);        // 6500: three segments' run, two points
        assert(p.run && p.upto == 6144 && (p.points == std::vector<int64_t>{2048, 4096}));
        p = prefix_run_plan(0, 101215, S, 3000, kPointsCap, 0);        // under two segments: no run, a cut
        assert(!p.run && p.upto == 2048 && p.points.empty());
    }
    {   // tiered sparse capture policy
        assert(kv_should_capture(2048, 194000, 0));
        assert(kv_should_capture(18432, 194000, 0));
        const int64_t M = 16384, T = 194000;
        // head <= M: all kept
        assert(kv_should_capture(2048, T, M));
        assert(kv_should_capture(8192, T, M));
        assert(kv_should_capture(16384, T, M));
        // middle: only multiples of M kept
        assert(!kv_should_capture(18432, T, M));
        assert(!kv_should_capture(30720, T, M));
        assert(kv_should_capture(32768, T, M));
        assert(kv_should_capture(163840, T, M));
        // tail within M of T: all kept
        assert(kv_should_capture(178176, T, M));
        assert(kv_should_capture(192512, T, M));
        // count saved over 94 boundaries at 194K: should be ~26 instead of 94
        int kept = 0;
        for (int64_t pos = 2048; pos < T; pos += 2048) kept += kv_should_capture(pos, T, M) ? 1 : 0;
        assert(kept >= 24 && kept <= 30);
    }
    std::puts("prefix run plan: ok");
    return 0;
}
