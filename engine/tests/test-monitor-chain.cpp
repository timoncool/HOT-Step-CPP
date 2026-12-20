// Unit test for the live monitor's DSP (tools/monitor-chain.h): every stage is
// heard in order, bypass and A/B stay latency-aligned and ramp, the loop wraps.
#include "../tools/monitor-chain.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

static int run_case(const std::vector<float> & gains, int n) {
    std::vector<float> sL(n), sR(n), oL(n), oR(n);
    for (int i = 0; i < n; i++) { sL[i] = 0.001f * (float)(i % 97 + 1); sR[i] = -sL[i]; }
    std::vector<float> refL = sL;
    float want = 1.0f;
    for (float g : gains) want *= g;
    MonitorChainDsp dsp;
    dsp.configure(std::vector<int>(gains.size(), 0), 48000);
    dsp.run(sL.data(), sR.data(), oL.data(), oR.data(), n, 4096,
        [&](size_t pi, float * iL, float * iR, float * dL, float * dR, int c, int) {
            for (int k = 0; k < c; k++) { dL[k] = iL[k] * gains[pi]; dR[k] = iR[k] * gains[pi]; }
        });
    double worst = 0; float got = 0;
    for (int i = 0; i < n; i++) {
        float r = oL[i] / refL[i];
        double e = std::fabs(r - want);
        if (e > worst) { worst = e; got = r; }
        e = std::fabs(oR[i] / -refL[i] - want);
        if (e > worst) { worst = e; got = oR[i] / -refL[i]; }
    }
    bool ok = worst < 1e-4 * want;
    printf("%s: stages=%zu n=%d want x%g worst got x%g\n", ok ? "PASS" : "FAIL", gains.size(), n, want,
           worst == 0 ? want : got);
    return ok ? 0 : 1;
}

// Non-commutative stages: stage k computes y = x * g[k] + (k + 1), so the
// expected output depends on stage order. With in_place, out aliases src.
static int run_order_case(const std::vector<float> & gains, int n, bool in_place) {
    std::vector<float> sL(n), sR(n), oL(n), oR(n);
    for (int i = 0; i < n; i++) { sL[i] = 0.001f * (float)(i % 97 + 1); sR[i] = -sL[i]; }
    std::vector<double> wantL(n), wantR(n);
    for (int i = 0; i < n; i++) {
        double l = sL[i], r = sR[i];
        for (size_t k = 0; k < gains.size(); k++) { l = l * gains[k] + (double)(k + 1); r = r * gains[k] + (double)(k + 1); }
        wantL[i] = l; wantR[i] = r;
    }
    float * outL = in_place ? sL.data() : oL.data();
    float * outR = in_place ? sR.data() : oR.data();
    MonitorChainDsp dsp;
    dsp.configure(std::vector<int>(gains.size(), 0), 48000);
    dsp.run(sL.data(), sR.data(), outL, outR, n, 4096,
        [&](size_t pi, float * iL, float * iR, float * dL, float * dR, int c, int) {
            for (int k = 0; k < c; k++) {
                dL[k] = iL[k] * gains[pi] + (float)(pi + 1);
                dR[k] = iR[k] * gains[pi] + (float)(pi + 1);
            }
        });
    double worst = 0; int at = 0; double gotv = 0, wantv = 0;
    for (int i = 0; i < n; i++) {
        double e = std::fabs(outL[i] - wantL[i]);
        if (e > worst) { worst = e; at = i; gotv = outL[i]; wantv = wantL[i]; }
        e = std::fabs(outR[i] - wantR[i]);
        if (e > worst) { worst = e; at = i; gotv = outR[i]; wantv = wantR[i]; }
    }
    bool ok = worst < 1e-3;
    printf("%s: order stages=%zu n=%d in_place=%d worst |err|=%g at %d (got %g want %g)\n", ok ? "PASS" : "FAIL",
           gains.size(), n, in_place ? 1 : 0, worst, at, gotv, wantv);
    return ok ? 0 : 1;
}

// Block sizes: the live monitor feeds whatever block the audio device asks for,
// so run a stateful chain at odd sizes against a one-block reference. Input is
// a 0.5 s decaying burst, then 1 s of silence. Stage 0 is a one-pole lowpass
// whose state crosses block edges; with flush on it zeroes |y| < 1e-20, as a
// well-behaved plugin does (nothing in the host sets FTZ/DAZ). Every size must
// match the reference bit for bit, stay finite, hold no subnormals and end in
// exact silence. The flush-off run must produce subnormals, which proves the
// counter works and shows the cost of a tail that never reaches zero.
static int run_block_case(const std::vector<int> & sizes) {
    const int n = 72000, burst = 24000;
    std::vector<float> in(n, 0.0f);
    for (int i = 0; i < burst; i++) in[i] = 0.5f * std::exp(-i / 4000.0f) * std::sin(i * 0.05f);

    auto run = [&](int chunk, bool flush, std::vector<float> & oL, std::vector<float> & oR, double & ns) {
        std::vector<float> sL = in, sR = in;
        oL.assign(n, 0.0f); oR.assign(n, 0.0f);
        float yL = 0.0f, yR = 0.0f;
        MonitorChainDsp dsp;
        dsp.configure({ 0, 0 }, 48000);
        auto t0 = std::chrono::steady_clock::now();
        dsp.run(sL.data(), sR.data(), oL.data(), oR.data(), n, chunk,
            [&](size_t pi, float * iL, float * iR, float * dL, float * dR, int c, int) {
                for (int k = 0; k < c; k++) {
                    if (pi == 0) {
                        yL += 0.01f * (iL[k] - yL);
                        yR += 0.01f * (-iR[k] - yR);
                        if (flush && std::fabs(yL) < 1e-20f) yL = 0.0f;
                        if (flush && std::fabs(yR) < 1e-20f) yR = 0.0f;
                        dL[k] = yL; dR[k] = yR;
                    } else {
                        dL[k] = iL[k] * 0.5f; dR[k] = iR[k] * 0.5f;
                    }
                }
            });
        ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / n;
    };
    auto count = [&](const std::vector<float> & v, int & nonfin, int & subn) {
        for (float x : v) {
            if (!std::isfinite(x)) nonfin++;
            else if (std::fpclassify(x) == FP_SUBNORMAL) subn++;
        }
    };

    int f = 0;
    double ns;
    std::vector<float> refL, refR, oL, oR;
    run(n, true, refL, refR, ns);
    for (int chunk : sizes) {
        run(chunk, true, oL, oR, ns);
        int nonfin = 0, subn = 0;
        count(oL, nonfin, subn); count(oR, nonfin, subn);
        bool exact = std::memcmp(oL.data(), refL.data(), n * sizeof(float)) == 0 &&
                     std::memcmp(oR.data(), refR.data(), n * sizeof(float)) == 0;
        bool silent = true;
        for (int i = n - 4800; i < n; i++) silent = silent && oL[i] == 0.0f && oR[i] == 0.0f;
        bool ok = exact && nonfin == 0 && subn == 0 && silent;
        printf("%s: block=%d bit-exact=%d nonfinite=%d subnormal=%d tail-silent=%d %.2f ns/sample\n",
               ok ? "PASS" : "FAIL", chunk, exact, nonfin, subn, silent, ns);
        f += ok ? 0 : 1;
    }
    run(441, false, oL, oR, ns);
    int nonfin = 0, subn = 0;
    count(oL, nonfin, subn); count(oR, nonfin, subn);
    bool ok = subn > 0 && nonfin == 0;
    printf("%s: block=441 flush=off subnormal=%d (want > 0, proves the counter) %.2f ns/sample\n",
           ok ? "PASS" : "FAIL", subn, ns);
    return f + (ok ? 0 : 1);
}

// Fake plugins for the latency cases: stage k delays its input by lat[k] (as a
// lookahead plugin does, and reports it) and then computes y = x * g[k] + c[k],
// which does not commute, so stage order shows in the output.
struct FakeChain {
    std::vector<int> lat;
    std::vector<float> g, c;
    std::vector<MonitorDelay> d;
    std::vector<float> tL, tR;
    FakeChain(std::vector<int> l, std::vector<float> gg, std::vector<float> cc) : lat(l), g(gg), c(cc), d(l.size()) {
        for (size_t k = 0; k < lat.size(); k++) d[k].set(lat[k]);
    }
    void operator()(size_t k, float * iL, float * iR, float * oL, float * oR, int n, int) {
        tL.resize(n); tR.resize(n);
        d[k].run(iL, iR, tL.data(), tR.data(), n);
        for (int i = 0; i < n; i++) { oL[i] = tL[i] * g[k] + c[k]; oR[i] = tR[i] * g[k] + c[k]; }
    }
};

static std::vector<float> test_signal(int n) {
    std::vector<float> s(n);
    for (int i = 0; i < n; i++) s[i] = 0.4f * std::sin(i * 0.031f) + 0.1f * std::sin(i * 0.47f);
    return s;
}

// Runs dsp over in (as L, and -in as R) in blocks cut from sizes, cycling.
template <typename F>
static void run_blocks(MonitorChainDsp & dsp, const std::vector<float> & in, std::vector<float> & oL,
                       std::vector<float> & oR, const std::vector<int> & sizes, F && plugin) {
    const int n = (int)in.size();
    std::vector<float> sR(n);
    for (int i = 0; i < n; i++) sR[i] = -in[i];
    oL.assign(n, 0.0f); oR.assign(n, 0.0f);
    for (int pos = 0, b = 0; pos < n; b++) {
        int c = std::min(sizes[b % sizes.size()], n - pos);
        dsp.run(in.data() + pos, sR.data() + pos, oL.data() + pos, oR.data() + pos, c, 4096, plugin);
        pos += c;
    }
}

// All stages bypassed, and A/B on raw, must each equal the input delayed by the
// latency sum, bit for bit, at any block size.
static int run_bypass_all_case() {
    const std::vector<int> lat = { 3, 0, 17, 64 };
    const int total = 84, n = 20000;
    std::vector<float> in = test_signal(n), want(n, 0.0f), oL, oR;
    for (int i = total; i < n; i++) want[i] = in[i - total];
    int f = 0;
    for (int mode = 0; mode < 2; mode++) {
        for (int blk : { 1, 37, 441, 4096 }) {
            FakeChain fc(lat, { 2, 3, 5, 7 }, { 0.1f, 0.2f, 0.3f, 0.4f });
            MonitorChainDsp dsp;
            dsp.configure(lat, 48000);
            if (mode == 0) for (auto & m : dsp.mix) m.jump(0.0f);
            else dsp.ab.jump(0.0f);
            run_blocks(dsp, in, oL, oR, { blk }, fc);
            bool exact = std::memcmp(oL.data(), want.data(), n * sizeof(float)) == 0;
            for (int i = 0; i < n && exact; i++) exact = oR[i] == -want[i];
            printf("%s: %s block=%d latency=%d output == input delayed by %d, bit for bit\n", exact ? "PASS" : "FAIL",
                   mode == 0 ? "all-bypassed" : "ab=raw", blk, dsp.latency(), total);
            f += exact ? 0 : 1;
        }
    }
    return f;
}

// Every bypass mask over four latency stages: the output is the active stages
// applied in chain order to the input delayed by the latency sum, bit for bit.
static int run_mask_case() {
    const std::vector<int> lat = { 5, 0, 11, 2 };
    const std::vector<float> g = { 2, 3, 0.5f, 7 }, c = { 0.1f, -0.2f, 0.3f, 0.05f };
    const int total = 18, n = 6000;
    std::vector<float> in = test_signal(n), oL, oR;
    int bad = 0;
    for (int mask = 0; mask < 16; mask++) {
        FakeChain fc(lat, g, c);
        MonitorChainDsp dsp;
        dsp.configure(lat, 48000);
        for (int k = 0; k < 4; k++) if (mask & (1 << k)) dsp.mix[k].jump(0.0f);
        run_blocks(dsp, in, oL, oR, { 441, 37 }, fc);
        int wrong = 0;
        for (int i = total; i < n; i++) {
            float l = in[i - total], r = -in[i - total];
            for (int k = 0; k < 4; k++) if (!(mask & (1 << k))) { l = l * g[k] + c[k]; r = r * g[k] + c[k]; }
            if (oL[i] != l || oR[i] != r) wrong++;
        }
        if (wrong) { printf("FAIL: bypass mask=0x%x wrong samples=%d\n", mask, wrong); bad++; }
    }
    printf("%s: 16 bypass masks keep stage order and latency alignment, bit for bit\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

// Toggles ramp with no step. Stage: x * 4 with no latency on a constant 0.25,
// so wet = 1.0 and dry = 0.25. Bypass, A/B and a gain change each move the
// output by at most 0.75 / ramp_len per sample and land on the target exactly.
// Then a pure-latency stage toggled back and forth must leave the output
// identical to the delayed input: the bypass path is aligned, no time jump.
static int run_ramp_case() {
    int f = 0;
    {
        MonitorChainDsp dsp;
        dsp.configure({ 0 }, 48000);
        const int R = dsp.ramp_len, blk = 37;
        auto plugin = [](size_t, float * iL, float * iR, float * oL, float * oR, int n, int) {
            for (int i = 0; i < n; i++) { oL[i] = iL[i] * 4.0f; oR[i] = iR[i] * 4.0f; }
        };
        std::vector<float> out;
        std::vector<float> src(blk, 0.25f), oL(blk), oR(blk);
        auto run_for = [&](int frames) {
            for (int done = 0; done < frames; done += blk) {
                dsp.run(src.data(), src.data(), oL.data(), oR.data(), blk, 4096, plugin);
                out.insert(out.end(), oL.begin(), oL.end());
            }
        };
        // After each change the output must have settled exactly on the new value.
        int unsettled = 0;
        auto settled = [&](float want) { unsettled += out.back() != want; };
        run_for(2 * R);                           settled(1.0f);
        dsp.set_bypass(0, true);  run_for(2 * R); settled(0.25f);
        dsp.set_bypass(0, false); run_for(R / 2);  // reverse mid-ramp
        dsp.set_bypass(0, true);  run_for(2 * R); settled(0.25f);
        dsp.set_bypass(0, false); run_for(2 * R); settled(1.0f);
        dsp.set_ab(false);        run_for(2 * R); settled(0.25f);
        dsp.set_ab(true);         run_for(2 * R); settled(1.0f);
        dsp.set_gain_db(-6.0f);   run_for(2 * R); settled(std::pow(10.0f, -6.0f / 20.0f));
        double worst = 0;
        for (size_t i = 1; i < out.size(); i++) worst = std::max(worst, (double)std::fabs(out[i] - out[i - 1]));
        const double bound = 0.75 / R * 1.05;  // float accumulation in the ramp; a hard switch would be 0.75
        bool ok = worst <= bound && unsettled == 0;
        printf("%s: bypass, A/B and gain ramp over %d samples, worst step %.6f (bound %.6f), unsettled=%d\n",
               ok ? "PASS" : "FAIL", R, worst, bound, unsettled);
        f += ok ? 0 : 1;
    }
    {
        const int lat = 123, n = 30000;
        std::vector<float> in = test_signal(n), oL, oR;
        FakeChain fc({ lat }, { 1.0f }, { 0.0f });
        MonitorChainDsp dsp;
        dsp.configure({ lat }, 48000);
        std::vector<float> sR(n);
        for (int i = 0; i < n; i++) sR[i] = -in[i];
        oL.assign(n, 0.0f); oR.assign(n, 0.0f);
        for (int pos = 0, b = 0; pos < n; b++) {
            int c = std::min(441, n - pos);
            if (b % 7 == 3) dsp.set_bypass(0, b % 2 == 1);
            if (b % 11 == 5) dsp.set_ab(b % 2 == 0);
            dsp.run(in.data() + pos, sR.data() + pos, oL.data() + pos, oR.data() + pos, c, 4096, fc);
            pos += c;
        }
        int wrong = 0;
        for (int i = lat; i < n; i++) wrong += oL[i] != in[i - lat] || oR[i] != -in[i - lat];
        printf("%s: latency %d stage toggled (bypass and A/B) stays time-aligned, wrong samples=%d\n",
               wrong ? "FAIL" : "PASS", lat, wrong);
        f += wrong ? 1 : 0;
    }
    return f;
}

// Level meter: a sine of amplitude 0.5 reads 20*log10(0.5/sqrt 2) = -9.03 dB raw;
// a x2 stage reads 6.02 dB more on the chain, measured before wetGainDb, so a
// gain change does not move it. Nothing is published before a window completes.
static int run_meter_case() {
    MonitorChainDsp dsp;
    dsp.configure({ 0 }, 48000);
    dsp.meter_window = 4800;
    dsp.set_gain_db(-12.0f);
    auto x2 = [](size_t, float * iL, float * iR, float * oL, float * oR, int n, int) {
        for (int i = 0; i < n; i++) { oL[i] = iL[i] * 2.0f; oR[i] = iR[i] * 2.0f; }
    };
    std::vector<float> s(4800), o(4800);
    for (int i = 0; i < 4800; i++) s[i] = 0.5f * std::sin(2.0f * 3.14159265f * 480.0f * i / 48000.0f);
    dsp.run(s.data(), s.data(), o.data(), o.data(), 4799, 4096, x2);
    const bool early = dsp.has_level;
    dsp.run(s.data() + 4799, s.data() + 4799, o.data(), o.data(), 1, 4096, x2);
    const float want_raw = 20.0f * std::log10(0.5f / std::sqrt(2.0f));
    bool ok = !early && dsp.has_level && std::fabs(dsp.raw_db - want_raw) < 0.01f &&
              std::fabs(dsp.chain_db - dsp.raw_db - 6.0206f) < 0.01f;
    printf("%s: meter raw %.3f dB (want %.3f), chain - raw %.3f dB (want 6.021), none before the window=%d\n",
           ok ? "PASS" : "FAIL", dsp.raw_db, want_raw, dsp.chain_db - dsp.raw_db, !early);
    // Bypass the x2 stage mid-window: the level is dropped at once, and the next
    // one is measured after the ramp, so it is the new mask only (0 dB), not a mix.
    int f = ok ? 0 : 1;
    dsp.run(s.data(), s.data(), o.data(), o.data(), 1000, 4096, x2);
    dsp.set_bypass(0, true);
    const bool dropped = !dsp.has_level;
    dsp.set_bypass(0, true);  // the same mask again must not restart the window
    // Exactly ramp + one window (5280 frames). Without the hold, the only window
    // to complete would hold the ramp and read about +0.5 dB.
    dsp.run(s.data(), s.data(), o.data(), o.data(), 4800, 4096, x2);
    dsp.run(s.data(), s.data(), o.data(), o.data(), 480, 4096, x2);
    const bool hold_ok = dsp.has_level;
    ok = dropped && hold_ok && std::fabs(dsp.chain_db - dsp.raw_db) < 0.01f;
    printf("%s: bypass change drops the level at once=%d, next window after the ramp reads chain - raw %.3f dB "
           "(want 0)\n", ok ? "PASS" : "FAIL", dropped, dsp.chain_db - dsp.raw_db);
    f += ok ? 0 : 1;

    // A jump (meter reset) 100 frames into the ramp must not shorten the hold:
    // the window still starts after the ramp. Without that it reads about +2 dB.
    {
        MonitorChainDsp d2;
        d2.configure({ 0 }, 48000);
        d2.meter_window = 4800;
        d2.run(s.data(), s.data(), o.data(), o.data(), 4800, 4096, x2);
        d2.set_bypass(0, true);
        d2.run(s.data(), s.data(), o.data(), o.data(), 100, 4096, x2);
        d2.reset_meter();
        d2.run(s.data() + 100, s.data() + 100, o.data(), o.data(), 380, 4096, x2);
        d2.run(s.data(), s.data(), o.data(), o.data(), 4800, 4096, x2);
        ok = d2.has_level && std::fabs(d2.chain_db - d2.raw_db) < 0.01f;
        printf("%s: meter reset during the bypass ramp keeps the hold, chain - raw %.3f dB (want 0)\n",
               ok ? "PASS" : "FAIL", d2.has_level ? d2.chain_db - d2.raw_db : 99.0f);
        f += ok ? 0 : 1;
    }
    // Bypass stage 0 with a 2400-frame stage after it: the change reaches the
    // output 2400 frames later, so the hold is ramp + 2400. Without it, about +8.8 dB.
    {
        FakeChain fc({ 0, 2400 }, { 2.0f, 1.0f }, { 0.0f, 0.0f });
        MonitorChainDsp d3;
        d3.configure({ 0, 2400 }, 48000);
        d3.meter_window = 4800;
        for (int k = 0; k < 2; k++) d3.run(s.data(), s.data(), o.data(), o.data(), 4800, 4096, fc);  // fill delays
        d3.set_bypass(0, true);
        d3.run(s.data(), s.data(), o.data(), o.data(), 4800, 4096, fc);
        d3.run(s.data(), s.data(), o.data(), o.data(), 480 + 2400, 4096, fc);  // hold + window = 7680
        ok = d3.has_level && std::fabs(d3.chain_db - d3.raw_db) < 0.01f;
        printf("%s: bypass ahead of a 2400-frame stage waits for it, chain - raw %.3f dB (want 0)\n",
               ok ? "PASS" : "FAIL", d3.has_level ? d3.chain_db - d3.raw_db : 99.0f);
        f += ok ? 0 : 1;
    }
    return f;
}

// Loop range arithmetic and the wrapping reader.
static int run_loop_case() {
    int f = 0;
    const int T = 1000, sr = 1000;
    struct Rc { double in, out; int lo, hi; };
    const Rc cases[] = {
        { 0, 0, 0, 1000 },          // unset: whole track
        { 0.3, 0.3, 0, 1000 },      // equal: whole track
        { 0.25, 0.5, 250, 500 },
        { 0.5, 0.25, 250, 500 },    // reversed
        { 0.30, 0.32, 300, 400 },   // shorter than 0.1 s: widened
        { 0.98, 0.99, 900, 1000 },  // widened at the end of the track
        { -1, 99, 0, 1000 },        // clamped
    };
    for (const Rc & c : cases) {
        int lo, hi;
        monitor_loop_range(c.in, c.out, T, sr, lo, hi);
        bool ok = lo == c.lo && hi == c.hi;
        if (!ok) { printf("FAIL: loop range %g..%g -> [%d, %d) want [%d, %d)\n", c.in, c.out, lo, hi, c.lo, c.hi); f++; }
    }
    if (!f) printf("PASS: loop range: unset, equal, reversed, too short and out-of-track bounds\n");

    std::vector<float> audio(2 * T);
    for (int i = 0; i < T; i++) { audio[i] = (float)i; audio[T + i] = -(float)i; }
    const int lo = 250, hi = 500, sizes[] = { 1, 7, 64, 333, 1000 };
    std::vector<float> L(1000), R(1000);
    int pos = 900, outside = 0, gaps = 0, wraps = 0;  // starts outside: must enter at lo
    float prev = -1;
    int total = 0;
    for (int b = 0; total < 20000; b++) {
        int n = sizes[b % 5];
        pos = monitor_read_loop(audio.data(), T, pos, lo, hi, L.data(), R.data(), n);
        for (int i = 0; i < n; i++) {
            int v = (int)L[i];
            if (v < lo || v >= hi || R[i] != -L[i]) outside++;
            if (prev < 0) gaps += v != lo;
            else if (v == lo && prev == hi - 1) wraps++;
            else gaps += v != (int)prev + 1;
            prev = (float)v;
        }
        total += n;
        if (pos < lo || pos >= hi) outside++;
    }
    bool ok = outside == 0 && gaps == 0 && wraps == (total - 1) / (hi - lo);
    printf("%s: loop reader stays in [%d, %d), enters at In, %d wraps, gaps=%d outside=%d\n", ok ? "PASS" : "FAIL",
           lo, hi, wraps, gaps, outside);
    return f + (ok ? 0 : 1);
}

int main() {
    int f = 0;
    f += run_bypass_all_case();
    f += run_mask_case();
    f += run_ramp_case();
    f += run_meter_case();
    f += run_loop_case();
    f += run_block_case({1, 37, 441, 1000, 4096});
    f += run_case({2, 3, 5}, 512);
    f += run_case({2, 3, 5}, 9000);
    f += run_case({2, 3, 5, 7}, 9000);
    f += run_case({4}, 9000);
    f += run_case({}, 9000);
    f += run_order_case({2, 3, 5}, 9000, false);
    f += run_order_case({2, 3, 5, 7}, 9000, true);
    f += run_order_case({}, 9000, true);
    printf("%d failure(s)\n", f);
    return f ? 1 : 0;
}
