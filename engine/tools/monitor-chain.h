// monitor-chain.h: the live monitor's DSP (plugin chain, per-stage bypass with
// latency compensation, A/B against raw, level match, loop range). Header-only
// and free of VST3 and Win32 types so engine/tests/test-monitor-chain.cpp can
// check it without a plugin.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

// Stereo delay line: out[i] = in[i - len], bit for bit. out may alias in.
struct MonitorDelay {
    std::vector<float> L, R;
    size_t idx = 0;

    void set(int len) { L.assign((size_t)std::max(len, 0), 0.0f); R.assign(L.size(), 0.0f); idx = 0; }
    void clear() { std::fill(L.begin(), L.end(), 0.0f); std::fill(R.begin(), R.end(), 0.0f); idx = 0; }
    void run(const float * iL, const float * iR, float * oL, float * oR, int n) {
        if (L.empty()) {
            if (oL != iL) memmove(oL, iL, (size_t)n * sizeof(float));
            if (oR != iR) memmove(oR, iR, (size_t)n * sizeof(float));
            return;
        }
        for (int i = 0; i < n; i++) {
            const float l = iL[i], r = iR[i];
            oL[i] = L[idx]; oR[i] = R[idx];
            L[idx] = l; R[idx] = r;
            if (++idx == L.size()) idx = 0;
        }
    }
};

// Linear ramp to a target over len samples. It lands on the target exactly, and
// a new target mid-ramp starts from the current value, so there is no step.
struct MonitorRamp {
    float cur = 1.0f, target = 1.0f, step = 0.0f;
    int left = 0;

    void set(float t, int len) {
        if (t == target) return;
        target = t;
        if (len <= 0) { cur = t; left = 0; return; }
        step = (t - cur) / (float)len;
        left = len;
    }
    void jump(float t) { cur = target = t; left = 0; }
    float next() {
        if (left > 0) cur = (--left == 0) ? target : cur + step;
        return cur;
    }
};

// g = 1 gives a, g = 0 gives b, both bit for bit.
static inline float monitor_mix(float g, float a, float b) {
    return g == 1.0f ? a : g == 0.0f ? b : b + g * (a - b);
}

// Every plugin always runs. Stage k's output is its bypass blend: the plugin's
// output, or the stage input delayed by that plugin's reported latency, with a
// ramp between them; the blend feeds stage k + 1. "Raw" is the chain input
// delayed by the latency sum, so A/B and bypass never move the music in time.
struct MonitorChainDsp {
    int ramp_len = 480;             // ~10 ms, set by configure()
    std::vector<int> lat;           // per stage, frames
    std::vector<MonitorDelay> byp;  // per stage: its input delayed by its latency
    std::vector<MonitorRamp> mix;   // per stage: 1 = plugin, 0 = bypassed
    MonitorDelay raw;               // chain input delayed by the latency sum
    MonitorRamp ab;                 // 1 = chain, 0 = raw
    MonitorRamp gain;               // linear gain on the chain path (level match)

    // Raw and chain (before gain) levels: mean square over meter_window frames,
    // published as dB when a window completes.
    int meter_window = 48000, meter_n = 0;
    int meter_hold = 0;             // frames to skip before measuring: a bypass ramp plus downstream latency
    double meter_raw = 0, meter_chain = 0;
    bool has_level = false;
    float raw_db = -120.0f, chain_db = -120.0f;

    std::vector<float> xL, xR, yL, yR, dL, dR, rL, rR;

    // Sizes the delays for these latencies and clears their history. Bypass,
    // A/B and gain settings are kept; the stage count may change.
    void configure(const std::vector<int> & latencies, int sr) {
        lat = latencies;
        ramp_len = std::max(1, sr / 100);
        byp.resize(lat.size());
        mix.resize(lat.size());
        for (size_t k = 0; k < lat.size(); k++) byp[k].set(lat[k]);
        raw.set(latency());
        reset_meter();
    }
    int latency() const { int t = 0; for (int l : lat) t += l; return t; }
    void clear_history() { for (auto & d : byp) d.clear(); raw.clear(); reset_meter(); }
    // Drops the current window. meter_hold survives: a jump during a bypass
    // ramp must not let the next window start before the ramp has passed.
    void reset_meter() { meter_n = 0; meter_raw = meter_chain = 0; has_level = false; }

    // A real mask change invalidates the chain level: drop it and start the next
    // window once the change has fully reached the output (the ramp, then the
    // latency of the stages after k), so Match never reads the old mask or a mix.
    void set_bypass(size_t k, bool b) {
        const float t = b ? 0.0f : 1.0f;
        if (k >= mix.size() || mix[k].target == t) return;
        mix[k].set(t, ramp_len);
        int down = 0;
        for (size_t j = k + 1; j < lat.size(); j++) down += lat[j];
        reset_meter();
        meter_hold = std::max(meter_hold, ramp_len + down);
    }
    void set_ab(bool chain) { ab.set(chain ? 1.0f : 0.0f, ramp_len); }
    void set_gain_db(float db) { gain.set(std::pow(10.0f, db / 20.0f), ramp_len); }

    // process(k, in_L, in_R, out_L, out_R, chunk, offset) runs plugin k on chunk
    // frames (at most max_chunk) at offset within this block. out may alias src.
    template <typename ProcessFn>
    void run(const float * sL, const float * sR, float * oL, float * oR, int n, int max_chunk,
             ProcessFn && process) {
        if ((int)xL.size() < max_chunk)
            for (auto * v : { &xL, &xR, &yL, &yR, &dL, &dR, &rL, &rR }) v->resize((size_t)max_chunk);
        for (int off = 0; off < n;) {
            const int c = std::min(n - off, max_chunk);
            memcpy(xL.data(), sL + off, (size_t)c * sizeof(float));
            memcpy(xR.data(), sR + off, (size_t)c * sizeof(float));
            raw.run(sL + off, sR + off, rL.data(), rR.data(), c);
            for (size_t k = 0; k < lat.size(); k++) {
                byp[k].run(xL.data(), xR.data(), dL.data(), dR.data(), c);  // before process: x stays read-only
                process(k, xL.data(), xR.data(), yL.data(), yR.data(), c, off);
                for (int i = 0; i < c; i++) {
                    const float g = mix[k].next();
                    xL[i] = monitor_mix(g, yL[i], dL[i]);
                    xR[i] = monitor_mix(g, yR[i], dR[i]);
                }
            }
            for (int i = 0; i < c; i++) {
                if (meter_hold > 0) {
                    meter_hold--;
                } else {
                    meter_raw   += (double)rL[i] * rL[i] + (double)rR[i] * rR[i];
                    meter_chain += (double)xL[i] * xL[i] + (double)xR[i] * xR[i];
                    if (++meter_n >= meter_window) {
                        auto db = [&](double s) { s /= 2.0 * meter_n; return s > 1e-12 ? (float)(10.0 * std::log10(s)) : -120.0f; };
                        raw_db = db(meter_raw); chain_db = db(meter_chain); has_level = true;
                        meter_n = 0; meter_raw = meter_chain = 0;
                    }
                }
                const float gv = gain.next(), a = ab.next();
                oL[off + i] = monitor_mix(a, xL[i] * gv, rL[i]);
                oR[off + i] = monitor_mix(a, xR[i] * gv, rR[i]);
            }
            off += c;
        }
    }
};

// Effective loop range [lo, hi) in frames for a track of T frames at sr.
// in_s == out_s (both 0 when unset) means the whole track. Otherwise the bounds
// are ordered, clamped to the track and widened to at least 0.1 s.
static inline void monitor_loop_range(double in_s, double out_s, int T, int sr, int & lo, int & hi) {
    lo = 0; hi = T;
    if (in_s == out_s || T <= 0 || sr <= 0) return;
    if (in_s > out_s) std::swap(in_s, out_s);
    const int min_len = std::min(T, (int)std::ceil(0.1 * sr));
    auto frame = [&](double s) { return (int)std::clamp(std::llround(s * sr), 0LL, (long long)T); };
    lo = frame(in_s); hi = frame(out_s);
    if (hi - lo < min_len) { hi = std::min(T, lo + min_len); lo = hi - min_len; }
}

// Reads n frames of planar [L:T][R:T] audio from pos, wrapping inside [lo, hi)
// with no gap. A pos outside the range starts at lo. Returns the next position.
static inline int monitor_read_loop(const float * audio, int T, int pos, int lo, int hi,
                                    float * L, float * R, int n) {
    if (pos < lo || pos >= hi) pos = lo;
    for (int i = 0; i < n; i++) {
        L[i] = audio[pos]; R[i] = audio[T + pos];
        if (++pos >= hi) pos = lo;
    }
    return pos;
}
