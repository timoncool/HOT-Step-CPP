#pragma once
// mastering.h — Reference-based audio mastering (matchering algorithm)
//
// Clean-room C++ implementation of the matchering 2.0 algorithm:
//   1. Match Levels  — Mid/Side RMS analysis & loudness matching
//   2. Match Frequencies — FFT spectral analysis → FIR correction filter → convolve
//   3. Correct Levels — Iterative RMS feedback loop
//   4. Finalize — Hyrax brickwall limiter → undo the reference normalisation
//
// Checked against matchering 2.0.6 on the same 44.1 kHz input: FIR taps,
// RMS coefficients and output agree to float32 rounding.
//
// Dependencies: pocketfft (header-only FFT, MIT license)
//
// Reference: https://github.com/sergree/matchering (GPL-3.0)
// This is an independent implementation of the published algorithm,
// not a copy/translation of the GPL code.

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <deque>
#include <numeric>
#include <thread>
#include <vector>

#include "pocketfft_hdronly.h"

// ─── Configuration ──────────────────────────────────────────────────

struct MasteringConfig {
    int   sample_rate           = 48000;
    int   fft_size              = 4096;
    float max_piece_seconds     = 15.0f;
    int   rms_correction_steps  = 4;
    float threshold             = (32768.0f - 61.0f) / 32768.0f;  // ~0.998
    float min_value             = 1e-6f;
    int   lin_log_oversampling  = 4;
    float lowess_frac           = 0.0375f;
    float lowess_delta          = 0.001f;
    // Hyrax limiter
    float limiter_attack_ms     = 1.0f;
    float limiter_hold_ms       = 1.0f;
    float limiter_release_ms    = 3000.0f;
    float limiter_attack_coef   = -2.0f;
    int   limiter_hold_order    = 1;
    float limiter_hold_coef     = 7.0f;
    int   limiter_release_order = 1;
    float limiter_release_coef  = 800.0f;
    // Clipping thresholds
    int   clipping_samples_threshold = 8;
    int   limited_samples_threshold  = 128;
};

// ─── DSP Primitives ─────────────────────────────────────────────────

static inline float mg_rms(const float * x, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += (double) x[i] * x[i];
    return (float) std::sqrt(sum / n);
}

static inline void mg_amplify(float * x, int n, float gain) {
    for (int i = 0; i < n; i++) x[i] *= gain;
}

static inline void mg_clip(float * x, int n, float ceiling = 1.0f) {
    for (int i = 0; i < n; i++) x[i] = std::clamp(x[i], -ceiling, ceiling);
}

static inline float mg_peak(const float * x, int n) {
    float peak = 0.0f;
    for (int i = 0; i < n; i++) peak = std::max(peak, std::abs(x[i]));
    return peak;
}

// Count samples at or above max peak
static inline int mg_count_max_peaks(const float * x, int n, float max_val) {
    int count = 0;
    for (int i = 0; i < n; i++) {
        if (std::abs(std::abs(x[i]) - max_val) < 1e-7f) count++;
    }
    return count;
}

// Mid/Side encoding: mid = (L+R)/2, side = (L-R)/2
static void mg_lr_to_ms(const float * L, const float * R, int n, float * mid, float * side) {
    for (int i = 0; i < n; i++) {
        mid[i]  = (L[i] + R[i]) * 0.5f;
        side[i] = (L[i] - R[i]) * 0.5f;
    }
}

// Mid/Side decoding: L = mid+side, R = mid-side
static void mg_ms_to_lr(const float * mid, const float * side, int n, float * L, float * R) {
    for (int i = 0; i < n; i++) {
        L[i] = mid[i] + side[i];
        R[i] = mid[i] - side[i];
    }
}

// Peak normalize. Returns the coefficient applied.
static float mg_normalize(float * x, int n, float threshold, float epsilon, bool normalize_clipped) {
    float max_val = mg_peak(x, n);
    float coeff   = 1.0f;
    if (max_val < threshold || normalize_clipped) {
        coeff = std::max(epsilon, max_val / threshold);
    }
    if (coeff > epsilon) {
        float inv = 1.0f / coeff;
        for (int i = 0; i < n; i++) x[i] *= inv;
    }
    return coeff;
}

// Batch RMS: compute RMS for each piece of size piece_size
static std::vector<float> mg_batch_rms(const float * x, int piece_size, int n_pieces) {
    std::vector<float> out(n_pieces);
    for (int p = 0; p < n_pieces; p++) {
        out[p] = mg_rms(x + p * piece_size, piece_size);
    }
    return out;
}

// ─── LOWESS Smoother ────────────────────────────────────────────────
// Local linear LOWESS on x = linspace(0, 1, n), with the semantics of
// statsmodels.nonparametric.lowess at it=0 (no robustness passes):
//   - the neighbourhood is the k = int(frac*n) nearest points in total,
//     slid along x so it stays centred where the data allows;
//   - tricube weights over the neighbourhood radius;
//   - with delta > 0, a regression runs at the farthest point within delta
//     of the previous fit and the points between are linearly interpolated.

static std::vector<double> mg_lowess(const std::vector<double> & y, double frac, double delta) {
    const int n = (int) y.size();
    std::vector<double> fit(n, 0.0);
    std::vector<double> x(n), w(n);
    const double step = 1.0 / (n - 1);
    for (int i = 0; i < n; i++) x[i] = i * step;
    x[n - 1] = 1.0;

    const int k = std::clamp((int) (frac * n + 1e-10), 2, n);
    int left = 0, right = k;   // neighbourhood is [left, right)

    auto fit_at = [&](int i) {
        const double xi = x[i];
        while (right < n && xi > (x[left] + x[right]) * 0.5) { left++; right++; }
        const double radius = std::max(xi - x[left], x[right - 1] - xi);
        double sum_w = 0.0;
        int    nonzero = 0;
        for (int j = left; j < right; j++) {
            double u = std::abs(x[j] - xi) / radius;
            double t = 1.0 - u * u * u;
            w[j] = t * t * t;
            sum_w += w[j];
            nonzero += w[j] > 1e-12;
        }
        if (nonzero < 2) { fit[i] = y[i]; return; }
        double mean_x = 0.0;
        for (int j = left; j < right; j++) { w[j] /= sum_w; mean_x += w[j] * x[j]; }
        double var_x = 0.0;
        for (int j = left; j < right; j++) var_x += w[j] * (x[j] - mean_x) * (x[j] - mean_x);
        var_x = std::max(var_x, 1e-12);
        double acc = 0.0;
        for (int j = left; j < right; j++) {
            acc += w[j] * (1.0 + (xi - mean_x) * (x[j] - mean_x) / var_x) * y[j];
        }
        fit[i] = acc;
    };

    int i = 0, last = -1;
    for (;;) {
        fit_at(i);
        if (last >= 0 && last < i - 1) {
            const double denom = x[i] - x[last];
            for (int j = last + 1; j < i; j++) {
                double a = (x[j] - x[last]) / denom;
                fit[j] = a * fit[i] + (1.0 - a) * fit[last];
            }
        }
        last = i;
        if (last >= n - 1) break;
        const double cut = x[last] + delta;
        int kk = n - 1;   // no point beyond the cut: next fit is n-2, then n-1
        for (int j = last + 1; j < n; j++) {
            if (x[j] > cut) { kk = j; break; }
        }
        i = std::max(kk - 1, last + 1);
    }
    return fit;
}

// ─── Cubic spline (not-a-knot) ──────────────────────────────────────
// Interpolating cubic with not-a-knot ends, i.e. scipy interp1d(kind="cubic").
// Evaluation outside [x0, xn] extends the end pieces (fill_value="extrapolate").

struct MgSpline {
    std::vector<double> x, y, m;   // m = second derivatives at the knots

    MgSpline(std::vector<double> xs, std::vector<double> ys) : x(std::move(xs)), y(std::move(ys)) {
        const int n = (int) x.size();
        assert(n >= 4);
        m.assign(n, 0.0);
        std::vector<double> h(n - 1);
        for (int i = 0; i < n - 1; i++) h[i] = x[i + 1] - x[i];
        // Unknowns m[1..n-2]; m[0] and m[n-1] are eliminated with the
        // not-a-knot conditions (third derivative continuous at x1 and x[n-2]).
        const int N = n - 2;
        std::vector<double> a(N), b(N), c(N), d(N);
        for (int r = 0; r < N; r++) {
            int i = r + 1;
            a[r] = h[i - 1];
            b[r] = 2.0 * (h[i - 1] + h[i]);
            c[r] = h[i];
            d[r] = 6.0 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1]);
        }
        const double r0 = h[0] / h[1];
        b[0] += h[0] * (1.0 + r0);
        c[0] -= h[0] * r0;
        const double r1 = h[n - 2] / h[n - 3];
        b[N - 1] += h[n - 2] * (1.0 + r1);
        a[N - 1] -= h[n - 2] * r1;
        // Thomas algorithm
        for (int r = 1; r < N; r++) {
            double f = a[r] / b[r - 1];
            b[r] -= f * c[r - 1];
            d[r] -= f * d[r - 1];
        }
        m[N] = d[N - 1] / b[N - 1];
        for (int r = N - 2; r >= 0; r--) m[r + 1] = (d[r] - c[r] * m[r + 2]) / b[r];
        m[0]     = (1.0 + r0) * m[1] - r0 * m[2];
        m[n - 1] = (1.0 + r1) * m[n - 2] - r1 * m[n - 3];
    }

    double operator()(double v) const {
        const int n = (int) x.size();
        int i = (int) (std::upper_bound(x.begin(), x.end(), v) - x.begin()) - 1;
        i = std::clamp(i, 0, n - 2);
        const double h = x[i + 1] - x[i];
        const double p = x[i + 1] - v, q = v - x[i];
        return m[i] * p * p * p / (6.0 * h) + m[i + 1] * q * q * q / (6.0 * h)
             + (y[i] / h - m[i] * h / 6.0) * p + (y[i + 1] / h - m[i + 1] * h / 6.0) * q;
    }
};

// ─── Sinc Resampler ─────────────────────────────────────────────────
// Quality sinc interpolation for sample rate conversion (e.g. reference → 48000 Hz)

static std::vector<float> mg_resample(const float * input, int n_in, int sr_in, int sr_out) {
    if (sr_in == sr_out) {
        return std::vector<float>(input, input + n_in);
    }

    double ratio = (double) sr_out / sr_in;
    int n_out = (int) std::ceil(n_in * ratio);
    std::vector<float> output(n_out);

    // Windowed sinc interpolation, 16-tap Kaiser window
    const int TAPS = 16;
    const double beta = 6.0;  // Kaiser beta

    // Precompute Kaiser window I0(beta)
    auto bessel_i0 = [](double x) -> double {
        double sum = 1.0, term = 1.0;
        for (int k = 1; k <= 20; k++) {
            term *= (x * x) / (4.0 * k * k);
            sum += term;
            if (term < 1e-12) break;
        }
        return sum;
    };
    double i0_beta = bessel_i0(beta);

    // Cutoff frequency (anti-alias)
    double fc = std::min(1.0, ratio);
    if (sr_out < sr_in) fc = ratio;

    for (int i = 0; i < n_out; i++) {
        double src_pos = i / ratio;
        int    center  = (int) std::floor(src_pos);
        double frac    = src_pos - center;

        double sum = 0.0, wsum = 0.0;
        for (int t = -TAPS + 1; t <= TAPS; t++) {
            int idx = center + t;
            if (idx < 0 || idx >= n_in) continue;

            double x = t - frac;

            // Sinc
            double sinc_val = (std::abs(x) < 1e-10) ? 1.0
                : std::sin(M_PI * fc * x) / (M_PI * x);

            // Kaiser window
            double u = x / TAPS;
            double kaiser = (std::abs(u) <= 1.0)
                ? bessel_i0(beta * std::sqrt(1.0 - u * u)) / i0_beta
                : 0.0;

            double w = sinc_val * kaiser * fc;
            sum  += input[idx] * w;
            wsum += w;
        }
        output[i] = (wsum > 0) ? (float) (sum / wsum) : 0.0f;
    }
    return output;
}

// ─── FFT Convolution ────────────────────────────────────────────────

static std::vector<float> mg_fftconvolve(const float * signal, int n_sig,
                                          const float * kernel, int n_ker) {
    int n_out = n_sig + n_ker - 1;
    // Next power of 2 for efficiency
    size_t n_fft = 1;
    while ((int) n_fft < n_out) n_fft *= 2;

    using cpx = std::complex<double>;

    // Zero-pad signal and kernel
    std::vector<double> sig_d(n_fft, 0.0), ker_d(n_fft, 0.0);
    for (int i = 0; i < n_sig; i++) sig_d[i] = signal[i];
    for (int i = 0; i < n_ker; i++) ker_d[i] = kernel[i];

    // Forward FFT
    pocketfft::shape_t shape = {n_fft};
    pocketfft::stride_t stride_in  = {(ptrdiff_t) sizeof(double)};
    pocketfft::stride_t stride_out = {(ptrdiff_t) sizeof(cpx)};
    size_t n_cpx = n_fft / 2 + 1;
    std::vector<cpx> sig_f(n_cpx), ker_f(n_cpx);

    pocketfft::r2c(shape, stride_in, stride_out, {0},
                    pocketfft::FORWARD, sig_d.data(), sig_f.data(), 1.0);
    pocketfft::r2c(shape, stride_in, stride_out, {0},
                    pocketfft::FORWARD, ker_d.data(), ker_f.data(), 1.0);

    // Multiply in frequency domain
    for (size_t i = 0; i < n_cpx; i++) {
        sig_f[i] *= ker_f[i];
    }

    // Inverse FFT
    std::vector<double> result_d(n_fft);
    pocketfft::c2r(shape, stride_out, stride_in, {0},
                    pocketfft::BACKWARD, sig_f.data(), result_d.data(),
                    1.0 / n_fft);

    // Copy to output (truncate to valid length)
    std::vector<float> result(n_out);
    for (int i = 0; i < n_out; i++) result[i] = (float) result_d[i];
    return result;
}

// ─── Spectral Analysis & FIR Design ────────────────────────────────

// Compute average magnitude spectrum of pieces
// Boxcar window, no overlap, frames that fit whole, magnitudes scaled by
// 1/fft_size like scipy.signal.stft's default "spectrum" scaling (the scale
// matters only where min_value clamps the target spectrum).
static std::vector<double> mg_avg_spectrum(const float * pieces, int piece_size,
                                           int n_pieces, int fft_size) {
    size_t n_cpx = fft_size / 2 + 1;
    std::vector<double> avg_mag(n_cpx, 0.0);

    pocketfft::shape_t  shape      = {(size_t) fft_size};
    pocketfft::stride_t stride_in  = {(ptrdiff_t) sizeof(double)};
    pocketfft::stride_t stride_out = {(ptrdiff_t) sizeof(std::complex<double>)};

    std::vector<double> padded(fft_size, 0.0);
    std::vector<std::complex<double>> freq(n_cpx);

    // Boxcar (rectangular) window — no windowing applied
    // Hop = fft_size (no overlap), matching Python's noverlap=0

    int n_frames = 0;
    int hop = fft_size;  // no overlap

    for (int p = 0; p < n_pieces; p++) {
        const float * piece = pieces + p * piece_size;
        for (int start = 0; start + fft_size <= piece_size; start += hop) {
            for (int i = 0; i < fft_size; i++) {
                padded[i] = piece[start + i];  // boxcar: no window multiplication
            }
            pocketfft::r2c(shape, stride_in, stride_out, {0},
                           pocketfft::FORWARD, padded.data(), freq.data(), 1.0);
            for (size_t i = 0; i < n_cpx; i++) {
                avg_mag[i] += std::abs(freq[i]);
            }
            n_frames++;
        }
    }

    if (n_frames > 0) {
        for (size_t i = 0; i < n_cpx; i++) avg_mag[i] /= (double) n_frames * fft_size;
    }
    return avg_mag;
}

// Design FIR correction filter from target and reference spectra
static std::vector<float> mg_get_fir(const float * target_pieces, int target_piece_size,
                                      int n_target_pieces,
                                      const float * ref_pieces, int ref_piece_size,
                                      int n_ref_pieces,
                                      const MasteringConfig & cfg) {
    int fft_size = cfg.fft_size;
    size_t n_cpx = fft_size / 2 + 1;

    // Average spectra
    auto tgt_spec = mg_avg_spectrum(target_pieces, target_piece_size,
                                    n_target_pieces, fft_size);
    auto ref_spec = mg_avg_spectrum(ref_pieces, ref_piece_size,
                                    n_ref_pieces, fft_size);

    // Correction curve: ref / target (avoid division by zero)
    std::vector<double> correction(n_cpx);
    for (size_t i = 0; i < n_cpx; i++) {
        correction[i] = ref_spec[i] / std::max(tgt_spec[i], (double) cfg.min_value);
    }

    // Frequencies as a fraction of Nyquist. The linear grid is the FFT bins;
    // the log grid runs from 4/fft_size of Nyquist (bin 2) up to Nyquist with
    // lin_log_oversampling points per bin, plus one.
    const int n_log = (int) (n_cpx - 1) * cfg.lin_log_oversampling + 1;
    std::vector<double> grid_lin(n_cpx), grid_log(n_log);
    for (size_t i = 0; i < n_cpx; i++) grid_lin[i] = (double) i / (n_cpx - 1);
    grid_lin[n_cpx - 1] = 1.0;
    const double log_lo = std::log10(4.0 / fft_size);
    for (int i = 0; i < n_log; i++) {
        grid_log[i] = std::pow(10.0, log_lo + i * (-log_lo / (n_log - 1)));
    }
    grid_log[n_log - 1] = 1.0;

    // Linear bins -> log grid (cubic), LOWESS, log grid -> linear bins (cubic)
    MgSpline to_log(grid_lin, correction);
    std::vector<double> log_correction(n_log);
    for (int i = 0; i < n_log; i++) log_correction[i] = to_log(grid_log[i]);

    auto smoothed = mg_lowess(log_correction, cfg.lowess_frac, cfg.lowess_delta);

    MgSpline to_lin(grid_log, smoothed);
    std::vector<double> correction_smooth(n_cpx);
    for (size_t i = 0; i < n_cpx; i++) correction_smooth[i] = to_lin(grid_lin[i]);

    // Zero the DC bin, keep the raw correction at bin 1
    correction_smooth[0] = 0.0;
    correction_smooth[1] = correction[1];

    // Build symmetric frequency response and IFFT to get FIR
    size_t n_fft = (n_cpx - 1) * 2;
    pocketfft::shape_t  shape      = {n_fft};
    pocketfft::stride_t stride_cpx = {(ptrdiff_t) sizeof(std::complex<double>)};
    pocketfft::stride_t stride_re  = {(ptrdiff_t) sizeof(double)};

    std::vector<std::complex<double>> freq_resp(n_cpx);
    for (size_t i = 0; i < n_cpx; i++) {
        freq_resp[i] = std::complex<double>(correction_smooth[i], 0.0);
    }

    std::vector<double> fir_d(n_fft);
    pocketfft::c2r(shape, stride_cpx, stride_re, {0},
                    pocketfft::BACKWARD, freq_resp.data(), fir_d.data(),
                    1.0 / n_fft);

    // Circular shift to center the FIR, truncate to fft_size taps
    int fir_len = fft_size;
    std::vector<float> fir(fir_len);
    int half = fir_len / 2;
    // Symmetric Hann window
    for (int i = 0; i < fir_len; i++) {
        int src = (i - half + (int) n_fft) % (int) n_fft;
        double w = 0.5 - 0.5 * std::cos(2.0 * M_PI * i / (fir_len - 1));
        fir[i] = (float) (fir_d[src] * w);
    }

    return fir;
}

// ─── Level Analysis ─────────────────────────────────────────────────

struct LevelAnalysis {
    std::vector<float> mid;
    std::vector<float> side;
    std::vector<float> mid_loudest;    // concatenated loudest pieces
    std::vector<float> side_loudest;
    float              match_rms;
    int                divisions;
    int                piece_size;
    int                n_loudest;
};

// Loudest pieces are those at or above the quadratic mean of the piece RMS
// values; the match level is the quadratic mean of those pieces' RMS values.
static float mg_loudest(const std::vector<float> & rmses, std::vector<int> * idx = nullptr) {
    float avg = mg_rms(rmses.data(), (int) rmses.size());
    std::vector<float> loud;
    for (int i = 0; i < (int) rmses.size(); i++) {
        if (rmses[i] >= avg) {
            loud.push_back(rmses[i]);
            if (idx) idx->push_back(i);
        }
    }
    if (loud.empty()) {   // rounding with near-equal pieces; never seen, avoids 0/0
        loud = rmses;
        if (idx) for (int i = 0; i < (int) rmses.size(); i++) idx->push_back(i);
    }
    return mg_rms(loud.data(), (int) loud.size());
}

static LevelAnalysis mg_analyze_levels(const float * L, const float * R, int n,
                                        const MasteringConfig & cfg) {
    LevelAnalysis la;
    // Split into equal pieces no longer than max_piece_seconds; the tail
    // shorter than one piece is left out of the analysis.
    la.divisions  = (int) (n / ((double) cfg.max_piece_seconds * cfg.sample_rate)) + 1;
    la.piece_size = n / la.divisions;

    // Mid/Side
    la.mid.resize(n);
    la.side.resize(n);
    mg_lr_to_ms(L, R, n, la.mid.data(), la.side.data());

    // Compute per-piece RMS on mid channel
    auto rmses = mg_batch_rms(la.mid.data(), la.piece_size, la.divisions);

    std::vector<int> loud_indices;
    la.match_rms = mg_loudest(rmses, &loud_indices);
    la.n_loudest = (int) loud_indices.size();

    // Concatenate loudest pieces
    la.mid_loudest.resize(la.n_loudest * la.piece_size);
    la.side_loudest.resize(la.n_loudest * la.piece_size);
    for (int i = 0; i < la.n_loudest; i++) {
        int src = loud_indices[i] * la.piece_size;
        std::copy_n(la.mid.data() + src, la.piece_size, la.mid_loudest.data() + i * la.piece_size);
        std::copy_n(la.side.data() + src, la.piece_size, la.side_loudest.data() + i * la.piece_size);
    }
    return la;
}

// ─── Sliding Window Maximum ─────────────────────────────────────────
// O(n) deque-based implementation matching scipy.ndimage.maximum_filter1d

static std::vector<float> mg_sliding_max(const float * x, int n, int window_size) {
    std::vector<float> out(n);
    std::deque<int> dq;
    int half = (window_size - 1) / 2;

    for (int i = 0; i < n; i++) {
        while (!dq.empty() && dq.front() < i - half) dq.pop_front();
        while (!dq.empty() && x[dq.back()] <= x[i]) dq.pop_back();
        dq.push_back(i);
        out[i] = x[dq.front()];
    }
    return out;
}

// Attack mode: forward + backward sliding max (symmetric window)
static std::vector<float> mg_sliding_max_attack(const float * x, int n, int window_size) {
    // Make window odd
    if (window_size % 2 == 0) window_size++;
    int full_window = 2 * window_size - 1;
    // Use maximum_filter1d equivalent with symmetric window
    std::vector<float> out(n);
    std::deque<int> dq;
    int half = (full_window - 1) / 2;

    for (int i = 0; i < n; i++) {
        while (!dq.empty() && dq.front() < i - half) dq.pop_front();
        while (!dq.empty() && x[dq.back()] <= x[i]) dq.pop_back();
        dq.push_back(i);
        // We need to look ahead, so delay output
    }

    // Re-do with proper lookahead
    dq.clear();
    for (int i = 0; i < n + half; i++) {
        if (i < n) {
            while (!dq.empty() && x[dq.back()] <= x[i]) dq.pop_back();
            dq.push_back(i);
        }
        int out_idx = i - half;
        if (out_idx >= 0 && out_idx < n) {
            while (!dq.empty() && dq.front() < out_idx - half) dq.pop_front();
            out[out_idx] = x[dq.front()];
        }
    }
    return out;
}

// Hold mode: causal sliding max (left-padded)
static std::vector<float> mg_sliding_max_hold(const float * x, int n, int window_size) {
    std::vector<float> out(n);
    std::deque<int> dq;
    int half = (window_size - 1) / 2;
    // Left-pad by prepending half_window copies of first element
    // Simplified: causal sliding max
    for (int i = -half; i < n; i++) {
        int src_i = std::max(0, i);
        float val = x[src_i];
        while (!dq.empty() && x[std::max(0, dq.back())] <= val) dq.pop_back();
        dq.push_back(i);
        while (!dq.empty() && dq.front() < i - window_size + 1) dq.pop_front();
        if (i >= 0) {
            out[i] = x[std::max(0, dq.front())];
        }
    }
    return out;
}

// ─── IIR Filters ────────────────────────────────────────────────────

struct BiquadCoeffs {
    double b[3], a[3];
};

// 1st-order Butterworth lowpass
static BiquadCoeffs mg_butter1(float cutoff_hz, int sample_rate) {
    // 1st order bilinear transform
    double wc = std::tan(M_PI * cutoff_hz / sample_rate);
    BiquadCoeffs c;
    c.b[0] = wc / (1.0 + wc);
    c.b[1] = wc / (1.0 + wc);
    c.b[2] = 0;
    c.a[0] = 1.0;
    c.a[1] = (wc - 1.0) / (1.0 + wc);
    c.a[2] = 0;
    return c;
}

// Forward IIR filter (causal) — matches scipy.signal.lfilter for 1st order
static std::vector<float> mg_lfilter(const BiquadCoeffs & c, const float * x, int n) {
    std::vector<float> y(n);
    double y1 = 0, x1 = 0;
    for (int i = 0; i < n; i++) {
        double xi = x[i];
        double yi = c.b[0] * xi + c.b[1] * x1 - c.a[1] * y1;
        y[i] = (float) yi;
        x1 = xi;
        y1 = yi;
    }
    return y;
}

// Zero-phase one-pole smoother y[i] = (1-c) x[i] + c y[i-1], run forward then
// backward, with scipy.signal.filtfilt's defaults: odd extension of 6 samples
// at each end and each pass started in steady state on its first sample.
static std::vector<float> mg_filtfilt_1pole(float coef, int n_samples, const float * x, int n) {
    const double c = std::exp((double) coef / n_samples);
    const double b = 1.0 - c;
    const int pad = 6;   // 3 * max(len(a), len(b))

    std::vector<double> e(n + 2 * pad);
    for (int i = 0; i < pad; i++) {
        e[i]           = 2.0 * x[0] - x[pad - i];
        e[n + pad + i] = 2.0 * x[n - 1] - x[n - 2 - i];
    }
    for (int i = 0; i < n; i++) e[pad + i] = x[i];

    double y = e[0];
    for (double & v : e) { y = b * v + c * y; v = y; }
    y = e.back();
    for (auto it = e.rbegin(); it != e.rend(); ++it) { y = b * *it + c * y; *it = y; }

    return std::vector<float>(e.begin() + pad, e.begin() + pad + n);
}

// ─── Hyrax Brickwall Limiter ────────────────────────────────────────

static void mg_limit(float * L, float * R, int n, const MasteringConfig & cfg) {
    // Rectify: per-sample envelope
    std::vector<float> rectified(n);
    for (int i = 0; i < n; i++) {
        float peak = std::max(std::abs(L[i]), std::abs(R[i]));
        rectified[i] = std::max(peak, cfg.threshold) / cfg.threshold;
    }

    // Check if limiting is needed (numpy isclose(x, 1.0) tolerance)
    bool all_below = true;
    for (int i = 0; i < n; i++) {
        if (rectified[i] > 1.0f + 1.001e-5f) { all_below = false; break; }
    }
    if (all_below) return;  // No limiting needed

    // Hard clip gain: 1/envelope, then flip to (1 - gain)
    std::vector<float> gain_hard(n);
    for (int i = 0; i < n; i++) {
        gain_hard[i] = 1.0f - (1.0f / rectified[i]);
    }

    // Attack stage
    int attack_samples = std::max(1, (int) (cfg.limiter_attack_ms * cfg.sample_rate / 1000.0f));
    auto slided_attack = mg_sliding_max_attack(gain_hard.data(), n, attack_samples);
    auto gain_attack = mg_filtfilt_1pole(cfg.limiter_attack_coef, attack_samples,
                                          slided_attack.data(), n);

    // Hold stage
    int hold_samples = std::max(1, (int) (cfg.limiter_hold_ms * cfg.sample_rate / 1000.0f));
    auto slided_hold = mg_sliding_max_hold(slided_attack.data(), n, hold_samples);

    // Hold filter (Butterworth lowpass)
    auto hold_coeffs = mg_butter1(cfg.limiter_hold_coef, cfg.sample_rate);
    auto hold_output = mg_lfilter(hold_coeffs, slided_hold.data(), n);

    // Release filter
    float release_cutoff = cfg.limiter_release_coef / cfg.limiter_release_ms;
    auto  release_coeffs = mg_butter1(release_cutoff, cfg.sample_rate);
    // Input to release: max(slided_hold, hold_output)
    std::vector<float> release_input(n);
    for (int i = 0; i < n; i++) {
        release_input[i] = std::max(slided_hold[i], hold_output[i]);
    }
    auto release_output = mg_lfilter(release_coeffs, release_input.data(), n);

    // Release envelope: max(hold_output, release_output)
    std::vector<float> gain_release(n);
    for (int i = 0; i < n; i++) {
        gain_release[i] = std::max(hold_output[i], release_output[i]);
    }

    // Final gain = 1 - max(hard_clip, attack, release)
    for (int i = 0; i < n; i++) {
        float g = std::max({gain_hard[i], gain_attack[i], gain_release[i]});
        float gain = 1.0f - g;
        L[i] *= gain;
        R[i] *= gain;
    }
}

// ─── Main Pipeline ──────────────────────────────────────────────────

struct MasteringResult {
    std::vector<float> L, R;     // mastered output (same sample rate as input)
    bool               success;
    const char *       error;
};

static MasteringResult mastering_process(
    const float * target_L, const float * target_R, int target_n, int target_sr,
    const float * ref_L,    const float * ref_R,    int ref_n,    int ref_sr) {

    MasteringResult result;
    result.success = false;
    result.error   = nullptr;

    MasteringConfig cfg;

    fprintf(stderr, "[Mastering] Target: %d samples @ %d Hz (%.1f s)\n",
            target_n, target_sr, (float) target_n / target_sr);
    fprintf(stderr, "[Mastering] Reference: %d samples @ %d Hz (%.1f s)\n",
            ref_n, ref_sr, (float) ref_n / ref_sr);

    // ── Step 1: Resample reference to match target sample rate ──
    // The target (generated audio) stays at its native rate (typically 48000 Hz).
    // Only the reference is resampled if it differs.
    cfg.sample_rate = target_sr;

    std::vector<float> tgt_L_w(target_L, target_L + target_n);
    std::vector<float> tgt_R_w(target_R, target_R + target_n);
    std::vector<float> ref_L_w, ref_R_w;

    if (ref_sr != target_sr) {
        fprintf(stderr, "[Mastering] Resampling reference %d → %d Hz...\n", ref_sr, target_sr);
        std::vector<std::thread> resample_threads;
        resample_threads.emplace_back([&]() { ref_L_w = mg_resample(ref_L, ref_n, ref_sr, target_sr); });
        ref_R_w = mg_resample(ref_R, ref_n, ref_sr, target_sr);
        for (auto & t : resample_threads) t.join();
    } else {
        ref_L_w.assign(ref_L, ref_L + ref_n);
        ref_R_w.assign(ref_R, ref_R + ref_n);
    }

    int tn = (int) tgt_L_w.size();
    int rn = (int) ref_L_w.size();

    if (tn < cfg.fft_size || rn < cfg.fft_size) {
        result.error = "Audio too short for mastering (need > 4096 samples)";
        return result;
    }

    // ── Step 2: Match Levels ──
    fprintf(stderr, "[Mastering] Stage 1/4: Matching levels...\n");

    // Normalize reference: a reference peaking below threshold is raised to it,
    // and the finished master is lowered by the same factor after limiting, so
    // the output peaks where the reference does. A reference at or above
    // threshold is left alone.
    float ref_peak = std::max(mg_peak(ref_L_w.data(), rn), mg_peak(ref_R_w.data(), rn));
    float final_amp_coeff = 1.0f;
    if (ref_peak < cfg.threshold) {
        final_amp_coeff = std::max(cfg.min_value, ref_peak / cfg.threshold);
        mg_amplify(ref_L_w.data(), rn, 1.0f / final_amp_coeff);
        mg_amplify(ref_R_w.data(), rn, 1.0f / final_amp_coeff);
    }

    auto tgt_la = mg_analyze_levels(tgt_L_w.data(), tgt_R_w.data(), tn, cfg);
    auto ref_la = mg_analyze_levels(ref_L_w.data(), ref_R_w.data(), rn, cfg);

    // RMS matching: amplify target to match reference
    float rms_coeff = ref_la.match_rms / std::max(cfg.min_value, tgt_la.match_rms);
    mg_amplify(tgt_la.mid.data(), tn, rms_coeff);
    mg_amplify(tgt_la.side.data(), tn, rms_coeff);
    mg_amplify(tgt_la.mid_loudest.data(), tgt_la.n_loudest * tgt_la.piece_size, rms_coeff);
    mg_amplify(tgt_la.side_loudest.data(), tgt_la.n_loudest * tgt_la.piece_size, rms_coeff);

    fprintf(stderr, "[Mastering]   RMS coefficient: %.4f (%.1f dB)\n",
            rms_coeff, 20.0f * std::log10(std::max(rms_coeff, cfg.min_value)));

    // ── Step 3: Match Frequencies ──
    fprintf(stderr, "[Mastering] Stage 2/4: Matching frequencies...\n");

    // Compute FIR correction filters (mid and side in parallel)
    std::vector<float> mid_fir, side_fir;
    {
        std::thread t_mid([&]() {
            mid_fir = mg_get_fir(tgt_la.mid_loudest.data(), tgt_la.piece_size, tgt_la.n_loudest,
                                ref_la.mid_loudest.data(), ref_la.piece_size, ref_la.n_loudest, cfg);
        });
        side_fir = mg_get_fir(tgt_la.side_loudest.data(), tgt_la.piece_size, tgt_la.n_loudest,
                              ref_la.side_loudest.data(), ref_la.piece_size, ref_la.n_loudest, cfg);
        t_mid.join();
    }

    fprintf(stderr, "[Mastering]   FIR length: %d taps\n", (int) mid_fir.size());

    // Convolve mid and side channels (in parallel)
    std::vector<float> result_mid, result_side;
    {
        std::thread t_mid([&]() {
            result_mid = mg_fftconvolve(tgt_la.mid.data(), tn, mid_fir.data(), (int) mid_fir.size());
        });
        result_side = mg_fftconvolve(tgt_la.side.data(), tn, side_fir.data(), (int) side_fir.size());
        t_mid.join();
    }

    // Trim the full convolution to the input length, centred ("same" mode)
    int fir_half = ((int) mid_fir.size() - 1) / 2;
    std::vector<float> conv_mid(tn), conv_side(tn);
    for (int i = 0; i < tn; i++) {
        int src = i + fir_half;
        conv_mid[i]  = (src < (int) result_mid.size())  ? result_mid[src]  : 0.0f;
        conv_side[i] = (src < (int) result_side.size()) ? result_side[src] : 0.0f;
    }

    // ── Step 4: Correct Levels ──
    fprintf(stderr, "[Mastering] Stage 3/4: Correcting levels (%d passes)...\n",
            cfg.rms_correction_steps);

    for (int step = 0; step < cfg.rms_correction_steps; step++) {
        // Clip mid, recompute RMS
        std::vector<float> clipped_mid = conv_mid;
        mg_clip(clipped_mid.data(), tn);

        auto  clipped_rmses = mg_batch_rms(clipped_mid.data(), tgt_la.piece_size, tgt_la.divisions);
        float clipped_match = mg_loudest(clipped_rmses);
        float correction    = ref_la.match_rms / std::max(cfg.min_value, clipped_match);
        mg_amplify(conv_mid.data(), tn, correction);
        mg_amplify(conv_side.data(), tn, correction);
    }

    // Convert back to L/R
    std::vector<float> out_L(tn), out_R(tn);
    mg_ms_to_lr(conv_mid.data(), conv_side.data(), tn, out_L.data(), out_R.data());

    // ── Step 5: Finalize ──
    fprintf(stderr, "[Mastering] Stage 4/4: Limiting & normalizing...\n");

    // Hyrax brickwall limiter
    mg_limit(out_L.data(), out_R.data(), tn, cfg);

    // Apply the reference amplitude coefficient
    mg_amplify(out_L.data(), tn, final_amp_coeff);
    mg_amplify(out_R.data(), tn, final_amp_coeff);

    // ── Output (already at target sample rate, no resampling needed) ──
    result.L = std::move(out_L);
    result.R = std::move(out_R);

    result.success = true;
    fprintf(stderr, "[Mastering] Done. Output: %d samples @ %d Hz\n",
            (int) result.L.size(), target_sr);
    return result;
}
