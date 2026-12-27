// exs_features.h: portable log-mel front end (no Arduino dependencies).
// Pipeline: int16/32768 -> high-pass biquad (zero state per window) -> 192 zeros
//           -> 99 frames x 512 (Hann 320 centred) -> |FFT|^2 -> mel 32 -> ln(x+1e-6)
//           -> per-band CMVN over the 99 frames -> int8.
#pragma once
#include <stdint.h>
#include <math.h>
#include "exs_mel_fb.h"

namespace exs {

constexpr int kSamples = 16000;
constexpr int kPadZeros = 192;
constexpr int kPadded = kSamples + kPadZeros;
constexpr int kFrames = 99;
constexpr int kFft = 512;
constexpr int kWin = 320;
constexpr int kHop = 160;
constexpr int kWinOff = (kFft - kWin) / 2;
constexpr int kBins = kFft / 2 + 1;
constexpr int kMels = 32;

constexpr float kB0 = 0.9726138985f, kB1 = -1.945227797f, kB2 = 0.9726138985f;
constexpr float kA1 = -1.944477658f, kA2 = 0.9459779362f;

class Features {
 public:
  void init() {
    const float two_pi = 6.283185307179586f;
    for (int n = 0; n < kWin; n++) hann_[n] = 0.5f - 0.5f * cosf(two_pi * n / kWin);
    for (int k = 0; k < kFft / 2; k++) {
      cs_[k] = cosf(two_pi * k / kFft);
      sn_[k] = -sinf(two_pi * k / kFft);
    }
    int bits = 9;
    for (int i = 0; i < kFft; i++) {
      int r = 0;
      for (int b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b);
      rev_[i] = (uint16_t)r;
    }
  }

  void compute(const int16_t *pcm, int8_t *out, float in_scale, int in_zp) {
    float z1 = 0.f, z2 = 0.f;
    for (int i = 0; i < kSamples; i++) {
      float x = pcm[i] * (1.0f / 32768.0f);
      float y = kB0 * x + z1;
      z1 = kB1 * x - kA1 * y + z2;
      z2 = kB2 * x - kA2 * y;
      sig_[i] = y;
    }
    for (int i = kSamples; i < kPadded; i++) sig_[i] = 0.f;

    for (int t = 0; t < kFrames; t += 2) {
      const bool has2 = (t + 1) < kFrames;
      for (int i = 0; i < kFft; i++) { re_[i] = 0.f; im_[i] = 0.f; }
      const float *s1 = sig_ + t * kHop + kWinOff;
      for (int n = 0; n < kWin; n++) re_[kWinOff + n] = s1[n] * hann_[n];
      if (has2) {
        const float *s2 = sig_ + (t + 1) * kHop + kWinOff;
        for (int n = 0; n < kWin; n++) im_[kWinOff + n] = s2[n] * hann_[n];
      }
      fft();
      for (int k = 0; k < kBins; k++) {
        const int j = (kFft - k) & (kFft - 1);
        const float a = re_[k], b = im_[k], c = re_[j], d = im_[j];
        const float x1r = 0.5f * (a + c), x1i = 0.5f * (b - d);
        const float x2r = 0.5f * (b + d), x2i = -0.5f * (a - c);
        p1_[k] = x1r * x1r + x1i * x1i;
        p2_[k] = x2r * x2r + x2i * x2i;
      }
      mel_log(t, p1_);
      if (has2) mel_log(t + 1, p2_);
    }

    const float inv_scale = 1.0f / in_scale;
    for (int m = 0; m < kMels; m++) {
      float mean = 0.f;
      for (int t = 0; t < kFrames; t++) mean += logmel_[t * kMels + m];
      mean /= kFrames;
      float var = 0.f;
      for (int t = 0; t < kFrames; t++) {
        float d = logmel_[t * kMels + m] - mean;
        var += d * d;
      }
      const float sd = sqrtf(var / kFrames) + 1e-6f;
      for (int t = 0; t < kFrames; t++) {
        float v = (logmel_[t * kMels + m] - mean) / sd;
        long q = lrintf(v * inv_scale) + in_zp;
        if (q > 127) q = 127;
        if (q < -128) q = -128;
        out[t * kMels + m] = (int8_t)q;
      }
    }
  }

 private:
  void mel_log(int t, const float *p) {
    for (int m = 0; m < kMels; m++) {
      const float *w = kMelW + kMelOff[m];
      const float *pp = p + kMelStart[m];
      float s = 0.f;
      for (int i = 0; i < kMelLen[m]; i++) s += w[i] * pp[i];
      logmel_[t * kMels + m] = logf(s + 1e-6f);
    }
  }

  void fft() {
    for (int i = 0; i < kFft; i++) {
      int r = rev_[i];
      if (r > i) {
        float tr = re_[i]; re_[i] = re_[r]; re_[r] = tr;
        float ti = im_[i]; im_[i] = im_[r]; im_[r] = ti;
      }
    }
    for (int len = 2; len <= kFft; len <<= 1) {
      const int half = len >> 1, step = kFft / len;
      for (int i = 0; i < kFft; i += len) {
        for (int j = 0; j < half; j++) {
          const float wr = cs_[j * step], wi = sn_[j * step];
          const int u = i + j, v = u + half;
          const float xr = re_[v] * wr - im_[v] * wi;
          const float xi = re_[v] * wi + im_[v] * wr;
          re_[v] = re_[u] - xr; im_[v] = im_[u] - xi;
          re_[u] += xr; im_[u] += xi;
        }
      }
    }
  }

  float sig_[kPadded];
  float logmel_[kFrames * kMels];
  float re_[kFft], im_[kFft], p1_[kBins], p2_[kBins];
  float hann_[kWin], cs_[kFft / 2], sn_[kFft / 2];
  uint16_t rev_[kFft];
};

}  // namespace exs
