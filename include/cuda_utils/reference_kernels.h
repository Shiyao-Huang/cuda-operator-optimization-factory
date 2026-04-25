#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

namespace cuda_case {
namespace reference {

inline void GemmFp32(int M, int N, int K, const float* A, const float* B,
                     float* C, float alpha = 1.0f, float beta = 0.0f) {
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      float sum = 0.0f;
      for (int k = 0; k < K; ++k) {
        sum += A[m * K + k] * B[k * N + n];
      }
      C[m * N + n] = alpha * sum + beta * C[m * N + n];
    }
  }
}

inline double GemmFlops(int M, int N, int K) {
  return 2.0 * static_cast<double>(M) * N * K;
}

inline std::size_t GemmBytes(int M, int N, int K, int elem_bytes = 4) {
  return static_cast<std::size_t>(M * K + K * N + M * N + M * N) * elem_bytes;
}

inline void SoftmaxFp32(const float* input, float* output, int rows, int cols) {
  for (int r = 0; r < rows; ++r) {
    const float* row_in = input + r * cols;
    float* row_out = output + r * cols;

    float max_val = row_in[0];
    for (int c = 1; c < cols; ++c) {
      max_val = std::max(max_val, row_in[c]);
    }

    float sum = 0.0f;
    for (int c = 0; c < cols; ++c) {
      row_out[c] = std::exp(row_in[c] - max_val);
      sum += row_out[c];
    }
    for (int c = 0; c < cols; ++c) {
      row_out[c] /= sum;
    }
  }
}

inline void AttentionFp32(const float* Q, const float* K, const float* V,
                          float* O, int batch, int heads, int seqlen_q,
                          int seqlen_k, int head_dim) {
  float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  for (int b = 0; b < batch; ++b) {
    for (int h = 0; h < heads; ++h) {
      int q_offset = (b * heads + h) * seqlen_q * head_dim;
      int k_offset = (b * heads + h) * seqlen_k * head_dim;
      int v_offset = k_offset;
      int o_offset = q_offset;

      std::vector<float> scores(seqlen_k);
      std::vector<float> attn(seqlen_k);

      for (int sq = 0; sq < seqlen_q; ++sq) {
        float max_score = -std::numeric_limits<float>::infinity();

        for (int sk = 0; sk < seqlen_k; ++sk) {
          float dot = 0.0f;
          for (int d = 0; d < head_dim; ++d) {
            dot += Q[q_offset + sq * head_dim + d] *
                   K[k_offset + sk * head_dim + d];
          }
          scores[sk] = dot * scale;
          max_score = std::max(max_score, scores[sk]);
        }

        float sum = 0.0f;
        for (int sk = 0; sk < seqlen_k; ++sk) {
          attn[sk] = std::exp(scores[sk] - max_score);
          sum += attn[sk];
        }
        for (int sk = 0; sk < seqlen_k; ++sk) {
          attn[sk] /= sum;
        }

        for (int d = 0; d < head_dim; ++d) {
          float val = 0.0f;
          for (int sk = 0; sk < seqlen_k; ++sk) {
            val += attn[sk] * V[v_offset + sk * head_dim + d];
          }
          O[o_offset + sq * head_dim + d] = val;
        }
      }
    }
  }
}

inline double AttentionFlops(int batch, int heads, int seqlen_q,
                             int seqlen_k, int head_dim) {
  double qk_flops = 2.0 * batch * heads * seqlen_q * seqlen_k * head_dim;
  double pv_flops = 2.0 * batch * heads * seqlen_q * head_dim * seqlen_k;
  return qk_flops + pv_flops;
}

inline void Fp8QuantizePerToken(const float* input, uint8_t* output,
                                float* scales, int tokens, int dim) {
  for (int t = 0; t < tokens; ++t) {
    const float* token = input + t * dim;
    uint8_t* out = output + t * dim;

    float amax = 0.0f;
    for (int d = 0; d < dim; ++d) {
      amax = std::max(amax, std::fabs(token[d]));
    }

    float scale = amax / 127.0f + 1e-12f;
    scales[t] = scale;

    for (int d = 0; d < dim; ++d) {
      float quantized = std::round(token[d] / scale);
      quantized = std::max(-127.0f, std::min(127.0f, quantized));
      out[d] = static_cast<uint8_t>(static_cast<int8_t>(quantized));
    }
  }
}

inline void Fp8Dequantize(const uint8_t* input, const float* scales,
                          float* output, int tokens, int dim) {
  for (int t = 0; t < tokens; ++t) {
    float scale = scales[t];
    const uint8_t* in = input + t * dim;
    float* out = output + t * dim;
    for (int d = 0; d < dim; ++d) {
      out[d] = static_cast<float>(static_cast<int8_t>(in[d])) * scale;
    }
  }
}

inline void FillRandom(float* data, int count, float lo = -1.0f,
                       float hi = 1.0f, unsigned seed = 42) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  for (int i = 0; i < count; ++i) {
    data[i] = dist(gen);
  }
}

}  // namespace reference
}  // namespace cuda_case
