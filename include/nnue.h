#ifndef NNUE_H
#define NNUE_H

#include <stdint.h>
#include <stdbool.h>
#include <stdalign.h>
#include "types.h"
#include "board.h"

#define NNUE_INPUT_DIM        1024
#define NNUE_L1_DIM           256
#define NNUE_L1_ACT_DIM       512  /* Concatenated Dual Activation: 256 CReLU + 256 SCReLU */
#define NNUE_L2_DIM           64
#define NNUE_L3_DIM           32
#define NNUE_MAGIC            0x4E4E5545 /* 'NNUE' in ASCII */
#define NNUE_VERSION          4

/*
 * Tier 2 Deep Master Net Architecture Constants & Layout (Stockfish Two-Tier Multi-Bucket Blueprint)
 * (100% L3 Cache Resident: ~18.9 MB INT8, L1d-resident 2 KB int16_t accumulator)
 * Input (16384 sparse binary) -> L1 Accumulator (1024) -> Dual CReLU+SCReLU (2048)
 *   -> 8 Game-Phase Output Buckets x [L2 (128) -> L3 (64) -> Dual Heads (Spread + WinProb)]
 */
#define NNUE_TIER2_INPUT_DIM     16384
#define NNUE_TIER2_L1_DIM        1024
#define NNUE_TIER2_L1_ACT_DIM    2048
#define NNUE_TIER2_NUM_BUCKETS   8
#define NNUE_TIER2_L2_DIM        128
#define NNUE_TIER2_L3_DIM        64
#define NNUE_TIER2_MAGIC         0x4E4E5432 /* 'NNT2' FP32 */
#define NNUE_TIER2_Q_MAGIC       0x4E4E5132 /* 'NNQ2' Quantized INT8/INT16 */
#define NNUE_TIER2_VERSION       2

typedef struct {
    alignas(64) float w1[NNUE_TIER2_L1_DIM * NNUE_TIER2_INPUT_DIM];
    alignas(64) float b1[NNUE_TIER2_L1_DIM];
    alignas(64) float w2[NNUE_TIER2_NUM_BUCKETS][NNUE_TIER2_L2_DIM * NNUE_TIER2_L1_ACT_DIM];
    alignas(64) float b2[NNUE_TIER2_NUM_BUCKETS][NNUE_TIER2_L2_DIM];
    alignas(64) float w3[NNUE_TIER2_NUM_BUCKETS][NNUE_TIER2_L3_DIM * NNUE_TIER2_L2_DIM];
    alignas(64) float b3[NNUE_TIER2_NUM_BUCKETS][NNUE_TIER2_L3_DIM];
    alignas(64) float w_spread[NNUE_TIER2_NUM_BUCKETS][NNUE_TIER2_L3_DIM];
    float b_spread[NNUE_TIER2_NUM_BUCKETS];
    alignas(64) float w_win[NNUE_TIER2_NUM_BUCKETS][NNUE_TIER2_L3_DIM];
    float b_win[NNUE_TIER2_NUM_BUCKETS];
    bool is_loaded;
} NNUETier2Model;

typedef struct {
    alignas(64) float vals[NNUE_TIER2_L1_DIM];
} NNUETier2Accumulator;

/*
 * Tier 2 Master Net Quantized Model & Accumulator
 * Exact QAT-aligned fixed-point scaling: QA=127 (L1), QW=64 (L2/L3), QH=512 (Heads).
 * Total size ~18.9 MB (100% CPU L3 cache resident).
 */
typedef struct {
    alignas(64) int8_t  w1_by_feature[NNUE_TIER2_INPUT_DIM][NNUE_TIER2_L1_DIM]; /* 16.77 MB */
    alignas(64) int16_t b1[NNUE_TIER2_L1_DIM];                                  /* 2048 B */
    alignas(64) int8_t  w2[NNUE_TIER2_NUM_BUCKETS][NNUE_TIER2_L2_DIM * NNUE_TIER2_L1_ACT_DIM]; /* 2.10 MB */
    alignas(64) int32_t b2[NNUE_TIER2_NUM_BUCKETS][NNUE_TIER2_L2_DIM];          /* 4 KB (scaled by 127*64) */
    alignas(64) int8_t  w3[NNUE_TIER2_NUM_BUCKETS][NNUE_TIER2_L3_DIM * NNUE_TIER2_L2_DIM];     /* 64 KB */
    alignas(64) int32_t b3[NNUE_TIER2_NUM_BUCKETS][NNUE_TIER2_L3_DIM];          /* 2 KB (scaled by 127*64) */
    alignas(64) int16_t w_spread[NNUE_TIER2_NUM_BUCKETS][NNUE_TIER2_L3_DIM];    /* 1 KB (scaled by 512) */
    int32_t b_spread[NNUE_TIER2_NUM_BUCKETS];                                   /* scaled by 127*512 */
    alignas(64) int16_t w_win[NNUE_TIER2_NUM_BUCKETS][NNUE_TIER2_L3_DIM];       /* 1 KB (scaled by 512) */
    int32_t b_win[NNUE_TIER2_NUM_BUCKETS];                                      /* scaled by 127*512 */
    float scale1;
    float scale2;
    float scale3;
    bool is_loaded;
} NNUETier2QuantizedModel;

typedef struct {
    alignas(64) int16_t vals[NNUE_TIER2_L1_DIM]; /* 2,048 bytes = 32 CPU cachelines (100% L1d cache resident) */
} NNUETier2QuantizedAccumulator;

extern NNUETier2Model g_nnue_tier2;
extern NNUETier2QuantizedModel g_nnue_tier2_quantized;

/*
 * Supercharged Two-Tier In-Cache NNUE Architecture (Stockfish / Viridithas / Berserk pattern):
 * Input (1024) -> Accumulator (256) -> Dual Activation (512: CReLU + SCReLU)
 *              -> Linear (64) -> CReLU -> Linear (32) -> CReLU -> Dual-Head
 *
 * Path A: ClippedReLU(x) = clamp(x, 0.0f, 1.0f)
 * Path B: SqrClippedReLU(x) = clamp(x, 0.0f, 1.0f)^2
 */
typedef struct {
    alignas(64) float w1[NNUE_L1_DIM * NNUE_INPUT_DIM];       /* 256 x 1024 */
    alignas(64) float b1[NNUE_L1_DIM];                        /* 256 */
    alignas(64) float w2[NNUE_L2_DIM * NNUE_L1_ACT_DIM];      /* 64 x 512 */
    alignas(64) float b2[NNUE_L2_DIM];                        /* 64 */
    alignas(64) float w3[NNUE_L3_DIM * NNUE_L2_DIM];          /* 32 x 64 */
    alignas(64) float b3[NNUE_L3_DIM];                        /* 32 */
    alignas(64) float w_spread[NNUE_L3_DIM];                  /* 1 x 32 (Score head) */
    float b_spread;                                           /* 1 */
    alignas(64) float w_win[NNUE_L3_DIM];                     /* 1 x 32 (Win probability head) */
    float b_win;                                              /* 1 */
    bool is_loaded;
    /* Feature-major transposed W1 for ultra-fast incremental accumulation: w1_by_feature[feature_idx][neuron_idx] */
    alignas(64) float w1_by_feature[NNUE_INPUT_DIM][NNUE_L1_DIM];
} NNUEModel;

/* Quantized INT8 / INT16 representation for ultra-high throughput (>10M evals/sec)
 * Exact QAT-aligned fixed-point scaling matching Tier 2: QA=127 (L1), QW=64 (L2/L3), QH=512 (Heads). */
typedef struct {
    alignas(64) int8_t  w1[NNUE_L1_DIM * NNUE_INPUT_DIM];
    alignas(64) int16_t b1[NNUE_L1_DIM];
    alignas(64) int8_t  w2[NNUE_L2_DIM * NNUE_L1_ACT_DIM];
    alignas(64) int32_t b2[NNUE_L2_DIM];
    alignas(64) int8_t  w3[NNUE_L3_DIM * NNUE_L2_DIM];
    alignas(64) int32_t b3[NNUE_L3_DIM];
    alignas(64) int16_t w_spread[NNUE_L3_DIM];
    int32_t b_spread;
    alignas(64) int16_t w_win[NNUE_L3_DIM];
    int32_t b_win;
    float scale1;
    float scale2;
    float scale3;
    bool is_loaded;
    alignas(64) int8_t  w1_by_feature[NNUE_INPUT_DIM][NNUE_L1_DIM];
} NNUEQuantizedModel;

typedef struct {
    float net_spread;       /* Expected net score margin in points */
    float win_probability;  /* P(Win) in [0.0, 1.0] */
} NNUEResult;

/* Incremental L1 Hidden Layer Accumulators (Stockfish HalfKP pattern) */
typedef struct {
    alignas(64) float vals[NNUE_L1_DIM];
} NNUEAccumulator;

typedef struct {
    alignas(64) int16_t vals[NNUE_L1_DIM];
} NNUEQuantizedAccumulator;

typedef struct {
    uint16_t index;
    float value;
} SparseFeature;

/* Global NNUE instances */
extern NNUEModel g_nnue;
extern NNUEQuantizedModel g_nnue_quantized;

/* Initialize NNUE weights (random Kaiming uniform or zero) */
void nnue_init_random(NNUEModel *model);

/* Quantize floating-point model to INT8/INT16 */
void nnue_quantize(const NNUEModel *src, NNUEQuantizedModel *dst);

/* Load pre-trained NNUE model from binary file */
bool nnue_load(NNUEModel *model, const char *filepath);

/* Save NNUE model to binary file */
bool nnue_save(const NNUEModel *model, const char *filepath);

/*
 * Extract 1024-dimensional feature vector from a board state, candidate move,
 * active rack, bag count, and score differential.
 */
void nnue_extract_features_with_score(const Board *board, const Move *move, const Rack *rack,
                                      int bag_count, int score_diff, float *out_features);
void nnue_extract_features(const Board *board, const Move *move, const Rack *rack,
                          int bag_count, float *out_features);

/*
 * AVX2/AVX-512 Vectorized Forward Inference:
 * Computes the expected equity of the given feature vector.
 */
float nnue_forward(const NNUEModel *model, const float *features);

/*
 * Quantized AVX2/AVX-512-VNNI Forward Inference (>10M evals/sec).
 */
float nnue_forward_quantized(const NNUEQuantizedModel *model, const float *features);

/*
 * Dual-Head Forward Inference:
 * Simultaneously computes expected net point margin and win probability.
 */
NNUEResult nnue_forward_dual(const NNUEModel *model, const float *features);

/*
 * Convenience function: extract features and evaluate in one fast call.
 */
float nnue_evaluate_move(const NNUEModel *model, const Board *board, const Move *move,
                         const Rack *rack, int bag_count);

/*
 * Convenience function: extract features with live score differential and evaluate in one fast call.
 */
float nnue_evaluate_move_with_score(const NNUEModel *model, const Board *board, const Move *move,
                                    const Rack *rack, int bag_count, int score_diff);

/*
 * Incremental Accumulator Functions (Stockfish HalfKP pattern)
 */
void nnue_accumulator_build_base(const NNUEModel *model, const Board *board, const Rack *rack,
                                 int bag_count, int score_diff, NNUEAccumulator *base_acc);

int nnue_extract_move_sparse_features(const Board *board, const Move *move,
                                      int bag_count, int score_diff, SparseFeature *out_sparse);

void nnue_accumulator_apply_sparse(const NNUEModel *model, const NNUEAccumulator *base,
                                   const SparseFeature *features, int num_features,
                                   NNUEAccumulator *out_acc);

float nnue_forward_accumulator(const NNUEModel *model, const NNUEAccumulator *acc);

NNUEResult nnue_forward_accumulator_dual(const NNUEModel *model, const NNUEAccumulator *acc);

float nnue_forward_move_incremental(const NNUEModel *model, const NNUEAccumulator *base_acc,
                                    const Board *board, const Move *move,
                                    int bag_count, int score_diff);

NNUEResult nnue_forward_move_incremental_dual(const NNUEModel *model, const NNUEAccumulator *base_acc,
                                              const Board *board, const Move *move,
                                              int bag_count, int score_diff);

/*
 * Quantized Incremental Accumulator Functions (Stockfish HalfKP pattern)
 * INT8 / INT16 pure integer SIMD vectorization (>10,000,000 evals/sec).
 */
void nnue_quantized_accumulator_build_base(const NNUEQuantizedModel *model, const Board *board,
                                           const Rack *rack, int bag_count, int score_diff,
                                           NNUEQuantizedAccumulator *base_acc);

void nnue_quantized_accumulator_apply_sparse(const NNUEQuantizedModel *model,
                                             const NNUEQuantizedAccumulator *base,
                                             const SparseFeature *features, int num_features,
                                             NNUEQuantizedAccumulator *out_acc);

float nnue_forward_quantized_accumulator(const NNUEQuantizedModel *model,
                                         const NNUEQuantizedAccumulator *acc);

NNUEResult nnue_forward_quantized_accumulator_dual(const NNUEQuantizedModel *model,
                                                   const NNUEQuantizedAccumulator *acc);

float nnue_forward_move_quantized_incremental(const NNUEQuantizedModel *model,
                                              const NNUEQuantizedAccumulator *base_acc,
                                              const Board *board, const Move *move,
                                              int bag_count, int score_diff);

/*
 * Tier 2 Master Net Evaluation & Accumulator Pipeline
 * (16,384 -> 1024 -> SCReLU(2048) -> 8x[128 -> 64 -> Dual Heads], ~18.9 MB INT8, 100% L3 Cache Resident)
 */
void nnue_tier2_init_random(NNUETier2Model *model);
void nnue_tier2_quantize(const NNUETier2Model *src, NNUETier2QuantizedModel *dst);
bool nnue_tier2_save(const NNUETier2Model *model, const char *filepath);
bool nnue_tier2_load(NNUETier2Model *model, const char *filepath);
bool nnue_tier2_save_quantized(const NNUETier2QuantizedModel *model, const char *filepath);
bool nnue_tier2_load_quantized(NNUETier2QuantizedModel *model, const char *filepath);
int nnue_tier2_extract_base_sparse_features(const Board *board, const Rack *rack, int bag_count, int score_diff, uint16_t *out_indices, int max_out);
int nnue_tier2_extract_sparse_features(const Board *board, const Move *move, int bag_count, int score_diff, SparseFeature *sparse);
int nnue_tier2_extract_all_sparse_indices(const Board *board, const Move *move, const Rack *rack, int bag_count, int score_diff, uint16_t *out_indices, int max_out);
void nnue_tier2_quantized_accumulator_build_base(const NNUETier2QuantizedModel *model, const Board *board,
                                                 const Rack *rack, int bag_count, int score_diff,
                                                 NNUETier2QuantizedAccumulator *base_acc);
void nnue_tier2_quantized_accumulator_apply_sparse(const NNUETier2QuantizedModel *model,
                                                   const NNUETier2QuantizedAccumulator *base,
                                                   const SparseFeature *features, int num_features,
                                                   NNUETier2QuantizedAccumulator *out_acc);
float nnue_tier2_forward_quantized_accumulator(const NNUETier2QuantizedModel *model,
                                               const NNUETier2QuantizedAccumulator *acc);
float nnue_tier2_forward_quantized_accumulator_bucketed(const NNUETier2QuantizedModel *model,
                                                        const NNUETier2QuantizedAccumulator *acc,
                                                        int bag_count);
NNUEResult nnue_tier2_forward_quantized_accumulator_dual(const NNUETier2QuantizedModel *model,
                                                         const NNUETier2QuantizedAccumulator *acc);
NNUEResult nnue_tier2_forward_quantized_accumulator_dual_bucketed(const NNUETier2QuantizedModel *model,
                                                                  const NNUETier2QuantizedAccumulator *acc,
                                                                  int bag_count);
float nnue_tier2_forward_move_quantized_incremental(const NNUETier2QuantizedModel *model,
                                                    const NNUETier2QuantizedAccumulator *base_acc,
                                                    const Board *board, const Move *move,
                                                    int bag_count, int score_diff);
float nnue_tier2_evaluate_move_quantized(const NNUETier2QuantizedModel *model,
                                         const Board *board, const Move *move,
                                         const Rack *rack, int bag_count, int score_diff);

#endif /* NNUE_H */
