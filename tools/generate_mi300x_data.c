#include "dict.h"
#include "board.h"
#include "movegen.h"
#include "eval.h"
#include "nnue.h"
#include "simulation.h"
#include "bayes_rack.h"
#include "bot_archetypes.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <pthread.h>
#include <omp.h>

#define MAX_GAME_TURNS 70
#define MI300X_DATA_MAGIC 0x544D4933U /* 'TMI3' */
#define MI300X_DATA_VER   1U
#define MAX_T2_INDICES    240
#define MAX_T1_NZ         160
#define TOP_COUNTERFACT   4

#pragma pack(push, 1)
typedef struct {
    uint8_t  board_before[225];     /* 0=empty, 1..26=A..Z, 27..52=blank-as-A..Z */
    uint8_t  placed_sq[7];          /* 0..224 or 255 if unused */
    uint8_t  placed_tile[7];        /* 0..25 (letter) + 26*is_blank */
    uint8_t  num_placed;
    uint8_t  dir;
    uint8_t  move_type;
    uint8_t  is_played;             /* 1 = chosen move, 0 = counterfactual candidate */
    int16_t  move_score;
    int16_t  bag_count;
    int16_t  score_diff;
    uint16_t num_t2;
    uint16_t num_t1;
    uint32_t group_id;              /* Shared across candidates from the same board+rack turn */
    uint8_t  leave_counts[27];
    uint8_t  unseen_counts[27];
    uint16_t t2_indices[MAX_T2_INDICES];
    uint16_t t1_idx[MAX_T1_NZ];
    int16_t  t1_val_q1000[MAX_T1_NZ];
    float    target_future_pts;     /* Calibrated blended future equity (points) */
    float    target_lattice_q;      /* 2-ply Belief Lattice future equity (q_value - move_score) */
    float    target_imm_res;        /* Empirical 2-ply turn realization residual (points) */
    float    target_margin;         /* Final game score margin (points) */
    float    target_opp_next;       /* Opponent next-turn score (points) */
    float    target_win;            /* 1.0 win, 0.5 tie, 0.0 loss */
    float    sample_weight;
} Mi300xRecord;
#pragma pack(pop)

typedef struct {
    Board board_before;
    Move move;
    Rack rack;
    int bag_count;
    int player;
    int score;
    int score_diff;
    float lattice_future_q;
    MoveList cand_moves;
    bool has_cands;
} RichTurnRecord;

static void fill_record_features(Mi300xRecord *rec, const Board *board, const Move *move,
                                 const Rack *rack, int bag_count, int score_diff,
                                 uint32_t group_id, uint8_t is_played) {
    memset(rec, 0, sizeof(Mi300xRecord));
    for (int i = 0; i < 7; i++) rec->placed_sq[i] = 255;

    /* 1. Board grid */
    for (int r = 0; r < BOARD_SIZE; r++) {
        for (int c = 0; c < BOARD_SIZE; c++) {
            char t = board->cells[r][c].tile;
            if (t >= 'A' && t <= 'Z') {
                uint8_t code = (uint8_t)((t - 'A') + 1 + (board->cells[r][c].is_blank ? 26 : 0));
                rec->board_before[r * BOARD_SIZE + c] = code;
            }
        }
    }

    /* 2. Move metadata */
    rec->num_placed = (uint8_t)(move->num_placed > 7 ? 7 : move->num_placed);
    rec->dir = (uint8_t)move->dir;
    rec->move_type = (uint8_t)move->type;
    rec->is_played = is_played;
    rec->move_score = (int16_t)move->score;
    rec->bag_count = (int16_t)bag_count;
    rec->score_diff = (int16_t)score_diff;
    rec->group_id = group_id;

    if (move->type == MOVE_PLAY) {
        for (int i = 0; i < move->num_placed && i < 7; i++) {
            int r = move->placed[i].row;
            int c = move->placed[i].col;
            char let = move->placed[i].letter;
            rec->placed_sq[i] = (uint8_t)(r * BOARD_SIZE + c);
            int tidx = (let >= 'A' && let <= 'Z') ? (let - 'A') : 0;
            rec->placed_tile[i] = (uint8_t)(tidx + (move->placed[i].is_blank ? 26 : 0));
        }
    }

    /* 3. Leave & Unseen counts */
    int llen = (int)strlen(move->leave);
    for (int i = 0; i < llen; i++) {
        char ch = move->leave[i];
        if (ch == '?') rec->leave_counts[26]++;
        else if (ch >= 'A' && ch <= 'Z') rec->leave_counts[ch - 'A']++;
    }

    char unseen[100];
    Rack empty_rack;
    rack_init(&empty_rack);
    int ucnt = sim_get_unseen_tiles(board, rack ? rack : &empty_rack, unseen);
    for (int i = 0; i < ucnt; i++) {
        char u = unseen[i];
        if (u == '?') rec->unseen_counts[26]++;
        else if (u >= 'A' && u <= 'Z') rec->unseen_counts[u - 'A']++;
    }

    /* 4. Exact Tier 2 sparse indices */
    for (int i = 0; i < MAX_T2_INDICES; i++) rec->t2_indices[i] = 0xFFFF;
    int nt2 = nnue_tier2_extract_all_sparse_indices(board, move, rack, bag_count, score_diff,
                                                    rec->t2_indices, MAX_T2_INDICES);
    rec->num_t2 = (uint16_t)nt2;

    /* 5. Exact Tier 1 compressed nonzero features */
    float t1_dense[NNUE_INPUT_DIM];
    nnue_extract_features_with_score(board, move, rack, bag_count, score_diff, t1_dense);
    int nt1 = 0;
    for (int i = 0; i < NNUE_INPUT_DIM && nt1 < MAX_T1_NZ; i++) {
        float v = t1_dense[i];
        if (fabsf(v) > 1e-4f) {
            int32_t qv = (int32_t)roundf(v * 1000.0f);
            if (qv > 32767) qv = 32767;
            if (qv < -32767) qv = -32767;
            rec->t1_idx[nt1] = (uint16_t)i;
            rec->t1_val_q1000[nt1] = (int16_t)qv;
            nt1++;
        }
    }
    rec->num_t1 = (uint16_t)nt1;
}

static Move select_training_move(const Board *board, const Dawg *dawg, const Rack *rack,
                                 const TileBag *bag, int score_diff, int lattice_steps,
                                 unsigned int *seed, MoveList *out_cands, float *out_q) {
    EngineConfig cfg;
    engine_config_default(&cfg);
    cfg.max_deliberation_steps = lattice_steps;
    cfg.confidence_bar = 0.94f;
    cfg.score_diff = score_diff;

    MoveList all_moves = {0};
    Move best = lattice_search(board, dawg, rack, bag, &cfg, &all_moves, NULL);

    Move chosen = best;
    float chosen_q = best.sim_equity;

    /* Softmax temperature exploration over top 4 lattice candidates for diverse coverage */
    if (all_moves.count > 1 && best.type == MOVE_PLAY) {
        float r = (float)rand_r(seed) / (float)RAND_MAX;
        if (r >= 0.78f) {
            int kmax = all_moves.count < 4 ? all_moves.count : 4;
            float best_eq = all_moves.moves[0].sim_equity;
            float probs[4];
            float sum_p = 0.0f;
            for (int i = 0; i < kmax; i++) {
                probs[i] = expf((all_moves.moves[i].sim_equity - best_eq) / 3.5f);
                sum_p += probs[i];
            }
            float pick = ((float)rand_r(seed) / (float)RAND_MAX) * sum_p;
            float acc = 0.0f;
            for (int i = 0; i < kmax; i++) {
                acc += probs[i];
                if (acc >= pick) {
                    chosen = all_moves.moves[i];
                    chosen_q = chosen.sim_equity;
                    break;
                }
            }
        }
    }

    if (out_q) *out_q = chosen_q;
    if (out_cands) {
        *out_cands = all_moves;
    } else {
        move_list_destroy(&all_moves);
    }
    return chosen;
}

typedef struct {
    int tid;
    int num_games;
    int lattice_steps;
    double t_start;
    double max_seconds;
    const Dawg *dawg;
    FILE *fout;
    int *next_game;
    int *games_done;
    uint32_t *next_group_id;
    long *total_records;
    pthread_mutex_t *io_mutex;
} GenWorkerArgs;

static void* gen_worker_thread(void *arg) {
    GenWorkerArgs *w = (GenWorkerArgs*)arg;
    unsigned int seed = (unsigned int)(4242 + w->tid * 31337 + time(NULL));
    long local_total = 0;

    while (1) {
        if (w->max_seconds > 0.0 && (omp_get_wtime() - w->t_start) >= w->max_seconds) break;
        int g = __atomic_fetch_add(w->next_game, 1, __ATOMIC_RELAXED);
        if (g >= w->num_games) break;

        Board board;
        board_init(&board);

        TileBag bag;
        bag_init(&bag);
        for (int i = bag.count - 1; i > 0; i--) {
            int j = (int)(rand_r(&seed) % (unsigned int)(i + 1));
            char tmp = bag.tiles[i];
            bag.tiles[i] = bag.tiles[j];
            bag.tiles[j] = tmp;
        }

        Rack racks[2];
        rack_init(&racks[0]);
        rack_init(&racks[1]);
        bag_draw_tiles(&bag, &racks[0], RACK_CAPACITY);
        bag_draw_tiles(&bag, &racks[1], RACK_CAPACITY);

        RichTurnRecord *turns = (RichTurnRecord*)calloc(MAX_GAME_TURNS, sizeof(RichTurnRecord));
        if (!turns) continue;
        int turn_count = 0;
        int current_player = g % 2;
        int consecutive_passes = 0;
        int p0_cur = 0, p1_cur = 0;

        int opp_mode = g % 5;
        BotType opp_bot = (opp_mode == 4) ? BOT_MAGPIE_2PLY :
                          (opp_mode == 3 ? BOT_CHAMPIONSHIP_SIM :
                          (opp_mode == 2 ? BOT_BINGO_HUNTER : BOT_HEURISTIC_STATIC));

        while (consecutive_passes < 2 && turn_count < MAX_GAME_TURNS) {
            Rack *ar = &racks[current_player];
            RichTurnRecord *rec = &turns[turn_count];
            rec->board_before = board;
            rec->rack = *ar;
            rec->bag_count = bag.count;
            rec->player = current_player;
            rec->score_diff = (current_player == 0) ? (p0_cur - p1_cur) : (p1_cur - p0_cur);

            Move m;
            if (current_player == 0 || opp_mode <= 1) {
                float q = 0.0f;
                m = select_training_move(&board, w->dawg, ar, &bag, rec->score_diff,
                                         w->lattice_steps, &seed, &rec->cand_moves, &q);
                rec->lattice_future_q = q - (float)m.score;
                rec->has_cands = true;
            } else {
                m = bot_archetype_select_move(opp_bot, &board, w->dawg, ar, bag.count);
                if (m.type == MOVE_PLAY) {
                    float stat_eq = eval_move_static_with_score(&board, &m, bag.count, rec->score_diff);
                    rec->lattice_future_q = stat_eq - (float)m.score;
                } else {
                    rec->lattice_future_q = 0.0f;
                }
                rec->has_cands = false;
            }
            rec->move = m;
            rec->score = m.score;

            if (m.type == MOVE_PLAY) {
                consecutive_passes = 0;
                board_apply_move(&board, &m);
                if (current_player == 0) p0_cur += m.score;
                else p1_cur += m.score;

                for (int p = 0; p < m.num_placed; p++) {
                    char t = m.placed[p].is_blank ? '?' : m.placed[p].letter;
                    rack_remove_tile(ar, t);
                }
                bag_draw_tiles(&bag, ar, m.num_placed);
                turn_count++;
                if (ar->count == 0 && bag.count == 0) break;
            } else if (m.type == MOVE_EXCHANGE) {
                consecutive_passes = 0;
                for (int p = 0; p < m.num_placed; p++) {
                    rack_remove_tile(ar, m.placed[p].letter);
                    bag.tiles[bag.count++] = m.placed[p].letter;
                }
                for (int i = bag.count - 1; i > 0; i--) {
                    int j = (int)(rand_r(&seed) % (unsigned int)(i + 1));
                    char tmp = bag.tiles[i];
                    bag.tiles[i] = bag.tiles[j];
                    bag.tiles[j] = tmp;
                }
                bag_draw_tiles(&bag, ar, m.num_placed);
                turn_count++;
            } else {
                consecutive_passes++;
                turn_count++;
            }
            current_player = 1 - current_player;
        }

        int p0_pen = 0, p1_pen = 0;
        for (int i = 0; i < racks[0].count; i++) {
            char c = racks[0].tiles[i];
            if (c >= 'A' && c <= 'Z') p0_pen += TILE_VALUES[c - 'A'];
        }
        for (int i = 0; i < racks[1].count; i++) {
            char c = racks[1].tiles[i];
            if (c >= 'A' && c <= 'Z') p1_pen += TILE_VALUES[c - 'A'];
        }
        if (racks[0].count == 0 && bag.count == 0) { p0_cur += p1_pen; p1_cur -= p1_pen; }
        else if (racks[1].count == 0 && bag.count == 0) { p1_cur += p0_pen; p0_cur -= p0_pen; }
        else { p0_cur -= p0_pen; p1_cur -= p1_pen; }
        float final_margin_p0 = (float)(p0_cur - p1_cur);

        Mi300xRecord *buf = (Mi300xRecord*)malloc(sizeof(Mi300xRecord) * MAX_GAME_TURNS * (1 + TOP_COUNTERFACT));
        int buf_n = 0;

        for (int t = 0; t < turn_count; t++) {
            if (turns[t].move.type != MOVE_PLAY) {
                if (turns[t].has_cands) move_list_destroy(&turns[t].cand_moves);
                continue;
            }

            float active_next = 26.0f;
            float opp_next = 26.0f;
            if (t + 1 < turn_count && turns[t + 1].move.type == MOVE_PLAY) {
                opp_next = (float)turns[t + 1].score;
            }
            if (t + 2 < turn_count && turns[t + 2].move.type == MOVE_PLAY) {
                active_next = (float)turns[t + 2].score;
            } else {
                PhaseBucket pb = eval_classify_phase(turns[t].bag_count);
                active_next = 26.0f + eval_rack_leave_bucketed(turns[t].move.leave, pb);
            }

            float imm_res = (active_next - 26.0f) - 0.40f * (opp_next - 26.0f);
            float sign = (turns[t].player == 0) ? 1.0f : -1.0f;
            float p_margin = sign * final_margin_p0;
            float win_t = 0.5f;
            if (turns[t].player == 0) win_t = (p0_cur > p1_cur) ? 1.0f : ((p0_cur < p1_cur) ? 0.0f : 0.5f);
            else win_t = (p1_cur > p0_cur) ? 1.0f : ((p1_cur < p0_cur) ? 0.0f : 0.5f);

            float lattice_q = turns[t].lattice_future_q;
            float clamped_margin = fminf(60.0f, fmaxf(-60.0f, p_margin * 0.25f));
            float blended = (0.45f * lattice_q) + (0.40f * imm_res) + (0.15f * clamped_margin);

            uint32_t gid = __atomic_fetch_add(w->next_group_id, 1, __ATOMIC_RELAXED);

            Mi300xRecord *r0 = &buf[buf_n++];
            fill_record_features(r0, &turns[t].board_before, &turns[t].move, &turns[t].rack,
                                 turns[t].bag_count, turns[t].score_diff, gid, 1);
            r0->target_future_pts = blended;
            r0->target_lattice_q = lattice_q;
            r0->target_imm_res = imm_res;
            r0->target_margin = p_margin;
            r0->target_opp_next = opp_next;
            r0->target_win = win_t;
            r0->sample_weight = 1.0f;

            if (turns[t].has_cands && turns[t].cand_moves.count > 1) {
                int emitted = 0;
                for (int c = 0; c < turns[t].cand_moves.count && emitted < TOP_COUNTERFACT; c++) {
                    const Move *cm = &turns[t].cand_moves.moves[c];
                    if (cm->type != MOVE_PLAY) continue;
                    if (cm->score == turns[t].move.score &&
                        strcmp(cm->word, turns[t].move.word) == 0 &&
                        strcmp(cm->leave, turns[t].move.leave) == 0) {
                        continue;
                    }
                    float cf_q = cm->sim_equity - (float)cm->score;
                    float traj_shift = blended - lattice_q;
                    Mi300xRecord *rc = &buf[buf_n++];
                    fill_record_features(rc, &turns[t].board_before, cm, &turns[t].rack,
                                         turns[t].bag_count, turns[t].score_diff, gid, 0);
                    rc->target_future_pts = cf_q + traj_shift;
                    rc->target_lattice_q = cf_q;
                    rc->target_imm_res = imm_res + (cf_q - lattice_q);
                    rc->target_margin = p_margin + (cm->sim_equity - (turns[t].move.score + lattice_q));
                    rc->target_opp_next = opp_next;
                    rc->target_win = win_t;
                    rc->sample_weight = 0.65f;
                    emitted++;
                }
            }

            if (turns[t].has_cands) move_list_destroy(&turns[t].cand_moves);
        }

        if (buf_n > 0) {
            pthread_mutex_lock(w->io_mutex);
            fwrite(buf, sizeof(Mi300xRecord), (size_t)buf_n, w->fout);
            pthread_mutex_unlock(w->io_mutex);
            local_total += buf_n;
        }
        int done = __atomic_add_fetch(w->games_done, 1, __ATOMIC_RELAXED);
        if (done % 500 == 0) {
            double dt = omp_get_wtime() - w->t_start;
            printf("[GEN] %d/%d games | %.1f s elapsed\n", done, w->num_games, dt);
        }
        free(buf);
        free(turns);
    }

    __atomic_fetch_add(w->total_records, local_total, __ATOMIC_RELAXED);
    simulation_cleanup();
    return NULL;
}

int main(int argc, char *argv[]) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int num_games = 20000;
    const char *out_path = "data/mi300x_train.bin";
    int lattice_steps = 16;
    double max_seconds = 0.0;

    if (argc >= 2) num_games = atoi(argv[1]);
    if (argc >= 3) out_path = argv[2];
    if (argc >= 4) lattice_steps = atoi(argv[3]);
    if (argc >= 5) max_seconds = atof(argv[4]);
    if (lattice_steps < 10) lattice_steps = 10;

    int num_threads = omp_get_max_threads();
    if (num_threads < 1) num_threads = 1;
    if (num_threads > 128) num_threads = 128;

    printf("======================================================================\n");
    printf("   TESSERA MI300X 2-PLY BELIEF LATTICE DATASET GENERATOR (PTHREADS)   \n");
    printf("======================================================================\n");
    printf("Games: %d | Lattice Steps/Turn: %d | MaxSeconds: %.0f | Record Size: %zu bytes\n",
           num_games, lattice_steps, max_seconds, sizeof(Mi300xRecord));
    printf("Output: %s | CPU Threads: %d (32 MB stack/thread)\n", out_path, num_threads);

    Dawg *dawg = dawg_load_binary("data/dawg.bin");
    if (!dawg) {
        fprintf(stderr, "Error loading data/dawg.bin\n");
        return 1;
    }
    if (nnue_load(&g_nnue, "data/nnue.bin")) {
        printf("[INFO] Loaded Tier 1 NNUE (data/nnue.bin)\n");
    }
    if (nnue_tier2_load_quantized(&g_nnue_tier2_quantized, "data/nnue_tier2.bin")) {
        printf("[INFO] Loaded Tier 2 Master Net (data/nnue_tier2.bin)\n");
    }

    FILE *fout = fopen(out_path, "wb");
    if (!fout) {
        fprintf(stderr, "Error opening %s for writing\n", out_path);
        dawg_free(dawg);
        return 1;
    }

    uint32_t file_header[4] = {
        MI300X_DATA_MAGIC,
        MI300X_DATA_VER,
        (uint32_t)sizeof(Mi300xRecord),
        0U
    };
    fwrite(file_header, sizeof(uint32_t), 4, fout);

    double t_start = omp_get_wtime();
    long total_records = 0;
    int next_game = 0;
    int games_done = 0;
    uint32_t next_group_id = 1;
    pthread_mutex_t io_mutex = PTHREAD_MUTEX_INITIALIZER;

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 32U * 1024U * 1024U);

    pthread_t threads[128];
    GenWorkerArgs args[128];
    for (int t = 0; t < num_threads; t++) {
        args[t].tid = t;
        args[t].num_games = num_games;
        args[t].lattice_steps = lattice_steps;
        args[t].t_start = t_start;
        args[t].max_seconds = max_seconds;
        args[t].dawg = dawg;
        args[t].fout = fout;
        args[t].next_game = &next_game;
        args[t].games_done = &games_done;
        args[t].next_group_id = &next_group_id;
        args[t].total_records = &total_records;
        args[t].io_mutex = &io_mutex;
        pthread_create(&threads[t], &attr, gen_worker_thread, &args[t]);
    }
    for (int t = 0; t < num_threads; t++) {
        pthread_join(threads[t], NULL);
    }
    pthread_attr_destroy(&attr);
    pthread_mutex_destroy(&io_mutex);

    fseek(fout, 3 * sizeof(uint32_t), SEEK_SET);
    uint32_t total_u32 = (uint32_t)(total_records > 0xFFFFFFFFL ? 0xFFFFFFFFU : total_records);
    fwrite(&total_u32, sizeof(uint32_t), 1, fout);
    fclose(fout);
    dawg_free(dawg);

    double elapsed = omp_get_wtime() - t_start;
    printf("\n>>> Generated %ld rich records (%.2f MB) in %.2f s (%.0f records/sec)\n",
           total_records,
           (double)(total_records * (long)sizeof(Mi300xRecord)) / (1024.0 * 1024.0),
           elapsed,
           (double)total_records / (elapsed > 0.001 ? elapsed : 0.001));
    return 0;
}
