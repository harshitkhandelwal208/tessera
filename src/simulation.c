#include "simulation.h"
#include "eval.h"
#include "movegen.h"
#include "dict.h"
#include "board.h"
#include "court.h"
#include "settle.h"
#include "endgame.h"
#include "bayes_rack.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <time.h>

static _Thread_local Lattice *s_reusable_lattice = NULL;

void simulation_cleanup(void) {
    if (s_reusable_lattice) {
        lattice_free(s_reusable_lattice);
        s_reusable_lattice = NULL;
    }
}

void engine_config_default(EngineConfig *config) {
    config->max_deliberation_steps = 64;
    config->confidence_bar = 0.98f;
    config->use_palimpsest = true;
    config->use_endgame_solver = true;
    config->persistent_tracker = NULL;
    config->score_diff = 0;
}

int sim_get_unseen_tiles(const Board *board, const Rack *player_rack, char unseen[100]) {
    int counts[27];
    for (int i = 0; i < 27; i++) {
        counts[i] = TILE_BAG_DISTRIBUTION[i];
    }

    /* Subtract tiles on board using occupied bitboard */
    for (int w = 0; w < 4; w++) {
        uint64_t mask = board->occupied.b[w];
        while (mask) {
            int bit = __builtin_ctzll(mask);
            mask &= mask - 1;
            int sq = (w << 6) + bit;
            if (sq >= TOTAL_SQUARES) break;
            int r = sq / BOARD_SIZE;
            int c = sq % BOARD_SIZE;
            if (board->cells[r][c].is_blank) {
                counts[26]--;
            } else {
                char t = board->cells[r][c].tile;
                if (t >= 'A' && t <= 'Z') counts[t - 'A']--;
            }
        }
    }

    /* Subtract player rack */
    for (int i = 0; i < player_rack->count; i++) {
        char t = player_rack->tiles[i];
        if (t == '?') {
            counts[26]--;
        } else if (t >= 'A' && t <= 'Z') {
            counts[t - 'A']--;
        }
    }

    int unseen_count = 0;
    for (int i = 0; i < 26; i++) {
        for (int k = 0; k < counts[i]; k++) {
            unseen[unseen_count++] = (char)('A' + i);
        }
    }
    for (int k = 0; k < counts[26]; k++) {
        unseen[unseen_count++] = '?';
    }

    return unseen_count;
}


Move lattice_search(const Board *board, const Dawg *dawg, const Rack *rack,
                    const TileBag *bag, const EngineConfig *config,
                    MoveList *all_moves, EngineMetrics *metrics) {
    clock_t start_time = clock();

    EngineConfig cfg;
    if (config) cfg = *config;
    else engine_config_default(&cfg);

    int bag_remaining = bag ? bag->count : 50;

    /* 1. Initialize lattice components (zero allocations: reuse thread-local pre-allocated lattice) */
    if (!s_reusable_lattice) {
        s_reusable_lattice = lattice_create(16384);
    }
    Lattice *lat = s_reusable_lattice;
    lattice_clear(lat);
    lat->score_diff = cfg.score_diff;
    DirtyQueue dq;
    dirty_queue_init(&dq);
    Palimpsest palimpsest;
    palimpsest_init(&palimpsest);
    Broker broker;
    broker_init(&broker);

    /* 2. Register and expand Root Node */
    bool created = false;
    uint32_t root_idx = lattice_find_or_insert(lat, board, 0, &created);
    lat->root_index = root_idx;

    lattice_expand_node(lat, root_idx, dawg, rack, cfg.use_palimpsest ? &palimpsest : NULL, bag_remaining);
    LatticeNode *root = &lat->nodes[root_idx];

    /* Handle pass or exchange if no moves */
    if (root->num_edges == 0) {
        Move ex_move;
        if (eval_should_exchange(board, rack, bag_remaining, 0.0f, &ex_move)) {
            return ex_move;
        }
        Move pass_move;
        memset(&pass_move, 0, sizeof(Move));
        pass_move.type = MOVE_PASS;
        return pass_move;
    }

    /* Check if exchange is superior to best initial play */
    Move ex_move;
    float best_play_static_equity = eval_move_static_with_score(board, &root->edges[0].move, bag_remaining, cfg.score_diff);
    if (eval_should_exchange(board, rack, bag_remaining,
                            best_play_static_equity, &ex_move)) {
        return ex_move;
    }

    /* 3. Gather Unseen Tiles */
    char unseen[100];
    int unseen_count = sim_get_unseen_tiles(board, rack, unseen);

    /* 4. Exact Deterministic Graph Endgame Solver (Bag exhausted, <= 7 unplayed tiles) */
    if (cfg.use_endgame_solver && bag_remaining == 0 && unseen_count <= 7) {
        Rack exact_opp_rack;
        rack_init(&exact_opp_rack);
        for (int i = 0; i < unseen_count; i++) rack_add_tile(&exact_opp_rack, unseen[i]);

        Move endgame_move;
        int net_margin = 0;
        if (endgame_solve_exact(board, dawg, rack, &exact_opp_rack, &endgame_move, &net_margin)) {
            if (endgame_move.type == MOVE_PLAY || endgame_move.type == MOVE_PASS) {
                endgame_move.leave_equity = (float)net_margin;
                endgame_move.sim_equity = (float)net_margin;
                if (all_moves) {
                    if (!all_moves->moves || all_moves->capacity < 1) {
                        move_list_init(all_moves);
                    }
                    all_moves->count = 1;
                    all_moves->moves[0] = endgame_move;
                }
                if (metrics) {
                    metrics->court_confidence = 1.0f;
                    metrics->deliberation_ms = ((double)(clock() - start_time) / CLOCKS_PER_SEC) * 1000.0;
                }
                return endgame_move;
            }
        }
    }

    /* 5. Initialize or update Bayesian Imperfect-Information Opponent Tracker */
    BayesRackTracker local_tracker;
    BayesRackTracker *bayes_tracker = NULL;
    if (cfg.persistent_tracker) {
        bayes_tracker = (BayesRackTracker *)cfg.persistent_tracker;
        bayes_rack_update_unseen(bayes_tracker, board, rack);
    } else {
        bayes_rack_init(&local_tracker);
        bayes_rack_update_unseen(&local_tracker, board, rack);
        bayes_tracker = &local_tracker;
    }

    uint32_t total_dirty_passes = 0;
    CourtVerdict verdict = court_deliberate(lat, root_idx);

    /* --- LATTICE SETTLING DELIBERATION LOOP WITH ADAPTIVE BANDIT COUNTERPLAY --- */
    int top_k = root->num_edges < 24 ? root->num_edges : 24;
    int max_steps = cfg.max_deliberation_steps;

    /* Base opponent expectation given board phase (points) */
    float base_opp_score = 31.0f;
    if (bag_remaining >= 60) base_opp_score = 33.0f;
    else if (bag_remaining <= 15) base_opp_score = 24.0f;

    /* Risk weights modulated by live score differential: offensive realization prioritized */
    float opp_weight = 0.50f;
    float real_weight = 0.85f;
    if (cfg.score_diff >= 30) {
        opp_weight = 0.65f;   /* When leading, balanced defense */
        real_weight = 0.75f;
    } else if (cfg.score_diff <= -30) {
        opp_weight = 0.35f;   /* When trailing, maximum offensive realization */
        real_weight = 1.00f;
    }

    /* Precompute BoardCrossCache and leave data for all top candidate leaf boards (eliminates thousands of redundant transpositions and cross-checks) */
    static _Thread_local BoardCrossCache s_cand_caches[MAX_LATTICE_EDGES];
    char cand_leaves[MAX_LATTICE_EDGES][RACK_CAPACITY + 1];
    int cand_leave_lens[MAX_LATTICE_EDGES];
    for (int k = 0; k < top_k; k++) {
        uint32_t c_idx = root->edges[k].target_node_idx;
        if (c_idx > 0 && c_idx < lat->num_nodes) {
            board_cross_cache_init(&s_cand_caches[k], &lat->nodes[c_idx].board, dawg);
        }
        cand_leave_lens[k] = (int)strlen(root->edges[k].move.leave);
        memcpy(cand_leaves[k], root->edges[k].move.leave, cand_leave_lens[k] + 1);
    }

    for (int step = 0; step < max_steps && (step < 10 || !verdict.should_adjourn); step++) {
        /* Hard tournament time guard: cap deliberation at 1500 ms per move */
        if (step >= 10 && (((double)(clock() - start_time) / CLOCKS_PER_SEC) * 1000.0) > 1500.0) {
            break;
        }
        /* Dynamically extend deliberation if decision is closely contested */
        if (step == max_steps - 1 && verdict.confidence < 0.70f && max_steps < 80) {
            max_steps += 16;
        }

        /* Sample a concrete opponent rack conditionally from Bayesian posterior, plus remaining unseen bag */
        Rack sim_opp_rack;
        char rem_bag[100];
        int rem_bag_count = 0;
        int draw_cnt = unseen_count < RACK_CAPACITY ? unseen_count : RACK_CAPACITY;
        bayes_rack_sample_with_bag(bayes_tracker, &sim_opp_rack, draw_cnt, rem_bag, &rem_bag_count);

        /* Adaptive bandit candidate active tracking */
        float best_active_q = -1e9f;
        for (int k = 0; k < top_k; k++) {
            if (root->edges[k].q_value > best_active_q) {
                best_active_q = root->edges[k].q_value;
            }
        }

        bool active[MAX_LATTICE_EDGES];
        int num_active = 0;
        for (int k = 0; k < top_k; k++) {
            if (step < 6 || root->edges[k].q_value >= best_active_q - 12.0f) {
                active[k] = true;
                num_active++;
            } else {
                active[k] = false;
            }
        }

        /* If top candidate has decisively broken away from all rivals after step 15, snap adjourn */
        if (num_active <= 1 && step >= 15) {
            break;
        }

        /* Paired evaluation: test all top candidate replies against the EXACT SAME opponent rack AND draw realization */
        float opp_scores[MAX_LATTICE_EDGES] = {0};
        float realized_scores[MAX_LATTICE_EDGES] = {0};
        float sum_opp = 0.0f;
        float sum_realized = 0.0f;

        for (int k = 0; k < top_k; k++) {
            if (!active[k]) continue;

            uint32_t c_idx = root->edges[k].target_node_idx;
            if (c_idx > 0 && c_idx < lat->num_nodes) {
                LatticeNode *leaf = &lat->nodes[c_idx];

                /* 1. Opponent counterplay response on leaf board */
                float best_opp = movegen_find_best_response_equity_cached(&leaf->board, &s_cand_caches[k], dawg, &sim_opp_rack, bag_remaining);
                if (cfg.use_palimpsest) {
                    int ctx = palimpsest_classify(&sim_opp_rack, &leaf->board);
                    best_opp += palimpsest_get_correction(&palimpsest, ctx);
                }
                opp_scores[k] = best_opp;
                sum_opp += best_opp;

                /* 2. Active player's turn-2 draw realization with actual bag tiles */
                Rack my_realized_rack;
                int leave_len = cand_leave_lens[k];
                memcpy(my_realized_rack.tiles, cand_leaves[k], leave_len);
                int needed = RACK_CAPACITY - leave_len;
                int actual_draw = needed < rem_bag_count ? needed : rem_bag_count;
                if (actual_draw > 0) {
                    memcpy(my_realized_rack.tiles + leave_len, rem_bag, actual_draw);
                }
                my_realized_rack.count = leave_len + actual_draw;
                my_realized_rack.tiles[my_realized_rack.count] = '\0';
                float my_realized = movegen_find_best_response_equity_cached(&leaf->board, &s_cand_caches[k], dawg, &my_realized_rack,
                                                                             bag_remaining > 0 ? bag_remaining - 1 : 0);
                realized_scores[k] = my_realized;
                sum_realized += my_realized;
            }
        }

        float mean_opp = num_active > 0 ? (sum_opp / (float)num_active) : base_opp_score;
        float mean_realized = num_active > 0 ? (sum_realized / (float)num_active) : 26.0f;

        for (int k = 0; k < top_k; k++) {
            if (!active[k]) continue;

            uint32_t c_idx = root->edges[k].target_node_idx;
            if (c_idx > 0 && c_idx < lat->num_nodes) {
                LatticeNode *leaf = &lat->nodes[c_idx];
                /*
                 * Combined Paired Differential:
                 * rel_def: paired relative defense (mean_opp - opp_scores[k])
                 * abs_def: absolute defense vs baseline (base_opp_score - opp_scores[k])
                 * real_delta: active player turn-2 realization surplus
                 */
                float rel_def = mean_opp - opp_scores[k];
                float abs_def = base_opp_score - opp_scores[k];
                float def_delta = (0.60f * rel_def) + (0.40f * abs_def);
                float real_delta = realized_scores[k] - mean_realized;
                float combined_delta = (opp_weight * def_delta) + (real_weight * real_delta);

                leaf->belief.samples++;
                leaf->defensive_delta = (leaf->defensive_delta * (float)(leaf->belief.samples - 1) + combined_delta) / (float)leaf->belief.samples;

                float var_reduction = 36.0f / (1.0f + 0.3f * (float)leaf->belief.samples);
                leaf->belief.variance = fmaxf(3.0f, var_reduction);

                for (int p = 0; p < leaf->num_parents; p++) {
                    dirty_queue_push_unique(&dq, lat, leaf->parent_indices[p], fmaxf(1.0f, fabsf(combined_delta)), 1);
                }
                root->edges[k].visits++;
            }
        }

        /* Multi-ply graph expansion: expand top promising frontier leaf */
        if (step == 4 || step == 8 || step == 12 || step == 16) {
            uint32_t leaf_idx = broker_select_frontier_leaf(&broker, lat, root_idx);
            if (leaf_idx > 0 && leaf_idx < lat->num_nodes && !lat->nodes[leaf_idx].is_expanded) {
                lattice_expand_node(lat, leaf_idx, dawg, &sim_opp_rack,
                                   cfg.use_palimpsest ? &palimpsest : NULL, bag_remaining);
            }
        }

        /* Relax the lattice by prioritized backward induction */
        total_dirty_passes += settle_lattice(lat, &dq,
                                            cfg.use_palimpsest ? &palimpsest : NULL,
                                            128);

        /* The Root Court deliberates: P(argmax is best) */
        verdict = court_deliberate(lat, root_idx);
    }

    /* Final root settling pass */
    settle_node_backup(lat, root_idx, &palimpsest);
    verdict = court_deliberate(lat, root_idx);

    /* 4. Extract candidates into all_moves */
    if (all_moves) {
        if (!all_moves->moves || all_moves->capacity < root->num_edges) {
            move_list_init(all_moves);
        }
        all_moves->count = root->num_edges;
        for (int i = 0; i < root->num_edges; i++) {
            all_moves->moves[i] = root->edges[i].move;
            all_moves->moves[i].leave_equity = root->edges[i].q_value;
            all_moves->moves[i].sim_equity = root->edges[i].q_value;
        }
        eval_sort_moves(all_moves);
    }

    Move best_move = root->edges[verdict.best_edge_idx].move;
    best_move.leave_equity = root->edges[verdict.best_edge_idx].q_value;
    best_move.sim_equity = root->edges[verdict.best_edge_idx].q_value;

    clock_t end_time = clock();
    double elapsed_ms = ((double)(end_time - start_time) / CLOCKS_PER_SEC) * 1000.0;

    if (metrics) {
        metrics->nodes_in_lattice = lat->num_nodes;
        metrics->transpositions_merged = lat->total_transpositions_merged;
        metrics->dirty_passes_settled = total_dirty_passes;
        metrics->frontier_leaves_bought = broker.leaves_purchased;
        metrics->court_confidence = verdict.confidence;
        metrics->palimpsest_max_bias = palimpsest.max_absolute_correction;
        metrics->deliberation_ms = elapsed_ms;
    }

    return best_move;
}

Move sim_find_best_move(const Board *board, const Dawg *dawg, const Rack *rack,
                        const TileBag *bag, void *unused_config,
                        MoveList *all_moves) {
    (void)unused_config;
    EngineConfig cfg;
    engine_config_default(&cfg);
    EngineMetrics metrics;
    return lattice_search(board, dawg, rack, bag, &cfg, all_moves, &metrics);
}
