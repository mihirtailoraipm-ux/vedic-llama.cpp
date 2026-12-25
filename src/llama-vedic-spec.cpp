//
// llama-vedic-spec.cpp — Lopanasthapanabhyam Draft-Free Self-Speculative Decoding Engine (Step 2.6)
//
// Zero extra draft model weights!
//   1. Draft K tokens with middle-layer FFN skip mask active (~28-35% fewer weight reads per draft token).
//   2. Cleanly roll back draft KV cache slots (zero KV corruption!).
//   3. Verify [last_committed_tok, draft_1, ..., draft_K] in ONE batched full-model forward pass.
//   4. Apply exact lossless rejection sampling (exact greedy argmax when temp <= 0; Leviathan p/q when temp > 0).
//   5. Adaptive EMA controller automatically throttles off drafting if acceptance < min_accept_rate.
//

#include "llama.h"
#include "llama-impl.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

struct llama_vedic_spec_state {
    llama_context          * ctx = nullptr;
    llama_vedic_spec_params  params;
    llama_vedic_spec_stats   stats;
    int32_t                  n_layer = 0;
    int32_t                  n_vocab = 0;
    std::vector<uint8_t>     skip_mask; // 0/1 byte vector passed as bool*
    std::mt19937             rng;
};

static llama_token argmax_token(const float * logits, int32_t n_vocab) {
    llama_token best = 0;
    float best_val = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best     = i;
        }
    }
    return best;
}

static void softmax_probs(const float * logits, int32_t n_vocab, float temp, std::vector<float> & probs) {
    probs.resize((size_t)n_vocab);
    float max_l = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    const float inv_t = 1.0f / std::fmax(temp, 1e-6f);
    double sum = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float e = std::exp((logits[i] - max_l) * inv_t);
        probs[(size_t)i] = e;
        sum += (double)e;
    }
    const float inv_s = (sum > 0.0) ? (float)(1.0 / sum) : (1.0f / (float)n_vocab);
    for (int32_t i = 0; i < n_vocab; ++i) {
        probs[(size_t)i] *= inv_s;
    }
}

static llama_token sample_categorical(const std::vector<float> & probs, std::mt19937 & rng) {
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    const float u = ud(rng);
    float acc = 0.0f;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (u <= acc) {
            return (llama_token)i;
        }
    }
    return (llama_token)(probs.size() - 1);
}

llama_vedic_spec_params llama_vedic_spec_default_params(void) {
    llama_vedic_spec_params p;
    p.n_draft         = 4;
    p.ffn_skip_ratio  = 0.40f;
    p.min_accept_rate = 0.45f;
    p.temperature     = 0.0f;
    p.rng_seed        = 42u;
    return p;
}

llama_vedic_spec_state * llama_vedic_spec_init(llama_context * ctx, llama_vedic_spec_params params) {
    if (!ctx) {
        return nullptr;
    }
    auto * st = new llama_vedic_spec_state();
    st->ctx     = ctx;
    st->params  = params;
    st->stats   = {};
    st->stats.ema_accept_rate = 1.0f;
    st->rng.seed(params.rng_seed);

    const llama_model * model = llama_get_model(ctx);
    st->n_layer = llama_model_n_layer(model);
    st->n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    // Build middle-layer FFN skip mask: always protect first & last edge layers
    st->skip_mask.assign((size_t)st->n_layer, 0);
    int32_t n_skip = (int32_t)std::lround((double)st->n_layer * (double)std::clamp(params.ffn_skip_ratio, 0.0f, 0.75f));
    if (st->n_layer <= 2) {
        // For tiny 2-layer test models, skip layer 0 FFN only if skip_ratio > 0
        if (n_skip > 0 && st->n_layer == 2) {
            st->skip_mask[0] = 1;
        }
    } else {
        n_skip = std::min<int32_t>(n_skip, st->n_layer - 2);
        const int32_t start = (st->n_layer - n_skip) / 2;
        for (int32_t i = 0; i < n_skip; ++i) {
            st->skip_mask[(size_t)(start + i)] = 1;
        }
    }
    return st;
}

void llama_vedic_spec_free(llama_vedic_spec_state * st) {
    if (!st) {
        return;
    }
    if (st->ctx) {
        llama_set_vedic_skip_ffn_mask(st->ctx, nullptr, 0);
    }
    delete st;
}

llama_vedic_spec_stats llama_vedic_spec_get_stats(const llama_vedic_spec_state * st) {
    if (!st) {
        return llama_vedic_spec_stats{};
    }
    return st->stats;
}

int32_t llama_vedic_spec_step(
        llama_vedic_spec_state * st,
        llama_seq_id             seq_id,
        llama_token              last_committed_tok,
        llama_pos              * cur_pos_inout,
        llama_token            * accepted_out,
        int32_t                  max_out) {
    if (!st || !cur_pos_inout || !accepted_out || max_out < 1) {
        return -1;
    }

    llama_context * ctx  = st->ctx;
    llama_memory_t  mem  = llama_get_memory(ctx);
    const llama_pos base_pos = *cur_pos_inout;
    const bool greedy = (st->params.temperature <= 0.0f);

    const int32_t K = (st->stats.throttled_off || st->params.n_draft <= 0)
                    ? 0
                    : std::min<int32_t>(st->params.n_draft, max_out - 1);

    // Fallback: single exact full-model token step (when K == 0 or throttled off)
    if (K == 0) {
        llama_set_vedic_skip_ffn_mask(ctx, nullptr, 0);
        llama_batch_ext * b = llama_batch_ext_init(ctx);
        const int32_t idx = llama_batch_ext_add_token(b, seq_id, last_committed_tok);
        llama_pos pos = base_pos;
        llama_batch_ext_set_pos(b, idx, &pos);
        llama_batch_ext_set_output_logits(b, idx, true);
        const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
        llama_batch_ext_free(b);
        if (rc != 0) return -2;

        const float * logits = llama_get_logits_ith(ctx, 0);
        if (greedy) {
            accepted_out[0] = argmax_token(logits, st->n_vocab);
        } else {
            std::vector<float> p;
            softmax_probs(logits, st->n_vocab, st->params.temperature, p);
            accepted_out[0] = sample_categorical(p, st->rng);
        }
        *cur_pos_inout = base_pos + 1;
        st->stats.n_committed += 1;
        st->stats.n_verify_steps += 1;
        return 1;
    }

    // -----------------------------------------------------------------------
    // Phase 1: Draft K tokens with middle-layer FFN skip mask active!
    // -----------------------------------------------------------------------
    std::vector<bool> mask_bool((size_t)st->n_layer);
    for (int32_t i = 0; i < st->n_layer; ++i) {
        mask_bool[(size_t)i] = (st->skip_mask[(size_t)i] != 0);
    }
    // Avoid std::vector<bool>::data() (bit-packed); pass raw bool array
    std::vector<uint8_t> raw_bool((size_t)st->n_layer);
    for (int32_t i = 0; i < st->n_layer; ++i) raw_bool[(size_t)i] = st->skip_mask[(size_t)i];
    llama_set_vedic_skip_ffn_mask(ctx, (const bool *)raw_bool.data(), st->n_layer);

    std::vector<llama_token> draft_toks((size_t)K);
    std::vector<std::vector<float>> draft_probs;
    if (!greedy) {
        draft_probs.resize((size_t)K);
    }

    llama_batch_ext * b_draft = llama_batch_ext_init(ctx);
    llama_token cur_tok = last_committed_tok;
    for (int32_t k = 0; k < K; ++k) {
        llama_batch_ext_clear(b_draft);
        const int32_t idx = llama_batch_ext_add_token(b_draft, seq_id, cur_tok);
        llama_pos pos = base_pos + k;
        llama_batch_ext_set_pos(b_draft, idx, &pos);
        llama_batch_ext_set_output_logits(b_draft, idx, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b_draft) != 0) {
            llama_batch_ext_free(b_draft);
            llama_set_vedic_skip_ffn_mask(ctx, nullptr, 0);
            return -3;
        }
        const float * logits = llama_get_logits_ith(ctx, 0);
        if (greedy) {
            cur_tok = argmax_token(logits, st->n_vocab);
        } else {
            softmax_probs(logits, st->n_vocab, st->params.temperature, draft_probs[(size_t)k]);
            cur_tok = sample_categorical(draft_probs[(size_t)k], st->rng);
        }
        draft_toks[(size_t)k] = cur_tok;
    }
    llama_batch_ext_free(b_draft);

    // -----------------------------------------------------------------------
    // Phase 2: Roll back ALL draft KV slots & run ONE exact full-model verify batch!
    // -----------------------------------------------------------------------
    llama_memory_seq_rm(mem, seq_id, base_pos, -1);
    llama_set_vedic_skip_ffn_mask(ctx, nullptr, 0);

    llama_batch_ext * b_ver = llama_batch_ext_init(ctx);
    for (int32_t k = 0; k <= K; ++k) {
        const llama_token tok = (k == 0) ? last_committed_tok : draft_toks[(size_t)(k - 1)];
        const int32_t idx = llama_batch_ext_add_token(b_ver, seq_id, tok);
        llama_pos pos = base_pos + k;
        llama_batch_ext_set_pos(b_ver, idx, &pos);
        llama_batch_ext_set_output_logits(b_ver, idx, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b_ver) != 0) {
        llama_batch_ext_free(b_ver);
        return -4;
    }
    llama_batch_ext_free(b_ver);

    // -----------------------------------------------------------------------
    // Phase 3: Exact lossless speculative acceptance + bonus/correction token!
    // -----------------------------------------------------------------------
    int32_t n_acc = 0;
    int32_t n_emit = 0;

    if (greedy) {
        for (int32_t k = 0; k < K; ++k) {
            const float * logits_k = llama_get_logits_ith(ctx, k);
            const llama_token exact_tok = argmax_token(logits_k, st->n_vocab);
            accepted_out[n_emit++] = exact_tok;
            if (exact_tok == draft_toks[(size_t)k]) {
                ++n_acc;
            } else {
                // First mismatch emitted exact_tok as correction; stop!
                break;
            }
        }
        if (n_acc == K) {
            // All K draft tokens matched! Emit free (K+1)-th bonus token from logits[K]!
            const float * logits_bonus = llama_get_logits_ith(ctx, K);
            accepted_out[n_emit++] = argmax_token(logits_bonus, st->n_vocab);
        }
    } else {
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::vector<float> p;
        for (int32_t k = 0; k < K; ++k) {
            const float * logits_k = llama_get_logits_ith(ctx, k);
            softmax_probs(logits_k, st->n_vocab, st->params.temperature, p);
            const llama_token x = draft_toks[(size_t)k];
            const float px = p[(size_t)x];
            const float qx = std::fmax(draft_probs[(size_t)k][(size_t)x], 1e-12f);
            if (ud(st->rng) < std::fmin(1.0f, px / qx)) {
                accepted_out[n_emit++] = x;
                ++n_acc;
            } else {
                // Sample from exact residual distribution norm(max(0, p - q))
                std::vector<float> res((size_t)st->n_vocab, 0.0f);
                double rsum = 0.0;
                for (int32_t v = 0; v < st->n_vocab; ++v) {
                    const float diff = std::fmax(0.0f, p[(size_t)v] - draft_probs[(size_t)k][(size_t)v]);
                    res[(size_t)v] = diff;
                    rsum += (double)diff;
                }
                if (rsum > 1e-9) {
                    const float inv_r = (float)(1.0 / rsum);
                    for (float & v : res) v *= inv_r;
                    accepted_out[n_emit++] = sample_categorical(res, st->rng);
                } else {
                    accepted_out[n_emit++] = sample_categorical(p, st->rng);
                }
                break;
            }
        }
        if (n_acc == K) {
            softmax_probs(llama_get_logits_ith(ctx, K), st->n_vocab, st->params.temperature, p);
            accepted_out[n_emit++] = sample_categorical(p, st->rng);
        }
    }

    // Trim rejected tail KV entries so committed KV cache ends strictly at base_pos + n_emit - 1
    // Note: verification batch wrote positions [base_pos .. base_pos + K].
    // The token accepted_out[n_emit - 1] has NOT yet been fed as input; its KV slot will be
    // written at position (base_pos + n_emit) on the NEXT step!
    // Wait: positions [base_pos .. base_pos + n_acc] correspond to [last_committed_tok, draft_0 .. draft_{n_acc-1}].
    // Those n_acc + 1 == n_emit input tokens are ALL valid committed tokens!
    // Any slots strictly after base_pos + n_acc (i.e. >= base_pos + n_emit) belong to rejected drafts and must be removed!
    const llama_pos keep_end = base_pos + n_emit;
    if (keep_end <= base_pos + K) {
        llama_memory_seq_rm(mem, seq_id, keep_end, -1);
    }

    *cur_pos_inout = keep_end;

    // Update adaptive EMA safety controller (Risk R6)
    st->stats.n_drafted      += K;
    st->stats.n_accepted     += n_acc;
    st->stats.n_committed    += n_emit;
    st->stats.n_verify_steps += 1;
    const float step_rate = (float)n_acc / (float)K;
    st->stats.ema_accept_rate = 0.90f * st->stats.ema_accept_rate + 0.10f * step_rate;
    if (st->stats.n_verify_steps >= 16 && st->stats.ema_accept_rate < st->params.min_accept_rate) {
        st->stats.throttled_off = true;
    }

    return n_emit;
}
