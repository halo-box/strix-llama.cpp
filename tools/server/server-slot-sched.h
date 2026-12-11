#pragma once

#include "server-common.h"
#include "server-task.h"

#include <algorithm>
#include <list>
#include <memory>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // the prompt cache shares a checkpoint with the slot instead of a copy - read checkpoints only on the main loop
    // after creation only hold_checkpoint() changes one: on the main loop, it moves the state to --ctx-checkpoints-dir
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // end of the opening user messages, 0 if unknown (e.g. a raw completion)
    int32_t n_opening = 0;

    void clear() {
        tokens.clear();
        checkpoints.clear();
        n_opening = 0;
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            n_opening,
        };
    }

    // n_prefix: tokens shared with a new prompt
    // false if the new prompt belongs to another chat, e.g. one with the same system prompt
    bool is_same_chat(int32_t n_prefix) const {
        return n_prefix >= std::min(n_opening, n_tokens());
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;

    // number of tokens of the new prompt that do not have to be processed again
    int32_t n_reuse(const server_tokens & tokens_new, int32_t n_swa, llama_pos pos_min) const;
};

struct server_prompt_data {
    common_state_data main;
    common_state_data drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    // unique within the cache, set by alloc()
    uint64_t id = 0;

    // min position of the saved state
    llama_pos pos_min = -1;

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            // --cache-ram counts memory: a checkpoint written to --ctx-checkpoints-dir holds its state in a file
            res += ckpt->size_mem();
        }

        return res;
    }
};

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    std::list<server_prompt_cache_state> states;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    uint64_t id_last = 0;

    // the entry the last failed load() could not restore
    uint64_t id_failed = 0;

    bool contains(uint64_t id) const;

    size_t size() const;

    size_t n_tokens() const;

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // the entry that saves the most tokens of the new prompt, states.end() if none is better than
    // a state that saves n_reuse_min tokens and shares lcp_min tokens
    std::list<server_prompt_cache_state>::iterator find(const server_tokens & tokens_new, int32_t n_swa, int32_t n_reuse_min, int32_t lcp_min);

    // the entry leaves the cache only when its own chat continues, another chat gets a copy
    bool load(server_prompt & prompt, const server_tokens & tokens_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, int32_t n_swa);

    void update();
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // only for logging

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;

    // an idle slot with another chat that starts like the task, -1 if none
    // it keeps its state, the shared part goes through the prompt cache
    int id_slot_src = -1;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // without a prompt cache there is no copy to start from, so a similar chat is overwritten
    bool has_prompt_cache = false;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task) const;
};
