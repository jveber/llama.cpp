#pragma once

#include "ggml-backend.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>

#ifndef _WIN32
#    include <pthread.h>
#endif

constexpr int32_t SERVER_PP_NUM_WORKERS          = 2;
constexpr size_t  SERVER_PP_WORKER_STACK_BYTES   = 8u * 1024u * 1024u;
constexpr int32_t SERVER_PP_DFLASH_SLIDING_WIN   = 2048;

enum class server_pp_handoff_mode {
    NONE  = 0,
    SYNC  = 1,
    EVENT = 2,
};

enum class server_pp_priority {
    DECODE  = 0,
    PREFILL = 1,
};

struct server_pp_telemetry {
    double  stage0_hold_ms_total  = 0.0;
    double  stage0_wait_ms_total  = 0.0;
    double  stage1_hold_ms_total  = 0.0;
    double  stage1_wait_ms_total  = 0.0;
    double  boundary_copy_us_avg  = 0.0;
    int64_t stage0_steps          = 0;
    int64_t stage1_steps          = 0;
    int64_t prefill_preempt_count = 0;
};

// Worker thread with an explicit 8 MiB stack to avoid recursive graph DFS overflow on Windows
class server_pp_thread {
public:
    server_pp_thread() = default;
    server_pp_thread(const server_pp_thread &) = delete;
    server_pp_thread & operator=(const server_pp_thread &) = delete;

    ~server_pp_thread();

    void start(std::function<void()> fn);
    void join();

private:
#ifdef _WIN32
    static unsigned __stdcall trampoline(void * arg);
    void * handle = nullptr;
#else
    static void * trampoline(void * arg);
    pthread_t handle = {};
#endif
    bool started = false;
};

// Coordinates exclusive Stage0 (CPU + GPU0) and Stage1 (GPU1 + sampling + draft) turns across 2 workers.
// Lock order is strictly acyclic (Stage0 -> Stage1, release Stage0, release Stage1) so deadlock is impossible.
class server_pp_coordinator {
public:
    server_pp_coordinator(ggml_backend_dev_t dev0, ggml_backend_dev_t dev1, server_pp_handoff_mode mode);
    ~server_pp_coordinator();

    server_pp_coordinator(const server_pp_coordinator &) = delete;
    server_pp_coordinator & operator=(const server_pp_coordinator &) = delete;

    server_pp_handoff_mode get_mode() const { return mode; }
    ggml_backend_dev_t     get_dev_stage0() const { return dev_stage0; }
    ggml_backend_dev_t     get_dev_stage1() const { return dev_stage1; }

    ggml_backend_event_t acquire_stage(int stage_idx, int worker_id, server_pp_priority prio);
    void                 release_stage(int stage_idx, int worker_id, ggml_backend_t backend_to_signal, int64_t hold_us);

    void record_boundary_us(int64_t us);

    bool profile_enabled() const { return prof_enabled; }
    void record_step_profile(
            int worker_id,
            int64_t inject_us,
            int64_t seq_rm_us,
            int64_t draft_us,
            int64_t host_gap_us,
            int64_t n_draft,
            int64_t n_acc,
            int64_t n_reused,
            int64_t n_reallocs);
    void log_profile_summary(int64_t steps) const;

    server_pp_telemetry get_telemetry() const;

private:
    struct stage_lock {
        std::mutex              mtx;
        std::condition_variable cv;
        int                     owner           = -1;
        int                     last_owner      = -1;
        ggml_backend_event_t    last_event      = nullptr;
        int                     waiters_decode  = 0;
        int                     waiters_prefill = 0;
    };

    ggml_backend_dev_t     dev_stage0 = nullptr;
    ggml_backend_dev_t     dev_stage1 = nullptr;
    server_pp_handoff_mode mode       = server_pp_handoff_mode::SYNC;
    stage_lock             stages[2];
    ggml_backend_event_t   ev_stage0[SERVER_PP_NUM_WORKERS] = { nullptr, nullptr };
    ggml_backend_event_t   ev_stage1[SERVER_PP_NUM_WORKERS] = { nullptr, nullptr };

    std::atomic<int64_t> stage0_wait_us        { 0 };
    std::atomic<int64_t> stage0_hold_us        { 0 };
    std::atomic<int64_t> stage0_count          { 0 };
    std::atomic<int64_t> stage1_wait_us        { 0 };
    std::atomic<int64_t> stage1_hold_us        { 0 };
    std::atomic<int64_t> stage1_count          { 0 };
    std::atomic<int64_t> boundary_us           { 0 };
    std::atomic<int64_t> boundary_count        { 0 };
    std::atomic<int64_t> prefill_preempt_count { 0 };

    bool prof_enabled = false;
    std::atomic<int64_t> prof_steps         { 0 };
    std::atomic<int64_t> prof_inject_us     { 0 };
    std::atomic<int64_t> prof_seq_rm_us     { 0 };
    std::atomic<int64_t> prof_draft_us      { 0 };
    std::atomic<int64_t> prof_host_gap_us   { 0 };
    std::atomic<int64_t> prof_draft_toks[SERVER_PP_NUM_WORKERS]  = { {0}, {0} };
    std::atomic<int64_t> prof_draft_acc[SERVER_PP_NUM_WORKERS]   = { {0}, {0} };
    std::atomic<int64_t> prof_reused[SERVER_PP_NUM_WORKERS]      = { {0}, {0} };
    std::atomic<int64_t> prof_reallocs[SERVER_PP_NUM_WORKERS]    = { {0}, {0} };
};

class server_pp_step_guard;

struct server_pp_hook_state {
    int                     worker_id    = 0;
    server_pp_coordinator * coord        = nullptr;
    server_pp_step_guard  * active_guard = nullptr;
};

// RAII guard enabling the split callback strictly during a measured step and guaranteeing unlock on exit/error
class server_pp_step_guard {
public:
    server_pp_step_guard(server_pp_hook_state & st, server_pp_priority prio);
    ~server_pp_step_guard();

    server_pp_step_guard(const server_pp_step_guard &) = delete;
    server_pp_step_guard & operator=(const server_pp_step_guard &) = delete;

    void set_final_stage0_backend(ggml_backend_t backend);
    void set_final_stage1_backend(ggml_backend_t backend);
    void acquire_stage0_explicit(ggml_backend_t stage0_backend);
    void acquire_stage1_explicit(ggml_backend_t stage1_backend);
    bool is_holding_stage1() const { return holds_stage1; }
    void on_split(ggml_backend_t backend, enum ggml_backend_sched_split_stage stage);
    void release_all();

private:
    server_pp_hook_state & state;
    server_pp_priority     priority             = server_pp_priority::DECODE;
    bool                   holds_stage0         = false;
    bool                   holds_stage1         = false;
    int64_t                t_stage0_start       = 0;
    int64_t                t_stage1_start       = 0;
    int64_t                t_boundary_start     = 0;
    ggml_backend_t         backend_stage0       = nullptr;
    ggml_backend_t         backend_stage1       = nullptr;
    ggml_backend_t         final_stage0_backend = nullptr;
    ggml_backend_t         final_stage1_backend = nullptr;
    ggml_backend_event_t   wait_ev_stage0       = nullptr;
    ggml_backend_event_t   wait_ev_stage1       = nullptr;
};

void server_pp_sched_split_cb(
        ggml_backend_sched_t sched,
        ggml_backend_t backend,
        int split_id,
        int n_splits,
        enum ggml_backend_sched_split_stage stage,
        void * user_data);
