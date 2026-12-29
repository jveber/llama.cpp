// Standalone Phase 1 PoC benchmark for 2-stream antiphase pipeline parallelism (1F1B ping-pong)
// Shares one read-only llama_model (and optional draft model) across two independent llama_context workers
// coordinated via a device-based Stage0 (CUDA0 + CPU) / Stage1 (CUDA1 + sampling + draft) lock-coupling barrier.

#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "llama.h"
#include "log.h"
#include "sampling.h"
#include "speculative.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <process.h>
#    include <windows.h>
#else
#    include <pthread.h>
#endif

namespace {

constexpr int32_t kNumWorkers          = 2;
constexpr size_t  kWorkerStackBytes    = 8u * 1024u * 1024u;
constexpr int32_t kDFlashSlidingWindow = 2048;

enum class handoff_mode {
    NONE  = 0, // no coordination (naive contention or single-stream baseline)
    SYNC  = 1, // host synchronize Stage0/Stage1 backend before releasing stage lock
    EVENT = 2, // GPU-side ggml_backend_event record/wait handoff (zero host wait on Stage0->Stage1)
};

enum class stage_priority {
    DECODE  = 0,
    PREFILL = 1,
};

struct bench_options {
    std::string mode         = "all"; // all (single+sync+event), full (+naive), single, naive, sync, event
    int32_t     prompt_len   = 0;     // >0 pads/truncates prompt to exact token count
    bool        use_mtp      = false;
    bool        no_mtp       = false;
    bool        skip_verify  = false;
    bool        user_set_ctk = false;
    bool        user_set_ctv = false;
    bool        user_set_ub  = false;
    bool        user_set_b   = false;
    bool        user_set_fa  = false;
    bool        user_set_n   = false;
    bool        user_set_t   = false;
    bool        user_set_tb  = false;
    bool        user_set_pl  = false;
    bool        user_set_plb = false;
    bool        user_set_tmp = false;
    bool        user_set_sm  = false;
    bool        user_set_dmx = false;
    bool        user_set_spc = false;
};

struct vram_snapshot {
    size_t free_mib[2]  = { 0, 0 };
    size_t used_mib[2]  = { 0, 0 };
    size_t total_mib[2] = { 0, 0 };
};

static vram_snapshot query_vram(ggml_backend_dev_t dev0, ggml_backend_dev_t dev1) {
    vram_snapshot snap;
    ggml_backend_dev_t devs[2] = { dev0, dev1 };
    for (int i = 0; i < 2; ++i) {
        if (!devs[i]) {
            continue;
        }
        size_t free_b  = 0;
        size_t total_b = 0;
        ggml_backend_dev_memory(devs[i], &free_b, &total_b);
        snap.free_mib[i]  = free_b / (1024u * 1024u);
        snap.total_mib[i] = total_b / (1024u * 1024u);
        snap.used_mib[i]  = (total_b >= free_b) ? (total_b - free_b) / (1024u * 1024u) : 0;
    }
    return snap;
}

static void print_vram(const char * label, ggml_backend_dev_t dev0, ggml_backend_dev_t dev1) {
    const vram_snapshot s = query_vram(dev0, dev1);
    LOG_INF("[VRAM] %-28s | %s: used %5zu / %5zu MiB (free %5zu MiB) | %s: used %5zu / %5zu MiB (free %5zu MiB)\n",
            label,
            dev0 ? ggml_backend_dev_name(dev0) : "GPU0", s.used_mib[0], s.total_mib[0], s.free_mib[0],
            dev1 ? ggml_backend_dev_name(dev1) : "GPU1", s.used_mib[1], s.total_mib[1], s.free_mib[1]);
}

// Spawn a worker thread with an explicit 8 MiB stack to avoid recursive graph DFS overflow on Windows
class large_stack_thread {
public:
    large_stack_thread() = default;
    large_stack_thread(const large_stack_thread &) = delete;
    large_stack_thread & operator=(const large_stack_thread &) = delete;

    explicit large_stack_thread(std::function<void()> fn) {
        start(std::move(fn));
    }

    ~large_stack_thread() {
        join();
    }

    void start(std::function<void()> fn) {
        auto * heap_fn = new std::function<void()>(std::move(fn));
#ifdef _WIN32
        uintptr_t h = _beginthreadex(nullptr, (unsigned) kWorkerStackBytes, &trampoline, heap_fn, 0, nullptr);
        if (h == 0) {
            delete heap_fn;
            throw std::runtime_error("_beginthreadex failed");
        }
        handle = reinterpret_cast<HANDLE>(h);
        started = true;
#else
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, kWorkerStackBytes);
        int rc = pthread_create(&handle, &attr, &trampoline, heap_fn);
        pthread_attr_destroy(&attr);
        if (rc != 0) {
            delete heap_fn;
            throw std::runtime_error("pthread_create failed");
        }
        started = true;
#endif
    }

    void join() {
        if (!started) {
            return;
        }
#ifdef _WIN32
        WaitForSingleObject(handle, INFINITE);
        CloseHandle(handle);
        handle = nullptr;
#else
        pthread_join(handle, nullptr);
#endif
        started = false;
    }

private:
#ifdef _WIN32
    static unsigned __stdcall trampoline(void * arg) {
        std::unique_ptr<std::function<void()>> fn(static_cast<std::function<void()> *>(arg));
        (*fn)();
        return 0;
    }
    HANDLE handle = nullptr;
#else
    static void * trampoline(void * arg) {
        std::unique_ptr<std::function<void()>> fn(static_cast<std::function<void()> *>(arg));
        (*fn)();
        return nullptr;
    }
    pthread_t handle = {};
#endif
    bool started = false;
};

struct stage_stats {
    std::atomic<int64_t> stage0_wait_us { 0 };
    std::atomic<int64_t> stage0_hold_us { 0 };
    std::atomic<int64_t> stage0_count   { 0 };
    std::atomic<int64_t> stage1_wait_us { 0 };
    std::atomic<int64_t> stage1_hold_us { 0 };
    std::atomic<int64_t> stage1_count   { 0 };
    std::atomic<int64_t> boundary_us    { 0 };
    std::atomic<int64_t> boundary_count { 0 };

    void reset() {
        stage0_wait_us = 0;
        stage0_hold_us = 0;
        stage0_count   = 0;
        stage1_wait_us = 0;
        stage1_hold_us = 0;
        stage1_count   = 0;
        boundary_us    = 0;
        boundary_count = 0;
    }
};

// Coordinates exclusive Stage0 (CPU + CUDA0) and Stage1 (CUDA1 + sampling + draft) turns
// Lock order is strictly acyclic (Stage0 -> Stage1, release Stage0, release Stage1) so deadlock is impossible
class stage_coordinator {
public:
    stage_coordinator(ggml_backend_dev_t dev0, ggml_backend_dev_t dev1)
        : dev_stage0(dev0), dev_stage1(dev1) {
        for (int i = 0; i < kNumWorkers; ++i) {
            if (dev_stage0) {
                ev_stage0[i] = ggml_backend_event_new(dev_stage0);
            }
            if (dev_stage1) {
                ev_stage1[i] = ggml_backend_event_new(dev_stage1);
            }
        }
    }

    ~stage_coordinator() {
        for (int i = 0; i < kNumWorkers; ++i) {
            if (ev_stage0[i]) {
                ggml_backend_event_free(ev_stage0[i]);
            }
            if (ev_stage1[i]) {
                ggml_backend_event_free(ev_stage1[i]);
            }
        }
    }

    stage_coordinator(const stage_coordinator &) = delete;
    stage_coordinator & operator=(const stage_coordinator &) = delete;

    void reset(handoff_mode m) {
        mode = m;
        for (int s = 0; s < 2; ++s) {
            std::lock_guard<std::mutex> lk(stages[s].mtx);
            stages[s].owner           = -1;
            stages[s].last_owner      = -1;
            stages[s].last_event      = nullptr;
            stages[s].waiters_decode  = 0;
            stages[s].waiters_prefill = 0;
        }
        stats.reset();
    }

    handoff_mode get_mode() const { return mode; }
    ggml_backend_dev_t get_dev_stage0() const { return dev_stage0; }
    ggml_backend_dev_t get_dev_stage1() const { return dev_stage1; }

    ggml_backend_event_t acquire_stage(int stage_idx, int worker_id, stage_priority prio, int64_t & out_wait_us) {
        if (mode == handoff_mode::NONE) {
            out_wait_us = 0;
            return nullptr;
        }

        auto & st = stages[stage_idx];
        const int64_t t0 = ggml_time_us();

        std::unique_lock<std::mutex> lk(st.mtx);
        if (prio == stage_priority::DECODE) {
            st.waiters_decode++;
        } else {
            st.waiters_prefill++;
        }

        auto can_enter = [&]() -> bool {
            if (st.owner != -1) {
                return false;
            }
            // decode always preempts prefill
            if (prio == stage_priority::PREFILL && st.waiters_decode > 0) {
                return false;
            }
            // alternate between workers of equal priority when both are waiting
            const int total_same = (prio == stage_priority::DECODE) ? st.waiters_decode : st.waiters_prefill;
            if (total_same > 1 && st.last_owner == worker_id) {
                return false;
            }
            return true;
        };

        st.cv.wait(lk, can_enter);

        if (prio == stage_priority::DECODE) {
            st.waiters_decode--;
        } else {
            st.waiters_prefill--;
        }

        st.owner = worker_id;
        // same worker's stream is already FIFO in-order, so skip event wait in np=1 fast path
        ggml_backend_event_t wait_ev = (mode == handoff_mode::EVENT && st.last_owner != -1 && st.last_owner != worker_id)
            ? st.last_event
            : nullptr;

        out_wait_us = ggml_time_us() - t0;
        if (stage_idx == 0) {
            stats.stage0_wait_us.fetch_add(out_wait_us, std::memory_order_relaxed);
            stats.stage0_count.fetch_add(1, std::memory_order_relaxed);
        } else {
            stats.stage1_wait_us.fetch_add(out_wait_us, std::memory_order_relaxed);
            stats.stage1_count.fetch_add(1, std::memory_order_relaxed);
        }
        return wait_ev;
    }

    void release_stage(int stage_idx, int worker_id, ggml_backend_t backend_to_signal, int64_t hold_us) {
        if (mode == handoff_mode::NONE) {
            return;
        }

        ggml_backend_event_t ev_recorded = nullptr;
        if (backend_to_signal != nullptr) {
            if (mode == handoff_mode::SYNC) {
                ggml_backend_synchronize(backend_to_signal);
            } else if (mode == handoff_mode::EVENT) {
                ggml_backend_event_t ev = (stage_idx == 0) ? ev_stage0[worker_id] : ev_stage1[worker_id];
                if (ev != nullptr) {
                    ggml_backend_event_record(ev, backend_to_signal);
                    ev_recorded = ev;
                } else {
                    ggml_backend_synchronize(backend_to_signal);
                }
            }
        }

        if (stage_idx == 0) {
            stats.stage0_hold_us.fetch_add(hold_us, std::memory_order_relaxed);
        } else {
            stats.stage1_hold_us.fetch_add(hold_us, std::memory_order_relaxed);
        }

        auto & st = stages[stage_idx];
        {
            std::lock_guard<std::mutex> lk(st.mtx);
            GGML_ASSERT(st.owner == worker_id);
            st.owner      = -1;
            st.last_owner = worker_id;
            st.last_event = ev_recorded;
        }
        st.cv.notify_all();
    }

    stage_stats stats;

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

    ggml_backend_dev_t   dev_stage0 = nullptr;
    ggml_backend_dev_t   dev_stage1 = nullptr;
    handoff_mode         mode       = handoff_mode::NONE;
    stage_lock           stages[2];
    ggml_backend_event_t ev_stage0[kNumWorkers] = { nullptr, nullptr };
    ggml_backend_event_t ev_stage1[kNumWorkers] = { nullptr, nullptr };
};

class stage_step_guard;

struct worker_hook_state {
    int                 worker_id    = 0;
    stage_coordinator * coord        = nullptr;
    stage_step_guard  * active_guard = nullptr;
};

// RAII guard enabling the split callback strictly during a measured step and guaranteeing unlock on exit/error
class stage_step_guard {
public:
    stage_step_guard(worker_hook_state & st, stage_priority prio)
        : state(st), priority(prio) {
        if (state.coord && state.coord->get_mode() != handoff_mode::NONE) {
            state.active_guard = this;
        }
    }

    ~stage_step_guard() {
        release_all();
        state.active_guard = nullptr;
    }

    stage_step_guard(const stage_step_guard &) = delete;
    stage_step_guard & operator=(const stage_step_guard &) = delete;

    void set_final_stage1_backend(ggml_backend_t backend) {
        if (backend != nullptr) {
            final_stage1_backend = backend;
        }
    }

    // Explicitly acquire Stage1 for standalone draft calls on ctx_dft (which has no split hook)
    void acquire_stage1_explicit(ggml_backend_t stage1_backend) {
        auto * coord = state.coord;
        if (!coord || coord->get_mode() == handoff_mode::NONE || holds_stage1) {
            return;
        }
        int64_t wait_us = 0;
        wait_ev_stage1 = coord->acquire_stage(1, state.worker_id, priority, wait_us);
        t_stage1_start = ggml_time_us();
        holds_stage1   = true;
        backend_stage1 = stage1_backend;
        if (wait_ev_stage1 != nullptr && stage1_backend != nullptr) {
            ggml_backend_event_wait(stage1_backend, wait_ev_stage1);
            wait_ev_stage1 = nullptr;
        }
    }

    void on_split(ggml_backend_t backend, enum ggml_backend_sched_split_stage stage) {
        auto * coord = state.coord;
        if (!coord || coord->get_mode() == handoff_mode::NONE) {
            return;
        }

        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        const bool is_stage1 = (dev == coord->get_dev_stage1());
        const bool is_stage0 = (dev == coord->get_dev_stage0());

        if (stage == GGML_BACKEND_SCHED_SPLIT_BEFORE_COPY) {
            if (!is_stage1 && !holds_stage0 && !holds_stage1) {
                int64_t wait_us = 0;
                wait_ev_stage0   = coord->acquire_stage(0, state.worker_id, priority, wait_us);
                t_stage0_start   = ggml_time_us();
                holds_stage0     = true;
            } else if (is_stage1 && !holds_stage1) {
                int64_t wait_us = 0;
                wait_ev_stage1   = coord->acquire_stage(1, state.worker_id, priority, wait_us);
                t_stage1_start   = ggml_time_us();
                holds_stage1     = true;
                backend_stage1   = backend;
                t_boundary_start = ggml_time_us();
            }
        } else if (stage == GGML_BACKEND_SCHED_SPLIT_AFTER_COPY) {
            if (is_stage0) {
                backend_stage0 = backend;
                if (wait_ev_stage0 != nullptr) {
                    ggml_backend_event_wait(backend, wait_ev_stage0);
                    wait_ev_stage0 = nullptr;
                }
            } else if (is_stage1) {
                if (t_boundary_start > 0) {
                    coord->stats.boundary_us.fetch_add(ggml_time_us() - t_boundary_start, std::memory_order_relaxed);
                    coord->stats.boundary_count.fetch_add(1, std::memory_order_relaxed);
                    t_boundary_start = 0;
                }
                if (holds_stage0) {
                    const int64_t hold_us = ggml_time_us() - t_stage0_start;
                    coord->release_stage(0, state.worker_id, backend_stage0, hold_us);
                    holds_stage0 = false;
                }
                if (wait_ev_stage1 != nullptr) {
                    ggml_backend_event_wait(backend, wait_ev_stage1);
                    wait_ev_stage1 = nullptr;
                }
            }
        }
    }

    void release_all() {
        auto * coord = state.coord;
        if (!coord || coord->get_mode() == handoff_mode::NONE) {
            return;
        }
        if (holds_stage0) {
            const int64_t hold_us = ggml_time_us() - t_stage0_start;
            coord->release_stage(0, state.worker_id, backend_stage0, hold_us);
            holds_stage0 = false;
        }
        if (holds_stage1) {
            const int64_t hold_us = ggml_time_us() - t_stage1_start;
            ggml_backend_t sig_be = final_stage1_backend ? final_stage1_backend : backend_stage1;
            coord->release_stage(1, state.worker_id, sig_be, hold_us);
            holds_stage1 = false;
        }
    }

private:
    worker_hook_state &  state;
    stage_priority       priority             = stage_priority::DECODE;
    bool                 holds_stage0         = false;
    bool                 holds_stage1         = false;
    int64_t              t_stage0_start       = 0;
    int64_t              t_stage1_start       = 0;
    int64_t              t_boundary_start     = 0;
    ggml_backend_t       backend_stage0       = nullptr;
    ggml_backend_t       backend_stage1       = nullptr;
    ggml_backend_t       final_stage1_backend = nullptr;
    ggml_backend_event_t wait_ev_stage0       = nullptr;
    ggml_backend_event_t wait_ev_stage1       = nullptr;
};

static void sched_split_cb(
        ggml_backend_sched_t /*sched*/,
        ggml_backend_t backend,
        int /*split_id*/,
        int /*n_splits*/,
        enum ggml_backend_sched_split_stage stage,
        void * user_data) {
    auto * st = static_cast<worker_hook_state *>(user_data);
    if (!st || !st->active_guard) {
        return;
    }
    st->active_guard->on_split(backend, stage);
}

struct worker_context {
    // threadpools must outlive llama_context instances
    common_threadpools     tp_tgt;
    common_threadpools     tp_dft;
    llama_context_ptr      ctx_tgt;
    llama_context_ptr      ctx_dft_owned;
    llama_context *        ctx_dft = nullptr;
    common_speculative_ptr spec;
    worker_hook_state      hook;
    bool                   has_dflash = false;
    bool                   has_mtp    = false;

    ~worker_context() {
        spec.reset();
        if (ctx_dft) {
            llama_detach_threadpool(ctx_dft);
            ctx_dft = nullptr;
        }
        ctx_dft_owned.reset();
        if (ctx_tgt) {
            llama_set_sched_split_callback(ctx_tgt.get(), nullptr, nullptr);
            llama_detach_threadpool(ctx_tgt.get());
            ctx_tgt.reset();
        }
    }
};

struct worker_run_result {
    bool               ok              = false;
    std::string        error;
    llama_tokens       generated;
    int32_t            n_prompt_tokens = 0;
    int32_t            n_gen_tokens    = 0;
    int64_t            t_prefill_us    = 0;
    int64_t            t_decode_us     = 0;
    int32_t            n_drafted       = 0;
    int32_t            n_accepted      = 0;
    int32_t            n_steps         = 0;
};

struct start_barrier {
    explicit start_barrier(int n) : target(n) {}

    void arrive_and_wait() {
        std::unique_lock<std::mutex> lk(mtx);
        arrived++;
        if (arrived >= target) {
            cv.notify_all();
        } else {
            cv.wait(lk, [&]() { return arrived >= target; });
        }
    }

private:
    std::mutex              mtx;
    std::condition_variable cv;
    int                     target  = 0;
    int                     arrived = 0;
};

static worker_run_result run_worker_session(
        worker_context & w,
        const llama_model * model_tgt,
        const common_params & params,
        const llama_tokens & prompt,
        int32_t n_predict,
        start_barrier * prefill_barrier,
        start_barrier * decode_barrier) {
    worker_run_result res;
    res.n_prompt_tokens = (int32_t) prompt.size();

    llama_context * ctx_tgt = w.ctx_tgt.get();
    llama_context * ctx_dft = w.ctx_dft;
    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);

    llama_memory_clear(llama_get_memory(ctx_tgt), true);
    if (ctx_dft) {
        llama_memory_clear(llama_get_memory(ctx_dft), true);
    }

    common_params_sampling smpl_params = params.sampling;
    std::unique_ptr<common_sampler, decltype(&common_sampler_free)> smpl(
            common_sampler_init(model_tgt, smpl_params), common_sampler_free);
    if (!smpl) {
        res.error = "failed to create sampler";
        return res;
    }

    const int32_t n_ubatch    = (int32_t) llama_n_ubatch(ctx_tgt);
    const int32_t n_prompt    = (int32_t) prompt.size();
    const int32_t n_draft_max = w.spec ? common_speculative_n_max(w.spec.get()) : 0;
    const ggml_backend_dev_t dev_stage1 = w.hook.coord ? w.hook.coord->get_dev_stage1() : nullptr;
    ggml_backend_t dft_stage1_be = (ctx_dft && dev_stage1) ? llama_get_backend_for_dev(ctx_dft, dev_stage1) : nullptr;

    common_batch batch(ctx_tgt);

    if (prefill_barrier) {
        prefill_barrier->arrive_and_wait();
    }

    // 1. Chunked prefill
    const int64_t t_prefill_start = ggml_time_us();
    for (int32_t pos = 0; pos < n_prompt; pos += n_ubatch) {
        const int32_t n_chunk   = std::min(n_ubatch, n_prompt - pos);
        const int32_t chunk_end = pos + n_chunk;
        const bool    is_last   = (chunk_end == n_prompt);

        batch.clear();
        for (int32_t i = 0; i < n_chunk; ++i) {
            const bool need_logits = is_last && (i == n_chunk - 1);
            batch.add(prompt[pos + i], pos + i, 0, need_logits);
        }

        stage_step_guard guard(w.hook, stage_priority::PREFILL);
        const int rc = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            res.error = "prefill llama_process failed with code " + std::to_string(rc);
            return res;
        }

        if (w.spec) {
            // DFlash2 uses a 2048 sliding window, so skip earlier prefill chunks
            const bool should_inject = !w.has_dflash || (chunk_end > std::max<int32_t>(0, n_prompt - kDFlashSlidingWindow));
            if (should_inject) {
                if (!common_speculative_process(w.spec.get(), batch)) {
                    res.error = "common_speculative_process failed during prefill";
                    return res;
                }
                guard.set_final_stage1_backend(dft_stage1_be);
            }
        }
    }

    // Sample the first generated token from the prompt tail
    llama_token id_last = LLAMA_TOKEN_NULL;
    {
        stage_step_guard guard(w.hook, stage_priority::DECODE);
        // prompt tail logits were produced in the last prefill chunk
        id_last = common_sampler_sample(smpl.get(), ctx_tgt, -1);
        common_sampler_accept(smpl.get(), id_last, true);
        res.generated.push_back(id_last);
        if (w.spec) {
            common_speculative_begin(w.spec.get(), 0, prompt);
        }
    }

    res.t_prefill_us = ggml_time_us() - t_prefill_start;

    if (decode_barrier) {
        decode_barrier->arrive_and_wait();
    }

    // 2. Autoregressive decode loop (measured)
    const int64_t t_decode_start = ggml_time_us();
    llama_tokens  history        = prompt;
    llama_tokens  draft;
    int32_t       n_past         = n_prompt;
    const uint32_t n_rs_seq      = llama_n_rs_seq(ctx_tgt);

    // Prepare initial draft for step 0 if speculative decoding is active
    if (w.spec && n_draft_max > 0 && n_predict > 1 && !llama_vocab_is_eog(vocab, id_last)) {
        stage_step_guard guard(w.hook, stage_priority::DECODE);
        guard.acquire_stage1_explicit(dft_stage1_be);
        draft.clear();
        auto & dp = common_speculative_get_draft_params(w.spec.get(), 0);
        dp = {};
        dp.drafting = true;
        dp.n_max    = std::min<int32_t>(n_draft_max, n_predict - (int32_t) res.generated.size());
        dp.pos0     = n_past;
        dp.id_last  = id_last;
        dp.prompt   = &history;
        dp.result   = &draft;
        dp.temp     = params.sampling.temp;
        dp.seed     = params.sampling.seed;
        common_speculative_draft(w.spec.get());
        if (ctx_dft) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, n_past, -1);
        }
        guard.set_final_stage1_backend(dft_stage1_be);
    }

    while ((int32_t) res.generated.size() < n_predict) {
        if (llama_vocab_is_eog(vocab, id_last)) {
            break;
        }

        const int32_t rem = n_predict - (int32_t) res.generated.size();
        if (!draft.empty() && (int32_t) draft.size() > rem - 1) {
            draft.resize((size_t) std::max<int32_t>(0, rem - 1));
        }

        const int32_t n_draft_cur = (int32_t) draft.size();
        const bool    need_ckpt   = w.spec && n_draft_cur > 0 && ((uint32_t) n_draft_cur > n_rs_seq);
        std::vector<uint8_t> ckpt_tgt;
        std::vector<uint8_t> ckpt_dft;

        if (need_ckpt) {
            const size_t sz_tgt = llama_state_seq_get_size_ext(ctx_tgt, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            ckpt_tgt.resize(sz_tgt);
            llama_state_seq_get_data_ext(ctx_tgt, ckpt_tgt.data(), ckpt_tgt.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            if (ctx_dft) {
                const size_t sz_dft = llama_state_seq_get_size_ext(ctx_dft, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                ckpt_dft.resize(sz_dft);
                llama_state_seq_get_data_ext(ctx_dft, ckpt_dft.data(), ckpt_dft.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            }
        }

        batch.clear();
        batch.add(id_last, n_past, 0, true);
        for (int32_t i = 0; i < n_draft_cur; ++i) {
            batch.add(draft[i], n_past + 1 + i, 0, true);
        }

        stage_step_guard guard(w.hook, stage_priority::DECODE);

        const int rc = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            res.error = "decode llama_process failed with code " + std::to_string(rc);
            return res;
        }

        if (w.spec) {
            if (!common_speculative_process(w.spec.get(), batch)) {
                res.error = "common_speculative_process failed during decode";
                return res;
            }
            guard.set_final_stage1_backend(dft_stage1_be);
        }

        res.n_steps++;

        if (n_draft_cur == 0) {
            llama_token tok = common_sampler_sample(smpl.get(), ctx_tgt, 0);
            common_sampler_accept(smpl.get(), tok, true);
            history.push_back(id_last);
            n_past += 1;
            id_last = tok;
            res.generated.push_back(tok);
        } else {
            res.n_drafted += n_draft_cur;
            std::vector<int> idxs((size_t) n_draft_cur + 1);
            for (int i = 0; i <= n_draft_cur; ++i) {
                idxs[i] = i;
            }
            const auto accepted = common_sampler_sample_and_accept_n(smpl.get(), ctx_tgt, idxs, draft);
            GGML_ASSERT(!accepted.empty());

            const int32_t n_acc      = (int32_t) accepted.size() - 1;
            const int32_t n_rollback = n_draft_cur - n_acc;
            res.n_accepted += n_acc;

            history.push_back(id_last);
            for (int32_t i = 0; i < n_acc; ++i) {
                history.push_back(accepted[i]);
            }

            if (n_rollback > 0) {
                const llama_pos keep_end = n_past + 1 + n_acc;
                if (need_ckpt) {
                    llama_state_seq_set_data_ext(ctx_tgt, ckpt_tgt.data(), ckpt_tgt.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    if (ctx_dft) {
                        llama_state_seq_set_data_ext(ctx_dft, ckpt_dft.data(), ckpt_dft.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    }
                    // replay the accepted prefix after restoring checkpoint
                    llama_memory_seq_rm(llama_get_memory(ctx_tgt), 0, n_past, -1);
                    if (ctx_dft) {
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, n_past, -1);
                    }
                    common_batch replay(ctx_tgt);
                    replay.add(id_last, n_past, 0, false);
                    for (int32_t i = 0; i < n_acc; ++i) {
                        replay.add(accepted[i], n_past + 1 + i, 0, false);
                    }
                    const int rrc = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, replay.get());
                    if (rrc != 0) {
                        res.error = "checkpoint replay failed";
                        return res;
                    }
                    if (w.spec) {
                        common_speculative_process(w.spec.get(), replay);
                    }
                } else {
                    if (!llama_memory_seq_rm(llama_get_memory(ctx_tgt), 0, keep_end, -1)) {
                        res.error = "llama_memory_seq_rm rollback failed on ctx_tgt";
                        return res;
                    }
                    if (ctx_dft) {
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, keep_end, -1);
                    }
                }
            }

            common_speculative_accept(w.spec.get(), 0, (uint16_t) n_acc);

            n_past += 1 + n_acc;
            for (llama_token t : accepted) {
                if ((int32_t) res.generated.size() < n_predict) {
                    res.generated.push_back(t);
                }
            }
            id_last = accepted.back();
        }

        // Generate next speculative draft while still holding Stage1 on CUDA1
        draft.clear();
        if (w.spec && n_draft_max > 0 && (int32_t) res.generated.size() < n_predict && !llama_vocab_is_eog(vocab, id_last)) {
            auto & dp = common_speculative_get_draft_params(w.spec.get(), 0);
            dp = {};
            dp.drafting = true;
            dp.n_max    = std::min<int32_t>(n_draft_max, n_predict - (int32_t) res.generated.size());
            dp.pos0     = n_past;
            dp.id_last  = id_last;
            dp.prompt   = &history;
            dp.result   = &draft;
            dp.temp     = params.sampling.temp;
            dp.seed     = params.sampling.seed;
            common_speculative_draft(w.spec.get());
            if (ctx_dft) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, n_past, -1);
            }
            guard.set_final_stage1_backend(dft_stage1_be);
        }
    }

    llama_synchronize(ctx_tgt);
    if (ctx_dft) {
        llama_synchronize(ctx_dft);
    }

    res.t_decode_us  = ggml_time_us() - t_decode_start;
    // exclude the first token sampled from the prompt tail before decode_barrier
    res.n_gen_tokens = std::max<int32_t>(0, (int32_t) res.generated.size() - 1);
    res.ok           = true;
    return res;
}

struct mode_summary {
    std::string name;
    int         n_streams         = 1;
    double      prefill_tps_agg   = 0.0;
    double      decode_tps_per    = 0.0;
    double      decode_tps_agg    = 0.0;
    double      decode_wall_ms    = 0.0;
    double      stage0_wait_ms    = 0.0;
    double      stage0_hold_ms    = 0.0;
    double      stage1_wait_ms    = 0.0;
    double      stage1_hold_ms    = 0.0;
    double      boundary_us_avg   = 0.0;
    double      accept_rate       = 0.0;
    int32_t     n_drafted         = 0;
    int32_t     n_accepted        = 0;
    bool        bit_exact         = true;
    bool        verified          = false;
    vram_snapshot vram_after;
};

static bool compare_tokens(const char * label, const llama_tokens & ref, const llama_tokens & got) {
    const size_t n = std::min(ref.size(), got.size());
    for (size_t i = 0; i < n; ++i) {
        if (ref[i] != got[i]) {
            LOG_ERR("[VERIFY] %s MISMATCH at token %zu: ref=%d vs got=%d\n", label, i, (int) ref[i], (int) got[i]);
            return false;
        }
    }
    if (ref.size() != got.size()) {
        LOG_ERR("[VERIFY] %s LENGTH MISMATCH: ref=%zu vs got=%zu\n", label, ref.size(), got.size());
        return false;
    }
    return true;
}

static void print_pp_help(const char * prog) {
    printf("Usage: %s [bench-pp-pingpong options] [standard llama.cpp options]\n\n", prog);
    printf("Phase 1 Antiphase 2-Stream Pipeline Parallelism PoC options:\n");
    printf("  --pp-mode <mode>        Benchmark suite: all (single+sync+event, default),\n");
    printf("                          full (single+naive+sync+event), single, naive, sync, event\n");
    printf("  --pp-prompt-len <N>     Synthesize/pad prompt to exact length N tokens (0 = use -p/-f as-is)\n");
    printf("  --mtp                   Enable draft-mtp (load_mtp=true, default --draft-max 3)\n");
    printf("  --no-mtp                Force no-MTP / no-spec baseline (default unless --mtp or -md is set)\n");
    printf("  --pp-skip-verify        Skip greedy bit-exact token comparison against single-stream baseline\n");
    printf("  --pp-help               Show this help\n\n");
    printf("Defaults tailored for Qwen4-35B-A3B Dual-GPU (overridable by standard CLI flags):\n");
    printf("  -sm layer -ctk q8_0 -ctv q8_0 -b 256 -ub 256 -fa on -n 128 --temp 0\n");
    printf("  -t 2 -tb 4 --poll 0 --poll-batch 0 (per-worker ctx = -c, total = 2 * -c)\n");
}

static std::vector<char *> parse_bench_options(int argc, char ** argv, bench_options & opt, bool & show_help) {
    std::vector<char *> rest;
    rest.push_back(argv[0]);

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--pp-help") {
            show_help = true;
            continue;
        }
        if (arg == "--pp-mode" && i + 1 < argc) {
            opt.mode = argv[++i];
            continue;
        }
        if (arg == "--pp-prompt-len" && i + 1 < argc) {
            opt.prompt_len = std::stoi(argv[++i]);
            continue;
        }
        if (arg == "--mtp") {
            opt.use_mtp = true;
            opt.no_mtp  = false;
            continue;
        }
        if (arg == "--no-mtp") {
            opt.no_mtp  = true;
            opt.use_mtp = false;
            continue;
        }
        if (arg == "--pp-skip-verify") {
            opt.skip_verify = true;
            continue;
        }

        // track user overrides so we only apply defaults when omitted
        if (arg == "-ctk" || arg == "--cache-type-k")            opt.user_set_ctk = true;
        if (arg == "-ctv" || arg == "--cache-type-v")            opt.user_set_ctv = true;
        if (arg == "-ub"  || arg == "--ubatch-size")             opt.user_set_ub  = true;
        if (arg == "-b"   || arg == "--batch-size")              opt.user_set_b   = true;
        if (arg == "-fa"  || arg == "--flash-attn")              opt.user_set_fa  = true;
        if (arg == "-n"   || arg == "--predict" || arg == "--n-predict") opt.user_set_n = true;
        if (arg == "-t"   || arg == "--threads")                 opt.user_set_t   = true;
        if (arg == "-tb"  || arg == "--threads-batch")           opt.user_set_tb  = true;
        if (arg == "--poll")                                     opt.user_set_pl  = true;
        if (arg == "--poll-batch")                               opt.user_set_plb = true;
        if (arg == "--temp")                                     opt.user_set_tmp = true;
        if (arg == "-sm"  || arg == "--split-mode")              opt.user_set_sm  = true;
        if (arg == "--draft-max" || arg == "--draft")            opt.user_set_dmx = true;
        if (arg == "--spec-type")                                opt.user_set_spc = true;

        rest.push_back(argv[i]);
    }
    return rest;
}

} // namespace

int main(int argc, char ** argv) {
    bench_options opt;
    bool show_help = false;
    std::vector<char *> filtered_argv = parse_bench_options(argc, argv, opt, show_help);
    if (show_help) {
        print_pp_help(argv[0]);
        return 0;
    }

    common_params params;
    common_init();

    if (!common_params_parse((int) filtered_argv.size(), filtered_argv.data(), params, LLAMA_EXAMPLE_COMMON)) {
        print_pp_help(argv[0]);
        return 1;
    }

    // Apply Phase 1 defaults unless explicitly overridden by user CLI
    if (!opt.user_set_sm)  params.split_mode      = LLAMA_SPLIT_MODE_LAYER;
    if (!opt.user_set_ctk) params.cache_type_k    = GGML_TYPE_Q8_0;
    if (!opt.user_set_ctv) params.cache_type_v    = GGML_TYPE_Q8_0;
    if (!opt.user_set_ub)  params.n_ubatch        = 256;
    if (!opt.user_set_b)   params.n_batch         = std::max(params.n_ubatch, 256);
    if (!opt.user_set_fa)  params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (!opt.user_set_n)   params.n_predict       = 128;
    if (!opt.user_set_tmp) params.sampling.temp   = 0.0f;
    if (!opt.user_set_t)   params.cpuparams.n_threads       = 2;
    if (!opt.user_set_tb)  params.cpuparams_batch.n_threads = 4;
    if (!opt.user_set_pl)  params.cpuparams.poll            = 0;
    if (!opt.user_set_plb) params.cpuparams_batch.poll      = 0;

    // Each worker context runs a single sequence with n_copies = 1
    params.n_parallel = 1;
    params.kv_unified = false;

    const bool has_draft_model = params.speculative.has_dft();

    if (opt.use_mtp) {
        params.load_mtp = true;
        if (!opt.user_set_spc) {
            params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }
        if (!opt.user_set_dmx) {
            params.speculative.draft.n_max = 3;
        }
    } else if (!has_draft_model && !opt.user_set_spc) {
        // Default primary baseline: pure decode without MTP or DFlash2 (blk.40 skipped via TENSOR_SKIP)
        params.load_mtp = false;
        params.speculative.types.clear();
    } else if (has_draft_model && !opt.user_set_spc) {
        auto inferred = common_speculative_types_from_gguf(params.speculative.draft.mparams.path);
        if (!inferred.empty()) {
            params.speculative.types = inferred;
        } else {
            params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 };
        }
        params.load_mtp = false;
    }

    const bool spec_mtp = std::find(params.speculative.types.begin(), params.speculative.types.end(),
            COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    const bool spec_dflash = std::any_of(params.speculative.types.begin(), params.speculative.types.end(),
            [](common_speculative_type t) {
                return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                       t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                       t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                       t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
            });
    const bool use_spec = std::any_of(params.speculative.types.begin(), params.speculative.types.end(),
            [](common_speculative_type t) { return t != COMMON_SPECULATIVE_TYPE_NONE; });

    const int32_t n_draft_max_cfg = use_spec ? common_speculative_n_max(&params.speculative) : 0;
    const auto output_limits = common_speculative_get_output_limits(params.n_batch, 1, n_draft_max_cfg);
    params.n_outputs_max         = std::max<int32_t>(1, output_limits.total);
    params.n_outputs_max_per_seq = std::max<int32_t>(1, output_limits.per_seq);

    if (params.prompt.empty()) {
        params.prompt = "Write a clean C++17 lock-free ring buffer with atomic head and tail indices, memory ordering comments, and unit tests.";
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    // Discover the first two GPU devices for Stage0 (CUDA0) and Stage1 (CUDA1)
    std::vector<ggml_backend_dev_t> gpu_devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            gpu_devs.push_back(dev);
        }
    }

    if (gpu_devs.size() < 2) {
        LOG_ERR("bench-pp-pingpong requires at least 2 GPU devices, found %zu\n", gpu_devs.size());
        return 1;
    }

    ggml_backend_dev_t dev_stage0 = gpu_devs[0];
    ggml_backend_dev_t dev_stage1 = gpu_devs[1];

    LOG_INF("=== Phase 1 Antiphase 2-Stream Pipeline Parallelism PoC ===\n");
    LOG_INF("Stage0 GPU : %s (%s)\n", ggml_backend_dev_name(dev_stage0), ggml_backend_dev_description(dev_stage0));
    LOG_INF("Stage1 GPU : %s (%s)\n", ggml_backend_dev_name(dev_stage1), ggml_backend_dev_description(dev_stage1));
    LOG_INF("Config     : ctx_per_worker=%d (total=%d), b=%d, ub=%d, ctk=%s, ctv=%s, fa=%d, t=%d/%d, poll=%d/%d\n",
            params.n_ctx, params.n_ctx * kNumWorkers, params.n_batch, params.n_ubatch,
            ggml_type_name(params.cache_type_k), ggml_type_name(params.cache_type_v),
            (int) params.flash_attn_type,
            params.cpuparams.n_threads, params.cpuparams_batch.n_threads,
            params.cpuparams.poll, params.cpuparams_batch.poll);
    LOG_INF("Speculative: %s (load_mtp=%d, draft_max=%d)\n",
            use_spec ? common_speculative_type_name_str(params.speculative.types).c_str() : "OFF (no-mtp baseline)",
            params.load_mtp ? 1 : 0, n_draft_max_cfg);

    print_vram("Before model load", dev_stage0, dev_stage1);

    // Load 1x shared read-only target model
    auto mparams = common_model_params_to_llama(params);
    llama_model_ptr model_tgt(common_model_load(params.model.get_paths(), mparams));
    if (!model_tgt) {
        LOG_ERR("failed to load target model '%s'\n", params.model.path.c_str());
        return 1;
    }

    print_vram("After target model load", dev_stage0, dev_stage1);

    stage_coordinator coord(dev_stage0, dev_stage1);

    // spec_init_0 owns model_dft and worker_0's ctx_dft, so keep it alive until after workers are destroyed
    common_speculative_init_result_ptr spec_init_0;
    std::array<worker_context, kNumWorkers> workers;

    auto cparams = common_context_params_to_llama(params);
    cparams.n_seq_max = 1;

    common_params params_dft = common_base_params_to_speculative(params);
    params_dft.n_parallel                = 1;
    params_dft.kv_unified                = false;
    params_dft.cpuparams.n_threads       = 1;
    params_dft.cpuparams.poll            = 0;
    params_dft.cpuparams_batch.n_threads = 1;
    params_dft.cpuparams_batch.poll      = 0;

    for (int i = 0; i < kNumWorkers; ++i) {
        auto & w = workers[i];
        w.hook.worker_id = i;
        w.hook.coord     = &coord;
        w.has_dflash     = spec_dflash;
        w.has_mtp        = spec_mtp;

        w.ctx_tgt.reset(llama_init_from_model(model_tgt.get(), cparams));
        if (!w.ctx_tgt) {
            LOG_ERR("failed to create ctx_tgt for worker %d\n", i);
            return 1;
        }
        w.tp_tgt.init(w.ctx_tgt.get(), params);

        if (use_spec) {
            if (i == 0) {
                spec_init_0 = common_speculative_init_from_params(params_dft, model_tgt.get(), w.ctx_tgt.get());
                w.ctx_dft   = spec_init_0 ? spec_init_0->context() : nullptr;
            } else if (spec_init_0 && (spec_init_0->model() || spec_mtp)) {
                auto cparams_dft = common_context_params_to_llama(params_dft);
                if (spec_mtp) {
                    cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
                }
                cparams_dft.n_seq_max = 1;
                cparams_dft.n_ctx     = llama_n_ctx(w.ctx_tgt.get());
                cparams_dft.n_rs_seq  = 0;
                cparams_dft.ctx_other = w.ctx_tgt.get();

                llama_model * model_dft = spec_init_0->model() ? spec_init_0->model() : model_tgt.get();
                w.ctx_dft_owned.reset(llama_init_from_model(model_dft, cparams_dft));
                if (!w.ctx_dft_owned) {
                    LOG_ERR("failed to create ctx_dft for worker %d\n", i);
                    return 1;
                }
                w.ctx_dft = w.ctx_dft_owned.get();
            }

            if (w.ctx_dft) {
                w.tp_dft.init(w.ctx_dft, params_dft);
            }

            common_params_speculative sp = params.speculative;
            sp.draft.ctx_tgt = w.ctx_tgt.get();
            sp.draft.ctx_dft = w.ctx_dft;
            w.spec.reset(common_speculative_init(sp, 1));
            if (!w.spec) {
                LOG_ERR("failed to initialize speculative decoder for worker %d\n", i);
                return 1;
            }
        }

        // Install split hook after init; callback remains a no-op outside stage_step_guard
        llama_set_sched_split_callback(w.ctx_tgt.get(), sched_split_cb, &w.hook);

        char lbl[64];
        snprintf(lbl, sizeof(lbl), "After worker_%d ctx init", i);
        print_vram(lbl, dev_stage0, dev_stage1);
    }

    // Build deterministic prompt tokens
    llama_tokens prompt = common_tokenize(workers[0].ctx_tgt.get(), params.prompt, true, true);
    if (prompt.empty()) {
        LOG_ERR("prompt tokenized to 0 tokens\n");
        return 1;
    }
    if (opt.prompt_len > 0) {
        const llama_tokens base = prompt;
        prompt.reserve((size_t) opt.prompt_len);
        while ((int32_t) prompt.size() < opt.prompt_len) {
            for (size_t i = 1; i < base.size() && (int32_t) prompt.size() < opt.prompt_len; ++i) {
                prompt.push_back(base[i]);
            }
            if (base.size() <= 1) {
                prompt.push_back(base[0]);
            }
        }
        prompt.resize((size_t) opt.prompt_len);
    }

    const int32_t n_ctx_w = (int32_t) llama_n_ctx(workers[0].ctx_tgt.get());
    if ((int32_t) prompt.size() + params.n_predict + n_draft_max_cfg + 4 >= n_ctx_w) {
        LOG_ERR("prompt (%zu) + n_predict (%d) exceeds per-worker n_ctx (%d)\n",
                prompt.size(), params.n_predict, n_ctx_w);
        return 1;
    }

    LOG_INF("Prompt len : %zu tokens, n_predict = %d tokens, temp = %.2f\n",
            prompt.size(), params.n_predict, params.sampling.temp);

    // Determine which modes to execute
    struct run_spec {
        std::string  name;
        int          n_streams;
        handoff_mode mode;
    };
    std::vector<run_spec> suite;
    if (opt.mode == "all") {
        suite = {
            { "single", 1, handoff_mode::NONE  },
            { "sync",   2, handoff_mode::SYNC  },
            { "event",  2, handoff_mode::EVENT },
        };
    } else if (opt.mode == "full") {
        suite = {
            { "single", 1, handoff_mode::NONE  },
            { "naive",  2, handoff_mode::NONE  },
            { "sync",   2, handoff_mode::SYNC  },
            { "event",  2, handoff_mode::EVENT },
        };
    } else if (opt.mode == "single") {
        suite = { { "single", 1, handoff_mode::NONE } };
    } else if (opt.mode == "naive") {
        suite = { { "naive", 2, handoff_mode::NONE } };
    } else if (opt.mode == "sync") {
        suite = { { "sync", 2, handoff_mode::SYNC } };
    } else if (opt.mode == "event") {
        suite = { { "event", 2, handoff_mode::EVENT } };
    } else {
        LOG_ERR("unknown --pp-mode '%s'\n", opt.mode.c_str());
        return 1;
    }

    llama_tokens ref_tokens;
    bool has_ref = false;
    std::vector<mode_summary> summaries;

    for (const auto & rs : suite) {
        LOG_INF("\n--- Running mode: %s (%d stream%s) ---\n",
                rs.name.c_str(), rs.n_streams, rs.n_streams > 1 ? "s" : "");

        coord.reset(rs.mode);

        std::array<worker_run_result, kNumWorkers> results;
        int64_t wall_prefill_us = 0;
        int64_t wall_decode_us  = 0;

        if (rs.n_streams == 1) {
            large_stack_thread t0([&]() {
                results[0] = run_worker_session(workers[0], model_tgt.get(), params, prompt, params.n_predict, nullptr, nullptr);
            });
            t0.join();
            wall_prefill_us = results[0].t_prefill_us;
            wall_decode_us  = results[0].t_decode_us;
        } else {
            start_barrier b_prefill(kNumWorkers);
            start_barrier b_decode(kNumWorkers);
            std::atomic<int64_t> t_prefill_min { INT64_MAX };
            std::atomic<int64_t> t_prefill_max { 0 };
            std::atomic<int64_t> t_decode_min  { INT64_MAX };
            std::atomic<int64_t> t_decode_max  { 0 };

            auto update_min = [](std::atomic<int64_t> & dst, int64_t v) {
                int64_t cur = dst.load(std::memory_order_relaxed);
                while (v < cur && !dst.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
            };
            auto update_max = [](std::atomic<int64_t> & dst, int64_t v) {
                int64_t cur = dst.load(std::memory_order_relaxed);
                while (v > cur && !dst.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
            };

            std::array<large_stack_thread, kNumWorkers> threads;
            for (int i = 0; i < kNumWorkers; ++i) {
                threads[i].start([&, i]() {
                    b_prefill.arrive_and_wait();
                    const int64_t tp0 = ggml_time_us();
                    update_min(t_prefill_min, tp0);

                    // measure prefill + decode with an explicit sync barrier between phases
                    results[i] = run_worker_session(workers[i], model_tgt.get(), params, prompt, params.n_predict, nullptr, &b_decode);

                    const int64_t td1 = ggml_time_us();
                    update_max(t_decode_max, td1);
                    update_min(t_decode_min, td1 - results[i].t_decode_us);
                    update_max(t_prefill_max, tp0 + results[i].t_prefill_us);
                });
            }
            for (int i = 0; i < kNumWorkers; ++i) {
                threads[i].join();
            }

            wall_prefill_us = std::max<int64_t>(1, t_prefill_max.load() - t_prefill_min.load());
            wall_decode_us  = std::max<int64_t>(1, t_decode_max.load() - t_decode_min.load());
        }

        for (int i = 0; i < rs.n_streams; ++i) {
            if (!results[i].ok) {
                LOG_ERR("mode '%s' worker %d failed: %s\n", rs.name.c_str(), i, results[i].error.c_str());
                return 1;
            }
        }

        mode_summary ms;
        ms.name          = rs.name;
        ms.n_streams     = rs.n_streams;
        ms.decode_wall_ms = (double) wall_decode_us / 1000.0;
        ms.vram_after    = query_vram(dev_stage0, dev_stage1);

        int64_t tot_prompt = 0;
        int64_t tot_gen    = 0;
        for (int i = 0; i < rs.n_streams; ++i) {
            tot_prompt    += results[i].n_prompt_tokens;
            tot_gen       += results[i].n_gen_tokens;
            ms.n_drafted  += results[i].n_drafted;
            ms.n_accepted += results[i].n_accepted;
        }
        ms.prefill_tps_agg = (double) tot_prompt / ((double) std::max<int64_t>(1, wall_prefill_us) * 1e-6);
        ms.decode_tps_agg  = (double) tot_gen    / ((double) std::max<int64_t>(1, wall_decode_us)  * 1e-6);
        ms.decode_tps_per  = ms.decode_tps_agg / (double) rs.n_streams;
        ms.accept_rate     = (ms.n_drafted > 0) ? (100.0 * (double) ms.n_accepted / (double) ms.n_drafted) : 0.0;

        const int64_t c0 = coord.stats.stage0_count.load();
        const int64_t c1 = coord.stats.stage1_count.load();
        const int64_t cb = coord.stats.boundary_count.load();
        ms.stage0_wait_ms  = (c0 > 0) ? (double) coord.stats.stage0_wait_us.load() / (double) c0 / 1000.0 : 0.0;
        ms.stage0_hold_ms  = (c0 > 0) ? (double) coord.stats.stage0_hold_us.load() / (double) c0 / 1000.0 : 0.0;
        ms.stage1_wait_ms  = (c1 > 0) ? (double) coord.stats.stage1_wait_us.load() / (double) c1 / 1000.0 : 0.0;
        ms.stage1_hold_ms  = (c1 > 0) ? (double) coord.stats.stage1_hold_us.load() / (double) c1 / 1000.0 : 0.0;
        ms.boundary_us_avg = (cb > 0) ? (double) coord.stats.boundary_us.load()    / (double) cb          : 0.0;

        // Bit-exact greedy verification against single-stream baseline
        if (rs.n_streams == 1 && !has_ref) {
            ref_tokens = results[0].generated;
            has_ref    = true;
            ms.verified  = true;
            ms.bit_exact = true;
        } else if (has_ref && !opt.skip_verify && params.sampling.temp <= 0.0f) {
            ms.verified = true;
            for (int i = 0; i < rs.n_streams; ++i) {
                char tag[64];
                snprintf(tag, sizeof(tag), "%s/worker_%d", rs.name.c_str(), i);
                if (!compare_tokens(tag, ref_tokens, results[i].generated)) {
                    ms.bit_exact = false;
                }
            }
        }

        LOG_INF("[%s] prefill_agg=%.1f tok/s | decode_per=%.2f tok/s | decode_agg=%.2f tok/s | wall=%.1f ms\n",
                ms.name.c_str(), ms.prefill_tps_agg, ms.decode_tps_per, ms.decode_tps_agg, ms.decode_wall_ms);
        if (rs.mode != handoff_mode::NONE) {
            LOG_INF("[%s] Stage0 avg hold=%.3f ms wait=%.3f ms | Stage1 avg hold=%.3f ms wait=%.3f ms | boundary_copy=%.1f us\n",
                    ms.name.c_str(), ms.stage0_hold_ms, ms.stage0_wait_ms, ms.stage1_hold_ms, ms.stage1_wait_ms, ms.boundary_us_avg);
        }
        if (ms.n_drafted > 0) {
            LOG_INF("[%s] Speculative: accepted %d / %d (%.1f%%)\n",
                    ms.name.c_str(), ms.n_accepted, ms.n_drafted, ms.accept_rate);
        }
        LOG_INF("[%s] VRAM free: %s=%zu MiB, %s=%zu MiB | Verify: %s\n",
                ms.name.c_str(),
                ggml_backend_dev_name(dev_stage0), ms.vram_after.free_mib[0],
                ggml_backend_dev_name(dev_stage1), ms.vram_after.free_mib[1],
                !ms.verified ? "SKIP" : (ms.bit_exact ? "PASS (bit-exact)" : "FAIL"));

        summaries.push_back(ms);
    }

    // Final comparison table
    double base_tps = 0.0;
    for (const auto & s : summaries) {
        if (s.n_streams == 1) {
            base_tps = s.decode_tps_agg;
            break;
        }
    }

    LOG_INF("\n================ Phase 1 Ping-Pong Summary ================\n");
    LOG_INF("%-8s | %3s | %10s | %10s | %7s | %10s | %10s | %8s\n",
            "Mode", "Str", "Per tok/s", "Agg tok/s", "Speedup", "GPU0 Free", "GPU1 Free", "Verify");
    LOG_INF("---------+-----+------------+------------+---------+------------+------------+---------\n");
    bool any_verify_fail = false;
    for (const auto & s : summaries) {
        const double speedup = (base_tps > 0.0) ? (s.decode_tps_agg / base_tps) : 0.0;
        const char * vstr    = !s.verified ? "SKIP" : (s.bit_exact ? "PASS" : "FAIL");
        if (s.verified && !s.bit_exact) {
            any_verify_fail = true;
        }
        LOG_INF("%-8s | %3d | %10.2f | %10.2f | %6.2fx | %6zu MiB | %6zu MiB | %8s\n",
                s.name.c_str(), s.n_streams, s.decode_tps_per, s.decode_tps_agg,
                speedup, s.vram_after.free_mib[0], s.vram_after.free_mib[1], vstr);
    }

    if (any_verify_fail) {
        LOG_ERR("Bit-exact verification FAILED!\n");
        return 2;
    }

    return 0;
}
