#include "server-pp-coordinator.h"

#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>

#ifdef _WIN32
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    include <process.h>
#endif

//
// server_pp_thread
//

server_pp_thread::~server_pp_thread() {
    join();
}

void server_pp_thread::start(std::function<void()> fn) {
    auto * heap_fn = new std::function<void()>(std::move(fn));
#ifdef _WIN32
    uintptr_t h = _beginthreadex(nullptr, (unsigned) SERVER_PP_WORKER_STACK_BYTES, &trampoline, heap_fn, 0, nullptr);
    if (h == 0) {
        delete heap_fn;
        throw std::runtime_error("_beginthreadex failed for server_pp_thread");
    }
    handle  = reinterpret_cast<HANDLE>(h);
    started = true;
#else
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, SERVER_PP_WORKER_STACK_BYTES);
    int rc = pthread_create(&handle, &attr, &trampoline, heap_fn);
    pthread_attr_destroy(&attr);
    if (rc != 0) {
        delete heap_fn;
        throw std::runtime_error("pthread_create failed for server_pp_thread");
    }
    started = true;
#endif
}

void server_pp_thread::join() {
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

#ifdef _WIN32
unsigned __stdcall server_pp_thread::trampoline(void * arg) {
    std::unique_ptr<std::function<void()>> fn(static_cast<std::function<void()> *>(arg));
    (*fn)();
    return 0;
}
#else
void * server_pp_thread::trampoline(void * arg) {
    std::unique_ptr<std::function<void()>> fn(static_cast<std::function<void()> *>(arg));
    (*fn)();
    return nullptr;
}
#endif

//
// server_pp_coordinator
//

server_pp_coordinator::server_pp_coordinator(
        ggml_backend_dev_t dev0,
        ggml_backend_dev_t dev1,
        server_pp_handoff_mode m)
    : dev_stage0(dev0), dev_stage1(dev1), mode(m) {
    const char * env_prof = getenv("LLAMA_PP_PROFILE");
    prof_enabled = env_prof != nullptr && atoi(env_prof) != 0;
    for (int i = 0; i < SERVER_PP_NUM_WORKERS; ++i) {
        if (dev_stage0) {
            ev_stage0[i] = ggml_backend_event_new(dev_stage0);
        }
        if (dev_stage1) {
            ev_stage1[i] = ggml_backend_event_new(dev_stage1);
        }
    }
}

server_pp_coordinator::~server_pp_coordinator() {
    const int64_t steps = prof_steps.load(std::memory_order_relaxed);
    if (prof_enabled && steps > 0) {
        log_profile_summary(steps);
    }
    for (int i = 0; i < SERVER_PP_NUM_WORKERS; ++i) {
        if (ev_stage0[i]) {
            ggml_backend_event_free(ev_stage0[i]);
        }
        if (ev_stage1[i]) {
            ggml_backend_event_free(ev_stage1[i]);
        }
    }
}

ggml_backend_event_t server_pp_coordinator::acquire_stage(int stage_idx, int worker_id, server_pp_priority prio) {
    if (mode == server_pp_handoff_mode::NONE) {
        return nullptr;
    }

    auto & st = stages[stage_idx];
    const int64_t t0 = ggml_time_us();

    std::unique_lock<std::mutex> lk(st.mtx);
    if (prio == server_pp_priority::DECODE) {
        st.waiters_decode++;
    } else {
        st.waiters_prefill++;
    }

    bool counted_preempt = false;
    auto can_enter = [&]() -> bool {
        if (st.owner != -1) {
            return false;
        }
        if (prio == server_pp_priority::PREFILL && st.waiters_decode > 0) {
            if (!counted_preempt) {
                prefill_preempt_count.fetch_add(1, std::memory_order_relaxed);
                counted_preempt = true;
            }
            return false;
        }
        const int total_same = (prio == server_pp_priority::DECODE) ? st.waiters_decode : st.waiters_prefill;
        if (total_same > 1 && st.last_owner == worker_id) {
            return false;
        }
        return true;
    };

    st.cv.wait(lk, can_enter);

    if (prio == server_pp_priority::DECODE) {
        st.waiters_decode--;
    } else {
        st.waiters_prefill--;
    }

    st.owner = worker_id;
    ggml_backend_event_t wait_ev = (mode == server_pp_handoff_mode::EVENT && st.last_owner != -1 && st.last_owner != worker_id)
        ? st.last_event
        : nullptr;

    const int64_t wait_us = ggml_time_us() - t0;
    if (stage_idx == 0) {
        stage0_wait_us.fetch_add(wait_us, std::memory_order_relaxed);
        stage0_count.fetch_add(1, std::memory_order_relaxed);
    } else {
        stage1_wait_us.fetch_add(wait_us, std::memory_order_relaxed);
        stage1_count.fetch_add(1, std::memory_order_relaxed);
    }

    return wait_ev;
}

void server_pp_coordinator::release_stage(int stage_idx, int worker_id, ggml_backend_t backend_to_signal, int64_t hold_us) {
    if (mode == server_pp_handoff_mode::NONE) {
        return;
    }

    ggml_backend_event_t ev_recorded = nullptr;
    if (backend_to_signal != nullptr) {
        if (mode == server_pp_handoff_mode::SYNC) {
            ggml_backend_synchronize(backend_to_signal);
        } else if (mode == server_pp_handoff_mode::EVENT) {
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
        stage0_hold_us.fetch_add(hold_us, std::memory_order_relaxed);
    } else {
        stage1_hold_us.fetch_add(hold_us, std::memory_order_relaxed);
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

void server_pp_coordinator::record_boundary_us(int64_t us) {
    boundary_us.fetch_add(us, std::memory_order_relaxed);
    boundary_count.fetch_add(1, std::memory_order_relaxed);
}

void server_pp_coordinator::record_step_profile(
        int worker_id,
        int64_t inject_us,
        int64_t seq_rm_us,
        int64_t draft_us,
        int64_t host_gap_us,
        int64_t n_draft,
        int64_t n_acc,
        int64_t n_reused,
        int64_t n_reallocs) {
    if (!prof_enabled || worker_id < 0 || worker_id >= SERVER_PP_NUM_WORKERS) {
        return;
    }
    prof_inject_us.fetch_add(inject_us, std::memory_order_relaxed);
    prof_seq_rm_us.fetch_add(seq_rm_us, std::memory_order_relaxed);
    prof_draft_us.fetch_add(draft_us, std::memory_order_relaxed);
    prof_host_gap_us.fetch_add(host_gap_us, std::memory_order_relaxed);
    if (n_draft > 0) {
        prof_draft_toks[worker_id].fetch_add(n_draft, std::memory_order_relaxed);
        prof_draft_acc[worker_id].fetch_add(n_acc, std::memory_order_relaxed);
    }
    prof_reused[worker_id].store(n_reused, std::memory_order_relaxed);
    prof_reallocs[worker_id].store(n_reallocs, std::memory_order_relaxed);

    const int64_t steps = prof_steps.fetch_add(1, std::memory_order_relaxed) + 1;
    if (steps % 200 == 0) {
        log_profile_summary(steps);
    }
}

void server_pp_coordinator::log_profile_summary(int64_t steps) const {
    if (steps <= 0) {
        return;
    }
    const int64_t s0_cnt = std::max<int64_t>(1, stage0_count.load(std::memory_order_relaxed));
    const int64_t s1_cnt = std::max<int64_t>(1, stage1_count.load(std::memory_order_relaxed));
    const int64_t bc_cnt = std::max<int64_t>(1, boundary_count.load(std::memory_order_relaxed));
    const double t_s0    = (double) stage0_hold_us.load(std::memory_order_relaxed) / (1000.0 * s0_cnt);
    const double t_s1    = (double) stage1_hold_us.load(std::memory_order_relaxed) / (1000.0 * s1_cnt);
    const double t_hoff  = (double) boundary_us.load(std::memory_order_relaxed)    / (1000.0 * bc_cnt);
    const double t_inj   = (double) prof_inject_us.load(std::memory_order_relaxed) / (1000.0 * steps);
    const double t_srm   = (double) prof_seq_rm_us.load(std::memory_order_relaxed) / (1000.0 * steps);
    const double t_dft   = (double) prof_draft_us.load(std::memory_order_relaxed)  / (1000.0 * steps);
    const double t_gap   = (double) prof_host_gap_us.load(std::memory_order_relaxed) / (1000.0 * steps);

    const int64_t dt0 = prof_draft_toks[0].load(std::memory_order_relaxed);
    const int64_t da0 = prof_draft_acc[0].load(std::memory_order_relaxed);
    const int64_t dt1 = prof_draft_toks[1].load(std::memory_order_relaxed);
    const int64_t da1 = prof_draft_acc[1].load(std::memory_order_relaxed);
    const double acc0 = dt0 > 0 ? 100.0 * (double) da0 / (double) dt0 : 0.0;
    const double acc1 = dt1 > 0 ? 100.0 * (double) da1 / (double) dt1 : 0.0;

    fprintf(stderr,
            "[PP_PROFILE steps=%lld] t_stage0=%.3fms t_stage1=%.3fms t_handoff=%.3fms "
            "t_inject=%.3fms t_seq_rm=%.3fms t_draft=%.3fms t_host_gap=%.3fms "
            "accept_s0=%.1f%% accept_s1=%.1f%% reused=(%lld,%lld) reallocs=(%lld,%lld)\n",
            (long long) steps, t_s0, t_s1, t_hoff, t_inj, t_srm, t_dft, t_gap,
            acc0, acc1,
            (long long) prof_reused[0].load(std::memory_order_relaxed),
            (long long) prof_reused[1].load(std::memory_order_relaxed),
            (long long) prof_reallocs[0].load(std::memory_order_relaxed),
            (long long) prof_reallocs[1].load(std::memory_order_relaxed));
    fflush(stderr);
}

server_pp_telemetry server_pp_coordinator::get_telemetry() const {
    server_pp_telemetry t;
    t.stage0_hold_ms_total  = (double) stage0_hold_us.load(std::memory_order_relaxed) / 1000.0;
    t.stage0_wait_ms_total  = (double) stage0_wait_us.load(std::memory_order_relaxed) / 1000.0;
    t.stage1_hold_ms_total  = (double) stage1_hold_us.load(std::memory_order_relaxed) / 1000.0;
    t.stage1_wait_ms_total  = (double) stage1_wait_us.load(std::memory_order_relaxed) / 1000.0;
    t.stage0_steps          = stage0_count.load(std::memory_order_relaxed);
    t.stage1_steps          = stage1_count.load(std::memory_order_relaxed);
    const int64_t bc        = boundary_count.load(std::memory_order_relaxed);
    t.boundary_copy_us_avg  = (bc > 0) ? (double) boundary_us.load(std::memory_order_relaxed) / (double) bc : 0.0;
    t.prefill_preempt_count = prefill_preempt_count.load(std::memory_order_relaxed);
    return t;
}

//
// server_pp_step_guard
//

server_pp_step_guard::server_pp_step_guard(server_pp_hook_state & st, server_pp_priority prio)
    : state(st), priority(prio) {
    if (state.coord && state.coord->get_mode() != server_pp_handoff_mode::NONE) {
        state.active_guard = this;
    }
}

server_pp_step_guard::~server_pp_step_guard() {
    release_all();
    if (state.active_guard == this) {
        state.active_guard = nullptr;
    }
}

void server_pp_step_guard::set_final_stage0_backend(ggml_backend_t backend) {
    if (backend != nullptr) {
        final_stage0_backend = backend;
    }
}

void server_pp_step_guard::set_final_stage1_backend(ggml_backend_t backend) {
    if (backend != nullptr) {
        final_stage1_backend = backend;
    }
}

void server_pp_step_guard::acquire_stage0_explicit(ggml_backend_t stage0_backend) {
    auto * coord = state.coord;
    if (!coord || coord->get_mode() == server_pp_handoff_mode::NONE || holds_stage0 || holds_stage1) {
        return;
    }
    wait_ev_stage0 = coord->acquire_stage(0, state.worker_id, priority);
    t_stage0_start = ggml_time_us();
    holds_stage0   = true;
    backend_stage0 = stage0_backend;
    if (wait_ev_stage0 != nullptr && stage0_backend != nullptr) {
        ggml_backend_event_wait(stage0_backend, wait_ev_stage0);
        wait_ev_stage0 = nullptr;
    }
}

void server_pp_step_guard::acquire_stage1_explicit(ggml_backend_t stage1_backend) {
    auto * coord = state.coord;
    if (!coord || coord->get_mode() == server_pp_handoff_mode::NONE || holds_stage1) {
        return;
    }
    wait_ev_stage1 = coord->acquire_stage(1, state.worker_id, priority);
    t_stage1_start = ggml_time_us();
    holds_stage1   = true;
    backend_stage1 = stage1_backend;
    if (wait_ev_stage1 != nullptr && stage1_backend != nullptr) {
        ggml_backend_event_wait(stage1_backend, wait_ev_stage1);
        wait_ev_stage1 = nullptr;
    }
}

void server_pp_step_guard::on_split(ggml_backend_t backend, enum ggml_backend_sched_split_stage stage) {
    auto * coord = state.coord;
    if (!coord || coord->get_mode() == server_pp_handoff_mode::NONE) {
        return;
    }

    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    const bool is_stage1 = (dev == coord->get_dev_stage1());
    const bool is_stage0 = (dev == coord->get_dev_stage0());

    if (stage == GGML_BACKEND_SCHED_SPLIT_BEFORE_COPY) {
        if (!is_stage1 && !holds_stage0 && !holds_stage1) {
            wait_ev_stage0   = coord->acquire_stage(0, state.worker_id, priority);
            t_stage0_start   = ggml_time_us();
            holds_stage0     = true;
        } else if (is_stage1 && !holds_stage1) {
            wait_ev_stage1   = coord->acquire_stage(1, state.worker_id, priority);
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
                coord->record_boundary_us(ggml_time_us() - t_boundary_start);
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

void server_pp_step_guard::release_all() {
    auto * coord = state.coord;
    if (!coord || coord->get_mode() == server_pp_handoff_mode::NONE) {
        return;
    }
    if (holds_stage0) {
        const int64_t hold_us = ggml_time_us() - t_stage0_start;
        ggml_backend_t sig_be = final_stage0_backend ? final_stage0_backend : backend_stage0;
        coord->release_stage(0, state.worker_id, sig_be, hold_us);
        holds_stage0 = false;
    }
    if (holds_stage1) {
        const int64_t hold_us = ggml_time_us() - t_stage1_start;
        ggml_backend_t sig_be = final_stage1_backend ? final_stage1_backend : backend_stage1;
        coord->release_stage(1, state.worker_id, sig_be, hold_us);
        holds_stage1 = false;
    }
}

void server_pp_sched_split_cb(
        ggml_backend_sched_t /*sched*/,
        ggml_backend_t backend,
        int /*split_id*/,
        int /*n_splits*/,
        enum ggml_backend_sched_split_stage stage,
        void * user_data) {
    auto * st = static_cast<server_pp_hook_state *>(user_data);
    if (!st || !st->active_guard) {
        return;
    }
    st->active_guard->on_split(backend, stage);
}
