#include "server-task.h"
#include "server-queue.h"

#include "log.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <thread>

#define QUE_INF(fmt, ...) LOG_INF("que  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define QUE_WRN(fmt, ...) LOG_WRN("que  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define QUE_ERR(fmt, ...) LOG_ERR("que  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define QUE_DBG(fmt, ...) LOG_DBG("que  %12.*s: " fmt, 12, __func__, __VA_ARGS__)

#define RES_INF(fmt, ...) LOG_INF("res  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define RES_WRN(fmt, ...) LOG_WRN("res  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define RES_ERR(fmt, ...) LOG_ERR("res  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define RES_DBG(fmt, ...) LOG_DBG("res  %12.*s: " fmt, 12, __func__, __VA_ARGS__)

//
// server_queue
//

static bool task_resets_idle_timer(server_task_type type) {
    return type != SERVER_TASK_TYPE_METRICS;
}

int server_queue::post(server_task && task, bool front) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    GGML_ASSERT(task.id != -1);
    // if this is cancel task make sure to clean up pending tasks
    if (task.type == SERVER_TASK_TYPE_CANCEL) {
        cleanup_pending_task(task.id_target);
    }
    const int  task_id     = task.id;
    const bool reset_timer = task_resets_idle_timer(task.type);
    if (task.t_enqueued_ms == 0) {
        task.t_enqueued_ms = ggml_time_ms();
    }
    QUE_DBG("new task, id = %d, front = %d\n", task_id, front);
    if (front) {
        queue_tasks.push_front(std::move(task));
    } else {
        queue_tasks.push_back(std::move(task));
    }
    if (reset_timer) {
        time_last_task = ggml_time_ms();
    }
    condition_tasks.notify_one();
    return task_id;
}

int server_queue::post(std::vector<server_task> && tasks, bool front) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    bool reset_timer = false;
    for (auto & task : tasks) {
        if (task.id == -1) {
            task.id = id++;
        }
        // if this is cancel task make sure to clean up pending tasks
        if (task.type == SERVER_TASK_TYPE_CANCEL) {
            cleanup_pending_task(task.id_target);
        }
        reset_timer |= task_resets_idle_timer(task.type);
        if (task.t_enqueued_ms == 0) {
            task.t_enqueued_ms = ggml_time_ms();
        }
        QUE_DBG("new task, id = %d/%d, front = %d\n", task.id, (int) tasks.size(), front);
        if (front) {
            queue_tasks.push_front(std::move(task));
        } else {
            queue_tasks.push_back(std::move(task));
        }
    }
    if (reset_timer) {
        time_last_task = ggml_time_ms();
    }
    condition_tasks.notify_one();
    return 0;
}

void server_queue::defer(server_task && task) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    QUE_DBG("defer task, id = %d\n", task.id);
    queue_tasks_deferred.push_back(std::move(task));
    time_last_task = ggml_time_ms();
    condition_tasks.notify_one();
}

int server_queue::get_new_id() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    int new_id = id++;
    return new_id;
}

void server_queue::pop_deferred_task(int id_slot) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    if (!queue_tasks_deferred.empty()) {
        if (!moe_lanes_seen) {
            // legacy behavior until any MoE-participant task has been seen
            bool found = false;
            for (auto it = queue_tasks_deferred.begin(); it != queue_tasks_deferred.end(); ++it) {
                if (it->id_slot == id_slot) {
                    QUE_DBG("pop deferred task (use slot %d), id_task = %d\n", id_slot, it->id);
                    queue_tasks.emplace_front(std::move(*it));
                    queue_tasks_deferred.erase(it);
                    found = true;
                    break;
                }
            }
            if (!found) {
                QUE_DBG("pop deferred task, id_task = %d\n", queue_tasks_deferred.front().id);
                queue_tasks.emplace_front(std::move(queue_tasks_deferred.front()));
                queue_tasks_deferred.pop_front();
            }
        } else {
            // True aging admission (QA MAJOR-1 fix): an aged minority-k waiter is force-admitted
            // at the next SAFE boundary. Legacy mode: a release boundary at which the lane is
            // idle, i.e. no runner of any k exists anymore - never mid-decode. Interleave mode:
            // the aged waiter becomes its OWN concurrent lane while foreign-k runners continue
            // (cross-k interleaving, t_20141d7c); mixed-k ubatches stay structurally impossible
            // because the context segments each physical batch by k before decoding.
            auto aged = moe_worst_aged_waiter_locked();
            bool promoted = false;
            if (aged != queue_tasks_deferred.end() && (moe_running_by_k.empty() || moe_interleave_enabled())) {
                const int64_t waited_ms = ggml_time_ms() - aged->t_enqueued_ms;
                QUE_INF("moe aging force-admit, id_task = %d, moe_k = %d, waited = %lld ms\n",
                        aged->id, aged->moe_k_effective, (long long) waited_ms);
                moe_promoted_waited_ms = std::max(moe_promoted_waited_ms, waited_ms);
                moe_n_age_promotions++;
                queue_tasks.emplace_front(std::move(*aged));
                queue_tasks_deferred.erase(aged);
                promoted = true;
            }
            // 1. task pinned to the released slot, if it passes the k-lane gate
            if (!promoted) {
                bool found = false;
                for (auto it = queue_tasks_deferred.begin(); it != queue_tasks_deferred.end(); ++it) {
                    if (it->id_slot == id_slot && moe_task_promotable_locked(*it)) {
                        const int64_t waited_ms = ggml_time_ms() - it->t_enqueued_ms;
                        QUE_INF("pop deferred task (use slot %d), id_task = %d, moe_k = %d, waited = %lld ms\n",
                                id_slot, it->id, it->moe_k_effective, (long long) waited_ms);
                        moe_promoted_waited_ms = std::max(moe_promoted_waited_ms, waited_ms);
                        queue_tasks.emplace_front(std::move(*it));
                        queue_tasks_deferred.erase(it);
                        found = true;
                        break;
                    }
                }
                // 2. otherwise the oldest-enqueued promotable task (FIFO; waiting feeds aging)
                if (!found) {
                    auto best = queue_tasks_deferred.end();
                    for (auto it = queue_tasks_deferred.begin(); it != queue_tasks_deferred.end(); ++it) {
                        if (!moe_task_promotable_locked(*it)) {
                            continue;
                        }
                        if (best == queue_tasks_deferred.end() || it->t_enqueued_ms < best->t_enqueued_ms) {
                            best = it;
                        }
                    }
                    if (best != queue_tasks_deferred.end()) {
                        const int64_t waited_ms = ggml_time_ms() - best->t_enqueued_ms;
                        QUE_INF("pop deferred task, id_task = %d, moe_k = %d, waited = %lld ms\n", best->id, best->moe_k_effective, (long long) waited_ms);
                        moe_promoted_waited_ms = std::max(moe_promoted_waited_ms, waited_ms);
                        queue_tasks.emplace_front(std::move(*best));
                        queue_tasks_deferred.erase(best);
                    }
                }
            }
        }
    }
    time_last_task = ggml_time_ms();
    condition_tasks.notify_one();
}

void server_queue::moe_note_launch(int32_t k) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    if (k <= 0) {
        return;
    }
    moe_lanes_seen = true;
    const int64_t now = ggml_time_ms();
    const bool lane_new = moe_running_by_k.find(k) == moe_running_by_k.end();
    if (moe_running_by_k.empty()) {
        const int32_t old_k = moe_active_k;
        int64_t max_waited_ms = 0;
        for (const auto & t : queue_tasks_deferred) {
            max_waited_ms = std::max(max_waited_ms, now - t.t_enqueued_ms);
        }
        // M-4a: the served waiter already left queue_tasks_deferred when pop_deferred_task
        // moved it; fold in the waited-ms it carried so the switch line reports the task
        // actually being served instead of ~0 ms.
        max_waited_ms = std::max(max_waited_ms, moe_promoted_waited_ms);
        moe_active_k      = k;
        moe_lane_since_ms = now;
        moe_n_switches++;
        QUE_INF("moe lane switch %d -> %d (deferred max wait = %lld ms)\n", old_k, k, (long long) max_waited_ms);
    } else if (lane_new && moe_interleave_enabled()) {
        // cross-k interleaving: a new concurrent lane opens while foreign-k lanes keep running
        moe_active_k      = k;
        moe_lane_since_ms = now;
        moe_n_switches++;
        QUE_INF("moe lane activate k = %d (concurrent lanes = %zu, deferred max wait = %lld ms)\n",
                k, moe_running_by_k.size() + 1, (long long) std::max<int64_t>(0, moe_promoted_waited_ms));
    } else if (!lane_new && k != moe_active_k && !moe_interleave_enabled()) {
        // defensive: the admission gate should prevent this; log loudly if it ever happens
        QUE_WRN("moe lane anomaly: launching k = %d while lane k = %d is busy\n", k, moe_active_k);
    }
    if (lane_new) {
        moe_lane_since_by_k[k] = now;
    }
    moe_running_by_k[k]++;
    // the carried value pertains to launches up to now; a later lane switch must not report
    // waits of tasks that have already been served in the meantime
    moe_promoted_waited_ms = -1;
}

void server_queue::moe_note_release(int32_t k) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    if (k <= 0) {
        return;
    }
    auto it = moe_running_by_k.find(k);
    if (it == moe_running_by_k.end()) {
        return;
    }
    if (--(it->second) <= 0) {
        const int64_t since = moe_lane_since_by_k.count(k) != 0 ? moe_lane_since_by_k[k] : moe_lane_since_ms;
        moe_lane_since_by_k.erase(k);
        moe_running_by_k.erase(it);
        if (moe_running_by_k.empty()) {
            const int32_t drained_k = moe_active_k;
            moe_active_k = 0;
            moe_lane_since_by_k.clear();
            QUE_INF("moe lane drained, k = %d, held = %lld ms\n", drained_k, (long long) (ggml_time_ms() - moe_lane_since_ms));
        } else {
            QUE_INF("moe lane deactivate k = %d, held = %lld ms, remaining lanes = %zu\n",
                    k, (long long) (ggml_time_ms() - since), moe_running_by_k.size());
        }
    }
}

int32_t server_queue::moe_active_k_snapshot() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    return moe_active_k;
}

bool server_queue::moe_interleave_enabled() const {
    static const bool from_env = [] {
        const char * s = getenv("LLAMA_MOE_INTERLEAVE");
        // default ON; LLAMA_MOE_INTERLEAVE=0 restores the legacy full-drain serialization
        return s == nullptr || atoi(s) != 0;
    }();
    return from_env;
}

void server_queue::moe_promote_aged_locked() {
    // cross-k interleaving admission driver: runs on every dispatch pass (main loop or yield
    // worker), so an aged foreign-k waiter is promoted within age-threshold + scheduling
    // granularity even while its k's lane holder never releases - no drain required.
    auto aged = moe_worst_aged_waiter_locked();
    if (aged == queue_tasks_deferred.end()) {
        return;
    }
    const int64_t waited_ms = ggml_time_ms() - aged->t_enqueued_ms;
    QUE_INF("moe interleave force-admit, id_task = %d, moe_k = %d, waited = %lld ms (lanes running = %zu)\n",
            aged->id, aged->moe_k_effective, (long long) waited_ms, moe_running_by_k.size());
    moe_promoted_waited_ms = std::max(moe_promoted_waited_ms, waited_ms);
    moe_n_age_promotions++;
    queue_tasks.emplace_front(std::move(*aged));
    queue_tasks_deferred.erase(aged);
    condition_tasks.notify_all();
}

void server_queue::set_moe_age_switch_ms(int64_t v) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    moe_age_switch_ms = v;
}

int64_t server_queue::moe_next_age_trigger_locked() const {
    // callers must hold mutex_tasks. Interleave mode only: the earliest (enqueue + threshold)
    // among deferred participants whose k is not running. Feeds the main-loop wakeup so an aged
    // waiter's promotion scan runs even when no new task arrives and the lane holder never
    // releases - bounded wait must not depend on external traffic.
    if (!moe_interleave_enabled() || queue_tasks_deferred.empty()) {
        return -1;
    }
    const int64_t thr = moe_age_threshold();
    int64_t best = -1;
    for (const auto & t : queue_tasks_deferred) {
        if (t.moe_k_effective <= 0) {
            continue; // non-participants neither age nor wake
        }
        if (moe_running_by_k.count(t.moe_k_effective) != 0) {
            continue; // its k is running: normal queueing, not aging
        }
        const int64_t trig = t.t_enqueued_ms + thr;
        if (best < 0 || trig < best) {
            best = trig;
        }
    }
    return best;
}

int64_t server_queue::moe_age_threshold() const {
    if (moe_age_switch_ms >= 0) {
        return moe_age_switch_ms;
    }
    static const int64_t from_env = [] {
        const char * s = getenv("LLAMA_MOE_AGE_SWITCH_MS");
        // 45 s default: interleave-mode wait bound = threshold + scheduling granularity,
        // kept under the 60 s acceptance target even with 1 s idle-loop wake slack
        const int64_t v = s ? atoll(s) : 45000;
        return v > 0 ? v : 45000;
    }();
    return from_env;
}

bool server_queue::moe_task_promotable_locked(const server_task & task) const {
    const int32_t k = task.moe_k_effective;
    if (k <= 0) {
        return true; // non-participant tasks neither block nor are blocked
    }
    if (moe_running_by_k.empty()) {
        return true; // idle: any participant may start a new lane
    }
    if (moe_running_by_k.count(k) != 0) {
        return true; // its k is already running: joins the existing lane
    }
    // cross-k interleaving: an aged foreign-k waiter is promotable into its OWN concurrent
    // lane; without this the periodic promote-scan would bounce off the gate back to deferred
    if (moe_interleave_enabled() && ggml_time_ms() - task.t_enqueued_ms >= moe_age_threshold()) {
        return true;
    }
    return false;
}

std::deque<server_task>::iterator server_queue::moe_worst_aged_waiter_locked() {
    const int64_t now = ggml_time_ms();
    const int64_t thr = moe_age_threshold();
    std::deque<server_task>::iterator worst = queue_tasks_deferred.end();
    for (auto it = queue_tasks_deferred.begin(); it != queue_tasks_deferred.end(); ++it) {
        if (it->moe_k_effective <= 0) {
            continue; // non-participants neither age nor block
        }
        if (moe_running_by_k.count(it->moe_k_effective) != 0) {
            continue; // its k is running: waiting normally, not starving
        }
        if (now - it->t_enqueued_ms < thr) {
            continue; // not aged yet
        }
        // worst waiter = longest wait (earliest enqueue); deque order breaks exact ties
        if (worst == queue_tasks_deferred.end() || it->t_enqueued_ms < worst->t_enqueued_ms) {
            worst = it;
        }
    }
    return worst;
}

json server_queue::moe_stats_json() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    json running = json::object();
    for (const auto & kv : moe_running_by_k) {
        running[std::to_string(kv.first)] = kv.second;
    }
    json depth = json::object();
    int64_t max_waited_ms = 0;
    const int64_t now = ggml_time_ms();
    auto count_depth = [&](const server_task & t) {
        const auto key = std::to_string(t.moe_k_effective);
        depth[key] = depth.value(key, 0) + 1;
    };
    for (const auto & t : queue_tasks) {
        count_depth(t);
    }
    for (const auto & t : queue_tasks_deferred) {
        count_depth(t);
        max_waited_ms = std::max(max_waited_ms, now - t.t_enqueued_ms);
    }
    return {
        {"enabled",         moe_lanes_seen},
        {"active_k",        moe_active_k},
        {"running_by_k",    running},
        {"queue_depth_by_k", depth},
        {"n_switches",      moe_n_switches},
        {"n_defers_k",      moe_n_defers_k},
        {"n_age_promotions", moe_n_age_promotions},
        {"max_waited_ms",   max_waited_ms},
        {"age_switch_ms",   moe_age_threshold()},
        {"interleave",      moe_interleave_enabled()},
        {"n_lanes",         (int) moe_running_by_k.size()},
    };
}

void server_queue::wait_until_no_sleep() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    if (!sleeping) {
        return;
    } else {
        if (!req_stop_sleeping) {
            QUE_DBG("%s", "requesting to stop sleeping\n");
            req_stop_sleeping = true;
            condition_tasks.notify_one(); // only main thread is waiting on this
        }
        QUE_DBG("%s", "waiting until no sleep\n");
        condition_tasks.wait(lock, [&]{
            return !sleeping;
        });
    }
}

void server_queue::terminate() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    running = false;
    condition_tasks.notify_all();
}

bool server_queue::process_new_tasks(bool is_yielding) {
    while (true) {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        if (!running) {
            QUE_DBG("%s", "terminate\n");
            return true;
        }
        // cross-k interleaving: on every dispatch pass, promote aged foreign-k waiters into
        // concurrent lanes - bounded wait = age threshold + scheduling granularity, independent
        // of how long the current lane holder keeps running (no drain required)
        if (moe_interleave_enabled()) {
            moe_promote_aged_locked();
        }
        if (queue_tasks.empty()) {
            return false;
        }
        server_task task = std::move(queue_tasks.front());
        queue_tasks.pop_front();

        // resolve the MoE routing width before the admission gate reads it;
        // non-inference task types never carry a k envelope and skip resolution
        if (callback_pre_dispatch && task.type != SERVER_TASK_TYPE_METRICS &&
            task.type != SERVER_TASK_TYPE_SLOT_GET && task.type != SERVER_TASK_TYPE_CANCEL) {
            callback_pre_dispatch(task);
        }

        // MoE k-lane admission: participants whose k does not match the active lane wait
        // their turn instead of sharing the context with a different routing width - unless
        // they have aged past the threshold in interleave mode, in which case they open their
        // own concurrent lane (the context segments each physical batch by k, so mixed widths
        // never enter one ubatch).
        if (task.moe_k_effective > 0) {
            moe_lanes_seen = true;
            // Legacy full-drain aging gate: while an aged minority-k waiter exists, a busy lane
            // must NOT swallow further tasks whose k is already running - those would bypass the
            // deferred list forever and starve the waiter under unbroken saturation. Only needed
            // when promotion requires an idle boundary; interleave mode gives the waiter its own
            // lane within the age threshold, so same-k arrivals keep batching normally.
            const bool blocked_by_aging =
                !moe_interleave_enabled() &&
                !moe_running_by_k.empty() &&
                moe_running_by_k.count(task.moe_k_effective) != 0 &&
                moe_worst_aged_waiter_locked() != queue_tasks_deferred.end();
            if (blocked_by_aging || !moe_task_promotable_locked(task)) {
                moe_n_defers_k++;
                QUE_DBG("moe k-lane busy (active = %d%s), defer task %d (k = %d)\n",
                        moe_active_k, blocked_by_aging ? ", aging block" : "", task.id, task.moe_k_effective);
                queue_tasks_deferred.push_back(std::move(task));
                continue;
            }
        }

        lock.unlock();

        QUE_DBG("processing task, id = %d\n", task.id);
        if (!callback_new_task(std::move(task), is_yielding)) {
            // set it aside, do not put it back in the queue, else we offer it again in a loop
            GGML_ASSERT(is_yielding && "a task can only be declined while yielding");
            QUE_DBG("task declined, id = %d\n", task.id);
            lock.lock();
            queue_tasks_unhandled.push_back(std::move(task));
        }
    }
}

void server_queue::worker_loop() {
    while (true) {
        {
            std::unique_lock<std::mutex> lock(mutex_tasks);
            // wait on busy instead of yielding - busy stays set even when the yield already ended
            worker.cv.wait(lock, [&]{
                return worker.stop || worker.busy;
            });
            if (worker.stop) {
                return;
            }
        }

        // process tasks while the yield is active
        while (true) {
            bool terminated = false;
            try {
                // note: do not hold any lock here, the callback may post new tasks
                terminated = process_new_tasks(true);
            } catch (...) {
                std::unique_lock<std::mutex> lock(mutex_tasks);
                worker.exception = std::current_exception();
                break;
            }

            std::unique_lock<std::mutex> lock(mutex_tasks);
            if (terminated || worker.stop || !worker.yielding) {
                break;
            }
            if (!queue_tasks.empty()) {
                continue; // a new task arrived in the meantime
            }
            condition_tasks.wait(lock, [&]{
                return worker.stop || !running || !worker.yielding || !queue_tasks.empty();
            });
        }

        // signal to yield_to_queue() that no more tasks will be processed
        {
            std::unique_lock<std::mutex> lock(mutex_tasks);
            worker.busy = false;
        }
        condition_tasks.notify_all();
    }
}

void server_queue::worker_stop() {
    if (!worker.thread.joinable()) {
        return;
    }
    {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        worker.stop = true;
    }
    worker.cv.notify_one();
    condition_tasks.notify_all();
    worker.thread.join();
}

void server_queue::yield_to_queue(std::function<void()> && work) {
    GGML_ASSERT(worker.thread.joinable() && "yield_to_queue() requires start_loop() to be running");

    QUE_DBG("%s", "yielding to queue\n");

    {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        GGML_ASSERT(!worker.busy && "yield_to_queue() cannot be nested");
        worker.busy     = true;
        worker.yielding = true;
    }
    worker.cv.notify_one();

    // run the work on the current thread, so that all ggml compute stays on the same thread
    std::exception_ptr exception;
    try {
        work();
    } catch (...) {
        exception = std::current_exception();
    }

    {
        std::unique_lock<std::mutex> lock(mutex_tasks);

        // the yield is over, wait for the worker to finish its current task
        worker.yielding = false;
        condition_tasks.notify_all();
        condition_tasks.wait(lock, [&]{
            return !worker.busy;
        });

        // put the declined tasks back, keeping their order
        while (!queue_tasks_unhandled.empty()) {
            queue_tasks.push_front(std::move(queue_tasks_unhandled.back()));
            queue_tasks_unhandled.pop_back();
        }

        // make sure to avoid idle timeout here
        time_last_task = ggml_time_ms();

        // an exception from work() takes precedence over the one from the worker
        if (!exception) {
            std::swap(exception, worker.exception);
        } else {
            worker.exception = nullptr;
        }
    }

    QUE_DBG("%s", "done yielding to queue\n");

    // note: rethrow only after the declined tasks are back in the queue, so they are not lost
    if (exception) {
        std::rethrow_exception(exception);
    }
}

void server_queue::start_loop(int64_t idle_sleep_ms) {
    running = true;
    time_last_task = ggml_time_ms();

    // spawn the worker thread used by yield_to_queue()
    GGML_ASSERT(!worker.thread.joinable() && "start_loop() is already running");
    worker.stop     = false;
    worker.busy     = false;
    worker.yielding = false;
    worker.thread = std::thread([this]() { worker_loop(); });

    constexpr auto max_wait_time = std::chrono::seconds(1);
    auto should_sleep = [&]() -> bool {
        // caller must hold mutex_tasks
        if (idle_sleep_ms < 0) {
            return false;
        }
        // never deep-sleep while a deferred cross-k waiter has an aging trigger pending:
        // its bounded admission depends on this loop waking at the trigger (t_20141d7c)
        if (moe_next_age_trigger_locked() >= 0) {
            return false;
        }
        int64_t now = ggml_time_ms();
        return (now - time_last_task) >= idle_sleep_ms;
    };

    while (true) {
        QUE_DBG("%s", "processing new tasks\n");
        if (process_new_tasks(false)) {
            break; // terminate
        }

        // all tasks in the current loop is processed, slots data is now ready
        QUE_DBG("%s", "update slots\n");

        // this will run the main inference process for all slots
        const int64_t t_update_slots = ggml_time_ms();
        callback_update_slots();
        {
            // update_slots() may take a while to finish, we need to make sure it's not counted as idle
            // shift instead of reset, so that non-task_resets_idle_timer tasks do not delay the sleep
            std::unique_lock<std::mutex> lock(mutex_tasks);
            const int64_t now = ggml_time_ms();
            time_last_task = std::min(now, time_last_task + (now - t_update_slots));
        }

        QUE_DBG("%s", "waiting for new tasks\n");
        while (true) {
            std::unique_lock<std::mutex> lock(mutex_tasks);
            if (!running || !queue_tasks.empty()) {
                break; // go back to process new tasks or terminate
            }

            // no tasks, check for sleeping state
            if (should_sleep()) {
                QUE_INF("%s", "entering sleeping state\n");
                sleeping = true;
                // Call order cb0 -> cb1 -> cb{N}
                for (auto & cb : callback_sleeping_state) {
                    cb(true);
                }
                req_stop_sleeping = false;
                // wait until we are requested to exit sleeping state
                condition_tasks.wait(lock, [&]{
                    return (!running || req_stop_sleeping);
                });
                if (!running) { // may changed during sleep
                    break; // terminate
                }
                QUE_INF("%s", "exiting sleeping state\n");
                req_stop_sleeping = false;
                // Call order cb{N} -> cb1 -> cb0
                for (size_t i = callback_sleeping_state.size(); i > 0; i--) {
                    callback_sleeping_state[i - 1](false);
                }
                sleeping = false;
                time_last_task = ggml_time_ms();
                condition_tasks.notify_all(); // notify wait_until_no_sleep()
                break; // process new tasks
            } else {
                // wait for new tasks, or until the next cross-k aging trigger fires
                // (interleave mode: the promotion scan must run at the trigger even with no
                // arrivals and a holder that never releases), or timeout for the sleep check
                const int64_t age_trigger = moe_next_age_trigger_locked();
                int64_t wait_ms = std::chrono::milliseconds(max_wait_time).count();
                if (age_trigger >= 0) {
                    wait_ms = std::min<int64_t>(wait_ms, std::max<int64_t>(1, age_trigger - ggml_time_ms()));
                }
                bool res = condition_tasks.wait_for(lock, std::chrono::milliseconds(wait_ms), [&]{
                    return (!queue_tasks.empty() || !running);
                });
                if (res) {
                    break; // new task arrived or terminate
                }
                // timed out: if an aging trigger elapsed, fall through to process_new_tasks so the
                // periodic promote scan can admit the aged waiter (bounded wait, no traffic needed)
                if (age_trigger >= 0 && ggml_time_ms() >= age_trigger) {
                    break;
                }
                // otherwise, loop again to check sleeping condition
            }
        }
    }

    worker_stop();
}

void server_queue::cleanup_pending_task(int id_target) {
    // no need lock because this is called exclusively by post()
    auto rm_func = [id_target](const server_task & task) {
        return task.id == id_target;
    };
    queue_tasks.erase(
        std::remove_if(queue_tasks.begin(),           queue_tasks.end(),           rm_func),
        queue_tasks.end());
    queue_tasks_deferred.erase(
        std::remove_if(queue_tasks_deferred.begin(),  queue_tasks_deferred.end(),  rm_func),
        queue_tasks_deferred.end());
    // a task declined while yielding is not in queue_tasks yet, but it can still be cancelled
    queue_tasks_unhandled.erase(
        std::remove_if(queue_tasks_unhandled.begin(), queue_tasks_unhandled.end(), rm_func),
        queue_tasks_unhandled.end());
}

//
// server_response
//

void server_response::add_waiting_task_id(int id_task) {
    RES_DBG("add task %d to waiting list. current waiting = %d (before add)\n", id_task, (int) waiting_task_ids.size());

    std::unique_lock<std::mutex> lock(mutex_results);
    waiting_task_ids.insert(id_task);
}

void server_response::add_waiting_task_ids(const std::unordered_set<int> & id_tasks) {
    std::unique_lock<std::mutex> lock(mutex_results);

    for (const auto & id_task : id_tasks) {
        RES_DBG("add task %d to waiting list. current waiting = %d (before add)\n", id_task, (int) waiting_task_ids.size());
        waiting_task_ids.insert(id_task);
    }
}

void server_response::remove_waiting_task_id(int id_task) {
    RES_DBG("remove task %d from waiting list. current waiting = %d (before remove)\n", id_task, (int) waiting_task_ids.size());

    std::unique_lock<std::mutex> lock(mutex_results);
    waiting_task_ids.erase(id_task);
    // make sure to clean up all pending results
    queue_results.erase(
        std::remove_if(queue_results.begin(), queue_results.end(), [id_task](const server_task_result_ptr & res) {
            return res->id == id_task;
        }),
        queue_results.end());
}

void server_response::remove_waiting_task_ids(const std::unordered_set<int> & id_tasks) {
    std::unique_lock<std::mutex> lock(mutex_results);

    for (const auto & id_task : id_tasks) {
        RES_DBG("remove task %d from waiting list. current waiting = %d (before remove)\n", id_task, (int) waiting_task_ids.size());
        waiting_task_ids.erase(id_task);
    }
}

server_task_result_ptr server_response::recv(const std::unordered_set<int> & id_tasks) {
    while (true) {
        std::unique_lock<std::mutex> lock(mutex_results);
        condition_results.wait(lock, [&]{
            if (!running) {
                RES_DBG("%s : queue result stop\n", "recv");
                std::terminate(); // we cannot return here since the caller is HTTP code
            }
            return !queue_results.empty();
        });

        for (size_t i = 0; i < queue_results.size(); i++) {
            if (id_tasks.find(queue_results[i]->id) != id_tasks.end()) {
                server_task_result_ptr res = std::move(queue_results[i]);
                queue_results.erase(queue_results.begin() + i);
                return res;
            }
        }
    }

    // should never reach here
}

server_task_result_ptr server_response::recv_with_timeout(const std::unordered_set<int> & id_tasks, int timeout) {
    while (true) {
        std::unique_lock<std::mutex> lock(mutex_results);

        for (int i = 0; i < (int) queue_results.size(); i++) {
            if (id_tasks.find(queue_results[i]->id) != id_tasks.end()) {
                server_task_result_ptr res = std::move(queue_results[i]);
                queue_results.erase(queue_results.begin() + i);
                return res;
            }
        }

        std::cv_status cr_res = condition_results.wait_for(lock, std::chrono::seconds(timeout));
        if (!running) {
            RES_DBG("%s : queue result stop\n", __func__);
            std::terminate(); // we cannot return here since the caller is HTTP code
        }
        if (cr_res == std::cv_status::timeout) {
            return nullptr;
        }
    }

    // should never reach here
}

server_task_result_ptr server_response::recv(int id_task) {
    std::unordered_set<int> id_tasks = {id_task};
    return recv(id_tasks);
}

void server_response::send(server_task_result_ptr && result) {
    RES_DBG("sending result for task id = %d\n", result->id);

    std::unique_lock<std::mutex> lock(mutex_results);
    for (const auto & id_task : waiting_task_ids) {
        if (result->id == id_task) {
            RES_DBG("task id = %d pushed to result queue\n", result->id);

            queue_results.emplace_back(std::move(result));
            condition_results.notify_all();
            return;
        }
    }
}

void server_response::broadcast(server_task_result_ptr && result) {
    std::unique_lock<std::mutex> lock(mutex_results);
    for (const auto & id_task : waiting_task_ids) {
        RES_DBG("task id = %d pushed to result queue\n", id_task);
        server_task_result_ptr res_copy(result->clone());
        res_copy->id = id_task; // override id with target task id
        queue_results.emplace_back(std::move(res_copy));
    }
    condition_results.notify_all();
}

void server_response::terminate() {
    running = false;
    condition_results.notify_all();
}

//
// server_response_reader
//

void server_response_reader::post_task(server_task && task, bool front) {
    GGML_ASSERT(id_tasks.empty() && "post_task() can only be called once per reader");
    GGML_ASSERT(!task.is_parent() && "not supported, use post_tasks() instead");
    task.index = 0;
    id_tasks.insert(task.id);
    states.push_back(task_result_state());
    queue_results.add_waiting_task_id(task.id);
    queue_tasks.post(std::move(task), front);
}

void server_response_reader::post_tasks(std::vector<server_task> && tasks, const common_chat_session & session, bool front) {
    GGML_ASSERT(id_tasks.empty() && "post_tasks() can only be called once per reader");
    id_tasks = server_task::get_list_id(tasks);
    states.reserve(tasks.size());
    size_t index = 0;
    for (auto & task : tasks) {
        task.index = index++;
        states.push_back(task_result_state(session));
        // for child tasks
        for (auto & child_task : task.child_tasks) {
            child_task.index = index++;
            states.push_back(task_result_state(session));
        }
    }
    GGML_ASSERT(states.size() == id_tasks.size());
    queue_results.add_waiting_task_ids(id_tasks);
    queue_tasks.post(std::move(tasks), front);
}

bool server_response_reader::has_next() const {
    return !cancelled && received_count < id_tasks.size();
}

// return nullptr if should_stop() is true before receiving a result
// note: if one error is received, it will stop further processing and return error result
server_task_result_ptr server_response_reader::next(const std::function<bool()> & should_stop) {
    while (true) {
        server_task_result_ptr result = queue_results.recv_with_timeout(id_tasks, polling_interval_seconds);
        if (result == nullptr) {
            // timeout, check stop condition
            if (should_stop()) {
                return nullptr;
            }
        } else {
            if (result->is_error()) {
                stop(); // cancel remaining tasks
                SRV_DBG("%s", "received error result, stopping further processing\n");
                return result;
            }
            if (!states.empty()) {
                // update the generation state if needed
                const size_t idx = result->index;
                GGML_ASSERT(idx < states.size());
                result->update(states[idx]);
            }
            if (result->is_stop()) {
                received_count++;
            }
            return result;
        }
    }

    // should not reach here
}

server_response_reader::batch_response server_response_reader::wait_for_all(const std::function<bool()> & should_stop) {
    batch_response batch_res;
    batch_res.results.clear();
    batch_res.results.resize(id_tasks.size());
    while (has_next()) {
        auto res = next(should_stop);
        if (res == nullptr) {
            batch_res.is_terminated = true;
            return batch_res;
        }
        if (res->is_error()) {
            batch_res.error = std::move(res);
            return batch_res;
        }
        const size_t idx = res->index;
        GGML_ASSERT(idx < batch_res.results.size() && "index out of range");
        GGML_ASSERT(batch_res.results[idx] == nullptr && "duplicate result received");
        batch_res.results[idx] = std::move(res);
    }
    return batch_res;
}

void server_response_reader::stop() {
    queue_results.remove_waiting_task_ids(id_tasks);
    if (has_next() && !cancelled) {
        // if tasks is not finished yet, cancel them
        cancelled = true;
        std::vector<server_task> cancel_tasks;
        cancel_tasks.reserve(id_tasks.size());
        for (const auto & id_task : id_tasks) {
            SRV_WRN("cancel task, id_task = %d\n", id_task);
            server_task task(SERVER_TASK_TYPE_CANCEL);
            task.id_target = id_task;
            queue_results.remove_waiting_task_id(id_task);
            cancel_tasks.push_back(std::move(task));
        }
        // push to beginning of the queue, so it has highest priority
        queue_tasks.post(std::move(cancel_tasks), true);
    } else {
        SRV_DBG("%s", "all tasks already finished, no need to cancel\n");
    }
}
