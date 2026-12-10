/* guest_plan_api.h: window planning for the trial runner (paod.run_trials) through paod_plan_* handles. Part of
 * libpaod_guest.so, included once by guest.c; the rules themselves are in pd_plan.h. */

/* ---- window planning for the trial runner (paod.run_trials): see pd_plan.h ---------------------------- */
#define PLAN_N 64
static struct pd_plan *g_plans[PLAN_N];
static pthread_mutex_t g_plans_mu = PTHREAD_MUTEX_INITIALIZER;

static struct pd_plan *plan_of(int h)
{
    return h >= 0 && h < PLAN_N ? g_plans[h] : NULL;
}

/* A planner for one series of trials; returns its handle (-1: none free). max_win_ms: the arbiter's longest window. */
API int paod_plan_new(double want_ms, double min_ms, double safety, double pad_ms, double first_wait_s, int paged_limit,
                         double max_win_ms)
{
    pthread_mutex_lock(&g_plans_mu);
    int h = -1;
    for (int i = 0; i < PLAN_N; i++)
        if (!g_plans[i]) {
            g_plans[i] = calloc(1, sizeof(struct pd_plan));
            if (g_plans[i]) {
                pd_plan_init(g_plans[i], want_ms, min_ms, safety, pad_ms, first_wait_s, paged_limit, max_win_ms);
                h = i;
            }
            break;
        }
    pthread_mutex_unlock(&g_plans_mu);
    return h;
}

API void paod_plan_free(int h)
{
    pthread_mutex_lock(&g_plans_mu);
    if (h >= 0 && h < PLAN_N) {
        free(g_plans[h]);
        g_plans[h] = NULL;
    }
    pthread_mutex_unlock(&g_plans_mu);
}

API void paod_plan_prime(int h, double wall_ms)
{
    struct pd_plan *p = plan_of(h);
    if (p)
        pd_plan_prime(p, wall_ms);
}

API void paod_plan_hint(int h, double est_ms)
{
    struct pd_plan *p = plan_of(h);
    if (p)
        pd_plan_hint(p, est_ms);
}

/* out[0] length to ask for, out[1] shortest acceptable, out[2] seconds to wait (ms, ms, s); returns 0 or an error */
API int paod_plan_request(int h, double out[3])
{
    struct pd_plan *p = plan_of(h);
    return p ? pd_plan_request(p, &out[0], &out[1], &out[2]) : PD_PLAN_ERR_NO_WINDOW;
}

API int paod_plan_not_granted(int h, int rc)
{
    struct pd_plan *p = plan_of(h);
    return p ? pd_plan_not_granted(p, rc) : PD_PLAN_ERR_NO_WINDOW;
}

API int paod_plan_may_start(int h, double rem_ms)
{
    const struct pd_plan *p = plan_of(h);
    return p ? pd_plan_may_start(p, rem_ms) : 0;
}

API void paod_plan_trial(int h, double wall_ms)
{
    struct pd_plan *p = plan_of(h);
    if (p)
        pd_plan_trial(p, wall_ms);
}

API int paod_plan_window_done(int h, uint32_t flags, double length_ms, int end_ok)
{
    struct pd_plan *p = plan_of(h);
    return p ? pd_plan_window_done(p, flags, length_ms, end_ok) : 0;
}

/* out: [0] estimate (ms, 0 none), [1] seconds to wait before asking again, [2] error, [3] [4] its figures, [5] requests
 * not granted, [6] empty windows, [7] times the first request was made smaller, [8] windows cut short for the service,
 * [9] windows with paging, [10] wall time of the first trial (-1 none), [11] longest window granted, [12] length asked
 * for at least, [13] clean trials known, [14] 1 if a stand-in is known, [15] the stand-in */
API void paod_plan_info(int h, double out[16])
{
    const struct pd_plan *p = plan_of(h);
    memset(out, 0, 16 * sizeof out[0]);
    if (!p)
        return;
    out[0] = pd_plan_est(p);
    out[1] = p->sleep_s;
    out[2] = p->err;
    out[3] = p->err_a;
    out[4] = p->err_b;
    out[5] = p->fails;
    out[6] = p->n_empty;
    out[7] = p->relaxed;
    out[8] = p->cut_short;
    out[9] = p->paged;
    out[10] = p->has_first ? p->first_ms : -1.0;
    out[11] = p->max_len;
    out[12] = p->want;
    out[13] = p->n_clean;
    out[14] = p->has_stand_in;
    out[15] = p->stand_in;
}
