/* pd_plan.h: how a guest sizes the windows it asks for and decides whether one more trial fits in the window it holds.
 *
 * One copy of these rules, used by both ways trials get into windows: the trial runner (paod.run_trials, through
 * the paod_plan_* calls of libpaod_guest.so), and automatic windowing (guest.c, for trials found from CUDA
 * events). It is the planning part of run_trials as it was in Python, carried over unchanged; times are in ms.
 *
 *   - How long a trial takes is known from trials that ran in clean windows: the longest and the median of the last 16.
 *     Before the first one, from a stand-in: the wall time of a primed trial, or a steady-state hint from the caller
 *     (the smaller of the two), or the wall time of a trial that overran its window.
 *   - Ask for max(want, longest x safety + 0.3 + pad), and accept no window shorter than median x safety + 0.3 + pad.
 *     While only a stand-in is known, the shortest acceptable window starts at a safe size and is halved after each
 *     short wait (first_wait) without a grant, never below a third of a hinted figure; after an overrun the next window
 *     must be 1.3 times the one that proved too short.
 *   - In a window, start one more trial only if the longest trial seen fits in what is left; as the first trial of a
 *     window, also if the median one fits (or only a stand-in exists).
 *   - Keep the trials of clean windows; a window in which pages moved, one taken back early for the service, or one
 *     the trial overran gives no time for the estimate (an overrun only bounds it, see above); an empty window raises
 *     what is asked for by 1.2.
 *   - Give up (an error the caller reports) when one trial alone cannot fit the longest window, when no window comes,
 *     when pages moved in paged_limit windows in a row, or when a trial overran three windows of the longest length.
 */
#ifndef PD_PLAN_H
#define PD_PLAN_H

#include <stdint.h>
#include <string.h>

#define PD_PLAN_KEEP 16                  /* clean trials the estimate looks at */
#define PD_PLAN_WIN 2048                 /* trials of one window remembered */

enum {
    PD_PLAN_OK = 0,
    PD_PLAN_ERR_TOO_LONG = -1,           /* err_a: what one trial needs alone; err_b: the longest window */
    PD_PLAN_ERR_NO_WINDOW = -2,          /* err_a: the library's return code */
    PD_PLAN_ERR_PAGED = -3,              /* err_a: windows in a row in which pages moved */
    PD_PLAN_ERR_OVERRUN = -4,            /* err_a: the longest window; err_b: the overrunning trial's wall time */
    PD_PLAN_ERR_EMPTY = -5,              /* err_a: what one trial needs; err_b: the longest window granted */
};

struct pd_plan {
    double want, want0, min_ms, safety, pad, first_wait, hint, max_win;
    int hinted, paged_limit;
    double clean[PD_PLAN_KEEP];          /* wall times of trials in clean windows, oldest first */
    int n_clean;
    double win[PD_PLAN_WIN];             /* wall times of the trials of the window held now */
    int k;
    double stand_in, lo, cur;
    int has_stand_in, has_cur;
    double need_last, floor_last, tmo_last, max_len, sleep_s, first_ms;
    int has_first;
    int over_run, empty, n_empty, fails, paged, paged_run, relaxed, cut_short;
    int err;
    double err_a, err_b;
};

static double pd_plan_max(const double *a, int n)
{
    double m = a[0];
    for (int i = 1; i < n; i++)
        if (a[i] > m)
            m = a[i];
    return m;
}

static double pd_plan_median(const double *a, int n)        /* sorted(a)[n // 2], as in Python */
{
    double s[PD_PLAN_KEEP + PD_PLAN_WIN];
    if (n > (int)(sizeof s / sizeof s[0]))
        n = (int)(sizeof s / sizeof s[0]);
    for (int i = 0; i < n; i++) {
        double v = a[i];
        int j = i;
        while (j > 0 && s[j - 1] > v) {
            s[j] = s[j - 1];
            j--;
        }
        s[j] = v;
    }
    return s[n / 2];
}

static void pd_plan_init(struct pd_plan *p, double want_ms, double min_ms, double safety, double pad_ms,
                          double first_wait_s, int paged_limit, double max_win_ms)
{
    memset(p, 0, sizeof *p);
    p->want = p->want0 = want_ms;
    p->min_ms = min_ms;
    p->safety = safety;
    p->pad = pad_ms;
    p->first_wait = first_wait_s;
    p->paged_limit = paged_limit;
    p->max_win = max_win_ms;
}

static void pd_plan_prime(struct pd_plan *p, double wall)  /* a trial run before the first window (one-time costs) */
{
    p->stand_in = wall;
    p->has_stand_in = 1;
    if (!p->has_first) {
        p->first_ms = wall;
        p->has_first = 1;
    }
}

static void pd_plan_hint(struct pd_plan *p, double est)    /* steady-state figure from the caller, after priming */
{
    if (!(est > 0))
        return;
    p->hinted = 1;
    p->hint = est;
    if (!p->has_stand_in || est < p->stand_in)
        p->stand_in = est;
    p->has_stand_in = 1;
}

static double pd_plan_safe_floor(const struct pd_plan *p)
{
    double f = p->stand_in * p->safety + 0.3;
    if (p->lo == 0.0 && !p->hinted && f > p->want0)
        f = p->want0;                     /* a stand-in with one-time costs in it: no more than the usual window */
    f += p->pad;
    if (f < p->lo)
        f = p->lo;
    if (p->max_win > 0 && f > p->max_win)
        f = p->max_win;
    return f;
}

static double pd_plan_least_floor(const struct pd_plan *p)
{
    return p->hinted ? (p->stand_in * p->safety + 0.3) / 3.0 + p->pad : 0.0;
}

static double pd_plan_est(const struct pd_plan *p)          /* the longest clean trial, else the stand-in, else 0 */
{
    return p->n_clean ? pd_plan_max(p->clean, p->n_clean) : p->has_stand_in ? p->stand_in : 0.0;
}

/* The window to ask for next: *ask (wanted length), *floor_ (shortest acceptable), *tmo (seconds to wait). */
static int pd_plan_request(struct pd_plan *p, double *ask, double *floor_, double *tmo)
{
    double need, a, f, t = 30.0;
    if (p->err)
        return p->err;
    if (p->n_clean) {
        const double est = pd_plan_max(p->clean, p->n_clean), mid = pd_plan_median(p->clean, p->n_clean);
        const double need_one = mid * p->safety + 0.3;
        need = est * p->safety + 0.3;
        if (p->max_win > 0 && need_one + p->pad > p->max_win) {
            p->err = PD_PLAN_ERR_TOO_LONG;
            p->err_a = need_one;
            p->err_b = p->max_win;
            return p->err;
        }
        a = need + p->pad > p->want ? need + p->pad : p->want;
        f = need_one + p->pad;
    } else if (p->has_stand_in) {
        need = p->stand_in * p->safety + 0.3;
        if (!p->has_cur) {
            p->cur = pd_plan_safe_floor(p);
            p->has_cur = 1;
        }
        f = p->cur > p->lo ? p->cur : p->lo;
        a = p->want;
        if (need + p->pad > a)
            a = need + p->pad;
        if (f > a)
            a = f;
        const double base = p->lo > pd_plan_least_floor(p) ? p->lo : pd_plan_least_floor(p);
        if (f > base + 1.0)
            t = p->first_wait;            /* a short wait: if no window this long comes, ask for less */
    } else {
        need = 0.0;
        a = p->want;
        f = 0.0;
    }
    if (p->min_ms > 0 && p->min_ms + p->pad > f)
        f = p->min_ms + p->pad;
    p->need_last = need;
    p->floor_last = f;
    p->tmo_last = t;
    *ask = a;
    *floor_ = f;
    *tmo = t;
    return PD_PLAN_OK;
}

/* The request was not granted (rc: the library's code). 1: ask again at once (for less), 0: ask again, <0: give up. */
static int pd_plan_not_granted(struct pd_plan *p, int rc)
{
    if (rc == -110 && p->tmo_last == p->first_wait && p->n_clean == 0) {   /* -ETIMEDOUT while sizing the first trial */
        const double lf = pd_plan_least_floor(p), base = p->lo > lf ? p->lo : lf;
        p->cur = base + (p->floor_last - base) / 2.0;
        if (p->cur - base < 1.0)
            p->cur = base;
        p->has_cur = 1;
        p->relaxed++;
        return 1;
    }
    p->fails++;
    if (rc == 1 /* PAOD_UNMANAGED */ || p->fails > 20) {
        p->err = PD_PLAN_ERR_NO_WINDOW;
        p->err_a = rc;
        return p->err;
    }
    return 0;
}

/* In the window held now, with rem ms left: start one more trial? */
static int pd_plan_may_start(const struct pd_plan *p, double rem)
{
    if (rem <= 0)
        return 0;
    const int n = p->n_clean + p->k;
    double e = 0, m = 0;
    int has_e = 0, has_m = 0;
    if (n) {
        double seen[PD_PLAN_KEEP + PD_PLAN_WIN];
        memcpy(seen, p->clean, (size_t)p->n_clean * sizeof seen[0]);
        memcpy(seen + p->n_clean, p->win, (size_t)p->k * sizeof seen[0]);
        e = pd_plan_max(seen, n);
        m = pd_plan_median(seen, n);
        has_e = has_m = 1;
    } else if (p->has_stand_in) {
        e = p->stand_in;
        has_e = 1;
    }
    if (has_e && rem <= e * p->safety + 0.3) {
        /* the longest recent trial does not fit; as the first trial of a window, start one anyway if only a stand-in
         * exists so far, or if the median trial fits */
        if (p->k > 0 || !(!has_m || rem > m * p->safety + 0.3))
            return 0;
    }
    return 1;
}

static void pd_plan_trial(struct pd_plan *p, double wall)   /* a trial of the window held now has finished */
{
    if (p->k < PD_PLAN_WIN)
        p->win[p->k++] = wall;
    if (!p->has_first) {
        p->first_ms = wall;
        p->has_first = 1;
    }
}

/* The window ended (flags: its report; end_ok: it was given back normally). Returns 1 if its trials are kept.
 * Sets sleep_s (what to wait before asking again) and err (give up). */
static int pd_plan_window_done(struct pd_plan *p, uint32_t flags, double length, int end_ok)
{
    const int k = p->k;
    int keep = 0;
    p->sleep_s = 0;
    if (length > p->max_len)
        p->max_len = length;
    if (end_ok && !(flags & (0x3Fu | 0x1000u | 0x400u))) { /* clean: not breached (0x3F, 0x1000), not paged (0x400) */
        keep = 1;
        for (int i = 0; i < k; i++) {
            if (p->n_clean == PD_PLAN_KEEP) {
                memmove(p->clean, p->clean + 1, (PD_PLAN_KEEP - 1) * sizeof p->clean[0]);
                p->n_clean--;
            }
            p->clean[p->n_clean++] = p->win[i];
        }
        if (k)
            p->over_run = p->paged_run = 0;
    } else if (k && (flags & 0x400u)) {
        /* pages of this process moved: the trials carry the driver's page handling and say nothing about their length */
        p->paged++;
        p->paged_run++;
        if (p->paged_run >= p->paged_limit) {
            p->err = PD_PLAN_ERR_PAGED;
            p->err_a = p->paged_run;
        }
    } else if (flags & 0x200u) {
        p->cut_short++;                    /* taken back early for the service: says nothing about the trial */
    } else if (k && (flags & 0x01u)) {
        /* the trial was still running at the deadline: it is longer than this window, and no longer than its wall time */
        p->over_run++;
        if (!p->n_clean) {
            const double last = p->win[k - 1];
            p->stand_in = p->has_stand_in && p->stand_in < last ? p->stand_in : last;
            p->has_stand_in = 1;
            if (length * 1.3 > p->lo)
                p->lo = length * 1.3;
            if (p->max_win > 0 && p->lo > p->max_win)
                p->lo = p->max_win;
            p->cur = pd_plan_safe_floor(p);
            p->has_cur = 1;
        }
        if (p->over_run >= 3 && p->max_win > 0 && length >= p->max_win - 1.0) {
            p->err = PD_PLAN_ERR_OVERRUN;
            p->err_a = p->max_win;
            p->err_b = p->win[k - 1];
        }
    }
    if (k == 0 && (flags & 0x200u)) {
        p->sleep_s = 0.01;                 /* the service is busy with the request that just arrived */
    } else if (k == 0) {
        p->empty++;
        p->n_empty++;
        if (p->empty >= 3 && !(p->max_win > 0) && !p->err) {
            p->err = PD_PLAN_ERR_EMPTY;   /* no way to tell a window cut short by slack from one never long enough */
            p->err_a = p->need_last;
            p->err_b = p->max_len;
        }
        if ((p->need_last + p->pad) * 1.2 > p->want)
            p->want = (p->need_last + p->pad) * 1.2;
        p->sleep_s = p->empty < 3 ? 0.05 : 0.2;
    } else {
        p->empty = 0;
    }
    p->k = 0;
    return keep;
}

#endif
