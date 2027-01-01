"""Summarise grouped observations independently of light and heat calculations."""

from math import log
import numpy as np
from scipy.optimize import brentq, root
from scipy.special import expit, xlogy
from scipy.stats import binomtest, chi2

# Li et al. 2014, doi:10.1002/lsm.22250. Counts reconstructed from the
# 595 nm arm of Tables 2 and 4. Table 4 only follows up vessels with arrest.
# (incident J/cm², immediate arrest, all exposures)
LI = {
    6: ((8, 0, 4), (10, 4, 5), (12, 3, 3), (14, 4, 4)),
    20: ((8, 0, 2), (10, 1, 1), (12, 3, 4), (14, 1, 2)),
    40: ((10, 1, 2), (12, 1, 2), (15, 3, 3)),
}


def profile(rows, confidence=0.95):
    """Increasing logit vs linear fluence, profiled at p=1/2.

    Use an exact supremum when the only overlap is one mixed dose
    (6 ms). This avoids selecting an arbitrary large slope as the fit.
    A missing bound denotes an unbounded profile, not a tested dose.
    """
    f, y, n = np.asarray(rows, dtype=float).T
    if not np.all((0 <= y) & (y <= n) & (n > 0)) or len(set(f)) != len(f):
        raise ValueError("Need one valid bin per dose")
    no = n - y
    if not y.sum() or not no.sum() or (y - n * y.sum() / n.sum()) @ f <= 0:
        raise ValueError("No increasing dose response")
    last_no, first_yes = f[no > 0].max(), f[y > 0].min()
    if last_no < first_yes:
        raise ValueError("Complete separation, no unique ED50")

    def ll(z):
        return float(-y @ np.logaddexp(0, -z) - no @ np.logaddexp(0, z))

    separated = bool(last_no == first_yes)
    if separated:
        center = float(first_yes)
        maximum = float((xlogy(y, y / n) + xlogy(no, no / n)).sum())
        slope = None
    else:
        x = f - f.mean()

        def score(pair):
            error = y - n * expit(pair[0] + pair[1] * x)
            return error.sum(), error @ x

        fit = root(score, [0, 0])
        offset, slope = map(float, fit.x)
        if not fit.success or max(abs(a) for a in score(fit.x)) > 1e-7 or slope <= 0:
            raise ArithmeticError("Logistic fit did not reach a positive stationary point")
        center = float(f.mean() - offset / slope)
        maximum = ll(offset + slope * x)

    cutoff = maximum - float(chi2.ppf(confidence, 1)) / 2

    def relative(m):
        # At fixed ED50 m the score for slope b decreases monotonically.
        x = f - m
        if last_no <= m <= first_yes:
            return -float(n[x == 0].sum()) * log(2) - cutoff

        def score_b(b):
            return float((y * expit(-b * x) - no * expit(b * x)) @ x)

        if score_b(0) <= 0:
            return -float(n.sum()) * log(2) - cutoff
        high = 1.0
        while score_b(high) > 0:
            high *= 2
        return ll(brentq(score_b, 0, high) * x) - cutoff

    def boundary(sign):
        # Far left, fit a constant p >= 1/2. Far right, fit p <= 1/2.
        p = y.sum() / n.sum()
        p = max(0.5, p) if sign < 0 else min(0.5, p)
        if y.sum() * log(p) + no.sum() * log(1 - p) >= cutoff:
            return None
        distance = 1.0
        while relative(center + sign * distance) > 0:
            distance *= 2
        return float(brentq(relative, *sorted([center, center + sign * distance])))

    return dict(
        ed50=center,
        interval=[boundary(-1), boundary(1)],
        confidence=confidence,
        limiting_slope=separated,
        slope=slope,
        max_log_likelihood=maximum,
    )


def observations():
    result = {}
    for ms, rows in LI.items():
        doses = []
        for f, y, n in rows:
            low, high = binomtest(y, n).proportion_ci(method="exact")
            doses.append(dict(fluence=f, stopped=y, exposed=n, exact95=[low, high]))
        result[str(ms)] = dict(rows=doses, **profile(rows))
    return result


# Aung 2026, doi:10.3389/fmed.2026.1917018. Visible loss of signal is
# qualitative. Missing endpoints in these intervals are one-sided bounds.
# A short pulse still leaves a signal in the main vessels even at 8 J/cm².
EAR_LIMITS = {
    ("branch", 0.45): (None, 4.0),
    ("main", 0.45): (8.0, None),
    ("branch", 1.5): (5.5, 8.0),
    ("main", 1.5): (5.5, 8.0),
}


def log_gap(prediction, reference):
    """Signed log ratio to a point or to the closest compatible fluence."""
    lo, hi = reference
    if lo is not None and prediction < lo:
        return log(prediction / lo)
    if hi is not None and prediction > hi:
        return log(prediction / hi)
    return 0.0


def moments(logs):
    x = np.asarray(logs)
    return dict(
        n=len(x),
        mean=float(x.mean()),
        sd=float(x.std()),
        rms=float(np.sqrt((x * x).mean())),
        minimum=float(x.min()),
        maximum=float(x.max()),
    )


def equal_rms(*groups):
    """Equally weight experiments rather than the number of assumed geometries."""
    return float(np.sqrt(np.mean([g["rms"] ** 2 for g in groups])))


def compare(rows, observations_li, ed50_vargas):
    def reference(row):
        study = row["experiment"]
        if study == "li":
            center = observations_li[str(row["pulse_ms"])]["ed50"]
        elif study == "aung":
            return EAR_LIMITS[row["vessel"], row["pulse_ms"]]
        elif study == "vargas":
            center = ed50_vargas[row["vessel"]][str(row["lumen_um"])]
        else:
            raise ValueError(study)
        return center, center

    def measure(delay, endpoint):
        def gap(row):
            lo, hi = row["brackets"][delay][endpoint]
            return log_gap((lo + hi) / 2, reference(row))

        by_study = {
            study: moments([gap(r) for r in rows if r["experiment"] == study])
            for study in ("li", "aung", "vargas")
        }
        # The sweep is not a sample of 66 independent animals. Average the
        # three second moments first, with exactly one vote per experiment.
        pooled_mean = sum(g["mean"] for g in by_study.values()) / len(by_study)
        pooled_rms = equal_rms(*by_study.values())
        li120 = moments([gap(r) for r in rows if r["experiment"] == "li" and r["lumen_um"] == 120])
        li6 = moments([gap(r) for r in rows if r["experiment"] == "li" and r["pulse_ms"] == 6])
        return dict(
            **by_study,
            li120=li120,
            li6=li6,
            equal_mean=pooled_mean,
            equal_sd=max(0, pooled_rms**2 - pooled_mean**2) ** 0.5,
            equal_rms=pooled_rms,
            li120_rms=equal_rms(li120, by_study["aung"], by_study["vargas"]),
            li6_rms=equal_rms(li6, by_study["aung"], by_study["vargas"]),
            without={k: equal_rms(*(v for n, v in by_study.items() if n != k)) for k in by_study},
        )

    return {
        delay: {endpoint: measure(delay, endpoint) for endpoint in items}
        for delay, items in rows[0]["brackets"].items()
    }
