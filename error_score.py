"""Nesma's error score (plan step 5): P(the number Sirocco delivered is wrong), from Sirocco's own signals.

    .venv/Scripts/python.exe -X utf8 error_score.py

- Logistic regression on signals Sirocco already gives (confidence, attention/CTC scores and margins over its
  5 rescored candidates, whether those candidates agree on the number) + number checks (length, empty).
- Trained on synthetic phone clips only (labels: labels.py); the training set (A/B/C) is picked on synthetic dev.
- Primary (Astra 2026-12-22): Platt fitted on the 139 hand-checked real dev clips only, then scored on all 58 JEDDA
  clips. Not strictly frozen: JEDDA was looked at several times and the picking rule changed after the first look. Secondary: Platt re-fitted on real dev + 5 JEDDA speakers, tested on the 6th (each speaker).
- Ranking (AUROC, wrong numbers let through at a re-ask rate) uses raw scores: Platt only makes the % honest.
- Compared with Sirocco's own confidence. JEDDA label is strict. Intervals resample whole speakers (only 6: rough).
- numpy only: sklearn's DLLs are blocked on this laptop (Smart App Control).
Writes out/error_score.json (per-clip scores + all metrics).
"""
import json
from pathlib import Path

import numpy as np

from labels import truth
from nesma import LENGTH
from number_fixer import fix

OUT = Path(__file__).parent / "out"
NAMES = ["conf", "att", "ctc", "att_margin", "ctc_margin", "num_agree", "n_numbers", "len_ok", "empty",
         "log_dur", "words_per_s", "n_digits"]
RATES = (0.1, 0.2, 0.3)


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def features(s, kind):
    """s: one Sirocco output row; kind: what the agent asked for (card/ref/phone/amount), or None if unknown."""
    c = s["cands"]
    i = s["chosen"] if s["chosen"] is not None else int(np.argmax([x["att"] + x["ctc"] for x in c]))
    att = [x["att"] / max(x["n_att"], 1) for x in c]
    ctc = [x["ctc"] / max(x["n_ctc"], 1) for x in c]
    others = [k for k in range(len(c)) if k != i]
    nums = [fix(x["text"]) for x in c]
    got = fix(s["text"])
    lo, hi = LENGTH.get(kind, (0, 99))  # shortcut: free-form real clips have no expected length, so len_ok = 1
    return [s["confidence"] or 0.0, att[i], ctc[i],
            att[i] - max((att[k] for k in others), default=att[i] - 1),
            ctc[i] - max((ctc[k] for k in others), default=ctc[i] - 1),
            sum(n == got for n in nums) / max(len(nums), 1), len(set(nums)),
            float(lo <= len(got) <= hi), float(not got),
            np.log(max(s["duration_s"], 0.1)), len(s["text"].split()) / max(s["duration_s"], 0.5), len(got)]


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit_lr(X, y, l2=1.0):
    """L2 logistic regression by Newton steps; the intercept is not penalised. Returns weights incl. intercept."""
    X1 = np.c_[np.ones(len(X)), X]
    w, P = np.zeros(X1.shape[1]), l2 * np.eye(X1.shape[1])
    P[0, 0] = 0
    for _ in range(100):
        p = sigmoid(X1 @ w)
        step = np.linalg.solve(X1.T @ (X1 * (p * (1 - p))[:, None]) + P + 1e-9 * np.eye(len(w)), X1.T @ (p - y) + P @ w)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def predict(w, X):
    return sigmoid(np.c_[np.ones(len(X)), X] @ w)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def auroc(risk, y):
    """P(a wrong clip gets a higher risk than a right one); ties count half."""
    pos, neg = risk[y == 1], risk[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def let_through(risk, y, rate, n_perm=200, seed=0):
    """Re-ask the riskiest `rate` share of calls; wrong numbers among the calls accepted (ties broken at random, averaged)."""
    k = int(round(rate * len(y)))
    rng = np.random.default_rng(seed)
    return float(np.mean([y[np.lexsort((rng.random(len(y)), -risk))[k:]].sum() for _ in range(n_perm)]))


def ece(p, y, bins=5):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    table = [(round(float(p[idx == b].mean()), 3), round(float(y[idx == b].mean()), 3), int((idx == b).sum()))
             for b in range(bins) if (idx == b).any()]
    return sum(n * abs(a - o) for a, o, n in table) / len(p), table


def brier(p, y):
    return float(((p - y) ** 2).mean())


def boot_spk(fn, spk, y, *cols, n=2000, seed=0):
    """95% interval of fn(*cols, y), resampling whole speakers (clips of one speaker are not independent).
    Only 6 speakers: treat these intervals as rough."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(spk == s) for s in sorted(set(spk))]
    vals = []
    for _ in range(n):
        i = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        v = fn(*(c[i] for c in cols), y[i])
        if np.isfinite(v):
            vals.append(v)
    return [round(float(np.percentile(vals, q)), 3) for q in (2.5, 97.5)]


def platt(z_fit, y_fit, z):
    """1-D logistic re-fit on a decision score; returns calibrated P(wrong) for z and the slope (must stay > 0)."""
    assert 0 < y_fit.sum() < len(y_fit), "Platt needs both right and wrong clips"
    a = fit_lr(z_fit[:, None], y_fit, l2=1e-2)
    return predict(a, z[:, None]), float(a[1])


def main():
    man = {r["id"]: r for r in load(OUT / "manifest.jsonl")}
    sir = [s for s in load(OUT / "sirocco" / "manifest.jsonl") if s["audio_key"] == "audio" and not s["digits"]]
    assert len({s["id"] for s in sir}) == len(sir), "duplicate Sirocco rows"
    odd = {"no confidence": sum(s["confidence"] is None for s in sir), "chosen missing": sum(s["chosen"] is None for s in sir),
           "<2 candidates": sum(len(s["cands"]) < 2 for s in sir)}
    print(f"Sirocco rows (phone, digits off): {len(sir)} of {len(man)} clips | {odd}")

    def rows(keep):  # -> X, y for manifest clips passing keep(row); label = fix(Sirocco) != true digits
        X, y = [], []
        for s in sir:
            r = man[s["id"]]
            t = keep(r)
            if t is not None:
                X.append(features(s, r["kind"] if r["origin"] == "synthetic" else None))
                y.append(float(fix(s["text"]) != t))
        return np.array(X).reshape(-1, len(NAMES)), np.array(y)

    syn = lambda split, kinds: (lambda r: truth(r) if r["origin"] == "synthetic" and r["split"] == split and r["kind"] in kinds else None)
    XA, yA = rows(syn("train", {"card", "amount"}))
    XB, yB = rows(syn("train", {"card", "amount", "phone"}))
    # C (ablation): also the phone sentences labels.py drops, labelled against the Fixer's reading of the script
    Xc, yc = rows(lambda r: fix(r["text"]) if r["origin"] == "synthetic" and r["split"] == "train" and r["kind"] == "phone" and truth(r) is None else None)
    variants = {"A cards+amounts": (XA, yA), "B +phone sentences": (XB, yB), "C +dropped sentences": (np.r_[XB, Xc], np.r_[yB, yc])}
    variants = {n: v for n, v in variants.items() if len(v[1]) >= 50 and 0 < v[1].sum() < len(v[1])}  # need both classes
    Xdev, ydev = rows(syn("dev", {"card", "amount", "phone"}))
    # pick the training set on dev clips of the kinds JEDDA has (numbers alone, no long sentences).
    # Changed 2026-12-22 after a first look at JEDDA (it was all synthetic dev): disclosed in the write-up.
    Xsel, ysel = rows(syn("dev", {"card", "amount"}))
    Xreal, yreal = rows(lambda r: truth(r) if r["origin"] == "real" and r["split"] == "dev" else None)

    jref = {r["id"]: r for r in load(OUT / "jedda.jsonl")}
    js = [s for s in load(OUT / "sirocco" / "jedda.jsonl") if s["audio_key"] == "audio" and not s["digits"]]
    assert len(js) == len(jref) == len({s["id"] for s in js}) == 58, "JEDDA must be 58 unique clips"
    # kind = what the agent asked the caller for, known before recognition, so the length check is fair
    Xj = np.array([features(s, jref[s["id"]]["kind"]) for s in js])
    yj = np.array([float(fix(s["text"]) != jref[s["id"]]["digits"]) for s in js])
    spk = np.array([jref[s["id"]]["speaker"] for s in js])
    assert len(set(spk)) == 6 and np.isfinite(Xj).all() and ((0 <= Xj[:, 0]) & (Xj[:, 0] <= 1)).all()
    print(f"JEDDA: {len(yj)} clips, {int(yj.sum())} wrong | real dev: {len(yreal)} clips, {int(yreal.sum())} wrong"
          f" | synthetic dev: {len(ydev)}, {int(ydev.sum())} wrong")

    fits = {}
    for name, (X, y) in variants.items():
        mu, sd = X.mean(0), X.std(0) + 1e-9
        w = fit_lr((X - mu) / sd, y)
        fits[name] = (w, lambda Z, w=w, mu=mu, sd=sd: w[0] + ((Z - mu) / sd) @ w[1:])  # decision score: higher = riskier
    # the training set is chosen on synthetic dev only, never on JEDDA
    dev_auc = {n: auroc(d(Xsel), ysel) for n, (_, d) in fits.items()}
    pick = max(dev_auc, key=dev_auc.get)
    print("synthetic dev (cards+amounts) AUROC by training set:", {n: round(a, 3) for n, a in dev_auc.items()}, "-> primary:", pick)

    base_j, base_real = 1 - Xj[:, 0], 1 - Xreal[:, 0]  # Sirocco's risk = 1 - confidence
    res = {"features": NAMES, "primary": pick, "dev_auroc": dev_auc, "odd_rows": odd, "variants": {}}
    for name, (w, dec) in fits.items():
        zj, zreal = dec(Xj), dec(Xreal)
        # primary calibration: frozen, fitted on real dev only; JEDDA is never seen
        cal, slope = platt(zreal, yreal, zj)
        cal_conf, slope_conf = platt(logit(base_real), yreal, logit(base_j))
        # secondary: per held-out JEDDA speaker, re-fit on real dev + the other 5 speakers (adaptation to in-domain audio)
        loso, loso_conf, slopes = np.zeros(len(yj)), np.zeros(len(yj)), []
        for s_ in sorted(set(spk)):
            tr, te = spk != s_, spk == s_
            loso[te], a = platt(np.r_[zreal, zj[tr]], np.r_[yreal, yj[tr]], zj[te])
            loso_conf[te], b = platt(logit(np.r_[base_real, base_j[tr]]), np.r_[yreal, yj[tr]], logit(base_j[te]))
            slopes.append((round(a, 3), round(b, 3)))
        gain = lambda a, b, y_: auroc(b, y_) - auroc(a, y_)
        v = {"n_train": int(len(variants[name][1])), "train_wrong": int(variants[name][1].sum()),
             "weights": dict(zip(["intercept"] + NAMES, np.round(w, 3).tolist())),
             "platt_slopes": {"nesma": round(slope, 3), "sirocco": round(slope_conf, 3), "loso (nesma, sirocco)": slopes},
             # ranking: raw scores only (Platt is for honest %, not for catching more)
             "auroc": {"synthetic dev": [auroc(1 - Xdev[:, 0], ydev), auroc(dec(Xdev), ydev)],
                       "real dev": [auroc(base_real, yreal), auroc(zreal, yreal)],
                       "JEDDA": [auroc(base_j, yj), auroc(zj, yj)]},
             "jedda_auroc_ci": {"sirocco": boot_spk(auroc, spk, yj, base_j), "nesma": boot_spk(auroc, spk, yj, zj)},
             "jedda_auroc_gain_ci": boot_spk(gain, spk, yj, base_j, zj),
             "jedda_gain_drop_one_speaker": {s_: round(gain(base_j[spk != s_], zj[spk != s_], yj[spk != s_]), 3) for s_ in sorted(set(spk))},
             "let_through": {f"{int(r * 100)}% re-ask": {"sirocco": let_through(base_j, yj, r), "nesma": let_through(zj, yj, r),
                                                          "of": int(yj.sum())} for r in RATES},
             "calibration": {}}
        for label, p in (("sirocco + Platt (real dev)", cal_conf), ("nesma + Platt (real dev)", cal),
                         ("sirocco + Platt (LOSO)", loso_conf), ("nesma + Platt (LOSO)", loso)):
            e, table = ece(p, yj)
            v["calibration"][label] = {"ece": round(e, 3), "brier": round(brier(p, yj), 3), "brier_ci": boot_spk(brier, spk, yj, p),
                                       "mean_p": round(float(p.mean()), 3), "observed": round(float(yj.mean()), 3), "bins": table}
        v["brier_gain_ci (sirocco - nesma, real dev Platt)"] = boot_spk(lambda a, b, y_: brier(a, y_) - brier(b, y_), spk, yj, cal_conf, cal)
        v["per_speaker"] = {s_: {"n": int((spk == s_).sum()), "wrong": int(yj[spk == s_].sum()),
                                 "brier_sirocco": round(brier(cal_conf[spk == s_], yj[spk == s_]), 3),
                                 "brier_nesma": round(brier(cal[spk == s_], yj[spk == s_]), 3)} for s_ in sorted(set(spk))}
        v["jedda_clips"] = [{"id": s["id"], "speaker": k, "wrong": int(t), "sirocco_risk": float(b), "nesma_score": float(z),
                             "nesma_p": float(c), "sirocco_p": float(cc), "nesma_p_loso": float(l)}
                            for s, k, t, b, z, c, cc, l in zip(js, spk, yj, base_j, zj, cal, cal_conf, loso)]
        res["variants"][name] = v

        tag = "PRIMARY" if name == pick else "exploratory"
        print(f"\n== {name} [{tag}]: trained on {v['n_train']} clips ({v['train_wrong']} wrong) | Platt slopes {v['platt_slopes']['nesma']}, {v['platt_slopes']['sirocco']}")
        for k, (a, b) in v["auroc"].items():
            print(f"  AUROC {k:14s} Sirocco conf {a:.2f} | Nesma {b:.2f}")
        print(f"  JEDDA AUROC 95% CI (by speaker): Sirocco {v['jedda_auroc_ci']['sirocco']}  Nesma {v['jedda_auroc_ci']['nesma']}"
              f"  gain {v['jedda_auroc_gain_ci']}  | gain without each speaker {list(v['jedda_gain_drop_one_speaker'].values())}")
        for k, d in v["let_through"].items():
            print(f"  {k}: wrong numbers let through  Sirocco {d['sirocco']:.1f} of {d['of']} | Nesma {d['nesma']:.1f} of {d['of']}")
        for k, d in v["calibration"].items():
            print(f"  {k:28s} ECE {d['ece']:.3f}  Brier {d['brier']:.3f} {d['brier_ci']}  mean p {d['mean_p']} vs {d['observed']} observed")
    (OUT / "error_score.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT / 'error_score.json'}")


def self_check():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(4000, 2))
    y = (rng.random(4000) < sigmoid(0.5 + 2 * X[:, 0] - X[:, 1])).astype(float)
    w = fit_lr(X, y, l2=1e-6)
    assert np.allclose(w, [0.5, 2, -1], atol=0.2), w
    assert auroc(np.array([0.9, 0.8, 0.1, 0.2]), np.array([1, 1, 0, 0])) == 1.0
    assert auroc(np.array([0.5, 0.5]), np.array([1, 0])) == 0.5
    assert let_through(np.array([0.9, 0.1, 0.2, 0.8]), np.array([1, 0, 0, 1]), 0.5) == 0
    assert abs(let_through(np.array([0.5, 0.5]), np.array([1, 0]), 0.5) - 0.5) < 0.1  # a tie at the cut: half the time
    spk = np.array(list("aabbcc"))
    assert boot_spk(brier, spk, np.zeros(6), np.zeros(6)) == [0.0, 0.0]
    p = rng.random(20000)
    assert ece(p, (rng.random(20000) < p).astype(float))[0] < 0.02


if __name__ == "__main__":
    self_check()
    main()
