"""Stage 29 - final DDPG analysis for the article (NO training, NO simulator).

Reads only recorded data (read-only):
  base  : logs/stage24c_ddpg_pilot/runs/pilot_ddpg_base_seed0   (Stage 24D, 107 episodes)
  uvf   : logs/stage24c_ddpg_pilot/runs/pilot_ddpg_uvf_seed0    (Stage 27, 200 episodes)
  ref   : logs/stage24c_ddpg_pilot/uvf_reference/uvf_classic.*  (UVF classic, same 20 scenarios, v2)
  long  : logs/ddpg_base/stage7_base_seed0 (Stage 7, v1, 2,000 episodes) and logs/stage21/runs/* (BC16)
          -> only to illustrate possible long-run behaviours and to stress-test projection models
Writes analysis/stage29/{results,figures}. Hypothetical scenarios are rule-based, labelled and dashed.

Usage (from academic_ai/): python analysis/stage29/stage29_analyze.py
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import binom, binomtest

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "logs" / "stage24c_ddpg_pilot"
ARMS = {"base": P / "runs" / "pilot_ddpg_base_seed0", "uvf": P / "runs" / "pilot_ddpg_uvf_seed0"}
REF = P / "uvf_reference" / "uvf_classic.json"
S7 = ROOT / "logs" / "ddpg_base" / "stage7_base_seed0"
S21 = ROOT / "logs" / "stage21" / "runs"
OUT = ROOT / "analysis" / "stage29" / "results"
FIG = ROOT / "analysis" / "stage29" / "figures"
Q_BOUND = {"base": 11.98494, "uvf": 109.0}
LAST_EP = {"base": 107, "uvf": 200}
HALF, BALL_R = 0.0375, 0.0215
COL = {"base": "#eb6834", "uvf": "#1baf7a", "classic": "#2a78d6", "s7": "#6250d6", "hyp": "#52514e"}
LAB = {"base": "DDPG base (Etapa 24D, seed 0)", "uvf": "DDPG + UVF Eq. 2 (Etapa 27, seed 0)"}
HYP = "CENÁRIO HIPOTÉTICO — NÃO EXECUTADO"
SOURCES: list[tuple[str, str, int]] = []


def sha256(p: Path) -> str:
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    SOURCES.append((str(p.relative_to(ROOT)).replace("\\", "/"), h, p.stat().st_size))
    return h


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(a: pd.Series, b: pd.Series) -> dict:
    """Exact McNemar on paired per-scenario outcomes (True = contact)."""
    j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    only_a, only_b = int((j.a & ~j.b).sum()), int((~j.a & j.b).sum())
    p = binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return dict(n=len(j), only_first=only_a, only_second=only_b, p_exact=float(p))


def clearance(r) -> float:
    dx, dy = r.target_x - r.robot_x, r.target_y - r.robot_y
    c, s = math.cos(-r.robot_orientation), math.sin(-r.robot_orientation)
    lx, ly = c * dx - s * dy, s * dx + c * dy
    return math.hypot(lx - max(-HALF, min(HALF, lx)), ly - max(-HALF, min(HALF, ly))) - BALL_R


# ----------------------------------------------------------------------- load
def load_arm(d: Path) -> dict:
    sha256(d / "summary.json")
    sha256(d / "episodes.csv")
    sha256(d / "experiment_profile.snapshot.json")
    for m in sorted((d / "checkpoints").glob("*.pt")):
        sha256(m)
    ep = pd.read_csv(d / "episodes.csv")
    evals, per_scen = [], []
    for p in sorted((d / "evaluations").glob("episode_*.json")):
        sha256(p)
        sha256(p.with_suffix(".csv"))
        js = json.loads(p.read_text(encoding="utf-8"))
        tr = pd.read_csv(p.with_suffix(".csv"))
        clr = tr.groupby("scenario_id").apply(lambda g: min(clearance(r) for r in g.itertuples()), include_groups=False)
        for e in js["episodes"]:
            per_scen.append(dict(after_episode=js["after_episode"], scenario_id=e["scenario_id"], category=e["category"],
                                 contact=bool(e["success"]), termination=e["termination_reason"], steps=e["steps"],
                                 clearance_m=float(clr.get(e["scenario_id"], np.nan))))
    ps = pd.DataFrame(per_scen)
    for a, g in ps.groupby("after_episode"):
        k, n = int(g.contact.sum()), len(g)
        lo, hi = wilson(k, n)
        evals.append(dict(after_episode=int(a), n=n, contact=k, contact_lo=lo, contact_hi=hi,
                          obstacle=int((g.termination == "collision").sum()),
                          wall=int(g.termination.isin(["wall_collision", "out_of_bounds"]).sum()),
                          timeout=int((g.termination == "time_limit").sum()),
                          steps_to_contact_mean=float(g[g.contact].steps.mean()) if k else np.nan,
                          steps_to_contact_median=float(g[g.contact].steps.median()) if k else np.nan,
                          clearance_le_5cm=int((g.clearance_m <= 0.05).sum())))
    return dict(ep=ep, ev=pd.DataFrame(evals).sort_values("after_episode"), ps=ps,
                summary=json.loads((d / "summary.json").read_text(encoding="utf-8")))


def training_blocks(ep: pd.DataFrame, size: int = 20) -> pd.DataFrame:
    rows = []
    for b, g in ep.groupby(ep.episode // size):
        k, n = int(g.success.sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append(dict(first=int(g.episode.min()), last=int(g.episode.max()), n=n, contact=k, contact_lo=lo,
                         contact_hi=hi, obstacle=int((g.termination_reason == "collision").sum()),
                         wall=int(g.termination_reason.isin(["wall_collision", "out_of_bounds"]).sum()),
                         timeout=int((g.termination_reason == "time_limit").sum()), steps_mean=g.steps.mean(),
                         q_mean=g.mean_q.mean(), critic_loss=g.mean_critic_loss.mean(), actor_loss=g.mean_actor_loss.mean(),
                         return_mean=g.total_reward.mean()))
    return pd.DataFrame(rows)


# ----------------------------------------------------------- backtests
def logistic_fit(x, y, w=None):
    w = np.ones_like(y, dtype=float) if w is None else w
    xm, xs = x.mean(), x.std() or 1.0
    z = (x - xm) / xs

    def nll(b):
        eta = b[0] + b[1] * z
        return np.sum(w * (np.logaddexp(0, eta) - y * eta)) + 1e-3 * np.sum(b ** 2)

    b = minimize(nll, np.zeros(2), method="BFGS").x
    return lambda xn: 1 / (1 + np.exp(-(b[0] + b[1] * (np.asarray(xn, float) - xm) / xs)))


def models_from(x: np.ndarray, y: np.ndarray, w: np.ndarray, last_n: int):
    lin = logistic_fit(x.astype(float), y, w)
    lg = logistic_fit(np.log1p(x.astype(float)), y, w)
    persist = float(np.average(y[-last_n:], weights=w[-last_n:]))
    cum = float(np.average(y, weights=w))
    return {"persistência": lambda e: np.full(len(np.atleast_1d(e)), persist),
            "média acumulada": lambda e: np.full(len(np.atleast_1d(e)), cum),
            "logit linear": lambda e: lin(e),
            "logit log-episódio": lambda e: lg(np.log1p(np.asarray(e, float)))}


def backtest_training(name: str, ep: pd.DataFrame, origins, block: int):
    rows = []
    e, y = ep.episode.to_numpy(), ep.success.astype(float).to_numpy()
    for k in origins:
        later = np.arange(k, len(e))
        blocks = [later[i:i + block] for i in range(0, len(later), block) if len(later[i:i + block]) == block]
        if not blocks:
            continue
        for mname, f in models_from(e[:k], y[:k], np.ones(k), min(20, k)).items():
            errs, cov = [], []
            for b in blocks:
                pr, ob = float(np.mean(f(e[b]))), float(y[b].mean())
                lo, hi = binom.ppf([0.05, 0.95], block, min(max(pr, 1e-9), 1 - 1e-9)) / block
                errs.append(abs(pr - ob))
                cov.append(lo <= ob <= hi)
            rows.append(dict(series=name, target="contato no treino", origin=k, model=mname, blocks=len(blocks),
                             mae_pp=100 * float(np.mean(errs)), coverage90=float(np.mean(cov))))
    return rows


def backtest_evals(name: str, ev: pd.DataFrame, origins):
    rows, curves = [], []
    x = ev.after_episode.to_numpy()
    for k in origins:
        fit = x <= k
        if fit.sum() < 3 or (~fit).sum() == 0:
            continue
        # binomial data expanded as weights: successes and failures
        xs = np.r_[x[fit], x[fit]]
        ys = np.r_[np.ones(fit.sum()), np.zeros(fit.sum())]
        ws = np.r_[ev.contact.to_numpy()[fit], (ev.n - ev.contact).to_numpy()[fit]].astype(float)
        last = ev[fit].tail(1)
        ms = models_from(xs, ys, ws, 1)
        ms["persistência"] = (lambda v: (lambda e: np.full(len(np.atleast_1d(e)), v)))(float(last.contact.iloc[0] / last.n.iloc[0]))
        for mname, f in ms.items():
            pr = f(x[~fit])
            ob = (ev.contact / ev.n).to_numpy()[~fit]
            lo = binom.ppf(0.05, 20, np.clip(pr, 1e-9, 1 - 1e-9)) / 20
            hi = binom.ppf(0.95, 20, np.clip(pr, 1e-9, 1 - 1e-9)) / 20
            rows.append(dict(series=name, target="contato determinístico", origin=k, model=mname, points=int((~fit).sum()),
                             mae_pp=100 * float(np.mean(np.abs(pr - ob))),
                             coverage90=float(np.mean((ob >= lo) & (ob <= hi)))))
            for xe, p_, o_ in zip(x[~fit], pr, ob):
                curves.append(dict(series=name, origin=k, model=mname, after_episode=int(xe), predicted=float(p_),
                                   observed=float(o_)))
    return rows, curves


# ------------------------------------------------------------- scenarios
def scenario_curves(ev: pd.DataFrame, last_ep: int, peak_ep: int | None):
    """Rule-based hypothetical continuations of the deterministic contact rate (no fitting of uncertainty)."""
    horizon = np.arange(last_ep, 2001, 20)
    rate = (ev.contact / ev.n).to_numpy()
    x = ev.after_episode.to_numpy()
    out = {}
    start = peak_ep if peak_ep is not None else x[1]
    sel = x >= start
    slope, intercept = np.polyfit(x[sel], rate[sel], 1)
    out["A"] = dict(rule=f"persistência da degradação: reta de mínimos quadrados sobre as avaliações >= ep. {start} "
                         f"(inclinação {slope * 1000:.3f} por 1.000 ep.), limitada a [0, 1]",
                    x=horizon, y=np.clip(intercept + slope * horizon, 0, 1))
    tail = rate[-3:]
    out["B"] = dict(rule=f"estabilização baixa: média das 3 últimas avaliações reais ({tail.mean():.3f}) mantida",
                    x=horizon, y=np.full(len(horizon), tail.mean()))
    return out


# ------------------------------------------------------------------- main
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    arms = {k: load_arm(v) for k, v in ARMS.items()}
    sha256(REF)
    sha256(REF.with_suffix(".csv"))
    ref = json.loads(REF.read_text(encoding="utf-8"))
    ref_ps = pd.DataFrame([dict(scenario_id=e["scenario_id"], category=e["category"], contact=bool(e["success"]),
                                termination=e["termination_reason"], steps=e["steps"]) for e in ref["episodes"]])
    res: dict = {"note": "one seed per arm; all comparisons are within-seed and descriptive"}

    # ---- evaluations and training tables
    for k, a in arms.items():
        a["ev"].to_csv(OUT / f"evaluations_{k}.csv", index=False)
        a["ps"].to_csv(OUT / f"evaluations_per_scenario_{k}.csv", index=False)
        tb = training_blocks(a["ep"])
        tb.to_csv(OUT / f"training_blocks_{k}.csv", index=False)
        ev = a["ev"]
        best = ev.sort_values(["contact", "obstacle", "after_episode"], ascending=[False, True, True]).iloc[0]
        final = ev.iloc[-1]
        res[k] = dict(status=a["summary"]["status"], episodes=len(a["ep"]),
                      environment_steps=int(a["ep"].total_environment_steps.iloc[-1]),
                      updates=int(a["ep"].total_update_steps.iloc[-1]),
                      training=dict(contact=int(a["ep"].success.sum()),
                                    obstacle=int((a["ep"].termination_reason == "collision").sum()),
                                    wall=int(a["ep"].termination_reason.isin(["wall_collision", "out_of_bounds"]).sum()),
                                    timeout=int((a["ep"].termination_reason == "time_limit").sum())),
                      best_checkpoint=dict(episode=int(best.after_episode), contact=int(best.contact),
                                           ci95=[best.contact_lo, best.contact_hi]),
                      final_checkpoint=dict(episode=int(final.after_episode), contact=int(final.contact),
                                            ci95=[final.contact_lo, final.contact_hi]),
                      q=dict(last20=float(a["ep"].mean_q.tail(20).mean()), max=float(a["ep"].mean_q.max()),
                             bound=Q_BOUND[k]),
                      critic_loss=dict(first20=float(a["ep"].mean_critic_loss.head(20).mean()),
                                       last20=float(a["ep"].mean_critic_loss.tail(20).mean())),
                      anomalies=int(a["ep"].numerical_anomalies.sum()), guard=a["summary"]["guard"]["events"])

    # ---- common episodes 0-100: paired per scenario
    common = sorted(set(arms["base"]["ev"].after_episode) & set(arms["uvf"]["ev"].after_episode))
    paired = []
    for e in common:
        b = arms["base"]["ps"].query("after_episode == @e").set_index("scenario_id").contact
        u = arms["uvf"]["ps"].query("after_episode == @e").set_index("scenario_id").contact
        paired.append(dict(after_episode=e, base_contact=int(b.sum()), uvf_contact=int(u.sum()),
                           **{f"mcnemar_{kk}": vv for kk, vv in mcnemar(u, b).items()}))
    res["common_0_100"] = paired
    tb_b, tb_u = training_blocks(arms["base"]["ep"]), training_blocks(arms["uvf"]["ep"])
    first100 = dict(base=int(arms["base"]["ep"].query("episode < 100").success.sum()),
                    uvf=int(arms["uvf"]["ep"].query("episode < 100").success.sum()))
    res["training_contact_first_100"] = dict(first100, base_ci=wilson(first100["base"], 100),
                                             uvf_ci=wilson(first100["uvf"], 100))
    # ---- versus UVF classic (paired by scenario)
    ref_c = ref_ps.set_index("scenario_id").contact
    vs = []
    for k in ("base", "uvf"):
        for label, epi in (("melhor", res[k]["best_checkpoint"]["episode"]), ("final", res[k]["final_checkpoint"]["episode"])):
            s = arms[k]["ps"].query("after_episode == @epi").set_index("scenario_id").contact
            vs.append(dict(arm=k, checkpoint=label, episode=epi, contact=int(s.sum()),
                           **{f"mcnemar_{kk}": vv for kk, vv in mcnemar(ref_c, s).items()}))
    res["vs_uvf_classic"] = dict(classic_contact=int(ref_c.sum()), classic_steps_mean=float(ref_ps[ref_ps.contact].steps.mean()),
                                 comparisons=vs)
    # ---- degradation: per-scenario raster statistics for UVF
    ps_u = arms["uvf"]["ps"]
    piv = ps_u.pivot(index="scenario_id", columns="after_episode", values="contact")
    piv.to_csv(OUT / "uvf_per_scenario_contact_matrix.csv")
    peak = res["uvf"]["best_checkpoint"]["episode"]
    solved_peak = set(piv.index[piv[peak]])
    solved_final = set(piv.index[piv[200]])
    after_peak = piv.loc[:, [c for c in piv.columns if c > peak]]
    res["uvf_degradation"] = dict(
        scenarios_ever_solved=int(piv.any(axis=1).sum()), solved_at_peak=len(solved_peak), solved_at_final=len(solved_final),
        solved_peak_lost_final=len(solved_peak - solved_final), solved_final_not_at_peak=len(solved_final - solved_peak),
        always_solved_after_first_success=int(sum(bool(r.loc[r.idxmax():].all()) for _, r in piv.iterrows() if r.any())),
        mean_contact_after_peak=float(after_peak.to_numpy().mean()),
        by_category={c: dict(zip(piv.columns.astype(str), piv.loc[ps_u.query("category == @c").scenario_id.unique()].sum().astype(int).tolist()))
                     for c in sorted(ps_u.category.unique())},
        mcnemar_peak_vs_final=mcnemar(piv[peak], piv[200]),
        training_contact_per_block=tb_u[["first", "last", "contact"]].to_dict("records"))
    # ---- selection effect of the best checkpoint
    rates = arms["uvf"]["ev"].query("after_episode >= 20")
    pbar = float(rates.contact.sum() / rates.n.sum())
    m = len(rates)
    p_single = float(binom.sf(15, 20, pbar))
    res["selection_effect"] = dict(
        evaluations_considered=m, pooled_rate_ep20_200=pbar,
        best=res["uvf"]["best_checkpoint"], final=res["uvf"]["final_checkpoint"],
        p_at_least_16_single_if_stationary=p_single, p_max_at_least_16_of_m_if_stationary=1 - (1 - p_single) ** m,
        interpretation="the 16/20 peak is unlikely under a stationary-policy binomial model (illustrative, assumes "
                       "independence), i.e. the series is non-stationary (learning then degradation); but the selected "
                       "checkpoint is chosen and evaluated on the SAME 20 development scenarios, so 16/20 is an "
                       "optimistic estimate with no held-out confirmation")

    # ---- backtests
    bt, curves = [], []
    bt += backtest_training("Etapa 27 UVF (treino)", arms["uvf"]["ep"], (40, 60, 100, 140), 20)
    bt += backtest_training("Etapa 24D base (treino)", arms["base"]["ep"], (40, 60), 20)
    r_, c_ = backtest_evals("Etapa 27 UVF (avaliações)", arms["uvf"]["ev"], (40, 60, 100))
    bt += r_
    curves += c_
    s7 = pd.read_csv(S7 / "episodes.csv")
    sha256(S7 / "episodes.csv")
    bt += backtest_training("Etapa 7 base v1 (treino)", s7, (107, 200, 300, 500), 100)
    s21 = []
    for d in sorted(S21.glob("*_seed*")):
        e = pd.read_csv(d / "episodes.csv")
        sha256(d / "episodes.csv")
        s21.append((d.name, e))
        bt += backtest_training(f"Etapa 21 {d.name} BC16 (treino)", e, (40, 60), 20)
    btdf = pd.DataFrame(bt)
    btdf.to_csv(OUT / "backtest.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / "backtest_eval_curves.csv", index=False)
    best_by = btdf.groupby(["series", "target", "origin"]).agg(best_mae_pp=("mae_pp", "min"),
                                                               worst_mae_pp=("mae_pp", "max"),
                                                               best_coverage=("coverage90", "max")).reset_index()
    best_by.to_csv(OUT / "backtest_summary.csv", index=False)
    feasible = bool((best_by.best_mae_pp <= 10).all() and (best_by.best_coverage >= 0.5).all())
    res["projection"] = dict(rule="FORECAST_FEASIBLE_WITH_LIMITATIONS only if, in every backtest origin, the best "
                                  "model has MAE <= 10 p.p. and 90% coverage >= 50%; otherwise EXPLORATORY_SCENARIOS_ONLY",
                             classification="FORECAST_FEASIBLE_WITH_LIMITATIONS" if feasible else "EXPLORATORY_SCENARIOS_ONLY",
                             summary=best_by.to_dict("records"))
    # ---- hypothetical scenarios (rule based)
    scen = {k: scenario_curves(arms[k]["ev"], int(arms[k]["ev"].after_episode.max()),
                               res["uvf"]["best_checkpoint"]["episode"] if k == "uvf" else None) for k in arms}
    res["scenarios"] = {k: {s: dict(rule=v["rule"], value_at_2000=float(v["y"][-1])) for s, v in d.items()} for k, d in scen.items()}
    res["scenarios_note"] = ("A and B are deterministic rules applied to real evaluations; no probability or interval is "
                             "attached. C (later recovery) and D (new oscillations/collapses) have no calibrated basis in "
                             "these runs and are described qualitatively only, with long-run examples from other protocols.")
    # long-run behaviours observed in other protocols (illustration only)
    s7ev = []
    for p in sorted((S7 / "evaluations").glob("episode_*.json")):
        sha256(p)
        js = json.loads(p.read_text(encoding="utf-8"))
        s7ev.append(dict(after_episode=js["after_episode"], contact=sum(e["success"] for e in js["episodes"]),
                         n=len(js["episodes"])))
    s7ev = pd.DataFrame(s7ev)
    s7_blocks = training_blocks(s7, 100)
    res["long_run_examples"] = dict(
        stage7_eval=s7ev.to_dict("records"),
        stage7_training_contact_per_100=s7_blocks[["first", "contact"]].to_dict("records"),
        stage21_bc16_episodes=[dict(run=n, episodes=len(e), contact_first_20=int(e.head(20).success.sum()),
                                    contact_last_20=int(e.tail(20).success.sum())) for n, e in s21])
    (OUT / "stage29_results.json").write_text(json.dumps(res, indent=1, default=float, ensure_ascii=False), encoding="utf-8")
    figures(arms, ref, ref_ps, tb_b, tb_u, piv, scen, s7, s7ev, btdf, pd.DataFrame(curves))
    src = pd.DataFrame(sorted(set(SOURCES)), columns=["path", "sha256", "bytes"])
    src.to_csv(OUT / "source_inventory.csv", index=False)
    print(json.dumps(dict(projection=res["projection"]["classification"], uvf=res["uvf"]["best_checkpoint"],
                          uvf_final=res["uvf"]["final_checkpoint"], sources=len(src)), indent=1, default=float))


# ------------------------------------------------------------------ figures
def figures(arms, ref, ref_ps, tb_b, tb_u, piv, scen, s7, s7ev, btdf, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e5e0", "axes.axisbelow": True, "legend.frameon": False,
                         "svg.hashsalt": "stage29", "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.titlelocation": "left"})
    W = 7.16
    ref_rate = ref["aggregate"]["success_rate"]

    def save(fig, name):
        for ext in ("png", "svg", "pdf"):
            fig.savefig(FIG / f"{name}.{ext}", dpi=300 if ext == "png" else None,
                        metadata={"png": None, "svg": {"Date": None}, "pdf": {"CreationDate": None}}[ext])
        plt.close(fig)

    def eval_line(ax, k, xmax=None):
        ev = arms[k]["ev"] if xmax is None else arms[k]["ev"].query("after_episode <= @xmax")
        y = 100 * ev.contact / ev.n
        ax.errorbar(ev.after_episode, y, yerr=[y - 100 * ev.contact_lo, 100 * ev.contact_hi - y], color=COL[k], marker="o",
                    ms=4.5, lw=1.6, capsize=2.5, elinewidth=0.8, label=LAB[k])

    def foot(fig, text):
        fig.text(0.01, 0.005, text, fontsize=6.2, color="#52514e", ha="left", va="bottom", wrap=True)

    # 1 common episodes
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.8))
    ax = axes[0]
    ax.axhline(100 * ref_rate, color=COL["classic"], ls=(0, (4, 2)), lw=1.2, label="UVF clássico (19/20), mesmos cenários")
    for k in ("base", "uvf"):
        eval_line(ax, k, 100)
    ax.set(title="(a) avaliação determinística (n = 20)", xlabel="episódio de treino (checkpoint)",
           ylabel="contato (%)", ylim=(-3, 103), xlim=(-5, 105))
    ax.legend(fontsize=6.0, loc="upper left", bbox_to_anchor=(0, 0.93))
    ax = axes[1]
    for k, tb in (("base", tb_b), ("uvf", tb_u)):
        t = tb.query("last < 100")
        mid = (t["first"] + t["last"]) / 2
        y = 100 * t.contact / t.n
        ax.errorbar(mid, y, yerr=[y - 100 * t.contact_lo, 100 * t.contact_hi - y], color=COL[k], marker="s", ms=4,
                    lw=1.6, capsize=2.5, elinewidth=0.8, label=LAB[k])
    ax.set(title="(b) treino com exploração (blocos de 20)", xlabel="episódio de treino",
           ylabel="contato (%)", ylim=(-3, 103))
    foot(fig, "Barras: IC de Wilson 95% (binomial, por avaliação/bloco). Uma seed por braço; pesos iniciais e cenários de treino "
              "idênticos. FIRASim original, colisão v2. Fonte: logs/stage24c_ddpg_pilot/runs/*.")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "s29_fig1_common_episodes")

    # 2 UVF until 200 + 3 degradation raster
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    ax.axhline(100 * ref_rate, color=COL["classic"], ls=(0, (4, 2)), lw=1.2, label="UVF clássico (19/20)")
    eval_line(ax, "uvf")
    t = tb_u
    ax.step(np.r_[t["first"], 200], np.r_[100 * t.contact / t.n, 100 * t.contact.iloc[-1] / t.n.iloc[-1]], where="post",
            color=COL["uvf"], lw=1, ls="-", alpha=0.6, label="contato no treino (blocos de 20)")
    ax.axvline(200, color="#0b0b0b", lw=0.8)
    ax.text(198, 3, "último ep.\nexecutado", ha="right", fontsize=6.2)
    ax.set(title="(a) DDPG + UVF Eq. 2: evolução real", xlabel="episódio de treino", ylabel="contato (%)",
           ylim=(-3, 103), xlim=(-5, 210))
    ax.legend(fontsize=6.0, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax = axes[1]
    order = piv.index.tolist()
    ax.imshow(piv.loc[order].to_numpy().astype(float), aspect="auto", cmap=matplotlib.colors.ListedColormap(["#f0efec", "#008300"]),
              interpolation="nearest")
    ax.set_xticks(range(len(piv.columns)), [str(c) for c in piv.columns], fontsize=6.5)
    ax.set_yticks(range(len(order)), [s.replace("s20b-pilot-dev-", "") for s in order], fontsize=5.6)
    ax.set(title="(b) contato por cenário (verde)", xlabel="checkpoint (episódio)")
    ax.grid(False)
    foot(fig, "(b) cada linha é um cenário fixo de dev20, avaliado sem ruído em cada checkpoint da mesma seed (medições pareadas, "
              "não independentes). Fonte: evaluations/episode_*.json da Etapa 27.")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, "s29_fig2_uvf_evolution_and_degradation")

    # 4 terminations
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.9), gridspec_kw={"width_ratios": [0.62, 1]}, sharey=True)
    cats = [("contact", "contato", "#008300", None), ("wall", "parede/fora", "#eda100", None),
            ("obstacle", "colisão adv.", "#e34948", None), ("timeout", "timeout", "#a3a29c", "////")]
    for ax, k in zip(axes, ("base", "uvf")):
        ev = arms[k]["ev"]
        bottom = np.zeros(len(ev))
        for key, lab, col, hatch in cats:
            v = 100 * ev[key].to_numpy() / ev.n.to_numpy()
            ax.bar(range(len(ev)), v, bottom=bottom, color=col, hatch=hatch, edgecolor="white", lw=0.7, label=lab)
            bottom += v
        ax.set_xticks(range(len(ev)), ev.after_episode.astype(str), fontsize=6.5)
        ax.set(title=f"({'ab'[k == 'uvf']}) {LAB[k]}", xlabel="checkpoint (episódio)", ylim=(0, 100))
    axes[0].set_ylabel("episódios de avaliação (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=7)
    foot(fig, "n = 20 cenários por barra. O base foi interrompido (parada operacional) após o ep. 107; seu último checkpoint "
              "avaliado é o ep. 100.")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    save(fig, "s29_fig3_terminations")

    # 5 vs UVF classic and efficiency
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.7), gridspec_kw={"width_ratios": [1, 1]})
    ax = axes[0]
    items = [("UVF clássico", ref_ps.contact.sum(), COL["classic"])]
    for k in ("base", "uvf"):
        ev = arms[k]["ev"]
        b = ev.sort_values(["contact", "obstacle", "after_episode"], ascending=[False, True, True]).iloc[0]
        f = ev.iloc[-1]
        items += [(f"{k} melhor\n(ep. {int(b.after_episode)})", b.contact, COL[k]), (f"{k} final\n(ep. {int(f.after_episode)})", f.contact, COL[k])]
    for i, (lab, c, col) in enumerate(items):
        lo, hi = wilson(int(c), 20)
        ax.bar(i, 100 * c / 20, color=col, alpha=0.95 if "final" not in lab else 0.55, edgecolor="white")
        ax.errorbar(i, 100 * c / 20, yerr=[[100 * c / 20 - 100 * lo], [100 * hi - 100 * c / 20]], color="#0b0b0b", capsize=3, lw=0.8)
        ax.text(i, 100 * c / 20 + 2, f"{int(c)}/20", ha="center", fontsize=6.5)
    ax.set_xticks(range(len(items)), [x[0] for x in items], fontsize=6.3)
    ax.set(title="(a) contato nos 20 cenários de dev20", ylabel="contato (%)", ylim=(0, 108))
    ax = axes[1]
    rng = np.random.default_rng(29)
    groups = [("UVF clássico", ref_ps[ref_ps.contact].steps, COL["classic"])]
    for k in ("base", "uvf"):
        ps = arms[k]["ps"]
        groups.append((f"{'base' if k == 'base' else 'UVF Eq. 2'}\n(todos os ckpts)", ps[ps.contact].steps, COL[k]))
    for i, (lab, s, col) in enumerate(groups):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(s)), s, s=10, color=col, alpha=0.8, lw=0)
        ax.plot([i - 0.25, i + 0.25], [s.median()] * 2, color="#0b0b0b", lw=1.4)
        ax.text(i, -25, f"n={len(s)}", ha="center", fontsize=6.3)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=6.5)
    ax.set(title="(b) passos até o contato (sucessos)", ylabel="decisões (×0,1 s)", ylim=(-40, 620))
    foot(fig, "(a) barras de erro: IC de Wilson 95%. 'melhor' = regra pré-registrada (maior contato), escolhido e medido nos "
              "MESMOS cenários (estimativa otimista). (b) traço = mediana; pontos de checkpoints da mesma seed não são independentes.")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "s29_fig4_vs_uvf_classic")

    # 6 Q and losses
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.2))
    for col, k in enumerate(("base", "uvf")):
        ep = arms[k]["ep"]
        axes[0, col].plot(ep.episode, ep.mean_q, color=COL[k], lw=1)
        axes[0, col].axhline(Q_BOUND[k], color="#0b0b0b", ls=":", lw=1)
        axes[0, col].text(ep.episode.max(), Q_BOUND[k], f" limite teórico {Q_BOUND[k]:g}".replace(".", ","), fontsize=6.3,
                          va="bottom", ha="right")
        axes[0, col].set(title=f"({'ab'[col]}) Q médio por episódio — {'base' if k == 'base' else 'UVF Eq. 2'}",
                         xlabel="episódio de treino", ylabel="Q")
        axes[1, col].plot(ep.episode, ep.mean_critic_loss, color=COL[k], lw=1)
        axes[1, col].set_yscale("log")
        axes[1, col].set(title=f"({'cd'[col]}) Critic loss (MSE)", xlabel="episódio de treino", ylabel="média por episódio (log)")
    foot(fig, "Recompensas diferentes: escalas de Q não comparáveis entre os braços (limites 11,98 e 109). Q = média do Critic nos "
              "batches de atualização. 0 anomalias numéricas; guarda nunca disparou.")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "s29_fig5_q_and_losses")

    # 7 hypothetical scenarios
    fig, axes = plt.subplots(1, 3, figsize=(W, 3.0), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    for ax, k in zip(axes[:2], ("uvf", "base")):
        ev = arms[k]["ev"]
        ax.plot(ev.after_episode, 100 * ev.contact / ev.n, color=COL[k], marker="o", ms=3.5, lw=1.6, label="medição real")
        for s, ls in (("A", (0, (5, 2))), ("B", (0, (2, 2)))):
            d = scen[k][s]
            ax.plot(d["x"], 100 * d["y"], color=COL["hyp"], ls=ls, lw=1.2, label=f"cenário {s} (regra)")
        last = int(ev.after_episode.max())
        ax.axvline(LAST_EP[k], color="#0b0b0b", lw=0.8)
        ax.text(LAST_EP[k] + 25, 97, f"último ep. executado: {LAST_EP[k]}", fontsize=6, va="top", rotation=90)
        ax.text(1150, 80, HYP.replace(" — ", "\n— "), ha="center", fontsize=6.6, color="#a01818", fontweight="bold")
        ax.set(title=f"({'ab'[k == 'base']}) {'DDPG + UVF Eq. 2 (27)' if k == 'uvf' else 'DDPG base (24D)'}",
               xlabel="episódio de treino", ylabel="contato determinístico (%)",
               ylim=(-3, 103), xlim=(-20, 2020))
        ax.legend(fontsize=6, loc="center right", bbox_to_anchor=(1, 0.5))
    ax = axes[2]
    ax.plot(s7ev.after_episode, 100 * s7ev.contact / s7ev.n, color=COL["s7"], marker="o", ms=3.5, lw=1.4,
            label="avaliação (n = 12)")
    b7 = training_blocks(s7, 100)
    ax.step(np.r_[b7["first"], 2000], np.r_[100 * b7.contact / b7.n, 100 * b7.contact.iloc[-1] / b7.n.iloc[-1]], where="post",
            color=COL["s7"], lw=1, alpha=0.6, label="treino (blocos de 100)")
    ax.set(title="(c) REAL, outro protocolo:\nEtapa 7 (base, v1)", xlabel="episódio de treino",
           ylim=(-3, 103))
    ax.legend(fontsize=6)
    foot(fig, "Linhas tracejadas cinza = cenários hipotéticos por regra determinística (A: reta de mínimos quadrados sobre as "
              "avaliações após o pico, limitada a 0-100%; B: média das 3 últimas avaliações). Sem probabilidade ou intervalo. "
              "C (recuperação) e D (novas oscilações) não têm base calibrada e não são desenhados. (c) não é continuação da seed 0 de 24D/27.")
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    save(fig, "s29_fig6_hypothetical_scenarios")

    # 8 retrospective validation
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    ev = arms["uvf"]["ev"]
    ax.plot(ev.after_episode, 100 * ev.contact / ev.n, color=COL["uvf"], marker="o", ms=4, lw=1.8, label="observado")
    for (k, mname), ls in zip([(60, "logit log-episódio"), (60, "logit linear"), (60, "persistência"), (100, "logit linear")],
                              [(0, (5, 2)), (0, (2, 2)), (0, (6, 2, 1, 2)), (0, (1, 1))]):
        c = curves.query("origin == @k and model == @mname")
        ax.plot(np.r_[k, c.after_episode], 100 * np.r_[ev.set_index("after_episode").loc[k, "contact"] / 20, c.predicted],
                color=COL["hyp"], ls=ls, lw=1.2, label=f"PREVISÃO {mname} (ajuste até ep. {k})")
    ax.set(title="(a) avaliações da Etapa 27: previsto × observado", xlabel="episódio de treino", ylabel="contato (%)",
           ylim=(-3, 103))
    ax.legend(fontsize=5.8, loc="upper right")
    ax = axes[1]
    s = btdf.groupby(["series", "origin"]).mae_pp.min().reset_index()
    s["series"] = s.series.where(~s.series.str.startswith("Etapa 21"), "Etapa 21 BC16 (mediana de 6)")
    s = s.groupby(["series", "origin"], sort=False).mae_pp.median().reset_index()
    labels = [f"{r.series.replace(' (treino)', ' treino').replace(' (avaliações)', ' aval.')}, K={r.origin}"
              for r in s.itertuples()]
    ax.barh(range(len(s)), s.mae_pp, color=[COL["uvf"] if "27" in x else COL["base"] if "24D" in x else COL["s7"] if "7" in x
                                             else "#8a8985" for x in s.series])
    ax.axvline(10, color="#0b0b0b", ls=":", lw=1)
    ax.text(10.5, len(s) - 0.5, "limite 10 p.p.", fontsize=6.2)
    ax.set_yticks(range(len(s)), labels, fontsize=6)
    ax.set(title="(b) MAE do melhor modelo", xlabel="MAE (p.p.)")
    foot(fig, "Validação retrospectiva: modelos ajustados até a origem K e comparados com o que a MESMA série fez depois. "
              "Tracejado cinza = previsão, nunca medição. Etapa 21 = BC16 (outra pergunta); Etapa 7 = colisão v1.")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "s29_fig7_retrospective_validation")


if __name__ == "__main__":
    main()
