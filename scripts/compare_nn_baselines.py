"""Pre-registered comparison of AINH vs neural harmonization (CUT, Dinsdale) and hybrids.

Implements the evaluation protocol fixed in docs/nn_baselines_experiment.md (NIH -> CheXpert,
ResNet-18, 3 seeds: 42/43/44, paired bootstrap with 1000 resamples and seed 0):
  - Architecture selection on CheXpert val (n = 5 000, 0.003 margin rule)
  - Primary paired bootstrap on CheXpert test (n = 10 000)
  - Secondary paired bootstrap on CheXpert expert test (n = 202)
  - Hypothesis checks H1 (vs AINH+aug), H2 (hybrids vs neural-only & AINH-main), H3 (domain acc)

    uv run python scripts/compare_nn_baselines.py

Writes results/tables/nn_baselines_bootstrap.{csv,md}.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from medharm.analysis.bootstrap import _auc, _mean_auc, label_names, macro_auc

ROOT = Path(__file__).resolve().parent.parent
SEEDS = (42, 43, 44)
SPLITS = (
    ("val_chexpert", "CheXpert val (n = 5 000)"),
    ("test_chexpert", "CheXpert test (n = 10 000)"),
    ("test_expert_chexpert", "CheXpert expert test (n = 202)"),
)

# Canonical method order & display names from docs/nn_baselines_experiment.md
METHOD_LABELS = {
    "raw": "raw",
    "hist_eq": "HistEq",
    "hist_match": "HistMatch",
    "ainh_main": "AINH-Main",
    "raw+aug": "raw + aug",
    "ainh+aug": "AINH + aug",
    "cut": "CUT",
    "dinsdale": "Dinsdale",
    "ainh+cut": "AINH -> CUT",
    "ainh+dinsdale": "AINH + Dinsdale",
}

# Simplicity rank for Section 4 selection rule (lower = simpler)
SIMPLICITY_RANK = {
    "raw": 0,
    "hist_eq": 1,
    "hist_match": 1,
    "ainh_main": 2,
    "raw+aug": 3,
    "ainh+aug": 4,
    "dinsdale": 5,
    "cut": 5,
    "ainh+dinsdale": 6,
    "ainh+cut": 6,
}


def pred_path(method: str, seed: int, split: str) -> Path:
    k = ROOT / "results" / "kaggle"
    if method == "raw":
        if split == "val_chexpert":
            return k / "nn-valpred/predictions" / f"baseline_nih2chexpert_raw_resnet18_s{seed}__{split}.npz"
        return k / "preds/predictions" / f"baseline_nih2chexpert_raw_resnet18_s{seed}__{split}.npz"
    if method == "hist_eq":
        if split == "val_chexpert":
            return k / "nn-valpred/predictions" / f"baseline_nih2chexpert_hist_eq_resnet18_s{seed}__{split}.npz"
        return k / "preds/predictions" / f"baseline_nih2chexpert_hist_eq_resnet18_s{seed}__{split}.npz"
    if method == "hist_match":
        if split == "val_chexpert":
            return k / "nn-valpred/predictions" / f"baseline_nih2chexpert_hist_match_resnet18_s{seed}__{split}.npz"
        return k / "preds/predictions" / f"baseline_nih2chexpert_hist_match_resnet18_s{seed}__{split}.npz"
    if method == "ainh_main":
        if split == "val_chexpert":
            return k / "nn-valpred/predictions" / f"ainh_nih2chexpert_ainh_table-main_resnet18_s{seed}__{split}.npz"
        return k / "preds/predictions" / f"ainh_nih2chexpert_ainh_table-main_resnet18_s{seed}__{split}.npz"
    if method == "raw+aug":
        if split == "val_chexpert":
            return k / "nn-valpred/predictions" / f"stage3_nih2chexpert_raw+aug_resnet18_s{seed}__{split}.npz"
        return k / f"stage3-aug/results/runs/stage3_nih2chexpert_raw+aug_resnet18_s{seed}/pred_{split}.npz"
    if method == "ainh+aug":
        if split == "val_chexpert":
            return (
                k
                / "nn-valpred/predictions"
                / f"stage3_nih2chexpert_ainh_table-main+aug_resnet18_s{seed}__{split}.npz"
            )
        return (
            k
            / f"stage3-ainhaug/results/runs/stage3_nih2chexpert_ainh_table-main+aug_resnet18_s{seed}/pred_{split}.npz"
        )
    if method == "cut":
        return k / "nn-cut/predictions" / f"baseline_nih2chexpert_raw_resnet18_s{seed}__{split}.npz"
    if method == "ainh+cut":
        return k / "nn-ainhcut/predictions" / f"ainh_nih2chexpert_ainh_table-main_resnet18_s{seed}__{split}.npz"
    if method == "dinsdale":
        return k / f"nn-unlearn/results/runs/nn_nih2chexpert_raw+unlearn_resnet18_s{seed}/pred_{split}.npz"
    if method == "ainh+dinsdale":
        return (
            k
            / f"nn-ainh-unlearn/results/runs/nn_nih2chexpert_ainh_table-main+unlearn_resnet18_s{seed}/pred_{split}.npz"
        )
    raise KeyError(method)


def load_split_scores(split: str) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Load all 10 methods x 3 seeds and verify identical target alignment across every file."""
    scores: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    ref_fp: np.ndarray | None = None
    ref_name: str = ""
    for method in METHOD_LABELS:
        runs = []
        for seed in SEEDS:
            p = pred_path(method, seed, split)
            if not p.exists():
                raise FileNotFoundError(f"missing prediction file: {p}")
            d = np.load(p)
            probs, targets = d["probs"], d["targets"]
            fp = np.nan_to_num(targets, nan=-1.0)
            if ref_fp is None:
                ref_fp, ref_name = fp, f"{method}/s{seed}"
            elif not np.array_equal(ref_fp, fp):
                raise ValueError(f"alignment mismatch on {split}: {method}/s{seed} != {ref_name}")
            runs.append((probs, targets))
        scores[method] = runs
    return scores


def _worker_draws(
    args: tuple[str, list[tuple[np.ndarray, np.ndarray]], int, int, int],
) -> tuple[str, np.ndarray]:
    name, rs, n, n_boot, seed = args
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        draws[b] = _mean_auc(rs, idx)
    return name, draws


def compute_bootstrap_draws(
    scores: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    n_boot: int = 1000,
    seed: int = 0,
    workers: int | None = None,
) -> dict[str, np.ndarray]:
    """Exact same draws as medharm.analysis.bootstrap.paired_bootstrap, parallelized across methods."""
    n = len(next(iter(scores.values()))[0][0])
    n_workers = workers or min(len(scores), os.cpu_count() or 1)
    tasks = [(name, rs, n, n_boot, seed) for name, rs in scores.items()]
    if n_workers <= 1 or n < 500:
        return {name: _worker_draws(t)[1] for (name, *_), t in zip(tasks, tasks)}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(_worker_draws, tasks))
    return dict(results)


def summarize_vs_ref(
    scores: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    draws: dict[str, np.ndarray],
    reference: str,
    alpha: float = 0.05,
) -> dict[str, dict[str, float]]:
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    ref_auc = _mean_auc(scores[reference])
    out = {}
    for name, rs in scores.items():
        seed_aucs = [macro_auc(p, t) for p, t in rs]
        auc = float(np.mean(seed_aucs))
        row: dict[str, float] = {
            "auc": auc,
            "seed_std": float(np.std(seed_aucs, ddof=1)) if len(seed_aucs) > 1 else 0.0,
            "n_seeds": len(rs),
            "lo": float(np.nanpercentile(draws[name], lo_q)),
            "hi": float(np.nanpercentile(draws[name], hi_q)),
        }
        if name != reference:
            diff = draws[name] - draws[reference]
            row |= {
                "delta": auc - ref_auc,
                "delta_lo": float(np.nanpercentile(diff, lo_q)),
                "delta_hi": float(np.nanpercentile(diff, hi_q)),
                "p_not_better": float(np.mean(diff <= 0)),
            }
        out[name] = row
    return out


def pair_diff(
    scores: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    draws: dict[str, np.ndarray],
    a: str,
    b: str,
    alpha: float = 0.05,
) -> dict[str, float]:
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    diff = draws[a] - draws[b]
    return {
        "a": a,
        "b": b,
        "auc_a": _mean_auc(scores[a]),
        "auc_b": _mean_auc(scores[b]),
        "delta": _mean_auc(scores[a]) - _mean_auc(scores[b]),
        "delta_lo": float(np.nanpercentile(diff, lo_q)),
        "delta_hi": float(np.nanpercentile(diff, hi_q)),
        "p_not_better": float(np.mean(diff <= 0)),
    }


def per_finding_aucs(runs: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    names = label_names()
    out = {}
    for j, lab in enumerate(names):
        vals = []
        for p, t in runs:
            known = ~np.isnan(t[:, j])
            vals.append(_auc(t[known, j], p[known, j]))
        out[lab] = float(np.mean(vals))
    return out


def summarize_unlearn_domain_acc() -> list[dict[str, float | str | int]]:
    rows = []
    specs = [
        ("Dinsdale", ROOT / "results/kaggle/nn-unlearn/results/runs", "nn_nih2chexpert_raw+unlearn_resnet18"),
        (
            "AINH + Dinsdale",
            ROOT / "results/kaggle/nn-ainh-unlearn/results/runs",
            "nn_nih2chexpert_ainh_table-main+unlearn_resnet18",
        ),
    ]
    for label, base, prefix in specs:
        for seed in SEEDS:
            hist = json.loads((base / f"{prefix}_s{seed}/history.json").read_text())
            best = max(hist, key=lambda h: h["val_auc"])
            min_dom = min(hist, key=lambda h: h["domain_acc"])
            rows.append(
                {
                    "method": label,
                    "seed": seed,
                    "ep1_domain_acc": hist[0]["domain_acc"],
                    "best_epoch": best["epoch"],
                    "best_ep_domain_acc": best["domain_acc"],
                    "best_ep_confusion": best["confusion"],
                    "min_domain_acc": min_dom["domain_acc"],
                    "min_domain_epoch": min_dom["epoch"],
                    "ep10_domain_acc": hist[-1]["domain_acc"],
                    "ep10_confusion": hist[-1]["confusion"],
                }
            )
    return rows


def cut_train_hours(log_path: Path) -> float | None:
    if not log_path.exists():
        return None
    m = re.search(r"done:\s*\d+\s*iterations in\s*([\d.]+)\s*h", log_path.read_text())
    return float(m.group(1)) if m else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/tables/nn_baselines_bootstrap")
    args = ap.parse_args()

    all_rows = []
    md: list[str] = [
        f"# Сравнение AINH с нейросетевой гармонизацией и гибридами "
        f"(NIH → CheXpert, ResNet-18, 3 seed'а, парный бутстреп {args.n_boot}, seed {args.seed})\n",
        "Протокол: [docs/nn_baselines_experiment.md](../../docs/nn_baselines_experiment.md).\n",
    ]

    split_scores: dict[str, dict[str, list[tuple[np.ndarray, np.ndarray]]]] = {}
    split_draws: dict[str, dict[str, np.ndarray]] = {}

    for split, title in SPLITS:
        print(f"Loading & bootstrapping {split} ...", flush=True)
        scores = load_split_scores(split)
        draws = compute_bootstrap_draws(scores, n_boot=args.n_boot, seed=args.seed)
        split_scores[split] = scores
        split_draws[split] = draws

        for ref in ("ainh+aug", "ainh_main", "raw"):
            res = summarize_vs_ref(scores, draws, reference=ref)
            for method, r in res.items():
                all_rows.append({"split": split, "reference": ref, "method": method, **r})

    # --- Section 1: Validation architecture selection (Protocol Section 4) ---
    val_res = summarize_vs_ref(split_scores["val_chexpert"], split_draws["val_chexpert"], reference="ainh+aug")
    best_val_method = max(val_res, key=lambda m: val_res[m]["auc"])
    best_val_auc = val_res[best_val_method]["auc"]
    within_margin = [m for m, r in val_res.items() if best_val_auc - r["auc"] <= 0.003]
    selected_method = min(within_margin, key=lambda m: (SIMPLICITY_RANK[m], -val_res[m]["auc"]))

    md += [
        "## 1. Выбор итоговой архитектуры на валидации CheXpert (n = 5 000)\n",
        f"Правило раздела 4 протокола: выбирается самая простая архитектура в пределах 0.003 macro-AUC от лучшей.\n",
        f"- Лучший на валидации: **{METHOD_LABELS[best_val_method]}** ({best_val_auc:.4f})",
        f"- В пределах 0.003 от лучшего: {', '.join(METHOD_LABELS[m] for m in sorted(within_margin, key=lambda x: -val_res[x]['auc']))}",
        f"- **Выбранная по протоколу архитектура: {METHOD_LABELS[selected_method]}**\n",
        "| Метод | AUC (val) | ± seed std | 95% CI | Δ к AINH+aug | 95% CI Δ | P(Δ ≤ 0) |",
        "|---|---:|---:|---|---:|---|---:|",
    ]
    for m in sorted(val_res, key=lambda x: -val_res[x]["auc"]):
        r = val_res[m]
        delta = "—" if "delta" not in r else f"{r['delta']:+.4f}"
        dci = "—" if "delta_lo" not in r else f"[{r['delta_lo']:+.4f}, {r['delta_hi']:+.4f}]"
        p = "—" if "p_not_better" not in r else f"{r['p_not_better']:.3f}"
        md.append(
            f"| {METHOD_LABELS[m]} | {r['auc']:.4f} | {r['seed_std']:.4f} | "
            f"[{r['lo']:.4f}, {r['hi']:.4f}] | {delta} | {dci} | {p} |"
        )

    # --- Section 2 & 3: Test & Expert test tables ---
    for sec_idx, (split, title) in enumerate(SPLITS[1:], start=2):
        scores, draws = split_scores[split], split_draws[split]
        vs_aug = summarize_vs_ref(scores, draws, reference="ainh+aug")
        vs_main = summarize_vs_ref(scores, draws, reference="ainh_main")
        vs_raw = summarize_vs_ref(scores, draws, reference="raw")

        md += [
            f"\n## {sec_idx}. {title}\n",
            "| Метод | AUC | ± std | 95% CI | Δ к AINH+aug [95% CI] | P(≤0) | Δ к AINH-Main [95% CI] | Δ к raw [95% CI] |",
            "|---|---:|---:|---|---|---:|---|---|",
        ]
        for m in sorted(vs_aug, key=lambda x: -vs_aug[x]["auc"]):
            ra, rm, rr = vs_aug[m], vs_main[m], vs_raw[m]
            da = "—" if "delta" not in ra else f"{ra['delta']:+.4f} [{ra['delta_lo']:+.4f}, {ra['delta_hi']:+.4f}]"
            pa = "—" if "p_not_better" not in ra else f"{ra['p_not_better']:.3f}"
            dm = "—" if "delta" not in rm else f"{rm['delta']:+.4f} [{rm['delta_lo']:+.4f}, {rm['delta_hi']:+.4f}]"
            dr = "—" if "delta" not in rr else f"{rr['delta']:+.4f} [{rr['delta_lo']:+.4f}, {rr['delta_hi']:+.4f}]"
            md.append(
                f"| {METHOD_LABELS[m]} | {ra['auc']:.4f} | {ra['seed_std']:.4f} | "
                f"[{ra['lo']:.4f}, {ra['hi']:.4f}] | {da} | {pa} | {dm} | {dr} |"
            )

    # --- Section 4: Key paired hypothesis tests (H1 & H2) ---
    key_pairs = [
        ("cut", "ainh+aug", "H1: CUT − (AINH + aug)"),
        ("dinsdale", "ainh+aug", "H1: Dinsdale − (AINH + aug)"),
        ("ainh+cut", "ainh+aug", "H1: (AINH → CUT) − (AINH + aug)"),
        ("ainh+dinsdale", "ainh+aug", "H1: (AINH + Dinsdale) − (AINH + aug)"),
        ("cut", "ainh_main", "CUT − AINH-Main"),
        ("dinsdale", "ainh_main", "Dinsdale − AINH-Main"),
        ("cut", "raw", "CUT − raw"),
        ("dinsdale", "raw", "Dinsdale − raw"),
        ("ainh+cut", "cut", "H2: (AINH → CUT) − CUT"),
        ("ainh+cut", "ainh_main", "H2: (AINH → CUT) − AINH-Main"),
        ("ainh+dinsdale", "dinsdale", "H2: (AINH + Dinsdale) − Dinsdale"),
        ("ainh+dinsdale", "ainh_main", "H2: (AINH + Dinsdale) − AINH-Main"),
    ]
    md += [
        "\n## 4. Ключевые парные сравнения по гипотезам H1 и H2\n",
        "| Сравнение | val Δ [95% CI] | test Δ [95% CI] | P(≤0) test | expert Δ [95% CI] | P(≤0) expert |",
        "|---|---|---|---|---|---:|",
    ]
    pair_rows = []
    for a, b, desc in key_pairs:
        dv = pair_diff(split_scores["val_chexpert"], split_draws["val_chexpert"], a, b)
        dt = pair_diff(split_scores["test_chexpert"], split_draws["test_chexpert"], a, b)
        de = pair_diff(split_scores["test_expert_chexpert"], split_draws["test_expert_chexpert"], a, b)
        for sp, d in (("val_chexpert", dv), ("test_chexpert", dt), ("test_expert_chexpert", de)):
            pair_rows.append({"split": sp, "comparison": desc, **d})
        md.append(
            f"| {desc} | "
            f"{dv['delta']:+.4f} [{dv['delta_lo']:+.4f}, {dv['delta_hi']:+.4f}] | "
            f"{dt['delta']:+.4f} [{dt['delta_lo']:+.4f}, {dt['delta_hi']:+.4f}] | {dt['p_not_better']:.3f} | "
            f"{de['delta']:+.4f} [{de['delta_lo']:+.4f}, {de['delta_hi']:+.4f}] | {de['p_not_better']:.3f} |"
        )

    # --- Section 5: Per-finding breakdown on test_chexpert ---
    labs = label_names()
    md += [
        "\n## 5. Разбивка по 5 находкам на CheXpert test (n = 10 000, среднее по 3 seed'ам)\n",
        "| Метод | " + " | ".join(labs) + " | Macro |",
        "|---|" + "---:|" * (len(labs) + 1),
    ]
    for m in sorted(METHOD_LABELS, key=lambda x: -_mean_auc(split_scores["test_chexpert"][x])):
        pf = per_finding_aucs(split_scores["test_chexpert"][m])
        macro = _mean_auc(split_scores["test_chexpert"][m])
        vals = " | ".join(f"{pf[l]:.4f}" for l in labs)
        md.append(f"| {METHOD_LABELS[m]} | {vals} | {macro:.4f} |")

    # --- Section 6: H3 Domain head accuracy (Dinsdale & AINH+Dinsdale) ---
    dom_rows = summarize_unlearn_domain_acc()
    dom_df = pd.DataFrame(dom_rows)
    md += [
        "\n## 6. Проверка В3 / H3: точность головы больницы (Dinsdale)\n",
        "| Метод | Seed | Эп. 1 (до путаницы) | Лучшая эп. (NIH val) | domain_acc (лучш. эп.) | Мин. domain_acc (эп.) | Эп. 10 domain_acc |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in dom_df.iterrows():
        md.append(
            f"| {r['method']} | {r['seed']} | {r['ep1_domain_acc']:.4f} | {r['best_epoch']} | "
            f"{r['best_ep_domain_acc']:.4f} | {r['min_domain_acc']:.4f} (эп. {r['min_domain_epoch']}) | "
            f"{r['ep10_domain_acc']:.4f} |"
        )
    md.append("")
    for meth, g in dom_df.groupby("method", sort=False):
        md.append(
            f"- **{meth}** (среднее по 3 seed'ам): эп. 1 = {g['ep1_domain_acc'].mean():.4f} → "
            f"лучш. эп. = {g['best_ep_domain_acc'].mean():.4f} (мин. {g['min_domain_acc'].mean():.4f}, "
            f"эп. 10 = {g['ep10_domain_acc'].mean():.4f})"
        )

    # --- Section 7: In-domain NIH AUC & GPU cost ---
    runs = pd.read_csv(ROOT / "results/runs.csv")
    cost_specs = [
        ("raw", r"^baseline_nih2chexpert_raw_resnet18_s\d+$"),
        ("hist_eq", r"^baseline_nih2chexpert_hist_eq_resnet18_s\d+$"),
        ("hist_match", r"^baseline_nih2chexpert_hist_match_resnet18_s\d+$"),
        ("ainh_main", r"^ainh_nih2chexpert_ainh_table-main_resnet18_s\d+$"),
        ("raw+aug", r"^stage3_nih2chexpert_raw\+aug_resnet18_s\d+$"),
        ("ainh+aug", r"^stage3_nih2chexpert_ainh_table-main\+aug_resnet18_s\d+$"),
        ("dinsdale", r"^nn_nih2chexpert_raw\+unlearn_resnet18_s\d+$"),
        ("ainh+dinsdale", r"^nn_nih2chexpert_ainh_table-main\+unlearn_resnet18_s\d+$"),
    ]
    cut_h = cut_train_hours(ROOT / "results/kaggle/nn-cut/medharm-nn-cut.log")
    ainhcut_h = cut_train_hours(ROOT / "results/kaggle/nn-ainhcut/medharm-nn-ainhcut.log")
    md += [
        "\n## 7. Внутридоменное качество (NIH test) и вычислительная стоимость\n",
        "| Метод | NIH test AUC (среднее ± std) | Время обучения (3 seed'а, ч GPU) | Примечание |",
        "|---|---:|---:|---|",
    ]
    nih_by_method: dict[str, str] = {}
    hrs_by_method: dict[str, float] = {}
    for m, pat in cost_specs:
        sub = runs[runs["run_key"].str.match(pat, na=False)]
        nih_str = f"{sub['test_nih_auc'].mean():.4f} ± {sub['test_nih_auc'].std():.4f}"
        hrs = float(sub["duration_s"].sum() / 3600.0)
        nih_by_method[m] = nih_str
        hrs_by_method[m] = hrs
        note = "видит CheXpert train (без меток)" if "dinsdale" in m else "без снимков CheXpert"
        md.append(f"| {METHOD_LABELS[m]} | {nih_str} | {hrs:.2f} | {note} |")
    if cut_h is not None:
        md.append(
            f"| CUT | {nih_by_method['raw']} (= raw) | {cut_h:.2f} (+ {hrs_by_method['raw']:.2f} raw) | "
            f"14k итераций CUT + классификатор raw |"
        )
    if ainhcut_h is not None:
        md.append(
            f"| AINH -> CUT | {nih_by_method['ainh_main']} (= AINH) | {ainhcut_h:.2f} (+ {hrs_by_method['ainh_main']:.2f} AINH) | "
            f"14k итераций CUT после AINH + классификатор AINH |"
        )

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).round(5).to_csv(out_path.with_suffix(".csv"), index=False)
    pd.DataFrame(pair_rows).round(5).to_csv(
        out_path.with_name(out_path.name + "_pairs.csv"), index=False
    )
    text = "\n".join(md) + "\n"
    out_path.with_suffix(".md").write_text(text)
    print(f"\nSaved -> {out_path.with_suffix('.md')} & {out_path.with_suffix('.csv')}")
    print("\n" + text)


if __name__ == "__main__":
    main()
