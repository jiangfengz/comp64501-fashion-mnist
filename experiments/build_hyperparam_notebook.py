"""Build the unexecuted saved-results notebook with nbformat.

Run ``python -m experiments.build_hyperparam_notebook`` from the repository root.
Only hyperparam_search_14431384.ipynb is written; no model code is imported.
"""

import ast
from pathlib import Path
import re
from textwrap import dedent

import nbformat


def search_space_markdown(root):
    """Copy the declared ranges without importing the experiment or Optuna."""
    tree = ast.parse((root / "experiments/stage4_space.py").read_text(encoding="utf-8"))
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "distributions")
    mapping = next(node.value for node in function.body if isinstance(node, ast.Return))
    rows = []
    for key, call in zip(mapping.keys, mapping.values):
        label = ast.literal_eval(key)
        args = [ast.literal_eval(arg) for arg in call.args]
        if call.func.id == "Cat":
            value = " / ".join(str(item).lower() for item in args[0])
        else:
            value = f"{args[0]:g} to {args[1]:g}"
            if any(kw.arg == "log" and ast.literal_eval(kw.value) for kw in call.keywords):
                value += " (log scale)"
        rows.append(f"| {label} | {value} |")
    warmup = next(ast.literal_eval(node.value) for node in tree.body
                  if isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == "WARMUP_FRACTION" for t in node.targets))
    decay = next(ast.literal_eval(node.value) for node in tree.body
                 if isinstance(node, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "EMA_DECAY" for t in node.targets))
    saved_summary = (root / "logs/stage4_summary.md").read_text(encoding="utf-8")
    mixing = re.search(r"MixUp \(alpha ([\d.]+)\) / CutMix \(alpha ([\d.]+)\)\s+"
                       r"with probability ([\d.]+) per batch", saved_summary)
    if mixing is None:
        raise ValueError("The saved recipe summary does not record the mixing settings")
    return "\n".join([
        "The model shapes were fixed. Only optimisation, augmentation and regularisation changed.",
        "Optuna TPE searched the joint recipe space. Learning rate and weight decay were conditional on the optimiser.",
        "The ranges below are the ones declared in `submission/hyperparameter_selection/stage4_space.py`.", "",
        "| Choice | Search range |", "|---|---|", *rows,
        f"| cosine warm-up fraction | {warmup:g} |",
        f"| EMA decay when enabled | {decay:g} |",
        f"| MixUp alpha (saved summary) | {mixing.group(1)} |",
        f"| CutMix alpha (saved summary) | {mixing.group(2)} |",
        f"| mixing probability per batch (saved summary) | {mixing.group(3)} |", "",
        "SGD used Nesterov momentum. Cosine used linear warm-up; OneCycle set its own rate schedule.",
        "The search budget table records the recipes and epoch budget actually completed.",
        "The recipe used in section 3 was planted as a reference and the strongest recipes were confirmed across seeds.",
        "Length was compared separately, after the recipe had been selected.",
        "Selection and length tables use `final_val_acc`, including EMA when enabled.",
        "The same-run comparison of EMA with raw weights is reported separately.",
    ])


def build_notebook(root):
    cells = []

    def md(source):
        cells.append(nbformat.v4.new_markdown_cell(dedent(source).strip()))

    def code(source):
        cells.append(nbformat.v4.new_code_cell(dedent(source).strip()))

    md("""
        # COMP64501 coursework: hyperparameter search, student 14431384

        ## 0. Overview

        This notebook summarises saved results for the Fashion-MNIST classifier coursework.
        It retrains nothing and evaluates nothing. Every result is read from files under `logs/`.
        AI assistance is declared in the submission comment.
        The zip holds reading copies of the split, search-space and cross-validation-plan scripts in
        `submission/hyperparameter_selection/`. The other experiment scripts and the raw logs stay in the working repository.
        Stage numbers in this notebook match the section numbers.

        The tables and static figures are embedded in cell outputs when the notebook is executed and saved.
        The saved notebook can then be read without access to the logs. The table below counts completed
        CSV rows in the modelling plans covered here. Reused confirmation runs are counted only once.
        The data-design stage is analysis and has no training runs in these plans.
    """)
    code(r'''
        # Minimal accounting cell, before the main analysis setup.
        import csv
        from html import escape
        from pathlib import Path
        from IPython.display import HTML, Markdown, display

        def find_root():
            current = Path.cwd()
            for candidate in (current, *current.parents):
                if (candidate / "logs/experiments.csv").is_file():
                    return candidate
            raise FileNotFoundError("Cannot find logs/experiments.csv in this directory or its parents")

        ROOT = find_root()
        STAGES = [
            ("1. Data and validation", "Training-data facts and fixed stratified splits", ()),
            ("2. Baselines", "Model type and a common screening recipe",
             ("stage2_baselines", "stage2_recipe_edge")),
            ("3. Architecture", "Shape, parameter scaling and attention", ("stage3_arch",)),
            ("4. Recipe", "Optimisation, regularisation, augmentation and length", ("stage4_recipe",)),
            ("5. Cross-validation", "Final configuration, EMA and flip evidence", ("stage5_cv",)),
            ("6. Final training", "Retrain the fixed choice on the full training set", ("stage6_final",)),
        ]
        PLANS = {plan for _, _, plans in STAGES for plan in plans}
        with (ROOT / "logs/experiments.csv").open(encoding="utf-8-sig", newline="") as handle:
            completed_plans = [row["plan"] for row in csv.DictReader(handle) if row["plan"] in PLANS]
        stage_counts = {label: sum(plan in plans for plan in completed_plans)
                        for label, _, plans in STAGES}
        stage_html = "".join(
            f"<tr><td>{escape(label)}</td><td>{escape(decision)}</td><td>{stage_counts[label]}</td></tr>"
            for label, decision, _ in STAGES
        )
        display(HTML("<table><thead><tr><th>Stage</th><th>What it decided</th>"
                     "<th>Completed runs</th></tr></thead><tbody>" + stage_html + "</tbody></table>"))
    ''')
    code(r'''
        # Analysis setup. Only selected log columns are retained or displayed.
        import json
        import math
        import re
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap, PowerNorm

        def read_log_text(relative):
            parts = Path(relative).parts
            if not parts or parts[0] != "logs" or ".." in parts:
                raise ValueError("Only relative log inputs are permitted")
            path = ROOT / relative
            if not path.is_file():
                raise FileNotFoundError(f"Missing saved input: {relative}")
            return path.read_text(encoding="utf-8-sig")

        def log_json(relative):
            return json.loads(read_log_text(relative))

        columns = ["plan", "name", "split", "fold", "seed", "params", "final_val_acc",
                   "n_epochs", "final_train_acc", "final_train_loss", "train_time_s",
                   "time_per_epoch_s", "finished_at", "model", "train", "tags", "final_val_acc_raw"]
        runs = pd.read_csv(ROOT / "logs/experiments.csv", usecols=columns)
        runs = runs.loc[runs["plan"].isin(PLANS)].copy()
        for column in ("model", "train", "tags"):
            runs[column] = runs[column].map(json.loads)
        for column in ("fold", "seed", "params", "n_epochs"):
            runs[column] = pd.to_numeric(runs[column], errors="raise").astype("Int64")
        assert not runs.duplicated(["plan", "name", "split", "fold", "seed"]).any(), "Ambiguous run rows"
        runs["stage"] = runs["tags"].map(lambda t: t.get("stage", ""))
        runs["family"] = runs["model"].map(lambda m: m["arch"])
        runs["lr"] = runs["train"].map(lambda t: t["learning_rate"])
        runs["wd"] = runs["train"].map(lambda t: t.get("weight_decay", 0.0))
        runs["ema_enabled"] = runs["train"].map(lambda t: bool(t.get("ema")))
        runs["acc_pct"] = runs["final_val_acc"] * 100
        runs["raw_pct"] = runs["final_val_acc_raw"] * 100

        FAMILY = {"simple_cnn": "Plain CNN", "resnet": "ResNet", "mobilenetv2": "MobileNetV2",
                  "ghostnet": "GhostNet", "shufflenetv2": "ShuffleNetV2", "convnext": "ConvNeXt",
                  "convmixer": "ConvMixer", "vit": "ViT", "mlp": "MLP-120"}
        CAND_FAMILY = {"mbv2": "mobilenetv2", "ghost": "ghostnet", "shuffle": "shufflenetv2"}
        stats = log_json("logs/stage1_data/data_stats.json")
        family_lr = log_json("logs/pipelines/stage3_arch/family_lr.json")
        family_ranking = log_json("logs/pipelines/stage3_arch/family_ranking.json")
        candidates = log_json("logs/pipelines/stage3_arch/candidates.json")
        s3_saved = log_json("logs/pipelines/stage3_arch/stage3_tables.json")
        recipes = log_json("logs/pipelines/stage4_recipe/recipes.json")
        handoff = log_json("logs/pipelines/stage4_recipe/handoff.json")
        s4_saved = log_json("logs/pipelines/stage4_recipe/stage4_tables.json")
        final_config = log_json("logs/pipelines/stage5_cv/final_config.json")
        selection = log_json("logs/pipelines/stage5_cv/selection.json")
        s5_saved = log_json("logs/pipelines/stage5_cv/stage5_results.json")
        reference_name = s3_saved["stage2_reference"]["name"]
        DDOF = int(s3_saved["std_ddof"])
        assert DDOF == int(s4_saved["std_ddof"]) == int(s5_saved["std_ddof"]) == 1

        def summary(values):
            values = np.asarray(values, dtype=float)
            assert len(values) and np.isfinite(values).all(), "Missing or non-finite results"
            return {"mean": float(values.mean()), "std": float(values.std(ddof=DDOF))
                    if len(values) > DDOF else np.nan, "n": len(values)}

        def config_rows(frame, name, count=None):
            result = frame.loc[frame["name"].eq(name)].sort_values(["fold", "seed"])
            assert len(result), "Saved configuration has no completed rows"
            if count is not None:
                assert len(result) == count, "Unexpected number of runs for a saved configuration"
            return result

        def seed_summary(frame, name):
            result = config_rows(frame, name, 3)
            assert set(result["seed"]) == {0, 1, 2}, "Incomplete seed confirmation"
            return summary(result["acc_pct"])

        def mean_std(values):
            result = summary(values)
            return f'{result["mean"]:.2f} +/- {result["std"]:.2f}'

        def show_table(title, frame, digits=2, collapsed=False):
            if not isinstance(frame, pd.DataFrame):
                frame = pd.DataFrame(frame)
            # HTML is intentionally complete, with no pandas row or column truncation.
            table = frame.to_html(index=False, border=0, escape=True, na_rep="N/A",
                                  float_format=lambda value: f"{value:.{digits}f}")
            if collapsed:
                display(HTML(f"<details><summary><b>{escape(title)}</b> ({len(frame)} rows, click to open)"
                             f"</summary>{table}</details>"))
            else:
                display(HTML(f"<h4>{escape(title)}</h4>" + table))

        display(Markdown("Accuracy is shown in percent; differences and standard deviations are in "
                         "percentage points. Sample standard deviations use the convention in the saved "
                         "reports. Selection always uses the last epoch. Confirmation statistics are grouped "
                         "by configuration name over the whole plan, including reused search runs."))
    ''')
    code(r'''
        # Shared chart style.
        BG, TEXT, MUTED, GRID, SPINE = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0", "#c9c8c2"
        PALETTE = ("#2a78d6", "#eb6834", "#1baf7a")
        NEUTRAL = "#a8a7a1"
        COLORS = dict(zip(("mobilenetv2", "ghostnet", "shufflenetv2"), PALETTE))
        plt.rcParams.update({
            "figure.dpi": 110, "savefig.dpi": 110, "figure.figsize": (7.8, 4.6),
            "figure.facecolor": BG, "axes.facecolor": BG, "text.color": TEXT,
            "axes.titlecolor": TEXT, "axes.labelcolor": MUTED, "xtick.color": MUTED,
            "ytick.color": MUTED, "axes.edgecolor": SPINE, "axes.spines.top": False,
            "axes.spines.right": False, "axes.axisbelow": True, "axes.grid": False,
            "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2.0,
            "lines.markersize": 6.0, "lines.markeredgewidth": 0.6,
            "font.size": 10, "axes.titlesize": 12, "legend.fontsize": 9,
            "legend.frameon": False, "figure.constrained_layout.use": True,
        })
        display(HTML("<style>.dataframe {font-size:12px; border-collapse:collapse;} "
                     ".dataframe th,.dataframe td {padding:5px 8px; text-align:left; "
                     "border-bottom:1px solid #e6e5e0;} .dataframe th {color:#52514e;} "
                     "pre {white-space:pre-wrap;}</style>"))

        def axes_style(ax, title, xlabel, ylabel, value_axis="y"):
            ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
            ax.grid(True, axis=value_axis, color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(SPINE)

        def end_labels(ax, series, x_offset, separation):
            # Spread text only. The thin connectors still point to the actual line ends.
            ordered = sorted(series, key=lambda item: item[2])
            positions = []
            for _, _, value in ordered:
                positions.append(max(value, positions[-1] + separation) if positions else value)
            shift = float(np.mean(positions) - np.mean([item[2] for item in ordered]))
            for (label, x, value), position in zip(ordered, positions):
                ax.annotate(label, xy=(x, value), xytext=(x + x_offset, position - shift),
                            color=TEXT, fontsize=9, va="center",
                            arrowprops={"arrowstyle": "-", "color": NEUTRAL, "lw": 0.6})

        def show_figure(fig):
            plt.show()
            plt.close(fig)
    ''')
    md("""
        ## 1. Data and validation design

        The exploration used the training images only. Balanced classes support accuracy as the selection metric.
        Pixel statistics supplied the normalisation constants. The simple pixel classifiers below are reference
        results from the saved exploration, not models fitted by this notebook.

        The design used fixed stratified hold-out, cross-validation and full-training splits with a shared split seed.
        Hold-out screening compared many settings; cross-validation compared the final candidates; the full split
        was reserved for the selected final model. The official test set was opened once, after all choices had
        been fixed. Selection used last-epoch validation accuracy, never the best epoch on a validation curve.
    """)
    code(r'''
        data_facts = [
            {"Fact": "Training images", "Value": f'{stats["n_images"]:,}'},
            {"Fact": "Image shape", "Value": " x ".join(map(str, stats["image_shape"]))},
            {"Fact": "Classes", "Value": str(len(stats["class_names"]))},
            {"Fact": "Pixel mean, scaled to [0, 1]", "Value": f'{stats["pixel_mean"]:.6f}'},
            {"Fact": "Pixel standard deviation, scaled to [0, 1]", "Value": f'{stats["pixel_std"]:.6f}'},
            {"Fact": "Background pixels (%)", "Value": f'{100 * stats["fraction_zero_pixels"]:.2f}'},
            {"Fact": "Nearest class mean, hold-out accuracy (%)",
             "Value": f'{100 * stats["proxy_classifiers"]["nearest_class_mean_accuracy"]:.2f}'},
            {"Fact": "PCA components", "Value": str(stats["proxy_classifiers"]["pca_components"])},
            {"Fact": "Nearest neighbours after PCA", "Value": str(stats["proxy_classifiers"]["knn_neighbors"])},
            {"Fact": "PCA + nearest neighbours, hold-out accuracy (%)",
             "Value": f'{100 * stats["proxy_classifiers"]["pca50_knn5_accuracy"]:.2f}'},
        ]
        show_table("Saved training-data facts", data_facts)
        show_table("Class balance", pd.DataFrame({"Class": stats["class_names"],
                                                  "Training images": stats["class_counts"]}))
        split_seed = int(re.search(r"Seed (\d+), stratified", read_log_text("logs/stage1_summary.md")).group(1))
        norm = stats["norm_stats_per_split"]
        cv_keys = sorted(key for key in norm if re.fullmatch(r"cv_fold\d+", key))
        split_rows = [{"Split": "holdout", "Fold": "screening", "Split seed": split_seed,
                       "Train images": norm["holdout"]["n_train"],
                       "Validation images": stats["n_images"] - norm["holdout"]["n_train"]}]
        split_rows += [{"Split": "cv", "Fold": key.removeprefix("cv_fold"), "Split seed": split_seed,
                        "Train images": norm[key]["n_train"],
                        "Validation images": stats["n_images"] - norm[key]["n_train"]} for key in cv_keys]
        split_rows.append({"Split": "full", "Fold": "final training", "Split seed": split_seed,
                           "Train images": stats["n_images"], "Validation images": 0})
        show_table("Fixed stratified split design", split_rows)
    ''')
    md("""
        ## 2. Baselines

        The plain recipe used Adam, a constant learning rate, no augmentation and no weight decay.
        The standard recipe used AdamW, OneCycle, crop and horizontal flip, with weight decay on weights only.
        Training settings are shown beside the cross-validation results so the recipes are distinguishable.
        The learning-rate extension and the original baseline plan are combined below.
    """)
    code(r'''
        s2 = runs.loc[runs["plan"].isin(["stage2_baselines", "stage2_recipe_edge"])].copy()
        baseline_cv_rows = []
        for name, group in s2.loc[s2["split"].eq("cv")].groupby("name"):
            assert len(group) == len(cv_keys) and group["fold"].nunique() == len(cv_keys)
            train = group.iloc[0]["train"]
            result = summary(group["acc_pct"])
            baseline_cv_rows.append({"name": name, "Model": "CNN 16-32-64" if group.iloc[0]["family"] == "simple_cnn"
                                     else "MLP-120", "Recipe": group.iloc[0]["tags"]["recipe"],
                                     "Optimizer": train["optimizer"], "Epochs": int(group.iloc[0]["n_epochs"]),
                                     "Peak lr": f'{train["learning_rate"]:g}',
                                     "Weight decay": f'{train.get("weight_decay", 0):g}',
                                     "Params": int(group.iloc[0]["params"]), "Mean (%)": result["mean"],
                                     "Fold std (pp)": result["std"], "Folds": result["n"]})
        baseline_cv = pd.DataFrame(baseline_cv_rows).sort_values("Mean (%)", ascending=False)
        show_table("Baseline cross-validation, seed fixed", baseline_cv.drop(columns="name"))
        reference_cv = baseline_cv.set_index("name").loc[reference_name]

        recipe_grid_runs = s2.loc[s2["split"].eq("holdout") & s2["family"].eq("simple_cnn")
                                  & s2["tags"].map(lambda t: t.get("group") == "recipe")]
        grid_stats = recipe_grid_runs.groupby(["lr", "wd"])["acc_pct"].agg(["mean", "std", "count"])
        assert grid_stats["count"].eq(2).all(), "Each grid cell must contain both seeds"
        grid = grid_stats["mean"].unstack("wd").sort_index()
        grid.index.name = "Peak learning rate"
        grid.columns = [f"wd {wd:g}: accuracy (%)" for wd in grid.columns]
        grid_display = grid.reset_index()
        grid_display["Peak learning rate"] = grid_display["Peak learning rate"].map(lambda value: f"{value:g}")
        show_table("CNN hold-out grid, mean across seeds", grid_display)

        fig, ax = plt.subplots(figsize=(7.8, 4.6))
        ends = []
        for color, (wd, group) in zip(PALETTE, grid_stats.reset_index().groupby("wd", sort=True)):
            group = group.sort_values("lr")
            label = f"wd {wd:g}"
            ax.plot(group["lr"], group["mean"], color=color, marker="o", label=label)
            ends.append((label, float(group.iloc[-1]["lr"]), float(group.iloc[-1]["mean"])))
        ax.set_xscale("log")
        ax.set_xlim(recipe_grid_runs["lr"].min() / 1.15, recipe_grid_runs["lr"].max() * 2.5)
        end_labels(ax, ends, recipe_grid_runs["lr"].max() * 0.15, 0.12)
        axes_style(ax, "CNN hold-out accuracy across the learning-rate grid", "Peak learning rate (log scale)",
                   "Mean validation accuracy (%)")
        ax.legend(loc="lower right")
        show_figure(fig)
    ''')
    code(r'''
        noise_rows = []
        for name in ("cnn16-32-64_plain", "mlp120_plain", reference_name):
            group = config_rows(s2.loc[s2["split"].eq("holdout")], name)
            result = summary(group["acc_pct"])
            cv_result = baseline_cv.set_index("name").loc[name]
            noise_rows.append({"Model": cv_result["Model"], "Recipe": cv_result["Recipe"],
                               "Hold-out seeds": result["n"], "Hold-out mean (%)": result["mean"],
                               "Seed std (pp)": result["std"], "CV mean (%)": cv_result["Mean (%)"],
                               "Fold std (pp)": cv_result["Fold std (pp)"]})
        show_table("Seed variation and fold variation measure different sources of noise", noise_rows)
        grid_noise = grid_stats.reset_index().rename(columns={
            "lr": "Peak lr", "wd": "Weight decay", "mean": "Mean (%)", "std": "Seed std (pp)", "count": "Seeds"})
        for column in ("Peak lr", "Weight decay"):
            grid_noise[column] = grid_noise[column].map(lambda value: f"{value:g}")
        show_table("Seed variation throughout the CNN grid", grid_noise, digits=3)
        grid_decision = log_json("logs/pipelines/stage2_recipe_edge/standard_recipe.json")
        show_table("The automatic hold-out choice and the architecture-stage handoff", [{
            "Hold-out grid choice: peak lr": f'{grid_decision["learning_rate"]:g}',
            "Weight decay": f'{grid_decision["weight_decay"]:g}',
            "Hold-out accuracy (%)": float(grid_stats.loc[(grid_decision["learning_rate"],
                                                           grid_decision["weight_decay"]), "mean"]),
            "Architecture-stage peak lr": ", ".join(f"{lr:g}" for lr in sorted(
                {entry["lr"] for entry in family_lr["families"].values()})),
        }])
    ''')
    md("""
        The CNN surpassed the MLP while using fewer parameters. The standard recipe improved the CNN
        and reduced its fold variation. The MLP did not benefit from the same augmentation recipe.
        Accuracy flattened at the upper learning rates, and weight decay had no consistent effect across the grid.
        The hold-out rule selected the largest tested learning rate, but cross-validation did not favour it.
        The architecture stage retained the lower end of that plateau for stability across deeper shapes.
        Seed variation on a fixed hold-out split and variation across folds should not be treated as interchangeable.
    """)
    md("""
        ## 3. Architecture search

        The search compared plain CNN, ResNet, MobileNetV2, GhostNet, ShuffleNetV2, ConvNeXt, ConvMixer and ViT.
        Width was fitted to the parameter limit rather than searched independently, so shapes competed at
        approximately equal parameter counts. Depth, kernels, expansion, growth, stems and attention were searched.

        Each family received the same trial allowance. The plain CNN exhausted its smaller discrete space early;
        the budget table shows the actual number of shapes. Optuna TPE used a single seed per shape, followed
        by confirmation of the leading shapes across seeds. The learning-rate check included each default shape.
        Confirmation reuses earlier runs, so grouping only rows tagged `confirm` would omit results.
    """)
    code(r'''
        s3 = runs.loc[runs["plan"].eq("stage3_arch")].copy()
        s3_holdout = s3.loc[s3["split"].eq("holdout")]
        lr_check = s3_holdout.loc[s3_holdout["stage"].eq("lr_check")]
        lr_table = lr_check.groupby(["family", "lr"])["acc_pct"].mean().unstack("lr")
        lr_table = lr_table.rename(index=FAMILY)
        lr_table.columns = [f"Peak lr {lr:g}: accuracy (%)" for lr in lr_table.columns]
        show_table("Learning-rate check, default shapes and mean across seeds", lr_table.rename_axis("Family").reset_index())

        family_best_rows = []
        for saved in family_ranking["ranking"]:
            group = config_rows(s3_holdout, saved["name"], 3)
            result = seed_summary(s3_holdout, saved["name"])
            family_best_rows.append({"family": saved["family"], "name": saved["name"],
                                     "Family": FAMILY[saved["family"]], "Mean (%)": result["mean"],
                                     "Seed std (pp)": result["std"], "Seeds": result["n"],
                                     "Params": int(group.iloc[0]["params"]),
                                     "Description": group.iloc[0]["tags"]["desc"]})
        family_best = pd.DataFrame(family_best_rows).sort_values("Mean (%)", ascending=False)
        show_table("Best confirmed shape per family, before the attention comparison",
                   family_best.drop(columns=["family", "name"]))

        # A default shape's chosen-rate run is a search trial even though its owner tag is lr_check.
        search_trials = s3_holdout.loc[
            s3_holdout["seed"].eq(0) & s3_holdout["n_epochs"].eq(30) & s3_holdout["lr"].eq(1e-2)
            & (s3_holdout["stage"].str.startswith("search") | s3_holdout["stage"].eq("lr_check"))
        ].copy()
        search_trials = search_trials.sort_values("finished_at")
        search_trials["Trial"] = search_trials.groupby("family").cumcount() + 1
        search_trials["Family"] = search_trials["family"].map(FAMILY)
        budget_rows = []
        for family, group in search_trials.groupby("family"):
            confirmed_names = {r["name"] for r in s3_saved["top_configs"] if r["family"] == family}
            budget_rows.append({"Family": FAMILY[family], "Parameter limit": int(group.iloc[0]["tags"]["budget"]),
                                "Search shapes incl. default": len(group), "Epochs": int(group.iloc[0]["n_epochs"]),
                                "Search seeds": int(group["seed"].nunique()),
                                "Confirmed shapes": len(confirmed_names),
                                "Confirmation seeds": int(s3_saved["top_configs"][0]["n"])})
        show_table("Architecture search budget actually used", budget_rows)
        family_order = {row["family"]: rank for rank, row in enumerate(family_best.to_dict("records"))}
        trial_table = search_trials.assign(rank=search_trials["family"].map(family_order)).sort_values(["rank", "Trial"])
        show_table("Every grey dot in the chart below: search accuracy at the common learning rate",
                   trial_table[["Family", "Trial", "params", "acc_pct"]].rename(
                       columns={"params": "Params", "acc_pct": "Validation accuracy (%)"}), collapsed=True)

        fig, ax = plt.subplots(figsize=(7.8, 5.1))
        for position, row in enumerate(family_best.to_dict("records")):
            values = search_trials.loc[search_trials["family"].eq(row["family"]), "acc_pct"].to_numpy()
            jitter = np.linspace(-0.14, 0.14, len(values))
            ax.scatter(values, position + jitter, s=30, color=NEUTRAL, linewidths=0.4,
                       label="Single-seed search trials" if position == 0 else None, alpha=0.75)
            ax.scatter(row["Mean (%)"], position, s=75, color=PALETTE[0], edgecolors=BG,
                       linewidths=0.6, zorder=3, label="Best confirmed seed mean" if position == 0 else None)
        ax.set_yticks(range(len(family_best)), family_best["Family"])
        ax.invert_yaxis()
        axes_style(ax, "Architecture trials and each family's confirmed best shape", "Validation accuracy (%)",
                   "Architecture family", value_axis="x")
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.17), ncol=2)
        show_figure(fig)
    ''')
    code(r'''
        scaling_rows, scaling_display = [], []
        for best in family_best.to_dict("records"):
            base = config_rows(s3_holdout, best["name"], 3)
            family = best["family"]
            row = {"Family": FAMILY[family]}
            scaled = s3_holdout.loc[s3_holdout["stage"].eq("scaling") & s3_holdout["family"].eq(family)]
            choices = [(int(group.iloc[0]["tags"]["budget"]), group) for _, group in scaled.groupby("name")]
            choices.append((int(base.iloc[0]["tags"]["budget"]), base))
            for budget, group in sorted(choices, key=lambda item: item[0]):
                assert len(group) == 3 and group["seed"].nunique() == 3
                row[f"Budget {budget:,}: mean +/- std (%); actual params"] = (
                    f'{mean_std(group["acc_pct"])}; {int(group.iloc[0]["params"]):,}'
                )
                scaling_rows.append({"family": family, "budget": budget, "params": int(group.iloc[0]["params"]),
                                     **summary(group["acc_pct"])})
            scaling_display.append(row)
        scaling = pd.DataFrame(scaling_rows)
        show_table("Scaling the same best shape, with actual parameter counts", scaling_display)

        attention_tagged = s3_holdout.loc[s3_holdout["stage"].eq("attention")]
        attention_names = set(attention_tagged["name"]) | set(attention_tagged["tags"].map(lambda t: t["attention_of"]))
        attention_rows = []
        for name in sorted(attention_names):
            group = config_rows(s3_holdout, name, 3)
            first = group.iloc[0]
            result = seed_summary(s3_holdout, name)
            attention_rows.append({"Family": FAMILY[first["family"]],
                                   "Attention": first["model"].get("attention") or "none",
                                   "Mean (%)": result["mean"], "Seed std (pp)": result["std"],
                                   "Seeds": result["n"], "Params": int(first["params"])})
        attention = pd.DataFrame(attention_rows).sort_values(["Family", "Mean (%)"], ascending=[True, False])
        assert not attention.duplicated(["Family", "Attention"]).any()
        show_table("Attention variants, including a no-attention baseline within each family", attention)

        architecture_cv_rows = []
        for saved in candidates["candidates"]:
            group = config_rows(s3.loc[s3["split"].eq("cv")], saved["name"], len(cv_keys))
            result = summary(group["acc_pct"])
            architecture_cv_rows.append({"Family": FAMILY[saved["family"]], "Mean (%)": result["mean"],
                                          "Fold std (pp)": result["std"], "Folds": result["n"],
                                          "Params": int(group.iloc[0]["params"]),
                                          "Description": group.iloc[0]["tags"]["desc"]})
        architecture_cv_rows.append({"Family": "Reference CNN (section 2)", "Mean (%)": reference_cv["Mean (%)"],
                                      "Fold std (pp)": reference_cv["Fold std (pp)"], "Folds": reference_cv["Folds"],
                                      "Params": reference_cv["Params"], "Description": "CNN 16-32-64, standard recipe"})
        architecture_cv = pd.DataFrame(architecture_cv_rows).sort_values("Mean (%)", ascending=False)
        show_table("Cross-validation of the architecture candidates and the reference CNN", architecture_cv)
    ''')
    md("""
        Scaling the winning shapes supported using the available parameter budget, with diminishing gains.
        Shape also mattered: the smaller fitted versions were already competitive with the original CNN.
        MobileNetV2 led the confirmed family comparison. The leading convolutional families remained close
        relative to seed and fold variation, so several families were carried forward.

        Attention did not provide a clear gain at this size. Width was refitted when attention was added,
        so these comparisons include its capacity cost. MobileNetV2 retained no attention. GhostNet's original
        family winner contained SE; its ECA variant was slightly stronger and became the candidate sent to
        cross-validation. The scaling table uses the original family winner, rather than that later ECA variant.
    """)
    md("## 4. Training recipe search\n\n" + search_space_markdown(root))
    code(r'''
        s4 = runs.loc[runs["plan"].eq("stage4_recipe") & runs["split"].eq("holdout")].copy()
        s4["cand"] = s4["tags"].map(lambda t: t["cand"])
        s4["recipe_id"] = s4["tags"].map(lambda t: t["recipe_id"])
        search4 = s4.loc[s4["stage"].str.startswith("search") & s4["seed"].eq(0)].copy()
        budget4 = search4.groupby("family").agg(Recipes=("name", "size"), Epochs=("n_epochs", "first"))
        budget4.index = budget4.index.map(FAMILY)
        show_table("Recipe search budget per fixed model", budget4.rename_axis("Model").reset_index())
        recipe_best = {row["cand"]: row for row in recipes["ranking"]}
        length_choice = {row["cand"]: row for row in handoff["candidates"]}
        comparison4, descriptions4, length_rows = [], [], []
        for cand in CAND_FAMILY:
            baseline = config_rows(s4, recipes["baseline"][cand]["name"], 3)
            best = config_rows(s4, recipe_best[cand]["name"], 3)
            longest_choice = config_rows(s4, length_choice[cand]["name"], 3)
            base_stats, best_stats, long_stats = (summary(g["acc_pct"]) for g in (baseline, best, longest_choice))
            comparison4.append({"Model": FAMILY[CAND_FAMILY[cand]], "Params": int(best.iloc[0]["params"]),
                                "Section 3 recipe, same epochs (%)": mean_std(baseline["acc_pct"]),
                                "Best recipe, same epochs (%)": mean_std(best["acc_pct"]),
                                "Screening epochs": int(best.iloc[0]["n_epochs"]),
                                "Recipe gain (pp)": best_stats["mean"] - base_stats["mean"],
                                "Best length, accuracy (%)": mean_std(longest_choice["acc_pct"]),
                                "Best length (epochs)": int(longest_choice.iloc[0]["n_epochs"]),
                                "Seeds per entry": int(best["seed"].nunique())})
            descriptions4.append({"Model": FAMILY[CAND_FAMILY[cand]], "Best confirmed recipe": best.iloc[0]["tags"]["desc"]})
            fixed_recipe = s4.loc[s4["cand"].eq(cand) & s4["recipe_id"].eq(recipe_best[cand]["recipe_id"])]
            for epochs, group in fixed_recipe.groupby("n_epochs"):
                assert len(group) == 3 and group["seed"].nunique() == 3
                length_rows.append({"cand": cand, "Model": FAMILY[CAND_FAMILY[cand]], "Epochs": int(epochs),
                                    **summary(group["acc_pct"])})
        comparison4 = pd.DataFrame(comparison4).sort_values("Best length, accuracy (%)", ascending=False)
        show_table("Recipe gains at equal length, then at the selected length", comparison4)
        show_table("Exact descriptions of the best confirmed recipes", descriptions4)

        progress = {}
        for family, group in search4.groupby("family"):
            group = group.sort_values("finished_at", kind="stable").copy()
            group["Trial"] = np.arange(1, len(group) + 1)
            group["Best so far (%)"] = group["acc_pct"].cummax()
            progress[family] = group
        progress_table = pd.DataFrame({"Trial": np.arange(1, max(map(len, progress.values())) + 1)})
        for family in CAND_FAMILY.values():
            group = progress[family]
            progress_table[f"{FAMILY[family]} trial (%)"] = group["acc_pct"].to_numpy()
            progress_table[f"{FAMILY[family]} best (%)"] = group["Best so far (%)"].to_numpy()
        show_table("Search-only trials in completion order within each model", progress_table, collapsed=True)
        fig, ax = plt.subplots(figsize=(7.8, 4.8))
        ends = []
        for family in CAND_FAMILY.values():
            group = progress[family]
            ax.plot(group["Trial"], group["Best so far (%)"], color=COLORS[family],
                    label=FAMILY[family], marker="o", markevery=[len(group) - 1])
            ends.append((FAMILY[family], int(group.iloc[-1]["Trial"]), float(group.iloc[-1]["Best so far (%)"])))
        last_trial = max(len(group) for group in progress.values())
        ax.set_xlim(1, last_trial * 1.36)
        ax.set_xticks([1, 10, 20, 30, 40])
        end_labels(ax, ends, last_trial * 0.035, 0.07)
        axes_style(ax, "Best hold-out accuracy during recipe search", "Completed trial within model",
                   "Best-so-far validation accuracy (%)")
        ax.legend(loc="lower right")
        show_figure(fig)
    ''')
    code(r'''
        lengths = pd.DataFrame(length_rows)
        length_table = []
        for cand, group in lengths.groupby("cand", sort=False):
            row = {"Model": FAMILY[CAND_FAMILY[cand]]}
            for item in group.sort_values("Epochs").to_dict("records"):
                row[f'{item["Epochs"]} epochs: mean +/- std (%)'] = f'{item["mean"]:.2f} +/- {item["std"]:.2f}'
            length_table.append(row)
        show_table("Training length with the same best recipe and matched seeds", length_table)

        ablation_runs = s4.loc[s4["stage"].eq("ablation")]
        ablation_rows = []
        ablation_labels = {"ema": "EMA", "hflip": "Horizontal flip", "dropout": "Dropout",
                           "label_smoothing": "Label smoothing", "erasing": "Random erasing",
                           "mix": "MixUp", "all_regularisers": "All regularisers"}
        for name, group in ablation_runs.groupby("name"):
            assert len(group) == 3
            base_name = group.iloc[0]["tags"]["ablation_of"]
            base = config_rows(s4, base_name, 3).set_index("seed")["acc_pct"].sort_index()
            variant = group.set_index("seed")["acc_pct"].sort_index()
            assert variant.index.equals(base.index), "Ablation seeds must be paired"
            differences = variant - base
            result = summary(differences)
            row = {"Switched off": ablation_labels[group.iloc[0]["tags"]["ablated"]],
                   "Accuracy (%)": float(variant.mean()), "Mean change (pp)": result["mean"],
                   "Paired std (pp)": result["std"], "Pairs": result["n"]}
            row.update({f"Seed {int(seed)} change (pp)": value for seed, value in differences.items()})
            ablation_rows.append(row)
        base_group = config_rows(s4, ablation_runs.iloc[0]["tags"]["ablation_of"], 3)
        full_differences = base_group.set_index("seed")["acc_pct"] - base_group.set_index("seed")["acc_pct"]
        full_row = {"Switched off": "none: full recipe", "Accuracy (%)": float(base_group["acc_pct"].mean()),
                    "Mean change (pp)": float(full_differences.mean()),
                    "Paired std (pp)": float(full_differences.std(ddof=DDOF)),
                    "Pairs": len(base_group)}
        full_row.update({f"Seed {int(seed)} change (pp)": value for seed, value in full_differences.items()})
        ablation = pd.DataFrame([full_row] + sorted(ablation_rows, key=lambda row: row["Mean change (pp)"], reverse=True))
        show_table("GhostNet ablation: switched-off recipe minus full recipe, paired by seed", ablation, digits=3)
        fig, ax = plt.subplots(figsize=(7.8, 4.9))
        ablation_plot = ablation.loc[ablation["Switched off"].ne("none: full recipe")]
        positions = np.arange(len(ablation_plot))
        ax.errorbar(ablation_plot["Mean change (pp)"], positions, xerr=ablation_plot["Paired std (pp)"],
                    fmt="o", color=COLORS["ghostnet"], ecolor=NEUTRAL, elinewidth=1, capsize=3, markersize=6)
        ax.axvline(0, color=SPINE, linewidth=1)
        ax.set_yticks(positions, ablation_plot["Switched off"])
        ax.invert_yaxis()
        axes_style(ax, "GhostNet ablation: mean paired change with sample standard deviation",
                   "Validation accuracy change (percentage points)", "Component switched off", value_axis="x")
        show_figure(fig)

        ema4 = s4.loc[s4["ema_enabled"] & s4["raw_pct"].notna()].copy()
        ema4["gain_pp"] = ema4["acc_pct"] - ema4["raw_pct"]
        ema4_table = ema4.groupby("n_epochs")["gain_pp"].agg(["mean", "std", "count"]).reset_index()
        show_table("EMA minus raw weights of the same training run", ema4_table.rename(columns={
            "n_epochs": "Epochs", "mean": "Mean gain (pp)", "std": "Paired std (pp)", "count": "Pairs"}), digits=3)
    ''')
    md("""
        The best-so-far curves are single-seed results, so they sit above the 3-seed means of the same recipes:
        picking the best of many noisy runs is optimistic, which is why the leading recipes were confirmed.

        The recipe improved accuracy at a controlled common length. Extending the selected recipe produced a
        much smaller gain, so the preferred length is weakly supported. The recipe was tuned for the screening
        length, and stronger regularisation for longer schedules was not searched separately.

        The ablation compares matched seeds after switching components off. Its effects overlap and do not
        establish that each component is individually necessary. Crop was not isolated by this ablation.
        TPE marginal averages and importance scores are observational hints; the ablation is the controlled evidence.
        EMA did not show a reliable paired gain, even though it appeared in the strongest searched recipes.
    """)
    md("""
        ## 5. Cross-validation and the final choice

        The decision rule below is reproduced verbatim from `final_config.json`. The first round screened the
        configurations using a fixed seed. The second round compared the finalists on shared folds and seeds.
        Its model comparison uses the logged last-epoch accuracy, including EMA; the final raw-weight estimate
        is shown separately after the EMA decision.
    """)
    code(r'''
        display(HTML("<h4>Decision rule fixed before the results</h4><pre>" + escape(final_config["rule"]) + "</pre>"))
        s5 = runs.loc[runs["plan"].eq("stage5_cv") & runs["split"].eq("cv")].copy()
        round1_rows = []
        for saved in selection["ranking"]:
            group = config_rows(s5.loc[s5["seed"].eq(0)], saved["name"], len(cv_keys))
            result = summary(group["acc_pct"])
            round1_rows.append({"Configuration": saved["name"], "Model": FAMILY[group.iloc[0]["family"]],
                                "Params": int(group.iloc[0]["params"]), "Epochs": int(group.iloc[0]["n_epochs"]),
                                "Mean (%)": result["mean"], "Fold std (pp)": result["std"],
                                "Folds": result["n"], "Recipe": group.iloc[0]["tags"]["desc"]})
        round1 = pd.DataFrame(round1_rows).sort_values("Mean (%)", ascending=False)
        show_table("Round one: fixed-seed cross-validation", round1)

        round2_rows, finalist_folds = [], {}
        for name in selection["top2"]:
            group = config_rows(s5, name, len(cv_keys) * 3)
            assert not group.duplicated(["fold", "seed"]).any()
            assert set(group["fold"]) == set(range(len(cv_keys))) and set(group["seed"]) == {0, 1, 2}
            by_fold = group.groupby("fold")["acc_pct"].mean().sort_index()
            by_seed = group.groupby("seed")["acc_pct"].mean().sort_index()
            finalist_folds[name] = by_fold
            row = {"Configuration": name, "Model": FAMILY[group.iloc[0]["family"]],
                   "Mean (%)": float(group["acc_pct"].mean()), "Std over fold means (pp)": summary(by_fold)["std"],
                   "Std over seed means (pp)": summary(by_seed)["std"], "Runs": len(group)}
            row.update({f"Fold {int(fold)} (%)": value for fold, value in by_fold.items()})
            round2_rows.append(row)
        round2 = pd.DataFrame(round2_rows).sort_values("Mean (%)", ascending=False)
        show_table("Round two: all folds and seeds, using the logged weights", round2, digits=3)

        winner_name = final_config["name"]
        other_name = next(name for name in selection["top2"] if name != winner_name)
        paired_folds = finalist_folds[winner_name] - finalist_folds[other_name]
        paired_summary = summary(paired_folds)
        paired_table = pd.DataFrame({"Fold": paired_folds.index.astype(int),
                                     "MobileNetV2 minus GhostNet (pp)": paired_folds.to_numpy()})
        show_table("Paired differences between finalist fold means", paired_table, digits=3)
        show_table("Paired comparison summary", [{"Mean gap (pp)": paired_summary["mean"],
                   "Paired fold std (pp)": paired_summary["std"], "Paired folds": paired_summary["n"],
                   "Tie by the saved rule": abs(paired_summary["mean"]) < paired_summary["std"],
                   "Selected model": FAMILY[final_config["model"]["arch"]]}], digits=3)

        fig, ax = plt.subplots(figsize=(7.8, 4.7))
        ends = []
        for name in (winner_name, other_name):
            family = config_rows(s5, name).iloc[0]["family"]
            values = finalist_folds[name]
            ax.plot(values.index.astype(int), values, color=COLORS[family], marker="o", label=FAMILY[family])
            ends.append((FAMILY[family], int(values.index[-1]), float(values.iloc[-1])))
        ax.set_xticks([int(fold) for fold in paired_folds.index])
        ax.set_xlim(-0.1, max(paired_folds.index) + 1.6)
        end_labels(ax, ends, 0.15, 0.07)
        axes_style(ax, "Finalist accuracy on the shared validation folds", "Validation fold",
                   "Mean validation accuracy across seeds (%)")
        ax.legend(loc="lower right")
        show_figure(fig)
    ''')
    code(r'''
        winner_runs = config_rows(s5, winner_name, len(cv_keys) * 3)
        assert winner_runs["raw_pct"].notna().all()
        winner_ema = summary(winner_runs["acc_pct"] - winner_runs["raw_pct"])
        raw_folds = winner_runs.groupby("fold")["raw_pct"].mean().sort_index()
        raw_summary = summary(raw_folds)
        show_table("Winner: EMA compared with raw weights on the same runs", [{
            "Model": FAMILY[final_config["model"]["arch"]], "Pairs": winner_ema["n"],
            "EMA minus raw mean (pp)": winner_ema["mean"], "Paired std (pp)": winner_ema["std"],
            "Keep EMA by the rule": winner_ema["mean"] > winner_ema["std"],
            "Raw-weight CV mean (%)": raw_summary["mean"], "Raw fold-mean std (pp)": raw_summary["std"],
        }], digits=3)

        posthoc = pd.read_csv(ROOT / "logs/pipelines/stage5_cv/posthoc.csv")
        # Join by configuration, fold and seed, never by row order or a fresh evaluation.
        posthoc = posthoc[["name", "fold", "seed", "acc_logged", "acc_float32", "acc_flip"]]
        assert not posthoc.duplicated(["name", "fold", "seed"]).any()
        posthoc = s5[["name", "fold", "seed", "final_val_acc"]].merge(
            posthoc, on=["name", "fold", "seed"], how="left", validate="one_to_one")
        assert len(posthoc) == len(s5) and posthoc[["acc_logged", "acc_float32", "acc_flip"]].notna().all().all()
        assert np.allclose(posthoc["acc_logged"], posthoc["final_val_acc"], atol=1e-12, rtol=0)
        posthoc["gain_pp"] = (posthoc["acc_flip"] - posthoc["acc_float32"]) * 100
        flip_rows = []
        for label, group in (("All CV runs", posthoc),
                             ("Final configuration", posthoc.loc[posthoc["name"].eq(winner_name)])):
            result = summary(group["gain_pp"])
            flip_rows.append({"Scope": label, "Runs": result["n"], "Mean flip gain (pp)": result["mean"],
                              "Paired std (pp)": result["std"], "Runs improved": int(group["gain_pp"].gt(0).sum()),
                              "Float32 plain mean (%)": float(group["acc_float32"].mean() * 100),
                              "Float32 flip mean (%)": float(group["acc_flip"].mean() * 100)})
        flip_summary = pd.DataFrame(flip_rows).set_index("Scope")
        show_table("Flip averaging: paired float32 results on the saved EMA weights", flip_summary.reset_index(), digits=3)
    ''')
    md("""
        The gap between the finalists was smaller than the standard deviation of their paired fold differences.
        The simplicity rule fixed in advance therefore selected MobileNetV2. Among these finalists it used fewer
        parameters and no MixUp. Its slightly higher mean does not establish that the family is intrinsically better.

        EMA was dropped because its paired gain did not clear the saved rule. The raw-weight cross-validation
        estimate above therefore describes the final training recipe. The flip gain is `acc_flip - acc_float32`,
        comparing inference choices at the same precision, rather than subtracting the logged mixed-precision result.
        These extra saved evaluations used EMA weights. Raw-weight flip cross-validation is unavailable, so the
        raw estimate and the EMA flip gain should not be combined into a measured raw-plus-flip result.

        Flip averaging was decided after cross-validation and before the official test set was opened,
        and it was written into the code before the final training run, so the test result could not influence it.
    """)
    md("""
        ## 6. Final model

        The selected configuration was retrained once on the full training set. The seed and training length
        were fixed before this run. There was no validation set and no checkpoint selection. The settings below
        come from `final_config.json`; training metrics come from the completed full-training CSV row.
        Training accuracy is measured on augmented training batches, not on a separate evaluation set.
    """)
    code(r'''
        final_weights = log_json("logs/pipelines/stage6_final/final_weights.json")
        full_runs = runs.loc[runs["plan"].eq("stage6_final") & runs["split"].eq("full")]
        assert len(full_runs) == 1
        final_run = full_runs.iloc[0]
        assert final_run["model"] == final_config["model"] and final_run["train"] == final_config["train"]
        assert int(final_run["params"]) == int(final_weights["params"])
        settings = [{"Scope": "Model", "Setting": key, "Value": json.dumps(value)}
                    for key, value in final_config["model"].items()]
        settings += [{"Scope": "Training", "Setting": key, "Value": json.dumps(value)}
                     for key, value in final_config["train"].items()]
        show_table("Final architecture and training settings", settings)
        final_metrics = [
            {"Metric": "Training images", "Value": f'{stats["n_images"]:,}'},
            {"Metric": "Validation images", "Value": "0 (full split)"},
            {"Metric": "Fixed training seed", "Value": str(int(final_run["seed"]))},
            {"Metric": "Epochs", "Value": str(int(final_run["n_epochs"]))},
            {"Metric": "Parameters", "Value": f'{int(final_weights["params"]):,}'},
            {"Metric": "Flip averaging fixed before test", "Value": str(final_weights["flip_average"])},
            {"Metric": "Training time (s)", "Value": f'{final_run["train_time_s"]:.1f}'},
            {"Metric": "Training time (min)", "Value": f'{final_run["train_time_s"] / 60:.2f}'},
            {"Metric": "Time per epoch (s)", "Value": f'{final_run["time_per_epoch_s"]:.2f}'},
            {"Metric": "Final training loss", "Value": f'{final_run["final_train_loss"]:.6f}'},
            {"Metric": "Final augmented training accuracy (%)", "Value": f'{final_run["final_train_acc"] * 100:.3f}'},
        ]
        show_table("Full-training run", final_metrics)
    ''')
    md("""
        ## 7. Official test result

        This section reads only `test_result.json`, the saved record of the single official test evaluation.
        No test images, labels, weights or prediction files are loaded here. The CPU float32 result through
        the final forward method is the official result. Accuracy without flip averaging was recorded for
        the write-up only. The test number was not used for any decision.
    """)
    code(r'''
        test = log_json("logs/pipelines/stage6_final/test_result.json")
        confusion = np.asarray(test["confusion_matrix"], dtype=int)
        class_names = stats["class_names"]
        assert confusion.shape == (len(class_names), len(class_names))
        assert int(confusion.sum()) == test["n_images"]
        assert np.isclose(confusion.trace() / confusion.sum(), test["accuracy"])
        recall = confusion.diagonal() / confusion.sum(axis=1) * 100
        assert np.allclose(recall, np.asarray(test["per_class_recall"]) * 100)
        show_table("Saved official test result", [{
            "Official CPU accuracy (%)": test["accuracy"] * 100,
            "Without flip, record only (%)": test["accuracy_plain_for_record"] * 100,
            "GPU accuracy (%)": test["accuracy_gpu"] * 100,
            "CPU/GPU prediction agreement (%)": test["gpu_cpu_agreement"] * 100,
            "Correct images": int(confusion.trace()), "Test images": test["n_images"],
            "Parameters": test["params"], "Precision": test["dtype"], "Flip averaging": test["flip_average"],
        }])
        show_table("Per-class recall on the official test set", pd.DataFrame({
            "Class": class_names, "Correct": confusion.diagonal(), "Images": confusion.sum(axis=1),
            "Recall (%)": recall}))
        confusion_table = pd.DataFrame(confusion, index=class_names, columns=class_names)
        show_table("Confusion counts: rows are true classes, columns are predictions",
                   confusion_table.rename_axis("True / predicted").reset_index())

        cmap = LinearSegmentedColormap.from_list("coursework_blues", ["#eef4fc", "#0d3f85"])
        norm_counts = PowerNorm(gamma=0.35, vmin=0, vmax=int(confusion.max()))
        fig, ax = plt.subplots(figsize=(7.8, 6.7))
        ax.imshow(confusion, cmap=cmap, norm=norm_counts, interpolation="nearest")
        ticks = np.arange(len(class_names))
        ax.set_xticks(ticks, class_names, rotation=50, ha="right", fontsize=8.5)
        ax.set_yticks(ticks, class_names, fontsize=8.5)
        ax.set(title="Official test confusion matrix: counts for every class pair",
               xlabel="Predicted class (counts in cells)", ylabel="True class (counts in cells)")
        for i, j in np.ndindex(confusion.shape):
            red, green, blue, _ = cmap(norm_counts(confusion[i, j]))
            luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            ax.text(j, i, str(confusion[i, j]), ha="center", va="center", fontsize=8,
                    color=BG if luminance < 0.5 else TEXT)
        show_figure(fig)

        off_diagonal = [(int(confusion[i, j]), i, j) for i, j in np.ndindex(confusion.shape) if i != j]
        largest_confusions = sorted(off_diagonal, key=lambda item: (-item[0], item[1], item[2]))[:6]
        display(Markdown("Largest off-diagonal confusions:\n\n" + "\n".join(
            f"- {class_names[i]} to {class_names[j]}: {count} images." for count, i, j in largest_confusions)))
    ''')
    md("""
        ## 8. Decision log

        Each decision below is linked to the evidence available before the official test result.
        Numerical evidence is computed from the same saved records as the tables above.
    """)
    code(r'''
        # Render a Markdown table so the saved output contains the complete decision log.
        plain_mlp = baseline_cv.set_index("name").loc["mlp120_plain"]
        mobile = family_best.set_index("family").loc["mobilenetv2"]
        mobile_scale = scaling.loc[scaling["family"].eq("mobilenetv2")].sort_values("budget")
        first_scale, last_scale = mobile_scale.iloc[0], mobile_scale.iloc[-1]
        mobile_attention = attention.loc[attention["Family"].eq("MobileNetV2")].set_index("Attention")
        mobile_lengths = lengths.loc[lengths["cand"].eq("mbv2")].sort_values("Epochs")
        shortest, longest = mobile_lengths.iloc[0], mobile_lengths.iloc[-1]
        raw_gain = float(longest["mean"] - shortest["mean"])
        flip_all, flip_final = flip_summary.loc["All CV runs"], flip_summary.loc["Final configuration"]
        model = final_config["model"]
        decisions = [
            ("CNN over MLP", "Plain and standard recipes under shared cross-validation",
             f'CNN standard {reference_cv["Mean (%)"]:.2f}% versus MLP plain {plain_mlp["Mean (%)"]:.2f}%; '
             f'{int(reference_cv["Params"]):,} versus {int(plain_mlp["Params"]):,} parameters. Section 2.'),
            ("Use the whole parameter budget", "The same winning shape at smaller and full budgets",
             f'MobileNetV2 rose from {first_scale["mean"]:.2f}% at {int(first_scale["params"]):,} parameters '
             f'to {last_scale["mean"]:.2f}% at {int(last_scale["params"]):,}. Section 3.'),
            ("MobileNetV2 family", "The finalists on identical folds and seeds",
             f'The gap was {paired_summary["mean"]:.3f} points, below the paired std '
             f'{paired_summary["std"]:.3f}. The rule fixed in advance resolved the tie by simplicity; '
             'MobileNetV2 uses fewer parameters and no MixUp. Section 5.'),
            (f'Shape {"-".join(map(str, model["widths"]))}, kernel {model["kernel_size"]}',
             "Depth, expansion, kernel and growth at fitted width",
             f'Best MobileNetV2 shape: {mobile["Mean (%)"]:.2f} +/- {mobile["Seed std (pp)"]:.2f}% '
             f'across {int(mobile["Seeds"])} seeds. Blocks {"-".join(map(str, model["blocks"]))}, '
             f'expansion {model["expansion"]}. Section 3.'),
            ("No attention in the final model", "No attention versus SE, ECA and CBAM at the same budget",
             '; '.join(f'{kind}: {mobile_attention.loc[kind, "Mean (%)"]:.2f}%'
                       for kind in ("none", "se", "eca", "cbam")) +
             '. The small differences do not justify extra attention. Section 3.'),
            ("SGD, OneCycle, smoothing, erasing, crop, flip and dropout", "The planted reference and joint recipe search",
             final_config["desc"] + '. The GhostNet ablation supports the combined regularisation recipe, '
             'but does not isolate crop or prove each component necessary in MobileNetV2. Sections 4 and 6.'),
            (f'{int(final_config["epochs"])} epochs', "Matched-seed length comparison with the selected recipe",
             f'MobileNetV2 gained {raw_gain:.3f} points from {int(shortest["Epochs"])} to {int(longest["Epochs"])} '
             f'epochs; endpoint seed stds were {shortest["std"]:.3f} and {longest["std"]:.3f}. '
             'This is weak evidence for the exact length. Section 4.'),
            ("No EMA", "EMA versus raw weights of the same finalist runs",
             f'Gain {winner_ema["mean"]:.3f} +/- {winner_ema["std"]:.3f} points over {winner_ema["n"]} pairs; '
             f'raw-weight CV {raw_summary["mean"]:.2f} +/- {raw_summary["std"]:.2f}%. Section 5.'),
            ("Flip averaging", "Float32 plain versus averaged original and horizontal-flip logits",
             f'Improved {int(flip_all["Runs improved"])} of {int(flip_all["Runs"])} saved EMA runs; '
             f'final-configuration gain {flip_final["Mean flip gain (pp)"]:.2f} +/- {flip_final["Paired std (pp)"]:.2f} '
             'points. Adopted before test; raw-weight CV with flip was not measured. Section 5.'),
            (f'Retrain on all {stats["n_images"]:,} training images', "The fixed selected recipe after validation was complete",
             f'One full-split run, seed {int(final_run["seed"])}, {int(final_run["n_epochs"])} epochs, '
             'no validation or checkpoint selection. Section 6.'),
            ("One official test evaluation", "Fixed final model, then the guarded official evaluation",
             f'{test["accuracy"] * 100:.2f}% on {test["n_images"]:,} images. '
             'The result was recorded only and did not change any decision. Section 7.'),
        ]
        def markdown_escape(value):
            return str(value).replace("|", r"\|").replace("\n", " ")
        display(Markdown("| Decision | What was compared | Evidence |\n|---|---|---|\n" + "\n".join(
            "| " + " | ".join(markdown_escape(value) for value in row) + " |" for row in decisions)))
    ''')
    md("""
        ## 9. Limitations

        - Recipes were tuned on hold-out images that also occur in the cross-validation folds. Cross-validation
          is therefore slightly optimistic and is not fully independent of the search.
        - The recipe was tuned at the screening length and then lengthened. The length comparison did not retune
          regularisation or establish a sharply preferred stopping budget.
        - The final learning rate is near the lower search boundary and weight decay near the upper boundary.
          Mid-range recipes remained competitive, so the edges do not establish a missed improvement.
        - TPE importance scores reflect an adaptive and confounded sample. They are hints only; the ablation
          provides the controlled evidence and was performed on GhostNet.
        - The test sample has finite sampling variation. The calculation below gives a binomial sampling
          standard deviation for the saved official result, rather than uncertainty from training seeds.
        - Knowledge distillation was not tried. The search also leaves open whether a recipe tuned directly for
          the longer schedule would improve the result.
        - Flip cross-validation used EMA weights, while the final model uses raw weights. The final test record
          shows equal plain and flip accuracies; that observation did not reverse the decision fixed before test.
    """)
    code(r'''
        sampling_std_pp = 100 * math.sqrt(test["accuracy"] * (1 - test["accuracy"]) / test["n_images"])
        show_table("Sampling variation of the official test accuracy", [{
            "Test images": test["n_images"], "Accuracy (%)": test["accuracy"] * 100,
            "Binomial sampling std (pp)": sampling_std_pp}], digits=3)
        display(Markdown(f'The {test["n_images"]:,} test images imply a sampling standard deviation of about '
                         f'{sampling_std_pp:.2f} percentage points at the recorded accuracy.'))
    ''')
    md("""
        ### Consistency checks

        The final cell compares the results computed above with the figures recorded when each stage finished.
        A disagreement fails the cell.
    """)
    code(r'''
        checks = []
        def check(label, actual, expected, tolerance=0.015):
            actual = float(actual)
            ok = math.isfinite(actual) and abs(actual - expected) <= tolerance
            checks.append((label, actual, expected, tolerance, ok))

        cv2_index = baseline_cv.set_index("name")
        for name, mean_expected, std_expected in [
            (reference_name, 92.40, 0.43),
            ("cnn16-32-64_plain", 90.40, 1.33),
            ("mlp120_plain", 88.77, 0.32),
        ]:
            check(f'Stage 2 {name}: mean', cv2_index.loc[name, "Mean (%)"], mean_expected)
            check(f'Stage 2 {name}: std', cv2_index.loc[name, "Fold std (pp)"], std_expected)

        best_index = family_best.set_index("family")
        for family, expected in [("mobilenetv2", 95.00), ("ghostnet", 94.90), ("shufflenetv2", 94.77),
                                 ("simple_cnn", 94.77), ("resnet", 94.60), ("convmixer", 94.59),
                                 ("convnext", 93.47), ("vit", 91.98)]:
            check(f'Stage 3 confirmed {FAMILY[family]}', best_index.loc[family, "Mean (%)"], expected)
        cv3_index = architecture_cv.set_index("Family")
        for family, expected in [("MobileNetV2", 94.68), ("GhostNet", 94.57), ("ShuffleNetV2", 94.38)]:
            check(f'Stage 3 CV {family}', cv3_index.loc[family, "Mean (%)"], expected)

        for cand, epochs, expected in [("ghost", 120, 95.66), ("mbv2", 200, 95.61), ("shuffle", 200, 95.55)]:
            group = lengths.loc[lengths["cand"].eq(cand)].sort_values(["mean", "Epochs"], ascending=[False, True])
            check(f'Stage 4 best length {cand}: accuracy', group.iloc[0]["mean"], expected)
            check(f'Stage 4 best length {cand}: epochs', group.iloc[0]["Epochs"], epochs, 0)

        round2_index = round2.set_index("Configuration")
        check("Stage 5 MobileNetV2 logged mean", round2_index.loc["mbv2-e3416c4c_e200", "Mean (%)"], 95.31)
        check("Stage 5 GhostNet logged mean", round2_index.loc["ghost-b8de1dae_e120", "Mean (%)"], 95.30)
        check("Stage 5 paired gap", paired_summary["mean"], 0.015, 0.002)
        check("Stage 5 paired std", paired_summary["std"], 0.124, 0.002)
        check("Final raw-weight CV mean", raw_summary["mean"], 95.30)
        check("Final raw-weight CV fold std", raw_summary["std"], 0.14)
        check("Flip: runs available", flip_summary.loc["All CV runs", "Runs"], 45, 0)
        check("Flip: runs improved", flip_summary.loc["All CV runs", "Runs improved"], 45, 0)
        check("Flip: overall mean gain", flip_summary.loc["All CV runs", "Mean flip gain (pp)"], 0.22, 0.01)
        check("Flip: final-configuration mean gain", flip_summary.loc["Final configuration", "Mean flip gain (pp)"], 0.24, 0.01)
        check("Official test accuracy", test["accuracy"] * 100, 95.46)
        check("Final parameter count", final_weights["params"], 98450, 0)
        for label, actual, expected, tolerance, ok in checks:
            print(f'{"PASS" if ok else "FAIL"}: {label}: computed {actual:.6f}, '
                  f'summary {expected:g}, tolerance {tolerance:g}')
        failures = [label for label, _, _, _, ok in checks if not ok]
        assert not failures, "Summary mismatches: " + "; ".join(failures)
        print("all checks passed")
    ''')
    return nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "title": "COMP64501 coursework: hyperparameter search, student 14431384",
    })


def main():
    root = Path.cwd()
    if not (root / "logs/experiments.csv").is_file():
        raise SystemExit("Run this module from the repository root containing logs/experiments.csv")
    notebook = build_notebook(root)
    nbformat.validate(notebook)
    target = root / "hyperparam_search_14431384.ipynb"
    nbformat.write(notebook, target)
    print("Wrote hyperparam_search_14431384.ipynb (unexecuted)")


if __name__ == "__main__":
    main()
