#-----------------------------------------------------------------------
# Name:        diffindiff_comparison (diffindiff package)
# Purpose:     Comparing diffindiff basic functions with other packages
# Author:      Thomas Wieland 
#              ORCID: 0000-0001-5168-9846
#              mail: geowieland@googlemail.com              
# Version:     1.0.0
# Last update: 2026-12-30 12:02
# Copyright (c) 2026 Thomas Wieland
#-----------------------------------------------------------------------


from pathlib import Path
import pandas as pd
from diffindiff.didanalysis import did_analysis
from diffindiff.diddata import create_groups, create_treatment, merge_data, create_data


# Example 1: Effect of a curfew in German counties in the first
# wave of the COVID-19 pandemic (DiD pre-post analysis)
# Outcome variable: cumulative SARS-CoV-2 infections per 100,000 inhabitants


curfew_DE = pd.read_csv(
    Path(__file__).parent / "data" / "curfew_DE.csv",
    sep=";",
    decimal=","
)
# Dataset with daily and cumulative SARS-CoV-2 infections of German counties
# Data source: Wieland (2020) https://doi.org/10.18335/region.v7i2.324

curfew_data_prepost=create_data(
    outcome_data=curfew_DE,
    unit_id_col="county",
    time_col="infection_date",
    outcome_col="infections_cum_per100000",
    treatment_group= 
        curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
    control_group= 
        curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"],
    study_period=["2020-03-01", "2020-05-15"],
    treatment_period=["2020-03-21", "2020-05-05"],
    freq="D",
    pre_post=True,
    after_treatment_period = False
    )
# Creating DiD treatement dataset by defining groups and
# treatment time at once

curfew_model_prepost=curfew_data_prepost.analysis(verbose=True)
# Model analysis of created data

print(curfew_model_prepost.treatment_effects())
# Show treatment effects

curfew_model_prepost.summary()
# Model summary

print(curfew_model_prepost.fit_metrics())
# Show model fit metrics

curfew_model_prepost.plot(
    x_label="Timepoint",
    y_label="Cumulative infections per 100,000",
    plot_title="Curfew effectiveness pre-post - Groups over time",
    plot_observed=False,
    lines_col=[None,None,"blue","orange"],
    lines_labels=[None,None,"Treatment group","Control group","Treatment group CI","Control group CI"],
    lines_style=[None,None,"solid","solid"]
    )
# Plot DiD pre vs. post results
# with user-determined style

curfew_model_prepost.plot(
    x_label="Timepoint",
    y_label="Cumulative infections per 100,000",
    plot_title="Curfew effectiveness pre-post - Groups over time",
    lines_col=[None,None,"blue","orange"],
    lines_labels=[None,None,"Treatment group","Control group","Treatment group CI", "Control group CI"],
    pre_post_barplot=True
    )
# Plot DiD pre vs. post results
# with user-determined style

curfew_model_prepost.plot_treatment_effects(
    x_label="Coefficients with 95% CI",
    plot_title="Curfew effectiveness pre-post - DiD effects"
    )
# plot effects

curfew_model_prepost.plot_treatment_effects(
    x_label="Coefficients with 95% CI",
    plot_title="Curfew effectiveness pre-post - DiD effects",
    scale_plot=False
    )
# plot effects

# Same analysis with after-treatment period (follow-up):

curfew_data_prepost_AT=create_data(
    outcome_data=curfew_DE,
    unit_id_col="county",
    time_col="infection_date",
    outcome_col="infections_cum_per100000",
    treatment_group= 
        curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
    control_group= 
        curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"],
    study_period=["2020-03-01", "2020-05-15"],
    treatment_period=["2020-03-21", "2020-05-05"],
    freq="D",
    pre_post=True,
    after_treatment_period = True
    )
# Creating DiD treatement dataset by defining groups and
# treatment time at once

curfew_data_prepost_AT.summary()
# Summary of created data

curfew_model_prepost_AT=curfew_data_prepost_AT.analysis(verbose=True)
# Model analysis of created data

curfew_model_prepost_AT.summary()
# Model summary

curfew_model_prepost_AT.plot(
    x_label="Timepoint",
    y_label="Cumulative infections per 100,000",
    plot_title="Curfew effectiveness pre-post - Groups over time",
    plot_observed=False,
    lines_col=[None,None,"blue","orange"],
    lines_labels=[None,None,"Treatment group","Control group","Treatment group CI","Control group CI"],
    lines_style=[None,None,"solid","solid"]
    )
# Plot DiD pre vs. post results
# with user-determined style

curfew_model_prepost_AT.plot(
    x_label="Timepoint",
    y_label="Cumulative infections per 100,000",
    plot_title="Curfew effectiveness pre-post - Groups over time",
    lines_col=[None,None,"blue","orange"],
    lines_labels=[None,None,"Treatment group","Control group","Treatment group CI", "Control group CI"],
    pre_post_barplot=True
    )
# Plot DiD pre vs. post results
# with user-determined style


"""
Used GitHub Copilot

Prompt (translated):
Take a look at how the `diffindiff` package is used in `diffindiff_comparison.py`. 
Replicate the ENTIRE analysis—including dataset construction, plots, and model goodness-of-fit statistics—using 
the `pyfixest` package (along with any other packages you may need). 
Place the code directly below.
"""



#-----------------------------------------------------------------------
# Pyfixest comparison
#-----------------------------------------------------------------------

import matplotlib.pyplot as plt
import numpy as np
import pyfixest as pf


def pyfixest_fit_metrics(model, outcome_col):
    """Return selected goodness-of-fit statistics for a pyfixest model."""

    residuals = np.asarray(model.resid())
    observed = np.asarray(model._data[outcome_col])
    centered = observed - observed.mean()
    r2 = 1.0 - np.sum(residuals ** 2) / np.sum(centered ** 2)

    metrics = {
        "Observations": int(model._N),
        "Parameters": int(model._k),
        "RMSE": float(np.sqrt(np.mean(residuals ** 2))),
        "R-squared": r2,
    }
    if hasattr(model, "_r2_within"):
        metrics["Within R-squared"] = float(model._r2_within)
    return pd.DataFrame(
        {"Statistic": list(metrics),
         "Value": list(metrics.values())}
    )


def pyfixest_plot_group_means(data, outcome_col, title):
    """Plot treatment and control group means over time."""

    plot_data = (
        data.assign(time=pd.to_datetime(data["t"]))
        .groupby(["time", "TG"], as_index=False)[outcome_col]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    plot_data["se"] = plot_data["std"] / np.sqrt(plot_data["count"])

    fig, ax = plt.subplots(figsize=(8, 5))
    for tg, label, color in [(1, "Treatment group", "tab:blue"),
                             (0, "Control group", "tab:orange")]:
        subset = plot_data.loc[plot_data["TG"] == tg]
        ax.plot(subset["time"], subset["mean"], marker="o",
                label=label, color=color)
        ax.fill_between(
            subset["time"],
            subset["mean"] - 1.96 * subset["se"],
            subset["mean"] + 1.96 * subset["se"],
            alpha=0.18,
            color=color,
        )

    ax.set_title(title)
    ax.set_xlabel("Timepoint")
    ax.set_ylabel("Cumulative infections per 100,000")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    plt.show()
    return fig


def pyfixest_plot_coefficients(model, coefficients, title):
    """Plot selected coefficients with 95% confidence intervals."""

    tidy = model.tidy()
    rows = []
    ci_low_col = "2.5%"
    ci_high_col = "97.5%"

    for coefficient in coefficients:
        if coefficient not in tidy.index:
            continue
        estimate = float(tidy.loc[coefficient, "Estimate"])
        ci_low = float(tidy.loc[coefficient, ci_low_col])
        ci_high = float(tidy.loc[coefficient, ci_high_col])
        rows.append((coefficient, estimate, ci_low, ci_high))

    if not rows:
        return None

    names = [row[0] for row in rows]
    estimates = np.array([row[1] for row in rows])
    ci_lows = np.array([row[2] for row in rows])
    ci_highs = np.array([row[3] for row in rows])

    fig, ax = plt.subplots(figsize=(8, 2.5 + 0.5 * len(rows)))
    y_positions = np.arange(len(rows))
    ax.errorbar(
        estimates,
        y_positions,
        xerr=np.vstack([estimates - ci_lows, ci_highs - estimates]),
        fmt="o",
        capsize=5,
        color="tab:blue",
    )
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(names)
    ax.set_xlabel("Coefficients with 95% CI")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    plt.show()
    return fig


# Build both analysis datasets independently from the raw curfew data.
# The pyfixest section does not call any diffindiff function or recycled
# diffindiff model data.

study_start = "2020-03-01"
study_end = "2020-05-15"
treatment_start = "2020-03-21"
treatment_end = "2020-05-05"
outcome_col = "infections_cum_per100000"

treated_counties = curfew_DE.loc[
    curfew_DE["Bundesland"].isin([9, 10, 14]),
    "county",
].drop_duplicates()

def build_pyfixest_dataset(pre_post, after_treatment_period):
    if pre_post and not after_treatment_period:
        selected_dates = [treatment_start, treatment_end]
        date_to_tt = {treatment_start: 0, treatment_end: 1}
        date_to_att = {treatment_start: 0, treatment_end: 0}
    elif pre_post and after_treatment_period:
        selected_dates = [study_start, treatment_end, study_end]
        date_to_tt = {study_start: 0, treatment_end: 1, study_end: 0}
        date_to_att = {study_start: 0, treatment_end: 0, study_end: 1}
    else:
        raise ValueError("The comparison supports only pre-post datasets.")

    data = curfew_DE.loc[
        curfew_DE["infection_date"].isin(selected_dates),
        ["county", "infection_date", outcome_col],
    ].copy()
    data["unit"] = data["county"].astype("string")
    data["t"] = pd.to_datetime(data["infection_date"])
    data["TG"] = data["county"].isin(treated_counties).astype(int)
    data["TT"] = data["t"].dt.strftime("%Y-%m-%d").map(date_to_tt).astype(int)
    data["ATT"] = data["t"].dt.strftime("%Y-%m-%d").map(date_to_att).astype(int)
    data["TGxTT"] = data["TG"] * data["TT"]
    data["TGxATT"] = data["TG"] * data["ATT"]
    data = data.dropna(subset=[outcome_col]).copy()

    balanced_counts = data.groupby("unit", observed=True).size()
    if not balanced_counts.eq(len(selected_dates)).all():
        raise ValueError("Independent pyfixest dataset is not balanced.")
    if data["unit"].nunique() == 0:
        raise ValueError("Independent pyfixest dataset contains no units.")
    return data


pyfixest_prepost_data = build_pyfixest_dataset(
    pre_post=True,
    after_treatment_period=False,
)
pyfixest_prepost_AT_data = build_pyfixest_dataset(
    pre_post=True,
    after_treatment_period=True,
)

print("\nPyfixest assembled data - pre/post")
print("Units:", pyfixest_prepost_data["unit"].nunique())
print("Observations:", len(pyfixest_prepost_data))
print(pyfixest_prepost_data.head())
print(pyfixest_prepost_data.describe(include="all").T)

print("\nPyfixest assembled data - with after-treatment period")
print("Units:", pyfixest_prepost_AT_data["unit"].nunique())
print("Observations:", len(pyfixest_prepost_AT_data))
print(pyfixest_prepost_AT_data.head())
print(pyfixest_prepost_AT_data.describe(include="all").T)

# Identical specification to diffindiff:
# Y ~ TGxTT + TG + TT
# Y ~ TGxTT + TGxATT + TG + TT + ATT
pyfixest_prepost_model = pf.feols(
    f"{outcome_col} ~ TG + TT + TGxTT",
    data=pyfixest_prepost_data,
    vcov="iid",
)

pyfixest_prepost_AT_model = pf.feols(
    f"{outcome_col} ~ TG + TT + ATT + TGxTT + TGxATT",
    data=pyfixest_prepost_AT_data,
    vcov="iid",
)

print("\nPyfixest pre/post model")
pyfixest_prepost_model.summary()
print("\nTreatment-effect estimate:")
print(pyfixest_prepost_model.tidy().loc["TGxTT"])

print("\nPyfixest model fit statistics:")
print(pyfixest_fit_metrics(pyfixest_prepost_model, outcome_col).to_string(index=False))

print("\nPyfixest pre/post + follow-up model")
pyfixest_prepost_AT_model.summary()
print("\nTreatment-effect estimates:")
print(pyfixest_prepost_AT_model.tidy().loc[["TGxTT", "TGxATT"]])

print("\nPyfixest follow-up model fit statistics:")
print(pyfixest_fit_metrics(pyfixest_prepost_AT_model, outcome_col).to_string(index=False))

pf.etable(
    [pyfixest_prepost_model, pyfixest_prepost_AT_model],
    coef_fmt="b (se)",
    signif_code=[0.001, 0.01, 0.05],
)

pyfixest_plot_group_means(
    pyfixest_prepost_data,
    outcome_col,
    "Pyfixest curfew effectiveness pre-post - Groups over time",
)
pyfixest_plot_group_means(
    pyfixest_prepost_AT_data,
    outcome_col,
    "Pyfixest curfew effectiveness with follow-up - Groups over time",
)

def pyfixest_plot_prepost_barplot(data, outcome_col, title):
    plot_data = (
        data.groupby(["TG", "TT"], as_index=False)[outcome_col]
        .mean()
        .pivot(index="TG", columns="TT", values=outcome_col)
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    positions = np.arange(2)
    width = 0.35
    ax.bar(
        positions - width / 2,
        [plot_data.loc[0, 0], plot_data.loc[0, 1]],
        width,
        label="Control group",
        color="tab:orange",
    )
    ax.bar(
        positions + width / 2,
        [plot_data.loc[1, 0], plot_data.loc[1, 1]],
        width,
        label="Treatment group",
        color="tab:blue",
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(["Before treatment", "During treatment"])
    ax.set_xlabel("Timepoint")
    ax.set_ylabel("Cumulative infections per 100,000")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    plt.show()
    return fig


pyfixest_plot_prepost_barplot(
    pyfixest_prepost_data,
    outcome_col,
    "Pyfixest curfew effectiveness pre-post - Barplot",
)

def pyfixest_plot_followup_barplot(data, outcome_col, title):
    plot_data = (
        data.assign(time=data["t"].dt.strftime("%Y-%m-%d"))
        .groupby(["time", "TG"], as_index=False)[outcome_col]
        .mean()
        .pivot(index="TG", columns="time", values=outcome_col)
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    positions = np.arange(3)
    width = 0.35
    labels = ["Before treatment", "During treatment", "After treatment"]
    ax.bar(
        positions - width / 2,
        [plot_data.loc[0, "2020-03-01"], plot_data.loc[0, "2020-05-05"],
         plot_data.loc[0, "2020-05-15"]],
        width,
        label="Control group",
        color="tab:orange",
    )
    ax.bar(
        positions + width / 2,
        [plot_data.loc[1, "2020-03-01"], plot_data.loc[1, "2020-05-05"],
         plot_data.loc[1, "2020-05-15"]],
        width,
        label="Treatment group",
        color="tab:blue",
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Timepoint")
    ax.set_ylabel("Cumulative infections per 100,000")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    plt.show()
    return fig


pyfixest_plot_followup_barplot(
    pyfixest_prepost_AT_data,
    outcome_col,
    "Pyfixest curfew effectiveness with follow-up - Barplot",
)

pyfixest_plot_coefficients(
    pyfixest_prepost_model,
    ["TGxTT"],
    "Pyfixest pre-post DiD effect",
)
pyfixest_plot_coefficients(
    pyfixest_prepost_AT_model,
    ["TGxTT", "TGxATT"],
    "Pyfixest treatment and follow-up effects",
)
