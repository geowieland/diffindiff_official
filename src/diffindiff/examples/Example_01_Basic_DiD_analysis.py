#-----------------------------------------------------------------------
# Name:        Example_01_Basic_DiD_analysis (diffindiff package)
# Purpose:     Example 01 for the diffindiff package
# Author:      Thomas Wieland 
#              ORCID: 0000-0001-5168-9846
#              mail: geowieland@googlemail.com              
# Version:     1.0.0
# Last update: 2026-12-05 10:15
# Copyright (c) 2025-2026 Thomas Wieland
#-----------------------------------------------------------------------


"""
Please note that this script is an example for the use of some functions of the diffindiff package. 
Although the data is real (i.e., non-simulated), no results relevant to the real world can be derived from it.
In an actual study, different data and different model specifications might be used. 
The application here is for illustrative purposes only.
"""


from pathlib import Path
import pandas as pd
from diffindiff.diddata import create_groups, create_treatment, merge_data, create_data


# Effect of a curfew in German counties in the first
# wave of the COVID-19 pandemic (DiD pre-post analysis)
# Outcome variable: cumulative SARS-CoV-2 infections per 100,000 inhabitants

curfew_DE = pd.read_csv(
    Path(__file__).parent / "data" / "curfew_DE.csv",
    sep=";",
    decimal=","
)
# Dataset with daily and cumulative SARS-CoV-2 infections of German counties
# Data source: Wieland (2020) https://doi.org/10.18335/region.v7i2.324

curfew_groups=create_groups(
    treatment_group= 
        curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
    control_group= 
        curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"]
    )
# Creating treatment and control group
# "Bundesland" (=federal state): 9 = Bavaria, 10 = Saarland, 14 = Saxony

curfew_groups.summary()
# Groups summary

curfew_treatment_prepost=create_treatment(
    study_period=["2020-03-01", "2020-05-15"],
    treatment_period=["2020-03-21", "2020-05-05"],
    freq = "D",
    pre_post = True
    )
# Creating treatment
# Curfew from March 21, 2020, to May, 5, 2020

curfew_treatment_prepost.summary()
# Treatment summary

curfew_data_prepost_merge=merge_data(
    outcome_data=curfew_DE,
    unit_id_col="county",
    time_col="infection_date",
    outcome_col="infections_cum_per100000",
    diff_groups=curfew_groups,
    diff_treatment=curfew_treatment_prepost
    )

curfew_data_prepost_merge.summary()
# Summary of created data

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

curfew_data_prepost.summary()
# Summary of created data

curfew_model_prepost=curfew_data_prepost.analysis(verbose=True)
# Model analysis of created data

print(curfew_model_prepost.treatment_effects())
# Show treatment effects

print(curfew_model_prepost.fixed_effects())
# Show fixed effects (not included in model)

print(curfew_model_prepost.covariates())
# Show covariates (not included in model)

curfew_model_prepost.summary()
# Model summary

print(curfew_model_prepost.didmodel().summary())
# Access statsmodels OLS object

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