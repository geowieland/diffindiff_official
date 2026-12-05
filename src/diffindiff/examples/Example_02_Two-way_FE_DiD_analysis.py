#-----------------------------------------------------------------------
# Name:        Example_02_Two-way_FE_DiD_analysis (diffindiff package)
# Purpose:     Example 02 for the diffindiff package
# Author:      Thomas Wieland 
#              ORCID: 0000-0001-5168-9846
#              mail: geowieland@googlemail.com              
# Version:     1.0.0
# Last update: 2026-12-05 10:16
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
from diffindiff.diddata import create_data


# Effect of a curfew in German counties in the first
# wave of the COVID-19 pandemic 
# (DiD with simultaneous intervention and multi-period panel)
# data: German counties during the first Corona wave
# Outcome variable: cumulative SARS-CoV-2 infections per 100,000 inhabitants


curfew_DE = pd.read_csv(
    Path(__file__).parent / "data" / "curfew_DE.csv",
    sep=";",
    decimal=","
)
# Dataset with daily and cumulative SARS-CoV-2 infections of German counties
# Data source: Wieland (2020) https://doi.org/10.18335/region.v7i2.324


curfew_data=create_data(
    outcome_data=curfew_DE,
    unit_id_col="county",
    time_col="infection_date",
    outcome_col="infections_cum_per100000",
    treatment_group= 
        curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
    control_group= 
        curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"],
    treatment_name="Curfew",
    study_period=["2020-03-01", "2020-05-15"],
    treatment_period=["2020-03-21", "2020-05-05"],
    freq="D"
    )
# Creating DiD dataset by defining groups and treatment time at once
# Treatment curfew in three federal states: Bavaria (9), Saarland (10) and Saxony (14)

curfew_data.summary()
# Summary of created treatment data

curfew_model=curfew_data.analysis(verbose=True)
# Model analysis of created data

curfew_model.summary()
# Model summary

curfew_model.plot(
    y_label="Cumulative infections per 100,000",
    plot_title="Curfew effectiveness - Groups over time",
    plot_observed=True
    )
# Plot observed vs. predicted (means) separated by group (treatment and control)

curfew_model.plot_treatment_effects(
    x_label="Coefficients with 95% CI",
    plot_title="Curfew effectiveness - DiD effects"
    )
# plot effects

curfew_placebo = curfew_model.placebo(
    treatment="Curfew"
    )
# Placebo test with default parameters

curfew_placebo.summary()
# Summary of placebo test


# Two-way-fixed-effects model:

curfew_model_FE=curfew_data.analysis(
    FE_unit=True, 
    FE_time=True,
    verbose = True
    )
# Model analysis of created data with fixed effects for 
# units (FE_unit=True) and time (FE_time=True)

curfew_model_FE_summary = curfew_model_FE.summary()
# Model summary

print(curfew_model_FE.treatment_statistics())
# Print treatment statistics

curfew_model_FE.plot(
    y_label="Cumulative infections per 100,000",
    plot_title="Curfew effectiveness (Two-way FE model) - Groups over time",
    plot_observed=True
    )
# Plot of treatment and control group

fixed_effects = curfew_model_FE.fixed_effects()
# Fixed effects of CHBW_data_model_FE


# Model with demeaned variables:

curfew_model_demean=curfew_data.analysis(
    FE_unit=True, 
    FE_time=True,
    intercept=False,
    demean=True
    )
# Model analysis of created data with demeaned vars instead of 
# fixed effects for units (FE_unit=True) and time (FE_time=True)

curfew_model_demean_summary = curfew_model_demean.summary()
# Model summary