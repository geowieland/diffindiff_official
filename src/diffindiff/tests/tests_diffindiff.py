#-----------------------------------------------------------------------
# Name:        tests_diffindiff (diffindiff package)
# Purpose:     Tests and examples for the diffindiff package
# Author:      Thomas Wieland 
#              ORCID: 0000-0001-5168-9846
#              mail: geowieland@googlemail.com              
# Version:     2.2.4
# Last update: 2027-01-02 11:01
# Copyright (c) 2025-2027 Thomas Wieland
#-----------------------------------------------------------------------


"""
Please note that this tests script is a collection of examples for the use of most functions of the diffindiff package. 
Although the data is real (i.e., non-simulated), no results relevant to the real world can be derived from it.
In an actual study, different data and different model specifications might be used. 
The application here is for illustrative purposes only.
"""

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

curfew_model_prepost_treatment_effects = curfew_model_prepost.treatment_effects()
print(curfew_model_prepost_treatment_effects)
# Show treatment effects

print(curfew_model_prepost_treatment_effects["Estimate"][0])
# Average treatment effect (DiD estimate)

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

curfew_model_prepost_AT_treatment_effects = curfew_model_prepost_AT.treatment_effects()
print(curfew_model_prepost_AT_treatment_effects)
# Show treatment effects

print(curfew_model_prepost_AT_treatment_effects["Estimate"][0])
# Average treatment effect (DiD estimate)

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

counties_DE = pd.read_csv(
    Path(__file__).parent / "data" / "counties_DE.csv",
    sep=";",
    decimal=",",
    encoding='latin1'
)
# Dataset with German county data

curfew_data_prepost_withcov = curfew_data_prepost.add_covariates(
    additional_df=counties_DE, 
    unit_col="county",
    time_col=None, 
    variables=["comm_index", "TourPer1000"])

curfew_data_prepost_withcov.summary()
# Summary of created data

curfew_model_prepost_withcov = curfew_data_prepost_withcov.analysis()
# Model analysis of created data

print(curfew_model_prepost_withcov.covariates())
# Show covariates

print(curfew_model_prepost_withcov.fit_metrics())
# Show model fit metrics

curfew_model_prepost_withcov.summary()
# Model summary


# Example 2: DiD with a simultaneous intervention and multi-period panel
# data: German counties during the first Corona wave
# Outcome variable: cumulative SARS-CoV-2 infections per 100,000 inhabitants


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

curfew_model_treatment_effects = curfew_model.treatment_effects()
print(curfew_model_treatment_effects)
# Show treatment effects

print(curfew_model_treatment_effects["Estimate"][0])
# Average treatment effect (DiD estimate)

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


# Model with after treatment period:

curfew_data_AT = create_data(
    outcome_data = curfew_DE,
    unit_id_col="county",
    time_col = "infection_date",
    outcome_col = "infections_cum_per100000",
    treatment_group = 
        curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
    control_group = 
        curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"],
    study_period = ["2020-03-01", "2020-05-15"],
    treatment_period = ["2020-03-21", "2020-05-05"],
    freq = "D",
    after_treatment_period = True
    )
# Creating DiD treatment dataset and including
# after-treatment period (after_treatment_period=True)

curfew_data_AT.summary()
# Summary of created data

curfew_model_AT = curfew_data_AT.analysis()
# Model analysis of created data with fixed effects for 
# units (FE_unit=True) and time (FE_time=True)

curfew_model_AT.summary()
# Model summary

curfew_model_AT.plot_treatment_effects()
# Model summary

curfew_model_AT.plot(    
    y_label="Cumulative infections per 100,000",
    plot_title="Curfew effectiveness (Two-way FE model with after-treatment period) - Groups over time",
    plot_observed=True
)
# Plot observed vs. predicted (means) separated by group (treatment and control)


# Model with group-specific treatment effects:

curfew_data_withgroups = curfew_data.add_covariates(
    additional_df=counties_DE, 
    unit_col="county",
    time_col=None, 
    variables=["BL"])
# Adding federal state column as covariate

curfew_model_withgroups = curfew_data_withgroups.analysis(
    GTE=True,
    group_by="BL"
    )
# Model analysis of created data

curfew_model_withgroups.summary()
# Model summary

curfew_model_withgroups.plot_treatment_effects()
# Plot of group-specific treatment effects

# Model with two treatments:

curfew_data_extended = curfew_data.add_treatment(
    treatment_name="Contact ban",
    treatment_period=["2020-03-23", "2020-05-04"],
    treatment_group=
        curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"],
    control_group= 
        curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"]
    )
# Adding treatment contact ban in the remaining federal states

curfew_data_extended.summary()
# Summary of extended data

curfew_model_extended=curfew_data_extended.analysis()
# Model analysis of extended data

curfew_model_extended.summary()
# Model summary

curfew_model_extended.plot(
    y_label="Cumulative infections per 100,000",
    plot_title="Curfew and contact ban effectiveness - Groups over time",
    plot_observed=True
    )
# Plot observed vs. predicted (means) separated by group (treatment and control)


# Example 3: Nighttime curfew and other NPI in Hesse
# (Staggered adoption)
# Outcome variable: effective reproduction number R_t (7-day moving average) 
# of SARS-CoV-2 infections in Hesse at the county level

Corona_Hesse = pd.read_excel(
    Path(__file__).parent / "data" / "Corona_Hesse.xlsx",
)
# Test data effective reproduction number and Corona NPI Hesse
# Data source: Wieland (2025) https://doi.org/10.1007/s10389-024-02218-x

Hesse_model1=did_analysis(
    data=Corona_Hesse,
    unit_col="REG_NAME",
    time_col="infection_date",
    treatment_col="Nighttime_curfew",    
    outcome_col="R7_rm",
    intercept=False,
    verbose=True
    )
# Model with staggered adoption (FE automatically)

Hesse_model1.summary()
# Model summary

Hesse_model1.plot(
    treatment="Nighttime_curfew",
    y_label="R_t (mean by group)",
    plot_title="Nighttime curfews in Hesse - Treatment group vs. control group",
    plot_observed=True
    )
# Plot of treatment vs. control group (observed and expected) over time

Hesse_model1.plot_counterfactual(
    treatment="Nighttime_curfew"
    )
# Plot of treatment group fit and counterfactual

Hesse_model1.plot_timeline(
    y_label="Hessian counties",
    plot_title="Nighttime curfews in Hesse - Treatment time",
    treatment_group_only=False
    )
# Plot timeline of intervention by region

Hesse_model2 = did_analysis(
    data = Corona_Hesse,
    unit_col = "REG_NAME",
    time_col = "infection_date",
    treatment_col = "Nighttime_curfew",
    outcome_col = "R7_rm",
    ITT = True,
    )
# same model but including region-specific time trends (ITT=True)

Hesse_model2.summary()
# Model summary

Hesse_model2.plot(
    y_label = "R_t (mean by group)",
    plot_title = "Nighttime curfews in Hesse - Treatment group vs. control group",
    plot_observed=True,
    treatment = "Nighttime_curfew"
    )
# Plot of effects of Hesse_model2

Hesse_model3 = did_analysis(
    data = Corona_Hesse,
    unit_col = "REG_NAME",
    time_col = "infection_date",
    treatment_col = "Nighttime_curfew",
    outcome_col = "R7_rm",
    ITE = True
    )
# Model with individual treatment effects (ITE=True)

Hesse_model3.summary()

Hesse_model3.plot(
    plot_observed=True,
    treatment="Nighttime_curfew"
    )

Hesse_model3.plot_treatment_effects()
# Plot of treatment effects

Hesse_model4=did_analysis(
    data=Corona_Hesse,
    unit_col="REG_NAME",
    time_col="infection_date",
    treatment_col=["Nighttime_curfew", "School_holidays"],    
    outcome_col="R7_rm",
    ITE = True,
    covariates=["vacc_cum", "Alpha_share_ma"]
    )
# Model with two interventions (both staggered adoption)

Hesse_model4.summary()
# Model summary

Hesse_model4.plot_treatment_effects()

Hesse_model5=did_analysis(
    data=Corona_Hesse,
    unit_col="REG_NAME",
    time_col="infection_date",
    treatment_col=["Nighttime_curfew", "Mobility_restrictions", "Retail_closed", "CR_private_2"],
    covariates=["infections_cum", "R7_rm_lag10"],   
    outcome_col="R7_rm"
    )
# Model with four interventions (two staggered, two without control conditions)

Hesse_model5.summary()
# Model summary

Hesse_model6=did_analysis(
    data=Corona_Hesse,
    unit_col="REG_NAME",
    time_col="infection_date",
    treatment_col=["Nighttime_curfew", "School_holidays"],
    covariates=["infections_cum", "R7_rm_lag10"],
    interactions={
        0: {
           "name": "curfew_and_holidays",
           "treatments": ["Nighttime_curfew", "School_holidays"]
           }        
    },
    outcome_col="R7_rm"
    )
# Model with two interventions and one interaction of the two treatments

Hesse_model6.summary()
# Model summary


# Example 4: Mandatory face masks in Jena (Germany) during the first Corona wave
# data: German counties during the first Corona wave
# Outcome variable: cumulative SARS-CoV-2 infections per 100,000 inhabitants

facemasks_data=create_data(
    outcome_data=curfew_DE,
    unit_id_col="county",
    time_col="infection_date",
    outcome_col="infections_cum_per100000",
    treatment_group= 
        curfew_DE.loc[curfew_DE["REG_NAME"] == "Jena"]["county"],
    control_group= 
        curfew_DE.loc[curfew_DE["REG_NAME"] != "Jena"]["county"],
    treatment_name="Mandatory face masks",
    study_period=["2020-03-01", "2020-04-26"],
    treatment_period=["2020-04-06", "2020-04-26"],
    freq="D"
    )
# Creating DiD dataset by defining groups and treatment time at once
# Treatment mandatory face masks in Jena beginning April 6, 2020 (first German city with mandatory face masks)

facemasks_data.summary()
# Summary of created treatment data

facemasks_data_analysis = facemasks_data.analysis(
    FE_unit=True,
    FE_time=True,
    intercept=False,
    verbose=True
    )
# DiD analysis as two-way fixed effects model

facemasks_data_analysis.summary()
# Summary of model results


facemasks_data_analysis_demean = facemasks_data.analysis(
    FE_unit=True,
    FE_time=True,
    intercept=False,
    demean=True,
    verbose=True
    )
# DiD analysis as model with demeaened variables instead of fixed effects

facemasks_data_analysis_demean.summary()
# Summary of model results


facemasks_data_synth = facemasks_data.add_synthetic(process_unit="Jena")
# Add synthetic control for Jena

facemasks_data_synth.summary()
# Summary of synthetic DiD data

print(facemasks_data_synth.get_synthetic_control_weightings())
# Weights

print(facemasks_data_synth.data[0].head)
# Treatment unit with counterfactual (synthetic) control unit

facemasks_data_synth_analysis = facemasks_data_synth.analysis(
    FE_time=True,
    log_outcome=True,
    verbose=True
    )
# Synthetic DiD analysis 

facemasks_data_synth_analysis.summary()
# Summary of model results

facemasks_data_synth_analysis.plot_treatment_effects()
# Plot without retransforming

facemasks_data_synth_analysis.plot_treatment_effects(retransform=True)
# Plot with retransforming (exponentiation)