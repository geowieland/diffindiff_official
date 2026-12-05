#-----------------------------------------------------------------------
# Name:        Example_03_Two-way_FE_DiD_staggered (diffindiff package)
# Purpose:     Example 03 for the diffindiff package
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
from diffindiff.didanalysis import did_analysis



# Effect of a nighttime curfew and other NPI in Hesse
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