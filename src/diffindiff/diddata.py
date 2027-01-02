#-----------------------------------------------------------------------
# Name:        diddata (diffindiff package)
# Purpose:     Creating data for Difference-in-Differences Analysis
# Author:      Thomas Wieland 
#              ORCID: 0000-0001-5168-9846
#              mail: geowieland@googlemail.com              
# Version:     2.3.9
# Last update: 2027-01-01 22:08
# Copyright (c) 2024-2027 Thomas Wieland
#-----------------------------------------------------------------------


import warnings
import pandas as pd
import numpy as np
from scipy.optimize import minimize
from datetime import datetime, timedelta
import diffindiff.didanalysis as didanalysis
import diffindiff.didtools as tools
import diffindiff.config as config
import diffindiff.didanalysis_helper as helper


class DiffGroups:

    def __init__(
        self, 
        groups_data: list, 
        groups_config_dict: dict,
        timestamp: dict
        ):

        """
        Container class for treatment/control group data and configuration.

        Parameters
        ----------
        groups_data : list
            List containing group data frames.
        groups_config_dict : dict
            Configuration dictionary for the groups.
        timestamp : dict
            Timestamp metadata.

        Returns
        -------
        None
            Constructor does not return a value; instance is initialized in-place.

        Examples
        --------
        >>> curfew_groups=create_groups(
        ...     treatment_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     control_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"]
        ...     )
        >>> curfew_groups.summary()
        >>> curfew_groups.get_data()
        """

        self.data = [
            groups_data, 
            groups_config_dict,
            timestamp
            ]

    def get_data(self):

        """
        Return the stored groups data.

        Returns
        -------
        list
            The raw groups data stored in the object.
        
        Examples
        --------
        >>> curfew_groups=create_groups(
        ...     treatment_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     control_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"]
        ...     )
        >>> curfew_groups.get_data()
        """

        return self.data[0]

    def get_config(self):

        """
        Return the groups configuration dictionary.

        Returns
        -------
        dict
            Groups configuration.
        
        Examples
        --------
        >>> curfew_groups=create_groups(
        ...     treatment_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     control_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"]
        ...     )
        >>> curfew_groups.get_config()
        """

        return self.data[1]
    
    def get_timestamp(self):

        """
        Return timestamp metadata for the object.

        Returns
        -------
        dict
            Timestamp information.
        
        Examples
        --------
        >>> curfew_groups=create_groups(
        ...     treatment_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     control_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"]
        ...     )
        >>> curfew_groups.get_timestamp()
        """

        return self.data[2]

    def summary(self):

        """
        Print a human-readable summary of the groups configuration.

        Returns
        -------
        DiffGroups
            Returns self to allow method chaining.

        Examples
        --------
        >>> curfew_groups=create_groups(
        ...     treatment_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     control_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"]
        ...     )
        >>> curfew_groups.summary()
        """

        groups_config = self.data[1]

        title = f"{config.DID_DESCRIPTION} {config.GROUPS_DESCRIPTION}"
        total_width = len(title)

        print("=" * total_width)
        print(title)
        print("-" * total_width)

        for key, value in groups_config.items():
            
            if value["treatment_name"] is not None:
                print (f"{config.TREATMENT_DESCRIPTION} {value['treatment_name']}")
            else:
                print (f"{config.TREATMENT_DESCRIPTION} {key+1}")
            
            print (f" {config.UNITS_DESCRIPTION:<{config.DIDDATA_SUMMARY_MAX_WIDTH}} {value['full_sample']} ({round(value['full_sample']/value['full_sample']*100, config.ROUND_PERCENT)} %)")
            print (f" {config.TREATMENT_GROUP_DESCRIPTION:<{config.DIDDATA_SUMMARY_MAX_WIDTH}} {value['treatment_group']} ({round(value['treatment_group']/value['full_sample']*100, config.ROUND_PERCENT)} %)")
            print (f" {config.CONTROL_GROUP_DESCRIPTION:<{config.DIDDATA_SUMMARY_MAX_WIDTH}} {value['control_group']} ({round(value['control_group']/value['full_sample']*100, config.ROUND_PERCENT)} %)")
            
            if groups_config[key]["DDD"]:
                print (f" {config.DDD_GROUP_DESCRIPTION:<{config.DIDDATA_SUMMARY_MAX_WIDTH}} YES")
            else:
                print (f" {config.DDD_GROUP_DESCRIPTION:<{config.DIDDATA_SUMMARY_MAX_WIDTH}} NO")
        
        print("=" * total_width)

        return self

    def add_segmentation(
        self,
        group_benefit: list,
        verbose: bool = False       
        ):
        
        """
        Add a benefit group (segmentation) to existing groups.

        Parameters
        ----------
        group_benefit : list
            List of units that receive the benefit.
        verbose : bool, optional
            If True, print progress messages.

        Returns
        -------
        DiffGroups
            New DiffGroups instance with segmentation added.
        
        Examples
        --------
        >>> my_groups=create_groups(
        ...     treatment_group=["XY", "YZ", "ZX"],
        ...     control_group=["AB", "BC", "CD"]
        ...     )
        >>> my_groups.add_segmentation(["XY", "AB"])
        """

        groups_config = self.data[1]        
        
        if groups_config["DDD"]:
            
            print("WARNING: DiffGroups object already includes a benefit group. No segmentation added.")
            
            groups = self
            
        else:

            if verbose:
                print(f"Adding benefit group with {len(group_benefit)} units to groups data", end = " ... ")                
            
            groups_data = self.data[0]
            
            groups_data[config.BG_COL] = 0
            groups_data.loc[groups_data[config.UNIT_COL].astype(str).isin(group_benefit), config.BG_COL] = 1
            
            groups_config["DDD"] = True

            groups = DiffGroups(
                groups_data, 
                groups_config,
                timestamp = helper.create_timestamp(function="add_segmentation")
                )

            if verbose:
                print("OK")

        return groups

def create_groups(
    treatment_group,
    control_group,
    treatment_name: str = None,
    verbose: bool = False
    ):

    """
    Create a DiffGroups object from treatment and control unit lists.

    Parameters
    ----------
    treatment_group : iterable
        Units belonging to the treatment group.
    control_group : iterable
        Units belonging to the control group.
    treatment_name : str, optional
        Optional name of the treatment (used to name columns).
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    DiffGroups
        Object encapsulating group data and configuration.

    Raises
    ------
    TypeError
        If ``treatment_name`` is provided but not a string.

    Examples
    --------
    >>> curfew_groups=create_groups(
    ...     treatment_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
    ...     control_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"]
    ...     )
    >>> curfew_groups.summary()
    """

    TG_col = config.TG_COL
    
    if treatment_name is not None:
        
        if not isinstance(treatment_name, str):
            raise TypeError(f"Parameter 'treatment_name' must be stated as str")
        
        treatment_name = tools.clean_treatment_name(treatment_name)
        
        if verbose:
            print(f"Creating groups for treatment '{treatment_name}'", end = " ... ")
            
        TG_col = f"{config.TG_COL}{config.DELIMITER}{treatment_name}"
    
    else:
        
        if verbose:
            print("Creating groups for unnamed treatment", end = " ... ")
    
    treatment_group_unique = tools.unique(treatment_group)
    control_group_unique = tools.unique(control_group)
    
    treatment_group_N = len(treatment_group_unique)
    control_group_N = len(control_group_unique)

    TG_dummies = [1] * treatment_group_N
    CG_dummies = [0] * control_group_N

    TG_data = {
        config.UNIT_COL: treatment_group_unique, 
        TG_col: TG_dummies
        }
    CG_data = {
        config.UNIT_COL: control_group_unique, 
        TG_col: CG_dummies
        }

    groups_data = []
    groups_data = [
        pd.concat(
            [
                pd.DataFrame(TG_data),
                pd.DataFrame(CG_data)
            ], 
        axis = 0
        )
        ]
    
    DDD = False
    own_counterfactual = False

    groups_config = {
        0: {
            "treatment_group": treatment_group_N,
            "control_group": control_group_N,
            "full_sample": treatment_group_N+control_group_N,
            "DDD": DDD,
            "own_counterfactual": own_counterfactual,
            "TG_col": TG_col,
            "BG_col": None,
            "treatment_name": treatment_name,            
            }
            }

    groups = DiffGroups(
        groups_data, 
        groups_config,
        timestamp = helper.create_timestamp(function="create_groups")
        )
    
    if verbose:
        print("OK")

    return groups

class DiffTreatment:

    def __init__(
        self, 
        treatment_data_df: pd.DataFrame, 
        treatment_config_dict: dict, 
        treatment_meta: dict,
        timestamp: dict
        ):

        """
        Container class for treatment timing/configuration data.

        Parameters
        ----------
        treatment_data_df : list
            List with data frames describing treatment timing (TT/ATT).
        treatment_config_dict : dict
            Configuration dictionary for the treatment.
        treatment_meta : dict
            Metadata about study/treatment period.
        timestamp : dict
            Timestamp metadata.

        Returns
        -------
        None
            Constructor does not return a value; instance is initialized in-place.
        """

        self.data = [
            treatment_data_df, 
            treatment_config_dict, 
            treatment_meta,
            timestamp
            ]

    def get_data(self):

        """
        Return the treatment data DataFrame.

        Returns
        -------
        pandas.DataFrame
            Treatment timing data.
        
        Examples
        --------
        >>> curfew_treatment_prepost=create_treatment(
        ...     study_period=["2020-03-01", "2020-05-15"],
        ...     treatment_period=["2020-03-21", "2020-05-05"],
        ...     freq = "D",
        ...     pre_post = True
        ...     )
        >>> curfew_treatment_prepost.get_data()
        """

        return self.data[0]

    def get_config(self):

        """
        Return the treatment configuration dict.

        Returns
        -------
        dict
            Treatment configuration.
        
        Examples
        --------
        >>> curfew_treatment_prepost=create_treatment(
        ...     study_period=["2020-03-01", "2020-05-15"],
        ...     treatment_period=["2020-03-21", "2020-05-05"],
        ...     freq = "D",
        ...     pre_post = True
        ...     )
        >>> curfew_treatment_prepost.get_config()
        """

        return self.data[1]
    
    def get_metadata(self):

        """
        Return metadata for the treatment (study period, freq, etc.).

        Returns
        -------
        dict
            Treatment metadata.
        
        Examples
        --------
        >>> curfew_treatment_prepost=create_treatment(
        ...     study_period=["2020-03-01", "2020-05-15"],
        ...     treatment_period=["2020-03-21", "2020-05-05"],
        ...     freq = "D",
        ...     pre_post = True
        ...     )
        >>> curfew_treatment_prepost.get_metadata()
        """

        return self.data[2]
    
    def get_timestamp(self):

        """
        Return the timestamp information for the treatment object.

        Returns
        -------
        dict
            Timestamp data.

        Examples
        --------
        >>> curfew_treatment_prepost=create_treatment(
        ...     study_period=["2020-03-01", "2020-05-15"],
        ...     treatment_period=["2020-03-21", "2020-05-05"],
        ...     freq = "D",
        ...     pre_post = True
        ...     )
        >>> curfew_treatment_prepost.get_timestamp()
        """

        return self.data[3]

    def summary(self):

        """
        Print a human-readable summary of the treatment configuration.

        Returns
        -------
        DiffTreatment
            Returns self to allow method chaining.

        Examples
        --------
        >>> curfew_treatment_prepost=create_treatment(
        ...     study_period=["2020-03-01", "2020-05-15"],
        ...     treatment_period=["2020-03-21", "2020-05-05"],
        ...     freq = "D",
        ...     pre_post = True
        ...     )
        >>> curfew_treatment_prepost.summary()
        """

        treatment_config = self.data[1]
        treatment_meta = self.data[2]

        title = f"{config.DID_DESCRIPTION} {config.TREATMENT_DESCRIPTION} Configuration"
        total_width = len(title)

        print("=" * total_width)
        print(title)
        print("-" * total_width)
        
        print(f"{config.STUDY_PERIOD_DESCRIPTION:<{config.DIDDATA_SUMMARY_MAX_WIDTH}}  {treatment_meta['study_period_start']} - {treatment_meta['study_period_end']}")
        print("")

        for key, value in treatment_config.items():
            
            if value["treatment_name"] is not None:
                print(f"{config.TREATMENT_DESCRIPTION} {value['treatment_name']}")
            else:
                print(f"{config.TREATMENT_DESCRIPTION} {key+1}")
            
            if treatment_meta["pre_post"]:
                print(f" {config.PREPOST_DESCRIPTION:<{config.DIDDATA_SUMMARY_MAX_WIDTH}} {value['treatment_period_start']} vs. {value['treatment_period_end']}")
            else:
                print(f" {config.TREATMENT_PERIOD_DESCRIPTION:<{config.DIDDATA_SUMMARY_MAX_WIDTH}} {value['treatment_period_start']} - {value['treatment_period_end']} ({value['treatment_period']} {treatment_meta['frequency']})")
            
            if treatment_config[key]["after_treatment_period"]:
                print(f" {config.AFTER_TREATMENT_PERIOD_DESCRIPTION:<{config.DIDDATA_SUMMARY_MAX_WIDTH}} {value['treatment_period_end']} - {value['study_period_end']} ({value['after_treatment_period_N']} {treatment_meta['frequency']})")

        print("=" * total_width)

        return self

def create_treatment(
    study_period: list,
    treatment_period: list,
    freq: str = "D",
    date_format: str = "%Y-%m-%d",
    treatment_name: str = None,
    pre_post: bool = False,
    after_treatment_period: bool = False,
    verbose = False
    ): 
       
    """
    Create a DiffTreatment object describing treatment timepoints.

    Parameters
    ----------
    study_period : list
        [start_date, end_date] of the study period (strings).
    treatment_period : list
        [start_date, end_date] of the treatment period (strings).
    freq : str, optional
        Frequency string for date_range (default 'D').
    date_format : str, optional
        Date formatting string for input/output.
    treatment_name : str, optional
        Optional name of the treatment used to name columns.
    pre_post : bool, optional
        If True, create a pre-post design (two timepoints).
    after_treatment_period : bool, optional
        If True, create ATT column for after-treatment period.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    DiffTreatment
        Treatment object with timing and config.

    Raises
    ------
    ValueError
        If input dates are invalid.

    Examples
    --------
    >>> curfew_treatment_prepost=create_treatment(
    ...     study_period=["2020-03-01", "2020-05-15"],
    ...     treatment_period=["2020-03-21", "2020-05-05"],
    ...     freq = "D",
    ...     pre_post = True
    ...     )
    >>> curfew_treatment_prepost.summary()
    """

    check_dates = tools.check_date_format(
        dates = study_period+treatment_period,
        date_format = date_format
    )
    if check_dates[0]:
        raise ValueError(f"Study and/or treatment period include invalid dates: {', '.join(check_dates[1])}.")

    TT_col = config.TT_COL
    
    if treatment_name is not None:
        
        if not isinstance(treatment_name, str):
            raise TypeError(f"Parameter 'treatment_name' must be stated as str")
        
        treatment_name = tools.clean_treatment_name(treatment_name)
        
        if verbose:
            print(f"Creating treatment data for treatment '{treatment_name}'", end = " ... ")
    
        TT_col = f"{config.TT_COL}{config.DELIMITER}{treatment_name}"
            
    else:
        
        if verbose:
            print("Creating treatment data for unnamed treatment", end = " ... ")
            
    if after_treatment_period:
        
        if treatment_name is not None:
            ATT_col = f"{config.ATT_COL}{config.DELIMITER}{treatment_name}"
            
        else:
            ATT_col = config.ATT_COL
    else:
        ATT_col = None

    if pre_post:

        if after_treatment_period:

            if study_period[1] <= treatment_period[1]:
                
                print(f"WARNING: after_treatment_period is set True, but end of study period ({study_period[1]}) is <= end of treatment period ({treatment_period[1]}). After treatment period is ignored.")
                
                after_treatment_period = False

            else:

                study_period_range = [study_period[0], study_period[1]]
                study_period_N = 3
                study_period_counter = [1,2,3]

                treatment_period_N = 1
                TT_dummies = [0,1,0]
                ATT_dummies = [0,0,1]

                treatment_period_range = [study_period[0], treatment_period[1], study_period[1]]
                after_treatment_period_range = treatment_period_range
        
        else:
                
            study_period_range = [study_period[0], study_period[1]]
            study_period_N = 2
            study_period_counter = [1,2]

            treatment_period_range = [treatment_period[0], treatment_period[1]]
            treatment_period_N = 1
            TT_dummies = [0,1]

        study_period_range = pd.DataFrame (treatment_period_range, columns=[config.TIME_COL])
        study_period_range[config.TIME_COUNTER_COL] = pd.DataFrame(study_period_counter)

        TT_data = {
            config.TIME_COL: treatment_period_range, 
            TT_col: TT_dummies
            }
        
        TT_data = pd.DataFrame(TT_data)    
        
        treatment_period_range = pd.DataFrame(
            study_period_range
            )

        treatment_data_df = treatment_period_range.merge(
            TT_data, 
            how = "left"
            )
        
        if after_treatment_period:

            ATT_data = {
                config.TIME_COL: after_treatment_period_range, 
                ATT_col: ATT_dummies
                }

            ATT_data = pd.DataFrame(ATT_data)

            after_treatment_period_range = pd.DataFrame (after_treatment_period_range, columns=[config.TIME_COL])
            after_treatment_period_range[config.TIME_COUNTER_COL] = pd.DataFrame(study_period_counter)

            after_treatment_data_df = after_treatment_period_range.merge(ATT_data, how = "left")
            after_treatment_data_df[ATT_col] = after_treatment_data_df[ATT_col].fillna(0)
            after_treatment_data_df = after_treatment_data_df.drop(columns=[config.TIME_COL, config.TIME_COUNTER_COL])

            treatment_data_df = pd.concat([treatment_data_df, after_treatment_data_df], axis=1)

    else:

        study_period_range = pd.date_range(
            start = study_period[0], 
            end = study_period[1], 
            freq = freq
            )

        study_period_N = len(study_period_range)
        study_period_counter = np.arange (1, study_period_N+1, 1)

        treatment_period_range = pd.date_range(
            start = treatment_period[0], 
            end = treatment_period[1],
            freq = freq
            )

        treatment_period_N = len(treatment_period_range)

        TT_dummies = [1] * treatment_period_N

        study_period_range = {config.TIME_COL: study_period_range}
        study_period_range = pd.DataFrame (study_period_range)
        study_period_range[config.TIME_COUNTER_COL] = pd.DataFrame(study_period_counter)

        TT_data = {
            config.TIME_COL: treatment_period_range, 
            TT_col: TT_dummies
            }
        TT_data = pd.DataFrame(TT_data)
    
        treatment_data_df = study_period_range.merge(
            TT_data, 
            how = "left"
            )

    treatment_data_df[TT_col] = treatment_data_df[TT_col].fillna(0)

    if after_treatment_period and not pre_post:
        
        treatment_period_last = datetime.strptime(
            treatment_period[1], 
            date_format
            )
        after_treatment_period_day1 = treatment_period_last + timedelta(days=1)
        
        after_treatment_period_range = pd.date_range(
            start = after_treatment_period_day1, 
            end = study_period[1],
            freq = freq
            )
        after_treatment_period_N = len(after_treatment_period_range)

        ATT_dummies = [1] * after_treatment_period_N

        ATT_data = {
            config.TIME_COL: after_treatment_period_range, 
            ATT_col: ATT_dummies
            }
        ATT_data = pd.DataFrame(ATT_data)

        after_treatment_data_df = study_period_range.merge(ATT_data, how = "left")
        after_treatment_data_df[ATT_col] = after_treatment_data_df[ATT_col].fillna(0)
        after_treatment_data_df = after_treatment_data_df.drop(columns=[config.TIME_COL, config.TIME_COUNTER_COL])

        treatment_data_df = pd.concat([treatment_data_df, after_treatment_data_df], axis=1)

    else:
        after_treatment_period_N = 0

    if after_treatment_period and pre_post:
        after_treatment_period_N = 1
    
    no_treatments = 1

    treatment_data = [0] * no_treatments
    treatment_data[0] = treatment_data_df

    treatment_meta = {
        "no_treatments": 1,
        "study_period_start": study_period[0],
        "study_period_end": study_period[1],
        "study_period": study_period_N,
        "frequency": freq,
        "date_format": date_format,
        "pre_post": pre_post
        }
    
    treatment_config = {
        0: {
            "treatment_name": treatment_name,
            "treatment_period_start": treatment_period[0],
            "treatment_period_end": treatment_period[1],
            "treatment_period": treatment_period_N,
            "after_treatment_period": after_treatment_period,
            "after_treatment_period_N": after_treatment_period_N,
            "no_treatments": no_treatments,
            "TT_col": TT_col,
            "ATT_col": ATT_col,
            }
        }

    treatment = DiffTreatment(
        treatment_data, 
        treatment_config,
        treatment_meta,
        timestamp = helper.create_timestamp(function="create_treatment")
        )

    if verbose:
        print("OK")

    return treatment

class DiffData:

    def __init__(
        self,
        did_modeldata,
        diff_groups,
        diff_treatment,
        outcome_col_original,
        unit_time_col_original,
        covariates,
        treatment_cols,
        timestamp,
        synthetic_control
        ):

        """

        Container class for assembled DiD model data, groups and treatment objects.

        Parameters
        ----------
        did_modeldata : pandas.DataFrame
            Assembled model data for DiD analysis.
        diff_groups : DiffGroups
            Groups object describing treatment/control units.
        diff_treatment : DiffTreatment
            Treatment object describing timing/config.
        outcome_col_original : str
            Name of the original outcome column.
        unit_time_col_original : tuple
            Original (unit, time) column names.
        covariates : list
            Covariate column names.
        treatment_cols : dict
            Mapping of treatment columns metadata.
        timestamp : dict
            Timestamp metadata.
        synthetic_control : dict
            If included, data for a synthetic control unit, else None.
        Returns
        -------
        None
            Constructor does not return a value; instance is initialized in-place.

        """

        self.data = [
            did_modeldata, 
            diff_groups, 
            diff_treatment, 
            outcome_col_original,
            unit_time_col_original,
            covariates,
            treatment_cols,
            timestamp,
            synthetic_control
            ]

    def get_did_modeldata_df (self):

        """
        Return the DiD model data as a DataFrame.

        Returns
        -------
        pandas.DataFrame
            The model data used for analysis.
        
        Examples
        --------
        >>> curfew_data_prepost=create_data(
        ...     outcome_data=curfew_DE,
        ...     unit_id_col="county",
        ...     time_col="infection_date",
        ...     outcome_col="infections_cum_per100000",
        ...     treatment_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     control_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     study_period=["2020-03-01", "2020-05-15"],
        ...     treatment_period=["2020-03-21", "2020-05-05"],
        ...     freq="D",
        ...     pre_post=True
        ...     )
        >>> curfew_data_prepost.get_did_modeldata_df()
        """

        return pd.DataFrame(self.data[0])

    def get_did_groups(self):

        """
        Return the stored DiffGroups object.

        Returns
        -------
        DiffGroups
            Groups object.
        
        Examples
        --------
        >>> curfew_data_prepost=create_data(
        ...     outcome_data=curfew_DE,
        ...     unit_id_col="county",
        ...     time_col="infection_date",
        ...     outcome_col="infections_cum_per100000",
        ...     treatment_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     control_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     study_period=["2020-03-01", "2020-05-15"],
        ...     treatment_period=["2020-03-21", "2020-05-05"],
        ...     freq="D",
        ...     pre_post=True
        ...     )
        >>> curfew_data_prepost.get_did_groups()
        """

        return self.data[1]

    def get_did_treatment(self):

        """
        Return the stored DiffTreatment object.

        Returns
        -------
        DiffTreatment
            Treatment object.
        
        Examples
        --------
        >>> curfew_data_prepost=create_data(
        ...     outcome_data=curfew_DE,
        ...     unit_id_col="county",
        ...     time_col="infection_date",
        ...     outcome_col="infections_cum_per100000",
        ...     treatment_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     control_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     study_period=["2020-03-01", "2020-05-15"],
        ...     treatment_period=["2020-03-21", "2020-05-05"],
        ...     freq="D",
        ...     pre_post=True
        ...     )
        >>> curfew_data_prepost.get_did_treatment()
        """

        return self.data[2]

    def get_unit_time_cols(self):

        """
        Return the original unit/time column names.

        Returns
        -------
        tuple
            (unit_col, time_col)
        
        Examples
        --------
        >>> curfew_data_prepost=create_data(
        ...     outcome_data=curfew_DE,
        ...     unit_id_col="county",
        ...     time_col="infection_date",
        ...     outcome_col="infections_cum_per100000",
        ...     treatment_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     control_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     study_period=["2020-03-01", "2020-05-15"],
        ...     treatment_period=["2020-03-21", "2020-05-05"],
        ...     freq="D",
        ...     pre_post=True
        ...     )
        >>> curfew_data_prepost.get_unit_time_cols()
        """

        return self.data[4]

    def get_covariates(self):

        """
        Return the list of covariate column names.

        Returns
        -------
        list
            Covariate column names.
        
        Examples
        --------
        >>> curfew_data_prepost=create_data(
        ...     outcome_data=curfew_DE,
        ...     unit_id_col="county",
        ...     time_col="infection_date",
        ...     outcome_col="infections_cum_per100000",
        ...     treatment_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     control_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     study_period=["2020-03-01", "2020-05-15"],
        ...     treatment_period=["2020-03-21", "2020-05-05"],
        ...     freq="D",
        ...     pre_post=True
        ...     )
        >>> curfew_data_prepost.get_covariates()
        """

        return self.data[5]
    
    def get_treatment_cols(self):

        """
        Return the stored treatment columns metadata.

        Returns
        -------
        dict
            Treatment columns mapping.
        
        Examples
        --------
        >>> curfew_data_prepost=create_data(
        ...     outcome_data=curfew_DE,
        ...     unit_id_col="county",
        ...     time_col="infection_date",
        ...     outcome_col="infections_cum_per100000",
        ...     treatment_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     control_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     study_period=["2020-03-01", "2020-05-15"],
        ...     treatment_period=["2020-03-21", "2020-05-05"],
        ...     freq="D",
        ...     pre_post=True
        ...     )
        >>> curfew_data_prepost.get_treatment_cols()
        """

        return self.data[6]
    
    def get_timestamp(self):

        """
        Return timestamp metadata for the DiffData object.

        Returns
        -------
        dict
            Timestamp information.
        
        Examples
        --------
        >>> curfew_data_prepost=create_data(
        ...     outcome_data=curfew_DE,
        ...     unit_id_col="county",
        ...     time_col="infection_date",
        ...     outcome_col="infections_cum_per100000",
        ...     treatment_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     control_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     study_period=["2020-03-01", "2020-05-15"],
        ...     treatment_period=["2020-03-21", "2020-05-05"],
        ...     freq="D",
        ...     pre_post=True
        ...     )
        >>> curfew_data_prepost.get_timestamp()
        """

        return self.data[7]
    
    def get_synthetic_control_weightings(self):

        """
        Return weightings of the synthetic control unit (if included in the DiffData object).

        Returns
        -------
        pandas.DataFrame
            Weighting by control unit.
            If no synthetic control unit is included, returns None.
        
        Examples
        --------
        >>> my_diffdata.get_synthetic_control_weightings()
        """

        if len(self.data[8]) > 0:
            return self.data[8]["weights"]
        else:
            print("WARNING: The DiffData object does not include a synthetic control unit.")
            return None
            
    def get_synthetic_control_fitmetrics(self):

        """
        Return fit metrics of the synthetic control unit (if included in the DiffData object).

        Returns
        -------
        list
            Fit metrics (dict) and data points with residuals (pandas.DataFrame).
            If no synthetic control unit is included, returns None.
        
        Examples
        --------
        >>> my_diffdata.get_synthetic_control_fitmetrics()
        """

        if len(self.data[8]) > 0:
            return self.data[8]["fit_metrics"]
        else:
            print("WARNING: The DiffData object does not include a synthetic control unit.")
            return None

    def add_covariates(
        self, 
        additional_df: pd.DataFrame,
        variables: list = None,
        unit_col: str = None,
        time_col: str = None,
        verbose: bool = False
        ):

        """
        Merge additional covariates into the DiD model data.

        Parameters
        ----------
        additional_df : pandas.DataFrame
            DataFrame with covariates to add.
        variables : list, optional
            Subset of columns from ``additional_df`` to merge.
        unit_col : str, optional
            Name of the unit id column in ``additional_df``.
        time_col : str, optional
            Name of the time column in ``additional_df``.
        verbose : bool, optional
            If True, print progress messages.

        Returns
        -------
        DiffData
            Updated DiffData with covariates merged in.

        Raises
        ------
        ValueError
            If neither ``unit_col`` nor ``time_col`` is provided.
        
        Examples
        --------
        >>> curfew_data_prepost=create_data(
        ...     outcome_data=curfew_DE,
        ...     unit_id_col="county",
        ...     time_col="infection_date",
        ...     outcome_col="infections_cum_per100000",
        ...     treatment_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     control_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     study_period=["2020-03-01", "2020-05-15"],
        ...     treatment_period=["2020-03-21", "2020-05-05"],
        ...     freq="D",
        ...     pre_post=True
        ...     )
        >>> curfew_data_prepost_withcov = curfew_data_prepost.add_covariates(
        ...     additional_df=counties_DE, 
        ...     unit_col="county",
        ...     time_col=None, 
        ...     variables=["comm_index", "TourPer1000"]
        ...     )
        """

        if unit_col is None and time_col is None:
            raise ValueError("Parameter 'unit_col' and/or 'time_col' must be stated")
        
        if variables is None:
            variables = []
        
        if verbose:
            if len(variables) > 0:
                print(f"Adding covariates {', '.join(variables)} from additional data frame to model data", end = " ... ")
            else:
                print("Merging additional data frame to model data", end = " ... ")

        did_modeldata = self.get_did_modeldata_df()
        
        additional_df = tools.panel_index(
            data=additional_df,
            unit_col=unit_col,
            time_col=time_col,
            verbose=verbose
            )
        
        existing_variables = []
        
        if unit_col is not None and time_col is not None:            
            
            if variables is None:

                existing_variables = [var for var in additional_df.colums if var in did_modeldata.columns]

                did_modeldata = pd.merge(
                    did_modeldata, 
                    additional_df, 
                    on = config.UNIT_TIME_COL, 
                    how = "inner"
                    )
                
            else:

                existing_variables = [var for var in variables if var in did_modeldata.columns]

                additional_df_cols = [config.UNIT_TIME_COL] + [col for col in additional_df.columns if col in variables]

                did_modeldata = pd.merge(
                    did_modeldata, 
                    additional_df[additional_df_cols], 
                    on = config.UNIT_TIME_COL, 
                    how = "inner"
                    )

        if unit_col is not None and time_col is None:

            if variables is None:
                
                existing_variables = [var for var in additional_df.colums if var in did_modeldata.columns]

                did_modeldata = pd.merge(
                    did_modeldata, 
                    additional_df, 
                    left_on = config.UNIT_COL,
                    right_on = unit_col,
                    how = "inner"
                    )
                
            else:
                
                existing_variables = [var for var in variables if var in did_modeldata.columns]

                additional_df_cols = [unit_col] + [col for col in additional_df.columns if col in variables]

                did_modeldata = pd.merge(
                    did_modeldata, 
                    additional_df[additional_df_cols], 
                    left_on = config.UNIT_COL, 
                    right_on = unit_col,
                    how = "inner"
                    ) 

        if time_col is not None and unit_col is None:

            additional_df_cols = [unit_col] + [col for col in additional_df.columns if col in variables]

            existing_variables = [var for var in additional_df_cols if var in did_modeldata.columns]

            did_modeldata = pd.merge(
                did_modeldata, 
                additional_df[additional_df_cols], 
                left_on = config.UNIT_COL,
                right_on = config.TIME_COL,
                how = "inner"
                )  
        
        self.data[0] = did_modeldata
        self.data[5] = variables
        self.data[7][len(self.data[7])] = helper.create_timestamp(function="add_covariates")

        if verbose:
            print("OK")
        
        if len(existing_variables) > 0:
            print(f"WARNING: Additional data frame includes duplicate column names: {', '.join(existing_variables)}")
        
        return self
   
    def add_treatment(
        self,
        treatment_name: str,
        treatment_period: list,
        treatment_group,
        control_group,
        after_treatment_period: bool = False,
        after_treatment_name = None,
        verbose: bool = False
        ):
        
        """
        Add a new treatment to the DiffData object by merging groups and treatment timing.

        Parameters
        ----------
        treatment_name : str
            Name of the new treatment column to add.
        treatment_period : list
            Treatment period [start, end].
        treatment_group : iterable
            Units in the treatment group.
        control_group : iterable
            Units in the control group.
        after_treatment_period : bool, optional
            If True, include after-treatment period.
        after_treatment_name : str, optional
            Name for the after-treatment variable.
        verbose : bool, optional
            If True, print progress messages.

        Returns
        -------
        DiffData
            The updated DiffData object.

        Raises
        ------
        ValueError
            If ``treatment_name`` is not provided.
        
        Examples
        --------
        >>> curfew_data=create_data(
        ...     outcome_data=curfew_DE,
        ...     unit_id_col="county",
        ...     time_col="infection_date",
        ...     outcome_col="infections_cum_per100000",
        ...     treatment_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     control_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     treatment_name="Curfew",
        ...     study_period=["2020-03-01", "2020-05-15"],
        ...     treatment_period=["2020-03-21", "2020-05-05"],
        ...     freq="D"
        ...     )
        >>> curfew_data_extended = curfew_data.add_treatment(
        ...     treatment_name='Contact ban',
        ...     treatment_period=['2020-03-23','2020-05-04'],
        ...     treatment_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     control_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"]
        ...     )
        """

        if not treatment_name:            
            raise ValueError("When adding a treatment, you need to specify a treatment name with parameter treament_name = [your_treatment].")
        else:            
            treatment_name = tools.clean_treatment_name(treatment_name)

        if verbose:
            print(f"Adding treatment '{treatment_name} to model data", end = " ... ")

        did_treatment_old = self.get_did_treatment()
        treatment_config_old = did_treatment_old.get_config()
        treatment_meta_old = did_treatment_old.get_metadata()
        treatment_data_old = did_treatment_old.get_data()
        if treatment_meta_old["pre_post"]:
            raise ValueError ("Adding treatments in a pre-post design is currently not possible.")
        no_treatments_old = treatment_meta_old["no_treatments"]

        did_groups_old = self.get_did_groups()
        groups_config_old = did_groups_old.get_config()
        groups_data_old = did_groups_old.get_data()

        did_modeldata_old = self.get_did_modeldata_df()
        outcome_col_original = self.data[3]
        unit_time_col_original = self.get_unit_time_cols()
        covariates = self.get_covariates()

        treatment_cols = self.get_treatment_cols()
        treatment_cols_new = treatment_cols

        no_treatments = no_treatments_old+1
        key_counter = no_treatments-1

        new_groups = create_groups(
            treatment_group = treatment_group, 
            control_group = control_group,
            treatment_name = treatment_name,
            verbose=False
            )
        new_groups_data_df = new_groups.get_data()[0]        
        new_groups_config = new_groups.get_config()
        TG_col = new_groups_config[0]["TG_col"]

        new_treatment = create_treatment(
            study_period = [treatment_meta_old["study_period_start"], treatment_meta_old["study_period_end"]],
            treatment_period = treatment_period,
            freq = treatment_meta_old["frequency"],
            date_format = treatment_meta_old["date_format"],
            treatment_name = treatment_name,
            pre_post = treatment_meta_old["pre_post"],
            after_treatment_period = after_treatment_period,
            verbose=False
            )
        new_treatment_data = new_treatment.get_data()
        new_treatment_data_df = new_treatment_data[0]
        
        new_treatment_config = new_treatment.get_config()        
        TT_col = new_treatment_config[0]["TT_col"]
        ATT_col = new_treatment_config[0]["ATT_col"]

        new_merge = new_groups_data_df.merge(
            new_treatment_data_df, 
            how = "cross"
            )
        
        new_merge[treatment_name] = new_merge[TG_col]*new_merge[TT_col]

        if after_treatment_period:
            new_merge[after_treatment_name] = new_merge[TG_col]*new_merge[ATT_col]
        
        new_merge = tools.panel_index(
            data=new_merge,
            unit_col=config.UNIT_COL,
            time_col=config.TIME_COL,
            verbose=verbose
            )

        did_modeldata_old = tools.panel_index(
            data=did_modeldata_old,
            unit_col=config.UNIT_COL,
            time_col=config.TIME_COL,
            verbose=verbose
            )

        new_merge = new_merge[
            [
                config.UNIT_TIME_COL, 
                TT_col, 
                TG_col, 
                treatment_name
                ]
                ].copy()

        did_modeldata_new = did_modeldata_old.merge(
            new_merge,
            how = "inner",
            left_on = config.UNIT_TIME_COL,
            right_on = config.UNIT_TIME_COL
            )        
        
        treatment_cols_new[key_counter] = {
            "TT_col": TT_col, 
            "ATT_col": ATT_col,
            "TG_col": TG_col,
            "treatment_name": treatment_name, 
            "after_treatment_name": after_treatment_name                
            }
        
        groups_config_new = groups_config_old
        groups_config_new[key_counter] = new_groups_config[0] 
        groups_data_new = groups_data_old
        groups_data_old.append(new_groups_data_df) 
        groups_new = DiffGroups(
            groups_data_new, 
            groups_config_new,
            timestamp = helper.create_timestamp(function="add_treatment")
            )

        treatment_meta_new = treatment_meta_old
        treatment_meta_new["no_treatments"] = no_treatments
        treatment_config_new = treatment_config_old
        treatment_config_new[key_counter] = new_treatment_config[0]

        treatment_data_new = treatment_data_old.copy()
        treatment_data_new.append(new_treatment_data_df)
        
        treatment_new = DiffTreatment(
            treatment_data_new, 
            treatment_config_new,
            treatment_meta_new,
            timestamp = helper.create_timestamp(function="add_treatment")
            )

        if verbose:
            print("OK")

        self.data[0] = did_modeldata_new
        self.data[1] = groups_new
        self.data[2] = treatment_new
        self.data[3] = outcome_col_original
        self.data[4] = unit_time_col_original
        self.data[5] = covariates
        self.data[6] = treatment_cols_new
        self.data[7][len(self.data[7])] = helper.create_timestamp(function="add_treatment")
        
        return self

    def define_treatment(
        self,
        treatment_name: str,
        after_treatment_period: bool = False,
        after_treatment_name: str = None,
        verbose: bool = False
        ):

        """
        Define an existing column in the model data as a treatment.

        Parameters
        ----------
        treatment_name : str
            Column name in the model data that indicates treatment.
        after_treatment_period : bool, optional
            If True, include after-treatment period.
        after_treatment_name : str, optional
            Name for the after-treatment variable.
        verbose : bool, optional
            If True, print progress messages.

        Returns
        -------
        DiffData
            Updated DiffData with the new treatment definition.

        Raises
        ------
        ValueError
            If ``treatment_name`` is not provided.
        KeyError
            If ``treatment_name`` does not exist in model data.

        Examples
        --------
        >>> curfew_data_prepost=create_data(
        ...     outcome_data=curfew_DE,
        ...     unit_id_col="county",
        ...     time_col="infection_date",
        ...     outcome_col="infections_cum_per100000",
        ...     treatment_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     control_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     study_period=["2020-03-01", "2020-05-15"],
        ...     treatment_period=["2020-03-21", "2020-05-05"],
        ...     freq="D",
        ...     pre_post=True
        ...     )
        >>> curfew_data_prepost_withcov = curfew_data_prepost.add_covariates(
        ...     additional_df=counties_DE, 
        ...     unit_col="county",
        ...     time_col=None, 
        ...     variables=["comm_index", "TourPer1000"]
        ...     )
        >>> curfew_data_prepost_withcov.define_treatment("TourPer1000")
        """

        if not treatment_name:            
            raise ValueError("When adding a treatment from the data, you need to specify a treatment column with parameter treament_name = [your_treatment].")
        
        if treatment_name not in self.get_did_modeldata_df().columns:
            raise KeyError(f"Column '{treatment_name}' not in data frame")

        did_treatment_old = self.get_did_treatment()
        treatment_config_old = did_treatment_old.get_config()
        treatment_meta_old = did_treatment_old.get_metadata()        
        no_treatments_old = treatment_meta_old["no_treatments"]

        did_groups_old = self.get_did_groups()
        groups_config_old = did_groups_old.get_config()
        groups_data_old = did_groups_old.get_data()

        did_modeldata_old = self.get_did_modeldata_df()
        outcome_col_original = self.data[3]
        unit_time_col_original = self.get_unit_time_cols()
        covariates = self.get_covariates()

        treatment_cols = self.get_treatment_cols()
        treatment_cols_new = treatment_cols

        no_treatments = no_treatments_old+1
        key_counter = no_treatments-1        
        
        tt = tools.treatment_times(
            data = did_modeldata_old,
            unit_col=config.UNIT_COL,
            time_col=config.TIME_COL,
            treatment_col=treatment_name,
            verbose=verbose
        )
        
        tt_date = [datetime.strptime(t, treatment_meta_old["date_format"]) for t in tt[1]]
        treatment_period_start = min(tt_date)
        treatment_period_end = max(tt_date)
        treatment_period_start = treatment_period_start.strftime("%Y-%m-%d")
        treatment_period_end = treatment_period_end.strftime("%Y-%m-%d")        
        
        is_notreatment_result = tools.is_notreatment(
            data = did_modeldata_old,
            unit_col=config.UNIT_COL,
            treatment_col=treatment_name,
            verbose = verbose 
            )
        
        treatment_group = is_notreatment_result[1]
        control_group = is_notreatment_result[2]
        
        if verbose:
            print(f"Constructing treatment from column '{treatment_name}'", end = " ... ")

        new_groups = create_groups(
            treatment_group = treatment_group, 
            control_group = control_group,
            treatment_name = treatment_name,
            verbose=False
            )
        new_groups_data_df = new_groups.get_data()[0]        
        new_groups_config = new_groups.get_config()
        TG_col = new_groups_config[0]["TG_col"]

        new_treatment = create_treatment(
            study_period = [treatment_meta_old["study_period_start"], treatment_meta_old["study_period_end"]],
            treatment_period = [treatment_period_start, treatment_period_end],
            freq = treatment_meta_old["frequency"],
            date_format = treatment_meta_old["date_format"],
            treatment_name = treatment_name,
            pre_post = treatment_meta_old["pre_post"],
            after_treatment_period = after_treatment_period,
            verbose=False
            )
        
        new_treatment_data_df = new_treatment.get_data()
        
        new_treatment_config = new_treatment.get_config()        
        TT_col = new_treatment_config[0]["TT_col"]
        ATT_col = new_treatment_config[0]["ATT_col"]
       
        treatment_cols_new[key_counter] = {
            "TT_col": TT_col, 
            "ATT_col": ATT_col, 
            "treatment_name": treatment_name, 
            "after_treatment_name": after_treatment_name                
            }
        
        groups_config_new = groups_config_old
        groups_config_new[key_counter] = new_groups_config[0] 
        groups_data_new = groups_data_old
        groups_data_old.append(new_groups_data_df) 
        groups_new = DiffGroups(
            groups_data_new, 
            groups_config_new,
            timestamp = helper.create_timestamp(function="define_treatment")
            )

        treatment_meta_new = treatment_meta_old
        treatment_meta_new["no_treatments"] = no_treatments
        treatment_config_new = treatment_config_old
        treatment_config_new[key_counter] = new_treatment_config[0]
        
        treatment_new = DiffTreatment(
            new_treatment_data_df, 
            treatment_config_new,
            treatment_meta_new,
            timestamp = helper.create_timestamp(function="define_treatment")
            )       

        if verbose:
            print("OK")
            
        if treatment_name in covariates:
            
            if verbose:
                print(f"NOTE: Column '{treatment_name}' was defined as covariate before and is now removed from covariates list.")
            
            covariates.remove(treatment_name)

        self.data[0] = did_modeldata_old
        self.data[1] = groups_new
        self.data[2] = treatment_new
        self.data[3] = outcome_col_original
        self.data[4] = unit_time_col_original
        self.data[5] = covariates
        self.data[6] = treatment_cols_new
        self.data[7][len(self.data[7])] = helper.create_timestamp(function="define_treatment")
        
        return self
    
    def add_segmentation(
        self,
        group_benefit: list
        ):

        """
        Add a benefit group (segmentation) to the DiffData and groups.

        Parameters
        ----------
        group_benefit : list
            List of units that receive the benefit (added as a BG column).

        Returns
        -------
        DiffData
            Updated DiffData with segmentation added.

        Examples
        --------
        >>> my_diffdata.add_segmentation(['county_1','county_2'])
        """

        diff_groups = self.data[1]
        did_modeldata = self.data[0]

        diff_groups = diff_groups.add_segmentation(group_benefit = group_benefit)

        did_modeldata[config.BG_COL] = 0
        did_modeldata.loc[did_modeldata[config.UNIT_COL].astype(str).isin(group_benefit), config.BG_COL] = 1

        self.data[1] = diff_groups
        self.data[0] = did_modeldata

        return self
    
    def add_own_counterfactual(
        self,
        additional_df: pd.DataFrame,
        counterfactual_outcome_col: str,
        time_col: str,
        counterfactual_UID: str = "counterfac",
        verbose: bool = False
        ):

        """
        Attach an external counterfactual outcome series for treated units.

        Parameters
        ----------
        additional_df : pandas.DataFrame
            DataFrame containing the counterfactual outcome indexed by ``time_col``.
        counterfactual_outcome_col : str
            Column name in ``additional_df`` with the counterfactual outcome.
        time_col : str
            Time column name in ``additional_df`` that aligns with study timeline.
        counterfactual_UID : str, optional
            Unit id to use for the synthetic counterfactual (default 'counterfac').
        verbose : bool, optional
            If True, print progress messages.

        Returns
        -------
        DiffData
            Updated DiffData with counterfactual added and groups adjusted.

        Raises
        ------
        ValueError
            If required parameters are missing.

        Examples
        --------
        >>> my_diffdata.add_own_counterfactual(
        ...     additional_df=cf_df, 
        ...     counterfactual_outcome_col='y_cf', 
        ...     time_col='date'
        ...     )
        """

        if time_col is None or counterfactual_outcome_col is None:
            raise ValueError("Parameters 'time_col' and 'counterfactual_outcome_col' must be stated")
        
        necessary_cols = [time_col, counterfactual_outcome_col]
        covariates = self.data[5].copy()
        if len(covariates) > 0:
            necessary_cols.extend(covariates)

        tools.check_columns(
            df = additional_df,
            columns = necessary_cols,
            verbose = verbose
            )
        
        additional_df = additional_df[necessary_cols].copy()

        did_modeldata = self.data[0].copy()

        treatment_cols = self.get_treatment_cols().copy()
        TG_col = treatment_cols[0]["TG_col"]
        TT_col = treatment_cols[0]["TT_col"]
        treatment_name = treatment_cols[0]["treatment_name"]

        if len(treatment_cols) > 1 and verbose:
            print(f"NOTE: Treatment data contains {len(treatment_cols)} treatments. Taking first treatment '{treatment_name}' for identifying treatment group and time.")
        
        if verbose:
            print("Collecting treatment information", end = " ... ")

        groups_data = self.data[1].get_data().copy()        
        groups_config = self.data[1].get_config().copy()

        treatment_data = self.data[2].get_data().copy()
        treatment_data_df = treatment_data[0]
        treatment_config = self.data[2].get_config().copy()
        
        treatment_group = (did_modeldata.loc[did_modeldata[TG_col] == 1, config.UNIT_COL].astype(str).unique()).tolist()
        did_modeldata_TG = did_modeldata[did_modeldata[config.UNIT_COL].astype(str).isin(treatment_group)].copy()

        outcome_col_original = self.data[3]
        
        if verbose:
            print("OK")
            print("Compiling and merging counterfactual data", end = " ... ")
        
        did_modeldata_counterfac = pd.DataFrame(columns=did_modeldata_TG.columns, index=range(len(treatment_data_df)))

        did_modeldata_counterfac[config.UNIT_COL] = counterfactual_UID
        did_modeldata_counterfac[config.UNIT_COL] = did_modeldata_counterfac[config.UNIT_COL].astype(str)
        
        did_modeldata_counterfac[TG_col] = 0
        
        did_modeldata_counterfac[config.TIME_COL] = treatment_data_df[config.TIME_COL].values
        did_modeldata_counterfac[config.TIME_COL] = did_modeldata_counterfac[config.TIME_COL].astype(str)
        
        did_modeldata_counterfac[config.TIME_COUNTER_COL] = treatment_data_df[config.TIME_COUNTER_COL].values
        
        for treatment_col_key, treatment_col_data in treatment_cols.items():
            did_modeldata_counterfac[treatment_cols[treatment_col_key]["treatment_name"]] = 0
            if treatment_col_data["TG_col"] in did_modeldata_counterfac.columns:
                did_modeldata_counterfac[treatment_col_data["TG_col"]] = 0
            if treatment_col_data["TT_col"] in did_modeldata_counterfac.columns:
                did_modeldata_counterfac[treatment_col_data["TT_col"]] = treatment_data_df[TT_col].values
                    
        did_modeldata_counterfac[config.UNIT_TIME_COL] = did_modeldata_counterfac[config.UNIT_COL]+config.DELIMITER+did_modeldata_counterfac[config.TIME_COL]

        if treatment_config[0]["after_treatment_period"]:
            did_modeldata_counterfac["ATT"] = treatment_data_df["ATT"].values

        if counterfactual_outcome_col == outcome_col_original:
            additional_df = additional_df.rename(columns={counterfactual_outcome_col: counterfactual_outcome_col+"_cf"})
            counterfactual_outcome_col = counterfactual_outcome_col+"_cf"
        
        did_modeldata_counterfac[outcome_col_original] = additional_df[counterfactual_outcome_col]        
        for covariate in covariates:
            did_modeldata_counterfac[covariate] = additional_df[covariate]
       
        if time_col in did_modeldata_counterfac.columns and time_col != config.TIME_COL:
            did_modeldata_counterfac = did_modeldata_counterfac.drop(time_col, axis = 1)

        did_modeldata_TG_with_counterfac = pd.concat(
            [
                did_modeldata_TG, 
                did_modeldata_counterfac
                ], 
            ignore_index=True
            )       
    
        groups_config_new = groups_config.copy()
        for groups_key in groups_config.keys():
     
            groups_config_new[groups_key]["own_counterfactual"] = True
            groups_config_new[groups_key]["treatment_group"] = len(treatment_group)
            groups_config_new[groups_key]["control_group"] = 1
            groups_config_new[groups_key]["full_sample"] = len(treatment_group)+1

        groups_data_new = groups_data.copy()
        
        for groups_key, entry in enumerate(groups_data_new):

            groups_data_new[groups_key] = groups_data[groups_key][groups_data[groups_key].iloc[:, 1] == 1].copy()
            groups_data_new[groups_key].loc[len(groups_data_new[groups_key])] = [counterfactual_UID, 0]

        groups = DiffGroups(
            groups_data = groups_data_new, 
            groups_config_dict = groups_config_new,
            timestamp = helper.create_timestamp(function="add_own_counterfactual")
            )
        
        self.data[0] = did_modeldata_TG_with_counterfac
        self.data[1] = groups

        if verbose:
            print("OK")        
            print("NOTE: DiffData object was changed with counterfactual.")

        return self

    def add_synthetic(
        self,
        process_unit: str = None,
        SCU_UID: str = "synthetic_control",
        log_outcome: bool = False,
        log_outcome_add = 0.01,
        verbose: bool = False
        ):

        """
        Create a synthetic control unit (SCU) and add it as a counterfactual.

        Parameters
        ----------
        process_unit : str, optional
            Identifier of the treatment unit for which the synthetic control unit must be created.
        SCU_UID : str, optional
            Identifier assigned to the synthetic control unit in the counterfactual data.
        log_outcome : bool, optional
            If True, transform the outcome by natural logarithm before fitting the synthetic control weights.
        log_outcome_add : float, optional
            Constant added before applying the natural logarithm when log_outcome is True.
        verbose : bool, optional
            If True, print progress messages.

        Returns
        -------
        DiffData
            The updated DiffData object including the synthetic control unit as counterfactual.

        Raises
        ------
        ValueError
            If the treatment group contains multiple analysis units and no process unit is specified, if the specified process unit is not part of the model data, or if the control group contains fewer than two units.

        Examples
        --------
        >>> curfew_data_prepost = create_data(
        ...     outcome_data=curfew_DE,
        ...     unit_id_col="county",
        ...     time_col="infection_date",
        ...     outcome_col="infections_cum_per100000",
        ...     treatment_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     control_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     study_period=["2020-03-01", "2020-05-15"],
        ...     treatment_period=["2020-03-21", "2020-05-05"],
        ...     freq="D",
        ...     pre_post=True,
        ...     after_treatment_period=True
        ...     )
        >>> curfew_data_prepost.add_synthetic(process_unit="Aachen")
        """

        did_modeldata = self.data[0].copy()

        covariates = self.data[5].copy()
        if len(covariates) > 0:
            tools.check_columns(
                df = did_modeldata,
                columns = covariates,
                verbose = verbose
                )
            
        treatment_cols = self.get_treatment_cols().copy()
        treatment_name = treatment_cols[0]["treatment_name"]
        TG_col = treatment_cols[0]["TG_col"]
        
        if len(treatment_cols) > 1 and verbose:
            print(f"NOTE: Treatment data contains {len(treatment_cols)} treatments. Taking first treatment '{treatment_name}' for identifying treatment group and time.")
        
        if verbose:
            print("Collecting treatment information", end = " ... ")

        groups_config = self.data[1].get_config().copy()
        treatment_group_size = groups_config[0]["treatment_group"]
        control_group_size = groups_config[0]["control_group"]

        if verbose:
            print("OK")

        if treatment_group_size > 1 and process_unit is None:
            raise ValueError(f"Treatment group contains {treatment_group_size} analysis units and process_unit is set to None. Specify for which unit the SCU must be created.")
        if control_group_size < 2:
            raise ValueError(f"Control group contains only {control_group_size} units, which does not allow for creating a SCU.")

        if verbose:
            print("Extracting control group data", end = " ... ")

        units = list(did_modeldata[config.UNIT_COL].unique())

        process_unit = did_modeldata.loc[did_modeldata[TG_col] == 1, config.UNIT_COL][0]

        if treatment_group_size > 1 and process_unit is not None:
            
            if process_unit not in units:
                raise ValueError(f"Diff-in-diff model data does not contain specified treatment unit '{process_unit}'.")

        units.remove(process_unit)
        units_size = len(units)

        if verbose:
            print("OK")

        outcome_col_original = self.data[3]
        outcome_col = outcome_col_original

        if log_outcome:
        
            print(f"Compiling outcome data for natural logarithm of outcome '{outcome_col}'", end = " ... ")
            
            outcome_col = f"{config.LOG_PREFIX}{config.DELIMITER}{outcome_col_original}"
            did_modeldata[outcome_col] = np.log(did_modeldata[outcome_col_original]+log_outcome_add)
        
        else:
            if verbose:
                print(f"Compiling outcome data for outcome '{outcome_col}'", end = " ... ")
        
        process_unit_time = pd.Series(did_modeldata.loc[did_modeldata[config.UNIT_COL] == process_unit, config.TIME_COL])
        process_unit_outcome = pd.Series(did_modeldata.loc[did_modeldata[config.UNIT_COL] == process_unit, outcome_col])

        outcome_matrix = pd.DataFrame(
            {
                config.TIME_COL: process_unit_time.reset_index(drop=True),
                tools.clean_column_name(process_unit): process_unit_outcome.reset_index(drop=True)
                }
            )

        columns = {}
        units_not_included = []
        valid_units = []

        for unit in units:
            did_modeldata_unit = did_modeldata.loc[
                (did_modeldata[config.UNIT_COL].astype(str) == str(unit))
                & (did_modeldata[outcome_col].notna()),
                outcome_col
            ]

            if len(did_modeldata_unit) != len(outcome_matrix):
                units_not_included.append(unit)
            else:
                valid_units.append(unit)
                columns[tools.clean_column_name(unit)] = did_modeldata_unit.reset_index(drop=True)

        outcome_matrix = pd.concat(
            [
                outcome_matrix, 
                pd.DataFrame(columns)
            ],
            axis=1
            )

        units = valid_units

        if len(units_not_included) > 0:
            print(f"WARNING: {len(units_not_included)} analysis units were not included due to NaN values.")

        if verbose:
            print("OK")
            print(f"Calculating weights based on {len(units)} analysis units", end = " ... ")

        outcome_matrix_Y = outcome_matrix.iloc[:, :2]
        outcome_matrix_X = outcome_matrix.iloc[:, 2:]

        y = outcome_matrix_Y[tools.clean_column_name(process_unit)]
        X = outcome_matrix_X.values

        def objective(w):
            return np.sum((y - X @ w)**2)

        n = X.shape[1]
        w0 = np.ones(n) / n
        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}
        bounds = [(0, 1)] * n

        result = minimize(
            objective, 
            w0,
            bounds=bounds,
            constraints=constraints
            )

        weights = result.x
        weights_pd = pd.Series(weights, index=units)
       
        synthetic_pre = X @ weights

        synthetic_fit_metrics = tools.fit_metrics(
            observed = y, 
            expected = synthetic_pre
        )

        if verbose:
            print("OK")
            print(f"Creating synthetic control unit", end = " ... ")

        control_units_data = did_modeldata[did_modeldata[config.UNIT_COL].isin(weights_pd.index)].copy()
        control_units_data["weights"] = control_units_data[config.UNIT_COL].map(weights_pd)
        control_units_data[outcome_col] = control_units_data[outcome_col].astype(float)
        control_units_data.loc[:, outcome_col] = (control_units_data[outcome_col] * control_units_data["weights"])
        
        variables_dict = {
            outcome_col: "sum"
        }
        for covariate in covariates:
            control_units_data[covariate] = control_units_data[covariate].astype(float)
            control_units_data.loc[:, covariate] = control_units_data[covariate]*control_units_data["weights"]
            variables_dict[covariate] = "sum"

        synthetic = (
            control_units_data
            .groupby(config.TIME_COL, as_index=False)
            .agg(variables_dict)
        )

        if log_outcome:
            synthetic[outcome_col_original] = np.exp(synthetic[outcome_col])

        if verbose:
            print("OK")

        self.add_own_counterfactual(
            additional_df=synthetic, 
            counterfactual_outcome_col=outcome_col_original, 
            counterfactual_UID=SCU_UID,
            time_col=config.TIME_COL,
            verbose = False
            )
        
        self.data[7] = helper.create_timestamp(function="add_synthetic")
        
        self.data[8] = {
            "weights": weights_pd,
            "fit_metrics": synthetic_fit_metrics,
            "process_unit": process_unit
        }
        
        return self
 
    def summary(self):

        """
        Print a concise summary of the assembled DiD data, groups and treatments.

        Examples
        --------
        >>> curfew_data_prepost=create_data(
        ...     outcome_data=curfew_DE,
        ...     unit_id_col="county",
        ...     time_col="infection_date",
        ...     outcome_col="infections_cum_per100000",
        ...     treatment_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     control_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     study_period=["2020-03-01", "2020-05-15"],
        ...     treatment_period=["2020-03-21", "2020-05-05"],
        ...     freq="D",
        ...     pre_post=True
        ...     )
        >>> curfew_data_prepost.summary()
        """

        did_modeldata = self.data[0]
       
        groups_config = self.data[1].get_config()

        treatment_config = self.data[2].get_config()
        treatment_meta = self.data[2].get_metadata()
        
        outcome_col_original = self.data[3]

        title = f"{config.DID_DESCRIPTION} {config.TREATMENT_DESCRIPTION}s and {config.GROUP_DESCRIPTION}s"
        total_width = len(title)

        print("=" * total_width)
        print(title)
        print("-" * total_width)

        for key, value in treatment_config.items():
            
            if value["treatment_name"] is not None:
                print (f"{config.TREATMENT_DESCRIPTION} {value['treatment_name']}")
            else:
                print (f"{config.TREATMENT_DESCRIPTION} {key+1}")
            
            print(f" {config.GROUPS_DESCRIPTION}")
            print(f"  {config.UNITS_DESCRIPTION:<{config.DIDDATA_SUMMARY_MAX_WIDTH}} {groups_config[key]['full_sample']} ({round(groups_config[key]['full_sample']/groups_config[key]['full_sample']*100, config.ROUND_PERCENT)} %)")
            print(f"  {config.TREATMENT_GROUP_DESCRIPTION:<{config.DIDDATA_SUMMARY_MAX_WIDTH}} {groups_config[key]['treatment_group']} ({round(groups_config[key]['treatment_group']/groups_config[key]['full_sample']*100, config.ROUND_PERCENT)} %)")
            print(f"  {config.CONTROL_GROUP_DESCRIPTION:<{config.DIDDATA_SUMMARY_MAX_WIDTH}} {groups_config[key]['control_group']} ({round(groups_config[key]['control_group']/groups_config[key]['full_sample']*100, config.ROUND_PERCENT)} %)")
            print(f"  {config.DDD_GROUP_DESCRIPTION:<{config.DIDDATA_SUMMARY_MAX_WIDTH}} {tools.bool_to_YN(groups_config[key]['DDD'])}")
            
            print(f" {config.TIME_PERIODS_DESCRIPTION}")
            if treatment_meta["pre_post"]:
                print(f"  {config.STUDY_PERIOD_DESCRIPTION:<{config.DIDDATA_SUMMARY_MAX_WIDTH}} {treatment_config[key]['treatment_period_start']} vs. {treatment_config[key]['treatment_period_end']} ({config.PREPOST_DESCRIPTION})")
            else:
                print(f"  {config.STUDY_PERIOD_DESCRIPTION:<{config.DIDDATA_SUMMARY_MAX_WIDTH}} {treatment_meta['study_period_start']} - {treatment_meta['study_period_end']} ({treatment_meta['study_period']} {treatment_meta['frequency']})")
                print(f"  {config.TREATMENT_PERIOD_DESCRIPTION:<{config.DIDDATA_SUMMARY_MAX_WIDTH}} {treatment_config[key]['treatment_period_start']} - {treatment_config[key]['treatment_period_end']} ({treatment_config[key]['treatment_period']} {treatment_meta['frequency']})")

            if value["after_treatment_period"]:
                print(f"  {config.AFTER_TREATMENT_PERIOD_DESCRIPTION:<{config.DIDDATA_SUMMARY_MAX_WIDTH}} {treatment_config[key]['treatment_period_end']} vs. {treatment_meta['study_period_end']} ({config.FOLLOW_UP_DESCRIPTION})")

        print("-" * total_width)

        print(f"Outcome '{outcome_col_original}'")
        print(f"{'Mean':<{config.DIDDATA_SUMMARY_MAX_WIDTH}}   {round(np.mean(did_modeldata[outcome_col_original]), config.ROUND_STATISTIC)}")
        print(f"{'Standard deviation':<{config.DIDDATA_SUMMARY_MAX_WIDTH}}   {round(np.std(did_modeldata[outcome_col_original]), config.ROUND_STATISTIC)}")
        print(f"{config.N_DESCRIPTION:<{config.DIDDATA_SUMMARY_MAX_WIDTH}}   {len(did_modeldata)}")

        print("=" * total_width)

        return self

    def analysis(
        self, 
        log_outcome: bool = False,
        log_outcome_add: float = 0.01,
        FE_unit: bool = False, 
        FE_time: bool = False,
        demean: bool = False,
        cluster_SE_by: str = None,
        intercept: bool = True, 
        ITE: bool = False,
        GTE: bool = False,
        ITT: bool = False,
        GTT: bool = False,
        group_by: str = None,
        spillover_treatment: list = None,
        spillover_units: list = None,
        interactions: dict = None,
        confint_alpha: float = 0.05,
        bonferroni: bool = False,
        drop_missing: bool = True,
        missing_replace_by_zero: bool = False,
        verbose: bool = False
        ):

        """
        Run DiD or DDD analysis on the assembled data and return an instance 
        of class `DiffModel`.

        Parameters
        ----------
        log_outcome : bool, optional
            If True, log-transform the outcome variable before estimation.
        log_outcome_add : float, optional
            Add a constant to outcome variable before log-transform.
        FE_unit : bool, optional
            Include unit fixed effects.
        FE_time : bool, optional
            Include time fixed effects.
        demean : bool, optional
            If True, demean outcome and covariates before estimation (Within transformation).
        cluster_SE_by : str, optional
            Column name for clustering standard errors.
        intercept : bool, optional
            Include intercept in the model.
        ITE : bool, optional
            Estimate individual treatment effects. Default is False.
        GTE : bool, optional
            Estimate group treatment effects. Default is False.
        ITT : bool, optional
            Include individual time trends. Default is False.
        GTT : bool, optional
            Include group-specific time trends. Default is False.
        group_by : str, optional
            Column name to use for group-specific effects.
        spillover_treatment : list, optional
            Treatments for which to create spillover variables.
        spillover_units : list, optional
            Units to flag as exposed to spillover.
        interactions : dict
            Dictionary with treatment interaction variables to be
            built from treatment variables.
        confint_alpha : float, optional
            Significance level for confidence intervals.
        bonferroni : bool, optional
            If True, apply Bonferroni correction to multiple tests.
        drop_missing : bool, optional
            If True, drop missing observations before estimation.
        missing_replace_by_zero : bool, optional
            If True, replace missing values with zero.
        verbose : bool, optional
            If True, print progress messages.

        Returns
        -------
        DiffModel
            Fitted model object returned by ``didanalysis.did_analysis`` or ``ddd_analysis``.

        Examples
        --------
        >>> curfew_data_prepost=create_data(
        ...     outcome_data=curfew_DE,
        ...     unit_id_col="county",
        ...     time_col="infection_date",
        ...     outcome_col="infections_cum_per100000",
        ...     treatment_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     control_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"],
        ...     study_period=["2020-03-01", "2020-05-15"],
        ...     treatment_period=["2020-03-21", "2020-05-05"],
        ...     freq="D",
        ...     pre_post=True
        ...     )
        >>> curfew_model_prepost=curfew_data_prepost.analysis()
        """

        if spillover_treatment is None:
            spillover_treatment = []
        if spillover_units is None:
            spillover_units = []
        if interactions is None:
            interactions = {}

        did_modeldata = self.get_did_modeldata_df()
        outcome_col_original = self.data[3]

        covariates = self.data[5]

        groups_config = self.data[1].get_config()       
        
        treatment_config = self.data[2].get_config()
        
        treatment_meta = self.data[2].get_metadata()        
        freq = treatment_meta["frequency"]
        date_format = treatment_meta["date_format"]
        
        if groups_config[0]["DDD"]:            
                    
            TG_col = groups_config[0]["TG_col"]
            
            treatment_config = treatment_config[0]
            TT_col = treatment_config["TT_col"]
                        
            ddd_results = didanalysis.ddd_analysis(
                data = did_modeldata,
                unit_col = config.UNIT_COL,
                time_col = config.TIME_COL,
                TG_col = TG_col,
                TT_col = TT_col,
                BG_col = config.BG_COL,
                outcome_col = outcome_col_original,
                log_outcome = log_outcome,
                log_outcome_add = log_outcome_add,
                FE_unit = FE_unit,
                FE_time = FE_time,                
                covariates = covariates,
                confint_alpha = confint_alpha,
                freq = freq,
                date_format = date_format,
                drop_missing = drop_missing,
                missing_replace_by_zero = missing_replace_by_zero,
                verbose = verbose
                )

            return ddd_results
        
        else:           
        
            treatment_cols = self.get_treatment_cols()
            
            TT_col = [None]*len(treatment_cols)
            TG_col = [None]*len(treatment_cols)
            treatment_col = [None]*len(treatment_cols)
            after_treatment_col = [None]*len(treatment_cols)
            ATT_col = [None]*len(treatment_cols)
            
            for key, value in treatment_cols.items():

                TG_col[key] = groups_config[key]["TG_col"]
                TT_col[key] = value["TT_col"]
                treatment_col[key] = value["treatment_name"]
                
                if value["after_treatment_name"] is not None:
                    after_treatment_col[key] = value["after_treatment_name"]
                if value["ATT_col"] is not None:
                    ATT_col[key] = value["ATT_col"]            
            
            did_results = didanalysis.did_analysis(
                data = did_modeldata,
                TG_col = TG_col,
                TT_col = TT_col,
                treatment_col = treatment_col,
                unit_col = config.UNIT_COL,
                time_col = config.TIME_COL,
                demean = demean,
                outcome_col = outcome_col_original,
                after_treatment_col = after_treatment_col,
                ATT_col = ATT_col,
                pre_post = treatment_meta["pre_post"],
                log_outcome = log_outcome,
                log_outcome_add = log_outcome_add,
                FE_unit = FE_unit,
                FE_time = FE_time,
                cluster_SE_by = cluster_SE_by,
                intercept = intercept,
                ITE = ITE,
                GTE = GTE,
                ITT = ITT,
                GTT = GTT,
                group_by = group_by,
                covariates = covariates,
                spillover_treatment = spillover_treatment,
                spillover_units = spillover_units,
                interactions = interactions,
                confint_alpha = confint_alpha,
                bonferroni = bonferroni,
                freq = freq,
                date_format = date_format,
                drop_missing = drop_missing,
                missing_replace_by_zero = missing_replace_by_zero,
                verbose = verbose
                )

            return did_results

def merge_data(
    outcome_data: pd.DataFrame,
    unit_id_col: str,
    time_col: str,
    outcome_col: str,
    diff_groups: DiffGroups,
    diff_treatment: DiffTreatment,
    drop_missing: bool = True,
    missing_replace_by_zero: bool = False,
    keep_columns: bool = False,
    verbose: bool = False
    ):

    """
    Merge outcome data with groups and treatment timing to build a DiD dataset.

    Parameters
    ----------
    outcome_data : pandas.DataFrame
        Raw outcome data containing unit and time identifiers.
    unit_id_col : str
        Column name identifying observational units in ``outcome_data``.
    time_col : str
        Column name identifying time periods in ``outcome_data``.
    outcome_col : str
        Column name with the outcome variable.
    diff_groups : DiffGroups
        Groups object created by ``create_groups``.
    diff_treatment : DiffTreatment
        Treatment object created by ``create_treatment``.
    drop_missing : bool, optional
        If True, drop rows with missing values after merging.
    missing_replace_by_zero : bool, optional
        If True, replace missing values with zero instead of dropping.
    keep_columns : bool, optional
        If True, keep all columns from ``outcome_data`` when merging.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    DiffData
        Assembled DiD data container ready for analysis.

    Examples
    --------
    >>> curfew_groups=create_groups(
    ...     treatment_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
    ...     control_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"]
    ...     )
    >>> curfew_treatment_prepost=create_treatment(
    ...     study_period=["2020-03-01", "2020-05-15"],
    ...     treatment_period=["2020-03-21", "2020-05-05"],
    ...     freq = "D",
    ...     pre_post = True
    ...     )
    >>> curfew_data_prepost_merge=merge_data(
    ...     outcome_data=curfew_DE,
    ...     unit_id_col="county",
    ...     time_col="infection_date",
    ...     outcome_col="infections_cum_per100000",
    ...     diff_groups=curfew_groups,
    ...     diff_treatment=curfew_treatment_prepost
    ...     )
    >>> curfew_data_prepost_merge.summary()
    """

    tools.check_columns(
        df = outcome_data,
        columns = [
            unit_id_col, 
            time_col, 
            outcome_col
            ]
        )

    groups_data_df = diff_groups.get_data()
    groups_data_df = groups_data_df[0]
    
    groups_config = diff_groups.get_config()
    groups_config = groups_config[0]
    
    treatment_data = diff_treatment.get_data()
    treatment_data_df = treatment_data[0]
    treatment_config = diff_treatment.get_config()
    treatment_config = treatment_config[0]    

    TT_col = treatment_config["TT_col"]
    
    if treatment_config["after_treatment_period"]:
        ATT_col = treatment_config["ATT_col"]
    else:
        ATT_col = None
        after_treatment_name = None
    
    TG_col = groups_config["TG_col"]
        
    if treatment_config["treatment_name"] is not None:
        treatment_name = treatment_config["treatment_name"]        
    else:
        treatment_name = config.TREATMENT_COL
        
    if treatment_config["after_treatment_period"]:
        if treatment_config["treatment_name"] is not None:
            after_treatment_name = treatment_name + "_after"
        else:
            after_treatment_name = f"{config.TG_COL}{config.DELIMITER_INTERACT}{config.ATT_COL}"
      
    did_modeldata = groups_data_df.merge(
        treatment_data_df, 
        how = "cross"
        )

    did_modeldata[treatment_name] = did_modeldata[TG_col] * did_modeldata[TT_col]

    if treatment_config["after_treatment_period"]:
        did_modeldata[after_treatment_name] = did_modeldata[TG_col] * did_modeldata[ATT_col]

    did_modeldata = tools.panel_index(
        data=did_modeldata,
        unit_col=config.UNIT_COL,
        time_col=config.TIME_COL,
        verbose=verbose
        )

    outcome_data = tools.panel_index(
        data=outcome_data,
        unit_col=unit_id_col,
        time_col=time_col,
        verbose=verbose
        )

    if verbose:
        print("Merging groups and treatment data", end = " ... ")

    if keep_columns:
        outcome_data_short = outcome_data
    else:
        outcome_data_short = outcome_data[[config.UNIT_TIME_COL, outcome_col]]

    did_modeldata = did_modeldata.merge(
        outcome_data_short, 
        on=config.UNIT_TIME_COL, 
        how="left"
        )
    
    if drop_missing or missing_replace_by_zero:
        modeldata_ismissing = tools.is_missing(
            data = did_modeldata, 
            drop_missing = drop_missing,
            missing_replace_by_zero = missing_replace_by_zero,
            verbose = False
            )
        did_modeldata = modeldata_ismissing[2]
 
    outcome_col_original = outcome_col
    unit_time_col_original = unit_id_col, time_col
    
    treatment_cols = {
        0:  {
            "TT_col": TT_col, 
            "ATT_col": ATT_col, 
            "TG_col": TG_col,
            "treatment_name": treatment_name, 
            "after_treatment_name": after_treatment_name
            }
        }

    timestamp = {}
    timestamp[0] = helper.create_timestamp(function="merge_data")

    did_data_all = DiffData(
        did_modeldata, 
        diff_groups, 
        diff_treatment, 
        outcome_col_original,
        unit_time_col_original,
        [],
        treatment_cols,
        timestamp,
        {}
        )

    if verbose:
        print("OK")

    return did_data_all

def create_data(
    outcome_data: pd.DataFrame,
    unit_id_col: str,
    time_col: str,
    outcome_col: str,
    treatment_group,
    control_group,
    study_period: list,
    treatment_period: list,
    treatment_name: str = None,
    freq: str = "D",
    date_format: str = "%Y-%m-%d",
    pre_post: bool = False,
    after_treatment_period: bool = False,
    drop_missing: bool = True,
    missing_replace_by_zero: bool = False,
    verbose: bool = False
    ):

    """
    Create groups, treatment timing, and merge into a DiD dataset.

    Parameters
    ----------
    outcome_data : pandas.DataFrame
        Raw outcome data containing unit and time identifiers.
    unit_id_col : str
        Column name for observational units.
    time_col : str
        Column name for time periods.
    outcome_col : str
        Column name with the outcome variable.
    treatment_group : iterable
        Units belonging to the treatment group.
    control_group : iterable
        Units belonging to the control group.
    study_period : list
        [start_date, end_date] of the study period.
    treatment_period : list
        [start_date, end_date] of the treatment period.
    treatment_name : str, optional
        Optional name for the treatment.
    freq : str, optional
        Frequency string for date_range (default 'D').
    date_format : str, optional
        Date format used for input parsing.
    pre_post : bool, optional
        If True, create a pre-post design.
    after_treatment_period : bool, optional
        If True, include an after-treatment ATT indicator.
    drop_missing : bool, optional
        If True, drop missing observations before merging/analysis. Default is True.
    missing_replace_by_zero : bool, optional
        If True, replace missing values by zero when requested. Default is False.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    DiffData
        Assembled DiD dataset ready for analysis.

    Examples
    --------
    >>> curfew_data_prepost=create_data(
    ...     outcome_data=curfew_DE,
    ...     unit_id_col="county",
    ...     time_col="infection_date",
    ...     outcome_col="infections_cum_per100000",
    ...     treatment_group=curfew_DE.loc[curfew_DE["Bundesland"].isin([9,10,14])]["county"],
    ...     control_group=curfew_DE.loc[~curfew_DE["Bundesland"].isin([9,10,14])]["county"],
    ...     study_period=["2020-03-01", "2020-05-15"],
    ...     treatment_period=["2020-03-21", "2020-05-05"],
    ...     freq="D",
    ...     pre_post=True
    ...     )
    >>> curfew_data_prepost.summary()
    """

    groups = create_groups(
        treatment_group, 
        control_group,
        treatment_name = treatment_name,
        verbose = verbose
        )
    
    treatment = create_treatment(
        study_period = study_period, 
        treatment_period = treatment_period, 
        freq = freq,
        date_format = date_format,
        pre_post = pre_post,
        treatment_name = treatment_name,
        after_treatment_period = after_treatment_period,
        verbose = verbose
        )    
    
    did_data_all = merge_data(
        outcome_data = outcome_data,
        unit_id_col = unit_id_col,
        time_col = time_col,
        outcome_col = outcome_col,
        diff_groups = groups,
        diff_treatment = treatment,
        drop_missing = drop_missing,
        missing_replace_by_zero = missing_replace_by_zero,
        verbose = verbose
        )

    return did_data_all

def create_counterfactual(
    data: pd.DataFrame,
    y: str,
    X: list,
    unit_col: str,
    treatment_col: str,
    time_col: str,
    cf_for_unit: str,
    use_treatment_col: bool = False,
    use_data: str = "both",
    model_type: str = "ols",
    test_size: float = 0.2,
    train_size: float = None,
    model_n_estimators: int = 1000,
    model_max_features: float = 0.9,
    model_min_samples_split = 2,
    rf_max_depth = None,
    gb_iterations = 100,
    gb_max_depth = 3,
    gb_learning_rate = 0.1,
    knn_n_neighbors = 5,
    svr_kernel = "rbf",
    xgb_learning_rate = 0.1,
    lgbm_learning_rate = 0.1,
    mlp_max_iter: int = 200,
    mlp_hidden_layer_sizes: tuple = (100,),
    mlp_activation: str = "relu",
    mlp_solver: str = "adam",
    mlp_alpha: float = 0.0001,
    mlp_learning_rate: str = "constant",
    mlp_learning_rate_init: float = 0.001,
    random_state = 71,
    verbose: bool = False
    ):
   
    """
    Train a predictive model on control/treatment pre-period data to generate counterfactuals.

    Parameters
    ----------
    data : pandas.DataFrame
        DataFrame containing outcome ``y``, predictors ``X``, unit/time and treatment columns.
    y : str
        Outcome column name.
    X : list
        Predictor column names used to train the counterfactual model.
    unit_col : str
        Unit identifier column name.
    treatment_col : str
        Treatment indicator column name.
    time_col : str
        Time column name.
    cf_for_unit : str
        Unit id for which a counterfactual should be generated (excluded from training).
    use_treatment_col : bool, optional
        If True, treatment variable is included into counterfactual prediction.
    use_data : {'both','treatment','control'}, optional
        Subset used for training the predictive model (default 'both').
    model_type : str, optional
        Model type passed to ``tools.model_wrapper`` (e.g. 'ols','rf','xgb').
    test_size : float or int, optional
        Fraction or number of data to reserve for testing.
        Passed to `sklearn.model_selection.train_test_split`;
        see the corresponding documentation.
    train_size : float or int, optional
        Fraction or number of data to define for training.
        Passed to `sklearn.model_selection.train_test_split`;
        see the corresponding documentation.
    shuffle : bool, optional
        Whether or not to shuffle the data before splitting.
        Passed to `sklearn.model_selection.train_test_split`;
        see the corresponding documentation. 
    stratify : array-like, default=None
        If not None, data is split in a stratified fashion, 
        using this as the class labels.
        Passed to `sklearn.model_selection.train_test_split`;
        see the corresponding documentation.
    model_n_estimators : int, optional
        The number of estimators in the ensemble.
        Passed to `BaggingRegressor` and `RandomForestRegressor`;
        see the corresponding documentation. 
    model_max_features : int or float, optional
        Passed to `BaggingRegressor`, `RandomForestRegressor`,
        and `GradientBoostingRegressor`; see the corresponding documentation.
    model_min_samples_split : int or float, optional
        Minimum number of samples required to split an internal node.
        Passed to `RandomForestRegressor`; 
        see the corresponding documentation.
    rf_max_depth : int, optional
        Maximum depth of trees in Random Forest Regression.
        Passed to `RandomForestRegressor`; see the corresponding documentation.
    gb_iterations : int, optional
        Passed to `GradientBoostingRegressor`, `XGBRegressor`, 
        and `LGBMRegressor`; see the corresponding documentation.
    gb_max_depth : int, optional
        Maximum depth trees in Gradient Boosting Regression.
        Passed to `GradientBoostingRegressor`; 
        see the corresponding documentation.
    gb_learning_rate : float, optional
        Weighting with respect to the contribution of each tree
        in the Gradient Boosting algorithm.
        Passed to `GradientBoostingRegressor`; 
        see the corresponding documentation.
    knn_n_neighbors : int, optional
        Number of neighbors to use in Nearest-neighbor algorithm.
        Passed to `KNeighborsRegressor`; 
        see the corresponding documentation.
    svr_kernel : str or callable, optional
        Kernel type to be used in the Support Vector Regression algorithm.
        Passed to `SVR`; see the corresponding documentation.
    xgb_learning_rate : float, optional
        Weighting with respect to the contribution of each tree
        in the Extreme Gradient Boosting algorithm.
        Passed to `XGBRegressor`; see the corresponding documentation.
    lgbm_learning_rate : float, optional
        Weighting with respect to the contribution of each tree
        in the Light Gradient Boosting algorithm.
        Passed to `LGBMRegressor`; see the corresponding documentation.
    mlp_max_iter : int, optional
        Maximum number of iterations for the Multi-layer Perceptron algorithm.
    mlp_hidden_layer_sizes : tuple, optional
        The ith element represents the number of neurons in the ith hidden layer.    
    mlp_activation : str, optional
        Activation function for the Multi-layer Perceptron algorithm: {"relu", "identity", "logistic", "tanh"}.
    mlp_solver : str, optional
        The solver for weight optimization in the Multi-layer Perceptron algorithm: {"lbfgs", "sgd", "adam"}.
    mlp_alpha: float, optional
        L2 penalty (regularization term) parameter for the Multi-layer Perceptron algorithm
    mlp_learning_rate : str, optional
        Learning rate schedule for weight updates in the Multi-layer Perceptron algorithm: {"constant", "invscaling", "adaptive"}.
    mlp_learning_rate_init: float, optional
        Initial learning rate for weight updates in the Multi-layer Perceptron algorithm.
    random_state : int, optional
        Random seed for reproducibility.
        Passed to `sklearn.model_selection.train_test_split`
        and regressors; see the corresponding documentations.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    list
        [counterfactual_pred (list from model_wrapper), data_cf (training DataFrame), data_unit (observations for cf unit)].

    Examples
    --------
    >>> result = create_counterfactual(
    ...     data=curfew_DE, 
    ...     y='infections_cum_per100000', 
    ...     X=['comm_index','TourPer1000'],
    ...     unit_col='county', 
    ...     treatment_col='Curfew', 
    ...     time_col='infection_date', 
    ...     cf_for_unit='counterfac'
    ...     )
    """

    warnings.warn(
        "create_counterfactual() is deprecated and will be replaced in a future version.",
        DeprecationWarning,
        stacklevel=2
    )
    
    if not isinstance(y, str):
        if isinstance(y, list):
            if len(y) == 1:
                y = y[0]
            elif len(y) == 0:
                raise ValueError("Parameter 'y' was stated as empty list")
            else:
                raise ValueError(f"Parameter 'y' was stated as list with {len(y)} entries")
        else:
            raise TypeError(f"Parameter 'y' must be stated as str, not: {y}")
        
    if not isinstance(X, list):
        if isinstance(X, str):
            X = [X]
        else:
            raise TypeError(f"Parameter 'X' must be stated as list of strings, not: {X}")
    
    cols = [
        unit_col, 
        time_col,
        y,
        treatment_col
        ]
    
    if use_treatment_col:
        X.append(treatment_col)
        
    cols.extend(X)
    
    data = data[cols].copy()
    
    data_len = len(data)
    data = data.dropna()
    if len(data) < data_len:
        print(f"WARNING: Because of NaN values, {data_len-len(data)} observations were skipped.")

    isnotreatment = tools.is_notreatment(
        data = data,
        unit_col = unit_col,
        treatment_col = treatment_col,
        verbose = verbose
        )
    if not isnotreatment[0] and verbose:
        print(f"NOTE: No {config.NO_TREATMENT_CG_DESCRIPTION}. Counterfactual will not cover full treatment time.")    
    
    data_unit = data.loc[data[unit_col].astype(str) == cf_for_unit]
    assert len(data_unit) > 0, f"Observational unit '{cf_for_unit}' does not exist in model data"
    
    data = data.loc[data[unit_col].astype(str) != cf_for_unit]    
    
    isnotreatment = tools.is_notreatment(
        data = data,
        unit_col = unit_col,
        treatment_col = treatment_col,
        verbose = verbose
        )
    control_group = isnotreatment[2]
    
    units_tt = tools.treatment_times(
        data = data,
        unit_col = unit_col,
        time_col = time_col,
        treatment_col = treatment_col,
        verbose = verbose
        )[0]
    units = tools.unique(units_tt[unit_col])  
    
    if not isnotreatment[0]:
        print(f"WARNING: No {config.TREATMENT_GROUP_DESCRIPTION} units in model data left.")
    
    if verbose:
        print(f"Creating data for counterfactual with {len(X)} independent variables", end = " ... ")
    
    data_TG = pd.DataFrame(columns = data.columns)

    for unit in units:
        data_TG_unit = data.loc[data[unit_col].astype(str) == unit]
        data_TG_unit = data_TG_unit[data_TG_unit[time_col] < units_tt.loc[unit_col == unit, "treatment_min"]]
        data_TG = pd.concat(
            [data_TG, data_TG_unit],
            ignore_index=True
        )
    data_CG = data[data[unit_col].astype(str).isin(control_group)].copy()
     
    if use_data == "treatment":
        data_cf = data_TG       
    elif use_data == "control":
        data_cf = data_CG
    else:
        data_cf = pd.concat(
            [
                data_TG, 
                data_CG
                ],
            ignore_index=True
        )
    
    data_cf[X] = data_cf[X].apply(pd.to_numeric, errors='coerce')
    
    if verbose:
        print("OK")
    
    counterfactual_pred = tools.model_wrapper(
        y = data_cf[y],
        X = data_cf[X],
        model_type = model_type,
        test_size = test_size,
        train_size = train_size,
        model_n_estimators = model_n_estimators,
        model_max_features = model_max_features,
        model_min_samples_split = model_min_samples_split,
        rf_max_depth = rf_max_depth,
        gb_iterations = gb_iterations,
        gb_max_depth = gb_max_depth,
        gb_learning_rate = gb_learning_rate,
        knn_n_neighbors = knn_n_neighbors,
        svr_kernel = svr_kernel,
        xgb_learning_rate = xgb_learning_rate,
        lgbm_learning_rate = lgbm_learning_rate,
        mlp_max_iter = mlp_max_iter,
        mlp_hidden_layer_sizes = mlp_hidden_layer_sizes,
        mlp_activation = mlp_activation,
        mlp_solver = mlp_solver,
        mlp_alpha = mlp_alpha,
        mlp_learning_rate = mlp_learning_rate,
        mlp_learning_rate_init = mlp_learning_rate_init,
        random_state = random_state,
        verbose = verbose
        )

    model_estimation_error = counterfactual_pred[5]
    model_estimation_error_text = ""

    if model_estimation_error:

        model_estimation_error_text = counterfactual_pred[6]
        print(f"WARNING: The desired {config.MODEL_WRAPPER_AVAILABLE[model_type]} model was not estimated. The following error occurred: '{model_estimation_error_text}'.")

    else:

        if verbose:
            print(f"Counterfactual prediction for observational unit '{cf_for_unit}'", end = " ... ")
        
        data_unit[treatment_col] = 0
        data_unit[y] = counterfactual_pred[1].predict(data_unit[X])
        
        if verbose:
            print("OK")
    
    return [
        counterfactual_pred, 
        data_cf, 
        data_unit,
        model_estimation_error,
        model_estimation_error_text
        ]