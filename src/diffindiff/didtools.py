#-----------------------------------------------------------------------
# Name:        didtools (diffindiff package)
# Purpose:     Additional tools for Difference-in-Differences Analysis
# Author:      Thomas Wieland 
#              ORCID: 0000-0001-5168-9846
#              mail: geowieland@googlemail.com              
# Version:     2.2.11
# Last update: 2026-12-02 20:33
# Copyright (c) 2025-2026 Thomas Wieland
#-----------------------------------------------------------------------


import pandas as pd
import numpy as np
import re
from datetime import datetime
from collections.abc import Iterable
from statsmodels.formula.api import ols
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
import warnings

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None
try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None


import diffindiff.config as config


def check_columns(
    df: pd.DataFrame, 
    columns: list,
    verbose: bool = config.VERBOSE
    ):

    """
    Check that the given columns exist in a DataFrame
    and whether there are duplicated column names.

    Parameters
    ----------
    df : pandas.DataFrame
        Data frame to check.
    columns : list
        List of column names to verify.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    None

    Raises
    ------
    KeyError
        If any column from ``columns`` is missing in ``df``.
    KeyError
        If any column from ``columns`` is duplicated.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({'a':[1]})
    >>> check_columns(df, ['a'])
    """

    if len(columns) > 0:

        key_errors = []
        
        if verbose:
            print(f"Checking if column(s) {', '.join(columns)} exist(s) in data frame", end=" ... ")
        
        missing_columns = [col for col in columns if col not in df.columns]
        
        if verbose:
            print("OK")
        
        if missing_columns:
            key_errors.append(f"Data do not contain column(s): {', '.join(missing_columns)}")

        if verbose:
            print("Checking whether columns are duplicated in data frame", end = " ... ")

        cols_duplicated = df.columns[df.columns.duplicated()].tolist()

        if verbose:
            print("OK")

        if len(cols_duplicated) > 0:
            key_errors.append(f"Data contain duplicated relevant columns: {', '.join(cols_duplicated)}")

        if len(key_errors) > 0:
            raise KeyError(f"{' '.join(key_errors)}")

def is_numeric(
    df: pd.DataFrame, 
    columns: list,
    as_float: bool = False,
    verbose: bool = config.VERBOSE
    ):

    """
    Check whether specified columns in a DataFrame are numeric.

    Parameters
    ----------
    df : pandas.DataFrame
        Data frame containing the columns.
    columns : list
        List of column names to check for numeric dtype.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    None

    Raises
    ------
    KeyError
        If any column in ``columns`` is not numeric.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({'x':[1,2]})
    >>> is_numeric(df, ['x'])
    """

    df = df.copy()

    if len(columns) > 0:
        
        if verbose:
            print(f"Checking if column(s) {', '.join(columns)} are numeric", end=" ... ")
        
        non_numeric_columns = []
        
        for col in columns:
        
            try:
                if as_float:
                    df[col] = df[col].astype(float)
                else:
                    df[col] = df[col].astype(int)
            except Exception:
                non_numeric_columns.append(col)
                    
        if verbose:
            print("OK")
        
        if non_numeric_columns:
            raise KeyError(f"Data frame contains non-numeric column(s): {', '.join(non_numeric_columns)}")

    return df

def panel_index(
    data: pd.DataFrame,
    unit_col: str,
    time_col: str,
    verbose: bool = config.VERBOSE
    ):

    """
    Create a unit-time index.

    Parameters
    ----------
    data : pandas.DataFrame
        Panel data frame.
    unit_col : str
        Column name identifying units.
    time_col : str
        Column name identifying time periods.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    pandas.DataFrame
        The input data with a unit-time index column added if missing.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({'unit':[1],'time':['2020-01-01']})
    >>> panel_index(df, 'unit', 'time')
    """

    to_str = []

    if unit_col is not None:
        if data[unit_col].dtype != 'object':
            data[unit_col] = data[unit_col].astype(str)
            to_str.append(unit_col)
    else:
        if verbose:
            print("NOTE: No unit column was stated")

    if time_col is not None:
        if data[time_col].dtype != 'object':
            data[time_col] = data[time_col].astype(str)
            to_str.append(time_col)
    else:
        if verbose:
            print("NOTE: No time column was stated")

    if verbose and len(to_str) > 0:
        print(f"NOTE: The following columns were converted to str: {', '.join(to_str)}.")

    if config.UNIT_TIME_COL not in data.columns:
        
        if unit_col is not None and time_col is not None:

            data[config.UNIT_TIME_COL] = data[unit_col]+config.DELIMITER+data[time_col]
            
            if verbose:
                print(f"NOTE: The following unit-time-index column was created: {config.UNIT_TIME_COL}.")

        else:

            if verbose:
                print("No unit-time-index column was created.")

    return data

def is_balanced(
    data: pd.DataFrame,
    unit_col: str,
    time_col: str,
    outcome_col: str,
    other_cols: list = None,
    verbose: bool = config.VERBOSE
    ):

    """
    Check whether panel data are balanced with respect to relevant columns.

    Parameters
    ----------
    data : pandas.DataFrame
        Panel data.
    unit_col : str
        Column name for units.
    time_col : str
        Column name for time.
    outcome_col : str
        Column name for outcome variable.
    other_cols : list, optional
        Additional columns that should be present for balance calculation.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    bool
        True if balanced, False otherwise.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({'u':[1,1],'t':[1,2],'y':[0,1]})
    >>> is_balanced(df, 'u', 't', 'y')
    """

    if other_cols is None:
        other_cols = []

    cols_relevant = [unit_col, time_col, outcome_col] + other_cols

    if verbose:
        print(f"Checking whether panel data is balanced with respect to {len(cols_relevant)} columns", end = " ... ")

    panel = data[cols_relevant].copy()

    warnings = []

    if panel.isnull().any().any():
        warnings.append("Relevant columns contain missing values.")
        
    pair_counts = panel[[unit_col, time_col]].dropna().groupby([unit_col, time_col]).size()
    if (pair_counts != 1).any():
        warnings.append("Unit-time pairs are duplicated or incomplete.")

    units = panel[unit_col].dropna().unique()
    times = panel[time_col].dropna().unique()
    expected_pairs = set((u, t) for u in units for t in times)
    observed_pairs = set(pair_counts.index.tolist())
    if observed_pairs != expected_pairs:
        warnings.append("Some unit-time combinations are missing.")
        
    if verbose:
        print("OK")

    if len(warnings) > 0:

        if verbose:
            print(f"WARNING: {' '.join(warnings)}")

        return False
    
    else:
        return True

def is_dummy(
    iterable,
    verbose: bool = config.VERBOSE
    ):

    """
    Test whether an iterable represents a binary dummy variable.

    Parameters
    ----------
    iterable : Iterable
        Iterable of values (e.g., list, Series) to test.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    list
        [is_binary (bool), unique_values (set)]

    Raises
    ------
    ValueError
        If ``iterable`` is not iterable.

    Examples
    --------
    >>> is_dummy([0,1,1,0])
    [True, {0, 1}]
    """

    if not isinstance(iterable, Iterable):
        raise ValueError(f"Stated parameter 'iterable' is not iterable: {iterable}.")
    
    if verbose:
        print("Checking whether iterable is a dummy variable", end = " ... ")

    iterable_as_series = pd.Series(iterable)

    unique_values = set(iterable_as_series.dropna().unique())

    if unique_values == {0, 1}:
        binary = True
    else:
        binary = False
    
    if verbose:
        print("OK")

    return [
        binary,
        unique_values
    ]

def is_binary(
    data: pd.DataFrame,
    treatment_col: str,
    verbose: bool = config.VERBOSE
    ):

    """
    Check whether a treatment column in a DataFrame is binary.

    Parameters
    ----------
    data : pandas.DataFrame
        Data frame containing the treatment column.
    treatment_col : str
        Name of the treatment column.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    list
        [is_binary (bool), treatment_format (str)]

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({'tr':[0,1,0]})
    >>> is_binary(df, 'tr')
    [True, 'Binary']
    """

    if verbose:
        print(f"Checking whether treatment '{treatment_col}' is binary", end = " ... ")
    
    is_binary_check = is_dummy(
        data[treatment_col],
        verbose=False
        )
    binary = is_binary_check[0]
    unique_values = is_binary_check[1]
    
    if unique_values == {0, 1}:
        treatment_format = "Binary"
    elif unique_values == {0}:
        treatment_format = "Constant (no treatment)"
    elif unique_values == {1}:
        treatment_format = "Constant (no control)"
    elif len(unique_values) > 2:
        treatment_format = "Continuous"
    else:
        treatment_format = "Unknown"
    
    if verbose:
        print("OK")

        if not binary:
            print(f"NOTE: treatment column '{treatment_col}' is not binary. Likely treatment format is: {treatment_format}.")
    
    return [
        binary,
        treatment_format
        ]           

def is_missing(
    data: pd.DataFrame,
    drop_missing: bool = True,
    missing_replace_by_zero: bool = False,
    fill_na = 0,
    verbose: bool = config.VERBOSE
    ):

    """
    Check for missing values and optionally drop or replace them.

    Parameters
    ----------
    data : pandas.DataFrame
        Data frame to inspect.
    drop_missing : bool, optional
        If True, drop rows with missing values in relevant columns.
    missing_replace_by_zero : bool, optional
        If True, replace missing values by ``fill_na``.
    fill_na : any, optional
        Value to replace missing values with when ``missing_replace_by_zero`` is True.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    list
        [missing_outcome_var (bool), missing_true_vars (list), data (DataFrame), drop_missing (bool), missing_replace_by_zero (bool)]

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({'a':[1, None]})
    >>> is_missing(df, drop_missing=True)
    """

    if verbose:
        print("Checking whether data frame contains missing values", end = " ... ")

    missing_outcome = data.isnull().any()
    missing_outcome_var = any(missing_outcome == True)

    missing_true_vars = []
    if missing_outcome_var:
        missing_true_vars = [name for name, value in missing_outcome.items() if value]        
        
    if verbose:
        print("OK")

    if len(missing_true_vars) > 0:
        print(f"WARNING: Data frame contains columns with missing values: {', '.join(missing_true_vars)}.")

    if drop_missing and not missing_replace_by_zero and len(missing_true_vars) > 0:
        
        if verbose:
            print("Dropping rows with missing values", end = " ... ")
        
        data = data.dropna(subset = missing_true_vars)
        
        if verbose:
            print("OK")
        
    if missing_replace_by_zero:
        
        if verbose:
            print(f"Replacing missing values with {fill_na}", end = " ... ")
            
        data[missing_true_vars] = data[missing_true_vars].fillna(0)
        
        if verbose:
            print("OK")

    return [
        missing_outcome_var, 
        missing_true_vars, 
        data,
        drop_missing,
        missing_replace_by_zero
        ]

def is_simultaneous(
    data: pd.DataFrame,
    unit_col: str,
    time_col: str,
    treatment_col: str,
    pre_post: bool = False,
    verbose: bool = config.VERBOSE
    ):
    
    """
    Determine whether a treatment is simultaneous or staggered across units.

    Parameters
    ----------
    data : pandas.DataFrame
        Panel data.
    unit_col : str
        Column name for units.
    time_col : str
        Column name for time.
    treatment_col : str
        Treatment column name.
    pre_post : bool, optional
        If True, treat data as pre-post (simultaneous).
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    bool
        True if treatment is simultaneous, False if staggered.

    Examples
    --------
    >>> is_simultaneous(df, 'unit', 'time', 'treat')
    """
    
    if pre_post:
        
        if verbose:
            print(f"Data for treatment '{treatment_col}' is pre-post data and considered as simultaneous.")
        
        simultaneous = True
    
    else:
        
        data_isnotreatment = is_notreatment(
            data, 
            unit_col, 
            treatment_col,
            verbose=False
            )
        
        if verbose:
            print(f"Checking whether treatment '{treatment_col}' is simultaneous or staggered", end = " ... ")
        
        treatment_group = data_isnotreatment[1]
        data_TG = data[data[unit_col].isin(treatment_group)]

        treated = data_TG[treatment_col] > 0

        simultaneous = (
            data_TG.assign(treated=treated)
            .groupby(time_col)["treated"]
            .nunique()
            .le(1)
            .all()
        )

        if verbose:
            print("OK")

        if not simultaneous and data_isnotreatment[0] and verbose:
            print(f"NOTE: Treatment '{treatment_col}' is not simultaneous.")

        if simultaneous and not data_isnotreatment[0]:
            print(f"WARNING: Treatment '{treatment_col}' is simultaneous and does not include a {config.NO_TREATMENT_CG_DESCRIPTION}")

    return simultaneous

def is_notreatment(
    data: pd.DataFrame,
    unit_col: str,
    treatment_col: str,
    verbose: bool = config.VERBOSE
    ):

    """
    Check whether a treatment includes units with no treatment.

    Parameters
    ----------
    data : pandas.DataFrame
        Panel data.
    unit_col : str
        Column name for units.
    treatment_col : str
        Treatment column name.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    list
        [no_treatment (bool), treatment_group (list), control_group (list)]

    Examples
    --------
    >>> is_notreatment(df, 'unit', 'treat')
    """

    if verbose:
        print(f"Checking whether treatment '{treatment_col}' includes a {config.NO_TREATMENT_CG_DESCRIPTION}", end = " ... ")

    data_relevant = data[[unit_col, treatment_col]]

    treatment_timepoints = (data_relevant.groupby(unit_col)[treatment_col].sum())
    treatment_timepoints = treatment_timepoints.reset_index()

    no_treatment = (treatment_timepoints[treatment_col] == 0).any()
    if (treatment_timepoints[treatment_col] == 0).all() or (treatment_timepoints[treatment_col] == 1).all():
        no_treatment = False

    treatment_group = treatment_timepoints.loc[treatment_timepoints[treatment_col] > 0, unit_col]
    treatment_group = treatment_group.tolist()
    control_group = treatment_timepoints.loc[treatment_timepoints[treatment_col] == 0, unit_col]
    control_group = control_group.tolist()
    
    if verbose:
        print("OK")

    if not no_treatment:
        print(f"WARNING: treatment '{treatment_col}' does not include a {config.NO_TREATMENT_CG_DESCRIPTION}.")

    return [
        no_treatment, 
        treatment_group, 
        control_group
        ]

def treatment_group_col(
    data: pd.DataFrame,
    unit_col: str,
    treatment_col: str,
    create_TG_col: str = "TG",
    verbose: bool = config.VERBOSE
    ):

    """
    Create a treatment-group indicator column in the data.

    Parameters
    ----------
    data : pandas.DataFrame
        Panel data.
    unit_col : str
        Column name for units.
    treatment_col : str
        Treatment column name.
    create_TG_col : str, optional
        Name for the created treatment-group column.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    list
        [data (DataFrame), has_no_treatment (bool), created_column_name (str)]

    Examples
    --------
    >>> treatment_group_col(df, 'unit', 'treat')
    """

    isnotreatment = is_notreatment(
        data = data,
        unit_col = unit_col,
        treatment_col = treatment_col
        )
    
    if verbose:
        print(f"Creating treatment group column {create_TG_col} for treatment '{treatment_col}'", end = " ... ")
    
    create_TG_col_exists = False
    if create_TG_col in data.columns:
        create_TG_col_exists = True        
        create_TG_col = f"{config.TG_COL}{config.DELIMITER}{treatment_col}"        

    treatment_group = isnotreatment[1]

    data[create_TG_col] = 0
    data.loc[data[unit_col].astype(str).isin(treatment_group), create_TG_col] = 1

    if verbose:
        print("OK")

        if create_TG_col_exists:
            print(f"NOTE: Column {create_TG_col} already exists. Saved treatment group in column {config.TG_COL}{config.DELIMITER}{treatment_col}.")

    return [
        data, 
        isnotreatment[0], 
        create_TG_col
        ]

def treatment_time_col(
    data: pd.DataFrame,
    unit_col: str,
    time_col: str,
    treatment_col: str,
    create_TT_col: str = "TT",
    verbose: bool = config.VERBOSE
    ):

    """
    Create a treatment-time indicator column marking treatment periods.

    Parameters
    ----------
    data : pandas.DataFrame
        Panel data.
    unit_col : str
        Column name for units.
    time_col : str
        Column name for time.
    treatment_col : str
        Treatment column name.
    create_TT_col : str, optional
        Name for the created treatment-time column.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    list
        [data (DataFrame), treatment_timepoints (list), created_column_name (str)]

    Examples
    --------
    >>> treatment_time_col(df, 'unit', 'time', 'treat')
    """

    tt = treatment_times(
        data = data,
        unit_col = unit_col,
        time_col = time_col,
        treatment_col = treatment_col,
        verbose = verbose
        )[1]
    
    data[create_TT_col] = 0
    data.loc[data[time_col].isin(tt), create_TT_col] = 1

    return [
        data,
        tt,
        create_TT_col
    ]          

def untreated_units(
    data: pd.DataFrame,
    unit_col: str,
    treatment_col: list,
    verbose: bool = config.VERBOSE
    ):

    """
    Identify treated and untreated units for given treatment columns.

    Parameters
    ----------
    data : pandas.DataFrame
        Panel data.
    unit_col : str
        Column name for units.
    treatment_col : list
        List of treatment column names.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    list
        [no_units_treated (int), no_units_nontreated (int), units_treated (Series), units_nontreated (Series)]

    Examples
    --------
    >>> untreated_units(df, 'unit', ['treat'])
    """

    if verbose:
        print(f"Identifying treated and untreated units for treatment(s) {', '.join(treatment_col)}", end = " ... ")

    unit_sum = data.groupby(unit_col)[treatment_col].sum().sum(axis=1).reset_index(name="sum")

    units_treated = unit_sum.loc[unit_sum["sum"] > 0, unit_col]
    units_nontreated = unit_sum.loc[unit_sum["sum"] == 0, unit_col]
    no_units_treated = len(units_treated)
    no_units_nontreated = len(units_nontreated)

    if verbose:
        print("OK")

    return [
        no_units_treated,
        no_units_nontreated,
        units_treated,
        units_nontreated
        ]

def is_parallel(
    data: pd.DataFrame,
    unit_col: str,
    time_col: str,
    treatment_col: str,
    outcome_col: str,
    pre_post: bool = False,
    alpha = 0.05,
    verbose: bool = config.VERBOSE
    ):

    """
    Test parallel trends for treatment and control groups.

    Parameters
    ----------
    data : pandas.DataFrame
        Panel data.
    unit_col : str
        Column name for units.
    time_col : str
        Column name for time.
    treatment_col : str
        Treatment column name.
    outcome_col : str
        Outcome column name.
    pre_post : bool, optional
        If True, skip testing (pre-post design).
    alpha : float, optional
        Significance level for the test.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    list
        [parallel (bool|'not_tested'), fitted_ols_model or None]

    Examples
    --------
    >>> is_parallel(df, 'unit', 'time', 'treat', 'y')
    """

    modeldata_isnotreatment = is_notreatment(
        data = data,
        unit_col = unit_col,
        treatment_col = treatment_col,
        verbose = False
        )

    parallel = "not_tested"
    test_ols_model = None

    if not pre_post:

        no_pre_period = False
        
        if verbose:
            print(f"Testing outcome '{outcome_col}' for parallel time trends", end = " ... ")
        
        treatment_group = modeldata_isnotreatment[1]

        if config.ACCEPT_CONTINUOUS_TREATMENTS:
            
            if len(data[(data[unit_col].isin(treatment_group)) & (data[treatment_col] > 0)]) > 0:
            
                first_day_of_treatment = min(data[(data[unit_col].isin(treatment_group)) & (data[treatment_col] > 0)][time_col])
                
                data_test = data[data[time_col] < first_day_of_treatment].copy()
                data_test[config.TG_COL] = 0
                data_test.loc[data_test[unit_col].isin(treatment_group), config.TG_COL] = 1
                
                if config.TIME_COUNTER_COL not in data_test.columns:
                    data_test = date_counter(
                        df = data_test,
                        date_col = time_col, 
                        new_col = config.TIME_COUNTER_COL,
                        verbose = False
                        )
                data_test[f"{config.TG_COL}_x_{config.TIME_COL}"] = data_test[config.TG_COL]*data_test[config.TIME_COUNTER_COL]

                if len(data_test) > 0:

                    test_ols_model = ols(f'{outcome_col} ~ {config.TG_COL} + {config.TIME_COUNTER_COL} + {config.TG_COL}_x_{config.TIME_COL}', data = data_test).fit()
                    coef_TG_x_t_p = test_ols_model.pvalues[f"{config.TG_COL}_x_{config.TIME_COL}"]

                    if coef_TG_x_t_p < alpha:
                        parallel = False
                    else:
                        parallel = True

                else:
                    no_pre_period = True
            
            else:
                parallel = "not_tested"
                test_ols_model = None
            
        else:

            if len(data[(data[unit_col].isin(treatment_group)) & (data[treatment_col] == 1)]) > 0:
                
                first_day_of_treatment = min(data[(data[unit_col].isin(treatment_group)) & (data[treatment_col] == 1)][time_col])
                
                data_test = data[data[time_col] < first_day_of_treatment].copy()
                data_test[config.TG_COL] = 0
                data_test.loc[data_test[unit_col].isin(treatment_group), config.TG_COL] = 1
                
                if config.TIME_COUNTER_COL not in data_test.columns:
                    data_test = date_counter(
                        df = data_test,
                        date_col = time_col, 
                        new_col = config.TIME_COUNTER_COL,
                        verbose = False
                        )
                data_test[f"{config.TG_COL}_x_{config.TIME_COL}"] = data_test[config.TG_COL]*data_test[config.TIME_COUNTER_COL]

                if len(data_test) > 0:

                    test_ols_model = ols(f'{outcome_col} ~ {config.TG_COL} + {config.TIME_COUNTER_COL} + {config.TG_COL}_x_{config.TIME_COL}', data = data_test).fit()
                    coef_TG_x_t_p = test_ols_model.pvalues[f"{config.TG_COL}_x_{config.TIME_COL}"]

                    if coef_TG_x_t_p < alpha:
                        parallel = False
                    else:
                        parallel = True

                else:
                    no_pre_period = True
                
            else:
                parallel = "not_tested"
                test_ols_model = None
        
        if verbose:
            print("OK")

    if not pre_post:

        if parallel == "not_tested":
            print("WARNING: Data could not be tested for parallel time trends.")
        if no_pre_period:
            print("WARNING: Data could not be tested for parallel time trends because there is no pre-treatment period.")

    else:

        if verbose:
            print("NOTE: Data is pre-post data and parallel trends are not tested.")
      
    return [
        parallel, 
        test_ols_model
        ]

def is_panel(
    data: pd.DataFrame,
    unit_col: str,
    time_col: str,
    verbose: bool = config.VERBOSE
    ):

    """
    Check whether panel data is panel data 
    (>=2 units and >= 2 timepoints).

    Parameters
    ----------
    data : pandas.DataFrame
        Panel data.
    unit_col : str
        Column name for units.
    time_col : str
        Column name for time.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    bool
        True if panel data, False otherwise.

    Examples
    --------
    >>> is_panel(df, 'unit', 'time')
    """
    
    if verbose:
        print("Checking whether input data is panel data", end = " ... ")
    
    panel = True
    other_data_type = ""
    
    no_units = data[unit_col].nunique()
    no_timepoints = data[time_col].nunique()
    
    if no_units < 2 or no_timepoints < 2:
        panel = False
        
    if verbose:
        print("OK")
        
    if no_units < 2 and no_timepoints >= 2:
        other_data_type = "Single time series data"
    elif no_units > 2 and no_timepoints < 2:
        other_data_type = "Cross-sectional data"
    elif no_units < 2 and no_timepoints < 2:
        other_data_type = "Single observation"
        
    if not panel:
        print(f"WARNING: Input data contains {no_units} units and {no_timepoints} time points. It is not panel data but likely: {other_data_type}.")
        
    return panel, other_data_type

def is_prepost(
    data: pd.DataFrame,
    unit_col: str,
    time_col: str,
    verbose: bool = config.VERBOSE
    ):

    """
    Check whether panel data is pre-post (<=2 timepoints per unit).

    Parameters
    ----------
    data : pandas.DataFrame
        Panel data.
    unit_col : str
        Column name for units.
    time_col : str
        Column name for time.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    bool
        True if pre-post, False otherwise.

    Examples
    --------
    >>> is_prepost(df, 'unit', 'time')
    """

    if verbose:
        print("Checking whether panel data is pre-post or multi-period", end = " ... ")    
    
    prepost = False
    
    if data[time_col].nunique() == 2 and data[unit_col].nunique() > 1:
        prepost = True        
    
    if verbose:
        print("OK")
    
    if verbose:
        if prepost:
            print("NOTE: Panel data is pre-post.")
        else:
            print("NOTE: Panel data is multi-period panel data.")
            
    return prepost

def is_multiple_treatment_period(
    data: pd.DataFrame,
    unit_col: str,
    treatment_col: str,
    verbose: bool = config.VERBOSE
    ):

    """
    Check whether units experience multiple treatment periods.

    Parameters
    ----------
    data : pandas.DataFrame
        Panel data.
    unit_col : str
        Column name for units.
    treatment_col : str
        Treatment column name.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    list
        [multiple_treatment_period (bool), units_multiple (int), unit_treatment_periods (dict)]

    Examples
    --------
    >>> is_multiple_treatment_period(df, 'unit', 'treat')
    """

    if verbose:
        print(f"Checking treatment '{treatment_col}' for multiple treatment periods", end = " ... ")

    unit_treatment_periods = {}
    multiple_treatment_period = False
    units_multiple = 0

    for unit, data_sub in data.groupby(unit_col):
        
        unit_treatment = data_sub[treatment_col]

        groups = (unit_treatment != unit_treatment.shift()).cumsum()
        
        if config.ACCEPT_CONTINUOUS_TREATMENTS:
            periods_count = (unit_treatment > 0).groupby(groups).any().sum()
        else:
            periods_count = (unit_treatment == 1).groupby(groups).any().sum()

        unit_treatment_periods[unit] = int(periods_count)

    for value in unit_treatment_periods.values():

        if int(value) > 1:

            multiple_treatment_period = True

            units_multiple = units_multiple+1

    if verbose:
        print("OK")
    
        if units_multiple > 0:
            print(f"NOTE: There are {units_multiple} observational units with multiple treatment periods with respect to treatment '{treatment_col}'.")

    return [
        multiple_treatment_period,
        units_multiple,
        unit_treatment_periods
    ]

def date_counter(
    df: pd.DataFrame,
    date_col: str, 
    new_col: str = config.TIME_COUNTER_COL,
    verbose: bool = config.VERBOSE
    ):

    """
    Create a numeric time counter column for unique dates.

    Parameters
    ----------
    df : pandas.DataFrame
        Data frame containing the date column.
    date_col : str
        Column name with date values.
    new_col : str, optional
        Name for the created time counter column.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    pandas.DataFrame
        Data frame with the time counter column added.

    Examples
    --------
    >>> date_counter(df, 'date')
    """

    if new_col not in df.columns:
               
        if verbose:
            print(f"Building time counter for time column '{date_col}' in new column '{new_col}'", end = " ... ")    
            
        dates = df[date_col].unique()

        date_counter_df = pd.DataFrame(
            {
                'date': dates,
                new_col: range(1, len(dates) + 1)
                }
            )

        df = df.merge(
            date_counter_df,
            left_on = date_col,
            right_on = "date"
            )
    
        if verbose:
            print("OK")
    
    else:
        
        if verbose:
            print(f"Time counter column '{new_col}' already exists in data frame.")
        
        if not pd.api.types.is_numeric_dtype(df[new_col]):
            print(f"WARNING: Time counter column '{new_col}' is not numeric.")
    
    return df

def unique(data):

    """
    Return sorted unique values from several container types.

    Parameters
    ----------
    data : array-like or pandas object
        Input data from which to extract unique values.

    Returns
    -------
    list
        Sorted unique values. Returns empty list for None or empty inputs.

    Raises
    ------
    TypeError
        If an unsupported data type is provided.

    Examples
    --------
    >>> unique([1,2,2])
    [1, 2]
    """

    if data is None or (isinstance(data, (list, np.ndarray, pd.Series, pd.DataFrame)) and len(data) == 0):
        return []
    
    if isinstance(data, pd.DataFrame):
        values = data.values.ravel()

    elif isinstance(data, pd.Series):
        values = data.values.ravel()

    elif isinstance(data, np.ndarray):
        values = data.ravel()

    elif isinstance(data, list):
        values = data

    elif isinstance(data, set):
        values = list(data)

    else:
        raise TypeError(f"Unsupported data type: {type(data)}")
    
    unique_values = list(np.unique(values))
    return unique_values
 
def treatment_times(
    data: pd.DataFrame,
    unit_col: str,
    time_col: str,
    treatment_col: str,
    verbose: bool = config.VERBOSE
    ):

    """
    Identify treatment timepoints and per-unit treatment ranges.

    Parameters
    ----------
    data : pandas.DataFrame
        Panel data.
    unit_col : str
        Column name for units.
    time_col : str
        Column name for time.
    treatment_col : str
        Treatment column name.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    list
        [units_tt (DataFrame with treatment_min/max per unit), tt (list of treatment timepoints)]

    Raises
    ------
    KeyError
        If required columns are missing.

    Examples
    --------
    >>> treatment_times(df, 'unit', 'time', 'treat')
    """

    check_columns(
        df = data,
        columns = [
            unit_col, 
            time_col, 
            treatment_col
            ],
        verbose=verbose
        )
    
    is_multiple_treatment_period_result = is_multiple_treatment_period(
        data = data,
        unit_col = unit_col,
        treatment_col = treatment_col,
        verbose = verbose
        )    
    
    if verbose:
        print(f"Identifying treatment times for treatment '{treatment_col}'", end = " ... ")
    
    if config.ACCEPT_CONTINUOUS_TREATMENTS:
        tt = list(unique(data.loc[data[treatment_col] > 0, time_col]))
    else:
        tt = list(unique(data.loc[data[treatment_col] == 1, time_col]))
    
    units = unique(data[unit_col])
    
    units_tt = pd.DataFrame(columns = [unit_col, "treatment_min", "treatment_max"])
    
    for unit in units:
        
        if config.ACCEPT_CONTINUOUS_TREATMENTS:
            data_unit_tt = data[(data[unit_col] == unit) & (data[treatment_col] > 0)]
        else:
            data_unit_tt = data[(data[unit_col] == unit) & (data[treatment_col] == 1)]
        
        if data_unit_tt.empty:
            continue
        
        treatment_min = min(data_unit_tt[time_col])
        treatment_max = max(data_unit_tt[time_col])
        
        units_tt = pd.concat(
            [
                units_tt, 
                pd.DataFrame(
                    {
                        unit_col: [unit], 
                        "treatment_min": [treatment_min], 
                        "treatment_max": [treatment_max]
                        }
                    )
                ],
            ignore_index=True
        )
        
    if verbose:
        print("OK")
            
    return [
        units_tt,
        tt
    ]

def model_wrapper(
    y,
    X,
    model_type: str,
    test_size: float = 0.2,
    train_size: float = None,
    shuffle: bool = True,
    stratify = None,
    X_train: list = None, 
    X_test: list = None, 
    y_train: list = None, 
    y_test: list = None,
    model_n_estimators: int = 1000,
    model_max_features: float = 0.9,
    model_min_samples_split: int = 2,
    rf_max_depth: int = None,
    gb_iterations: int = 100,
    gb_max_depth: int = 3,
    gb_learning_rate: float = 0.1,
    knn_n_neighbors: int = 5,
    svr_kernel: str = "rbf",
    xgb_learning_rate: float = 0.1,
    lgbm_learning_rate: float = 0.1,
    mlp_max_iter: int = 200,
    mlp_hidden_layer_sizes: tuple = (100,),
    mlp_activation: str = "relu",
    mlp_solver: str = "adam",
    mlp_alpha: float = 0.0001,
    mlp_learning_rate: str = "constant",
    mlp_learning_rate_init: float = 0.001,
    random_state: int = 71,
    verbose: bool = config.VERBOSE
    ):

    """
    Train a machine learning or OLS regression model and return predictions and metrics.

    Parameters
    ----------
    y : array-like
        Dependent variable values.
    X : array-like
        Independent variables (features).
    model_type : str
        One of: 'ols', 'olsbg', 'dtbg', 'rf', 'gb', 'knn', 'svr', 'xgb', 'lgbm'.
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
    X_train : array-like, optional
        User-defined training feature data. Supply together with the other training and testing subsets.
    X_test : array-like, optional
        User-defined testing feature data. Supply together with the other training and testing subsets.
    y_train : array-like, optional
        User-defined training target values. Supply together with the other training and testing subsets.
    y_test : array-like, optional
        User-defined testing target values. Supply together with the other training and testing subsets.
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
        [y_pred (array), model (estimator), metrics (dict), params (dict), train/test split data (list)]

    Raises
    ------
    ValueError
        If ``model_type`` is not recognized.

    Examples
    --------
    >>> model_wrapper(y, X, model_type='ols')
    """

    warnings.warn(
        "didtools.model_wrapper() is deprecated and will be replaced in a future version.",
        DeprecationWarning,
        stacklevel=2
    )

    if model_type not in config.MODEL_WRAPPER_AVAILABLE_LIST:
        raise ValueError(f"Please enter a valid model type: {', '.join(config.MODEL_WRAPPER_AVAILABLE_LIST)}.")
    
    if X_train is None:
        X_train = []
    if X_test is None:
        X_test = []
    if y_train is None:
        y_train = [] 
    if y_test is None:
        y_test = []
        
    self_defined_split = False
        
    if len(X_train) > 0 and len(X_test) > 0 and len(y_train) > 0 and len(y_test) > 0:
        
        if len(X_train) != len(y_train) or len(X_test) != len(y_test):
            raise ValueError(f"Train resp. tests subsets y and X must have the same length: {len(y_train)}, {len(X_train)}, {len(y_test)}, {len(X_test)}.")
        
        else:
            
            self_defined_split = True
            
            if verbose:
                print(f"Setting up training and testing data for {config.MODEL_WRAPPER_AVAILABLE[model_type]} with user-defined split", end = " ... ")
        
    else:

        if verbose:
            print(f"Setting up training and testing data for {config.MODEL_WRAPPER_AVAILABLE[model_type]} with automatic split", end = " ... ")
            
        X_train, X_test, y_train, y_test = train_test_split(
            X, 
            y, 
            test_size = test_size,
            train_size = train_size,
            shuffle = shuffle,
            stratify = stratify,
            random_state = random_state
        )

    if verbose:
        
        print("OK")
        
        if self_defined_split:
            print(f"NOTE: Train and test subsets are built by user-defined splitting with {len(X_train)} training and {len(X_test)} test observations.")
        else:
            print(f"NOTE: Random train and test subsets were built with test_size = {test_size} and train_size = {train_size}.")
            
        print(f"Training {config.MODEL_WRAPPER_AVAILABLE[model_type]} model", end = " ... ")
    
    model = None
    y_pred = None
    metrics = None
    model_estimation_error = False
    model_estimation_error_text = ""

    try:

        if model_type == "ols":
            model = LinearRegression()

        elif model_type == "olsbg":
            model = BaggingRegressor(
                estimator = LinearRegression(),
                n_estimators = model_n_estimators,         
                random_state = random_state
            )
                
        elif model_type == "dtbg":
            model = BaggingRegressor(
                estimator = DecisionTreeRegressor(),
                n_estimators = model_n_estimators,         
                random_state = random_state
            )
            
        elif model_type == "rf":
            model = RandomForestRegressor(
                n_estimators = model_n_estimators, 
                max_features = model_max_features,
                min_samples_split = model_min_samples_split,
                max_depth = rf_max_depth,
                random_state = random_state
            )
            
        elif model_type == "gb":
            model = GradientBoostingRegressor(
                learning_rate = gb_learning_rate,
                n_estimators = gb_iterations, 
                max_features = model_max_features,
                min_samples_split = model_min_samples_split,
                max_depth = gb_max_depth,
                random_state = random_state
            )
            
        elif model_type == "knn":
            model = KNeighborsRegressor(n_neighbors=knn_n_neighbors)
            
        elif model_type == "svr":
            model = SVR(kernel=svr_kernel)
            
        elif model_type == "xgb":

            if XGBRegressor is not None:
                model = XGBRegressor(
                    learning_rate = xgb_learning_rate,
                    n_estimators = gb_iterations,
                    random_state = random_state
                )
            else:
                model = {}
                model_estimation_error = True
                model_estimation_error_text = "XGBRegressor is not available. Please install xgboost to use this model type."
            
        elif model_type == "lgbm":

            if LGBMRegressor is not None:
                model = LGBMRegressor(
                    learning_rate = lgbm_learning_rate,
                    n_estimators = gb_iterations,
                    random_state = random_state
                )
            else:
                model = {}
                model_estimation_error = True
                model_estimation_error_text = "LGBMRegressor is not available. Please install lightgbm to use this model type."
            
        elif model_type == "mlp":
            model = Pipeline(
                [
                    (
                    "scaler", 
                    StandardScaler()
                    ),
                    (
                    "mlp", 
                    MLPRegressor(
                        hidden_layer_sizes=mlp_hidden_layer_sizes,
                        activation=mlp_activation,
                        solver=mlp_solver,
                        max_iter=mlp_max_iter,
                        alpha=mlp_alpha,
                        learning_rate=mlp_learning_rate,
                        learning_rate_init=mlp_learning_rate_init,
                        random_state=random_state
                        )
                    )
                ]
            )
        
        if model != {}:
            model.fit(X_train, y_train)
        
    except Exception as e:
                
        model_estimation_error = True
        model_estimation_error_text = str(e)
    
    if verbose:
        print("OK")
        
    if model_estimation_error:
        
        print(f"WARNING: The desired {config.MODEL_WRAPPER_AVAILABLE[model_type]} model was not estimated. No fits and fit metrics available. The following error occurred: '{model_estimation_error_text}'.")
    
    else:
    
        if verbose:
            print(f"Predicting with the trained {config.MODEL_WRAPPER_AVAILABLE[model_type]} model", end = " ... ")
            
        y_pred = model.predict(X_test)
        
        if verbose:
            print("OK")
        
        metrics = fit_metrics(
            observed = y_test,
            expected = y_pred,
            remove_nan = True,
            verbose = verbose
            )
        
    params = {
        "model_type": model_type,
        "model_type_description": config.MODEL_WRAPPER_AVAILABLE[model_type],
        "self_defined_split": self_defined_split,
        "test_size": test_size,
        "train_size": train_size,
        "random_state": random_state,
        "model_n_estimators": model_n_estimators,
        "model_max_features": model_max_features,
        "model_min_samples_split": model_min_samples_split,
        "rf_max_depth": rf_max_depth,
        "gb_iterations": gb_iterations,
        "gb_max_depth": gb_max_depth,
        "gb_learning_rate": gb_learning_rate,
        "knn_n_neighbors": knn_n_neighbors,
        "svr_kernel": svr_kernel,
        "xgb_learning_rate": xgb_learning_rate,
        "lgbm_learning_rate": lgbm_learning_rate,
        "mlp_hidden_layer_sizes": mlp_hidden_layer_sizes,
        "mlp_activation": mlp_activation,
        "mlp_solver": mlp_solver,
        "mlp_max_iter": mlp_max_iter,
        "mlp_alpha": mlp_alpha,
        "mlp_learning_rate": mlp_learning_rate,
        "mlp_learning_rate_init": mlp_learning_rate_init
        }
    
    return [
        y_pred,
        model,
        metrics,
        params,
        (
            X_train, 
            X_test, 
            y_train, 
            y_test
        ),
        model_estimation_error,
        model_estimation_error_text
        ]

def fit_metrics(
    observed, 
    expected,
    indep_vars_no: int = None,
    outcome_col: str = None,
    remove_nan: bool = True,
    verbose: bool = False
    ):

    """
    Calculate common fit metrics comparing observed and expected values.

    Parameters
    ----------
    observed : array-like
        Observed outcome values.
    expected : array-like
        Expected/predicted values.
    indep_vars_no : int, optional
        Number of independent variables (for adjusted R^2).
    outcome_col : str, optional
        Name of the outcome column used for labeling.
    remove_nan : bool, optional
        If True, drop pairs with NaNs before computing metrics.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    list
        [model_residuals (DataFrame), model_fit_metrics (dict)]

    Raises
    ------
    ValueError
        If observed and expected differ in length, or contain NaNs when remove_nan is False, or no observations are left after removing NaNs.
    TypeError
        If observed and/or expected are not numeric.

    Examples
    --------
    >>> fit_metrics([1,2], [1.1,1.9])
    """

    observed_no = len(observed)
    expected_no = len(expected)

    if observed_no != expected_no:
        raise ValueError("Error while calculating fit metrics: Observed and expected differ in length")
  
    type_errors = []
    try:
        observed = pd.to_numeric(observed)
    except:
        type_errors.append("Observed column is not numeric.")
    try:
        expected = pd.to_numeric(expected)
    except:
        type_errors.append("Expected column is not numeric.")
    if len(type_errors) > 0:
        raise TypeError(f"Error(s) while calculating fit metrics: {', '.join(type_errors)}")

    observed = pd.Series(observed).to_numpy(dtype=np.float64, na_value=np.nan)
    expected = pd.Series(expected).to_numpy(dtype=np.float64, na_value=np.nan)
    
    if outcome_col is not None and isinstance(outcome_col, str):
        outcome_observed_col = f"{outcome_col}{config.DELIMITER}{config.OBSERVED_SUFFIX}"
        outcome_expected_col = f"{outcome_col}{config.DELIMITER}{config.EXPECTED_SUFFIX}"
    else:
        outcome_observed_col = f"outcome{config.DELIMITER}{config.OBSERVED_SUFFIX}"
        outcome_expected_col = f"outcome{config.DELIMITER}{config.EXPECTED_SUFFIX}"

    obs_exp = pd.DataFrame(
        {
            outcome_observed_col: observed, 
            outcome_expected_col: expected
            }
        )
    observations_input = len(obs_exp)
    
    if remove_nan:
        
        observed = np.array(observed)
        expected = np.array(expected)
        
        obs_exp_clean = obs_exp.dropna(
            subset=[
                outcome_observed_col, 
                outcome_expected_col
                ]
            )
        
        observed = obs_exp_clean[outcome_observed_col].to_numpy()
        expected = obs_exp_clean[outcome_expected_col].to_numpy()

        observed_no = len(observed)
        expected_no = len(expected)
    
    else:
        
        value_errors = []        
        if np.isnan(observed).any():
            value_errors.append("Observed data contains NaNs.")
        if np.isnan(expected).any():
            value_errors.append("Expected data contains NaNs.")
        if len(value_errors) > 0:
            raise ValueError(f"Error(s) while calculating fit metrics: {' '.join(value_errors)} Parameter 'remove_nan' is False.")
   
    observations = len(observed)

    if observations == 0:
        raise ValueError("No observations left for calculating model fit metrics.")

    if verbose:
        print("Calculating model fit metrics", end = " ... ")
    
    residuals = np.array(observed)-np.array(expected)
    residuals_sq = residuals**2
    residuals_abs = abs(residuals)
 
    if any(observed == 0):
        
        print ("WARNING: Vector 'observed' contains values equal to zero. No APE/MAPE calculated.")
        
        APE = np.full_like(observed, np.nan)
        MAPE = np.nan
        
    else:
        
        APE = abs(observed-expected)/observed
        MAPE = float(np.mean(APE))
        
    sAPE = abs(observed-expected)/((abs(observed)+abs(expected))/2)
    
    model_residuals = pd.DataFrame(
        {
            outcome_observed_col: observed,
            outcome_expected_col: expected,
            "residuals": residuals,
            "residuals_sq": residuals_sq,
            "residuals_abs": residuals_abs,
            "APE": APE,
            "APE_SYM": sAPE
            }
        )

    SSR = float(np.sum(residuals_sq))
    SAR = float(np.sum(residuals_abs))    
    observed_mean = float(np.sum(observed)/observed_no)
    SQT = float(np.sum((observed-observed_mean)**2))
    
    RSQ = np.nan
    if SQT > 0: 
        RSQ = float(1-(SSR/SQT))    
    
    MSE = float(SSR/observed_no)
    RMSE = float(np.sqrt(MSE))
    MAE = float(SAR/observed_no)    
    sMAPE = float(np.mean(sAPE))
    
    RSQ_ADJ = np.nan
    if indep_vars_no is not None:        
        try:
            indep_vars_no = int(indep_vars_no)
            RSQ_ADJ = (1-(1-RSQ)*((observations-1)/(observations-indep_vars_no-1)))
        except Exception as e:
            print(f"WARNING: Adj. R-squared can not be computed: {str(e)}")                

    model_fit_metrics = {
        list(config.MODEL_FIT_METRICS.keys())[0]: SSR,
        list(config.MODEL_FIT_METRICS.keys())[1]: SAR,
        list(config.MODEL_FIT_METRICS.keys())[2]: SQT,
        list(config.MODEL_FIT_METRICS.keys())[3]: RSQ,
        list(config.MODEL_FIT_METRICS.keys())[4]: RSQ_ADJ,
        list(config.MODEL_FIT_METRICS.keys())[5]: MSE,
        list(config.MODEL_FIT_METRICS.keys())[6]: RMSE,
        list(config.MODEL_FIT_METRICS.keys())[7]: MAE,
        list(config.MODEL_FIT_METRICS.keys())[8]: MAPE,
        list(config.MODEL_FIT_METRICS.keys())[9]: sMAPE,        
    }    
    
    if verbose:
        print("OK")
    
    if verbose:
        
        if RSQ_ADJ == np.nan:
            print("NOTE: As no number of independent vars was stated, no Adj. R-Squared is calculated.")

    if observations < observations_input:
        observations_input_nan = observations_input-observations
        print(f"WARNING: {observations_input_nan} pairs of observed and expected were removed due to NaN values.")
            
    modelfit_results = [
        model_residuals,
        model_fit_metrics
    ]

    return modelfit_results

def clean_column_name(value):

    """
    Clean a string to a safe column-style name (uppercase, alphanumeric, underscores).

    Parameters
    ----------
    value : any
        Value to convert to a cleaned column name. It will be converted to string.

    Returns
    -------
    str
        Cleaned column name in upper case containing only letters, digits and underscores.

    Examples
    --------
    >>> clean_column_name('Col name (1)')
    'COL_NAME_1'
    """

    value = str(value).upper()
    value = re.sub(r'[^A-Z0-9_]', '_', value) 
    value = re.sub(r'_+', '_', value)        
    
    return value.strip('_')

def clean_treatment_name(treatment_name):

    """
    Sanitize a treatment name by replacing non-word characters with underscores.

    Parameters
    ----------
    treatment_name : str
        Treatment name to clean.

    Returns
    -------
    str
        Cleaned treatment name where non-alphanumeric characters are replaced by "_".

    Raises
    ------
    TypeError
        If ``treatment_name`` is not a string.

    Examples
    --------
    >>> clean_treatment_name('treat:area-1')
    'treat_area_1'
    """

    if not isinstance(treatment_name, str):
        raise TypeError("Parameter 'treatment_name' must be a string")

    treatment_name = re.sub(r'\W+', "_", treatment_name)

    return treatment_name

def replace_prefix(s, prefix, replace):

    """
    Replace the first occurrence of a prefix in a string.

    Parameters
    ----------
    s : str
        Input string.
    prefix : str
        Prefix to look for.
    replace : str
        Replacement string for the prefix.

    Returns
    -------
    str
        String with the prefix replaced if it was present, otherwise the original string.

    Raises
    ------
    TypeError
        If ``s``, ``prefix`` or ``replace`` are not strings.

    Examples
    --------
    >>> replace_prefix('pre_value', 'pre_', '')
    'value'
    """

    if not all(isinstance(x, str) for x in (s, prefix, replace)):
        raise TypeError("Parameters 's', 'prefix' and 'replace' must be strings")

    if s.startswith(prefix):
        return s.replace(prefix, replace, 1)

    return s

def bool_to_YN(val):

    """
    Convert a boolean to 'YES'/'NO'; pass through non-boolean values.

    Parameters
    ----------
    val : any
        Value to convert. If a boolean, it will be converted to the strings 'YES'/'NO'.

    Returns
    -------
    str or any
        'YES' or 'NO' for boolean inputs, otherwise the original value.

    Examples
    --------
    >>> bool_to_YN(True)
    'YES'
    >>> bool_to_YN('maybe')
    'maybe'
    """

    if isinstance(val, bool):
        return "YES" if val else "NO"    
    else:        
        return val
    
def check_date_format(
    dates: list = None, 
    date_format: str = "%Y-%m-%d"
    ):

    """
    Validate whether date strings match a given format.

    Parameters
    ----------
    dates : list, optional
        Iterable of date strings to validate. If ``None``, treated as empty list.
    date_format : str, optional
        Format string compatible with ``datetime.strptime`` (default: "%Y-%m-%d").

    Returns
    -------
    list
        [invalid_dates_included (bool), invalid_dates (list of str)] where ``invalid_dates_included``
        is True when one or more dates failed parsing and ``invalid_dates`` contains their
        string representations.

    Examples
    --------
    >>> check_date_format(['2020-01-01', '2020-02-30'])
    [True, ['2020-02-30']]
    """

    if dates is None:
        dates = []

    invalid_dates_included = False
    invalid_dates = []

    for date in dates:
        try:
            datetime.strptime(date, date_format)
        except (ValueError, TypeError):
            invalid_dates.append(date)

    if len(invalid_dates) > 0:
        invalid_dates_included = True
        invalid_dates = [str(d) for d in invalid_dates]

    return [
        invalid_dates_included,
        invalid_dates
    ]