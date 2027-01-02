# Changelog
All notable changes to the `diffindiff` project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [Unreleased]


## [v2.5.13] - 2027-01-02

### Changed
- Included deprecation warning for `diddata.create_counterfactual()`
- Extending the automated test script to include verification of statistical results

### Fixed
- Fixed several serious potential runtime errors in the triple-difference estimation using `didanalysis.ddd_analysis()`
- Fixed a potential runtime error in `didanalysis_helper.ml_fit()`


## [v2.5.12] - 2026-12-30

### Changed
- Added test script for comparing `diffindiff` with other `Python` packages

### Documentation
- References to the [methodological handbook](https://geowieland.github.io/diffindiff_official/) integrated
- Added `CHANGELOG`
- Updates and corrections in docstring documentations


## [v2.5.11] - 2026-12-05

### Changed
- `didanalysis.DiffModel.treatment_effects()` and `didanalysis.DiffModel.plot_treatment_effects()`: Option for retransforming treatment coefficients when `log_outcome` = `True`
- Extended automatic tests

### Fixed
- In `didanalysis.did_analysis()` and `didanalysis.ddd_analysis()`, columns which are expected to be numeric (`int` or `float`) are now strictly tested and converted to the corresponding data type
- `didanalysis.DiffModel.plot_treatment_effects()` with `pre_post_barplot` = `True` now plots results with after-treatment period correctly
- Adjustment of `didanalysis` and `didanalysis_helper` functions to ensure compatibility with future versions of `pandas` (due to the deprecation of the `inplace` keyword, e.g., in `rename`)
- Correct handling in the case of missing synthetic control unit in `diddata.DiffData.get_synthetic_control_weightings()` and `diddata.DiffData.get_synthetic_control_fitmetrics()` (Warning and returning `None`)

### Documentation
- Added `examples` folder with commented `Python` scripts for both PyPi and GitHub distributions


## [v2.5.10] - 2026-11-14

### Changed
- Included deprecation warning for `didtools.model_wrapper()`

### Fixed
- Fixed some problems in `didtools.fit_metrics()` which relate to edge cases (e.g., no valid observations)

### Documentation
- Updates and corrections of docstring documentations


## [v2.5.9] - 2026-10-30

### Fixed
- Adjusting column naming to be compatible with newer pandas versions in `didanalysis.DiffModel.plot()`
- Check in `didtools.fit_metrics()` whether total sum of squares is positive before calculating $$R^2$$
- Incorrect access to counterfactual results in the event of model fit errors or model unavailability has been fixed in `diddata.create_counterfactual()`


## [v2.5.8] - 2026-10-17

### Changed
- `verbose` option in any function which prints NOTEs, with all NOTEs being disabled when `verbose` = `False`

### Fixed
- `didtools.is_balanced()` now conducts a truly comprehensive check whether the input panel data is balanced
- Fixed bug in `didtools.is_numeric()` with respect to unintentional modification of the dataset
- `diddata.create_counterfactual()` now catches error if no model was trained by `didtools.model_wrapper()`
- `didanalysis.DiffModel.plot_treatment_effects()` now treats expections correctly


## [v2.5.7] - 2026-10-10

### Fixed
- Catching `RecursionError` when model formulas include too many variables
- Checking input data frames for duplicated columns
- Avoiding treatment group deviation in summary when treatment/control groups are identical


## [v2.5.6] - 2026-10-03

### Fixed
- `didtools.is_parallel()`: Checking whether there is a pre-treatment period and skipping test if not (additional NOTE) 
- Optional installation of `XGBoost` and `LightGBM` (more stable if problems with the installation of these packages occur)


## [v2.5.5] - 2026-09-11

### Fixed
- `didanalysis.did_analysis()`: Correct usage of param `log_outcome` in any case and check whether value of `log_outcome_add` is appropriate
- `didanalysis.DiffModel.plot()` and `didanalysis.DiffModel.plot_counterfactual()`: Correct detection of the date format via object metadata


## [v2.5.4] - 2026-08-04

### Fixed
- Correction of the nonsensical skipping of the treatment group dummy in the case of two observation units in `didanalysis.did_analysis()`
- Automatical drop of duplicates in results dictionaries in `didanalysis_helper.extract_model_results()`
- Inefficient successive data insert in `diddata.DiffData.add_synthetic()` replaced by efficient concatenating
- Cleaned dependencies

### Documentation
- Test script extended by another example


## [v2.5.3] - 2026-07-25

### Changed
- Added optional saving of plots in `DiffModel` plot methods

### Fixed
- Fixed typos in messages


## [v2.5.2] - 2026-07-16

### Added
- New functions `DiffData.get_synthetic_control_weightings()` and `DiffData.get_synthetic_control_fitmetrics()` for accessing control unit weightings and fit metrics of the synthetic control unit

### Fixed
- `DiffModel.placebo()` now checks control group size and returns warning when no. of control units is equal to 1, not allowing any placebo test

### Documentation
- Some updates of documentation and README


## [v2.5.1] - 2026-07-10

### Fixed
- In `DiffData.create_treatment()` and `DiffData.create_data()`, pre-post designs with after-treatment period (follow-up) now work correctly
- `DiffModel.plot()` now supports pre-post designs with after-treatment period
- Some small stabilizations


## [v2.5.0] - 2026-07-03

### Added
- Creating synthetic control units with `DiffData.add_synthetic()` and conducting a Synthetic DiD analysis

### Changed
- `didanalysis_helper.treatment_diagnostics()` now additionally checks unique number of analysis units and time points
- `didanalysis_helper.data_diagnostics()` now additionally checks whether covariates are constant; `didanalysis.did_analysis()` and .`ddd_analysis()` automatically skip such variables from the model analysis
- Update of dependencies to be compatible with `Python` 3.13 (still works with `Python` 3.11) while avoiding incompatibility conflict of `statsmodels` and `scipy`
- Internal changes in some functions to be compatible with `Python` 3.13 (still works with `Python` 3.11)

### Fixed
- `DiffData.add_own_counterfactual()` now works correctly in any case (also when no. of treatments > 1)
- Correct internal processing of treatment data in `DiffTreatment` and `DiffData` objects when treatments were added
- Fixed missing treatment group definition in `DiffData.add_treatment()`


## [v2.4.2] - 2026-06-28

### Fixed
- `DiffData.add_own_counterfactual()` now works correctly in any case


## [v2.4.1] - 2026-05-22

### Documentation
- Extension of documentation


## [v2.4.0] - 2026-05-01

### Added
- Within transformation: Option of demeaning numeric variables instead of two-way fixed effects in `did_analysis.didanalysis()` and `diddata.DiffData.analysis()` to save processing time and memory capacity
- `didtools.model_wrapper()` extended by multi-layer perceptron algorithm

### Fixed
- Fixed pandas error in `didtools.is_notreatment()` (relevant only in newer pandas versions)
- Exception handling in `didtools.model_wrapper()` improved: errors during model training are now being caught
- `didtools.is_numeric()` performs a safer check of the specified columns whether they are numeric
- Extended variable checks in `didtools.fit_metrics()`
- Fixed name bug in `diddata.create_counterfactual()`
- In `didanalysis.DiffModel.summary()`, numbers are now always represented in decimal notation
- Corrected check in `didanalysis.DiffModel.treatment_statistics()` whether treatment is included
- Cleanup and adjustment of requirements with respect to compatibility

### Changed
- More specific outputs in NOTE texts


## [v2.3.9] - 2026-04-23

### Added
- Option of demeaning numeric variables instead of two-way fixed effects in `did_analysis.didanalysis()` and `diddata.DiffData.analysis()` to save processing time
- `didtools.model_wrapper()` now includes a multi-layer perceptron algorithm
- `didtools.model_wrapper()` now returns train and test data in the results list as well

### Fixed
- Fixed pandas error in `didtools.is_notreatment()` (relevant only in newer pandas versions)
- Exception handling in `didtools.model_wrapper()` improved: errors during model training are now being caught
- `didtools.is_numeric()` performs a safer check of the specified columns whether they are numeric


## [v2.3.8] - 2026-04-21

### Fixed
- `DiffModel.plot()` always shows the correct values if `retransform_log_outcome` is used


## [v2.3.7] - 2026-03-24

### Added
- `DiffModel.counterfactual()` and `DiffModel.plot_counterfactual()`: Re-transform log-transformed outcomes via parameter `retransform_log_outcome`
- Difference between predicted and counterfactual-predicted in the result dataframe of `DiffModel.counterfactual()`
- Extended parameters in `didtools.model_wrapper()` to be passed to `sklearn.model_selection.train_test_split()`

### Fixed
- `diddata.create_counterfactual()`: Fixed calculation error and added additional input parameter checks
- `didtools.is_prepost()` now also checks the number of observational units
- `didtools.is_notreatment()` now checks whether data are singular with respect to 0 and 1
- `didtools.fit_metrics()` tries to convert observed and expected values if they are not numeric before raising `TypeError`

### Documentation
- Extension of documentation


## [v2.3.6] - 2026-03-21

### Fixed
- Bug in `DiffModel.placebo()` with respect to missing treatment period and time columns fixed
- Collecting treatment column errors in `DiffModel.placebo()`
- Corrections in error messages


## [v2.3.5] - 2026-03-16

### Fixed
- Test whether input data are panel data via `didtools.is_panel()`, included in `didanalysis_helper.data_diagnostics()`
- Fixed false test results when continuous treatments are accepted in `didtools.is_simultaneous()`
- Fixed false test results when continuous treatments are accepted in `didtools.is_prepost()`
- Argument `pre_post` is passed to `is_simultaneous()` in `didanalysis_helper.treatment_diagnostics()`


## [v2.3.4] - 2026-03-14

### Fixed
- Fixed bug in `DiffData` instance creation in `diddata.merge_data()`


## [v2.3.3] - 2026-03-12

### Added
- Create treatment interactions via `didanalysis.did_analysis()` or `diddata.DiffData.analysis()`


## [v2.3.2] - 2026-03-06

### Added
- Re-transform log-transformed outcomes in `DiffModel.plot()` via parameter `retransform_log_outcome`


## [v2.3.1] - 2026-03-03

### Changed
- Added parameter `log_outcome_add` in `DiffData.analysis()`
- `DiffModel` methods `treatment_statistics()` and `plot_timeline()` now accept continuous treatments (value of treatment variable > 0)
- `didtools.is_parallel()` now accepts continuous treatments (value of treatment variable > 0)

### Fixed
- `didtools.is_missing()`: No "Removing NA" note anymore when no missing values occur
- `didanalysis.did_analysis()`: No "xx fixed effects included" notes anymore when `FE_unit` and/or `FE_time` are already set to `True` by the user
- Corrected examples in docstrings
- Corrected typos in README


## [v2.3.0] - 2026-03-02

### Added
- Timestamps for all methods creating or changing `DiffGroups`, `DiffTreatment`, `DiffData`, and `DiffModel` objects
- Hyperparameters and other configuration information in `didtools.model_wrapper()` are now saved

### Changed
- All summary methods return `self`

### Fixed
- Correct check of input lists in `didanalysis_helper` functions `create_spillover()` and `extract_model_results()`
- Correct check of input lists in `DiffData` methods `add_covariates()` and `analysis()`
- Correct check of input lists in `didanalysis` functions `did_analysis()` and `ddd_analysis()`

### Documentation
- Full documentation of all classes, methods, and functions (docstrings in NumPy style)
- Extended information in README


## [v2.2.7] - 2026-02-26

### Added
- `diddata.DiffData.define_treatment()` for constructing a new treatment from a column in the dataframe

### Fixed
- `didtools.treatment_times()` and `didtools.is_multiple_treatment_period()` now also identify continuous treatments correctly
- Fixed problematic type conversion in `didtools.fit_metrics()`


## [v2.2.6] - 2026-02-20

### Changed
- `diddata.DiffGroups.add_segmentation()` now returns a message rather than raising an exception when the `DiffGroups` object already includes a benefit group

### Fixed
- Check for correct dates in `diddata.create_treatment()`
- Check for valid columns in `diddata.merge_data()`
- Removed unnecessary old dependencies and imports


## [v2.2.5] - 2026-02-16

### Fixed
- Incorrect import

### Documentation
- Update of README


## [v2.2.4] - 2025-12-07

### Fixed
- Spillover treatment really really works now (only relevant in rare cases)
- Fixed merging in `diddata.DiffData.add_covariates()` (only relevant in rare cases)
- Dropping missing values consequently (only relevant in rare cases)


## [v2.2.3] - 2025-12-06

### Fixed
- Spillover treatment really works now


## [v2.2.2] - 2025-12-06

### Changed
- `Verbose` per default to `False`

### Fixed
- Spillover treatment works now


## [v2.2.1] - 2025-12-06

### Fixed
- Always converting unit and time col to str and calculating unit-time-index col


## [v2.2.0] - 2025-12-05

### Added
- Ordinary Least Squares (OLS) and Maximum Likelihood (ML) estimation
- Optional clustered standard errors in `didanalysis.did_analysis()`
- New data diagnostics function `didtools.is_prepost()`
- New data diagnostics function `didtools.is_multiple_treatment_period()`

### Changed
- More efficient and modularized code in general
- Triple-difference analysis in own function
- Extended model fit metrices

### Fixed
- Correct import from `patsy`
- Automatic switch to pre-post data processing if detected
- Completion of package dependencies
- No (redundant) calculation of ITE/GTE for control group anymore


## [v2.1.1] - 2025-11-24

### Changed
- Default `verbose` = `False`
- Notes and warnings related to treatment diagnostics independent of `verbose` parameter

### Fixed
- Checking input parameters in `didanalysis.DiffModel.plot()`


## [v2.1.0] - 2025-11-20

### Added
- Including treatment spillover effects in models
- Optional plotting of confidence or prediction intervals in `didanalysis.DiffModel.plot()`
- More plotting options in `didanalysis.DiffModel.plot_treatment_effects()`
- Optional progress messages for all functions with parameter `verbose`

### Changed
- Increased modularization
- Increased harmonization with respect to outputs, internal naming etc.


## [v2.0.7] - 2025-09-02

### Fixed
- Specific definition of dependencies to ensure compatibility between `statsmodels` and `scipy`