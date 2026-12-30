# Two-Way Fixed Effects Difference-in-Differences model

The [basic DiD model](diffindiff-basic.md) is designed for the analysis of [pre-post data](data-structures.md#pre-post-data) with an intervention occurring at the same time for all observational units of the treatment group ([simultaneous treatment](natural-experiments.md#types-of-interventions)). If multi-period panel data is available (say, 50 days before treatment and 40 days of treatment, and, maybe 30 days after a temporal intervention), or in cases of multiple treatments or a [staggered intervention](natural-experiments.md#types-of-interventions), the DiD equation should be extended by fixed effects for the observational units and time points. These fixed effects (FE) control for unobserved, time-invariant differences between the observational units (individual fixed effects) as well as common temporal influences (time fixed effects) that could otherwise bias the estimation of the intervention effect[<a href="#ref-1">1</a>][<a href="#ref-2">2</a>].

## Econometric estimation

### Regression model

Given [multi-period panel data](data-structures.md#multi-period-panel-data), the average treatment effect $$\delta_1$$ may be estimated using a linear regression model with fixed effects for both observational units and time points (*Two-way fixed effects model*)[<a href="#ref-1">1</a>][<a href="#ref-2">2</a>]:

$$Y_{jt} = \alpha_j + \lambda_t + \delta_1 TR_{jt} + \epsilon_{jt}$$

where $$Y_{jt}$$ is the outcome of interest in observational unit $$j$$ at time point $$t$$, $$\alpha_j$$ and $$\lambda_t$$ are the fixed effects for unit $$j$$ and time point $$t$$, respectively, $$TR_{jt}$$ is a dummy variable which indicates whether unit $$j$$ is in the treatment group *and* time point $$t$$ is within the treatment time, $$\delta_1$$ is the average treatment effect, and $$\epsilon_{jt}$$ is the stochastic error term.

The fixed effects are the coefficients of dummy variables for the units of analysis and time points. The equation shown above is the shorthand form of:

$$Y_{jt} = \beta_0 + \sum_{k=1}^{J-1} \alpha_k DU_{kj} + \sum_{s=1}^{T-1} \lambda_s DT_{st} + \delta_1 TR_{jt} + \epsilon_{jt}$$

where $$DU_{kj}$$ and $$DT_{st}$$ are dummy variables indicating whether the unit $$k$$ equals unit $$j$$ and whether time point $$s$$ equals time point $$t$$, respectively, $$\beta_0$$ is the intercept, and $$J$$ and $$T$$ are the number of observational units and time points, respectively. However, this equation can also be cleared of fixed-effects dummy variables via the [*within transformation*](#demeaning-fixed-effects-within-transformation).

The dummy variables for the treatment group and the treatment period are thus replaced by fixed effects. $$TR_{jt}$$ is mathematically equal to $$TG_j*TP_t$$ in the [basic DiD model](diffindiff-basic.md). In a [balanced panel](data-structures.md#balanced-panel-data) with exactly two time periods ([pre and post](data-structures.md#pre-post-data)), and without further control variables, the TWFE-DiD coefficient is identical to that of the basic 2×2 DiD model. The fundamental formula does not change, regardless of whether it involves a [simultaneous or a staggered treatment](natural-experiments.md#types-of-interventions).

### Multiple treatments

In some cases, multiple interventions are examined within a single DiD model, which is possible using the two-way fixed effects DiD approach[<a href="#ref-3">3</a>][<a href="#ref-4">4</a>]. If we generalize the formula shown above to $$I$$ ($$i = 1,2,...,I$$) treatments, it can be written as follows[<a href="#ref-3">3</a>]:

$$Y_{jt} = \alpha_j + \lambda_t + \sum_{i=1}^I \delta_i TR_{i,jt} + \epsilon_{jt}$$

where $$TR_{i,jt}$$ is a dummy variable which indicates whether unit $$j$$ is in the treatment group *and* time point $$t$$ is within the treatment time with respect to treatment $$i$$, and $$\delta_i$$ is the $$i$$-th treatment coefficient.

### Including control variables

The TWFE-DiD model may include further covariates as control variables[<a href="#ref-1">1</a>][<a href="#ref-2">2</a>]:

$$Y_{jt} = \alpha_j + \lambda_t + \delta_1 TR_{jt} + \sum_{n=1}^N \gamma_n C_{n,jt} + \epsilon_{jt}$$

where $$C_{n,jt}$$ is the $$n$$-th covariate ($$n = 1, ..., N$$) with respect to unit $$j$$ and time period $$t$$, and $$\gamma_n$$ is the $$n$$-th regression coefficient of covariate $$C_{n,jt}$$. 

Additional covariates must exhibit variation that is not fully explained by the unit and time fixed effects. Time-invariant covariates are absorbed by unit fixed effects, while covariates that vary only over time but are identical across units are absorbed by time fixed effects.

## Demeaning fixed effects (Within transformation)

As an alternative to explicitly adding dummy variables for the fixed effects, the fixed effects can be eliminated by the *within transformation*. For this purpose, unit and/or time means are removed from the variables included in the model[<a href="#ref-5">5</a>]. 

If unit fixed effects are to be eliminated, every variable $$X_{jt}$$ is demeaned within the observational units:

$$\widetilde X_{jt}=X_{jt}-\bar X_j$$

where $$\bar X_j$$ is the mean of $$X$$ across all time points observed for unit $$j$$. The transformed outcome $$\widetilde Y_{jt}$$ and the transformed treatment and covariate variables $$\widetilde X_{jt}$$ have zero mean within each observational unit and no longer contain variation associated with the unit fixed effects $$\alpha_j$$.

Likewise, if time fixed effects are to be eliminated, each variable is demeaned within the time points:

$$\widetilde X_{jt}=X_{jt}-\bar X_t$$

where $$\bar X_t$$ is the mean of $$X$$ across all observational units at time point $$t$$.

If both unit and time fixed effects are specified, an iterative two-way procedure may be used. Starting with the original values, the variables are alternately demeaned by unit and by time until the maximum absolute change in the values falls below a given tolerance. This procedure is conducted in a given number of iterations. The within transformation yields the same estimates as the model using FE dummies, provided that the fixed effects are correctly eliminated. For [balanced panels](data-structures.md#balanced-panel-data), this can be achieved using a direct two-way demeaning transformation. For [unbalanced panels](data-structures.md#unbalanced-panel-data), iterative demeaning procedures are generally required.

## Further notes

In addition to the general assumptions of a linear regression model, DiD analysis requires one further key assumption to allow the coefficient $$\delta_1$$ to be interpreted as a treatment effect: the [parallel trends assumption](parallel-trends.md)[<a href="#ref-2">2</a>][<a href="#ref-6">6</a>].

In [panel data](data-structures.md#types-of-panel-data) models (such as the two-way DiD model), it is advisable to cluster standard errors at the level of the observational units to account for potential serial correlation within these units over time. This helps to avoid underestimating standard errors and overestimating statistical significance[<a href="#ref-7">7</a>].

The primary practical advantage of the [within transformation](#demeaning-fixed-effects-within-transformation) is that it reduces computation time: for instance, if there are 100,000 units of observation and 1,000 time points, this implies that $$(J-1)+(T-1)+1 = 100,000 + 1,000 – 1 = 100,999$$ parameters (excluding the ATE and the coefficients of potential covariates) must be estimated, which is a process that can be very time-consuming in an OLS regression.


## References

<a id="ref-1"></a>
[1] Baker AC, Larcker DF, Wang CCY (2022) 
How much should we trust staggered difference-in-differences estimates? 
*Journal of Financial Economics* 144(2): 370-395. [10.1016/j.jfineco.2022.01.004](https://doi.org/10.1016/j.jfineco.2022.01.004)

<a id="ref-2"></a>
[2] Goodman-Bacon A (2021) 
Difference-in-differences with variation in treatment timing. 
*Journal of Econometrics* 225(2): 254-277. [10.1016/j.jeconom.2021.03.014](https://doi.org/10.1016/j.jeconom.2021.03.014)

<a id="ref-3"></a>
[3] Kosfeld R, Mitze T, Rode J, Wälde K (2021)
The Covid-19 containment effects of public health measures: A spatial difference-in-differences approach. 
*Journal of Regional Science* 61(4), 799-825. [10.1111/jors.12536](https://doi.org/10.1111/jors.12536)

<a id="ref-4"></a>
[4] de Chaisemartin C, D’Haultfœuille X (2023)
Two-way fixed effects and differences-in-differences estimators with several treatments.
*Journal of Econometrics* 236(2), 105480. [10.1016/j.jeconom.2023.105480](https://doi.org/10.1016/j.jeconom.2023.105480)

<a id="ref-5"></a>
[5] Wooldridge JM (2012) 
*Introductory Econometrics. A Modern Approach*. 
5 ed. South-Western.

<a id="ref-6"></a>
[6] Li KT, Luo L, Pattabhiramaiah A (2024) 
Causal Inference with Quasi-Experimental Data.
*IMPACT at JMR (Journal of Marketing Research)*. [https://www.ama.org/wp-content/uploads/2024/11/Li-Luo-and-Pattabhiramaiah.pdf](https://www.ama.org/wp-content/uploads/2024/11/Li-Luo-and-Pattabhiramaiah.pdf)

<a id="ref-7"></a>
[7] Cameron AC, Miller DL (2015)
A Practitioner’s Guide to Cluster-Robust Inference. 
*The Journal of Human Resources* 50(2), 317–372. [http://www.jstor.org/stable/24735989](http://www.jstor.org/stable/24735989)