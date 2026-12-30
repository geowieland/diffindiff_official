# Parallel trends assumption

In addition to the general assumptions of a linear regression model, a Difference-in-Differences (DiD) analysis requires one further key assumption to allow the coefficient $$\delta_1$$ to be interpreted as a treatment effect: the *parallel trends assumption*[<a href="#ref-1">1</a>][<a href="#ref-2">2</a>]. 

## Definition

The parallel trends assumption means that a DiD estimator is only interpretable as a [causal effect](causal-inference.md) if the treatment and control groups *would have* followed the same trend over time in the absence of the treatment. If the time trends between treatment and control units are not parallel, changes in the outcome variable may be attributed to an intervention, although it is caused by other factors which change over time[<a href="#ref-1">1</a>][<a href="#ref-2">2</a>]. This explicitly does not mean that the two groups must have the same baseline outcome (this is controlled for via the DiD model); rather, it concerns whether their changes over time would have been equal in the absence of treatment.

## Testing for significant non-parallel trends

Obviously, it is impossible to test whether treatment and control group units *would have* developed in the same way without the intervention, because we *cannot* observe the treatment group *without* the intervention. Instead, it is possible to test whether the treatment and control group units followed parallel trends during the pre-treatment period. This is commonly referred to as testing the *parallel pre-trends assumption*[<a href="#ref-2">2</a>]. 

The pre-treatment time trends of the treatment and control group may be tested using the following auxiliary OLS regression model:

$$Y_{jt} = \beta_0 + \beta_1 TG_j + \delta_0 t + \delta_1 (TG_j * t) + \epsilon_{jt}$$

where $$Y_{jt}$$ is the outcome of interest in observational unit $$j$$ at time point $$t$$ (with the maximum of $$t$$ being one time unit before the intervention starts), $$TG_j$$ is a dummy variable which indicates whether unit $$j$$ is in the treatment group (1) or not (0), $$t$$ is a time counter, and $$\epsilon_{jt}$$ is the stochastic error term.

If the regression coefficient of the interaction term, $$\delta_1$$, is significantly different from zero, this indicates a significant difference in the trend between the treatment group and the control group with regard to the development of $$Y_{jt}$$ over time. Thus, the parallel (pre-)trends assumption would be violated. Please note that a statistically insignificant interaction coefficient does not necessarily confirm the parallel trends assumption, as the test may lack sufficient statistical power to detect differences in pre-treatment trends. Furthermore, there might be a nonlinear association between time and outcome, which is not addressed in the test shown above.

## Compensating for non-parallel trends

### Control variables

In the econometric literature, it is frequently noted that a major advantage of difference-in-differences (DiD) analysis is the ability to [include covariates as control variables in the model](diffindiff-fixed-effects.md#control-variables). By including appropriate time-varying control variables, it may be possible to account for differences in outcome trends that are attributable to observed covariates. Under a conditional parallel trends assumption, such covariates may help to identify the treatment effect even when unconditional parallel trends do not hold[<a href="#ref-3">3</a>].

### Unit-specific time trends

If the parallel-trends assumption is (or may be) violated, some studies use a different way to compensate for this by including unit-specific time trends into the model[<a href="#ref-4">4</a>][<a href="#ref-5">5</a>]:

$$Y_{jt} = \alpha_j + \sum_{k=1}^{J} \gamma_k (DU_{kj} * t) + \delta_1 TR_{jt} + \epsilon_{jt}$$

where $$Y_{jt}$$ is the outcome of interest in observational unit $$j$$ at time point $$t$$, $$\alpha_j$$ are the fixed effects for unit $$j$$, $$DU_{kj}$$ are dummy variables indicating whether unit $$k$$ equals unit $$j$$, $$t$$ is a time counter, $$TR_{jt}$$ is a dummy variable which indicates whether unit $$j$$ is in the treatment group *and* time point $$t$$ is within the treatment time, $$\delta_1$$ is the estimated treatment effect coefficient, conditional on the unit-specific linear time trends, and $$\epsilon_{jt}$$ is the stochastic error term. 


## References

<a id="ref-1"></a>
[1] Baker AC, Larcker DF, Wang CCY (2022) 
How much should we trust staggered difference-in-differences estimates? 
*Journal of Financial Economics* 144(2): 370-395. [10.1016/j.jfineco.2022.01.004](https://doi.org/10.1016/j.jfineco.2022.01.004)

<a id="ref-2"></a>
[2] Li KT, Luo L, Pattabhiramaiah A (2024) 
Causal Inference with Quasi-Experimental Data.
*IMPACT at JMR (Journal of Marketing Research)*. [https://www.ama.org/wp-content/uploads/2024/11/Li-Luo-and-Pattabhiramaiah.pdf](https://www.ama.org/wp-content/uploads/2024/11/Li-Luo-and-Pattabhiramaiah.pdf)

<a id="ref-3"></a>
[3] Goodman-Bacon A (2021) 
Difference-in-differences with variation in treatment timing. 
*Journal of Econometrics* 225(2): 254-277. [10.1016/j.jeconom.2021.03.014](https://doi.org/10.1016/j.jeconom.2021.03.014)

<a id="ref-4"></a>
[4] Kosfeld R, Mitze T, Rode J, Wälde K (2021)
The Covid-19 containment effects of public health measures: A spatial difference-in-differences approach. 
*Journal of Regional Science* 61(4), 799-825. [10.1111/jors.12536](https://doi.org/10.1111/jors.12536)

<a id="ref-5"></a>
[5] Deb P, Furceri D, Ostry J, Tawk N (2020)
The effects of containment measures on the COVID‐19 pandemic. 
*Covid Economics: Vetted and Real‐Time papers* 19, 53–86.