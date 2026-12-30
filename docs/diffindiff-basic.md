# Basic Difference-in-Differences (DiD) model

The basic Difference-in-Differences (DiD) approach means the *2x2 design* with [pre-post data](data-structures.md#pre-post-data). The following representation is based on the formulation in Greene[<a href="#ref-1">1</a>], chapter 6.2.5, and Wooldridge[<a href="#ref-2">2</a>], chapter 13.2. 

## The difference in differences

We have two groups, the treatment and the control group ($$T$$ and $$C$$), and an outcome $$Y$$, and for this we have panel data for two time points, before and after (or during) the intervention. We call a time effect which is independent of the given intervention and occurs in both the treatment and the control group as $$\delta_0$$. This time effect reflects the difference in both groups between the time before implementing the intervention and after/during the intervention. The impact of the intervention, $$\delta_1$$, is the difference of the differences between treatment and control group before and after/during the intervention:

$$\delta_1 = (Y_{T_{post}}-Y_{T_{pre}}) - (Y_{C_{post}}-Y_{C_{pre}})$$

where $$\delta_1$$ is the *average treatment effect*, $$Y_{T_{pre}}$$ and $$Y_{T_{post}}$$ are the values of $$Y$$ in the treatment group before and after (or during) the intervention, and $$Y_{C_{pre}}$$ and $$Y_{C_{post}}$$ are the values of $$Y$$ in the control group before and after the intervention. 

## Econometric estimation

### Regression model

Given [pre-post panel data](data-structures.md#pre-post-data), the average treatment effect $$\delta_1$$ may be estimated using a linear regression model, which allows for inference statistics, especially testing whether $$\delta_1$$ is significantly different from zero:

$$Y_{jt} = \beta_0 + \beta_1 TG_j + \delta_0 TP_t + \delta_1 (TG_j*TP_t) + \epsilon_{jt}$$

where $$Y_{jt}$$ is the outcome of interest in observational unit $$j$$ at time point $$t$$, $$TG_j$$ is a dummy variable which indicates whether unit $$j$$ is in the treatment group (1) or not (0), and $$TP_t$$ is a dummy variable which indicates whether time point $$t$$ is before (0) or after/during the treatment period (1), $$\beta_0$$, $$\beta_1$$, $$\delta_0$$, and $$\delta_1$$ are the regression coefficients to be estimated, and $$\epsilon_{jt}$$ is the stochastic error term. 

The intercept $$\beta_0$$ reflects the average baseline value of $$Y_{jt}$$ in the control group, the coefficient $$\beta_1$$ reflects the average deviation of the treatment group from it. $$\delta_0$$ reflects the shift in both group between the pre- and post-intervention period. The coefficient $$\delta_1$$ of the interaction between $$TG_j$$ and $$TP_t$$ is the average treatment effect. In a pre-post design with only two time periods (before and after/during the intervention), $$\delta_1$$ represents the shift in the treatment group which is *attributable to the intervention*.

### Including control variables

The model may include further covariates as control variables:

$$Y_{jt} = \beta_0 + \beta_1 TG_j + \delta_0 TP_t + \delta_1 (TG_j*TP_t) + \sum_{n=1}^N \gamma_n C_{n_{jt}} + \epsilon_{jt}$$

where $$C_{n_{jt}}$$ is the $$n$$-th covariate ($$n = 1, ..., N$$) with respect to unit $$j$$ and time period $$t$$, and $$\gamma_n$$ is the $$n$$-th regression coefficient of covariate $$C_{n_{jt}}$$. 

## Further notes

In addition to the general assumptions of a linear regression model, DiD analysis requires one further key assumption to allow the coefficient $$\delta_1$$ to be interpreted as a treatment effect: the [parallel trends assumption](parallel-trends.md)[<a href="#ref-3">3</a>][<a href="#ref-4">4</a>].

A classic example of the basic DiD analysis is the minimum wage study by Card and Krueger[<a href="#ref-5">5</a>], who investigated the effect of an increase in the minimum wage in New Jersey. They took advantage of the fact that the minimum wage was not increased in the neighboring state Pennsylvania and, thus, analyzed employment trends with and without the minimum wage increase. Their units of analysis are fast-food restaurants in both states that were surveyed before and after the minimum wage increase; among other data, the number of employees was recorded. The results showed that the increase in the minimum wage did not lead to a loss of jobs; in fact, more staff were hired in New Jersey.


## References

<a id="ref-1"></a>
[1] Greene WH (2012) 
*Econometric Analysis*.
Pearson Education.

<a id="ref-2"></a>
[2] Wooldridge JM (2012) 
*Introductory Econometrics. A Modern Approach*. 
5 ed. South-Western.

<a id="ref-3"></a>
[3] Goodman-Bacon A (2021) 
Difference-in-differences with variation in treatment timing. 
*Journal of Econometrics* 225(2): 254-277. [10.1016/j.jeconom.2021.03.014](https://doi.org/10.1016/j.jeconom.2021.03.014)

<a id="ref-4"></a>
[4] Li KT, Luo L, Pattabhiramaiah A (2024) 
Causal Inference with Quasi-Experimental Data.
*IMPACT at JMR (Journal of Marketing Research)*. [https://www.ama.org/wp-content/uploads/2024/11/Li-Luo-and-Pattabhiramaiah.pdf](https://www.ama.org/wp-content/uploads/2024/11/Li-Luo-and-Pattabhiramaiah.pdf)

<a id="ref-5"></a>
[5] Card D, Krueger AD (1994) 
Minimum Wages and Employment: A Case Study of the Fast Food Industry in New Jersey and Pennsylvania. 
*The American Economic Review* 84(4): 772-793. [JSTOR](https://www.jstor.org/stable/2677856)