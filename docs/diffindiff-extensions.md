# Extensions of the Difference-in-Differences (DiD) analysis

The [basic DiD model](diffindiff-basic.md) and the [two-way fixed effects DiD model](diffindiff-fixed-effects.md) may be extended to represent potential treatment effects in a more nuanced way. The extensions presented here are not exhaustive.

## After-treatment periods

It is conceivable that, in addition to the effect of a (temporary) intervention, one might also wish to take into account subsequent developments. In this context, it is possible to include three time periods instead of two, namely, a pre-treatment period, a during-treatment period, and an after-treatment period (follow-up)[<a href="#ref-1">1</a>][<a href="#ref-2">2</a>]. Starting from the [basic DiD model](diffindiff-basic.md), the DiD regression equation including a follow-up period may be formulated as follows:

$$Y_{jt} = \beta_0 + \beta_1 TG_j + \delta_0 TP_t + \delta_1 (TG_j*TP_t) + \delta_2 ATP_t + \delta_3 (TG_j*ATP_t) + \epsilon_{jt}$$

where $$Y_{jt}$$ is the outcome of interest in observational unit $$j$$ at time point $$t$$, $$TG_j$$ is a dummy variable which indicates whether unit $$j$$ is in the treatment group (1) or not (0), and $$TP_t$$ is a dummy variable which indicates whether time point $$t$$ is during the treatment period (1) or not (0), $$ATP_t$$ is a dummy variable which indicates whether time point $$t$$ is after the treatment period (1) or before/during the treatment period (0), $$\beta_0$$, $$\beta_1$$, $$\delta_0$$, and $$\delta_1$$ are the regression coefficients to be estimated, and $$\epsilon_{jt}$$ is the stochastic error term. 

The coefficient $$\delta_1$$ of the first interaction term is the average treatment effect with respect to the treatment group during the intervention. $$\delta_1$$ may be interpreted as the *average after-treatment effect* (*AATE*).

## Unit-specific treatment effects

It is possible for treatment effects to be heterogeneous, which means that they vary across individual observational units (including differences in the signs of the coefficients). This can be represented in a [two-way fixed effects DiD model](diffindiff-fixed-effects.md) model that includes unit-specific (or group-specific) treatment effects. These may be included by using interaction terms between unit dummy variables and the treatment variable[<a href="#ref-3">3</a>][<a href="#ref-4">4</a>]:

$$Y_{jt} = \beta_0 + \sum_{k=1}^{J-1} \alpha_k DU_{kj} + \sum_{s=1}^{T-1} \lambda_s DT_{st} + \sum_{k=1}^{J} \delta_k (DU_{kj} * TR_{jt}) + \epsilon_{jt}$$

where $$Y_{jt}$$ is the outcome of interest in observational unit $$j$$ at time point $$t$$, $$DU_{kj}$$ and $$DT_{st}$$ are dummy variables indicating whether the unit $$k$$ equals unit $$j$$ and whether time point $$s$$ equals time point $$t$$, respectively, $$TR_{jt}$$ is a dummy variable which indicates whether unit $$j$$ is in the treatment group *and* time point $$t$$ is within the treatment time, $$\beta_0$$ is the intercept, $$\alpha_k$$, $$\lambda_s$$ and $$\delta_k$$ are coefficients to be estimated, with $$\delta_k$$ being the treatment effect coefficient for unit $$k$$, $$J$$ and $$T$$ are the number of observational units and time points, respectively, and $$\epsilon_{jt}$$ is the stochastic error term.


## References

<a id="ref-1"></a>
[1] Ferreira CM, Goldszmidt R, Andrade EB (2019) 
The short- and long-term impact of an incentive intervention on healthier eating: a quasi-experiment in primary- and secondary-school cafeterias in Brazil. 
Public Health Nutrition 22(9), 1675-1685. [10.1017/S1368980019000223](https://doi.org/10.1017/S1368980019000223)

<a id="ref-2"></a>
[2] Kawaguchi H, Moriyama M, Hashimoto H (2020) 
Does disease management for diabetic nephropathy reduce medical expenditure? Evidence from a three-period difference-in-differences analysis. 
*BMC Health Services Research* 20(1), 403. [10.1186/s12913-020-05297-0](https://doi.org/10.1186/s12913-020-05297-0)

<a id="ref-3"></a>
[3] Conley TG, Taber CR (2011)
Inference with "difference in differences" with a small number of policy changes.
*The Review of Economics and Statistics* 93(1), 113–125. [http://www.jstor.org/stable/23015923](http://www.jstor.org/stable/23015923)

<a id="ref-4"></a>
[4] Pretis F, Schwarz M (2026)
*Discovering What Mattered: Detecting Unknown Treatment as Breaks in Panel Models* (February 21, 2026). 
Available at SSRN: [https://ssrn.com/abstract=4022745](https://ssrn.com/abstract=4022745) or [http://dx.doi.org/10.2139/ssrn.4022745](http://dx.doi.org/10.2139/ssrn.4022745) 