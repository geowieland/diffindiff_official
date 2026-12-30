# Causal inference and experiments

## Causal inference

Conventional research designs using quantitative analysis methods initially examine correlations, i.e., statistical relationships. In contrast, *causal inference* deals with deriving causal effects, i.e., whether and, if so, what change in any given outcome $$Y$$ was causally triggered by an *intervention* or *treatment* $$x$$ (Note that we use the terms "treatment" and "intervention" interchangeably here). Since it cannot be observed how the treated observational units *would have* developed without this intervention, causal inference requires a theoretical assumption about what *would have* happened; this *counterfactual* is usually produced by empirically observing the development of a *control group*. Furthermore, causal inference includes the elimination of possible confounders[<a href="#ref-1">1</a>]. Causal inference studies are conducted in several disciplines, such as medicine and psychology, but also in economics and social sciences.

## Experiments vs. observational studies

An *experiment* is often carried out in medicine or psychology to evaluate the causal effect of a drug or therapy. The main difference between an experiment and an *observational study* is that the researchers determine the variance of the independent variables themselves, for example, they can give a certain dose of a drug to a certain group. In contast, an observational study works under existing conditions, i.e. the variance of the explanatory variables arises without the intervention of the researchers and, like the outcome, is measured[<a href="#ref-2">2</a>][<a href="#ref-3">3</a>]. 

## Randomized-controlled trials

From the perspective of *evidence-based medicine* (*EBM*), the *Randomized-Controlled Trial* (*RCT*) is considered the "gold standard" for deriving causal effects of drugs or therapies, having the following characteristics[<a href="#ref-3">3</a>][<a href="#ref-4">4</a>]:

- *Control conditions*: There is a *treatment group* and a *control group, with the latter group either receiving no intervention at all (*no-treatment control group*) or receiving an intervention other than the one whose effect is being studied, or a placebo (*active control group*). In some cases, all observational units receive the same treatment, but staggered over time (*wait-list control group*)

- *Randomization*: The observational units are randomly assigned to the treatment and control groups

- *Baseline equivalence*: The analysis units of the treatment or control group are not different with regard to relevant characteristics, and especially not different with respect to the *baseline* (before the intervention) of the outcome of interest

- In many cases, if the observational units are people, there is also *blinding*, i.e. the participants do not know whether they are in the treatment or control group

## References

<a id="ref-1"></a>
[1] Pearl J (2009)
Causal inference in statistics: An overview.
*Statistics Surveys* 3, 96-146. [10.1214/09-SS057](https://doi.org/10.1214/09-SS057)

<a id="ref-2"></a>
[2] Porta M (2008) 
*A Dictionary of Epidemiology*. Fifth Edition. 
Oxford: Oxford University Press.

<a id="ref-3"></a>
[3] Tilling K, Sterne J, Brookes S, Peters T (2005) 
Features and designs of randomized controlled trials and non-randomized experimental designs. 
In: Bowling A, Ebrahim S (eds), *Handbook of Health research methods. Investigation, measurement and analysis*.
McGraw-Hill Education, 85–97.

<a id="ref-4"></a>
[4] Byrd-Bredbenner C, Wu F, Spaccarotella K, Quick V, Martin-Biggers J, Zhang Y (2017) 
Systematic review of control groups in nutrition education intervention research. 
*International Journal of Behavioral Nutrition and Physical Activity* 14(1), 91. [10.1186/s12966-017-0546-3](https://doi.org/10.1186/s12966-017-0546-3)