# Natural experiments and DiD

## Characteristics of natural experiments

There are many situations where external circumstances lead to a specific "treatment" that affects one group and not another, thus creating both a treatment and a control group "naturally". It does not matter whether this source of exogenous variation is based on a measure to achieve a specific goal, or whether it came as an exogenuous shock or independently of specific goals. In all mentioned cases, control conditions exist, which means that a *natural experiment* or *quasi-experiment* exists[<a href="#ref-1">1</a>]. However, in natural experiments, the other [properties of a real experiment](causal-inference.md#experiments-vs-observational-studies) and a [randomized-controlled trial](causal-inference.md#randomized-controlled-trial) are not met[<a href="#ref-2">2</a>][<a href="#ref-3">3</a>]:

- *Randomization* is absent because the assigment to the treatment and control groups is already predetermined. The assignment is, for example, the result of political decisions or, in the case of voluntary participation, may be based on self-selection (*Non-random group assignment*).

- Resulting from the lack of randomization, the observational units in the treatment and control groups may have different baselines for the outcome of interest, thus violating another requirement of a "real" experiment. This is often inherent in the purpose of the intervention being studied. For example, if a measure to contain infections is implemented in areas with particularly high infection rates, the baseline of the outcome of interest before treatment will be higher in the treatment group than in the control group.

- Blinding is not possible as well, especially in the case of political interventions, for logical reasons.

The task of econometric causal inference is to compensate for these violations of the requirements of an experiment using statistical methods. Several research desings exist for this purpose, such as the Difference-in-Differences (DiD) approach, the instrumental variable approach, and synthetic control units, and these methods can also be combined[<a href="#ref-4">4</a>][<a href="#ref-5">5</a>][<a href="#ref-6">7</a>]. The DiD is usually regarded as the most common and oldest natural experiment technique[<a href="#ref-6">6</a>][<a href="#ref-7">7</a>].

## Types of interventions

The type of intervention is also differentiated based on the timing of its implementation[<a href="#ref-7">7</a>][<a href="#ref-8">8</a>]:

- The treatment may be implemented *simultaneously*, i.e., all observational units of the treatment group receive the treatment exactly at the same time.

- The time at which the observational units are first exposed to the intervention may vary between the units, which is usually referred to as *staggered adoption*. In this case, it is also possible that all study units receive the treatment step by step, and thus there is no no-treatment control group, which is similar to the wait-list control group in clinical trials (see above).

## Examples

Typical examples of natural experiments using the DiD approach are:

- *Economic policy interventions* often affect certain industries and not others, or they only apply to companies or workers in a specific industry or companies above or below a certain size. In many cases, a geographical component comes into play, namely when a specific intervention is implemented in one country (or region) but not in another (for example, neighboring) country (or region)[<a href="#ref-1">1</a>][<a href="#ref-5">5</a>]. Typical examples include assessments of the impact of minimum wages[<a href="#ref-9">9</a>][<a href="#ref-10">10</a>].

- Within companies, there are several reasons for conducting experiments for the assessment of the impact of *marketing mix variables* [<a href="#ref-4">4</a>][<a href="#ref-6">6</a>]. Examples include assessing the impact of regionally varying paid search ads on an online retailer's revenue[<a href="#ref-11">11</a>] or changes in product in-store displays in brick-and-mortar retail stores[<a href="#ref-12">12</a>].

- Many *public health interventions* cannot be evaluated using RCTs because the conditions of a "real" experiment are not met. This includes, for example, impact assessments of indoor smoking bans[<a href="#ref-13">13</a>], medication safety interventions[<a href="#ref-14">14</a>], implementations of new insurance systems[<a href="#ref-15">15</a>], or *nonpharmaceutical interventions* (*NPIs*) in the context of outbreaks of infectious diseases such as COVID-19[<a href="#ref-16">16</a>]. In all mentioned cases, also the geographical variance of treatments plays a decisive role.

- In recent years, several studies have been published that treat *tourist attractions* as natural experiments and examine their regional economic impact — for instance, on the number of overnight stays — using DiD models. This concerns, for example, large-scale events[<a href="#ref-17">17</a>] and intangible attractions resulting from a specific (new) status of a tourism destination[<a href="#ref-18">18</a>].

## References

<a id="ref-1"></a>
[1] Wooldridge JM (2012) 
*Introductory Econometrics. A Modern Approach*. 
5 ed. South-Western.

<a id="ref-2"></a>
[2] Capili B, Anastasi JK (2024) 
An Introduction to Types of Quasi-Experimental Designs. 
*The American Journal of Nursing* 124(11), 50-52. [10.1097/01.NAJ.0001081740.74815.20](https://doi.org/10.1097/01.NAJ.0001081740.74815.20)

<a id="ref-3"></a>
[3] Leatherdale ST (2019) 
Natural experiment methodology for research: a review of how different methods can support real-world research. *International Journal of Social Research Methodology*. 22(1), 19-35. [10.1080/13645579.2018.1488449](https://doi.org/10.1080/13645579.2018.1488449)

<a id="ref-4"></a>
[4] Goldfarb A, Tucker C, Wang Y (2022) 
Conducting Research in Marketing with Quasi-Experiments. 
*Journal of Marketing* 86(3), 1–20. [10.1177/00222429221082977](https://doi.org/10.1177/00222429221082977)

<a id="ref-5"></a>
[5] Kugler F, Schwerdt G, Wößmann L (2014) 
Okonometrische Methoden zur Evaluierung kausaler Effekte der Wirtschaftspolitik. 
*Perspektiven der Wirtschaftspolitik* 13(2), 105–132. [10.1515/pwp-2014-0013](https://doi.org/10.1515/pwp-2014-0013)

<a id="ref-6"></a>
[6] Li KT, Luo L, Pattabhiramaiah A (2024) 
Causal Inference with Quasi-Experimental Data.
*IMPACT at JMR (Journal of Marketing Research)*. [https://www.ama.org/wp-content/uploads/2024/11/Li-Luo-and-Pattabhiramaiah.pdf](https://www.ama.org/wp-content/uploads/2024/11/Li-Luo-and-Pattabhiramaiah.pdf)

<a id="ref-11"></a>
[7] Goodman-Bacon A (2021)
Difference-in-differences with variation in treatment timing.
*Journal of Econometrics* 225(2), 254-277. [10.1016/j.jeconom.2021.03.014](https://doi.org/10.1016/j.jeconom.2021.03.014)

<a id="ref-8"></a>
[8] Baker A, Callaway B, Cunningham S, Goodman-Bacon A, Sant'Anna PHC (2026) 
Difference-in-Differences Designs: A Practitioner's Guide.
*Journal of Economic Literature* 64 (2): 498–557. [10.1257/jel.20251650](https://doi.org/10.1257/jel.20251650)

<a id="ref-9"></a>
[9] Card D, Krueger AB (1994) 
Minimum Wages and Employment: A Case Study of the Fast-Food Industry in New Jersey and Pennsylvania. 
*The American Economic Review* 84(4), 772–793. [http://www.jstor.org/stable/2118030](http://www.jstor.org/stable/2118030)

<a id="ref-10"></a>
[10] Biewen M, Fitzenberger B, Rümmele M (2022)
*Using Distribution Regression Difference-in-Differences to Evaluate the Effects of a Minimum Wage Introduction on the Distribution of Hourly Wages and Hours*.
IZA DP No. 15534.

<a id="ref-11"></a>
[11] Blake T, Nosko C, Tadelis S (2015) 
Consumer heterogeneity and paid search effectiveness: A large-scale field experiment. 
*Econometrica* 83(1), 155–174. [10.3982/ECTA12423](https://doi.org/10.3982/ECTA12423)

<a id="ref-12"></a>
[12] Weimar D, Deutscher C, Decker R (2020) 
The sales effect of in-store product displays: The special case of total product relocation. 
*Journal of Business and Retail Management Research* 15(1). [10.24052/JBRMR/V15IS01/ART-01](https://doi.org/10.24052/JBRMR/V15IS01/ART-01)

<a id="ref-13"></a>
[13] Strassmann A, Çolak Y, Serra-Burriel M, Nordestgaard, BG, Turk A, Afzal S, Puhan MA (2023)
Nationwide indoor smoking ban and impact on smoking behaviour and lung function: a two-population natural experiment
*Thorax* 78, 144-150. [10.1136/thoraxjnl-2021-218436](https://doi.org/10.1136/thoraxjnl-2021-218436)

<a id="ref-14"></a>
[14] Langenberger B, Siegel M, Busse R, Vogt V (2025) 
Health economic evaluation of a medication safety intervention in elderly care: identifying causal effects in a multi-center quasi-experimental study design. 
*BMC Health Services Research* 25, 773. [10.1186/s12913-025-12898-0](https://doi.org/10.1186/s12913-025-12898-0)

<a id="ref-15"></a>
[15] Chen Q, Ma S, Lyu X (2025)
Effects of long-term care insurance on health: a study of the middle-aged and older adult in pilot cities in China.
*Frontiers in Public Health* 13. [10.3389/fpubh.2025.1498105](https://doi.org/10.3389/fpubh.2025.1498105)

<a id="ref-16"></a>
[16] Wieland T (2025) 
Assessing the effectiveness of non-pharmaceutical interventions in the SARS-CoV-2 pandemic: results of a natural experiment regarding Baden-Württemberg (Germany) and Switzerland in the second infection wave. 
*Journal of Public Health: From Theory to Practice* 33(11): 2497-2511. [10.1007/s10389-024-02218-x](https://doi.org/10.1007/s10389-024-02218-x)

<a id="ref-17"></a>
[17] Wallimann H, Mehr A (2026) 
The Impact of the UEFA Women’s EURO on Hotel Overnight Stays: Evidence From a Causal Analysis. 
*Journal of Sports Economics* 27(4), 478-497. [10.1177/15270025261434474](https://doi.org/10.1177/15270025261434474)

<a id="ref-18"></a>
[18] Wang Y, Chen S, Rabeeu A (2024) 
Does world heritage site initiation promote tourism? A difference-in-difference approach. 
*Tourism Economics* 30(8), 2111-2133. [10.1177/13548166241253306](https://doi.org/10.1177/13548166241253306)