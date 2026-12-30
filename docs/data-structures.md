# DiD Data structures
 
## Definitions 

From a data perspective, a natural experiment to be analyzed with a [Difference-in-Differences (DiD) model](diffindiff-basic.md) requires *panel data*, which is a combination of *time series* ($$T$$ observations of one observational unit) and *cross-sectional data* ($$N$$ observations for $$N$$ observational units) that includes observations of the same units (individuals, firms, countries, regions, ...) over multiple points in time. Given that $$N$$ is the number of observational units and $$T$$ is the number of time points, a (balanced) panel data set includes $$N \cdot T$$ rows[<a href="#ref-1">1</a>]. This data must be available for the intervention and control groups at the same time points.

## Types of panel data

The types of panel data can be broadly categorized as follows[<a href="#ref-2">2</a>][<a href="#ref-3">3</a>]:

### Pre-post data 

Data on the outcome of interest are available for a time point before the intervention and for a time point after (or during) the intervention; that is, for the observational units of the treatment and control groups, there are two observations (before and after, $$T = 2$$). This *2x2 design* (because of two time points and two groups) is the classic case of DiD analysis.

### Multi-period panel data

There are $$N > 2$$ observed time points for each observational unit. The data therefore cover a specific period before and during or after the treatment under study.

In both cases, there may also be an after-treatment period.

## Balanced and unbalanced panels

Panel data may also be categorized in terms of completeness[<a href="#ref-1">1</a>]:

### Balanced panel data

A panel dataset is balanced when there is an observation for every combination of observational unit and time point, which means that it includes $$N \cdot T$$ rows.

### Unbalanced panel data 

If even a single observation is missing for any combination of observational unit and time point, the panel data is *unbalanced* and includes fewer than $$N \cdot T$$ rows.


## References

<a id="ref-1"></a>
[1] Stock JH, Watson MW (2019) 
*Introduction to Econometrics*. Fourth Edition. 
New York: Pearson.

<a id="ref-2"></a>
[2] Nianogo RA, Benmarhnia T, O'Neill S (2023)
A comparison of quasi-experimental methods with data before and after an intervention: an introduction for epidemiologists and a simulation study. 
*International Journal of Epidemiology* 52(5), 1522–1533. [10.1093/ije/dyad032](https://doi.org/10.1093/ije/dyad032) 

<a id="ref-3"></a>
[3] Wieland T (2025) 
Assessing the effectiveness of non-pharmaceutical interventions in the SARS-CoV-2 pandemic: Results of a natural experiment regarding Baden-Württemberg (Germany) and Switzerland in the second infection wave. 
*Journal of Public Health: From Theory to Practice*, 33(11), 2497–2511. [10.1007/s10389-024-02218-x](https://doi.org/10.1007/s10389-024-02218-x)