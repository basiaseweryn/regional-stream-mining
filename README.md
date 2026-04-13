# regional-stream-mining

In this project, we create a modification of RF which will:
- be suitable for working on data streams,
- take the local coordinates of data points into account.
We will propose the Regional Adaptive Random Forest (RARF)
algorithm, which will combine the features of Adaptive Random
Forest (ARF) [1] and Spatiotemporal Random Forest (STRF) [3].


In the RARF model we propose a combination of:
- the ARF approach - using sampling from Poisson distribution
and Hoeffding Trees as base learners - to suit RARF to work
on data streams,
- the STRF approach - creating separate models for all regions
and weighing the arriving instances by distance during
sampling - to suit RARF to work on spatially non-stationary
features.


## Acknowledgments

This project is based on the Adaptive Random Forest implementation from
the River library (https://github.com/online-ml/river),
licensed under the BSD-3-Clause License.

Modifications introduced in this work include:
- Spatially-aware sampling (distance-weighted Poisson bagging),
- Regional model structure.

These modifications combined create the Regional Adaptive Random Forest (RARF) proposed model/
