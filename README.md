# crawl_integrator

Numerically/probabilisticallly identify and characterize "features" that sit on
top of a background/continuum.

## Why Crawl?

Many problems in astronomy involve a thing we care about measuring that differs
from a surrounding background, such as:
- Spectral emission/absorption lines against a continuum
- Flare lightcurve profiles on top of quiescent behavior that may
  include rotational modulation
- Spatial Point Spread Functions
- The cross-dispersion profile of a spectral trace
- The Line Spread Function of a spectral emission/absorption line believed to
  be intrinsically/physically much narrower than the instrumental
  spectral resolution

In many cases, there are physical and/or instrumental reasons to assume that
the shape of these "features" follows a particular functional form that
can be described with a few shape parameters (and/or additional hyperparameters).
In other cases, there are physical and/or instrumental reasons to be
as agnostic as possible to any functional form and stick to more purely empirical
comparisons between different features (for example comparing the total
equivalent durations of many different complex flares where fitting
superpositions of analytic expressions for all the flares would prove
computationally prohibitive).

By starting with a simple way to identify the approximate location of a feature,
a way to characterize the background level, and
most importantly a way to characterize the range of values consistent with the background,
we can use a "crawler" to determine the boundaries of a feature.


## How To Crawl:
1. Identify the approximate locations of all features within the dataset and
   ignore all points within a buffer distance of those locations (choose buffer wisely).
2. If there are any features close enough together that you cannot
   safely sample the background between them, ignore all points between those features.
3. With the remaining points believed to be the background, quantify what the
   background value and the uncertainty of that background value
   is expected to be throughout the input domain.
4. For each potential feature departing from the background that
   you can identify within the dataset, start a crawler near the approximate center of
   the feature.
5. Move the crawler outward in one direction by discrete steps.
6. After each step, use a discrete chunk of datapoints near the current position
   and compare it to the expected distribution of background values at that position.
7. If the current chunk is inconsistent with being drawn from the background distribution,
   advance the crawler by one more step in the same direction.
8. Once the chunk is consistent with the expected background distribution,
   record the boundary. Return the crawler to the original position.
9. Repeat the process in the opposite direction.
10. For 1D input, this pair of input coordinates for stopping points describes the region.
11. For higher dimensional inputs, pick orthogonal axes and repeat, rotating until you
    have one pair of upper and lower bounds along one direction per input dimension
    (but choose directions based on PCA or similar data-driven decomposition).
13. Use the positions of crawler stopping points as inputs to a convex hull algorithm
    to describe the region.
14. Use the boundaries of each feature to define what points belong to it and measure
   moments of the distribution
   (after subtracting off the background unless you have a reason not to).
15. Use a small buffer near the current boundaries to label points that
   are definitely background, potentially background, and definitely not background.
16. Monte Carlo sample the output data using its uncertainties and run steps 3 -- 14 of the
   crawler loop on the sampled output values by using the distribution of background points
   within the "definitely background" region and starting the crawler at the mean of the
   original feature distribution.
17. Record the moments of the revised sample feature region.
18. Repeat for as many samples as you think are necessary to get measurement uncertainties,
   recording which points belong to a feature during each Monte Carlo sample.
19. Use the the recorded probability distributions of whether a point belongs to a feature
    to repeat step 15, re-defining the regions of "definitely background" and
    "definitely not background".
20. Repeat steps 3 -- 17.
21. Record the Monte Carlo sampled measurements of:
      - the boundaries of features
      - which points are definitely background
      - the expected background as a function of input coordinate
      - the moments of each feature
      - the probability of each point belonging to a given feature
