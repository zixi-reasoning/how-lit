# vol5 estimates

## Descriptives

- national_employment_2019: 11972246
- national_employment_2020: 9674296
- national_employment_2024: 12179961
- national_change_2019_2020_pct: -19.193975800363607
- national_change_2019_2024_pct: 1.7349710321689082
- states: 51
- zero_change_states: 21
- median_delta_minwage: 1.75
- mean_delta_minwage: 1.7537254901960784
- max_delta_minwage: 4.75
- max_delta_state: VA
- min_delta_minwage: 0.0

## Long difference and TWFE

                             model                        term      coef       se        p    ci_low  ci_high   n       r2                                                note
                    LD, unweighted           delta_log_minwage -0.062343 0.043083 0.147885 -0.146784 0.022098  51 0.039264                                         no controls
      LD, unweighted, size control           delta_log_minwage -0.060966 0.044043 0.166281 -0.147288 0.025356  51 0.042480                    controls for 2019 log employment
                      LD, weighted           delta_log_minwage -0.097304 0.053651 0.069733 -0.202459 0.007851  51 0.122057                 weights: 2019 restaurant employment
        LD, weighted, size control           delta_log_minwage -0.099982 0.057908 0.084247 -0.213480 0.013516  51 0.124706                 weights: 2019 restaurant employment
 LD, weighted, size and 2020 shock           delta_log_minwage -0.010910 0.038324 0.775882 -0.086023 0.064203  51 0.516075        shock_2020 = log employment change 2019-2020
     LD, weighted, size and region           delta_log_minwage -0.075950 0.042951 0.077009 -0.160131 0.008232  51 0.310964                                 four census regions
            LD, 2021-2024 recovery delta_log_minwage_2021_2024  0.110866 0.045270 0.014326  0.022138 0.199594  51 0.119896 outcome starts in 2021; not comparable to 2019-2024
        LD, top vs bottom quartile                        high -0.043314 0.022422 0.053391 -0.087260 0.000633  26 0.233021      high = Q4 of minimum-wage growth; omitted = Q1
LD, top vs bottom quartile + shock                        high  0.001798 0.010137 0.859231 -0.018071 0.021666  26 0.613193      high = Q4 of minimum-wage growth; omitted = Q1
                   TWFE, 2019-2024                 log_minwage  0.068786 0.041208 0.095070 -0.011980 0.149551 306 0.998963    state and year fixed effects; clustered by state

## Event study

 year      coef       se    ci_low   ci_high        p   n
 2017  0.015857 0.018750 -0.020891  0.052606 0.397695 408
 2018  0.012707 0.009526 -0.005964  0.031377 0.182231 408
 2019  0.000000 0.000000  0.000000  0.000000      NaN 408
 2020 -0.283466 0.069162 -0.419021 -0.147911 0.000042 408
 2021 -0.184943 0.057884 -0.298393 -0.071493 0.001398 408
 2022 -0.065525 0.045926 -0.155539  0.024489 0.153654 408
 2023 -0.052534 0.045845 -0.142388  0.037321 0.251837 408
 2024 -0.062343 0.046459 -0.153401  0.028715 0.179631 408

## Binary event study

 year      coef       se    ci_low   ci_high        p   n
 2017  0.006752 0.007476 -0.007900  0.021405 0.366425 208
 2018  0.003361 0.003480 -0.003460  0.010182 0.334212 208
 2019  0.000000 0.000000  0.000000  0.000000      NaN 208
 2020 -0.085006 0.023900 -0.131849 -0.038163 0.000375 208
 2021 -0.048154 0.019093 -0.085576 -0.010732 0.011667 208
 2022 -0.013322 0.018495 -0.049573  0.022928 0.471337 208
 2023 -0.013460 0.019334 -0.051354  0.024433 0.486301 208
 2024 -0.018688 0.019622 -0.057146  0.019770 0.340897 208
