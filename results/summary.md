# Results

Written by `scripts/evaluate.py` from [scores.csv](scores.csv). Mean over five splits, with the lowest and highest value.
"Tuning gain" is tuned minus default on the same split.

## Classification: accuracy

| Dataset | Test rows | Baseline | Default settings | Tuned | Tuning gain | Tuned better in |
|---|---|---|---|---|---|---|
| breast cancer | 114 | 0.632 (0.632 to 0.632) | 0.937 (0.904 to 0.965) | 0.937 (0.904 to 0.965) | +0.000 (-0.009 to +0.018) | 1 of 5 |
| kidney | 80 | 0.625 (0.625 to 0.625) | 0.980 (0.950 to 1.000) | 0.975 (0.938 to 1.000) | -0.005 (-0.013 to +0.000) | 0 of 5 |
| stroke | 1022 | 0.951 (0.951 to 0.951) | 0.948 (0.947 to 0.950) | 0.950 (0.946 to 0.951) | +0.002 (-0.001 to +0.004) | 4 of 5 |
| wine | 204 | 0.426 (0.426 to 0.426) | 0.600 (0.564 to 0.627) | 0.597 (0.569 to 0.632) | -0.003 (-0.025 to +0.034) | 2 of 5 |
| z boson | 4000 | 0.500 (0.500 to 0.500) | 0.808 (0.798 to 0.814) | 0.812 (0.805 to 0.818) | +0.004 (-0.002 to +0.007) | 4 of 5 |
| z boson, all columns | 4000 | 0.500 (0.500 to 0.500) | 0.984 (0.981 to 0.986) | 0.990 (0.983 to 0.998) | +0.006 (+0.000 to +0.017) | 4 of 5 |

## Classification: balanced accuracy

| Dataset | Test rows | Baseline | Default settings | Tuned | Tuning gain | Tuned better in |
|---|---|---|---|---|---|---|
| breast cancer | 114 | 0.500 (0.500 to 0.500) | 0.932 (0.899 to 0.957) | 0.930 (0.899 to 0.957) | -0.002 (-0.012 to +0.019) | 1 of 5 |
| kidney | 80 | 0.500 (0.500 to 0.500) | 0.976 (0.947 to 1.000) | 0.971 (0.937 to 1.000) | -0.005 (-0.017 to +0.000) | 0 of 5 |
| stroke | 1022 | 0.500 (0.500 to 0.500) | 0.500 (0.498 to 0.508) | 0.501 (0.500 to 0.507) | +0.001 (-0.008 to +0.009) | 4 of 5 |
| wine | 204 | 0.167 (0.167 to 0.167) | 0.284 (0.265 to 0.303) | 0.268 (0.243 to 0.294) | -0.016 (-0.040 to -0.001) | 0 of 5 |
| z boson | 4000 | 0.500 (0.500 to 0.500) | 0.808 (0.798 to 0.814) | 0.812 (0.805 to 0.818) | +0.004 (-0.002 to +0.007) | 4 of 5 |
| z boson, all columns | 4000 | 0.500 (0.500 to 0.500) | 0.984 (0.981 to 0.986) | 0.990 (0.983 to 0.998) | +0.006 (+0.000 to +0.017) | 4 of 5 |

## Regression: R2

| Dataset | Test rows | Baseline | Default settings | Tuned | Tuning gain | Tuned better in |
|---|---|---|---|---|---|---|
| power plant | 1906 | -0.001 (-0.002 to -0.000) | 0.960 (0.958 to 0.964) | 0.960 (0.957 to 0.964) | -0.000 (-0.001 to +0.000) | 0 of 5 |
| manufacturing | 792 | -0.002 (-0.004 to -0.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | -0.000 (-0.000 to +0.000) | 1 of 5 |
| audi | 95 | -0.019 (-0.064 to -0.000) | 0.927 (0.917 to 0.946) | 0.919 (0.893 to 0.935) | -0.008 (-0.026 to +0.006) | 2 of 5 |
| audi, all columns | 95 | -0.019 (-0.064 to -0.000) | 0.999 (0.998 to 0.999) | 0.997 (0.994 to 0.999) | -0.002 (-0.004 to -0.000) | 0 of 5 |
| ph | 90 | -0.024 (-0.069 to -0.001) | 0.909 (0.870 to 0.947) | 0.912 (0.881 to 0.957) | +0.003 (-0.022 to +0.026) | 3 of 5 |

## Regression: mean absolute error

| Dataset | Test rows | Baseline | Default settings | Tuned | Tuning gain | Tuned better in |
|---|---|---|---|---|---|---|
| power plant | 1906 | 14.914 (14.701 to 15.100) | 2.386 (2.325 to 2.427) | 2.396 (2.324 to 2.440) | +0.010 (-0.001 to +0.041) | 1 of 5 |
| manufacturing | 792 | 6.253 (6.032 to 6.510) | 0.024 (0.016 to 0.033) | 0.040 (0.017 to 0.107) | +0.016 (-0.005 to +0.073) | 1 of 5 |
| audi | 95 | 4027 (3487 to 4787) | 989 (906 to 1054) | 1030 (892 to 1145) | +41 (-18 to +117) | 2 of 5 |
| audi, all columns | 95 | 4027 (3487 to 4787) | 64 (53 to 88) | 129 (69 to 187) | +64 (+16 to +113) | 0 of 5 |
| ph | 90 | 3.753 (3.259 to 3.983) | 0.746 (0.676 to 0.857) | 0.725 (0.632 to 0.794) | -0.021 (-0.118 to +0.046) | 3 of 5 |

## Chosen models

| Dataset | Chosen in the five splits |
|---|---|
| power plant | RandomForestRegressor 5x |
| manufacturing | GradientBoostingRegressor 3x, RandomForestRegressor 2x |
| audi | GradientBoostingRegressor 5x |
| audi, all columns | GradientBoostingRegressor 5x |
| ph | GradientBoostingRegressor 3x, RandomForestRegressor 2x |
| breast cancer | RandomForestClassifier 4x, GradientBoostingClassifier 1x |
| kidney | RandomForestClassifier 5x |
| stroke | RandomForestClassifier 3x, GradientBoostingClassifier 2x |
| wine | RandomForestClassifier 5x |
| z boson | RandomForestClassifier 5x |
| z boson, all columns | DecisionTreeClassifier 3x, GradientBoostingClassifier 2x |
