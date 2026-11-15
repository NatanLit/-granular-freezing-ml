CV on train/val sets only (1606 sets, 8030 runs), grouped by set, 5 folds x 3 repeats, mean ± std over splits.

| t_obs | features | model | f MAE [pp] | log10 T_r(3000) MAE [dex] | T_r within x2 |
|---|---|---|---|---|---|
| 1 | M2 history 4 obs | gbr | 1.49 ± 0.26 | 0.226 ± 0.015 | 79% |
| 1 | M2 history 4 obs + params | gbr | 1.34 ± 0.25 | 0.209 ± 0.015 | 80% |
| 1 | M1 last 4 obs | gbr | 3.28 ± 0.42 | 0.704 ± 0.037 | 47% |
| 1 | M1 last 4 obs + params | gbr | 1.43 ± 0.22 | 0.211 ± 0.013 | 79% |
| 1 | M1-T last T_t,T_r | gbr | 10.08 ± 1.44 | 0.973 ± 0.032 | 29% |
| 1 | M1-T last T_t,T_r + params | gbr | 1.51 ± 0.26 | 0.207 ± 0.015 | 79% |
| 1 | M0 params | gbr | 2.29 ± 0.40 | 0.236 ± 0.016 | 76% |
| 1 | M2 history 4 obs | ridge | 7.36 ± 0.73 | 0.741 ± 0.024 | 26% |
| 1 | M2 history 4 obs + params | ridge | 7.39 ± 0.68 | 0.628 ± 0.017 | 32% |
| 1 | M1 last 4 obs | ridge | 10.50 ± 0.86 | 1.175 ± 0.047 | 18% |
| 1 | M1 last 4 obs + params | ridge | 8.54 ± 0.73 | 0.681 ± 0.018 | 26% |
| 1 | M1-T last T_t,T_r | ridge | 14.68 ± 1.01 | 1.183 ± 0.047 | 17% |
| 1 | M1-T last T_t,T_r + params | ridge | 10.03 ± 0.69 | 0.721 ± 0.019 | 27% |
| 1 | M0 params | ridge | 14.48 ± 0.89 | 0.771 ± 0.017 | 24% |
| 3 | M2 history 4 obs | gbr | 0.91 ± 0.16 | 0.185 ± 0.014 | 84% |
| 3 | M2 history 4 obs + params | gbr | 0.86 ± 0.16 | 0.182 ± 0.014 | 83% |
| 3 | M1 last 4 obs | gbr | 1.40 ± 0.23 | 0.388 ± 0.021 | 66% |
| 3 | M1 last 4 obs + params | gbr | 0.96 ± 0.17 | 0.186 ± 0.015 | 82% |
| 3 | M1-T last T_t,T_r | gbr | 6.23 ± 0.83 | 0.569 ± 0.029 | 48% |
| 3 | M1-T last T_t,T_r + params | gbr | 1.18 ± 0.21 | 0.188 ± 0.016 | 82% |
| 3 | M0 params | gbr | 2.29 ± 0.40 | 0.236 ± 0.016 | 76% |
| 3 | M2 history 4 obs | ridge | 6.07 ± 0.63 | 0.519 ± 0.020 | 40% |
| 3 | M2 history 4 obs + params | ridge | 6.00 ± 0.60 | 0.499 ± 0.019 | 44% |
| 3 | M1 last 4 obs | ridge | 7.19 ± 0.77 | 1.003 ± 0.035 | 19% |
| 3 | M1 last 4 obs + params | ridge | 7.15 ± 0.69 | 0.646 ± 0.018 | 29% |
| 3 | M1-T last T_t,T_r | ridge | 10.96 ± 0.87 | 1.060 ± 0.037 | 16% |
| 3 | M1-T last T_t,T_r + params | ridge | 8.51 ± 0.65 | 0.717 ± 0.017 | 26% |
| 3 | M0 params | ridge | 14.48 ± 0.89 | 0.771 ± 0.017 | 24% |
| 10 | M2 history 4 obs | gbr | 0.45 ± 0.08 | 0.156 ± 0.013 | 86% |
| 10 | M2 history 4 obs + params | gbr | 0.43 ± 0.06 | 0.154 ± 0.012 | 86% |
| 10 | M1 last 4 obs | gbr | 0.55 ± 0.11 | 0.169 ± 0.016 | 85% |
| 10 | M1 last 4 obs + params | gbr | 0.50 ± 0.09 | 0.151 ± 0.014 | 87% |
| 10 | M1-T last T_t,T_r | gbr | 3.62 ± 0.59 | 0.341 ± 0.028 | 71% |
| 10 | M1-T last T_t,T_r + params | gbr | 0.79 ± 0.17 | 0.158 ± 0.016 | 85% |
| 10 | M0 params | gbr | 2.29 ± 0.40 | 0.236 ± 0.016 | 76% |
| 10 | M2 history 4 obs | ridge | 5.36 ± 0.57 | 0.434 ± 0.023 | 47% |
| 10 | M2 history 4 obs + params | ridge | 5.36 ± 0.57 | 0.391 ± 0.019 | 51% |
| 10 | M1 last 4 obs | ridge | 5.92 ± 0.57 | 0.474 ± 0.021 | 43% |
| 10 | M1 last 4 obs + params | ridge | 5.95 ± 0.57 | 0.451 ± 0.018 | 44% |
| 10 | M1-T last T_t,T_r | ridge | 8.37 ± 0.76 | 1.090 ± 0.031 | 11% |
| 10 | M1-T last T_t,T_r + params | ridge | 7.40 ± 0.69 | 0.720 ± 0.016 | 25% |
| 10 | M0 params | ridge | 14.48 ± 0.89 | 0.771 ± 0.017 | 24% |
| 30 | M2 history 4 obs | gbr | 0.26 ± 0.04 | 0.116 ± 0.009 | 90% |
| 30 | M2 history 4 obs + params | gbr | 0.26 ± 0.03 | 0.114 ± 0.010 | 90% |
| 30 | M1 last 4 obs | gbr | 0.27 ± 0.05 | 0.129 ± 0.010 | 88% |
| 30 | M1 last 4 obs + params | gbr | 0.28 ± 0.05 | 0.112 ± 0.010 | 90% |
| 30 | M1-T last T_t,T_r | gbr | 1.49 ± 0.30 | 0.330 ± 0.025 | 71% |
| 30 | M1-T last T_t,T_r + params | gbr | 0.60 ± 0.15 | 0.148 ± 0.014 | 87% |
| 30 | M0 params | gbr | 2.29 ± 0.40 | 0.236 ± 0.016 | 76% |
| 30 | M2 history 4 obs | ridge | 4.17 ± 0.38 | 0.356 ± 0.015 | 54% |
| 30 | M2 history 4 obs + params | ridge | 4.16 ± 0.38 | 0.313 ± 0.015 | 62% |
| 30 | M1 last 4 obs | ridge | 5.41 ± 0.51 | 0.575 ± 0.021 | 37% |
| 30 | M1 last 4 obs + params | ridge | 5.30 ± 0.44 | 0.478 ± 0.019 | 38% |
| 30 | M1-T last T_t,T_r | ridge | 8.21 ± 0.81 | 0.990 ± 0.035 | 16% |
| 30 | M1-T last T_t,T_r + params | ridge | 7.69 ± 0.78 | 0.669 ± 0.018 | 27% |
| 30 | M0 params | ridge | 14.48 ± 0.89 | 0.771 ± 0.017 | 24% |
