# v4 test 5 (sets 3207..3606, 400 × 5 = 2000 runs, opened once)

f MAE in percentage points, log10 T_r(3000) MAE in dex (T_r(3000) is the value at t = 3000, not a limit). 95 % CI: paired bootstrap over parameter sets; Δ = difference to `v3 final (stacked)` (shipped v3 model, same runs). Speedup = full DSMC wall / (fast theory ODE + inference of that model), per run: median / ratio of totals; theory row = ODE only. No DSMC in any model.

| model | f MAE [pp] (CI) | Δf [pp] (CI) | T_r MAE [dex] (CI) | ΔT_r [dex] (CI) | within ×2 | speedup median / total |
|---|---|---|---|---|---|---|
| v4 final (stacked) | 0.157 (0.118–0.198) | -0.048 (-0.079…-0.022) | 0.1235 (0.103–0.145) | -0.0056 (-0.0100…-0.0013) | 89% | 211× / 271× |
| v4 ML (ens) | 0.157 (0.118–0.198) | -0.048 (-0.079…-0.022) | 0.1326 (0.111–0.154) | +0.0035 (-0.0022…+0.0096) | 87% | 211× / 271× |
| theory | 4.006 (3.238–4.889) | +3.801 (+3.059…+4.661) | 2.1892 (1.956–2.420) | +2.0601 (+1.8215…+2.2945) | 46% | 213× / 273× |
| v3 final (stacked) | 0.205 (0.153–0.263) | +0.000 (+0.000…+0.000) | 0.1292 (0.109–0.151) | +0.0000 (+0.0000…+0.0000) | 89% | 211× / 271× |
| v3 ML (ens) | 0.205 (0.153–0.263) | +0.000 (+0.000…+0.000) | 0.1436 (0.123–0.166) | +0.0144 (+0.0082…+0.0210) | 87% | 211× / 271× |

## By regime (true f(3000)); T_r MAE [dex] / f MAE [pp]

| model | f = 0 (n = 661) | 0 < f <= 1% (n = 477) | 1% < f <= 10% (n = 332) | f > 10% (n = 530) |
|---|---|---|---|---|
| v4 final (stacked) | 0.161 / 0.001 | 0.243 / 0.026 | 0.036 / 0.128 | 0.024 / 0.487 |
| v4 ML (ens) | 0.190 / 0.001 | 0.252 / 0.026 | 0.031 / 0.128 | 0.017 / 0.487 |
| theory | 0.141 / 0.000 | 3.200 / 0.191 | 5.242 / 4.042 | 1.921 / 12.414 |
| v3 final (stacked) | 0.158 / 0.002 | 0.255 / 0.035 | 0.046 / 0.182 | 0.031 / 0.627 |
| v3 ML (ens) | 0.209 / 0.002 | 0.256 / 0.035 | 0.041 / 0.182 | 0.025 / 0.627 |

Inference per run: v4 0.38 ms, v3 0.35 ms; fast theory ODE median 0.056 s; full DSMC median 12.2 s (one PC, 16 cores).
Break-even: the train/val dataset cost 105.6 CPU-h (26035 runs); one forecast saves 15.2 s on average, so the dataset pays off after ~24,956 forecasts.
