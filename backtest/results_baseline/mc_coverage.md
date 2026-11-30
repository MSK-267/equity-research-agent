# Monte Carlo interval coverage (leave one company out)

159 forecast cases from 40 companies (ratio-model errors, `results_baseline`).
For each company, intervals come from the other companies' errors only. `coverage` = % of that company's realized values inside the interval; it should be near `nominal`. Wilson 95% CIs treat cases as independent, so they are somewhat too narrow (cases from one company are correlated).

| metric     |   horizon | nominal   |   n |   coverage | ci     | mean_width    |
|:-----------|----------:|:----------|----:|-----------:|:-------|:--------------|
| revenue    |         1 | 50%       | 159 |       49.7 | 42-57% | 15.8 log-pts  |
| revenue    |         1 | 80%       | 159 |       78.6 | 72-84% | 40.1 log-pts  |
| revenue    |         1 | 90%       | 159 |       88.7 | 83-93% | 63.2 log-pts  |
| revenue    |         2 | 50%       | 159 |       49.7 | 42-57% | 25.8 log-pts  |
| revenue    |         2 | 80%       | 159 |       79.2 | 72-85% | 60.3 log-pts  |
| revenue    |         2 | 90%       | 159 |       89.3 | 84-93% | 89.5 log-pts  |
| revenue    |         3 | 50%       | 159 |       49.7 | 42-57% | 33.7 log-pts  |
| revenue    |         3 | 80%       | 159 |       78.6 | 72-84% | 77.0 log-pts  |
| revenue    |         3 | 90%       | 159 |       88.1 | 82-92% | 107.3 log-pts |
| net_margin |         1 | 50%       | 159 |       49.1 | 41-57% | 6.4 pp        |
| net_margin |         1 | 80%       | 159 |       79.2 | 72-85% | 18.3 pp       |
| net_margin |         1 | 90%       | 159 |       88.7 | 83-93% | 25.7 pp       |
| net_margin |         2 | 50%       | 159 |       49.7 | 42-57% | 7.6 pp        |
| net_margin |         2 | 80%       | 159 |       79.2 | 72-85% | 19.7 pp       |
| net_margin |         2 | 90%       | 159 |       88.7 | 83-93% | 30.0 pp       |
| net_margin |         3 | 50%       | 159 |       49.1 | 41-57% | 7.7 pp        |
| net_margin |         3 | 80%       | 159 |       78.6 | 72-84% | 20.5 pp       |
| net_margin |         3 | 90%       | 159 |       88.1 | 82-92% | 29.6 pp       |
