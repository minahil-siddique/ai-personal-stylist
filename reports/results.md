|                                                   |   HR@1 |   HR@5 |   HR@10 |   NDCG@10 |   AUC |
|:--------------------------------------------------|-------:|-------:|--------:|----------:|------:|
| ('same category', 'Random')                       |  0.012 |  0.045 |   0.1   |     0.046 | 0.5   |
| ('same category', 'Most popular')                 |  0.075 |  0.153 |   0.2   |     0.13  | 0.361 |
| ('same category', 'Visual similarity (ResNet)')   |  0.022 |  0.077 |   0.138 |     0.069 | 0.54  |
| ('same category', 'Model: global only')           |  0.051 |  0.15  |   0.236 |     0.129 | 0.628 |
| ('same category', 'Model: global + local (full)') |  0.073 |  0.179 |   0.26  |     0.153 | 0.652 |
| ('any category', 'Random')                        |  0.011 |  0.049 |   0.097 |     0.045 | 0.499 |
| ('any category', 'Most popular')                  |  0.066 |  0.158 |   0.203 |     0.128 | 0.358 |
| ('any category', 'Visual similarity (ResNet)')    |  0.028 |  0.092 |   0.147 |     0.078 | 0.532 |
| ('any category', 'Model: global only')            |  0.063 |  0.168 |   0.25  |     0.142 | 0.636 |
| ('any category', 'Model: global + local (full)')  |  0.087 |  0.196 |   0.282 |     0.171 | 0.667 |