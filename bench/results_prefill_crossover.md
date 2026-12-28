| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |             pp1 |         78.13 ± 6.05 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |             pp4 |        239.83 ± 5.04 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |             pp8 |        454.76 ± 4.98 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |            pp12 |        449.96 ± 1.02 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |            pp16 |        594.32 ± 1.76 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |            pp24 |        591.71 ± 3.82 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |            pp36 |        538.04 ± 4.73 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |            pp48 |       682.98 ± 55.85 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |            pp64 |        929.20 ± 3.17 |

build: 78a8ae14b (11868)
