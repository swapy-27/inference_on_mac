| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |            pp16 |        591.69 ± 1.51 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |            pp32 |        774.21 ± 6.24 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |            pp36 |        530.23 ± 4.60 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |            pp64 |       898.51 ± 21.00 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |           pp128 |        937.13 ± 2.78 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |           pp512 |      780.28 ± 118.74 |

build: 78a8ae14b (11868)
