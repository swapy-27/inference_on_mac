| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |           tg128 |         85.99 ± 0.87 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |   tg128 @ d2048 |         79.77 ± 4.09 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |   tg128 @ d4096 |         77.41 ± 0.53 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |   tg128 @ d8192 |         67.91 ± 1.35 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |  tg128 @ d16384 |         56.24 ± 2.10 |

build: 78a8ae14b (11868)
