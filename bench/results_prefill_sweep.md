| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |             pp1 |         85.95 ± 0.18 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |             pp8 |        449.54 ± 8.80 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |            pp16 |       568.83 ± 25.71 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |            pp32 |        786.03 ± 3.84 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |            pp64 |        953.73 ± 6.33 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |           pp128 |       1013.05 ± 3.10 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |           pp256 |       1016.93 ± 4.86 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |           pp512 |       1015.23 ± 5.11 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |          pp1024 |        996.33 ± 1.22 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |          pp2048 |        957.36 ± 1.21 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | MTL,BLAS   |       4 |          pp4096 |        882.79 ± 3.02 |

build: 78a8ae14b (11868)
