## pp-memory.png

| 8 GPUs | Weights resident (GiB) | Peak (GiB) |
|---|---|---|
| TP8 | 30.3 | 32.2 |
| TP4 x PP2 | 18.2 | 20.0 |
| TP2 x CP2 x PP2 | 22.6 | 24.4 |
| TP2 x PP4 | 12.5 | 14.3 |
| PP8 | 10.0 | 11.1 |

## pp-g5-recipe.png

| 8 GPUs | Passes per step | Step (s) | Per pass (s) | Single GPU per pass (s) | Peak (GiB) |
|---|---|---|---|---|---|
| TP8 | 3 | 14.9 | 5.0 | 23.7 | 35.3 |
| TP4 x CP2 + SP | 3 | 18.0 | 6.0 | 23.7 | 39.9 |
| TP4 x PP2 | 3 | 15.3 | 5.1 | 23.7 | 23.0 |
| TP2 x PP4 | 4 | 22.8 | 5.7 | 23.7 | 18.0 |
