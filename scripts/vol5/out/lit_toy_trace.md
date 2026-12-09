# LIT toy trace

## Factual path: low demand, low wage, employment

| step | action | state (W,X,Y) | bits | note |
| :--: | :-- | :--: | :--: | :-- |
| 0 | start | (0,0,1) | 001 |  |
| 1 | do(X=1) | (0,1,0) | 010 |  |
| 2 | do(X=0) | (0,0,1) | 001 | guard: repeated state |

## Counterfactual path: high demand, high wage, employment

| step | action | state (W,X,Y) | bits | note |
| :--: | :-- | :--: | :--: | :-- |
| 0 | start | (1,1,1) | 111 |  |
| 1 | do(X=0) | (1,0,1) | 101 |  |
| 2 | do(X=1) | (1,1,1) | 111 | guard: repeated state |
