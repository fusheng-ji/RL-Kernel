# Request 0 alone vs in the batch of four (bitwise-equal logprob rows of 16)

| Run | B200 | H100 |
| --- | --- | --- |
| observe TP1 | 16/16 | 0/16 |
| partial TP1 (RoPE) | 16/16 | 0/16 |
| partial + GDN TP1 | 4/16 | 16/16 |
| observe TP2 | 0/16 | 16/16 |
| partial TP2 (RoPE) | 0/16 | 16/16 |
| partial + GDN TP2 | 0/16 | 16/16 |
