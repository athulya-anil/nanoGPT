# Model-size scaling and learning-rate sweep

Setup: Kaggle, 2x Tesla T4 with DDP, fp16. Dataset: shakespeare_char (~1M
training characters). 1000 iterations x 32,768 tokens = ~33M tokens seen per run
(~33 passes over the data). Dropout 0.2, cosine LR decay to lr/10, 100 warmup steps.

## Model size (lr = 1e-3)

| Model | Params | Best val loss | Final train loss | Train/val gap |
|---|---|---|---|---|
| L2-d64 | 0.1M | 2.397 | 2.373 | 0.02 |
| L4-d128 | 0.8M | 1.940 | 1.813 | 0.13 |
| L6-d256 | 4.7M | 1.558 | 1.350 | 0.21 |
| L6-d384 | 10.7M | 1.483 | 1.187 | 0.30 |
| L8-d512 | 25.2M | 1.471 | 1.066 | 0.41 |

- Bigger models are better, with diminishing returns: 0.1M -> 4.7M drops val loss
  by 0.84, but 10.7M -> 25.2M only by 0.01.
- The plateau is a data limit, not a model limit: train loss keeps falling with
  size while the train/val gap grows from 0.02 to 0.41. The 25.2M model's val
  loss started rising at the end (1.471 at step 900 -> 1.477 at step 1000), i.e.
  it began memorizing the 1M-character dataset.

## Learning rate (10.7M model)

| Learning rate | Best val loss |
|---|---|
| 1e-4 | 1.963 |
| 3e-4 | 1.675 |
| 1e-3 | 1.487 |
| 3e-3 | **1.466** |
| 1e-2 | 1.699 |

- U-shaped: too low learns slowly, too high trains unstably (1e-2 was stuck near
  2.46 at step 200 while 3e-3 was at 1.96). Best range is 1e-3 to 3e-3.
- Run-to-run noise: the same config (10.7M, lr 1e-3) gave 1.4825 in the scaling
  run and 1.4866 here, so differences below ~0.005 are not meaningful. The
  3e-3 vs 1e-3 gap (0.02) is above that noise.
