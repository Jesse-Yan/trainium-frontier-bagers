# Training a Language Model in Limited Time on Distributed Trainium2 Chips

Code for our solution to the AWS Trainium Frontier Competition (team Bagers). The model is trained from scratch in
four hours on one trn2.48xlarge instance with 16 Trainium2 chips.

- Paper: [Training a Language Model in Limited Time on Distributed Trainium2 Chips](paper/Bagers_TrainiumFrontier_TechReport.pdf),
  technical report, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Final submission: `sub-457b55a9`, with a val_bpb of 0.67785, a CORE of 0.38056 and a composite score of 0.0098 on
  the final leaderboard.
- Seed variation: five official runs of the final recipe with different seeds had a mean val_bpb of 0.67901 and a
  mean CORE of 0.37492, with standard deviations of 0.0017 and 0.0039. The final submission is the run with seed 52.

## Contents

| File | Description |
|---|---|
| `train.py` | Training code, including the NKI kernels. |
| `inference.py` | Inference wrapper used for the CORE evaluation. |
| `paper/` | The technical report (PDF). |
| `LICENSE`, `NOTICE` | Apache License 2.0 and third-party attributions. |
| `THIRD_PARTY_NOTICES/` | License texts of the starter kit, nkilib, nanochat and modded-nanogpt. |

`train.py` and `inference.py` are the files of the scored submission with comments and docstrings removed and license
notices added. Their Python syntax trees are otherwise identical to the scored files (md5
`942c66252e51a83d2ad9839ae817b58a` and `33e151150f3d2fba696c8cb78c4105ab`; sha256
`a7a15b47c34b69ee67a98396a1a07cf2b435d20777288f4ce1ee60bef43673ab` and
`58d5a3edea4365b11854c58055bd94b80336dc7cf0c72f23a09d4f47ff625d7a`).

## Model in brief

- **Transformer.** 24 layers of width 1,536 with 1.06B dense parameters. Attention uses 6 query heads and 2 key-value
  heads of width 256, with 512-token windows except in every fourth layer. In every layer, value embeddings from 12
  shared tables are added to the attention values, and a per-head gate scales the attention output. The MLP hidden
  width is 8,192.
- **Hashed n-gram table.** 1.61B rows of width 128 for orders 2, 3, 4 and 6, read at blocks 2 and 12. The table starts
  from zero and is trained by gradients with a row-wise RMSprop optimizer. Its rows are sharded across the 64 ranks.
  The checkpoint stores it in int8 with one FP32 scale per row, about 213 GB.
- **Span store.** During the timed run, CPU workers build about 1 GB of lzma-compressed training text from the second
  half of the training shards. At evaluation, the longest match between the recent context and the store predicts the
  next token, and this prediction is mixed into the model's output distribution.

## Running

The code needs the competition's starter kit, which provides `prepare.py` (data and the fixed 32,768-token
tokenizer) and the CORE evaluator, and the competition's Neuron environment. Training runs on one trn2.48xlarge
instance with

```
NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py --compile
```

Requirements:
- **Host memory.** The span store is staged in `/dev/shm` when it has at least 500 GiB in total and 400 GiB free, and
  on disk otherwise. Saving the checkpoint uses about 396 GiB of host memory as buffers.
- **Disk.** The checkpoint `final.pt` takes more than 213 GB, mostly for the n-gram table.

Our development hosts used PyTorch 2.11.0 and the competition image's torch-neuronx 2.11.3, with neuronx-cc
2.26.6360 and NKI 0.5.0 from Neuron SDK 2.31.0, and the Neuron runtime 2.34.10 and driver 2.30.2 from Neuron SDK
2.32.0.

## NKI kernels in the final configuration

The final configuration runs 20 NKI kernels in training. `train.py` also contains kernels that this configuration
does not use. Evaluation uses standard PyTorch operations.

| Family | Kernels | Fused work | Precision |
|---|---|---|---|
| Attention prologue, epilogue | 5 | RMSNorm, QK-norm, RoPE, gates, QKV and output projections | FP8 |
| Attention core | 2 | exact attention on mask-reachable 128 x 512 tiles | BF16 |
| Attention weight gradients | 1 | weight gradients added to the accumulation buffer | BF16 |
| MLP | 3 | RMSNorm, W1, ReLU^2, W2 in 1,024-wide chunks | FP8 |
| LM head and loss | 4 | logits in vocabulary chunks, softcap, log-sum-exp, gradients | BF16 |
| Embedding gradient | 1 | token and value-embedding gradient rows summed in FP32 | BF16 |
| n-gram table | 2 | row gather and scatter for the all-to-all exchange | BF16 |
| Weight packing | 2 | BF16 weights to FP8 | FP8 |

## License

Apache License 2.0. See `LICENSE`, `NOTICE` and `THIRD_PARTY_NOTICES/`. The technical report in `paper/` is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Compute for this work was provided by AWS through the AWS Trainium Frontier Competition.
