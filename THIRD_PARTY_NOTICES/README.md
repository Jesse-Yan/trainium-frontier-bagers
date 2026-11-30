# Third-party notices

This directory holds the license texts of the third-party code that `train.py` and `inference.py`
derive from or follow. Each file is an unmodified copy of the upstream file.

| File | Component and license | Source | SHA-256 |
|---|---|---|---|
| `aws-trainium-frontier-starter/LICENSE` | AWS Trainium Frontier Competition starter kit, Apache-2.0 | competition starter kit, distributed to participants | `09e8a9bcec806710…ae5f1130b` |
| `aws-trainium-frontier-starter/NOTICE` | same | same | `d4290ed64c2edd0f…d6af683e287` |
| `aws-nki-library/LICENSE` | AWS NKI Library (nkilib), Apache-2.0 | [aws-neuron/nki-library](https://github.com/aws-neuron/nki-library) at `ad2f1b921d8e5949fa3b9a186e5f9130269353dc` | `09e8a9bcec806710…ae5f1130b` |
| `aws-nki-library/NOTICE` | same | same | `d4290ed64c2edd0f…d6af683e287` |
| `aws-nki-library/attention_bwd.py.header.txt` | the license header (lines 1-13) of `src/nkilib_src/nkilib/core/attention/attention_bwd.py` | same | `36c8868518ca8100…040c8f6725d57` |
| `nanochat/LICENSE` | nanochat, MIT | [karpathy/nanochat](https://github.com/karpathy/nanochat) at `92d63d4e8bb4df75c3b71618f31ddde2378b2bcd` | `42bb09f339a8af8b…0fccdf71c8f772` |
| `modded-nanogpt/LICENSE` | modded-nanogpt, MIT | [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) at `4ea6b937337a4889b8cfe3f38a93d120048d8f71` | `8c8d17398ecce3dd…df5b693f6b` |

## What comes from where

- **Starter kit.** `train.py` and `inference.py` are modified versions of the starter kit's
  training script and reference inference wrapper.
- **nkilib.**
  - `train.py` contains a modified copy of nkilib's attention backward kernel: the block whose
    identifiers start with `_a18_`. Its original header is restored in place.
  - `train.py` also imports nkilib's attention kernels and utilities directly.
  - Our attention core kernels (`_ac2_*`) follow the algorithm and numerics of nkilib's attention
    kernels.
- **modded-nanogpt.** Parts of the model follow the speedrun:
  - value embeddings, smear, backout and the partial key offset;
  - the n-gram table's 2- and 3-gram hashes, its sign trick and its row-wise update.
- **nanochat.** Parts of the model and optimizer setup follow nanochat; the starter kit itself is
  derived from it.
