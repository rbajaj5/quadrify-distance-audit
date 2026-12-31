# QuadriFy distance audit

This repository audits cross-serial bracket prediction with training depth 5 and evaluation depth 10. The original sweep's `rope` arm applied **both** rotary attention and a learned absolute position table. Its 19.33% score at width 256 therefore describes a hybrid. The other original scores and their labels are preserved in [historical.csv](historical.csv).

## Audit and replication plan

Run `python audit_historical.py` to verify all 180 original entries against the SHA-256 digest of the archived JSON file and recover the 93.97% vs 19.33% comparison. The original notebook allocated a trainable 512 by 256 table in the rotary arm and added its rows to the input embeddings. Each new model has 1,614,848 trainable parameters. All three use the same initial trainable tensors, data and causal decoder within a seed.

The new runs use 20 paired seeds, 35 bracket types, two layers, four heads and width 256. Each model trains on 8,000 examples for up to 20 epochs. Selection uses the earliest maximum on 5,000 validation closings. A perfect validation score permits an exact early exit. The primary metric is teacher-forced closing-token accuracy on 2,000 examples at depth 10. A second evaluation controls the distance between each prediction query and its corresponding opening key.

**Status** Training is underway. Historical results are not measurements of pure RoPE.
