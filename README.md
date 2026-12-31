# QuadriFy · When does ALiBi beat RoPE?

**The ranking reversed in all 20 paired seeds.** ALiBi led when both the number of open pairs and the distance to each pair increased. Pure RoPE led when ten slots kept distance and context length fixed while the number of active pairs doubled.

[Training run](https://github.com/rbajaj5/quadrify-distance-audit/actions/runs/52949247047) · [Results commit](https://github.com/rbajaj5/quadrify-distance-audit/commit/c214ce49fd78cdcfd1666b107986b58ae5c1ee18) · [Audit instructions](AUDIT.md) · [Grok review prompt](GROK.md)

## Depth 5 → 10 on cross-serial brackets

Five opening brackets are closed in the same order at training time. At test time the model must close ten. All models are two-layer, four-head decoders of width 256 with **1,614,848 trainable parameters**. Each seed supplies the same initial trainable tensors and underlying bracket types to all six fits. The [120 run records](results/runs.jsonl) include validation histories, parameter hashes and integer hit counts by closing rank.

| Training layout | ALiBi | Pure RoPE | NoPE | Paired ALiBi − RoPE, 95% CI |
|---|---:|---:|---:|---:|
| Compact, query lag 4 → 9 | **93.92%** | 29.63% | 82.82% | +64.29 pp [63.49, 65.09] |
| Ten slots, query lag 9 → 9 | 82.98% | **99.29%** | 75.55% | −16.31 pp [−17.33, −15.29] |

The primary score is closing-token accuracy given the correct preceding tokens. Each fit has 20,000 scored test tokens across 2,000 fresh examples. The intervals use paired differences across 20 seeds. The average change in the ALiBi-minus-RoPE gap was **−80.60 percentage points** [−81.99, −79.22]. See the [per-seed scores](results/scores.csv), [summary](results/summary.csv) and [secondary contrasts](contrasts.csv).

![Depth-10 seed distributions and accuracy at each closing rank](depth10.svg)

On compact training, pure RoPE got only 3.88–6.17% of the first five closing positions correct on average, then reached 92.94% at the last position. With ten slots, pure RoPE reached 93.09% on the first closure and at least 99.95% on each remaining one.

| All ten closings correct given gold prefixes | ALiBi | Pure RoPE | NoPE |
|---|---:|---:|---:|
| Compact training | 54.79% | 0.00% | 17.85% |
| Ten-slot training | 18.99% | 92.93% | 9.30% |

## What the control establishes

A target closing bracket appears one position after the query predicting it. With ten slots the opening-to-closure distance is ten and the opening-to-query distance is nine. In training, five randomly chosen slots contain active pairs and the rest contain visible placeholders. At test all ten pairs are active. Both protocols use identical depth-10 inputs. This control changes the training context length, visible blanks and history distribution together. **The reversal is evidence of sensitivity to training layout. It does not isolate a causal effect of distance.**

There is a further diagnostic at fixed depth. Taking the ten-slot-trained RoPE models back to compact depth 5 gave only 7.05% accuracy, compared with 99.9965% on held-out slotted depth 5. Both use five active pairs. A model can perform well at twice the depth yet fail at its original depth after a layout change.

Checkpoint selection matters. We retained the original rule of taking the first maximum in depth-5 validation accuracy. All 20 compact RoPE fits and 19 of 20 matched RoPE fits attained perfect validation accuracy after **one epoch**. The remaining RoPE fit did so after two. ALiBi and NoPE selected epochs 15–20. The rule is identical, but the selected training budgets differ. A fixed-update comparison and a layout with varied delays would help separate these effects.

## Why the historical label matters

The original three-seed result was **93.97% ALiBi vs 19.33% RoPE plus learned absolute embeddings**. The [archived decoder](archived_cells.py#L217) created a 512 × 256 table in the rotary arm and [added it to the token embeddings](archived_cells.py#L239). That accounts for all **131,072** extra parameters. Every scored depth-10 query used an absolute row without a training-loss gradient. The [one-update probe](parameter_probe.json) confirms the rows affect predictions. The new comparison uses pure rotations with no learned position table. The old and new means alone cannot measure the causal effect of deleting the table.

## Independent checks

From the repository root, the following commands use only the Python standard library.

```sh
python audit_historical.py
python check_summary.py results
python check_logs.py
python check_local.py
```

The first check reconstructs the archived JSON byte stream and verifies all 180 historical runs. The second recalculates the 120 new score rows and 48 summaries using decimal arithmetic. The third compares all 120 depth-10 totals with the [job logs](log_counts.csv). The last compares three local pure RoPE fits with their GitHub counterparts. Per-rank hit counts agreed across the two PyTorch versions. The selected weights differed.

For a full rerun, see [the protocol and commands](AUDIT.md). The [original experiment cells](archived_cells.py), [parameter probe](audit_parameters.py), [training code](train.py), [evaluation](run.py) and [workflow](.github/workflows/paired.yml) are included. Model weights can be regenerated by training. The published records contain their digests.
