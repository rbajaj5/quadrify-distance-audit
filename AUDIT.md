# Experiment protocol and parameter audit

The scope is the FIFO task. A closure copies the corresponding opening type plus 35 in the same order. The primary outcome is teacher-forced closing-token accuracy on 2,000 depth-10 examples. The all-correct score is also teacher-forced. Opening tokens and unscored slots are never targets. Inputs begin with a common BOS. The last input with an ignored label is omitted because the causal mask prevents it from affecting scored logits. This changes the dropout stream relative to the notebook.

## Two training conditions

* **Compact.** Five opens and five closes in training. Ten of each at test. The source-to-closure lag changes from 5 to 10 and the source-to-query lag changes from 4 to 9.
* **Matched.** Reserve ten opening slots and ten closing slots at both depths. Activate five distinct uniformly chosen slots at depth 5. A blank in either block is the same visible PAD symbol with an ignored target. At depth 10 activate all ten. Slot j always closes ten positions later and the query predicting it is nine positions after the key. The same twenty input positions, counting BOS and excluding the final closure, occur at both depths. The number of live pairs, blank density and distribution of preceding tokens still change.

Each of 20 seeds has all three arms and both training conditions. Seeds 42, 123, 456 and 1000 through 1016 are fixed in advance. Data and initial trainable tensors are identical across arms. Validation selects only among checkpoints trained at depth 5. At the first perfect score no later checkpoint can displace the earliest maximizer, so training can end. No test score affects selection.

The primary comparisons are the paired ALiBi minus pure RoPE mean differences within each condition. Secondary comparisons include NoPE and complete teacher-forced sequences. The two depth-5 evaluations use the first five types from each fresh test example in compact or slotted form. Sample standard deviations and two-sided 95% t intervals use 19 degrees of freedom and paired seed differences. Intervals are descriptive and unadjusted. The 20,000 closing tokens are not independent training runs.

## How to reproduce

Use Python 3.11 on Linux. Install the pinned CPU dependencies in requirements.txt. Run the following from the repository root.

```sh
python -m pip install -r requirements.txt
python audit_historical.py
python smoke.py
python run.py --workers 3
python aggregate.py raw results
```

Use a fresh cache. Each completed fit is saved locally. For one seed use `python run.py --seed 42 --workers 3`. Only aggregate a complete set. The default worker count is one. Each worker uses one PyTorch CPU thread. To recompute the public summary without training, use `python aggregate.py results/runs.jsonl check` then compare the CSVs byte-for-byte. Hardware and library changes can affect numerical reproducibility.

## What happened to the original 131,072 parameters?

[archived_cells.py](archived_cells.py) preserves the original configuration, data generator, position encodings, decoder and training loop from notebook cells 1–5, with cell markers added. The old `rope` arm enabled two mechanisms.

1. [Lines 177–186](archived_cells.py#L177-L186) rotate query and key coordinates by fixed frequencies. Those frequencies are buffers. They contribute no trainable parameters.
2. [Line 217](archived_cells.py#L217) allocates `nn.Embedding(512, d)` in that same arm. [Lines 238–239](archived_cells.py#L238-L239) add the learned rows to token embeddings before the first block. The table also changes the random initialization stream for other tensors.

The new `rope_abs` option reproduces the historical arm, including its initial weights and logits. The experimental `rope` arm performs only the first step. NoPE retains causal attention and BOS, both potential sources of position information. Each corrected model counts the following trainable parameters at width d.

| Component | Count |
|---|---:|
| Untied token embedding and output | 144d |
| Two layers of attention projections | 8d² |
| Two feed-forward networks, including biases | 16d² + 10d |
| Five layer norms | 10d |
| Total | 24d² + 164d |
| Historical hybrid only | add 512d |

The total at d = 256 is 1,614,848, or 1,745,920 for the hybrid. The original notebook's sweep banner hardcoded 4.75M for this width. Its own machine-readable parameter counts and the actual model tensors agree with the table above.

## Causal support of the absolute embeddings

In compact training, BOS is row 0. Opens are at 1–5 and closures at 6–10. To predict those closures the model uses queries at 5–9. Training loss can reach positions 0–9 only. Position 10 in the archived input carries an ignored last target. Causality prevents that row from influencing earlier logits. At test the ten closure queries occupy rows 10–19. All ten therefore use absolute rows with no data gradient during training. Decoupled AdamW weight decay can still shrink those rows.

Run `python audit_parameters.py` to verify counts, reconstruct the hybrid, compare data draws and test gradients. The [one-update diagnostic](parameter_probe.json) used the archived decoder, width 256, seed 42 and 64 examples per depth. After one AdamW step, zeroing just rows 10–19 changed 214 of 640 test argmax predictions. Zeroing the entire table and removing the lookup yielded identical logits. The intervention tests whether the rows affect the computation. It cannot assign a fraction of the old accuracy gap to the table. A causal estimate of the table's effect would need a new paired hybrid arm.

The SHA-256 of the original notebook is `26046a6af2a5ded525ce8429898e0eebf8d33cac512378e0de71b64eadda2b03`. The script accepts that notebook's path as an optional argument and compares the published cells byte for byte against its decoded source. Without the notebook it verifies the five cell hashes. Archived outputs and unrelated notebook metadata are excluded. Original JSON can be restored from historical.csv as explained by audit_historical.py.

## Limits of replication

The compact generator duplicates the original NumPy type draws for the original seeds. Common layers have paired initializations across all three new arms. The original hybrid draws differ due to its extra table. New runs use fused AdamW, operate on the supervised slice and trim one causally irrelevant position. They retain the original cosine schedule, gradient clipping at 1, batch size 64, dropout 0.1 and learning rate 0.0003. The training job runs on hosted Linux CPUs using the pinned packages. The separate source probe used the versions recorded in its JSON. Exact numeric reproduction across machines is not assumed. All released per-rank counts and histories are CPU measurements. A rerun on another device can alter checkpoint selection.

Ten output ranks are scored for every depth-10 example. In the slotted depth-5 evaluation the five ranks refer to active slots in increasing order. The token-level score weights all scored ranks equally. The all-correct score requires every rank to be right given its gold prefix. Free-running decoding, nested training and sequential training are outside this new sweep.

For each seed each arm sees the same fresh depth-10 examples under both training protocols. The hashes record initial parameters, selected parameters and the opening-type matrix of that test set. They support identity checks. The results do not include full checkpoints. Reproducing predictions requires training.

## Review without a GPU

The [training run](https://github.com/rbajaj5/quadrify-distance-audit/actions/runs/52949247047) records lines of the form `result SEED PROTOCOL ARM HITS`. The last integer is out of 20,000 scored closing tokens. The compact and matched jobs in a seed use a fresh model for each fit. The [log extract](log_counts.csv) retains only those lines with their timestamps and job IDs. To find an original log, use [the job path](https://github.com/rbajaj5/quadrify-distance-audit/actions/runs/52949247047/job/163934457368), replacing the example ID. Log retention is controlled by GitHub. The extract checks whether the published totals match what was printed. Both derive from the same predictions.

The following checks use only the Python standard library. Run without optimization so assertions are active.

```sh
python audit_historical.py
python check_summary.py results
python check_logs.py
python aggregate.py results/runs.jsonl rebuilt
cmp results/scores.csv rebuilt/scores.csv
cmp results/summary.csv rebuilt/summary.csv
python contrasts.py
python plot.py
```

The checker uses decimal arithmetic on integer hit counts. `contrasts.py` adds secondary within-seed estimates of the change from compact to slotted training. A difference of differences is computed within seed before averaging. This analysis and the per-rank figure are exploratory. The primary hypotheses were specified in the initial code commit. CIs are across seeds and assume those differences are approximately independent and well behaved. They do not cover uncertainty across task definitions or alternative hyperparameters.

### Cross-runtime check

A separate local pilot trained the compact pure RoPE model on seeds 42, 123 and 456 with PyTorch 2.16.0+cpu and NumPy 2.3.5. Those three models reached perfect validation accuracy at epoch one. The local pilot was stopped once the complete matrix was running on GitHub. Its completed rotary checkpoints were scored independently. None of the pilot fits enter the reported 20-seed analysis. Run `python check_local.py` to compare the hit counts in [local_rope.jsonl](local_rope.jsonl) with the pinned workflow environment. Equal total hits alone do not establish identical weights or predictions.
