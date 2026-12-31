# Pre-specified comparison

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
