# Query intervention replication

Can two attention heads agree at every strength of a query edit but disagree about what caused a score to cross a threshold? This repository provides worked softmax examples and a reproducible comparison of two ways to choose one more query on synthetic color-binding inputs.

The two checks ask whether changing only the attention shares of items reproduces the crossing and whether holding those shares fixed prevents it. We count a pass only if both checks succeed. A verdict error means disagreement with the measured controls, **not** a wrong answer to the color question.

## Start without a model

Run the commands below from the repository root with Python 3.11 and assertions enabled. The two analytical checks need only the standard library.

```bash
python -I -B -S theory/check_four.py
python -I -B -S theory/check_six.py
```

- **Four positions:** The entire query line and the share-only score agree. The held-share score falls on opposite sides of the cutoff. The script checks the bounded example, the difference between two optimization objectives, and a small example of ordered verification. The two CSV files in `theory/` tabulate mathematical functions, not model outputs.
- **Six slots:** Five axial measurements can agree even when the control order differs. The script uses rational bounds to check the grid choice and constructs a pair that an equally long fitted query separates. Unlike the four-position example, six distinct axial readings would recover all six values here.

For the CPU tests, install NumPy in an isolated environment (reference version: 2.4.6). No checkpoint, GPU or API key is needed.

```bash
python -B replication/selfcheck.py
python -B replication/recompute.py replication/example.csv --csv-seed 99001
```

The four invented lists in `example.csv` give four comparator errors and two fitted-query errors, with a net difference of 2/8. One tied endpoint stays in the denominator. These fixtures check the program, not the effectiveness of a model intervention.

## Run on local checkpoints

See [setup and presets](replication/README.md) for the reference CUDA environment, model revisions and memory requirements. Supply your own authorized local checkpoint. The runner checks the files against [public checkpoint digests](replication/models.json); it never downloads weights. Use a new output directory outside the checkout and checkpoint directory for each run.

For example, after setting `WEIGHTS_QWEN` to your local checkpoint directory, try the two-list interface test:

```bash
python -B replication/run.py --preset qwen-direct --weights "$WEIGHTS_QWEN" --out ../query-smoke --smoke
python -B replication/recompute.py ../query-smoke
```

Omit `--smoke` and choose a fresh output path for a full run. A smoke test is not an effect estimate. The six presets use fixed public seeds. The [method notes](replication/METHOD.md) explain the prompt, head choice, control construction and numerical precision.

## What is being compared?

- **Axis** selects one scaling of the original query step per input from 13 candidates using known attention geometry.
- **D+** fits a query step per head to a target derived from the difference between the two control weight distributions. It does not observe the control scores when choosing the step.
- **Direct runs** give each policy the same four readings and its own fifth reading. They share a step cap and decoder form, not necessarily computational cost or realized step length.
- **Menu runs** compare D+ against the best of 17 other frozen verdicts for each input, selected only after the truth is known. This is a hindsight bound for that finite set, not a deployable predictor.

The paired analysis resamples whole lists within width, keeping both phrasings and both methods together. A control on the cutoff fails. Tied endpoints count as neither correct nor incorrect. The rate difference is `(comparator errors - D+ errors) / all inputs`; multiply by 100 for percentage points.

## Scope and data

This code generates new synthetic samples. It does not reconstruct historical draws or implement the separate question-answering and shortlist studies. Historical measurements, generated model outputs, prompts from third-party datasets, private seeds, model weights, tokenizer files, and infrastructure are not distributed here. The [optional historical verifier](table_check/README.md) requires a separately supplied set of paired error indicators. For outputs you generate yourself, use `replication/recompute.py` instead.
