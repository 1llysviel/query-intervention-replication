# Replicating a fifth-query comparison

Does a query aimed at a positive contrast (D+) make fewer mistakes about a **joint decision** than an additional query on the original line (Axis)? Does the difference persist if a comparator can choose among 17 complete predictions **after** seeing the answer?

This is an **independent synthetic replication**, not an exact replay. Each preset below generates a new sample from published seeds. The historical lists, draws, development heads, individual measurements and unreleased totals are not inputs or targets. Do not substitute a result from this package for a missing historical value. No weights, vocabulary, network client, account or scheduler are provided. The real entry point reads a checkpoint you already have permission to use. It does not download a model.

## Start here: CPU checks, no weights

Use Python 3.11 and NumPy (reference: 2.4.6). Run the commands from this directory, **without** Python optimization flags. Each output directory must be new.

```bash
python -B selfcheck.py --out toy-check
```

This runs both layouts and both comparisons with invented tokens, small NumPy tensor stand-ins and fake forward scores. It also checks the actual numerical routines for projected writes, row composition, constrained fitting, readout isolation, paired sampling at both full sample sizes, sealing and scoring. It does **not** exercise a pretrained model, CUDA, a real tokenizer or the Transformers hooks. The artificial results are marked as such; they say nothing about the empirical hypothesis.

```bash
python -B recompute.py toy-check/llama-menu
```

For an even smaller, hand-checkable example, `example.csv` contains **four invented lists**, not measurements:

```bash
python -B recompute.py example.csv --csv-seed 99001
```

The four signed list totals are `2, -1, 1, 0`; left and right error counts are `4, 2`. One endpoint tie stays in the denominator. Thus the net is `2/8 = 0.25`, and the seeded paired interval is `[0, 0.5]`. CSV-only mode checks the arithmetic and sampling, not the origin of the bits.

## Real runs: local checkpoints only

The reference stack was CPython 3.11.17, Linux, one CUDA A100, PyTorch 2.14.0+cu130, Transformers 4.57.6, tokenizers 0.22.2, NumPy 2.4.6, safetensors 0.8.0 and huggingface_hub 0.36.2. `requirements.txt` lists direct dependencies, not a lock for a GPU driver or transitive packages. Supply a compatible local Python environment. The hook API is version-specific: the loader checks Transformers 4.57.6. Allow enough host RAM for the FP32 model and checkpoint loading and enough GPU memory for one entire FP32 model plus activations; a 64 GiB host and an 80 GB GPU are a practical reference. No quantization, CPU offload, FlashAttention or model sharding. These are research runs, not single prompts.

Use a directory containing `config.json`, `tokenizer.json`, `model.safetensors.index.json` and the four original safetensors shards. The seven required files are checked against SHA-256 digests in `models.json` on each model load. An equivalent re-sharded or re-serialized checkpoint does not pass. Keep the input directory unchanged. No chat template, checkpoint Python code or pickle is used. The package does not grant checkpoint licenses.

| Family | Checkpoint | Revision |
|---|---|---|
| Qwen | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` |
| Llama | `meta-llama/Meta-Llama-3.1-8B-Instruct` | `0e9e39f249a16976918f6564b8830bc894c89659` |

Replace `WEIGHTS_QWEN` and `WEIGHTS_LLAMA` with your local snapshot directories. Point `--out` somewhere else. Start with a two-list shape check (one of each width; independent smoke seeds). Llama smoke runs still perform the full 64-list head selection. **Do not interpret smoke intervals.**

```bash
python -B run.py --preset qwen-direct --weights WEIGHTS_QWEN --out check-q --smoke
```

```bash
python -B run.py --preset llama-menu --weights WEIGHTS_LLAMA --out check-l --smoke
```

Then run each desired preset once, separately. These are the four main comparisons:

```bash
python -B run.py --preset qwen-direct --weights WEIGHTS_QWEN --out q-direct
```

```bash
python -B run.py --preset llama-direct --weights WEIGHTS_LLAMA --out l-direct
```

```bash
python -B run.py --preset qwen-menu --weights WEIGHTS_QWEN --out q-menu
```

```bash
python -B run.py --preset llama-menu --weights WEIGHTS_LLAMA --out l-menu
```

| Preset | Width 6 / 7 lists | New sample seed | New bootstrap seed | Paired backbone calls |
|---|---:|---:|---:|---:|
| `qwen-direct` | 560 / 208 | 9305101 | 9315101 | 16,128 |
| `qwen-repeat` | 560 / 208 | 9305102 | 9315102 | 16,128 |
| `qwen-large` | 2,975 / 1,105 | 9305103 | 9315103 | 85,680 |
| `llama-direct` | 560 / 208 | 9305104 | 9315104 | 16,128 |
| `qwen-menu` | 2,975 / 1,105 | 9305105 | 9315105 | 146,880 |
| `llama-menu` | 2,975 / 1,105 | 9305106 | 9315106 | 146,880 |

For either additional Qwen check, replace the preset and output name in the Qwen direct command. Each Llama run also uses 64 single-question development calls. Public substreams are derived in `protocol.py` and listed in `run.json`. Smoke adds 10,000 to both seeds. Different presets are not paired across models or cohorts. The direct runs measure only the two focal methods, omitting ancillary probes from broader historical evaluations. This changes total evaluation cost, not either strategy's access to extra readings.

## What to check

1. Inspect `run.json` for the preset, seeds, public checkpoint digests and source hash. `head.json` gives the actual zero-based write layer and head. For Llama it also gives the synthetic development inputs, 64 × 32 scores and signed head means. For Qwen the head is fixed, not fitted.
2. Inspect `inputs.json`: the generated names and ordered colors are in `batch.tables`; token IDs and the two question suffixes are in `batch.jobs`. The ID order is generation order. Verify 8 unique names per list, global uniqueness within the new batch, widths and prefix lengths. See `METHOD.md` for the literal prompt and algorithm.
3. `predictions.jsonl` contains one row per list, with a pre-reading commitment, four historical effects, all 13 pairs of Axis residuals, the selected indices, per-method coefficients, compressed decoders, the additional readings and the predicted control pairs. `sealed.json` records their digest, baseline hashes, method order, call count and environment. `controls.json` holds observed control pairs in **01,10** order, with a digest of the seal. Do not use an incomplete directory. The observer runs separately, with forecast-file reads blocked; this is an ordering check, not a hostile-code sandbox.
4. Inspect `results.json` and `contributions.csv`. The CSV keeps **one list per row**, both N and W, ties, selected strengths, errors and differences. For a menu run, `baseline` means the per-input oracle, **not Axis**. `axis_t_*` is then only a geometry diagnostic. Error totals and the selected head concern only the new data generated by the reader. No aggregate is suppressed.
5. Recalculate independently of model code and the fitting modules:

```bash
python -B recompute.py l-direct
```

```bash
python -B recompute.py l-menu/contributions.csv --csv-seed 9315106
```

The first command checks file hashes, the head choice, Axis selection, decoder arithmetic, exact binary-rational labels, both totals and the paired interval. The second needs just the CSV and the matching bootstrap seed. Hashes detect changes relative to the supplied manifest, not deliberate replacement of an entire run. Recalculation cannot prove the GPU generated the tensors; to check that, regenerate in a fresh directory with the same preset and compare `inputs.json`, `head.json`, the precommitted plan and result fields. Versions, numerical libraries and devices can affect near-threshold cases. Report any mismatch rather than searching over seeds.

## Validation scope

Both direct presets have been run on the two specified checkpoints with the reference software stack. Both menu presets have been exercised as two-list interface tests. Neither large menu preset, `qwen-repeat` nor `qwen-large` was run at full size in this code-package validation. The CPU fixtures do not validate GPU execution. These are separate synthetic runs, not third-party replications of historical inputs.

This distribution includes code and a toy CSV only. Use the verification commands above on output directories you generate yourself. Do not treat missing historical observations as zero or fill them with a new sample.
