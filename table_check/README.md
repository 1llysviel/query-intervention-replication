# Optional check of paired error indicators

`verify.py` checks six fixed, previously evaluated cohorts. It is separate from the synthetic replication runner. **The historical data are not part of this code release.** The script does not fetch files. For a runnable example without historical records, use `replication/selfcheck.py` from the repository root.

If you have the separate verification bundle, work outside this checkout. Use a new directory with a copy of `verify.py`, the bundle's `summary.json` and these six CSVs:

| File | Lists of width 6 / width 7 | Comparator |
|---|---:|---|
| `qwen_direct.csv` | 560 / 208 | Axis |
| `qwen_repeat.csv` | 560 / 208 | Axis |
| `qwen_large.csv` | 2,975 / 1,105 | Axis |
| `llama_direct.csv` | 560 / 208 | Axis |
| `qwen_oracle17.csv` | 2,975 / 1,105 | Best of 17 |
| `llama_oracle17.csv` | 2,975 / 1,105 | Best of 17 |

Each row represents a whole list. The fields are `width,within_width_index,valid_N,left_N,dplus_N,valid_W,left_W,dplus_W`. The zero-based index restarts within each width. `valid` indicates distinct endpoints, `left` is the comparator's error bit and `dplus` is the fitted query's error bit. Each tie has two zero error bits. The hindsight minimum, where applicable, is already included in the comparator's error bit.

From the separate directory, run the following with Python 3.11, NumPy 2.4.6 and assertions enabled:

```bash
python -I -B verify.py
```

The check reproduces the totals, paired counts, net differences and percentile intervals from the indicators. It does not reproduce predictions or the model forward pass. The files produced by the new-sample runner use a different schema and different seeds. Do not substitute them for historical data.
