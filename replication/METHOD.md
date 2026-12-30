# What the code measures

## Inputs and head choice

`generation.py` concatenates the following strings without a chat template. Spaces inside quotes matter. There are eight statements, then **one** of the two suffixes, then the answer prefix.

```text
"Answer with one word. What color is the 7th one?"
" The {name} is {color}."  (repeat eight times)
N: " Which color appears in 5th position?"
W: " Which color appears in the fifth position here?"
" Answer:"
```

The fixed palette is red, blue, green, yellow, black, white, brown, gold, pink, purple, orange, gray, silver, violet, cyan, tan, navy. Sample eight distinct colors without replacement per list, with no repeated ordered color tuple within the batch. Names match `[a-z]{5}[A-Z]`. `proposals.py` enumerates valid token-length compositions, samples token tuples uniformly by bucket-product weight and accepts only canonical encodings with valid statement boundaries. Names have two or three pieces and each statement spans 6 or 7 tokens. Use new independent streams for the two widths, list ordering and colors; stop after two million proposals per width or for color orders. No selection on model answers. All names are distinct within a formal batch. The two suffixes describe the same target and share a list. The prefix also has a digit-swapped version for the native paired capture; only the original 7th-question cache is used downstream.

| Model | BOS / first statement offset | Total lengths | Query heads / KV heads | Write → query (zero-based) |
|---|---|---|---|---|
| Qwen | none / 14 | 73, 81 | 28 / 4 | layer 22, head 1 → 23 |
| Llama | 128000 once / 15 | 74, 82 | 32 / 8 | layer 26, selected head → 27 |

For Llama alone, `dev_sampling.py` generates a separate 64-list development set using `[a-z]{3}[A-Z]{3}`, 4,096 proposals per list, eight lists per combination of width and ordered position pair `(7,5), (5,7), (6,4), (4,6)`. Lists are sampled independently. No W question, formal label or extra policy reading is used. `selector.py` uses the native N trajectory. At the answer colon, for each head, take the target statement's weighted V contribution with its **full-row** normalization, projected through that head's output block. Score its inner product with the gradient at the final pre-normalization residual. Only the final RMSNorm, output head and score functional are differentiated: target color minus the mean over the **15** palette colors left after excluding the target and initial colors. The largest signed mean wins, first head on an exact tie, even if the maximum is nonpositive. Each preset repeats development independently.

## Interventions and control labels

`oarms.py` and `obridge.py` capture the list prefix and suffix K/V, respecting absolute positions. `same_write.py` edits the output projection before the residual addition. At the colon remove each recipient's fifth-item contribution, then put the N contribution in both questions. Zero write removes it without replacement. Self-refill and the unchanged N path are checked. The scalar effect E is the fifth-minus-seventh color logit gap under this intervention minus the same gap at zero write. Each color's score is logsumexp over its lowercase and capitalized single-token forms, each with a leading space.

Only the next layer's post-RoPE colon queries vary, across all heads. Hold the current K/V, mask and entering state fixed. Let q0 be the queries from the zero-write trajectory, q1 the live queries. Use q0 on **current** K/V for 00; use q1 for 11. The remaining four layers run normally. For each row let U consist of the seven statements other than the seventh, including the fifth. Decompose the U entries into total mass, seven within-U statement shares and conditional token distributions within statements. For code TR use statement shares from endpoint T, all remaining detail (total, conditional distributions and outside-U entries) from endpoint R. Thus 01 uses shares from 00 and detail from 11; 10 does the reverse. Reconstruct mass times share, then multiply by the conditional distribution. Use the native FP32 endpoint rows for these actual controls, promote to FP64 for composition, cast once to FP32, and multiply by current V, without another softmax. The observer replays the baseline exactly and checks four zero-write identities.

## Geometry before the fifth reading

`direct_plan.py` and `menu_plan.py` use Q/K and statement membership, not controls' measured scores or V. Build nominal probability rows in FP64 from the actual cast FP32 queries. The shared trajectory is `q(t) = q0 + t(q1−q0)` for `t = 0, 1/4, 1/2, 1`. The signed grid in increasing order is `−2, −1.75, −1.5, −1.25, −1, −0.75, −0.5, −0.25, 0.75, 1.25, 1.5, 1.75, 2`. Each head has radius ceiling `2 ||q1−q0||`.

- **Axis** fits every grid candidate before observing extra scores. For each of the two target rows, concatenate heads, take differences from p00, and divide elementwise by `sqrt(p00)`. Use the three nonzero history increments and only that candidate's column. Fit one coefficient vector shared across heads per target, with ℓ₁ norm ≤2 (`pooled.py`). H₂ is the larger of the two Euclidean residual norms. Minimize H₂ within each question, first grid point on an exact tie. The two questions may choose different strengths; all heads in one question share a strength. Only the selected grid point is read in direct runs.
- **D+** targets `p00 + (p10 − p01)/2` head by head. If any coordinate is nonpositive, halve that head's increment until all coordinates are positive. In `aim.py`, center scaled keys and the log target-to-base ratio by subtracting their p00-weighted means. Multiply both by `sqrt(p00)` and solve the Euclidean least-squares problem on the radius ball. The SVD cutoff is `max(shape) × eps64 × largest singular value`. A shorter solution is completed along a deterministic null direction; the boundary case uses the constrained solve. Check the **sent**, rounded query norm. Fit the two controls using the same shared histories and only this candidate's extra column.
- **Menu run** additionally sends all 13 fixed grid points and G/H/R. For the same repaired log-ratio objective, G is the pooled common axial least-squares strength, H an independent strength per head (both clipped to [−2,2], zero for zero denominator); R chooses ±2 per head, positive on ties. The history-only predictor uses no extra reading. Each fit uses only its own column. In `sealed.json`, indices 0–12 are the ordered line, 13–15 are G/H/R, 16 is D+, 17 is history. The oracle compares the **17 other** frozen verdicts, never D+. It is a truth-aware bound, not a deployable predictor or another name for Axis.

Each method estimates a control as `E00 + a_history · (E_history − E00) + a_extra (E_extra − E00)`. The coefficient vector and selected grid indices are committed before either method's extra reading. All predictions are sealed before the control process starts. Duplicate query points still count as separate calls; equal queries are checked for equal scores. Equal reading budgets do not imply equal solver cost or realized displacement.

A paired prediction uses two cache-building calls, four native/zero/self/live passes and three additional history passes (11 is already live), then 2 direct or 17 menu calls. Observation uses two cache-building calls, zero and live, two controls and four zero-write checks. That is `(9+2)+10` or `(9+17)+10` paired backbone calls per list; these are not counts of individual attention kernels.

## Denominators and intervals

For truth and every predictor use the **same measured endpoints**. With `s = sign(E11−E00)` and `c = (E00+E11)/2`, a complete verdict passes only if both `s(E10−c)>0` and `s(c−E01)>0`. Equality fails. Endpoint ties are undefined, contribute zero errors to both sides and stay in the denominator; do not count ties as correct predictions. Stored binary64 values are compared by exact integer scaling, with an independent rational implementation in `recompute.py`.

For each phrasing, subtract the D+ error bit from the Axis error bit or the minimum of 17 **whole-verdict** error bits. Do not mix arms, take a minimum after summing the two phrasings, or select on the measured score. Sum the signed contributions and divide by twice the number of lists. Multiply `delta` and `ci95` by 100 to obtain **percentage points**. Net improvement is not the count of individually corrected questions.

The paired bootstrap uses NumPy PCG64 with the preset's bootstrap seed, 10,000 draws with replacement. Sample all width-6 lists first, then all width-7 lists, in ascending original ID order within each width. Carry both phrasings and both policies together; no refitting. Use linear .025 and .975 quantiles. A positive lower endpoint with actual disagreement supports fewer D+ errors for that comparator; a negative upper endpoint supports the opposite. Distinguish an interval including zero from no disagreements. Width stratification and pairing do not turn a finite synthetic benchmark into a population guarantee. Do not pool model families or infer cross-family differences from separate intervals.
