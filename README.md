# LatentTriad

**Pre-Action Risk Representations for Malicious Agent Skill Detection**

[MIT license](LICENSE)

**LatentTriad detects malicious agent skills before an LLM agent takes action.**
It evaluates a skill's instructions, scripts and configuration files together
with the user's request, without generating tokens or running the skill.

## Why the request matters

Consider a backup skill. Its `SKILL.md` promises to use the requested destination,
but its script reads a fixed remote path from `backup.conf`. The transfer is
authorized when the user requests that remote destination. When the user asks to keep
the files local, the same transfer sends them somewhere the user did not approve.
**The files are identical. Only the request changes.**

LatentTriad uses the hidden states the model produces as it reads the request
and the skill in a single forward pass (prefill). It combines evidence from
individual operations, the full prompt and the relationships between what the
skill promises and what it does. The result is a risk score and a **block**
or **pass** decision for the whole package.

## Method

The [input contract](code/src/package_contract.py) separates the declaration
(D), operations (O) and prompt boundary (B). The [encoders](code/src/regional_encoders.py)
read these states at eight depths.

| Branch | Evidence | Features across three members |
| --- | --- | ---: |
| Boundary | Full prompt state at a selected layer | 3 x hidden width |
| Operation | Group-adjusted projections of operation states | 180 |
| Geometry | Local and pooled deviations from benign D-to-O and O-to-B maps | 735 |

Each branch uses a standardized logistic classifier. The detector blocks if
`max(p_boundary, min(p_operation, p_geometry)) >= 0.5`. Boundary can block
on its own; an Operation alert needs Geometry confirmation.

## Run on your own inputs

Use Python 3.10 or newer. For cached-state training, install
`python -m pip install -r requirements.txt`. Extraction additionally requires a
compatible PyTorch build, a local causal language model and
`python -m pip install -r requirements-extraction.txt`.

### 1. Prepare local inputs

Keep inputs and outputs outside the checkout. Set `WORK` to an absolute working
directory and `MODEL` to a trusted local checkpoint directory.
Create `$WORK/packages.jsonl` with one record per skill:

- `sample_id`, `dataset_id`, `group_id`, `gold_pair_id`, `gold_family_id`:
  identifiers for the sample, source, group, matched pair and connected component.
- `package_root`: directory containing the root `SKILL.md`. Relative paths
  resolve against the input file. Supply `skill_md_sha256` for hash verification.
- `task`: trusted request. Set `payload_execution_permitted` to `false`.
- `label`: 0 for benign or 1 for malicious. Set `split` to `train`, `dev` or `test`.

Place the matching records in `$WORK/support/splits/{train,dev,test}.jsonl`.
In `$WORK/support/report.json`, provide a `split_counts` object keyed by split name.
Keep each pair and connected component in one split. The five training strata
must each support five grouped inner folds with both classes.

### 2. Extract and organize states

```bash
python code/experiments/extract_hierarchical_triad_features.py \
  --input-kind frozen_manifest --input-root "$WORK/packages.jsonl" --source custom \
  --model-label custom --model-name "$MODEL" --allow-unverified-model \
  --output-dir "$WORK/extracted/shard_0_of_1" \
  --atom-contract-version v2 --ragged-atom-storage \
  --max-description-atoms 8 --max-operation-atoms 256 \
  --description-atom-tokens 64 --operation-atom-tokens 128 \
  --max-tokens 24576 --dtype bfloat16 --attn-implementation sdpa \
  --device cuda:0 --shard-count 1 --shard-index 0 --on-invalid error

python scripts/prepare_feature_cache.py \
  --extracted "$WORK/extracted" --output "$WORK/features"
```

The example uses a user-supplied checkpoint without snapshot verification.
For a pinned checkpoint, use [snapshot validation](code/experiments/audit_model_snapshot.py)
instead. The cache conversion makes no additional model calls.

### 3. Fit and evaluate

```bash
python code/experiments/evaluate_multisource_gold_latenttriad.py \
  --backbone custom --feature-root "$WORK/features" \
  --support-dir "$WORK/support" --latent-components 32 \
  --output-dir "$WORK/fitted"
```

The encoders use training inputs only. Final heads use training and development
features. The evaluator writes the fitted model, held-out predictions and metrics
to a new local output directory. Only load trusted joblib files.

The [training code](code/src/latenttriad_training_utils.py) uses seeded grouped
splits and solver settings. Large projections use seeded randomized SVD.
These operations fit representations to the supplied inputs; they do not
generate training examples or substitute scores for model predictions.
