# Halo Security PR Reviewer

An open-weight model reads a pull-request diff and returns line-grounded security findings or an empty list. A useful reviewer has to do both well. In our first supervised run, it produced valid JSON on every example but returned an empty list on 61 of 65 buggy PRs.

We built a verifier that checks the explanation behind each finding, trained a reviewer against it, and ported the training and checkpoint logic to native Halo. At deployment the student reviews the diff on its own. Frontier judges supply training rewards and independent evaluation.

## RUN-013 · What the reviewer learned in the pilot

On 20 audited development PRs, Qwen2.5-Coder-7B improved from 4 to 9 gold passes over 50 GRPO steps. At step 50, the grounding check accepted 12 reviews and the gold rubric accepted 9. That gap motivated the three-arm experiment with a semantic training judge. The right panel shows how the reward treats common review outcomes.

![Development pilot and verifier reward values](docs/assets/run013_gain_and_calibration.png)

## Results on 100 held-out PRs

| Qwen2.5-Coder-7B | Base | After 80 GRPO steps |
|---|---:|---:|
| Strict output format | 78/100 | 99/100 |
| Correct abstentions on clean PRs | 22/35 | 31/35 |
| Buggy PRs passing the gold rubric | 9/65 | 9/65 |
| Overall gold passes | 31/100 | 40/100 |

All three training arms reached these counts. The nine additional gold passes came from cleaner abstention decisions. Detecting bugs across unseen CWE families remains the open research question.

![Base and three training arms on the frozen holdout](docs/assets/run015_holdout_4model.png)

## RUN-016 · Transferring the training loop to two model families

We ran 20 Explicit GR steps per model on an A100-80GB using live Modal verification. Each model was evaluated on 20 audited development PRs, including seven clean PRs.

| Student | Valid format, step 0 → 20 | Cross-family gold, step 0 → 20 | Clean abstentions at step 20 |
|---|---:|---:|---:|
| Ministral-8B-Instruct-2410 | 20/20 → 20/20 | 2/20 → 0/20 | 0/7 |
| gpt-oss-20b | 19/20 → 19/20 | 8/20 → 8/20 | 6/7 |

Ministral produced valid output on every example, yet flagged all seven clean PRs. That observation motivates testing cold-start supervision before further RL. For gpt-oss, handling Harmony output raised step-zero format validity from 0% to 95% **before training**. Gold then stayed flat across the 20 steps. The two runs used different cross-family gold judges (gpt-oss-120b for Ministral and Nemotron for gpt-oss), so the clearest comparison is each model against its own starting point.

![RUN-016 format, gold pass and gradient norms across the partner runs](docs/assets/run016_partner_transfer.png)

## How to verify the results

The table and chart report RUN-015 on a frozen private split. The [evaluation code](scripts/eval_v3_holdout.py) shows the split hash check, per-PR scoring and aggregation. The clean and buggy counts sum to the overall gold score in each column. Regrading individual PRs requires the original evaluation data, predictions and reference labels.

The [GPU report](evidence/run018-report.json) records the success payload printed by RUN-018. The public notebook lets a reader independently test checkpoint recovery with synthetic inputs. Its verifier checks the per-step traces and compares the actual checkpoint tensors and optimizer, scheduler and RNG states. The offline tests exercise implementation behavior separately from these training runs.

## Engineering evidence

- **Reward design.** A deterministic first stage checks output structure and line grounding. A separate model grades the diagnosis and proposed fix. The rubric rejected a fabricated mechanism that the earlier keyword scorer had credited. [Verifier](verifier_v3.py) · [Judge rubric](prompts/verifier_v3_judge.txt)
- **Partner integration.** A live Modal worker matched the local verifier on five cases and rejected both requests containing forbidden reference fields. A 20-step transfer run exercised two additional student families and a free cross-family OpenRouter fallback. [Worker](modal_app/gate1_verifier.py) · [Transfer results](docs/study.md#partner-transfer)
- **Checkpoint recovery.** Native Halo resumed a single-GPU run from step 5. The split run matched an uninterrupted control through step 10 across training traces, adapters, optimizer, scheduler, and RNG state. [Reported result](evidence/run018-report.json) · [Runnable notebook](notebooks/halo_10step_gpu_smoke.ipynb)

## Experiment notebooks

The historical notebooks document the original training and evaluation workflows. Execution requires the private research checkout and inputs listed in each notebook. The checkpoint smoke generates its own synthetic inputs.

| Run | Notebook |
|---|---|
| RUN-002 / RUN-003 | [Prompt-matched base evaluation](notebooks/eval_prompt_matched_baseline_colab_l4.ipynb) |
| Early SFT | [Supervised training pilot](notebooks/admission_pilot.ipynb) |
| Early SFT | [Corrective-prompt development evaluation](notebooks/admission_corrective_inference.ipynb) |
| Early SFT | [Frozen holdout protocol](notebooks/admission_final_holdout.ipynb) |
| RUN-013 | [50-step Qwen pilot comparing vanilla GRPO and Explicit GR](notebooks/task3_l4_falsification_pilot.ipynb) |
| RUN-014 and RUN-015 | [Three-arm ablation and frozen 100-PR holdout evaluation](notebooks/task4_thesis_and_holdout_a100.ipynb) |
| RUN-016 | [Ministral and gpt-oss partner transfer](notebooks/task6_multipartner_transfer.ipynb) |
| RUN-018 | [Single-GPU checkpoint recovery](notebooks/halo_10step_gpu_smoke.ipynb) |

## Implementation and validation

The [early SFT trainer](scripts/train_sft_trl_fallback.py) and [original scoring implementation](scripts/verifier.py) document the baseline. The [holdout lock manifest](notebooks/admission_final_holdout.lock.json) records the historical prompt, dataset and adapter hashes. The [RUN-004 aggregate report](evidence/run004-calibration.json) contains counters extracted from the saved live calibration artifact for 28 audited development cases.

The [native Halo launcher](scripts/train_halo.py) installs the [checkpoint recovery](scripts/halo_checkpoint.py) and [multi-objective GRPO](scripts/halo_grpo.py) implementations. Their [checkpoint tests](tests/test_halo_checkpoint.py) and [gradient tests](tests/test_halo_grpo.py) use small fixtures. The [Modal parity probe](scripts/smoke_modal_gate1.py) exercises a separately deployed verifier.

## Reproduce a check

From the repository root, use Python 3.11+ with PyTorch, datasets and pytest installed. The offline suite covers verifier behavior, holdout scoring on synthetic inputs, gradient updates, and checkpoint recovery.

```sh
python -m pytest -q tests
```

For the GPU recovery check, upload the notebook to consumer Colab and run its four code cells in order. Use Python 3.12, CUDA PyTorch 2.11 and one BF16-capable GPU with at least 20 GiB VRAM. No API credentials are required. The notebook stages the public pinned model, generates its synthetic fixture, runs the split and control schedules, and writes the verification report to Drive. Disconnect the runtime after saving the report.

[Research narrative, experimental controls and limitations](docs/study.md) · [License](LICENSE)
