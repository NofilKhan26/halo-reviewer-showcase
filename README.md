# Halo Security PR Reviewer

The open-weight student reviews a pull-request diff on its own. **Pure-LLM deployment uses 0 SAST wrappers and makes 0 inference API calls.** Each completion contains a `<think>...</think>` block followed by a JSON array. A clean review returns `[]` after the block. Each finding has exactly six keys, as in this illustrative completion:

```text
<think>The added line hashes a password with MD5.</think>
[{"file":"auth.py","line_start":10,"line_end":10,"cwe":"CWE-328","root_cause":"The password is stored using unsalted MD5.","fix":"Use a salted password hashing function such as Argon2id."}]
```

**Why train a verifier?** Under the same corrective prompt, base Qwen3-4B returned `[]` on 15/65 buggy PRs (RUN-002) and the SFT model did so on 61/65 (RUN-001). The base scored 24.29% recall under the v2.0 heuristic (17/70 labeled bugs). Manual review confirmed a correct diagnosis on 0/65 buggy PRs after SFT. The empty-review counts provide the direct comparison across models.

On `v1-eval-0005`, the old verifier credited a fabricated “scrypt timing attack” on an MD5 password-hashing change. Gate 2 scored that diagnosis −0.75 despite the line match. The revised reward floor also puts malformed output below an empty review on a buggy PR (`-1.25 < -1.0`).

```mermaid
flowchart TD
    A["Student training rollouts"] --> B["Modal Gate 1: format and line grounding"]
    B -->|"Eligible finding"| C["Gate2Cache"]
    C -->|"Cache miss"| D["Cross-family Gate 2: semantic rubric"]
    D -->|"Store verdict"| C
    B --> E["RLR3-masked MO-GRPO advantages"]
    C -->|"Semantic verdict"| E
    E --> F["Explicit GR update: FP32 LoRA finite-difference HVP, kl_beta=0.0"]
```

The diagram shows the full training arm. Independent gold evaluation uses a separate judge family.

## RUN-013 · What the reviewer learned in the pilot

On 20 audited development PRs, Qwen2.5-Coder-7B improved from 4 to 9 gold passes over 50 GRPO steps. At step 50, the grounding check accepted 12 reviews and the gold rubric accepted 9. That gap motivated the three-arm experiment with a semantic training judge. The right panel shows how the reward treats common review outcomes.

![Development pilot and verifier reward values](docs/assets/run013_gain_and_calibration.png)

## RUN-015 · Results on 100 held-out PRs

RUN-014/015 maintained three distinct model families: Qwen for the student, `gemini-3.8-flash` for the in-loop semantic judge in the full-verifier arms, and `groq:openai/gpt-oss-120b` for independent gold evaluation of all four checkpoints.

| Qwen2.5-Coder-7B checkpoint | Strict format | Clean abstention | Buggy PR gold | Overall gold | Hallucinated mechanism on buggy PRs |
|---|---:|---:|---:|---:|---:|
| Base | 78/100 | 22/35 | 9/65 | 31/100 | 3/65 (4.62%) |
| `vanilla-proxy`, step 80 | 99/100 | 31/35 | 9/65 | 40/100 | 3/65 (4.62%) |
| `vanilla-v3`, step 80 | 99/100 | 31/35 | 9/65 | 40/100 | 2/65 (3.08%) |
| `explicit-gr-v3`, step 80 | 99/100 | 31/35 | 9/65 | 40/100 | 4/65 (6.15%) |

All nine additional gold passes came from correct clean abstentions. The observed hallucination difference between the base and `vanilla-v3` amounts to one buggy PR.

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

The four-checkpoint table and holdout chart report RUN-015 on a frozen private split. The [evaluation code](scripts/eval_v3_holdout.py) shows the split hash check, per-PR scoring and aggregation. The clean and buggy counts sum to the overall gold score for each checkpoint. Regrading individual PRs requires the original evaluation data, predictions and reference labels.

The [GPU report](evidence/run018-report.json) records the success payload printed by RUN-018. The public notebook lets a reader independently test checkpoint recovery with synthetic inputs. Its verifier checks the per-step traces and compares the actual checkpoint tensors and optimizer, scheduler and RNG states. The offline tests exercise implementation behavior separately from these training runs.

## Engineering evidence

- **Reward design.** A deterministic first stage checks output structure and line grounding. A separate model grades the diagnosis and proposed fix. The rubric rejected a fabricated mechanism that the earlier keyword scorer had credited. [Verifier](verifier_v3.py) · [Judge rubric](prompts/verifier_v3_judge.txt)
- **Partner integration.** A live Modal worker matched the local verifier on five cases and rejected both requests containing forbidden reference fields. A 20-step transfer run exercised two additional student families and a free cross-family OpenRouter fallback. [Worker](modal_app/gate1_verifier.py) · [Transfer results](docs/study.md#partner-transfer)
- **Checkpoint recovery.** Native Halo resumed a single-GPU run from step 5. The split run matched an uninterrupted control through step 10 across training traces, adapters, optimizer, scheduler, and RNG state. [Reported result](evidence/run018-report.json) · [Runnable notebook](notebooks/halo_10step_gpu_smoke.ipynb)

## Competition and partner roadmap

For the December 1–10 White Circle Halo Competition, the first question is whether balanced multi-CWE chain-of-thought SFT can improve the 9/65 unseen-CWE buggy recall measured in RUN-015 while retaining clean abstention. The planned training mix is at least 50% buggy PRs, drawing on CleanVul, PrimeVul paired pre/post-fix examples, and R2Vul. Development data guides recipe selection; the frozen holdout is reserved for evaluation.

RUN-018 established exact checkpoint recovery on one GPU. The proposed Nebius multi-GPU Halo GRPO work starts with implementing and verifying multi-rank Explicit GR. The plan also calls for evaluating the White Circle Policy API in Gate 2 and serving the standalone Pure-LLM student on Baseten. Partner sweeps would reuse the Modal worker and OpenRouter judge routing exercised in RUN-016, extend the Mistral and `openai/gpt-oss` experiments, and add Gemma and Nemotron student runs.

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

The [configs](configs/) preserve the historical Phase-0 gated planning manifests. The smoke notebook embeds its own copy of the offline manifest and reads `optimization_track` for native Halo flags.

The [early SFT trainer](scripts/train_sft_trl_fallback.py) and [original scoring implementation](scripts/verifier.py) document the baseline. The [holdout lock manifest](notebooks/admission_final_holdout.lock.json) records the historical prompt, dataset and adapter hashes. The [RUN-004 aggregate report](evidence/run004-calibration.json) contains counters extracted from the saved live calibration artifact for 28 audited development cases.

The [native Halo launcher](scripts/train_halo.py) installs the [checkpoint recovery](scripts/halo_checkpoint.py) and [multi-objective GRPO](scripts/halo_grpo.py) implementations. Their [checkpoint tests](tests/test_halo_checkpoint.py) and [gradient tests](tests/test_halo_grpo.py) use small fixtures. The [Modal parity probe](scripts/smoke_modal_gate1.py) exercises a separately deployed verifier.

## Reproduce a check

From the repository root, use Python 3.11+ with PyTorch, datasets and pytest installed. The offline suite covers verifier behavior, holdout scoring on synthetic inputs, gradient updates, and checkpoint recovery.

```sh
python -m pytest -q tests
```

For the GPU recovery check, upload the notebook to consumer Colab and run its four code cells in order. Use Python 3.12, CUDA PyTorch 2.11 and one BF16-capable GPU with at least 20 GiB VRAM. No API credentials are required. The notebook stages the public pinned model, generates its synthetic fixture, runs the split and control schedules, and writes the verification report to Drive. Disconnect the runtime after saving the report.

[Research narrative, experimental controls and limitations](docs/study.md) · [License](LICENSE)
