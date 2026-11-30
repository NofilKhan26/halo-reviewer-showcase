# From valid output to reliable review

## Finding the failure

The original Qwen3-4B supervised reviewer learned the output contract. It produced valid JSON and line references on the evaluation set, yet manual review found zero correctly diagnosed buggy PRs. Under the same corrective prompt, the base model returned empty reviews on 15 of 65 buggy PRs. After fine-tuning it did so on 61. Separately, the heuristic verifier awarded credit to a finding that named the right line but described a scrypt timing issue on an MD5 password-hashing change. Optimizing that score could reinforce the wrong explanation.

## Designing the reward

Gate 1 assigns a malformed completion a score of −1.25, below the −1.0 penalty for missing a buggy PR. Gate 2 compares the proposed CWE, root cause and fix against a reference. An invented mechanism overrides line credit. The judge agreed with the audited labels on 28 of 28 development calibration cases. That sample establishes calibration on those cases.

The training loop normalizes reward channels within each group, masks positive credit for failed essential checks and keeps LoRA gradient buffers in FP32 for finite-difference gradient regularization. RUN-008 caught `GRPOTrainer.__init__` downcasting FP32 LoRA tensors to BF16. The pilot restores and checks their precision after trainer initialization. The student, training judge and gold evaluator use distinct model families.

RUN-009 through RUN-012 explain the gap before the successful pilot. Truncation initially left the verifier with no reward variation. Qwen3-4B-Instruct-2507 then repeatedly emitted `<tool_call>` in place of the required reasoning tags. The pilot introduced a polarity-safe two-shot prompt pairing a buggy change with a clean one, tested format warmup, and pivoted to Qwen2.5-Coder-7B for RUN-013.

## Testing transfer to new vulnerability families

On 20 audited development PRs, Qwen2.5-Coder-7B reached 45% overall gold after 50 steps, up from 20%. The gap between the proxy and gold score remained 15 percentage points. This motivated a three-arm comparison of proxy-only GRPO, full-verifier GRPO and full-verifier GRPO with Explicit GR.

![Development pilot comparison](assets/run013_task3_comparison.png)

The right panel plots LoRA gradient norms before optimizer clipping. With unaveraged multi-objective advantages, the RUN-013 Explicit GR update spiked to 8.53 at step 39. The left panel shows the proxy–gold gap remained at 15 percentage points for both arms.

![Development gold and proxy calibration](assets/run013_gain_and_calibration.png)

![Eighty-step three-arm development ablation](assets/run014_3arm_ablation.png)

In the RUN-014 right panel, the dashed green line tracks the Explicit GR update after switching to averaged channel advantages bounded to [−1, 1]. Its peak was 1.273 and its mean was 0.3721. The recorded peak was about 6.7× lower than in RUN-013. Several recipe settings changed between runs, so this comparison describes the observed norms without isolating the effect of averaging.

The frozen holdout contained 35 clean and 65 buggy PRs spanning four vulnerability families disjoint from development. All three arms reached 40 gold passes. On buggy PRs the hallucinated-mechanism rate was 3/65 for the base and proxy arm, 2/65 for vanilla full-verifier training and 4/65 for Explicit GR. These small counts and tied overall scores leave the relative quality benefit of Explicit GR unresolved. The proposed next experiment compares multi-family cold-start SFT against the current recipe on development data, with the frozen holdout reserved for evaluation.

## Partner transfer

Ministral-8B retained 100% valid format but abstained on zero clean development PRs and fell from 10% to 0% overall gold. It is a candidate for cold-start training. For gpt-oss-20b, eager attention resolved an SDPA startup failure. Low reasoning effort and Harmony-aware prompt and output handling raised step-zero format validity from 0% to 95%. Across the subsequent 20 training steps, format stayed at 95% and gold at 40%. This establishes format compatibility and a baseline for future training.

![Ministral and gpt-oss development results](assets/run016_partner_transfer.png)

## Verifying Halo recovery

During the Halo v1.2.0 port, supplying `test_size: 0.0` failed argument validation before checkpoint loading. Correcting the split configuration allowed the recovery check to reach the loader. The first GPU smoke then stopped before step 1 because an offline process could not resolve the staged Hub checkpoint. The revised notebook gives every phase the same local directory and validates its tokenizer, configuration and weight shards before training.

The retry used NF4 Qwen2.5-Coder-7B, rank-16 adapters, FP32 LoRA gradients, zero KL and 16 synthetic arithmetic groups. It ran five steps, restored the checkpoint for five more, then ran ten uninterrupted steps. The verifier compared batch and gradient digests and checkpoint state, and required a nonzero update after resume. This was a trainer correctness experiment on one GPU. Distributed recovery and security-review quality require separate evaluations.

## Provenance and reproduction scope

The reviewer sources and figures come from development snapshot `4f87832`. The notebook embeds the native Halo port based on companion revision `1180980` and fetches upstream Halo `3e9564788ad5456ff25a431674734a4805a2fd3b`. Runs 013–016 supply the development, holdout and partner figures. Run 018 supplies the GPU smoke result. The [report](../evidence/run018-report.json) transcribes the JSON payload printed by the successful run. The notebook recreates the synthetic fixture from seed-independent deterministic examples. The private PR datasets and model checkpoints are outside this release, so the security-review metrics are reported aggregates.
