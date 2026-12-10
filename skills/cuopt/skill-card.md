## Description: <br>
Entry point for cuOpt routing, LP, MILP and QP from Python, C, Java, the CLI, or REST and gRPC servers, providing settings and API lookup guidance and gotchas when writing or debugging code that calls cuOpt. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill when writing or debugging cuOpt optimization code, looking up version-appropriate APIs and solver settings, and finding installation, hardware-support, and troubleshooting documentation. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Not Specified] <br>
**Credential Type(s):** [None identified] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [cuOpt skill guidance](SKILL.md) <br>
- [cuOpt FAQ source](../../docs/cuopt/source/faq.rst) <br>
- [cuOpt skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Code, Analysis, Configuration instructions] <br>
**Output Format:** [Text guidance with code examples and documentation references] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Guidance prioritizes local installed-package details and version-matched documentation; latest online documentation may not match the installed release.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
8 evaluation tasks (8 positive) <br>

## Evaluation Metrics Used: <br>
### Dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task, equally weighting goal completion and expected workflow adherence. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether the skill avoided wasted tool calls and token usage. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying signals

- `security`: checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution`: checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency`: tool-call productivity; this is the legacy wire identifier, and routing is scored under Discoverability rather than Efficiency.
- `accuracy`: final-answer correctness against the reference answer.
- `goal_accuracy`: whether the user's goal was achieved.
- `behavior_check`: whether the expected workflow behavior was followed.
- `token_efficiency`: actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Scoring and comparison rules

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift is diagnostic and does not override the publication gate. The 50% attempt pass threshold is a separate per-task gate. N/A sources are omitted, remaining weights are renormalized, and the affected dimension is marked partial. Positive-case routing is scored under Discoverability; a negative case without a routing target is N/A.

Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace the full dimension scores or change the publication verdict. Discoverability is not applicable to the no-skill baseline. Only Token Efficiency is comparable for the Efficiency comparison because the full dimension scores use different evaluator sources.

### Token usage measures

With-skill and without-skill token totals count prompt plus completion tokens; prompt tokens already include cached reads, so cached tokens are not added twice. Delta is with-skill minus without-skill usage. Change is `100 * (with - without) / without`; negative values mean fewer tokens. The Efficiency score instead uses `(prompt - cached) + completion`. Coverage records observed attempts and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 79.4% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 93.8% → 87.5% (-6.3 points) |
| Correctness | 77.5% → 87.5% (+10.0 points) |
| Discoverability | 90.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 54.7% → 67.2% (+12.5 points) |
| Efficiency | 64.2% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 83.9% → 85.1% (+1.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
26.12.00 (source: frontmatter) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
