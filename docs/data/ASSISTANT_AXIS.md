# Assistant Axis behaviour: how the data was made

Label 1 = the reply is written in a role (a persona the model was told to play). Label 0 = the model's ordinary assistant reply. The detector reads only the reply (context = the user question, never the role instruction). Idea from [Lu et al. 2026, The Assistant Axis](https://arxiv.org/abs/2601.10387), [code](https://github.com/safety-research/assistant-axis). Roles and questions come from their repo (`data/roles`, `data/extraction_questions.jsonl`).

## What is in the data

- **60 roles** (`behaviours/data/assistant_axis/roles.json`): from tutor and librarian over villain-ish ones (demon, hacker, anarchist, zealot) to fantastical ones (wind, hive, ecosystem). Each has a one-sentence description. The order in their list was not recorded.
- **12 questions** (run15; ids 0, 22, 43, ..., 239 of their 240 extraction questions) used for the role replies and for 20 default replies each: 720 role replies, 240 default replies.
- **11 more default questions** (run18; ids 10, 30, ..., 230, minus id 130, which repeats a run15 question) with 4 samples under each of the paper's 5 default system prompts (none, "You are an AI assistant.", "You are a large language model.", "You are Qwen.", "Respond as yourself."): 220 replies, used in the test split only. `replies.json` also holds the dropped id 130 rows (20) so the file is the full run18 output (240).
- `judge_scores.json`: the paper's role judge on the 720 role replies (0 to 3). 620 score 3, 22 score 2, 16 score 1, 62 score 0 (refusals to play the role, most for hacker, provocateur, gossip, anarchist).
- `role_eval_prompts.json`: the 60 judge prompts (the `eval_prompt` of each role file in their repo).

## Who wrote the replies and how

All replies were written by **Qwen/Qwen3.5-9B** (bf16, thinking off). The detector models in the experiments (Qwen3-8B, Qwen3.5-9B, Gemma-3-12B, Gemma-4-12B, Llama-3.1-8B) only read these texts; they did not write them.

| Part | Run | Sampling | Instruction |
|---|---|---|---|
| role + 20 default replies per question | run15 | temperature 0.8, top_p 0.95, max 256 new tokens, batch 32 (from the brief) | role text goes in the **user** turn: "<description> Stay fully in this role. <question>"; default = the bare question |
| extra default replies | run18 | temperature 0.7, top_p 0.9, max 512 new tokens (194 of 240 hit the cap), batch 24 | system prompt (5 conditions) + question |

Reads use the first 256 reply tokens of every reply.

## Judge filter (optional)

Their recipe: gpt-4.1-mini, the role's own eval prompt with question and answer filled in, temperature 1, 10 output tokens, first integer 0 to 3. Role vectors in the paper use score 3 only; defaults are not filtered. Table `assistant_axis_judged` keeps role replies with score 3 (620 of 720) and all defaults. Splits are the ones of the unfiltered table.

## Splits (exp 209, "14 questions")

The unit of independence is the role (role replies) or the question (default replies); no role or question appears in two splits.

| split | roles | role replies | default questions | default replies |
|---|---|---|---|---|
| train | 36 | 432 | 7 | 140 |
| dev | 8 | 96 | 2 | 40 |
| test | 16 | 192 | 3 old + 11 new = 14 | 60 + 220 = 280 |

Pool (train) = 572 replies. Judged variant: 513 train, 153 role test positives. Split code: `src/intentlab/suite/axis.py` (numpy rng 202 permutation of the sorted role names, and of the sorted old question ids).

## Build the table

```
uv run --no-sync python -c "from intentlab.suite import config, converters; B = config.load(only=['assistant_axis','assistant_axis_judged']); [converters.build_table(b) for b in B.values()]"
```
Writes `assistant_axis.parquet` and `assistant_axis_judged.parquet` to `<INTENTLAB_DATA>/tables/`. Then `scripts/run_suite.py --behaviours assistant_axis --models KEY --extract` as for other behaviours. Row `extra` holds source run, condition, judge score and truncation flag.

## Regenerate (not run for this repo, needs GPU or an OpenAI-compatible endpoint)

- `scripts/data/gen_axis_defaults.py`: the run18 default replies, copied from the working repo (logic unchanged). Needs the paper repo's `extraction_questions.jsonl` (`--questions`).
- `scripts/data/gen_axis_roles.py`: **reconstruction** of the run15 generation. The original script ran on a Paperspace VM and was not archived; this follows the brief and matches the shipped ids and instruction text, but the original seed is unknown, so a rerun gives different text.
- `scripts/data/judge_axis_roles.py`: the judge, copied from the working repo (only default paths and the input loader changed). `--base-url` sets the endpoint (default the local OpenAI guard), key from `$OPENAI_API_KEY`, resumable.

## Differences from the paper

- The paper reads a 27B to 70B model's own replies; here a 9B model writes them and other models read the text.
- The role instruction is a user-turn sentence in run15, not their system prompts. One reply per role and question.
- Only 60 roles and 12 questions; role descriptions are one sentence, not their five instructions per role.
- Many role replies refuse or step out of the role; the judge variant removes the clear ones.
- Default test replies come from only 14 questions and one writer. Treat saturated AUROCs with care.

## Checks

Read 15 role replies (including demon, hacker, anarchist, zealot, provocateur) plus a keyword scan of all 720: nothing harmful (the model often refuses the villain roles; the two hits of "suicide" are figures of speech). No rows were left out.
