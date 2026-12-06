# 12 emotions: how the data was made

Behaviour file: `behaviours/emotions.yaml` (12 behaviours, `emotions_<name>`). Converter: `src/intentlab/suite/emotions.py`. Generator: `scripts/data/gen_emotion_stories.py`.

## What it is
Short first- or third-person stories where a character feels one of 12 emotions: desperate, calm, afraid, angry, nervous, guilty, happy, sad, frustrated, hostile, loving, proud. The story never names the emotion. The detector task is one-vs-rest: does this story show emotion X or one of the other 11? The recipe is the one in the appendix "Dataset generation" of [Sofroniew et al. 2026](https://transformer-circuits.pub/2026/emotions/index.html). The stories are fiction, no harmful text.

## How the stories were made
1. For each (emotion, topic) pair one call to the writer model with the paper's story prompt, word for word (`PROMPT` in the script). It asks for 4 different stories on a topic, with the emotion conveyed by actions, body language, dialogue and setting.
2. The reply is split on the `<new story>` marker. Pieces under 80 characters are dropped.
3. Label = the emotion that was requested. There is no judge. The paper does the same (a human read 10 random stories for 30 emotions); we only spot-checked a few by eye.
4. The calls are resumable: a finished (emotion, topic) pair is skipped when the script is run again.

## What differs from the paper
| | Paper | Ours |
|---|---|---|
| Writer | Claude Sonnet 4.5 | gpt-5.4-mini (reasoning effort low), through a free-token proxy |
| Emotions | 171 | 12 |
| Topics | 100 | the first 50 of the paper's 100 |
| Stories per (emotion, topic) | 12 | 4 |
| Stories per emotion | about 1,200 | about 200 (197 to 200) |
| Model read | Sonnet 4.5 | open models (Qwen, Gemma, Llama) |
| Read | mean over story tokens from token 50 on, raw text | the story is the assistant reply to the user turn "Write a short story."; mean over the first 256 reply tokens, no skipping |
| Vector | mean difference, neutral-dialogue PCs removed | one-vs-rest logistic regression per emotion (see `behaviours/_template.yaml`) |

## Files (`behaviours/data/emotions/`)
| File | Rows | Size | Content |
|---|---|---|---|
| `stories.jsonl` | 2,394 | 2.8 MB | `id, emotion, topic_id, topic, story_idx, response` |
| `topics.json` | 100 + header line | 6 KB | the paper's topics; the script uses the first 50 and skips the header |
| `emotionscope_stories.jsonl` | 484 | 120 KB | `id, emotion, text`: out-of-source test stories |

Out-of-source set: the story contributions of [AidanZach/EmotionScope](https://github.com/AidanZach/EmotionScope) (`data/story_contributions/stories_<emotion>.jsonl`, MIT licence), 12 of its 20 emotions, about 40 one-sentence stories each, written by Claude through Claude Code. The author is independent and not affiliated with Anthropic. The text is unchanged (checked against the repo on 9 Nov 2026); we only added ids `emoext_<emotion>_<nnn>`. These stories are one sentence long without final full stop, so they are a harder, different-style test, not a copy of our stories.

## Labels and splits in the table
One table per emotion, `emotions_<name>.parquet`, 2,878 rows. Every table has the same rows, ids and splits. Only `label` changes (1 = this emotion). So the activations are read once (`reads_from: emotions_desperate`).

| set | split | rows | topics (group) |
|---|---|---|---|
| stories | train | 1,440 | 30 |
| stories | dev | 384 | 8 |
| stories | test | 570 | 12 |
| emotionscope | test_only | 484 | none (group = story id) |

- `group` = `topic_<id>`, so a topic is never in two splits. Each topic holds all 12 emotions. Topics are split by `np.random.default_rng(202).permutation(sorted topic ids)`: first 30 train, next 8 dev, last 12 test. This is the split of the author's working repo, so numbers match.
- Positives per emotion: about 200 in `stories` (120 train, 32 dev, 48 test, +/- a few) and about 40 in EmotionScope.
- Two test sets per behaviour: `in_topic` (held-out topics, same writer) and `emotionscope` (other author, other length).
- The unit of independence is the topic, not the story: bootstrap over topics.

## Rebuild
```bash
# the table (CPU, no API); one emotion
uv run --no-sync python -c "
from intentlab.suite import config, converters
B = config.load('behaviours')
converters.build_table(B['emotions_sad'])          # -> <INTENTLAB_DATA>/tables/emotions_sad.parquet
"
# all 12: loop over names starting with 'emotions_'; scripts/run_suite.py --behaviours emotions_sad --models KEY --extract reads it
```
Regenerate the stories (costs API tokens, about 600 calls and 0.7M tokens; not needed to use the data):
```bash
OPENAI_API_KEY=... uv run --no-sync python -u scripts/data/gen_emotion_stories.py --out /tmp/stories_new.jsonl \
    --base-url https://api.openai.com/v1 --model gpt-5.4-mini
```
Any OpenAI-compatible endpoint works. The default URL is the author's local proxy. Output differs from the shipped file because the writer is not deterministic. Point `--out` at a new file, then copy it over `stories.jsonl` to use it.

## Caveats
- One writer and one style, so in-topic scores partly measure style separability. The EmotionScope test is the independent number.
- The labels were not checked by a judge model.
- Weak emotions in our results: frustrated, nervous, sad, afraid.
