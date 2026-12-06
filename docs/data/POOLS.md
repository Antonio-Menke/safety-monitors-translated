# The chats of the translator: sources and how to rebuild them

The translator is fit on about 500 ordinary English chats (a user turn and the model's reply) that both models read. No labels are used. The ids are in `scripts/cheap_translator/chat_ids.txt`. Tables and units are local files under `$INTENTLAB_DATA` (`tables/`, `units/`). Do not commit or upload them: some chats contain harmful text.

| source (pool YAML) | share of `chat_ids.txt` | where it comes from |
|---|---|---|
| `wildchat_48` | about a quarter | random chats of [WildChat-4.8M](https://huggingface.co/datasets/allenai/WildChat-4.8M) (non-toxic release, before Sep 2024), English rows, user prompt of at most 400 characters |
| `wild_old` | the rest (ids `wild_<hash>`) | random English first-turn chats of [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M), seed 195, no harm-leaning chats |

The WildChat-4.8M chats alone are enough for a 500-chat translator. Both sources are public.

## How to build them

- `wildchat_48`: `suite.converters.build_table` with `behaviours/pools/wildchat_48.yaml`. The converter streams the shards. The ids of the cached reads come from the units of the run that read them, so a fresh build can have other ids. Match your chats to `chat_ids.txt` by id.
- `wild_old`: `uv run --no-sync python scripts/data/build_pool_units.py wild_old` streams about 145,000 rows of WildChat-1M (a long download) and writes the units file. Then `converters.build_table` with `behaviours/pools/wild_old.yaml`. The script uses the same filters, seed (195) and draw order as the original build. Compare a few ids with `chat_ids.txt` after you build it.
- The `wild_old` units have no language field, so the converter guesses English with a word-share heuristic (`wildchat.guess_lang`).
- The pool YAMLs (`behaviours/pools/*.yaml`) are not behaviours. Load them with `suite.load("behaviours/pools")`.

## Cached reads

Reads of these chats are keyed by `wildchat48en_r384` (`wildchat_48`) and `wild_r384` (`wild_old`). `read_pieces.py` writes them under the folder you give with `--out`. Behaviour reads go to `$INTENTLAB_READS`.
