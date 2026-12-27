# Command-line reference

Options of the CUDA engine, `zeromoe`. Start with [running a model](running.md) for the usual ones.

- `zeromoe --help`: common options
- `zeromoe --help-all`: all options
- `zeromoe --help-settings`: every `graph_*` setting with its default per model
- `zeromoe bench --help`: benchmark options

An option on the command line wins over the config file. Defaults below apply when ZeroMoE [sets itself up](configuration.md); a file with a `[[gpus]]` table can have others.

## Model and machine

| Option | Meaning | Default |
| --- | --- | --- |
| `--model <path>` | GGUF file or folder | - |
| `--config <file>` | read settings from a TOML file | - |
| `--plan` | show the plan for this model and machine, then exit | |
| `-c, --ctx-size <N>` | tokens of prompt and reply together | 16,384 (4,096 without the automatic setup) |
| `--ram <GB>` | use at most this much RAM | what the model needs, as far as it is free |
| `-dev, --device <0,1>` | use only these GPUs, as `0,1` or `CUDA0,CUDA1`; the run numbers them from 0 | all that help |
| `--main-gpu <ID>` | use only this GPU | - |
| `-t, --threads <N>` | CPU threads | the CPU's threads minus a few |
| `-ub, --ubatch-size <N>` | prompt tokens per batch; smaller saves VRAM, 1 processes them one by one | by model |
| `--moe-cache-cpu-share <F>` | part of the experts missing in VRAM that the CPU computes, 0 to 1 | from the measured speeds |
| `--engram-model <file>` | DeepSeek V4.1 Engram table | found next to the model |
| `--pin-file <file>` | expert use counts that decide what starts in VRAM | the counts remembered for this model, else a shipped survey |

## Replies

| Option | Meaning | Default |
| --- | --- | --- |
| `-n, --predict <N>` | longest reply, in tokens (`--n-predict` also works) | 1,024 |
| `--temp <F>` | temperature; 0 always picks the most likely token | 0.7 |
| `--top-p <F>` | nucleus sampling | 0.90 |
| `--top-k <N>` | keep at most the N most likely tokens; 0 = off | 0 |
| `--repeat-penalty <F>` | repetition penalty; 1.0 = off | 1.0 |
| `--system-prompt <text>` | instructions for the whole conversation | none |
| `--reasoning-effort <low\|high\|max>` | GLM 5.3 Flash: how much it thinks | `max` |
| `--ignore-eos` | continue past the end token until the length limit | off |
| `--raw-prompt` | send the input to the model without the chat template; not with `--serve` | off |

## Draft models

| Option | Meaning | Default |
| --- | --- | --- |
| `-md, --spec-draft-model <path>` | draft model; naming it turns speculative decoding on | off |
| `--spec-type <none\|draft-mtp\|dflash2\|dspark>` | method | what the draft file is made for |
| `--spec-draft-n-max <N>` | tokens proposed at a time, at most 8 | 3 |
| `--spec-draft-p-min <P>` | Qwen: stop proposing below this probability | 0 (off) |
| `-devd, --spec-draft-device <ID>` | GPU of the draft, `1` or `CUDA1` | automatic |
| `-cmoed, --spec-draft-cpu-moe`, `--no-spec-draft-cpu-moe` | experts of an MTP draft on the CPU or on the GPU | from the measured speeds |

## API server

| Option | Meaning | Default |
| --- | --- | --- |
| `--serve` | serve the OpenAI Chat Completions and Anthropic Messages APIs | |
| `--host <address>` | listen here; anything but this PC needs a key | `127.0.0.1` |
| `--port <port>` | port | 8080 |
| `--api-key <key>` | key that requests must carry; also read from `ZEROMOE_API_KEY` | none |
| `--alias <name>` | model name in the API | `zeromoe` |
| `--request-timeout <s>` | seconds a request may wait and generate before error 408 | 600 |

## Two PCs

See [two PCs](running.md#two-pcs).

| Option | Meaning |
| --- | --- |
| `--cluster-serve <host:port>` | second PC: wait for the first one on this address |
| `--cluster-connect <host:port>` | first PC: connect to the second one |
| `--cluster-layer-range <LO:HI>` | run only layers LO to HI-1 |
| `--cluster-split-layer <N>` | DeepSeek V4.1, one PC: run the decode graph in two parts, to test splitting (`scripts/check_split_decode.sh`) |

`--help-all` also shows options that feed token files through a layer range. They are for tests.

## Files, logs and diagnosis

| Option | Meaning |
| --- | --- |
| `--gen-config [file]` | write a starter config (`zeromoe_config.toml` if no name is given), then exit |
| `--version` | version, commit, build type and CPU features, then exit |
| `--log-file <file>` | log to a file instead of the terminal |
| `-lv, --verbosity <0..5>` | 0-1 errors, 2 warnings, 3 normal, 5 debug, 4 everything including tensor traces (more than 5). 4 and 5 slow the engine down |
| `-v, --verbose` | log everything, like 4 |
| `--log-prompts-dir <folder>` | write each prompt's token IDs to a file |
| `--telemetry` | publish the engine's live state ([live telemetry](live-telemetry.md)) |
| `--direct-io` | read experts past the page cache; needs a model repacked with `gguf_tool pack` ([tools](../tools/README.md)), else normal reads are used |
| `--drop-pages` | remove expert data from the page cache after use |
| `--force-start` | skip the memory checks at the start; the machine can run out of RAM |
| `--trace-dir <folder>`, `--trace-layer <n>`, `--trace-pos <n>` | DeepSeek numerical traces |
| `--graph-<setting> <value>` | set one `graph_*` setting, for example `--graph-prefill-chunk 256` |

Tests with `--verbosity 5` can compare the `[TEACHER-FORCE-LOGITS]`, `[ROUTE-HIT]`, `[MOE-REQUIRED]` and `[MOE-PROMPT]` lines of two logs. Never measure speed above `--verbosity 3`.
