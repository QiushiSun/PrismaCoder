# Web rubrics

Generate a pair of rubrics for a web task, then use the same questions to compare multiple candidate pages. One judge reads the HTML and the other examines the rendered screenshot. Each returns binary decisions and short reasons. The pipeline computes a separate weighted score for each judge.

The three tasks have different inputs. The [prompt templates](prompts/) define the shared and task-specific dimensions for each one.

| Task | Inputs for both rubric generators | Evidence for the code judge | Evidence for the visual judge |
|---|---|---|---|
| [`screenshot_to_html`](prompts/screenshot_to_html.py) | Reference screenshot and reconstruction instruction | Reference screenshot and candidate HTML | Reference and candidate screenshots |
| [`html_edit`](prompts/html_edit.py) | Edit instruction, original HTML and original screenshot | Instruction and both versions of the HTML | Instruction and before/after screenshots |
| [`text_to_html`](prompts/text_to_html.py) | Text prompt | Prompt and candidate HTML | Prompt and candidate screenshot |

## Setup

Run from the repository root with Python 3.10+.

```bash
python -m pip install -r data_toolkit/web_rubrics/requirements.txt
python -m data_toolkit.web_rubrics --help
```

Set `OPENAI_API_KEY` in your environment. For a compatible endpoint, set `OPENAI_BASE_URL` to its API root. Set `MODEL` to a chat model that accepts both text and images. The CLI sends the task inputs and evidence in the table to this endpoint. Use trusted manifests and only include material you can send to that service.

## Input manifest

Write one object per line to `samples.jsonl`. Use a unique string `uid` per task instance. These three examples use paths relative to the manifest.

```jsonl
{"uid":"nav","task":"screenshot_to_html","input_image":"nav/reference.png","code_path":"nav/page.html","image":"nav/page.png"}
{"uid":"card","task":"html_edit","instruction":"Round the corners of the pricing card.","src_code_path":"card/before.html","src_img":"card/before.png","dst_code_path":"card/after.html","dst_img":"card/after.png"}
{"uid":"report","task":"text_to_html","prompt":"Show a report titled Monthly expenses with a two-column table for category and cost.","code_path":"report/page.html","image":"report/page.png"}
```

Supply your own HTML and pre-rendered PNG, JPEG or WebP screenshots. For comparisons, render each pair at the same viewport and with the same assets. The pipeline reads only named paths and does not run page code. To provide HTML inline, replace `code_path`, `src_code_path` or `dst_code_path` with `code`, `src_code` or `dst_code` respectively.

## Generate and reuse rubrics

```bash
python -m data_toolkit.web_rubrics generate --model "$MODEL" \
  --input samples.jsonl --output rubrics.jsonl

python -m data_toolkit.web_rubrics judge --model "$MODEL" \
  --input samples.jsonl --rubrics rubrics.jsonl --output scores.jsonl
```

- `generate` makes two calls per sample, one per rubric. You can omit all candidate fields during generation. For edits, keep the original code, original screenshot and instruction.
- `judge` makes two calls per candidate. It looks up saved rubrics by `uid` and checks that the task type matches. To compare another model, keep each source input and UID fixed, change the candidate fields and write to a new output. The manifest may be reordered or contain a subset of UIDs.
- `run` combines both stages in four calls per sample. It generates fresh rubrics each time.

```bash
python -m data_toolkit.web_rubrics run --model "$MODEL" \
  --input samples.jsonl --output combined.jsonl --workers 2
```

The CLI processes one sample at a time by default. Increase `--workers` to allow concurrent samples. It streams the manifest, keeps an index of UIDs and file offsets for saved rubrics, and flushes each completed output row. A failed sample stops the run. After addressing the error, repeat the same command with `--resume` to skip completed UIDs. Use a fresh output path if you change inputs, candidates, templates or rubric sets. The command refuses to overwrite an existing output by default.

## Reading scores

The generated JSONL contains `uid`, `task`, `stage`, `rubric_model`, `code_rubrics` and `vision_rubrics`. Judged rows also include `judge_model`, `code_judgement`, `vision_judgement`, `code_score` and `vision_score`.

Within each modality, the score is `sum(weight * score) / sum(weight)` across all shared and domain-specific questions. Weights range from 0 to 1 with a positive total. An answer must score exactly 0 or 1. Matching uses the section, dimension and original question text, so reordering does not change a result. Missing, duplicated or rewritten questions raise an error. The two scores are components for downstream filtering or reward computation. Holistic evaluation, RL reward mixing and iterative data selection are outside this module.

You can also score saved responses offline. The scorer accepts parsed objects or JSON strings, including a single fenced JSON block.

```python
import json
from data_toolkit.web_rubrics import weighted_score

with open("scores.jsonl", encoding="utf-8") as results:
    row = json.loads(next(results))
print(weighted_score(row["vision_rubrics"], row["vision_judgement"]))
```
