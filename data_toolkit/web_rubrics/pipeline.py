"""Construct task-specific messages for an OpenAI-compatible chat function."""

import base64
import json
import mimetypes
from pathlib import Path

from .prompts import html_edit, screenshot_to_html, text_to_html
from .scoring import parse_object, parse_rubrics, weighted_score

TEMPLATES = {
    "html_edit": html_edit,
    "screenshot_to_html": screenshot_to_html,
    "text_to_html": text_to_html,
}
JUDGE_FORMAT = (
    "\nCopy each question verbatim, including its section and dimension. "
    "Return every question exactly once, with a binary score and a brief reason. "
    "Do not use ellipses or add questions."
)


def _text(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected a non-empty string for {key}")
    return value


def _html(row, key, base_dir):
    if key + "_path" in row:
        if key in row:
            raise ValueError(f"Supply either {key} or {key}_path")
        value = (base_dir / _text(row, key + "_path")).read_text(encoding="utf-8")
        return _text({key: value}, key)
    return _text(row, key)


def _image(path):
    mime = mimetypes.guess_type(path.name)[0]
    if mime not in {"image/png", "image/jpeg", "image/webp"}:
        raise ValueError(f"Expected a PNG, JPEG or WebP screenshot: {path.name}")
    data = path.read_bytes()
    if not data:
        raise ValueError(f"Empty screenshot: {path.name}")
    encoded = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}


def _request(complete, prompt, images):
    content = [{"type": "text", "text": prompt}, *images]
    return complete([{"role": "user", "content": content}])


def _source(row, base_dir):
    task = _text(row, "task")
    if task == "html_edit":
        args = {"instruction": _text(row, "instruction"), "code": _html(row, "src_code", base_dir)}
        images = [_image(base_dir / _text(row, "src_img"))]
    elif task == "screenshot_to_html":
        args = {"prompt": screenshot_to_html.DEFAULT_PROMPT}
        images = [_image(base_dir / _text(row, "input_image"))]
    elif task == "text_to_html":
        args = {"prompt": _text(row, "prompt")}
        images = []
    else:
        raise ValueError(f"Unknown task {task!r}. Choose from {', '.join(TEMPLATES)}")
    return TEMPLATES[task], args, images


def _generate(complete, templates, args, images):
    code = _request(complete, templates.CODE_RUBRICS.format(**args), images)
    code_rubrics = parse_rubrics(code)
    vision = _request(complete, templates.VISION_RUBRICS.format(**args), images)
    return {"code_rubrics": code_rubrics, "vision_rubrics": parse_rubrics(vision)}


def generate_rubrics(row, complete, *, base_dir=Path(".")):
    """Synthesize two rubrics from the original task without reading the candidate."""
    return _generate(complete, *_source(row, Path(base_dir)))


def evaluate(row, complete, *, rubrics=None, base_dir=Path(".")):
    """Judge a candidate, optionally reusing rubrics from generate_rubrics()."""
    base_dir = Path(base_dir)
    templates, args, reference = _source(row, base_dir)
    editing = row["task"] == "html_edit"
    candidate = _html(row, "dst_code" if editing else "code", base_dir)
    rendered = _image(base_dir / _text(row, "dst_img" if editing else "image"))

    if rubrics is None:
        rubrics = _generate(complete, templates, args, reference)
    else:
        rubrics = {k: parse_rubrics(rubrics[k]) for k in ("code_rubrics", "vision_rubrics")}

    # Only screenshot reconstruction uses the reference image for the code judge.
    code_args = {**args, "new_code" if editing else "code": candidate}
    vision_args = {"instruction": args["instruction"]} if editing else args
    result = dict(rubrics)
    for name, template, fields, images in (
        ("code", templates.CODE_JUDGE, code_args, [] if editing else reference),
        ("vision", templates.VISION_JUDGE, vision_args, [*reference, rendered]),
    ):
        rubric = rubrics[name + "_rubrics"]
        prompt = template.format(**fields, rubrics_json=json.dumps(rubric, ensure_ascii=False))
        judgement = parse_object(_request(complete, prompt + JUDGE_FORMAT, images))
        result[name + "_judgement"] = judgement
        result[name + "_score"] = weighted_score(rubric, judgement)
    return result
