"""Parse rubric responses and align binary judgements with their weights."""

import json
import re


def _unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Repeated JSON key: {key!r}")
        obj[key] = value
    return obj


def parse_object(value):
    """Accept parsed objects, JSON strings and a single Markdown JSON block."""
    if isinstance(value, str):
        fence = re.fullmatch(
            r"`{3}(?:json)?\s*(.*?)\s*`{3}", value.strip(), re.IGNORECASE | re.DOTALL
        )
        value = json.loads(fence[1] if fence else value, object_pairs_hook=_unique_keys)
    if not isinstance(value, dict):
        raise TypeError("Expected a JSON object")
    return value


def _index(document, field):
    """Index by question within a dimension, independent of model output order."""
    values = {}
    for section in ("shared_rubrics", "domain_specific_rubrics"):
        groups = document.get(section, {})
        if not isinstance(groups, dict):
            raise TypeError(f"Expected an object in {section}")
        for dimension, items in groups.items():
            if not isinstance(items, list) or not items:
                raise ValueError(f"Expected a non-empty list in {section}.{dimension}")
            for item in items:
                if not isinstance(item, dict):
                    raise TypeError(f"Invalid item in {section}.{dimension}")
                question = item.get("question")
                if not isinstance(question, str) or not question.strip():
                    raise ValueError(f"Missing question in {section}.{dimension}")
                key = (section, dimension, question.strip())
                if key in values:
                    raise ValueError(f"Duplicate question in {section}.{dimension}")
                value = item.get(field)
                if type(value) not in (int, float) or not 0 <= value <= 1:
                    raise ValueError(f"Expected numeric {field} in [0, 1]")
                if field == "score" and value not in (0, 1):
                    raise ValueError("Expected a binary score")
                values[key] = value
    if not values:
        raise ValueError("No rubric items")
    return values


def _weights(document):
    weights = _index(document, "weight")
    if sum(weights.values()) <= 0:
        raise ValueError("Rubric weights must have a positive sum")
    return weights


def parse_rubrics(value):
    """Validate a rubric before saving it or sending it to a judge."""
    document = parse_object(value)
    _weights(document)
    return document


def weighted_score(rubrics, judgement):
    """Return sum(weight * score) / sum(weight) for one modality."""
    weights = _weights(parse_object(rubrics))
    scores = _index(parse_object(judgement), "score")
    if weights.keys() != scores.keys():
        raise ValueError(
            "Judgement must contain exactly the original rubric questions and dimensions"
        )
    return sum(weight * scores[key] for key, weight in weights.items()) / sum(weights.values())
