"""Chat-template changes the eval needs for a model whose answers open with a channel header."""

import json


def prefill_answer(template: str, prefix: str) -> str:
    """``template`` whose generation prompt ends in ``prefix``, so the model's first token is already its answer."""
    return f"{template}{{%- if add_generation_prompt -%}}{{{{- {json.dumps(prefix)} -}}}}{{%- endif -%}}"
