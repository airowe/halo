import jinja2

from hoops.chat import prefill_answer

TEMPLATE = "{% for m in messages %}[{{ m }}]{% endfor %}{% if add_generation_prompt %}<|start|>assistant{% endif %}"
PREFIX = " to=user<|message|>"


def render(template: str, **kwargs: object) -> str:
    return jinja2.Template(template).render(messages=["hi"], **kwargs)


def test_prefix_follows_the_generation_prompt():
    rendered = render(prefill_answer(TEMPLATE, PREFIX), add_generation_prompt=True)
    assert rendered == f"[hi]<|start|>assistant{PREFIX}"


def test_no_prefix_without_a_generation_prompt():
    assert render(prefill_answer(TEMPLATE, PREFIX), add_generation_prompt=False) == "[hi]"


def test_prefix_is_text_not_template_code():
    prefix = "{{ 'x' }}\"\n"
    assert render(prefill_answer(TEMPLATE, prefix), add_generation_prompt=True).endswith(f"assistant{prefix}")
