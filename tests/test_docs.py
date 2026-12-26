"""Every command in the setup guide and the notebook must be accepted by the command line."""
import re
import shlex

import nbformat
import pytest

from mergedet.cli import COMMANDS, parser
from mergedet.config import load_config


def commands(text):
    text = text.replace("$FLAGS", "").replace("$STAGE", "1").replace("2>&1", "")
    return re.findall(rf"^(?:.*?\s)?mergedet ((?:{'|'.join(COMMANDS)})\b[^\n|&`]*)", text, re.M)


def guide():
    return "\n".join(re.findall(r"```bash\n(.*?)```", open("docs/USER_SETUP.md").read(), re.S))


def notebook():
    book = nbformat.read("notebooks/kaggle.ipynb", as_version=4)
    nbformat.validate(book)
    return "\n".join(c.source for c in book.cells if c.cell_type == "code")


@pytest.mark.parametrize("source,least", [(guide, 14), (notebook, 5)])
def test_documented_commands_parse(source, least):
    found = commands(source())
    assert len(found) >= least, found
    for c in found:
        args = parser().parse_args(shlex.split(c, comments=True))
        load_config(args.config, args.set)


def test_documented_flags_exist():
    text = open("docs/USER_SETUP.md").read() + notebook()
    flags = set(re.findall(r"--set ([\w.]+=[\w.]+)", text))
    assert flags == {"cache.enabled=true", "train.gradient_checkpointing=true", "gates.enforce=false"}
    load_config("configs/dior.yaml", flags)


def test_notebook_python_cells_compile():
    book = nbformat.read("notebooks/kaggle.ipynb", as_version=4)
    for c in book.cells:
        if c.cell_type == "code" and not c.source.startswith("%%"):
            compile(c.source, "cell", "exec")
        assert not c.get("outputs")
