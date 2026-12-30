"""README/WORKED_EXAMPLES code blocks must actually run."""
import re, pathlib
def test_readme_python_blocks():
    text=pathlib.Path("README.md").read_text(encoding="utf-8")
    blocks=re.findall(r"```python\n(.*?)```",text,re.S)
    assert blocks, "README should contain python examples"
    for b in blocks:
        exec(compile(b,"README.md","exec"),{})
