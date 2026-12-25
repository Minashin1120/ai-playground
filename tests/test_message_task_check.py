import app as app_module


def test_toggle_markdown_task_item_basic():
    src = "- [ ] first\n- [x] second\n1. [ ] ordered\n"
    assert app_module._toggle_markdown_task_item(src, 0, True) == "- [x] first\n- [x] second\n1. [ ] ordered\n"
    assert app_module._toggle_markdown_task_item(src, 1, False) == "- [ ] first\n- [ ] second\n1. [ ] ordered\n"
    assert app_module._toggle_markdown_task_item(src, 2, True) == "- [ ] first\n- [x] second\n1. [x] ordered\n"
    assert app_module._toggle_markdown_task_item(src, 3, True) is None


def test_toggle_markdown_task_item_skips_fenced_code_blocks():
    src = "```markdown\n- [ ] inside code\n```\n- [ ] real task\n"
    assert app_module._toggle_markdown_task_item(src, 0, True) == "```markdown\n- [ ] inside code\n```\n- [x] real task\n"
    assert app_module._toggle_markdown_task_item(src, 1, True) is None
