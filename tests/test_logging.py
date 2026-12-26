import subprocess
import sys

import pytest


@pytest.mark.parametrize("module", ["arena_assets.impl", "arena_assets.impl.fetch", "arena_assets.importers", "arena_assets.cli"])
def test_an_import_leaves_the_root_logger_alone(module):
    code = f"import logging; root = logging.getLogger(); root.setLevel(logging.INFO); import {module}; print(root.level, root.handlers)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split() == ["20", "[]"]


def test_a_warning_before_the_cli_set_up_its_log_is_printed_plain():
    code = "from arena_assets.utils.logging import get_logger; get_logger('fetch').warning('no %s', 'token'); get_logger('fetch').info('quiet')"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stderr == "no token\n"
