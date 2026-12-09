"""Compatibility shim: exposes orchelio_daemon.extract under the module name `answer_extraction`,
which `test_answer_extraction_ported.py` imports."""

from orchelio_daemon.extract import (  # noqa: F401
    MCZeroShot,
    extract_cls_yes_no,
    extract_code_block,
    extract_gen_number,
    parse_choices_cell,
)
