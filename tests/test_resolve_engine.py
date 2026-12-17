"""resolve_engine: engine "auto" picks the vertical engine on the S3 for 2D and 1D headers alike."""
import pytest

from compiler_core.chip.measure import VERTICAL_MARKS, resolve_engine


@pytest.mark.parametrize("mark", VERTICAL_MARKS)
def test_auto_finds_every_vertical_mark(tmp_path, mark):
    header = tmp_path / "model_symbex.h"
    header.write_text(f"/* header */\n#if defined(SYMBEX_BOOL_VERTICAL)\n  {mark}(...);\n#endif\n")
    assert resolve_engine("auto", "s3", str(header)) == "vertical"
    assert resolve_engine("auto", "esp32", str(header)) == "standard"


def test_auto_without_vertical_and_explicit_engine(tmp_path):
    header = tmp_path / "model_symbex.h"
    header.write_text("/* standard only */\n")
    assert resolve_engine("auto", "s3", str(header)) == "standard"
    assert resolve_engine("vertical_compact", "esp32", str(header)) == "vertical_compact"
