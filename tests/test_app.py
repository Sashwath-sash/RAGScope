from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_loads_with_bundled_sample() -> None:
    app_path = Path(__file__).parents[1] / "app.py"

    app = AppTest.from_file(str(app_path), default_timeout=15).run()

    assert not app.exception
    assert len(app.metric) == 4
    assert len(app.button) == 1
    assert app.text_input[0].value.startswith("How does hybrid retrieval")
