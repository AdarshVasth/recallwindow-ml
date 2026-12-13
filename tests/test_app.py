from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_scenario_and_rehearsal_controls():
    a=AppTest.from_file(Path(__file__).resolve().parents[1]/'app.py',default_timeout=30).run()
    assert not a.exception and a.dataframe[0].value.shape==(2,4)
    a.slider[1].set_value(0).run();before=a.info[0].value
    a.slider[1].set_value(10).run()
    assert not a.exception and before!=a.info[0].value
    a.text_input[0].set_value('Explain a SQL join').run()
    assert not a.exception and any('Explain a SQL join' in e.value for e in a.markdown)
    a.slider[0].set_value(1.).run();a.slider[2].set_value(.9).run()
    assert not a.exception and a.dataframe[0].value.shape==(2,4)
