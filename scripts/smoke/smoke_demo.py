"""Click through the demo's guided tour headlessly against the real index and LLM.

Needs GROQ_API_KEY and the index (python ingest.py). Prints each live answer next to the
reference answer from the evaluation set. Usage: python -m scripts.smoke.smoke_demo
"""

from dotenv import load_dotenv
from streamlit.testing.v1 import AppTest

load_dotenv()
app = AppTest.from_file("demo/app.py", default_timeout=240).run()
assert not app.exception, app.exception
print("header:", [(m.label, m.value) for m in app.metric])
for step in range(4):
    app.button[step].click().run()
    assert not app.exception, app.exception
    tour = app.tabs[0]
    answers = [
        m.value
        for m in tour.markdown
        if not m.value.startswith((">", "Four", "**", "1.", "2.", "3.", "4.", "5."))
    ]
    print(f"\nstep {step + 1}: {answers[-1] if answers else '(no answer)'}")
    print("  " + " | ".join(box.value for box in tour.info))
    assert not app.error, [e.value for e in app.error]
