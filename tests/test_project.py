from streamlit.testing.v1 import AppTest
from src.preprocessing import ROOT, clean_prefix
from src.prediction import load_model, predict

tx = dict(amt=50.0, category="grocery_pos", trans_date_trans_time="2020-06-21 14:00", dob="1980-01-01",
          city_pop=50000, lat=40.0, long=-90.0, merch_lat=40.3, merch_long=-90.3)
m = load_model()
print("prediction", predict(m, tx))
for bad in ({"amt": -1}, {"lat": 200}, {"city_pop": 0}, {"dob": "2030-01-01"}):
    try:
        predict(m, {**tx, **bad}); raise AssertionError(bad)
    except ValueError as e:
        print("rejected:", e)
(ROOT / "dataset/_t.csv").write_text("a,b\n1,2\n1,2,3\n")
assert clean_prefix(ROOT / "dataset/_t.csv") == (1, True)
(ROOT / "dataset/_t.csv").unlink()
at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=200).run()
for page in ["Overview", "Fraud detection", "Model comparison", "Analytics", "About"]:
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception and not at.error, (page, at.exception, at.error)
    if page == "Fraud detection":
        at.button[0].click().run(); assert at.success or at.error
    print("page ok:", page)
