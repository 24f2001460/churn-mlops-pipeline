import pytest

from churn.data import DataValidationError, clean, validate


def test_clean_fixes_blank_total_charges_for_new_customers(customers):
    raw = customers.head(3).copy()
    raw.insert(0, "customerID", ["a", "b", "c"])
    raw["tenure"] = [0, 5, 7]
    raw["TotalCharges"] = [" ", "100.5", "70"]
    raw["Churn"] = ["No", "Yes", "No"]
    out = clean(raw)
    assert "customerID" not in out
    assert out["TotalCharges"].tolist() == [0.0, 100.5, 70.0]
    assert out["Churn"].tolist() == [0, 1, 0]


def test_valid_data_passes(customers):
    validate(customers)


@pytest.mark.parametrize(
    "breaks, message",
    [
        (lambda d: d.drop(columns=["Contract"]), "missing columns"),
        (lambda d: d.assign(Contract="Weekly"), "unexpected values"),
        (lambda d: d.assign(tenure=-3), "outside"),
        (lambda d: d.assign(MonthlyCharges=None), "missing"),
        (lambda d: d.assign(Churn=0), "only one class"),
        (lambda d: d.head(10), "rows"),
    ],
)
def test_bad_data_is_rejected(customers, breaks, message):
    with pytest.raises(DataValidationError, match=message):
        validate(breaks(customers))
