from src.risk import risk_label
def test_assignment_high_risk_mapping():
    for disease in ["pneumonia","bronchiolitis","croup","whooping cough","epiglottitis","anaphylaxis"]:
        assert risk_label(disease) == "High Risk"
def test_other_is_not_high_risk_not_low_risk():
    assert risk_label("asthma") == "Not High-Risk"
