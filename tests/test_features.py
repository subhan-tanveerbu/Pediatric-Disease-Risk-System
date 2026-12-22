from src.features import parse_evidences, row_to_features
def test_parse_list_string():
    assert parse_evidences("['E_1', 'E_2_@_V_1']") == ["E_1","E_2_@_V_1"]
def test_derived_features():
    f=row_to_features({"AGE":4,"SEX":"F","EVIDENCES":["E_1","E_2"]}, {}, True)
    assert f["DERIVED__EVIDENCE_COUNT"] == 2
    assert f["DERIVED__SYMPTOM_COUNT"] == 2
