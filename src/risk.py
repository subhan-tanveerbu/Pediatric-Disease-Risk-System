from .config import HIGH_RISK_DISEASES

ALIASES = {
    "pertussis": "whooping cough",
    "whooping cough": "whooping cough",
}

def normalize_label(label):
    value = " ".join(str(label).strip().lower().replace("_", " ").split())
    return ALIASES.get(value, value)

def risk_label(pathology):
    """Assignment-defined binary risk mapping; no unsupported severity tiers."""
    return "High Risk" if normalize_label(pathology) in HIGH_RISK_DISEASES else "Not High-Risk"

def high_risk_mask(labels):
    return [risk_label(x) == "High Risk" for x in labels]
