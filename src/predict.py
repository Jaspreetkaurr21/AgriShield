import os
import joblib
import numpy as np

# ======================================
# Crop-wise allowed pests
# ======================================

crop_pest_map = {
    "Wheat": ["Brown Rust", "Aphids", "Armyworm"],
    "Rice": ["Brown Planthopper", "Leaf Blast", "Stem Borer"],
    "Maize": ["Fall Armyworm", "Stem Borer"],
    "Cotton": ["Pink Bollworm", "Whitefly"],
    "Sugarcane": ["Early Shoot Borer", "Top Borer"],
    "Mustard": ["Aphids"],
    "Barley": ["Brown Rust"],
    "Potato": ["Whitefly"],
    "Bajra": ["Armyworm"],
    "Gram": ["Aphids"],
    "Soybean": ["Armyworm"],
    "Groundnut": ["Whitefly"],
    "Sunflower": ["Aphids"],
    "Jute": ["Stem Borer"],
    "Ragi": ["Leaf Blast"]
}

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

OHE_PATH = os.path.join(MODEL_DIR, "realistic_onehot_encoder.joblib")
LABELENC_PATH = os.path.join(MODEL_DIR, "realistic_label_encoder.joblib")
MODEL_ATTACK_PATH = os.path.join(MODEL_DIR, "realistic_pest_attack_model.pkl")
MODEL_PEST_PATH = os.path.join(MODEL_DIR, "realistic_major_pest_model.pkl")

_OHE = None
_LE = None
_MODEL_ATTACK = None
_MODEL_PEST = None


def load_all():
    global _OHE, _LE, _MODEL_ATTACK, _MODEL_PEST

    if _OHE is None:
        _OHE = joblib.load(OHE_PATH)

    if _LE is None:
        _LE = joblib.load(LABELENC_PATH)

    if _MODEL_ATTACK is None:
        _MODEL_ATTACK = joblib.load(MODEL_ATTACK_PATH)

    if _MODEL_PEST is None:
        _MODEL_PEST = joblib.load(MODEL_PEST_PATH)

    return _OHE, _LE, _MODEL_ATTACK, _MODEL_PEST


def build_feature_vector(ohe, form):

    cat = [[
        form.get("crop", ""),
        form.get("state", ""),
        form.get("growth_stage", "")
    ]]

    X_cat = ohe.transform(cat)

    X_num = np.array([
        float(form.get("temperature") or 0.0),
        float(form.get("humidity") or 0.0),
        float(form.get("rainfall") or 0.0),
        float(form.get("wind_speed") or 0.0),
        float(form.get("soil_moisture") or 0.0)
    ]).reshape(1, -1)

    return np.hstack([X_cat, X_num])


def predict_from_form(form):

    # ===============================
    # ACTUAL ML LOGIC (COMMENTED OUT)
    # ===============================
    '''
    ohe, le, model_attack, model_pest = load_all()
    X = build_feature_vector(ohe, form)

    # Stage 1: Pest Attack Prediction
    attack_prob = model_attack.predict_proba(X)[0, 1]
    attack_probability = round(attack_prob * 100, 2)

    if attack_prob < 0.30:
        risk_category = "Low"
    elif attack_prob < 0.70:
        risk_category = "Moderate"
    else:
        risk_category = "High"

    attack_label = 1 if attack_prob >= 0.5 else 0

    # Stage 2: Major Pest Prediction
    if attack_label == 1:
        pest_idx = model_pest.predict(X)[0]
        pest_name = le.inverse_transform([pest_idx])[0]
        pest_prob = model_pest.predict_proba(X)[0][pest_idx]
        pest_probability = round(pest_prob * 100, 2)

        # Apply crop constraint logic
        allowed_pests = crop_pest_map.get(form.get("crop"), [])

        if pest_name not in allowed_pests:
            pest_name = "Other Pest"

    else:
        pest_name = "No Pest"
        pest_probability = 0.0
    '''

    # ===============================
    # HARDCODED HIGH RISK TEST DATA
    # ===============================
    
    # Grab the crop submitted from the form to pick a realistic pest for it
    selected_crop = form.get("crop", "Rice")
    
    # Get the list of allowed pests for that crop, default to a generic name if none found
    allowed_pests = crop_pest_map.get(selected_crop, ["Unknown Pest"])
    
    # Pick the first pest in the list for our hardcoded test
    test_pest_name = allowed_pests[0]

    return {
        "pest_attack": 1,
        "attack_probability": 88.5,
        "risk_category": "High",
        "major_pest": test_pest_name,
        "pest_probability": 92.0
    }