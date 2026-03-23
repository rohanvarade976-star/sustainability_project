# utils/score_engine.py
import numpy as np

MATERIAL_ECO = {
    "Biodegradable":95,"Bamboo":92,"Hemp":90,"Organic Cotton":88,
    "Recycled Plastic":82,"Recycled Steel":80,"Bioplastic":78,
    "Natural Rubber":75,"Wood":73,"Cork":72,"Ceramic":65,
    "Glass":62,"Stainless Steel":60,"Cotton":58,"Paper":55,
    "Steel":50,"Aluminum":45,"Metal":45,"Alloy":40,"Silicone":38,
    "Composite":30,"Rubber":28,"Polymer":22,"Nylon":18,
    "Polyethylene":12,"Plastic":10,"Titanium":35,"Concrete":15,
}
PACKAGING_ECO = {
    "Zero Waste":98,"Compostable":92,"Biodegradable":88,"Refillable":85,
    "Minimal":82,"Recycled Paper":78,"Recycled Cardboard":75,"Paper Bag":70,
    "Cardboard":65,"Glass Jar":60,"Bulk":55,"Metal Can":50,"Tin":48,
    "Wooden Crate":45,"Bubble Wrap":15,"Foam":10,"Plastic Film":12,
    "Plastic Wrap":8,"Plastic":8,"Mixed":20,
}
CERT_BONUS = {
    "None":0,"ISO14001":8,"ISO9001":3,"REACH":5,"RoHS":4,
    "Organic":12,"FairTrade":10,"EcoLabel":12,"Vegan":6,
    "Cruelty-Free":5,"LEED":15,"Cradle2Cradle":18,"GRS":10,
    "B-Corp":15,"Carbon-Neutral":20,"FSC":12,
}
TRANSPORT_ECO = {
    "Electric Vehicle":95,"Rail":80,"Sea":55,"Road":40,"Air":10,"Pipeline":60,
}

def compute_score(p: dict) -> tuple:
    m = MATERIAL_ECO.get(p.get("material_type",""), 40)
    k = PACKAGING_ECO.get(p.get("packaging_type",""), 40)
    c = CERT_BONUS.get(p.get("certification","None"), 0)
    t = TRANSPORT_ECO.get(p.get("transport_mode","Road"), 40)

    cn  = max(0, 1 - p.get("carbon_emission_kg",0) / 500)
    en  = max(0, 1 - p.get("energy_use_kwh",0) / 2000)
    wn  = max(0, 1 - p.get("water_use_liters",0) / 1000)
    tn  = max(0, 1 - p.get("transport_dist_km",0) / 30000)
    wst = max(0, 1 - p.get("waste_generated_kg",0) / 200)
    ln  = min(1,  p.get("product_lifespan_yr",1) / 50)
    rn  = p.get("recyclability_pct",0) / 100

    score = (cn*25 + rn*20 + m*0.18 + k*0.12 + en*15 + tn*10 + ln*8 + wst*7 + c*0.05)
    score = round(min(100, max(0, score * 1.1)), 2)

    if score >= 75:   label = "Highly Sustainable"
    elif score >= 55: label = "Sustainable"
    elif score >= 35: label = "Moderate"
    else:             label = "Unsustainable"

    return score, label, m, k, c, t
