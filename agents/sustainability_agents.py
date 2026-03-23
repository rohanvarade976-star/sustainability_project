# ================================================================
# agents/sustainability_agents.py
# Real Agentic AI System — 3 Agents working together
# No paid API required — fully rule-based + ML powered
# ================================================================

import pandas as pd
import numpy as np
from datetime import datetime

# ── Knowledge Bases ───────────────────────────────────────────
MATERIAL_ALTERNATIVES = {
    "Plastic":      [("Bamboo", 92), ("Recycled Plastic", 82), ("Glass", 62)],
    "Polymer":      [("Bioplastic", 78), ("Natural Rubber", 75), ("Cork", 72)],
    "Composite":    [("Recycled Steel", 80), ("Bamboo", 92), ("Wood", 73)],
    "Rubber":       [("Natural Rubber", 75), ("Hemp", 90), ("Silicone", 38)],
    "Alloy":        [("Recycled Steel", 80), ("Aluminum", 45), ("Titanium", 35)],
    "Polyethylene": [("Bioplastic", 78), ("Recycled Plastic", 82), ("Glass", 62)],
    "Nylon":        [("Organic Cotton", 88), ("Hemp", 90), ("Bamboo", 92)],
    "Concrete":     [("Bamboo", 92), ("Wood", 73), ("Cork", 72)],
    "Steel":        [("Recycled Steel", 80), ("Bamboo", 92), ("Aluminum", 45)],
    "Metal":        [("Recycled Steel", 80), ("Aluminum", 45), ("Bamboo", 92)],
}

PACKAGING_ALTERNATIVES = {
    "Plastic":       ("Biodegradable packaging", 88, 30),
    "Plastic Wrap":  ("Compostable wrap", 92, 35),
    "Plastic Film":  ("Recycled Paper packaging", 78, 25),
    "Bubble Wrap":   ("Recycled Cardboard padding", 75, 32),
    "Foam":          ("Biodegradable foam", 88, 30),
    "Mixed":         ("Minimal Packaging", 82, 22),
    "Metal Can":     ("Glass Jar or Cardboard", 65, 15),
}

TRANSPORT_ALTERNATIVES = {
    "Air":      ("Rail or Sea transport", 80, 25),
    "Road":     ("Rail transport", 80, 15),
    "Sea":      ("Rail transport", 80, 10),
    "Pipeline": ("Rail transport", 80, 8),
}

CERTIFICATION_ADVICE = {
    "None":    ("ISO14001 Environmental Management", 8),
    "ISO9001": ("ISO14001 Environmental Standard", 5),
    "REACH":   ("EcoLabel Certification", 7),
    "RoHS":    ("ISO14001 + EcoLabel", 10),
}

MATERIAL_ECO_SCORES = {
    "Biodegradable":95,"Bamboo":92,"Hemp":90,"Organic Cotton":88,
    "Recycled Plastic":82,"Recycled Steel":80,"Bioplastic":78,
    "Natural Rubber":75,"Wood":73,"Cork":72,"Ceramic":65,
    "Glass":62,"Stainless Steel":60,"Cotton":58,"Paper":55,
    "Steel":50,"Aluminum":45,"Metal":45,"Alloy":40,"Silicone":38,
    "Composite":30,"Rubber":28,"Polymer":22,"Nylon":18,
    "Polyethylene":12,"Plastic":10,"Titanium":35,"Concrete":15,
}

PACKAGING_ECO_SCORES = {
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


# ================================================================
# AGENT 1 — Sustainability Analyst Agent
# Observes product data and produces a structured analysis
# ================================================================

class SustainabilityAnalystAgent:
    """
    Agent 1: Analyzes a product's environmental profile.
    Detects issues, strengths, and calculates risk level.
    """

    AGENT_NAME = "Sustainability Analyst"
    AGENT_ROLE = "Environmental impact assessment specialist"

    def __init__(self):
        self.analysis_count = 0
        self.log = []

    def analyze(self, product: dict) -> dict:
        self.analysis_count += 1
        self._log(f"Analyzing product: {product.get('product_name', 'Unknown')}")

        score    = product.get("sustainability_score", 0)
        issues   = []
        strengths = []
        warnings  = []

        # Carbon check
        carbon = product.get("carbon_emission_kg", 0)
        if carbon > 50:
            issues.append({
                "factor": "Carbon Emission",
                "severity": "CRITICAL",
                "detail": f"{carbon:.1f} kg CO2 — far above sustainable threshold (10 kg)",
                "impact_pts": -20
            })
        elif carbon > 20:
            issues.append({
                "factor": "Carbon Emission",
                "severity": "HIGH",
                "detail": f"{carbon:.1f} kg CO2 — above sustainable threshold",
                "impact_pts": -12
            })
        elif carbon > 8:
            warnings.append({
                "factor": "Carbon Emission",
                "severity": "MEDIUM",
                "detail": f"{carbon:.1f} kg CO2 — moderate level",
                "impact_pts": -5
            })
        else:
            strengths.append({
                "factor": "Carbon Emission",
                "detail": f"Low footprint at {carbon:.1f} kg CO2",
                "bonus_pts": 8
            })

        # Recyclability check
        rec = product.get("recyclability_pct", 0)
        if rec < 20:
            issues.append({
                "factor": "Recyclability",
                "severity": "CRITICAL",
                "detail": f"Only {rec:.0f}% recyclable — almost non-recyclable",
                "impact_pts": -18
            })
        elif rec < 45:
            issues.append({
                "factor": "Recyclability",
                "severity": "HIGH",
                "detail": f"{rec:.0f}% recyclability — below acceptable threshold (50%)",
                "impact_pts": -10
            })
        elif rec > 75:
            strengths.append({
                "factor": "Recyclability",
                "detail": f"Excellent recyclability at {rec:.0f}%",
                "bonus_pts": 10
            })
        else:
            strengths.append({
                "factor": "Recyclability",
                "detail": f"Acceptable recyclability at {rec:.0f}%",
                "bonus_pts": 4
            })

        # Material check
        mat_score = product.get("material_eco_score", MATERIAL_ECO_SCORES.get(product.get("material_type",""), 40))
        if mat_score < 30:
            issues.append({
                "factor": "Material Type",
                "severity": "HIGH",
                "detail": f"{product.get('material_type','')} has a low eco-score of {mat_score}/100",
                "impact_pts": -15
            })
        elif mat_score >= 75:
            strengths.append({
                "factor": "Material Type",
                "detail": f"{product.get('material_type','')} is highly eco-friendly (score: {mat_score}/100)",
                "bonus_pts": 12
            })

        # Packaging check
        pkg_score = product.get("packaging_eco_score", PACKAGING_ECO_SCORES.get(product.get("packaging_type",""), 40))
        if pkg_score < 30:
            issues.append({
                "factor": "Packaging",
                "severity": "HIGH",
                "detail": f"{product.get('packaging_type','')} packaging has low eco-score ({pkg_score}/100)",
                "impact_pts": -10
            })
        elif pkg_score >= 75:
            strengths.append({
                "factor": "Packaging",
                "detail": f"{product.get('packaging_type','')} packaging is eco-friendly ({pkg_score}/100)",
                "bonus_pts": 8
            })

        # Transport check
        dist = product.get("transport_dist_km", 0)
        tmode = product.get("transport_mode", "Road")
        t_eco = TRANSPORT_ECO.get(tmode, 40)
        if dist > 8000 and tmode == "Air":
            issues.append({
                "factor": "Transport",
                "severity": "CRITICAL",
                "detail": f"Air freight over {dist:.0f} km — highest carbon transport mode",
                "impact_pts": -18
            })
        elif dist > 5000:
            warnings.append({
                "factor": "Transport Distance",
                "severity": "MEDIUM",
                "detail": f"Long transport distance of {dist:.0f} km",
                "impact_pts": -6
            })
        if t_eco >= 75:
            strengths.append({
                "factor": "Transport Mode",
                "detail": f"{tmode} is a low-emission transport method",
                "bonus_pts": 8
            })

        # Energy check
        energy = product.get("energy_use_kwh", 0)
        if energy > 150:
            issues.append({
                "factor": "Energy Use",
                "severity": "HIGH",
                "detail": f"High energy consumption: {energy:.0f} kWh in manufacturing",
                "impact_pts": -10
            })
        elif energy < 20:
            strengths.append({
                "factor": "Energy Use",
                "detail": f"Low energy consumption: {energy:.0f} kWh",
                "bonus_pts": 6
            })

        # Waste check
        waste = product.get("waste_generated_kg", 0)
        if waste > 15:
            issues.append({
                "factor": "Waste Generation",
                "severity": "HIGH",
                "detail": f"High waste: {waste:.1f} kg generated",
                "impact_pts": -8
            })
        elif waste < 2:
            strengths.append({
                "factor": "Waste Generation",
                "detail": f"Minimal waste: only {waste:.1f} kg",
                "bonus_pts": 5
            })

        # Lifespan check
        life = product.get("product_lifespan_yr", 1)
        if life < 1:
            issues.append({
                "factor": "Product Lifespan",
                "severity": "MEDIUM",
                "detail": f"Very short lifespan of {life:.1f} years — promotes disposability",
                "impact_pts": -7
            })
        elif life > 8:
            strengths.append({
                "factor": "Product Lifespan",
                "detail": f"Long lifespan of {life:.0f} years — reduces replacement frequency",
                "bonus_pts": 7
            })

        # Risk level
        if score < 25:    risk = "CRITICAL"
        elif score < 40:  risk = "HIGH"
        elif score < 60:  risk = "MEDIUM"
        else:             risk = "LOW"

        result = {
            "agent": self.AGENT_NAME,
            "product_name": product.get("product_name", "Unknown"),
            "score": score,
            "label": product.get("sustainability_label", "Unknown"),
            "risk_level": risk,
            "issues": issues,
            "warnings": warnings,
            "strengths": strengths,
            "total_issues": len(issues),
            "total_strengths": len(strengths),
            "analysis_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        self._log(f"Analysis complete. Issues: {len(issues)}, Strengths: {len(strengths)}, Risk: {risk}")
        return result

    def _log(self, msg):
        entry = f"[{self.AGENT_NAME}] {msg}"
        self.log.append(entry)


# ================================================================
# AGENT 2 — Eco Recommendation Agent
# Uses analysis output to generate specific improvement actions
# ================================================================

class EcoRecommendationAgent:
    """
    Agent 2: Generates actionable, prioritized eco recommendations.
    Each recommendation includes impact score and projected improvement.
    """

    AGENT_NAME = "Eco Recommendation Agent"
    AGENT_ROLE = "Sustainability improvement strategist"

    def __init__(self):
        self.rec_count = 0
        self.log = []

    def recommend(self, product: dict, analysis: dict) -> dict:
        self.rec_count += 1
        self._log(f"Generating recommendations for: {product.get('product_name','Unknown')}")

        recommendations = []
        total_improvement = 0

        # Material recommendation
        mat = product.get("material_type", "")
        mat_score = product.get("material_eco_score", MATERIAL_ECO_SCORES.get(mat, 40))
        if mat in MATERIAL_ALTERNATIVES and mat_score < 70:
            alternatives = MATERIAL_ALTERNATIVES[mat]
            best_alt = max(alternatives, key=lambda x: x[1])
            improvement = min(25, (best_alt[1] - mat_score) * 0.3)
            total_improvement += improvement
            recommendations.append({
                "priority": 1,
                "category": "Material Switch",
                "action": f"Replace {mat} with {best_alt[0]}",
                "current_score": mat_score,
                "target_score": best_alt[1],
                "score_improvement": round(improvement, 1),
                "impact": "HIGH" if improvement > 15 else "MEDIUM",
                "alternatives": [{"material": a[0], "eco_score": a[1]} for a in alternatives],
                "why": f"{mat} has an eco-score of only {mat_score}/100. {best_alt[0]} scores {best_alt[1]}/100.",
                "sdg_impact": "Reduces resource depletion and pollution (SDG 12.4)"
            })

        # Packaging recommendation
        pkg = product.get("packaging_type", "")
        pkg_score = product.get("packaging_eco_score", PACKAGING_ECO_SCORES.get(pkg, 40))
        if pkg in PACKAGING_ALTERNATIVES and pkg_score < 60:
            alt_pkg, alt_score, improvement = PACKAGING_ALTERNATIVES[pkg]
            total_improvement += improvement * 0.4
            recommendations.append({
                "priority": 2,
                "category": "Packaging Upgrade",
                "action": f"Switch from {pkg} to {alt_pkg}",
                "current_score": pkg_score,
                "target_score": alt_score,
                "score_improvement": round(improvement * 0.4, 1),
                "impact": "HIGH" if improvement > 25 else "MEDIUM",
                "alternatives": [{"material": alt_pkg, "eco_score": alt_score}],
                "why": f"{pkg} packaging has eco-score of {pkg_score}/100. {alt_pkg} scores {alt_score}/100.",
                "sdg_impact": "Reduces packaging waste (SDG 12.5)"
            })

        # Transport recommendation
        tmode = product.get("transport_mode", "Road")
        dist = product.get("transport_dist_km", 0)
        if tmode in TRANSPORT_ALTERNATIVES:
            alt_mode, alt_eco, improvement = TRANSPORT_ALTERNATIVES[tmode]
            if dist > 2000 or TRANSPORT_ECO.get(tmode, 40) < 50:
                total_improvement += improvement * 0.3
                recommendations.append({
                    "priority": 3,
                    "category": "Transport Optimization",
                    "action": f"Switch from {tmode} to {alt_mode}",
                    "current_score": TRANSPORT_ECO.get(tmode, 40),
                    "target_score": alt_eco,
                    "score_improvement": round(improvement * 0.3, 1),
                    "impact": "HIGH" if tmode == "Air" else "MEDIUM",
                    "alternatives": [{"material": alt_mode, "eco_score": alt_eco}],
                    "why": f"{tmode} transport has eco-score {TRANSPORT_ECO.get(tmode,40)}/100. {alt_mode} scores {alt_eco}/100.",
                    "sdg_impact": "Cuts transport emissions (SDG 13.2)"
                })

        # Certification recommendation
        cert = product.get("certification", "None")
        if cert in CERTIFICATION_ADVICE:
            cert_name, bonus = CERTIFICATION_ADVICE[cert]
            total_improvement += bonus * 0.5
            recommendations.append({
                "priority": 4,
                "category": "Certification",
                "action": f"Obtain {cert_name} certification",
                "current_score": CERT_BONUS.get(cert, 0),
                "target_score": bonus + CERT_BONUS.get(cert, 0),
                "score_improvement": round(bonus * 0.5, 1),
                "impact": "MEDIUM",
                "alternatives": [{"material": cert_name, "eco_score": bonus + CERT_BONUS.get(cert, 0)}],
                "why": f"Certification proves environmental compliance and boosts consumer trust.",
                "sdg_impact": "Strengthens responsible production (SDG 12.6)"
            })

        # Lifespan recommendation
        life = product.get("product_lifespan_yr", 1)
        if life < 2:
            improvement = 8
            total_improvement += improvement * 0.3
            recommendations.append({
                "priority": 5,
                "category": "Design for Longevity",
                "action": "Redesign product for extended lifespan (target 5+ years)",
                "current_score": round(life * 10, 0),
                "target_score": 50,
                "score_improvement": round(improvement * 0.3, 1),
                "impact": "MEDIUM",
                "alternatives": [{"material": "Modular/Repairable Design", "eco_score": 50}],
                "why": f"Current lifespan of {life:.1f} yr promotes frequent replacement and waste.",
                "sdg_impact": "Reduces consumption and waste (SDG 12.2)"
            })

        recommendations.sort(key=lambda x: x["priority"])
        projected_score = min(100, product.get("sustainability_score", 0) + total_improvement)

        result = {
            "agent": self.AGENT_NAME,
            "product_name": product.get("product_name", "Unknown"),
            "recommendations": recommendations,
            "total_recommendations": len(recommendations),
            "estimated_total_improvement": round(total_improvement, 1),
            "projected_score": round(projected_score, 1),
            "projected_label": self._label(projected_score),
            "recommendation_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        self._log(f"Generated {len(recommendations)} recommendations. Projected score: {projected_score:.1f}")
        return result

    def _label(self, score):
        if score >= 75:   return "Highly Sustainable"
        elif score >= 55: return "Sustainable"
        elif score >= 35: return "Moderate"
        else:             return "Unsustainable"

    def _log(self, msg):
        self.log.append(f"[{self.AGENT_NAME}] {msg}")


# ================================================================
# AGENT 3 — Consumer Advisor Agent
# Final decision maker — synthesizes all agent outputs
# ================================================================

class ConsumerAdvisorAgent:
    """
    Agent 3: Final decision and advisory report.
    Synthesizes Agent 1 + Agent 2 outputs into actionable advice.
    """

    AGENT_NAME = "Consumer Advisor"
    AGENT_ROLE = "Final decision and advisory specialist"

    def __init__(self):
        self.advice_count = 0
        self.log = []

    def advise(self, product: dict, analysis: dict, recommendations: dict) -> dict:
        self.advice_count += 1
        self._log(f"Generating final advice for: {product.get('product_name','Unknown')}")

        score = analysis["score"]
        risk  = analysis["risk_level"]
        proj  = recommendations["projected_score"]

        # Buy / Avoid decision
        if score >= 75:
            decision = "BUY"
            decision_reason = "This product meets high sustainability standards."
            confidence = "HIGH"
        elif score >= 55:
            decision = "CONSIDER"
            decision_reason = "Reasonably sustainable with room for improvement."
            confidence = "HIGH"
        elif score >= 35:
            decision = "CAUTION"
            decision_reason = "Moderate sustainability — look for better alternatives."
            confidence = "MEDIUM"
        else:
            decision = "AVOID"
            decision_reason = "Unsustainable product. Strong alternatives are available."
            confidence = "HIGH"

        # Environmental impact statement
        carbon = product.get("carbon_emission_kg", 0)
        units  = product.get("units_sold", 1000)
        annual_carbon = carbon * units
        trees_needed  = round(annual_carbon / 21, 0)

        env_impact = {
            "annual_carbon_if_sold": round(annual_carbon, 1),
            "trees_to_offset": int(trees_needed),
            "water_footprint": round(product.get("water_use_liters", 0) * units, 0),
            "waste_generated": round(product.get("waste_generated_kg", 0) * units, 0),
        }

        # SDG alignment
        sdg_alignment = []
        if score >= 55:
            sdg_alignment.append({"goal": "SDG 12", "status": "Aligned", "detail": "Responsible consumption"})
        else:
            sdg_alignment.append({"goal": "SDG 12", "status": "Not Aligned", "detail": "Needs improvement"})
        if product.get("carbon_emission_kg", 99) < 10:
            sdg_alignment.append({"goal": "SDG 13", "status": "Aligned", "detail": "Low climate impact"})
        if product.get("certification", "None") != "None":
            sdg_alignment.append({"goal": "SDG 17", "status": "Aligned", "detail": "Certified partnerships"})

        # Summary
        top_rec = recommendations["recommendations"][0] if recommendations["recommendations"] else None

        result = {
            "agent": self.AGENT_NAME,
            "product_name": product.get("product_name", "Unknown"),
            "decision": decision,
            "decision_reason": decision_reason,
            "confidence": confidence,
            "current_score": score,
            "projected_score": proj,
            "improvement_possible": round(proj - score, 1),
            "risk_level": risk,
            "environmental_impact": env_impact,
            "sdg_alignment": sdg_alignment,
            "top_recommendation": top_rec,
            "summary": self._make_summary(product, analysis, recommendations, decision),
            "advice_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        self._log(f"Decision: {decision} | Score: {score} | Projected: {proj}")
        return result

    def _make_summary(self, product, analysis, recs, decision):
        name  = product.get("product_name", "This product")
        score = analysis["score"]
        label = analysis["label"]
        proj  = recs["projected_score"]
        n_rec = recs["total_recommendations"]
        return (
            f"{name} has a sustainability score of {score:.1f}/100, classified as {label}. "
            f"Our analysis identified {analysis['total_issues']} environmental issues and "
            f"{analysis['total_strengths']} strengths. "
            f"With {n_rec} recommended improvements, the score can reach {proj:.1f}/100. "
            f"Final verdict: {decision}."
        )

    def _log(self, msg):
        self.log.append(f"[{self.AGENT_NAME}] {msg}")


# ================================================================
# ORCHESTRATOR — Runs all 3 agents in sequence
# ================================================================

class AgentOrchestrator:
    """
    Coordinates all 3 agents and returns a unified report.
    """

    def __init__(self):
        self.analyst     = SustainabilityAnalystAgent()
        self.recommender = EcoRecommendationAgent()
        self.advisor     = ConsumerAdvisorAgent()

    def run(self, product: dict) -> dict:
        # Enrich product with computed eco scores if not present
        if "material_eco_score" not in product:
            product["material_eco_score"] = MATERIAL_ECO_SCORES.get(product.get("material_type",""), 40)
        if "packaging_eco_score" not in product:
            product["packaging_eco_score"] = PACKAGING_ECO_SCORES.get(product.get("packaging_type",""), 40)
        if "certification_bonus" not in product:
            product["certification_bonus"] = CERT_BONUS.get(product.get("certification","None"), 0)

        # Run agents in order
        analysis        = self.analyst.analyze(product)
        recommendations = self.recommender.recommend(product, analysis)
        advice          = self.advisor.advise(product, analysis, recommendations)

        return {
            "product":         product,
            "analysis":        analysis,
            "recommendations": recommendations,
            "advice":          advice,
            "pipeline": [
                self.analyst.AGENT_NAME,
                self.recommender.AGENT_NAME,
                self.advisor.AGENT_NAME,
            ]
        }
