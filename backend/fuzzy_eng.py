import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Keep our four fuzzy inputs and five-tier output universe cleanly bounded.
# Overlapping triangular membership functions let borderline candidates sit smoothly
# between tiers rather than hitting harsh pass/fail cliffs.
KEYWORD_UNIVERSE = np.arange(0, 101, 1)
SCALE_10_UNIVERSE = np.arange(0, 10.1, 0.1)
PROBABILITY_UNIVERSE = np.arange(0, 101, 1)

INPUT_MF_PARAMS = {
    "keyword": {
        "Low": [0.0, 0.0, 40.0],
        "Moderate": [30.0, 50.0, 70.0],
        "High": [60.0, 100.0, 100.0],
    },
    "relevance": {
        "Weak": [0.0, 0.0, 4.0],
        "Acceptable": [3.0, 5.0, 7.0],
        "Strong": [6.0, 10.0, 10.0],
    },
    "formatting": {
        "Poor": [0.0, 0.0, 4.0],
        "Standard": [3.0, 5.0, 7.0],
        "Excellent": [6.0, 10.0, 10.0],
    },
    "impact": {
        "Low": [0.0, 0.0, 4.0],
        "Moderate": [3.0, 5.0, 7.0],
        "High": [6.0, 10.0, 10.0],
    },
}

PROBABILITY_MF_PARAMS = {
    "Discard": [0.0, 0.0, 25.0],
    "Unlikely": [0.0, 25.0, 50.0],
    "Borderline": [25.0, 50.0, 75.0],
    "Probable": [50.0, 75.0, 100.0],
    "Guaranteed": [75.0, 100.0, 100.0],
}

PROBABILITY_MEMBERSHIP_FUNCTIONS = {
    label: fuzz.trimf(PROBABILITY_UNIVERSE, params)
    for label, params in PROBABILITY_MF_PARAMS.items()
}


def _determine_consequent(kw_idx: int, rel_idx: int, form_idx: int, imp_idx: int) -> str:
    """
    Pick the output tier for a single (keyword, relevance, formatting, impact) combo.

    Instead of hand-writing 81 separate rules, we derive them consistently from the
    ordinal levels (0 = weak/poor, 1 = mid, 2 = strong/excellent). Poor formatting still
    hurts badly—legacy parsers really do choke on tables and multi-column PDFs—but a
    genuinely strong candidate lands in Unlikely/Borderline rather than an instant 0% Discard.
    """
    # Heavy parser penalty, softened slightly if the candidate is otherwise very strong.
    if form_idx == 0:
        if kw_idx == 0:
            return "Discard"
        if kw_idx == 2 and rel_idx == 2:
            return "Borderline" if imp_idx == 2 else "Unlikely"
        if kw_idx == 2 and rel_idx >= 1 and imp_idx >= 1:
            return "Unlikely"
        return "Discard"

    # Good formatting shouldn't rescue a resume that misses both skills and experience.
    if kw_idx == 0 and rel_idx == 0:
        return "Unlikely"

    # Weighted blend in [0.0, 2.0]: skills & experience carry the bulk of the decision.
    composite = 0.38 * kw_idx + 0.30 * rel_idx + 0.20 * form_idx + 0.12 * imp_idx

    if kw_idx == 2 and rel_idx == 2 and form_idx == 2 and imp_idx >= 1:
        return "Guaranteed"
    if composite >= 1.50:
        return "Guaranteed"
    if composite >= 0.95:
        return "Probable"
    if composite >= 0.45:
        return "Borderline"
    return "Unlikely"


def SetupFuzzySystem():
    """Compile the 4-input Mamdani control system and store readable rule text for XAI."""
    keyword = ctrl.Antecedent(KEYWORD_UNIVERSE, "keyword")
    relevance = ctrl.Antecedent(SCALE_10_UNIVERSE, "relevance")
    formatting = ctrl.Antecedent(SCALE_10_UNIVERSE, "formatting")
    impact = ctrl.Antecedent(SCALE_10_UNIVERSE, "impact")

    probability = ctrl.Consequent(PROBABILITY_UNIVERSE, "probability", defuzzify_method="centroid")

    antecedents = {
        "keyword": keyword,
        "relevance": relevance,
        "formatting": formatting,
        "impact": impact,
    }

    for name, ant in antecedents.items():
        for label, params in INPUT_MF_PARAMS[name].items():
            ant[label] = fuzz.trimf(ant.universe, params)

    for label, params in PROBABILITY_MF_PARAMS.items():
        probability[label] = fuzz.trimf(probability.universe, params)

    kw_terms = list(INPUT_MF_PARAMS["keyword"].keys())
    rel_terms = list(INPUT_MF_PARAMS["relevance"].keys())
    form_terms = list(INPUT_MF_PARAMS["formatting"].keys())
    imp_terms = list(INPUT_MF_PARAMS["impact"].keys())

    rules = []
    rule_metadata = []
    rule_num = 1

    for kw_idx, kw_term in enumerate(kw_terms):
        for rel_idx, rel_term in enumerate(rel_terms):
            for form_idx, form_term in enumerate(form_terms):
                for imp_idx, imp_term in enumerate(imp_terms):
                    consequent_label = _determine_consequent(kw_idx, rel_idx, form_idx, imp_idx)
                    rule = ctrl.Rule(
                        keyword[kw_term] & relevance[rel_term] & formatting[form_term] & impact[imp_term],
                        probability[consequent_label],
                    )
                    rules.append(rule)
                    rule_metadata.append({
                        "id": f"R{rule_num:02d}",
                        "conditions": {
                            "keyword": kw_term,
                            "relevance": rel_term,
                            "formatting": form_term,
                            "impact": imp_term,
                        },
                        "consequent": consequent_label,
                        "text": (
                            f"IF Keyword is {kw_term} AND Relevance is {rel_term} "
                            f"AND Formatting is {form_term} AND Impact is {imp_term} "
                            f"THEN Probability is {consequent_label}"
                        ),
                    })
                    rule_num += 1

    system_rule = ctrl.ControlSystem(rules)
    return system_rule, rule_metadata


global_system_rules, GLOBAL_RULE_METADATA = SetupFuzzySystem()


def _clamp_inputs(kw_val: float, rel_val: float, form_val: float, impact_val: float) -> dict[str, float]:
    """Keep crisp inputs inside their universes so skfuzzy never trips on out-of-bounds values."""
    return {
        "keyword": round(float(np.clip(kw_val, 0.0, 100.0)), 2),
        "relevance": round(float(np.clip(rel_val, 0.0, 10.0)), 2),
        "formatting": round(float(np.clip(form_val, 0.0, 10.0)), 2),
        "impact": round(float(np.clip(impact_val, 0.0, 10.0)), 2),
    }


def GetAllProbabilityMemberships(score: float) -> dict[str, float]:
    """Returns membership degrees [0.0-1.0] across all 5 output categories."""
    clamped = float(np.clip(score, 0.0, 100.0))
    return {
        label: round(float(fuzz.interp_membership(PROBABILITY_UNIVERSE, mf, clamped)), 3)
        for label, mf in PROBABILITY_MEMBERSHIP_FUNCTIONS.items()
    }


def GetProbabilityMembership(score: float) -> str:
    """Calculates the dominant fuzzy membership category for a probability score."""
    degrees = GetAllProbabilityMemberships(score)
    return max(degrees, key=degrees.get)


def compute_input_memberships(clamped_inputs: dict[str, float]) -> dict[str, dict[str, float]]:
    """Fuzzifies each crisp input into membership degrees for XAI inspection."""
    result: dict[str, dict[str, float]] = {}
    for var_name, val in clamped_inputs.items():
        universe = KEYWORD_UNIVERSE if var_name == "keyword" else SCALE_10_UNIVERSE
        result[var_name] = {}
        for term, params in INPUT_MF_PARAMS[var_name].items():
            mf = fuzz.trimf(universe, params)
            deg = float(fuzz.interp_membership(universe, mf, val))
            result[var_name][term] = round(deg, 3)
    return result


def get_fired_rules(input_memberships: dict[str, dict[str, float]], top_n: int = 8) -> list[dict]:
    """Evaluate Mamdani AND (min) firing strengths so users can see which rules drove their score."""
    active = []
    for meta in GLOBAL_RULE_METADATA:
        cond = meta["conditions"]
        strength = min(
            input_memberships["keyword"][cond["keyword"]],
            input_memberships["relevance"][cond["relevance"]],
            input_memberships["formatting"][cond["formatting"]],
            input_memberships["impact"][cond["impact"]],
        )
        if strength > 0.0:
            active.append({
                "id": meta["id"],
                "strength": round(strength, 3),
                "consequent": meta["consequent"],
                "conditions": cond,
                "text": meta["text"],
            })

    active.sort(key=lambda r: r["strength"], reverse=True)
    return active[:top_n]


def ATSscore(kw_val: float, rel_val: float, form_val: float, impact_val: float = 5.0) -> float:
    """Runs Mamdani centroid defuzzification and returns crisp pass probability (0-100)."""
    clamped = _clamp_inputs(kw_val, rel_val, form_val, impact_val)
    try:
        sim = ctrl.ControlSystemSimulation(global_system_rules)
        sim.input["keyword"] = clamped["keyword"]
        sim.input["relevance"] = clamped["relevance"]
        sim.input["formatting"] = clamped["formatting"]
        sim.input["impact"] = clamped["impact"]
        sim.compute()
        return float(sim.output["probability"])
    except Exception as e:
        print(f"Engine Error: {e}")
        return 0.0


def evaluate_fuzzy_ats(kw_val: float, rel_val: float, form_val: float, impact_val: float = 5.0) -> dict:
    """
    Full explainable fuzzy ATS evaluation returning crisp probability, dominant label,
    all output membership degrees, input fuzzification, active rules, and MF curves.
    """
    clamped = _clamp_inputs(kw_val, rel_val, form_val, impact_val)
    prob = round(
        ATSscore(
            clamped["keyword"],
            clamped["relevance"],
            clamped["formatting"],
            clamped["impact"],
        ),
        2,
    )
    output_degrees = GetAllProbabilityMemberships(prob)
    dominant_label = max(output_degrees, key=output_degrees.get)
    input_memberships = compute_input_memberships(clamped)
    fired_rules = get_fired_rules(input_memberships, top_n=8)

    return {
        "pass_probability": prob,
        "final_membership": dominant_label,
        "membership_degrees": output_degrees,
        "input_memberships": input_memberships,
        "fired_rules": fired_rules,
        "clamped_inputs": clamped,
        "membership_curves": {
            "output_probability": PROBABILITY_MF_PARAMS,
            "inputs": INPUT_MF_PARAMS,
        },
    }
