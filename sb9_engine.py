"""
SB9 & ADU Feasibility Analyzer — California SB9/ADU Multi-Unit Acquisition Engine
Modules: ZIP Scoring | Underwriting | MLS Filters | SOP Workflow | Feasibility | Reports
"""

import csv
import json
import math
import os
from datetime import datetime, date
from typing import Optional

# ─────────────────────────────────────────────
# MODULE 1 — ZIP CODE SCORING ENGINE
# ─────────────────────────────────────────────

WEIGHTS = {
    "median_price":          0.15,   # lower = better land-value opportunity
    "median_lot_size":       0.15,   # larger = more split candidates
    "large_lot_pct":         0.10,   # % lots >8,000 sq ft
    "adu_permits":           0.10,   # municipal ADU permit volume (proxy)
    "sb9_friendliness":      0.15,   # 1-10 city cooperation score
    "corner_lot_density":    0.05,   # % of inventory that is corner lots
    "utility_feasibility":   0.10,   # ease of utility separation 1-10
    "lifestyle_demand":      0.10,   # renter/buyer demand 1-10
    "days_on_market":        0.05,   # lower DOM = hotter market
    "political_climate":     0.05,   # pro-housing policy score 1-10
}

# Normalization helpers
def norm_price(price: float, lo=800_000, hi=2_500_000) -> float:
    """Inverted: cheaper is higher score."""
    clamped = max(lo, min(hi, price))
    return 1.0 - (clamped - lo) / (hi - lo)

def norm_lot(sqft: float, lo=5_000, hi=12_000) -> float:
    clamped = max(lo, min(hi, sqft))
    return (clamped - lo) / (hi - lo)

def norm_pct(pct: float) -> float:
    """Expects 0-100 range."""
    return max(0.0, min(1.0, pct / 100.0))

def norm_adu_volume(vol: str) -> float:
    mapping = {"low": 0.2, "medium": 0.6, "high": 1.0}
    return mapping.get(vol.lower(), 0.5)

def norm_score(score: float, lo=1, hi=10) -> float:
    return (score - lo) / (hi - lo)

def norm_dom(dom: int, lo=7, hi=90) -> float:
    """Inverted: fewer days = higher score."""
    clamped = max(lo, min(hi, dom))
    return 1.0 - (clamped - lo) / (hi - lo)


def score_zip(
    median_price: float,
    median_lot_size: float,
    large_lot_pct: float,         # 0-100
    adu_permits: str,             # "low" | "medium" | "high"
    sb9_friendliness: float,      # 1-10
    corner_lot_density: float,    # 0-100
    utility_feasibility: float,   # 1-10
    lifestyle_demand: float,      # 1-10
    days_on_market: int,
    political_climate: float,     # 1-10
) -> dict:
    """Return raw component scores, weighted score (0-10), and letter grade."""
    components = {
        "median_price":       norm_price(median_price),
        "median_lot_size":    norm_lot(median_lot_size),
        "large_lot_pct":      norm_pct(large_lot_pct),
        "adu_permits":        norm_adu_volume(adu_permits),
        "sb9_friendliness":   norm_score(sb9_friendliness),
        "corner_lot_density": norm_pct(corner_lot_density),
        "utility_feasibility": norm_score(utility_feasibility),
        "lifestyle_demand":   norm_score(lifestyle_demand),
        "days_on_market":     norm_dom(days_on_market),
        "political_climate":  norm_score(political_climate),
    }

    raw = sum(components[k] * WEIGHTS[k] for k in WEIGHTS)
    final = round(raw * 10, 2)   # scale to 0-10

    if final >= 8.5:
        grade = "A+"
    elif final >= 7.5:
        grade = "A"
    elif final >= 6.5:
        grade = "B+"
    elif final >= 5.5:
        grade = "B"
    elif final >= 4.5:
        grade = "C"
    else:
        grade = "D"

    return {
        "components": {k: round(v, 4) for k, v in components.items()},
        "weighted_raw": round(raw, 4),
        "final_score": final,
        "grade": grade,
    }


# ─────────────────────────────────────────────
# MODULE 2 — UNDERWRITING MODEL
# ─────────────────────────────────────────────

def underwrite(
    purchase_price: float,
    closing_costs: float,
    utility_separation_cost: float,
    survey_cost: float,
    permit_fees: float,
    adu_upgrade_cost: float,
    garage_addition_cost: float,
    landscaping_cost: float,
    contingency_pct: float,       # e.g. 0.15 for 15%
    resale_a: float,
    resale_b: float,
    agent_commission_pct: float,  # e.g. 0.05
    hold_months: int = 12,
    annual_carry_rate: float = 0.07,
) -> dict:
    """Full SB9 lot-split underwriting model."""

    hard_costs = (
        utility_separation_cost
        + survey_cost
        + permit_fees
        + adu_upgrade_cost
        + garage_addition_cost
        + landscaping_cost
    )
    contingency = hard_costs * contingency_pct
    total_rehab = hard_costs + contingency

    carry_cost = purchase_price * annual_carry_rate * (hold_months / 12)
    gross_sale = resale_a + resale_b
    commissions = gross_sale * agent_commission_pct
    total_basis = purchase_price + closing_costs + total_rehab + carry_cost + commissions

    net_profit = gross_sale - total_basis
    roi = (net_profit / total_basis) * 100 if total_basis else 0

    # Simplified IRR via Newton's method on 12-month cash flows
    irr = _estimate_irr(total_basis, gross_sale, hold_months)

    return {
        "purchase_price":     purchase_price,
        "closing_costs":      closing_costs,
        "hard_costs":         round(hard_costs, 2),
        "contingency":        round(contingency, 2),
        "carry_cost":         round(carry_cost, 2),
        "commissions":        round(commissions, 2),
        "total_basis":        round(total_basis, 2),
        "gross_sale":         round(gross_sale, 2),
        "net_profit":         round(net_profit, 2),
        "roi_pct":            round(roi, 2),
        "irr_pct":            round(irr * 100, 2),
        "hold_months":        hold_months,
        "profit_per_door":    round(net_profit / 2, 2),
        "equity_multiple":    round(gross_sale / total_basis, 3),
    }


def _estimate_irr(investment: float, proceeds: float, months: int) -> float:
    """Approximate IRR for a single-period investment."""
    if investment <= 0 or proceeds <= 0:
        return 0.0
    periods = months / 12
    return (proceeds / investment) ** (1 / periods) - 1


# ─────────────────────────────────────────────
# MODULE 3 — SB9 / ADU FEASIBILITY CHECKER
# ─────────────────────────────────────────────

def check_sb9_feasibility(
    lot_size_sqft: float,
    zoning: str,                  # e.g. "R1", "R2"
    historic_district: bool,
    fire_hazard_zone: bool,
    flood_zone: bool,
    frontage_ft: float,
    slope_pct: float,             # 0-100
    within_half_mile_transit: bool,
    existing_tenant: bool,
    years_owner_occupied: int,
) -> dict:
    """
    Applies California SB9 eligibility rules (as of 2024).
    Returns pass/fail per criterion plus overall verdict.
    """
    checks = {}

    # Lot size: each parcel after split must be ≥1,200 sq ft; total ≥2,400
    checks["lot_size_min"] = lot_size_sqft >= 2400
    checks["split_parcel_viable"] = lot_size_sqft >= 4800   # comfortable split buffer

    # Zoning
    checks["zoning_eligible"] = zoning.upper() in ("R1", "SF", "SFR", "RS")

    # Environmental exclusions
    checks["not_historic"] = not historic_district
    checks["not_fire_hazard"] = not fire_hazard_zone
    checks["not_flood_zone"] = not flood_zone

    # Physical feasibility
    checks["adequate_frontage"] = frontage_ft >= 40
    checks["slope_ok"] = slope_pct <= 25

    # Tenant protections (must not displace tenant within last 3 years)
    checks["tenant_ok"] = not existing_tenant

    # Owner-occupancy (for Urban Lot Split, owner must intend to occupy)
    checks["owner_occupancy_history"] = years_owner_occupied >= 0  # informational

    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    blocking = [k for k, v in checks.items() if not v and k not in ("split_parcel_viable", "owner_occupancy_history")]

    return {
        "checks": checks,
        "passed": passed,
        "total": total,
        "blocking_issues": blocking,
        "eligible": len(blocking) == 0,
        "confidence": f"{int(passed/total*100)}%",
    }


def adu_unit_capacity(lot_size_sqft: float, zoning: str, existing_units: int = 1) -> dict:
    """
    Estimate total ADU/JADU unit capacity under California state law.
    Primary + ADU + JADU rules (2020-2024 state law).
    """
    # California allows: 1 primary ADU + 1 JADU on SFR lots
    # SB9 adds: potential 2nd primary unit after lot split
    primary_adu = 1
    jadu = 1 if existing_units == 1 else 0
    sb9_bonus = 1 if lot_size_sqft >= 4800 else 0

    total_units = existing_units + primary_adu + jadu + sb9_bonus

    max_adu_size = min(1200, lot_size_sqft * 0.50) if lot_size_sqft < 2400 else 1200
    jadu_max_size = 500

    return {
        "existing_units": existing_units,
        "primary_adu": primary_adu,
        "jadu": jadu,
        "sb9_split_unit": sb9_bonus,
        "total_units": total_units,
        "max_adu_sqft": max_adu_size,
        "jadu_max_sqft": jadu_max_size,
        "doors": total_units,
    }


# ─────────────────────────────────────────────
# MODULE 4 — MLS / REDFIN FILTER GENERATOR
# ─────────────────────────────────────────────

MLS_KEYWORDS = [
    "ADU", "guest house", "detached unit", "converted garage",
    "large lot", "corner lot", "alley access", "R2 zoning",
    "SB9 eligible", "in-law suite", "granny flat", "bonus dwelling",
]

MLS_FILTERS = {
    "property_type":    ["Single Family Residential"],
    "lot_size_min_sqft": 7500,
    "adu_year_built_min": 2017,
    "keywords":         MLS_KEYWORDS,
    "exclude_keywords": ["condo", "HOA", "PUD", "age restricted"],
    "max_dom":          45,
    "price_max":        2_800_000,
    "beds_min":         3,
}

def generate_redfin_url(
    city: str,
    min_lot: int = 7500,
    max_price: int = 2_800_000,
    min_beds: int = 3,
) -> str:
    """Build a Redfin search URL string (template — update path per city)."""
    city_slug = city.lower().replace(" ", "-")
    return (
        f"https://www.redfin.com/city/{{city_id}}/{city_slug}/filter/"
        f"property-type=house,min-lot-size={min_lot},"
        f"max-price={max_price},min-beds={min_beds}"
    )


# ─────────────────────────────────────────────
# MODULE 5 — SOP WORKFLOW ENGINE
# ─────────────────────────────────────────────

SOP_PHASES = [
    {
        "phase": "Acquisition",
        "months": "1–2",
        "tasks": [
            {"task": "Run ZIP scoring matrix", "deliverable": "ZIP Score Report", "owner": "Acquisitions"},
            {"task": "Source deals — MLS + off-market", "deliverable": "Lead List (50+ properties)", "owner": "Acquisitions"},
            {"task": "Underwrite top 10% of leads", "deliverable": "Underwriting Files", "owner": "Acquisitions"},
            {"task": "LOI submission on top 3 deals", "deliverable": "Signed LOI", "owner": "Acquisitions"},
            {"task": "Open escrow", "deliverable": "Escrow confirmation", "owner": "Legal/Title"},
        ],
    },
    {
        "phase": "Due Diligence",
        "months": "2–3",
        "tasks": [
            {"task": "Order title report", "deliverable": "Prelim Title Report", "owner": "Legal/Title"},
            {"task": "Confirm SB9 eligibility with city planner", "deliverable": "City confirmation email", "owner": "Entitlements"},
            {"task": "Survey & parcel map feasibility review", "deliverable": "Feasibility memo", "owner": "Civil Engineer"},
            {"task": "Utility separation assessment", "deliverable": "Utility assessment report", "owner": "General Contractor"},
            {"task": "Confirm ADU permit status", "deliverable": "ADU permit check", "owner": "Entitlements"},
        ],
    },
    {
        "phase": "Pre-Split",
        "months": "2–3",
        "tasks": [
            {"task": "Hire licensed surveyor", "deliverable": "Survey Report", "owner": "Civil Engineer"},
            {"task": "Draft Tentative Parcel Map (TPM)", "deliverable": "Parcel Map Draft", "owner": "Civil Engineer"},
            {"task": "Engage real estate attorney", "deliverable": "Attorney engagement letter", "owner": "Legal"},
            {"task": "Utility separation design", "deliverable": "Engineering plans", "owner": "General Contractor"},
        ],
    },
    {
        "phase": "SB9 Entitlement",
        "months": "3–6",
        "tasks": [
            {"task": "Submit Tentative Parcel Map to city", "deliverable": "TPM submission receipt", "owner": "Entitlements"},
            {"task": "City review (60-day ministerial window)", "deliverable": "City approval letter", "owner": "Entitlements"},
            {"task": "Record Final Parcel Map", "deliverable": "Recorded map / new APNs", "owner": "Legal/Title"},
            {"task": "Separate utilities", "deliverable": "Utility sign-offs", "owner": "General Contractor"},
        ],
    },
    {
        "phase": "Construction",
        "months": "6–9",
        "tasks": [
            {"task": "Pull building permits", "deliverable": "Permit set", "owner": "General Contractor"},
            {"task": "ADU upgrades / renovation", "deliverable": "Construction completion", "owner": "General Contractor"},
            {"task": "Garage conversion or addition", "deliverable": "Certificate of Occupancy", "owner": "General Contractor"},
            {"task": "Landscaping / curb appeal", "deliverable": "Landscaping complete", "owner": "General Contractor"},
        ],
    },
    {
        "phase": "Resale",
        "months": "10–12",
        "tasks": [
            {"task": "Stage both units", "deliverable": "Staging complete", "owner": "Agent"},
            {"task": "List Parcel A on MLS", "deliverable": "Active listing — Parcel A", "owner": "Agent"},
            {"task": "List Parcel B on MLS", "deliverable": "Active listing — Parcel B", "owner": "Agent"},
            {"task": "Accept offers and open escrow", "deliverable": "Purchase agreements", "owner": "Legal/Title"},
            {"task": "Close escrow on both parcels", "deliverable": "HUD-1 / proceeds wired", "owner": "Legal/Title"},
        ],
    },
]


# ─────────────────────────────────────────────
# MODULE 6 — DEAL ANALYZER (end-to-end)
# ─────────────────────────────────────────────

def analyze_deal(property: dict) -> dict:
    """
    Full deal analysis: ZIP scoring + SB9 feasibility + underwriting.
    property dict keys match the input parameters of each sub-module.
    """
    zip_result = score_zip(
        median_price=property["median_price"],
        median_lot_size=property["median_lot_size"],
        large_lot_pct=property["large_lot_pct"],
        adu_permits=property["adu_permits"],
        sb9_friendliness=property["sb9_friendliness"],
        corner_lot_density=property["corner_lot_density"],
        utility_feasibility=property["utility_feasibility"],
        lifestyle_demand=property["lifestyle_demand"],
        days_on_market=property["days_on_market"],
        political_climate=property["political_climate"],
    )

    feasibility = check_sb9_feasibility(
        lot_size_sqft=property["lot_size_sqft"],
        zoning=property["zoning"],
        historic_district=property.get("historic_district", False),
        fire_hazard_zone=property.get("fire_hazard_zone", False),
        flood_zone=property.get("flood_zone", False),
        frontage_ft=property.get("frontage_ft", 50),
        slope_pct=property.get("slope_pct", 5),
        within_half_mile_transit=property.get("within_half_mile_transit", True),
        existing_tenant=property.get("existing_tenant", False),
        years_owner_occupied=property.get("years_owner_occupied", 3),
    )

    uw = underwrite(
        purchase_price=property["purchase_price"],
        closing_costs=property.get("closing_costs", property["purchase_price"] * 0.015),
        utility_separation_cost=property.get("utility_separation_cost", 30_000),
        survey_cost=property.get("survey_cost", 15_000),
        permit_fees=property.get("permit_fees", 10_000),
        adu_upgrade_cost=property.get("adu_upgrade_cost", 50_000),
        garage_addition_cost=property.get("garage_addition_cost", 40_000),
        landscaping_cost=property.get("landscaping_cost", 15_000),
        contingency_pct=property.get("contingency_pct", 0.15),
        resale_a=property["resale_a"],
        resale_b=property["resale_b"],
        agent_commission_pct=property.get("agent_commission_pct", 0.05),
        hold_months=property.get("hold_months", 12),
    )

    units = adu_unit_capacity(
        lot_size_sqft=property["lot_size_sqft"],
        zoning=property["zoning"],
        existing_units=property.get("existing_units", 1),
    )

    go_nogo = (
        zip_result["final_score"] >= 7.0
        and feasibility["eligible"]
        and uw["roi_pct"] >= 50
    )

    return {
        "address":      property.get("address", "Unknown"),
        "zip_score":    zip_result,
        "feasibility":  feasibility,
        "underwriting": uw,
        "unit_capacity": units,
        "go_decision":  go_nogo,
        "decision_label": "GO" if go_nogo else "NO-GO",
        "analyzed_at":  datetime.now().isoformat(timespec="seconds"),
    }


# ─────────────────────────────────────────────
# MODULE 7 — REPORT GENERATORS
# ─────────────────────────────────────────────

def export_json(data: dict, filepath: str) -> str:
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)
    return filepath


def export_csv_underwriting(uw: dict, filepath: str) -> str:
    rows = [list(uw.keys()), [str(v) for v in uw.values()]]
    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    return filepath


def export_html_report(deal: dict, filepath: str) -> str:
    uw = deal["underwriting"]
    zs = deal["zip_score"]
    fs = deal["feasibility"]
    uc = deal["unit_capacity"]
    decision_color = "#16a34a" if deal["go_decision"] else "#dc2626"

    checks_html = "".join(
        f'<tr><td>{k}</td><td style="color:{"green" if v else "red"}">{"✓" if v else "✗"}</td></tr>'
        for k, v in fs["checks"].items()
    )

    components_html = "".join(
        f"<tr><td>{k}</td><td>{v:.2%}</td><td>{WEIGHTS.get(k, 0):.0%}</td></tr>"
        for k, v in zs["components"].items()
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SB9 Deal Report — {deal['address']}</title>
<style>
  :root {{
    --green: #16a34a; --red: #dc2626; --blue: #1d4ed8;
    --gray-50: #f9fafb; --gray-200: #e5e7eb; --gray-700: #374151;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
          background: var(--gray-50); color: var(--gray-700); padding: 2rem; }}
  .header {{ background: #1e293b; color: white; padding: 2rem; border-radius: 12px;
             margin-bottom: 1.5rem; display: flex; justify-content: space-between; align-items: center; }}
  .badge {{ background: {decision_color}; padding: 0.5rem 1.5rem; border-radius: 9999px;
            font-size: 1.5rem; font-weight: 700; letter-spacing: 0.05em; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 1.5rem; }}
  .card {{ background: white; border: 1px solid var(--gray-200); border-radius: 12px;
           padding: 1.5rem; box-shadow: 0 1px 3px rgba(0,0,0,.08); }}
  .card h2 {{ font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em;
              color: #6b7280; margin-bottom: 1rem; }}
  .stat {{ font-size: 2rem; font-weight: 700; color: #111827; }}
  .stat-label {{ font-size: 0.875rem; color: #6b7280; margin-top: 0.25rem; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.875rem; }}
  th, td {{ padding: 0.5rem 0.75rem; text-align: left; border-bottom: 1px solid var(--gray-200); }}
  th {{ background: var(--gray-50); font-weight: 600; }}
  .score-ring {{ font-size: 3rem; font-weight: 800; color: var(--blue); }}
</style>
</head>
<body>

<div class="header">
  <div>
    <h1 style="font-size:1.5rem;font-weight:700;">SB9 & ADU Feasibility Analyzer</h1>
    <p style="margin-top:0.25rem;opacity:0.7;">{deal['address']} &nbsp;·&nbsp; {deal['analyzed_at']}</p>
  </div>
  <div class="badge">{deal['decision_label']}</div>
</div>

<div class="grid">

  <!-- Underwriting KPIs -->
  <div class="card">
    <h2>Underwriting Summary</h2>
    <div class="stat">${uw['net_profit']:,.0f}</div>
    <div class="stat-label">Net Profit</div>
    <br>
    <table>
      <tr><th>Metric</th><th>Value</th></tr>
      <tr><td>Total Basis</td><td>${uw['total_basis']:,.0f}</td></tr>
      <tr><td>Gross Sale</td><td>${uw['gross_sale']:,.0f}</td></tr>
      <tr><td>ROI</td><td>{uw['roi_pct']:.1f}%</td></tr>
      <tr><td>IRR</td><td>{uw['irr_pct']:.1f}%</td></tr>
      <tr><td>Equity Multiple</td><td>{uw['equity_multiple']:.2f}x</td></tr>
      <tr><td>Profit / Door</td><td>${uw['profit_per_door']:,.0f}</td></tr>
      <tr><td>Hold Period</td><td>{uw['hold_months']} months</td></tr>
    </table>
  </div>

  <!-- ZIP Score -->
  <div class="card">
    <h2>ZIP Code Score</h2>
    <div class="score-ring">{zs['final_score']} <span style="font-size:1.5rem;">{zs['grade']}</span></div>
    <br>
    <table>
      <tr><th>Factor</th><th>Score</th><th>Weight</th></tr>
      {components_html}
    </table>
  </div>

  <!-- Feasibility -->
  <div class="card">
    <h2>SB9 Feasibility — {fs['confidence']} pass rate</h2>
    <div class="stat" style="color:{'var(--green)' if fs['eligible'] else 'var(--red)'}">
      {'Eligible' if fs['eligible'] else 'Ineligible'}
    </div>
    {'<p style="color:var(--red);margin-top:0.5rem;">Blocking: ' + ', '.join(fs['blocking_issues']) + '</p>' if fs['blocking_issues'] else ''}
    <br>
    <table>
      <tr><th>Check</th><th>Pass</th></tr>
      {checks_html}
    </table>
  </div>

  <!-- Unit Capacity -->
  <div class="card">
    <h2>Unit Capacity</h2>
    <div class="stat">{uc['total_units']} doors</div>
    <br>
    <table>
      <tr><th>Type</th><th>Units</th></tr>
      <tr><td>Existing</td><td>{uc['existing_units']}</td></tr>
      <tr><td>Primary ADU</td><td>{uc['primary_adu']}</td></tr>
      <tr><td>JADU</td><td>{uc['jadu']}</td></tr>
      <tr><td>SB9 Split Unit</td><td>{uc['sb9_split_unit']}</td></tr>
      <tr><td>Max ADU Size</td><td>{uc['max_adu_sqft']:,.0f} sq ft</td></tr>
      <tr><td>JADU Max Size</td><td>{uc['jadu_max_sqft']} sq ft</td></tr>
    </table>
  </div>

</div>

<div style="margin-top:2rem;font-size:0.75rem;color:#9ca3af;text-align:center;">
  Generated by SB9 & ADU Feasibility Analyzer &nbsp;·&nbsp; {date.today().isoformat()} &nbsp;·&nbsp;
  For informational purposes only. Verify all data with licensed professionals.
</div>

</body>
</html>"""

    with open(filepath, "w") as f:
        f.write(html)
    return filepath


def export_sop_csv(filepath: str) -> str:
    rows = [["Phase", "Months", "Task", "Deliverable", "Owner"]]
    for phase in SOP_PHASES:
        for t in phase["tasks"]:
            rows.append([phase["phase"], phase["months"], t["task"], t["deliverable"], t["owner"]])
    with open(filepath, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    return filepath


def export_zip_scores_csv(zip_data: list[dict], filepath: str) -> str:
    """zip_data: list of {zip, city, **score_zip_kwargs}"""
    rows = []
    headers = None
    for entry in zip_data:
        result = score_zip(**{k: v for k, v in entry.items() if k not in ("zip", "city")})
        row = {
            "zip": entry.get("zip", ""),
            "city": entry.get("city", ""),
            "final_score": result["final_score"],
            "grade": result["grade"],
            **{f"comp_{k}": v for k, v in result["components"].items()},
        }
        if headers is None:
            headers = list(row.keys())
        rows.append(row)

    with open(filepath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows(rows)
    return filepath


# ─────────────────────────────────────────────
# DEMO — run all modules with sample data
# ─────────────────────────────────────────────

SAMPLE_PROPERTY = {
    # Identity
    "address": "123 Main St, Santa Clara, CA 95050",

    # ZIP scoring inputs
    "median_price":       1_500_000,
    "median_lot_size":    8_500,
    "large_lot_pct":      65,
    "adu_permits":        "high",
    "sb9_friendliness":   10,
    "corner_lot_density": 40,
    "utility_feasibility": 9,
    "lifestyle_demand":   10,
    "days_on_market":     21,
    "political_climate":  9,

    # SB9 feasibility inputs
    "lot_size_sqft":      9_000,
    "zoning":             "R1",
    "historic_district":  False,
    "fire_hazard_zone":   False,
    "flood_zone":         False,
    "frontage_ft":        60,
    "slope_pct":          3,
    "within_half_mile_transit": True,
    "existing_tenant":    False,
    "years_owner_occupied": 5,
    "existing_units":     1,

    # Underwriting inputs
    "purchase_price":     1_400_000,
    "closing_costs":      20_000,
    "utility_separation_cost": 30_000,
    "survey_cost":        15_000,
    "permit_fees":        10_000,
    "adu_upgrade_cost":   50_000,
    "garage_addition_cost": 40_000,
    "landscaping_cost":   15_000,
    "contingency_pct":    0.15,
    "resale_a":           1_450_000,
    "resale_b":           1_450_000,
    "agent_commission_pct": 0.05,
    "hold_months":        12,
}

SAMPLE_ZIPS = [
    {
        "zip": "95050", "city": "Santa Clara",
        "median_price": 1_500_000, "median_lot_size": 8_500, "large_lot_pct": 65,
        "adu_permits": "high", "sb9_friendliness": 10, "corner_lot_density": 40,
        "utility_feasibility": 9, "lifestyle_demand": 10, "days_on_market": 21,
        "political_climate": 9,
    },
    {
        "zip": "95126", "city": "San Jose",
        "median_price": 1_450_000, "median_lot_size": 8_200, "large_lot_pct": 60,
        "adu_permits": "high", "sb9_friendliness": 9, "corner_lot_density": 35,
        "utility_feasibility": 8, "lifestyle_demand": 9, "days_on_market": 24,
        "political_climate": 8,
    },
    {
        "zip": "94301", "city": "Palo Alto",
        "median_price": 2_300_000, "median_lot_size": 9_000, "large_lot_pct": 70,
        "adu_permits": "medium", "sb9_friendliness": 8, "corner_lot_density": 30,
        "utility_feasibility": 7, "lifestyle_demand": 10, "days_on_market": 18,
        "political_climate": 9,
    },
]


def run_demo():
    out = "/Users/brianlaporta/Downloads/Business Ideas/Real Estate/ADU"
    os.makedirs(out, exist_ok=True)

    print("=" * 60)
    print("SB9 & ADU Feasibility Analyzer — Full Analysis Engine")
    print("=" * 60)

    # 1. Full deal analysis
    deal = analyze_deal(SAMPLE_PROPERTY)
    print(f"\n[DEAL] {deal['address']}")
    print(f"  Decision:    {deal['decision_label']}")
    print(f"  ZIP Score:   {deal['zip_score']['final_score']} ({deal['zip_score']['grade']})")
    print(f"  Eligible:    {deal['feasibility']['eligible']}")
    print(f"  Net Profit:  ${deal['underwriting']['net_profit']:,.0f}")
    print(f"  ROI:         {deal['underwriting']['roi_pct']}%")
    print(f"  IRR:         {deal['underwriting']['irr_pct']}%")
    print(f"  Doors:       {deal['unit_capacity']['total_units']}")

    # 2. Export JSON
    p = export_json(deal, f"{out}/deal_analysis.json")
    print(f"\n[EXPORT] JSON  → {p}")

    # 3. Export HTML report
    p = export_html_report(deal, f"{out}/deal_report.html")
    print(f"[EXPORT] HTML  → {p}")

    # 4. Export SOP CSV
    p = export_sop_csv(f"{out}/SOP_Workflow_Full.csv")
    print(f"[EXPORT] SOP   → {p}")

    # 5. Export ZIP scores CSV
    p = export_zip_scores_csv(SAMPLE_ZIPS, f"{out}/ZIP_Scores_Computed.csv")
    print(f"[EXPORT] ZIPs  → {p}")

    # 6. Export MLS filters JSON
    p = export_json(MLS_FILTERS, f"{out}/MLS_Filters.json")
    print(f"[EXPORT] MLS   → {p}")

    print("\nDone. All files written to:", out)
    print("=" * 60)


if __name__ == "__main__":
    run_demo()
