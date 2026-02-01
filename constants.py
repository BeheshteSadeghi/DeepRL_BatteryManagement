# constants.py (or embedded in a main file for simplicity this week)

# --- Time Constants ---
TIME_STEP_MINUTES = 15
DT_HOURS = TIME_STEP_MINUTES / 60  # Delta t in hours (0.25)

# --- BESS (Battery Energy Storage System) Parameters (Source: Phase 1.1) ---
BESS_P_NOM_MW = 1.0       # Nominal Power (MW)
BESS_E_NOM_MWH = 4.0      # Nominal Energy Capacity (MWh)
BESS_P_MAX_MW = 1.0       # Max Charge/Discharge Power Limit 

# Efficiencies (Simplified)
BESS_EFFICIENCY_CH = 0.95 # Charging efficiency
BESS_EFFICIENCY_DIS = 0.95 # Discharging efficiency
# Degradation is simplified (will be cost function in Reward, not state dynamics)

# Operational Limits
BESS_SOC_MIN = 0.10       # Minimum State of Charge (10%)
BESS_SOC_MAX = 0.90       # Maximum State of Charge (90%)

# --- EV Fleet Parameters (Simplified Single Port for Testing) ---
EV_PORT_POWER_MAX_KW = 30 # Max power per charging port (30 kW chosen from 10-50 kW range) 
EV_BATTERY_CAPACITY_KWH = 75 # Representative EV battery size

# --- Grid Parameters (Simplified - Detailed in Phase 1.4) ---
GRID_P_MAX_MW = 5.0       # Maximum import/export power from the utility grid (Assumed)
# Constants.py

# ... سایر ثابت‌ها

# **ثابت‌های استهلاک باتری (Cycle Degradation)**
# تعداد چرخه‌های عمر مفید (مفروض) در 80% DoD
BATTERY_LIFECYCLE_80DOD = 4000 
# ظرفیت قابل استفاده BESS (4 MWh)
BATTERY_CAPACITY_KWH = 4000 
# هزینه جایگزینی کل باتری
BATTERY_REPLACEMENT_COST = 500000.0  # مثال: 500,000 دلار

# محاسبه هزینه استهلاک پایه در هر چرخه کامل (Full Cycle Equivalent - FCE)
# FCE Cost = Total Cost / Total Cycles @ 80% DoD
FCE_COST = BATTERY_REPLACEMENT_COST *2 / BATTERY_LIFECYCLE_80DOD 
# 125 دلار در هر چرخه کامل (مثال)

# تابع برازش برای مدل عمر (از DoD) - (مثال یک برازش غیر خطی)
# (معادلات دقیق‌تر معمولاً از آزمایشگاه‌ها به دست می‌آیند)
# فرض کنید یک ضریب جریمه (Penalty Factor) بر اساس DoD اعمال می‌کنیم.
# DoD_PENALTY_FACTOR = A * (DoD)^B
# A=1, B=2 برای سادگی (یعنی دشارژ عمیق‌تر، استهلاک را به صورت نمایی افزایش می‌دهد)
DOD_COEFF_A = 1.2 
DOD_EXPONENT_B = 1.5

def update_bess_soc(current_soc, power_mw):
    """
    Calculates the next BESS SoC based on charge/discharge power.
    P_bess > 0 means charging (importing power to BESS)
    P_bess < 0 means discharging (exporting power from BESS)
    """
    
    if power_mw > 0:  # Charging
        energy_change = (power_mw * DT_HOURS * BESS_EFFICIENCY_CH) / BESS_E_NOM_MWH
    elif power_mw < 0: # Discharging
        # Energy change is negative, and we divide by efficiency
        energy_change = (power_mw * DT_HOURS) / (BESS_E_NOM_MWH * BESS_EFFICIENCY_DIS)
    else:
        energy_change = 0
        
    next_soc = current_soc + energy_change
    
    # Apply hard limits (the reward function will penalize attempts to exceed these)
    return max(BESS_SOC_MIN, min(BESS_SOC_MAX, next_soc))

if __name__ == "__main__":
    print(f"--- BESS & EV System Parameters Defined (Week 1, Wednesday) ---")
    print(f"BESS Capacity: {BESS_P_NOM_MW} MW / {BESS_E_NOM_MWH} MWh")
    print(f"Time Step: {TIME_STEP_MINUTES} minutes ({DT_HOURS} hours)")
    
    # Quick Test
    initial_soc = 0.5 # 50%
    charge_power = 1.0 # 1 MW charge
    discharge_power = -1.0 # 1 MW discharge
    
    soc_after_charge = update_bess_soc(initial_soc, charge_power)
    soc_after_discharge = update_bess_soc(initial_soc, discharge_power)
    
    print(f"\nTest 1: 1 MW Charge from 50% SoC:")
    print(f"Next SoC: {soc_after_charge:.4f} (Energy gained: {(soc_after_charge-initial_soc)*BESS_E_NOM_MWH:.4f} MWh)")
    
    print(f"\nTest 2: 1 MW Discharge from 50% SoC:")
    print(f"Next SoC: {soc_after_discharge:.4f} (Energy spent: {abs(soc_after_discharge-initial_soc)*BESS_E_NOM_MWH:.4f} MWh)")