"""What goes in (readings, the memory), what learning keeps (the losses fit), what comes out (findings, incidents).

Each list names the columns the detector needs from a table, in order. The files a utility sends
(here, the dataset's system_inputs files) may hold more columns: the detector ignores them.
"""

# ----------------------------------------------------------------------------- input tables
# Home readings: one row per home and hour, what each home's meter sends. estimated = 1 when the utility filled the
# value in itself. Needs every column of the dataset's home_readings files.
HOME_READINGS_COLUMNS = ["home_id", "timestamp", "kwh", "voltage_v", "current_a", "estimated"]

# Transformer readings: one row per hour, energy (kWh) and voltage (V) on each phase.
# Left out: energy_kwh_total (the street total: the detector works phase by phase).
TRANSFORMER_READINGS_COLUMNS = [
    "timestamp",
    "energy_kwh_A", "energy_kwh_B", "energy_kwh_C",
    "voltage_v_A", "voltage_v_B", "voltage_v_C",
]

# Street wiring: one row per home (its cable, its phase, its contracted power in kW).
# Left out: position and distance_m (neighbours are found by cable and phase),
# province, zip_code and goiener_user (where the home's data came from: not needed to detect).
STREET_WIRING_COLUMNS = ["home_id", "cable", "phase", "contracted_kw"]

# Hourly context: one row per hour (weekend and public holiday flags, 1 or 0).
# Left out: temperature_c (weather is a real change in use, not a fault: the usual follows the season, plan step 4),
# holiday_name (the flag is enough), and period (dataset bookkeeping that tells practice from final test:
# a utility never sends it, and the detector must never use it).
HOURLY_CONTEXT_COLUMNS = ["timestamp", "is_weekend", "is_holiday"]

# ----------------------------------------------------------------------------- tables built by preparation (plan step 1)
# Homes table: one row per home and hour, for every home in the wiring and every hour in the context.
# A reading that never arrived is a row with kwh, voltage_v and current_a empty.
HOMES_TABLE_COLUMNS = [
    "timestamp", "home_id", "phase", "cable", "contracted_kw", "day_type",
    "kwh", "voltage_v", "current_a", "estimated",
]

# Phases table: one row per phase and hour.
#   day_type                                 the hour's type of day (the same for every phase)
#   transformer_kwh, transformer_voltage_v   what the transformer measured on this phase
#   homes_kwh                                sum of the kWh reported by this phase's homes
#   nb_homes_reporting                       number of this phase's homes that sent a reading
#   nb_homes_on_phase                        number of homes on this phase
PHASES_TABLE_COLUMNS = [
    "timestamp", "phase", "day_type", "transformer_kwh", "transformer_voltage_v",
    "homes_kwh", "nb_homes_reporting", "nb_homes_on_phase",
]

# ----------------------------------------------------------------------------- the forest table, built each hour (plan step 4)
# The five features: the values the forest learns from and scores, in the plan's order.
FOREST_FEATURES = [
    "consumption_vs_usual",  # the log (base 2) of the home's kWh ÷ its usual kWh (0 = as usual)
    "voltage_gap_with_neighbours_vs_usual",  # the home's voltage gap with its neighbours − its usual gap (V)
    "phase_unexplained_energy",  # the % of its phase's energy that nothing explains (its phase's value)
    "transformer_voltage_vs_usual",  # its phase's transformer voltage − its usual (V) (its phase's value)
    "hour",  # 0 to 23
]
# The forest table: one row per home at the new hour. timestamp and home_id are its name tag: the forest is given
# only the five features, but a flag must say which home and which hour it's about.
FOREST_TABLE_COLUMNS = ["timestamp", "home_id", *FOREST_FEATURES]

# ----------------------------------------------------------------------------- the memory the app sends each hour (plan step 9)
# Past home rows and past phase rows (about the last 28 days): the same columns as the two tables above, plus each
# row's trust state, decided when its hour was checked (trusted, untrusted or unchecked: names in settings.py).
# Home rows also keep their voltage gap with their neighbours, computed when their hour was checked: the gap's usual
# is the median of past gaps, so each hour's gap is kept, like its trust.
HOMES_MEMORY_COLUMNS = [*HOMES_TABLE_COLUMNS, "voltage_gap_with_neighbours", "trust"]
PHASES_MEMORY_COLUMNS = [*PHASES_TABLE_COLUMNS, "trust"]  # the phases table's columns, then "trust"

# Last usuals: for each home (or phase), hour of day and type of day, the last usual that could be computed. It's
# the fallback when fewer than 3 trusted values remain (the memory only keeps about 28 days). Empty at the start;
# a new usual overwrites the old value, so it holds at most one value per home (or phase), hour and type of day.
#   usual_of        which usual: consumption (a home's kWh), voltage_gap_with_neighbours (a home's gap, V)
#                   or transformer_voltage (a phase's voltage); names in settings.py
#   home_or_phase   the home id (e.g. H07), or the phase (A, B or C) for the transformer voltage
#   hour_of_day     0 to 23
#   day_type        weekday or weekend_or_holiday
#   usual           the last usual computed
LAST_USUALS_COLUMNS = ["usual_of", "home_or_phase", "hour_of_day", "day_type", "usual"]

# ----------------------------------------------------------------------------- learned once, at learning
# Losses fit (plan step 3): one row per phase, kept in the trained model and used every hour.
#   a, b   expected cable losses = a + b x E², where E is the transformer's energy on the phase (kWh)
LOSSES_FIT_COLUMNS = ["phase", "a", "b"]

# ----------------------------------------------------------------------------- learned in practice
# Confidence table: one row per claim, filled by practice (which has the answers) and kept in the trained model. Empty
# until practice has run. A claim is something an alarm says that can be right or wrong: its verdict, or its suspected
# homes ("the thief is among these homes").
#   claim              a verdict name, or settings.CLAIM_SUSPECTED_HOMES (names in settings.py)
#   number_of_alarms   how many practice alarms made this claim
#   number_right       how many of them the answer key confirmed
#   confidence         (number_right + 1) / (number_of_alarms + 2)
CONFIDENCE_TABLE_COLUMNS = ["claim", "number_of_alarms", "number_right", "confidence"]

# ----------------------------------------------------------------------------- results
# Rule findings (plan step 2): one row per finding.
#   scope     where it sits: home, phase, street or transformer (names in settings.py)
#   phase     the phase concerned (for a home: its phase; for the transformer: the phase whose reading
#             is broken); empty only for the whole street
#   home_id   the home concerned; empty unless the scope is home
#   verdict   the verdict name (names in settings.py)
RULE_FINDINGS_COLUMNS = ["timestamp", "scope", "phase", "home_id", "verdict"]

# Diagnoses (the hourly check): one row per diagnosis of a flagged row. The first five columns are the rule findings'
# own, so both can be matched with the answer key the same way.
#   scope                                 home, or phase for a verdict about a phase (missing energy): one row for
#                                         the phase, not one per flagged home
#   home_id                               the home concerned; empty when the scope is phase
#   verdict                               the verdict name (names in settings.py)
#   is_alarm                              does it raise an alarm? (every verdict except a real change in use)
#   main_reason, second_reason            the features with the two biggest pushes (SHAP)
#   suspected_homes                       for missing energy: the homes whose drop matches it, closest first, e.g.
#                                         "H07;H12"; empty when no home's drop matches
#   score                                 the forest's score (for a phase: its strangest flagged row's)
#   percent_of_normal_rows_less_strange   how unusual: "more unusual than 99.97% of 2018's normal rows"
#   verdict_confidence                    how often this verdict was right in practice; empty until practice
#   suspected_homes_confidence            for an alarm with suspected homes: how often the thief was among them in
#                                         practice; empty when it has none, and until practice
DIAGNOSES_COLUMNS = [
    "timestamp", "scope", "phase", "home_id", "verdict", "is_alarm", "main_reason", "second_reason",
    "suspected_homes", "score", "percent_of_normal_rows_less_strange", "verdict_confidence",
    "suspected_homes_confidence",
]
