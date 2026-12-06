"""Every value chosen by people: limits, windows, names (the detector's only settings file).

Values learned from data never go here: they live in the trained model.
Each part of the detector adds its own values when it is built.
"""

# ----------------------------------------------------------------------------- the street
# The transformer's three phases, in the order used everywhere.
PHASES = ("A", "B", "C")

# ----------------------------------------------------------------------------- types of day (plan step 4)
# Holidays join weekends: 4 weeks rarely hold more than one or two holidays, too few for a median of their own.
DAY_TYPES = ("weekday", "weekend_or_holiday")

# ----------------------------------------------------------------------------- the usual (plan step 4)
# The usual is the median of the same hour, on the same type of day, over this many calendar days before the new
# hour, using trusted rows only. Calendar days keep the comparison in the current season.
USUAL_WINDOW_DAYS = 28
# With fewer trusted values than this, there's no median: the last usual remembered is used instead.
USUAL_MIN_VALUES = 3
# The usuals' names in the last usuals table (column usual_of, see data_formats.py). Each one is also the start of
# its feature's name: consumption -> consumption_vs_usual, and so on.
USUAL_OF_CONSUMPTION = "consumption"  # a home's kWh
USUAL_OF_VOLTAGE_GAP_WITH_NEIGHBOURS = "voltage_gap_with_neighbours"  # a home's voltage − its neighbours' median
USUAL_OF_TRANSFORMER_VOLTAGE = "transformer_voltage"  # a phase's voltage, measured by the transformer

# ----------------------------------------------------------------------------- the forest's features (plan step 4)
# consumption_vs_usual = the log (base 2) of: this hour's kWh / the home's usual kWh.
#   0 = as usual, +1 = double, -1 = half: a drop gets as much room as a rise.
# Before dividing, this hour's kWh and the usual are each raised to this minimum if they are below it.
#   Raising the usual stops a tiny usual from making a rise look huge. A usual of 0.01 kWh, a reading of 0.1 kWh:
#     without the minimum: 0.1 / 0.01 = 10 (log 3.3)
#     with the minimum:    0.1 / 0.05 = 2  (log 1)
#   Raising this hour's kWh stops a tiny reading from making a drop look huge (the log blows up tiny numbers).
#   A usual of 0.05 kWh, a reading of 0.001 kWh:
#     without the minimum: 0.001 / 0.05 = 0.02 (log -5.6; and a reading of 0 would have no log at all)
#     with the minimum:    0.05 / 0.05 = 1     (log 0, as usual)
#   A real drop still shows: a reading of 0 against a usual of 1 kWh gives 0.05 / 1 = 0.05 (log -4.3).
# Why 0.05 kWh: about what a fridge alone uses in an hour. A lived-in home's usual is generally above it, so the
# minimum acts on homes that are practically empty at that hour.
# Checked on 2018 (on the plain ratio, before the log): it replaced the usual on 3.25% of the training rows (more than
# half those rows belong to just 5 homes), mostly between 2:00 and 7:00. The year's 10 biggest ratios are real uses of
# 2.4 to 4.8 kWh in near-empty homes, which it shrank.
CONSUMPTION_MINIMUM_KWH = 0.05

# ----------------------------------------------------------------------------- the forest
# Each tree learns from this many random rows. 256 is the method's default: its authors (Liu, Ting and Zhou, 2008)
# saw detection stop improving around it, and with more rows a strange row has more look-alikes around it, so it
# takes more cuts to isolate. Only practice can test it on our street (the learning year has no answers).
ROWS_PER_TREE = 256

# All the forest's random choices (which rows each tree draws, which feature it cuts, where) start from this number.
# Its value doesn't matter; keeping it fixed means the same rows always give the same forest.
FOREST_SEED = 0

# One tree is a gamble: a normal row can be isolated early by luck. Averaging many trees cancels the luck.
# Learning chooses how many trees: it starts here (the method's default) and doubles them with the same seed
# (200, 400, 800...), so each bigger forest is the smaller one plus as many new trees.
STARTING_NUMBER_OF_TREES = 100
# It stops when at least this share of the bigger forest's flagged rows were already flagged by the smaller one
# (at most 1 flag in 20 still moves), and keeps the bigger forest.
SHARE_OF_FLAGS_UNCHANGED_TO_STOP = 0.95
# It never goes past this many trees (16 times the default), so it can't run forever. If the flags still move here,
# learning records by how much.
MAXIMUM_NUMBER_OF_TREES = 1600

# T, the score below which a row is flagged, starts where this share of the training rows score below it.
# Learning treats its training rows as normal, so each of them below T would be a false alarm.
# 0.001 = 1 row in 1,000: about 2 flagged rows a day on a street of 75 homes (75 × 24 = 1,800 rows a day).
# Practice, which has the answers, tunes it.
SHARE_OF_TRAINING_ROWS_BELOW_THRESHOLD = 0.001

# ----------------------------------------------------------------------------- the diagnosis: naming the home
# When energy is missing on a phase, the diagnosis looks for the home whose drop below its usual matches it. Both are
# added up over the newest NAMING_WINDOW_HOURS hours: one hour wobbles too much to name anyone, while over 24 hours a
# theft keeps adding up and honest ups and downs cancel out.
NAMING_WINDOW_HOURS = 24
# A home is named when its drop is within this share of the missing energy, either way. 0.3 is 30%: for 4.0 kWh
# missing, a drop from 2.8 to 5.2 kWh. A home hiding 4.0 kWh shows a drop of about 4.0; the 30% leaves room for its
# own normal ups and downs. A starting value: practice tunes it.
NAMING_MATCH_TOLERANCE = 0.3
# Nobody is named unless the missing energy is more than this share of what the phase received over the same hours.
# 0.01 is 1%. Honest hours stay well below it once added up over 24 hours (it is noise), and with a tiny amount the
# 30% zone is tiny too, so an honest home could land in it by luck. One home hiding most of its use is about 2 to 3%
# of its phase. A new theft is still flagged at once; it gets a name once enough energy has gone missing.
NAMING_MINIMUM_MISSING_SHARE = 0.01

# ----------------------------------------------------------------------------- definition rules (plan step 2)
# Stuck meter: the whole reading (kWh, V and I) identical this many readings in a row (one reading per hour).
# Honest meters repeat their whole reading at most 3 readings in a row (dataset checks, 2018).
STUCK_MIN_IDENTICAL_READINGS = 4

# Impossible energy: more than this many times the home's contracted power, in one hour.
# Honest 2018 maximum: 1.29 times (12 homes went slightly over, mostly for a single hour).
IMPOSSIBLE_KWH_FACTOR = 1.5

# "Nearly all", the same in every street rule:
#   - outage: nearly all of a phase's homes show no voltage while the transformer phase reads 0;
#   - transformer meter wrong: nearly all of them show voltage while the transformer phase reads 0;
#   - all meters missing: nearly all of the street's meters sent nothing (one data link failure, not many
#     separate broken meters).
# One or two odd meters (e.g. stuck on their last value) can't block a clear verdict. When the homes disagree
# among themselves (between 10% and 90%, e.g, 45%), no street rule fires: the evidence contradicts itself.
NEARLY_ALL_SHARE = 0.9

# ----------------------------------------------------------------------------- sags and surges
# A sag (the grid's voltage drops) or a surge (it rises) shows on the transformer's voltage, upstream of every home.
# The rule compares each phase's transformer voltage with its usual, once the usual is known. Its two limits are
# this many times the transformer's largest moves away from its usual in the learning year:
#   learning year 2018: largest moves -1.70 V and +1.45 V, so a sag is more than 5.10 V below its usual, and a surge
#   more than 4.35 V above.
# Why 3: a normal year never went past 1 time, so a normal hour stays well clear of 3 times.
# Why a rule and not the forest: the forest can't tell a move just past what it learned from a far bigger one (it
# gave the same score to -3 V and -45 V), and in practice it named none of the 6 real sags and surges. Checked in
# practice: those 6 moved between 8.4 V and 45.3 V from the same hours a day earlier, all past these limits.
SAG_AND_SURGE_LIMIT_MULTIPLIER = 3

# ----------------------------------------------------------------------------- the night check (meter voltage drift)
# Before calling a home's voltage reading drifted, the diagnosis looks at the home's last night
# (diagnosis/night_gap_check.py). On a cold evening, heavy use further down the cable lowers the voltage along it, so a
# home's gap with its neighbours moves while its meter is fine. At night almost nobody uses power, the cable carries
# little current, and that tilt disappears; a drifted meter's error stays. November 2019 (a practice month): H055,
# meter fine, was 2.70 V off its usual gap in the evening but 0.25 V at night; H070, a real drift, was 6.03 V off in
# the evening and 5.93 V at night.
# The night hours: 01:00 to 05:00. A home's last night is its newest 5 of them (one whole night).
NIGHT_HOURS = (1, 2, 3, 4, 5)
# A home's gap was normal last night when it stayed within this percentile of the learning year's night hours'
# distances from their usual gap, either way. 99: only 1 normal night hour in 100 strays further (2018: 1.10 V).
# Chosen before looking at practice. 95 (2018: 0.78 V) was then compared on November: it kept 5 more false alarms
# and named one real drift 10 hours sooner.
NORMAL_NIGHT_VOLTAGE_GAP_PERCENTILE = 99

# ----------------------------------------------------------------------------- energy missing (under-reporting)
# A phase's energy is a little off even in honest hours (meters' small errors, cable losses a little off the expected
# ones): in 2018, its unexplained energy stayed within ±0.76% in 99% of the hours, and within ±1.04% in 99.9%. The
# forest learned that, so it finds a phase 0.9% off very strange. In practice, 43 energy-missing alarms were false:
# their phases were only 0.65% to 1.44% off (0.86% in the middle), against 1.94% in the middle for the 208 right ones.
# So energy counts as missing only beyond this percentile of the learning year's unexplained energies, either way.
# 99.9: only 1 honest hour in 1,000 strays further (2018: 1.04%), the same share as T (1 normal row in 1,000 below it).
NORMAL_UNEXPLAINED_ENERGY_PERCENTILE = 99.9

# ----------------------------------------------------------------------------- input checks (plan step 1)
# What the median reading must look like, to catch wrong units.
HOME_VOLTAGE_MEDIAN_RANGE = (200.0, 260.0)  # volts on a 230 V network (kilovolts would be near 0.23)
HOME_KWH_MEDIAN_RANGE = (0.01, 5.0)  # kWh per hour for a home (Wh would be in the hundreds)

# ----------------------------------------------------------------------------- verdict names
# Given by the definition rules. Same names as the dataset's expected verdicts, so matching is exact.
VERDICT_MISSING_ONE = "missing_data_one_meter"
VERDICT_MISSING_ALL = "missing_data_all_meters"
VERDICT_IMPOSSIBLE = "impossible_value"
VERDICT_STUCK = "stuck_meter"
VERDICT_OUTAGE_PHASE = "outage_phase"
VERDICT_OUTAGE_STREET = "outage_street"
VERDICT_TRANSFORMER_METER = "transformer_meter_problem"  # the transformer's own meter is wrong
# Given by the sag and surge rule (rules/sag_and_surge_rules.py), once the transformer's usual is known.
VERDICT_VOLTAGE_SAG = "voltage_sag_upstream"  # the transformer's voltage dropped: a grid event, upstream of the homes
VERDICT_VOLTAGE_SURGE = "voltage_surge_upstream"  # the transformer's voltage rose
# Given by the diagnosis (a flagged row's two main reasons, matched to a pattern). Where the dataset has the same
# kind of problem, the same name as its expected verdict.
VERDICT_UNDER_REPORTING = "under_reporting"  # energy missing on the phase (with its suspected homes, if any match)
VERDICT_METER_VOLTAGE_DRIFT = "meter_voltage_drift"  # one home's voltage reading is off, while its use is normal
# A real change in use: the home's use changed with every kWh accounted for, or the street's own use moved the
# transformer's voltage a little. Logged, no alarm.
VERDICT_REAL_CHANGE = "normal_real_change"
VERDICT_UNKNOWN = "unknown"  # no pattern fits: a person decides
# The claim an alarm with suspected homes makes: "the thief is among these homes". It isn't a verdict, so the
# confidence table gives it a row of its own, apart from under_reporting's (incidents/confidence.py).
CLAIM_SUSPECTED_HOMES = "suspected_homes"

# ----------------------------------------------------------------------------- scopes
# Where a finding sits.
# home, phase and street: same names as the dataset's scope column.
# transformer: the transformer's own meter (a problem the dataset never injects).
SCOPE_HOME = "home"
SCOPE_PHASE = "phase"
SCOPE_STREET = "street"
SCOPE_TRANSFORMER = "transformer"

# ----------------------------------------------------------------------------- trust states (plan step 4)
# Every home row and phase row in the memory carries one of these. Only trusted rows feed "usual".
#   trusted:    checked and found normal, a real change in use, or an estimated reading (the utility's own value)
#   untrusted:  a rule caught it, a street finding covers it, or it was diagnosed as a fault or "unknown"
#   unchecked:  one of its features couldn't be computed, so nobody knows whether it's normal
TRUST_TRUSTED = "trusted"
TRUST_UNTRUSTED = "untrusted"
TRUST_UNCHECKED = "unchecked"
