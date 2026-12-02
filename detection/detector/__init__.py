"""The EnergyMind detection system: learns what a normal street looks like, then checks one hour at a time.

It never runs on its own: callers (evaluation now, the operator app's backend later) pass tables in
and get results back.
"""

# Front door: the public functions callers use, imported here as each one is built (check_hour and
# apply_operator_decision come later). There is no start_memory: the first memory comes inside the trained model.
from detector.learning import learn  # a learning year's readings → the trained model
from detector.trained_model import load_model, save_model  # the trained model, saved into a folder and read back
