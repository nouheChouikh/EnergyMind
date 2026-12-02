"""Learns from the dataset's 2018 (the learning year) and saves the trained model.

Run from the repository root, with .venv active:
    python detection/evaluation/run_learning.py

Writes detection/outputs/saved_model/ (committed: the operator app loads the model from there), then prints what it
read and what it learned, to compare with what we expect. Takes about 30 minutes.
"""

import time  # time.time(): the clock, in seconds, to measure how long learning takes

from detector import learn, save_model  # the detector's front door
from shared import paths  # where the saved model goes
from shared.dataset_files import read_learning_year


def main():
    """Reads the learning year, learns from it, saves the trained model, and prints what it read and learned."""
    started_at = time.time()

    # 1. Read the learning year, and show which hours arrived: learning must see 2018 and nothing else.
    home_readings, transformer_readings, street_wiring, hourly_context = read_learning_year()
    print("Read:")
    print(f"  home readings: {len(home_readings):,} rows, "
          f"from {home_readings['timestamp'].min()} to {home_readings['timestamp'].max()}")
    print(f"  transformer readings: {len(transformer_readings):,} rows, "
          f"from {transformer_readings['timestamp'].min()} to {transformer_readings['timestamp'].max()}")
    print(f"  hourly context: {len(hourly_context):,} rows, "
          f"from {hourly_context['timestamp'].min()} to {hourly_context['timestamp'].max()}")
    print(f"  street wiring: {len(street_wiring)} homes")

    # 2. Learn. The rules and the replay judge every hour of the year, one after another: about 30 minutes.
    #    (flush=True: show this line now, not when the script ends.)
    print("Learning (about 30 minutes)...", flush=True)
    trained_model = learn(home_readings, transformer_readings, street_wiring, hourly_context)

    # 3. Save the trained model.
    save_model(trained_model, paths.SAVED_MODEL_FOLDER)

    # 4. What it learned.
    training_rows = trained_model.training_rows_with_scores
    homes_memory = trained_model.homes_memory
    print("Learned:")
    print(f"  training rows: {len(training_rows):,}, from {training_rows['timestamp'].min()}")
    print("  losses fit (expected losses = a + b x E², per phase):")
    print(trained_model.losses_fit.to_string(index=False))  # to_string(index=False): the table, without row numbers
    print("  each number of trees tried, and the share of flags that stayed the same:")
    print(trained_model.tree_doubling_results.to_string(index=False))
    print(f"  kept forest: {len(trained_model.forest.estimators_)} trees")
    print(f"  T: {trained_model.threshold:.4f}")
    print(f"  first memory: {len(homes_memory):,} home rows and {len(trained_model.phases_memory):,} phase rows, "
          f"from {homes_memory['timestamp'].min()} to {homes_memory['timestamp'].max()}")
    print(f"  last usuals: {len(trained_model.last_usuals):,}")
    print(f"Saved into {paths.SAVED_MODEL_FOLDER}:")
    for file in sorted(paths.SAVED_MODEL_FOLDER.iterdir()):  # iterdir(): every file in the folder
        print(f"  {file.name}: {file.stat().st_size / 1_000_000:.1f} MB")  # st_size: the file's size in bytes
    print(f"Took {(time.time() - started_at) / 60:.0f} minutes.")


# Run main() when this file is run as a script (python run_learning.py), not when another file imports it.
if __name__ == "__main__":
    main()
