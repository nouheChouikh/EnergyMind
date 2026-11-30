"""check_hour(): the new hour + the memory → results, and the new hour's rows for the memory."""

# To be built: check_hour() runs one hour through preparation, rules, features, forest, diagnosis and incidents,
# and returns the results with the new hour's rows to add to the memory and the updated last usuals.
# The caller keeps the memory (the operator app live; evaluation/shared/replay.py in practice and the final test)
# and starts it from the first memory stored in the trained model.
# During learning there is no forest yet: learning.py's check_hour_during_learning does the same hour up to the
# features, and decides trust with the learning rule instead.
