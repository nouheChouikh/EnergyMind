"""The trained model: what learning produced, plus what is stored with it; saved and loaded here."""

# To be built:
#   learned from normal history: the losses fit (a and b of each phase), the forest, T, the learning year's scores,
#     and the first memory: the last 28 days of home and phase rows (with their gap and trust) and the last usuals,
#     as the replay of the learning year leaves them. The caller hands it to check_hour() for the first new hour,
#     so practice, the final test and live all start where learning ended.
#   stored with it, not learned: the street wiring it was trained on (the model only fits that wiring),
#     the confidence table (filled by practice), and the settings and library versions used
#   save_model() and load_model(), into and from a folder the caller chooses:
#     the only detector file allowed to write and read files
