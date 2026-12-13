# Fictional recall observations

All rows are original simulator output, licensed under this repository's MIT license. No private learning records or personal identifiers are included. IDs encode generator seed, fictional card number and observation number.

- synthetic_training.csv: 1,200 rows from 300 cards (seed41), features, binary outcome and card ID.
- test_audit.csv: 400 rows from 100 different cards (seed10041), features, outcomes, card IDs, model and baseline scores.
- example_curve.csv: the fixed example difficulty 0.5/practice count 5 at quarter-day delays from 0.25 to 30 days.
- metrics.json: full-precision results and protocol.

Run `python evaluate.py` to reproduce. CSV continuous values are rounded to eight decimal places; fitting and evaluation use full-precision generated values. The hidden card offset and simulator probabilities are never model inputs. Four rows share a card's difficulty and offset; train/test generator calls use disjoint cards. No claim is made that the invented formula or scores describe a real person's recall. See README.md for the complete formula and limits.
