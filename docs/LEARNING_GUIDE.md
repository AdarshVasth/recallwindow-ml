# Learn RecallWindow in one hour

## 1. Separate a simulator from evidence (10 minutes)

Read the invented formula in generate. It produces fictional outcomes so you can implement an ML pipeline without private data or paid services. It does not show how a real person's memory works. Then read fit: the classifier receives only features and sampled labels, not the hidden simulator probability or card offset.

## 2. Trace constrained boosting (15 minutes)

The binary classifier builds small trees that reduce log loss. Its monotonic constraints are [-1,-1,+1] for delay, difficulty and prior practice count. Fix two inputs and move the third. A longer delay cannot raise the predicted score; a larger practice count cannot lower it. These directions are supplied by the programmer, not inferred scientific results. Probabilities can be flat because tree leaves are piecewise constant.

## 3. Understand group separation (10 minutes)

Each card appears four times with shared difficulty and hidden offset. A random row split would put related observations in training and test. Here entirely different card groups generate the test set. Inspect test_card_separation_and_reproducible_data and the test spying on fit calls. No evaluation or curve operation may refit the classifier.

## 4. Work through the window (10 minutes)

For delays [0.25,0.5,0.75,1] and scores [0.9,0.8,0.6,0.4], a target of 0.8 gives last sampled day 0.5. A target of 0.95 is never reached. A target of 0.3 remains met at the end of the grid. None of these answers provides an exact continuous crossing or real study recommendation.

## 5. Audit scores and interface (15 minutes)

Run evaluate.py and inspect data/test_audit.csv. Compute mean (score - outcome)^2 for Brier score. Compare with the constant training-prevalence baseline. Change the concept title in the app: the rehearsal prompt changes, while model curves do not, because text is not an input feature.

## Interview questions

1. Which model parameters are learned, fixed or imposed as constraints?
2. Why doesn't monotonicity prove calibration or causality?
3. Why should repeated observations of a card remain in one split?
4. How do Brier score, log loss and threshold accuracy differ?
5. Why can a grid crossing return no day or reach a range limit?
6. Why is synthetic benchmark accuracy insufficient evidence for real learners?
7. What would a consented, well-designed evaluation need before personal predictions were appropriate?

## A careful extension

Start with a separately defined, opt-in local logging design and a clear outcome rubric. Do not upload personal learning records. Reserve whole learner/card groups and later time blocks for evaluation, use validation data for choices, compare non-ML baselines, and test calibration and subgroup variation. Keep this repository's synthetic claims separate from any future real-data study. For a small coding extension, add hand-entered actual outcomes to a local-only dashboard without changing the trained model or making effectiveness claims.
