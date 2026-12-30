# Follow-up test: climate inputs outside the training range

Written 30 Dec 2026, before any of these variants was trained or scored. The reason for the test is the weak 2022 result
of MFPIT, so it is a post hoc test, and the paper says so. The main result table keeps the original networks.

Climate = channels 2-7 (rain, ET, max and min temperature, soil moisture, runoff). "Monthly mean" = mean of the training
years 2001-2017 for the same cell and calendar month.

Variants of MFPIT (skip connections, no physics term, seeds 0-2, all other settings unchanged):
- base: as published in the main table
- clip: each climate value is limited to the range of the 17 training years for the same cell and month. Training data do
  not change, so the trained base networks are used and only the threshold is chosen again
- drop: in training, the climate channels of a sample are replaced by the monthly mean with probability 0.5
- drop + clip
- mean: climate always replaced by the monthly mean, in training and use (no year-specific climate)

Choice, with the validation years 2018-2019 only (thresholds too): the highest mean over seeds of
  0.5 * IoU(real climate) + 0.25 * IoU(climate anomalies x 3) + 0.25 * IoU(climate anomalies x -3)
where the threshold comes from the real climate, and rain, ET, soil moisture and runoff cannot fall below zero.
The 2022 scores are not computed before this choice.

Then the chosen treatment is applied in the same way to U-Net and CNN-LSTM (three seeds each), and also to the tree models if it
only changes the inputs (clip). All are scored on 2020, 2021 and 2022. The result is reported whether or not it helps.

## Choice (30 Dec 2026, before scoring 2022)

"mean" has the highest score (0.883; drop + clip 0.876, clip 0.875, base 0.869, drop 0.869), also on the real climate alone (0.883 against 0.877).
Addition to the plan: the tree models are also refitted with this treatment, because it is cheap and makes the comparison complete.
