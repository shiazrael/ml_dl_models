# Combined private dataset

The folder contains pseudonymised combined records for five contributors covering 26 October–13 November 2026.

- 95 daily rows and 1,194 app-level rows are retained across participant IDs P01–P05.
- P05 has 19 daily rows and 114 app rows. The contributor confirmed these are real records, so they are included in the primary model. The original CSV label `simulated_from_self_reported_average` is retained in `original_data_source_label` and in `source_files/` for audit; the combined `data_source` value is `user_confirmed_real_records`.
- The primary model uses all 95 daily rows and 1,194 app rows across five contributors.
- `ee_daily_metrics.csv` was byte-identical to `ee_daily_metrics (1).csv`; the daily records were included once.
- Original contributor files are kept in `source_files/` with neutral filenames. Their field layout and source labels are preserved there.
- The combined files standardise dates and column names and add participant IDs, source-file IDs, simulation flags, and original source labels. Both phone-hour source fields are retained; `phone_hours` uses `Phone Hours` where supplied and `Total Phone Hours` for P05.
- App durations are summed by participant and date for app-log and social-media features. The model uses the daily phone-hour summary, app-derived social-media hours, sleep, and stress to predict the productivity score.

This dataset includes individual app use and self-reported wellbeing information. Keep it within the project group. Do not publish the row-level files to Kaggle or GitHub unless every contributor has given informed permission and the course rules allow it. Participant IDs reduce direct identification but do not make the records anonymous.
