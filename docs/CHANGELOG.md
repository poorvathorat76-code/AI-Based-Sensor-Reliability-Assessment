# Update: unified diagnosis and dashboard readability

- Removed the separate single-sensor and multi-sensor diagnosis modes. Any number of physical sensors can now be selected in one scenario.
- Added conditional-neighbour relationship checks. Each sensor is compared with an expected value estimated from authentic historical snapshots with similar readings from the other 13 channels.
- Added a configurable what-if hold duration (1, 5, 15 or 30 seconds), followed by up to 30 seconds of unchanged authentic recorded data.
- The verdict now distinguishes a likely isolated sensor measurement anomaly, a temporary process disturbance, a persistent operating-envelope deviation, a sensor reading requiring observation, and inconclusive / within-reference cases.
- The diagnosis is not determined by sensor count. It uses the changed sensor relationships, the Isolation Forest pattern score and temporal recovery evidence.
- Component-condition predictions are displayed separately for the original recorded cycle and compared with the dataset's recorded component labels. A short what-if override is not misrepresented as a full-cycle component-condition change.
- Added speedometer-style gauges for the selected sensor and all 14 physical channels.
- Increased typography size and contrast, simplified dashboard names and added clearer scenario instructions.

The project still uses exactly two fitted ML models: one joint-state Random Forest and one Isolation Forest. Conditional-neighbour analysis is a transparent statistical calculation, not a third fitted ML model.
