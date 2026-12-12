# Suggested project demonstration

## Demonstration 1 — Authentic recorded operation

1. Open the Digital Twin dashboard.
2. Show the 14 physical sensor nodes and the primary working / secondary cooling-filtration circuit representation.
3. Select a sensor node and point out its unit, sampling frequency and dataset-reference index.
4. Open Sensor readings and start the 20-second recorded-cycle replay.
5. Explain that each cycle is an authentic 60-second ZeMA recording and the browser is advancing through recorded cycles, not connected to live equipment.

## Demonstration 2 — Sensor gauges and recorded readings

1. Open Sensor readings and select different channels.
2. Point out the speedometer-style gauge and the authentic 60-second trend.
3. Explain that the dial scale is the selected sensor's recorded cycle range, not a certified safe/unsafe threshold.
4. In the Machine Overview dashboard, show the 14-channel gauge overview.

## Demonstration 3 — Unified what-if diagnosis

1. Open Sensor readings. Select any combination of sensors; do not choose a separate single-sensor or multi-sensor diagnosis mode.
2. Enter changed values and choose a hold duration (1, 5, 15 or 30 seconds).
3. Run the AI assessment.
4. Show the conditional expected-vs-observed relationship table and identify which sensor disagrees most with its peers.
5. Show the next up-to-30-second authentic recorded follow-up and whether the selected readings return near baseline.
6. Demonstrate that one isolated sensor mismatch can be flagged even if several sensors are selected, while several changed channels that recover are treated as a temporary process disturbance.
7. Explain that a persistent multichannel inconsistency is an operating-envelope deviation requiring investigation, not confirmed proof of a machine fault.

## Demonstration 4 — Repeated anomaly and maintenance prioritisation

1. Run several what-if assessments that indicate a likely sensor measurement anomaly against the same sensor.
2. Open Maintenance.
3. Show the event count, priority index and suggested inspection steps.
4. Explain that the dataset does not contain verified sensor replacement labels, so the dashboard prioritises human inspection rather than claiming an automatic replacement prediction.

## Viva points

- The prototype contains exactly two project-level ML models.
- The Random Forest predicts four labelled component conditions as one joint state.
- The Isolation Forest evaluates synchronized 14-sensor snapshots with cycle position; conditional-neighbour statistics compare each sensor against the other 13 channels.
- Sensor-specific diagnosis combines the model output with temporal return-to-baseline checks and channel relationship evidence.
- Authentic data and what-if overrides are kept separate.
- Dataset-specific findings are not automatically transferable to other machines.
