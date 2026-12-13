# Estimating first contact from two vehicles' motion

[简体中文](README.md) · English

A single frame can make a near miss look like a light graze. Here you can compare three possible explanations for motion measured in eight CARLA clips. The closest match can still leave the timing unresolved.

## Run

From this directory, use Python 3.10 or newer and NumPy. The demo runs on CPU without videos, a CARLA server or model downloads.

```sh
python -m pip install "numpy>=2.2,<3"
python demo.py --history
python -m unittest -v
```

Each step lasts 0.05 s. Step 0 marks the first visible step of sustained acceleration by the front vehicle. The simulator contact records below are for evaluation only.

| Sample | Recorded contacts | Independent candidate | Support |
| --- | --- | --- | ---: |
| micro_1 | none | clear | 0.885703 |
| micro_2 | +3 | +3 | 0.940185 |
| boundary_1 | +2, +3 | +2 | 0.993901 |
| boundary_2 | +3 | unknown | 0.566310 |

A result of `+2` puts first contact 0.10 s after launch. It says nothing about later contacts. In the last row both the leading class and the closest trajectory favor +3, but +2 still fits well enough to leave the result open.

## Candidate and original decision

- `motion.estimate(observation)` reports a candidate, a reason, the class of the nearest trajectory and relative model support.
- `motion.decide(observation, previous, motion_status)` preserves any existing definite answer, including mistakes. It can supplement `unknown` only with eight-position observations and an upstream motion status of `supported` or `competing explanations`. In the demo, micro_1 stays clear and micro_2 changes from unknown to +3. The conservative decision is untouched.

The first four examples reproduce one motion analysis step. The micro observations come from single-clip geometry estimates. The boundary observations come from an earlier five-frame experiment and contributed to the error estimates. They are development examples. The module starts with numbers and does not recover cameras, poses or launch times from video.

## How later evidence changes the leading explanation

Add `--history` to follow the leading hypothesis as later displacements enter the fit. In both clips the detected acceleration starts at step 37 and the first physical contact occurs at 40. The original procedure became uncertain after checking background motion. A previous definite answer prevented a second look. These two diagnostic examples leave the [benchmark](../benchmark/README.en.md) decisions intact.

| Last included step | 43 | 47 | 51 | 65 | 89 |
| --- | ---: | ---: | ---: | ---: | ---: |
| review_V, one height | clear 0.228 | clear 0.263 | +3 0.503 | +3 0.871 | +3 0.957 |
| review_AB, repeated heights | +3 0.393 | +3 0.208 | +3 0.489 | +3 0.898 | +3 0.978 |

The leading hypothesis for V changes from a near miss to a first contact at step 40. In AB the leading class stays the same but its support initially drops. Each entry reports the lower weight under two priors in this limited motion family. A weight of 0.957 does not establish a 95.7% real-world chance of contact. Each prefix is evaluated once without carrying its evidence forward twice. The observations and geometry come from an offline video pipeline. This table traces the motion calculation retrospectively.

## Which samples are actually required?

Each clip has 100 frames and 21 selected 3D estimates. The observed launch in AH and AJ is step 37. The original procedure required steps 35 through 44. Neither clip had a 3D estimate at step 44, so both were left undecided.

The early calculation uses steps 36 through 43. All eight were present. Later observations come from steps 50, 64 and 88. Step 46 is only nine steps after launch, too early for the late block. No missing pose is filled in.

| Last included step | 43 | 50 | 64 | 88 |
| --- | ---: | ---: | ---: | ---: |
| review_AH, diagnostic clip | clear 0.271 | clear 0.373 | +3 0.782 | +3 0.969 |
| transfer_AJ, 2 m shift | clear 0.357 | clear 0.484 | +3 0.709 | +3 0.957 |

Both contacts at step 40 are inferred retrospectively. From the repository root, recompute the decisions from cached early residuals and later displacements, then score the same 3D boxes.

```sh
python -m estimate_geometry.from_video.contact.review
```

The [comparison](review.py) uses [recorded launch times and motion status](review_inputs.json) and supplements only unresolved cases. The diagnostic group changes from 3/4 to 4/4. The two subsequent drives change from 1/2 to 2/2, with the supplement triggered only on AJ. Conservative counts stay at 0/4 and 0/2. The new drives test one position on the same road with the same vehicles and controls.

## Calculation

1. [Observations](observations.json) use rear, front order. Subtract the straight line joining steps −1 and +6 from the front-minus-rear longitudinal position. This leaves six interior residuals. Each micro, review or transfer sample has four rows of `chords_mm`, with each row tracking a common set of image points through eight positions and correcting for background motion. Take the column medians. For boundary clips, invert the six `second_differences_mm` from five-frame windows with both endpoints fixed at zero. Later displacements in `late_cm` are measured from step −1 at the times in `late_steps`.
2. [Reference responses](responses.csv) contain 390 trajectories in 30 groups from separate CARLA runs varying initial spacing and subsequent driver input. Each row lists displacements in cm. The columns `profile`, `first` and `control` give the group, first contact offset (0 means clear) and input strength. The estimator interpolates between adjacent controls within each group, accounting for correlated errors within the early and late measurements.
3. [The estimator](motion.py) integrates over each interval with 64 midpoints and checks the result analytically. It evaluates the leading class under clear priors of 0.2 and 0.8, splitting the remaining weight evenly between contact times. The lower of these two weights is **model support, not a calibrated probability**. Both integrations must agree at support of at least 0.8. The nearest trajectory must belong to the same class, with standardized RMS error at most 1.8.
4. This model covers one family of straight 20 Hz approaches and three sampling schedules. Median step lengths over the three steps before launch (`before_cm`) and launch step lengths (`launch_cm`) must fall in the reference ranges in the code. Limits are 2° of heading change and 20 cm of lateral displacement. Contact requires closing motion before the proposed step, a body-to-body pair and an estimated gap lower bound within an empirical allowance of 6.088 cm. This veto alone cannot establish contact. Both measurement methods share an empirical covariance. Other vehicles, cameras and maneuvers remain unverified.
