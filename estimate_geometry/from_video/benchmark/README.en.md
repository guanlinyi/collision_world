# Did the 3D poses and the first contact pass on the same recording?

[Back to examples](../README.en.md) · [简体中文](README.md)

Run these commands at the repository root with Python 3.10 or newer. The scorer uses only the standard library. It recomputes errors from saved 3D boxes, recorded decisions and simulator references.

```sh
python -S -B estimate_geometry/from_video/benchmark/score.py
python -S -B estimate_geometry/from_video/benchmark/score.py --case G --frame 55
python -S -B estimate_geometry/from_video/benchmark/score.py --method repeated --policy conservative
python -S -B estimate_geometry/from_video/benchmark/score.py --group transfer --case Q
python -S -B estimate_geometry/from_video/benchmark/score.py --group repair --case Q
python -S -B estimate_geometry/from_video/benchmark/score.py --group combined --method aligned --case AH --frame 40
```

**G, step 55.** All three methods correctly reported a near miss. Propagating the first road-based height estimate through camera motion left a 5.60 cm centre error for the rear van, mostly in depth. Measuring height again from the road reduced the error on that same van and frame to 1.67 cm. The largest centre error in the clip then occurred at step 36 and measured 2.75 cm.

**Q, before and after.** The first estimator needed three dashed rows. Only two were visible, so it failed before either car could be placed. Adding the two solid boundaries recovered the camera. Use `--group transfer` or `--group repair` to distinguish the two evaluations of the same clip.

## Separate comparisons

The entries count clips passing both geometry and the exact contact decision. The first three result columns use the conditional decision with known vehicle and motion assumptions. The last uses the same repeated-height poses with the conservative decision. A dash indicates an untested combination.

| Group | Change | Axle | One road measure | Repeated | Repeated, conservative |
| --- | --- | ---: | ---: | ---: | ---: |
| development · A–N | Scale estimation on existing clips | 13/14 | 13/14 | 14/14 | 7/14 |
| transfer · O–R | Original method on two other road sections | 2/4 | 2/4 | 2/4 | 1/4 |
| repair · Q–R | Solid boundaries on the original failures | — | 2/2 | 2/2 | 2/2 |
| subtle · S–V | Very weak contacts paired with near misses at two sites | — | 3/4 | 4/4 | 0/4 |
| extension · W–Z | A 1.70 m shift along the road, then a different road with similar markings | — | 4/4 | 4/4 | 4/4 |
| stress · AA–AD | Reuse the approach from S–V, vary throttle after the encounter | — | 4/4 | 3/4 | 0/4 |
| combined · AE–AH | Repeat the weak-contact setup at the two sites from W–Z | — | 3/4 | 3/4 | 0/4 |
| shifted · AI–AJ | Move both cars and the camera 2 m along the road from AG and AH, then drive again | — | 1/2 | 1/2 | 0/2 |

C and E show the same drive with different lens settings, as do D and F. A–N represent 12 distinct drives. A drive passes only if all renderings pass. Q and R informed the repair, whereas W–Z are four subsequent drives. For S–V the conservative policy abstained four times despite all four clips passing geometry. Keep the cohorts separate. They do not estimate real-road performance.

**How can later actions affect the verdict?** AA–AD match S–V in both vehicles’ simulated poses through step 42. At steps 43–48 only, the rear vehicle has slightly more throttle and the front vehicle slightly less. Each group has two first contacts at step 40. For AB the repeated-height version passes geometry but abstains on contact. The comparison exposes sensitivity to later actions and measurement error. The four variants share their earlier approaches with the prior group.

**Can accurate boxes settle a weak contact?** In four new drives on previously seen roads, AE, AF and AG were near misses. AH had a contact at step 40. All four methods passed geometry on all four recordings, correctly identified the three near misses and abstained on AH.

**Two new drives.** The table retains the original procedure. AH in `combined` was used for diagnosis. On AI and AJ in `shifted`, both procedures submitted answers before scoring. Both correctly reported a near miss on AI. On AJ the baseline abstained and the revised procedure recovered the contact at step 40. Both clips passed geometry. Run `python -m estimate_geometry.from_video.contact.review` for the [separate motion comparison](../contact/README.en.md) with the repeated-height poses fixed.

## Acceptance criteria

A single moving camera captures 100 CARLA frames at 3840 × 2160 and 20 Hz, indexed from zero. Each clip requires 21 distinct samples with both cars present, including the first physics contact callback between the pair or the step of closest 3D box centres for a near miss. The other 79 frames have no geometry score here.

| Field | Error | Maximum over the clip |
| --- | --- | ---: |
| `road_cm` | 3D box-centre distance in local road coordinates | 5 cm |
| `camera_cm` | 3D centre distance in the current camera frame, right/down/forward | 5 cm |
| `depth_cm` | Absolute error along the optical forward axis | 5 cm |
| `relative_cm` | Norm of the difference between the two rear-to-front camera-space vectors | 5 cm |
| `sides_cm` | Worst front, back or lateral extent error from projecting all eight corners onto the reference vehicle's road axes | 5 cm |
| `heading_deg` | Smallest angle between projected forward directions in the road plane | 2° |

`exact` requires the first native contact step, with no one-step tolerance, or an explicit clear decision. Later contacts do not affect this label. `joint` requires both geometry and the exact event. `wrong`, `unknown` and `missing` remain in the denominator. Add `--json` for per-clip records, or combine it with `--frame` to inspect signed prediction-minus-reference components.

## Pose estimation and contact decisions

- `axle` uses a known front-car wheelbase. `once` uses 3.50 m between adjacent marking centres to obtain the first camera height and propagates it through visual motion. `repeated` updates height at selected exposures with usable road observations. All assume known vehicles and a locally straight, flat road.
- Two more comparisons are available in `combined`. `aligned` keeps the repeated heights and uses marking endpoints to refine camera orientation and horizontal motion. `standing` then measures the box centre above the ground from the original eight static reference views per vehicle before refitting the cars. Peak relative-position error fell from 1.88 to 1.51 cm, while peak camera-frame centre error rose from 1.88 to 2.14 cm. Report each method across the entire group.
- `initial` is the first decision. `ground` checks whether points used to compensate background motion could lie above the road and re-evaluates motion. The default `conditional` can use extra motion evidence only when both earlier decisions are unresolved and the required measurements exist. It uses later frames. `conservative` is a separate recorded decision. The scorer does not repeat video tracking.
- The [camera](../camera/README.en.md), [pose](../pose/README.en.md) and [motion](../contact/README.en.md) examples recompute specific stages. Full detection, segmentation, tracking and temporal inference are outside this release.

## Numeric data

The [catalog](data/catalog.json) lists compressed byte counts, SHA-256 digests, clips and methods. Each gzip contains UTF-8 JSON with `schema` 1. Keys in `films` identify recordings. A `drive` is the first 16 hexadecimal digits of the SHA-256 of the vehicle types, pose history and driving commands. `road` is a site identifier. `first_contact` is the first step or null. `closest_step` minimizes centre distance.

Each entry in `runs` contains `decisions` and `frames`, or a failure reason. Both `estimate` and `reference` list the rear vehicle first. Positions use metres. `forward_xy` is the heading projected onto the road. References are for [scoring](metrics.py). Run the independent tests with `python -S -B -m unittest discover -s estimate_geometry/from_video/benchmark`.
