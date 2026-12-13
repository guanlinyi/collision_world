# Reconstructing two vehicles without supplied camera calibration

[Project](../../README.en.md) · [简体中文](README.md)

A van follows a car. The image tells us where each outline ends. To judge contact, we also need to place both vehicles in 3D.

![Two 3D shape fits projected onto the same pair of observed outlines](pose/comparison.svg)

Dashed lines follow the segmented silhouettes. Coloured lines show the projections of the fitted 3D shapes. Holding the camera and observed contours fixed, replacing rectangular boxes with measured vehicle profiles reduced **the relative position error from 54.00 cm to 3.47 cm on this frame**. The numbers come from the simulator's reference positions. A single pose comparison cannot establish physical contact.

## What you can reproduce

Use Python 3.10 or newer from the repository root. The [numerical benchmark](benchmark/README.en.md) uses the standard library.

```sh
python -S -B estimate_geometry/from_video/benchmark/score.py
python -S -B estimate_geometry/from_video/benchmark/score.py --case G --frame 55
```

The following four CPU examples require NumPy and OpenCV. They run without a simulator or model download.

```sh
python -m pip install -r estimate_geometry/from_video/requirements.txt
python -m estimate_geometry.from_video.camera.demo --check
python -m estimate_geometry.from_video.pose.demo --check
python -m estimate_geometry.from_video.camera.sequence_demo --clip W --check
python -m estimate_geometry.from_video.contact.demo
python -m estimate_geometry.from_video.contact.review
```

| Question | Given | Recomputed here |
| --- | --- | --- |
| [How far above the road is the camera?](camera/README.en.md) | One 4K grayscale image and 3.50 m marking spacing | Detect dashes and poles, estimate focal length, road orientation and camera height |
| [Where are both vehicles?](pose/README.en.md) | Same image, cached segmentation contours and known vehicle profiles | Estimate the camera, fit poses with two alternative shape models |
| [What if only two dashed rows remain?](camera/README.en.md) | Line and pole readings and relative visual rotations for six clips | Use the solid borders, solve a lens per sequence and recover height at each exposure |
| [Was acceleration due to contact?](contact/README.en.md) | Eight motion traces and a simulation response table | Compare a near miss with two possible onset times and allow abstention |
| [Did geometry and timing both pass?](benchmark/README.en.md) | Saved boxes, candidate decisions and simulator records | Recalculate per-car, per-step, per-clip and per-drive results |

## What happened on other roads?

With repeated height measurements, 14 existing clips from 12 drives passed the joint geometry and first-contact check. The same method passed only 2/4 on two other road sections. The two failures both lacked a third dashed row, leaving the camera unresolved. Using the solid boundaries recovered both clips. **Four subsequent drives also passed** after shifting the setup along that road and testing another road with similar markings. Two were near misses and two had their first contact at step 39.

Four more challenging near-miss and light-contact clips all remained unresolved under a conservative decision policy. Geometry is evaluated at 21 of 100 steps per clip, including the first contact or the step of closest centres for a near miss. The [grouped results](benchmark/README.en.md) retain failures, abstentions and the original test before repair.

**Does the fix transfer?** The original estimator abstained on AH because it required a sample outside the interval used by the motion calculation. Checking the actual interval recovered the first contact at step 40. We then translated both cars and the camera 2 m along the same road and recorded two new drives. Both procedures were run before reading the labels. The baseline passed 1/2 and the revised version passed 2/2. Only the contact in AJ needed the supplement. Run `contact.review` above to [compare both evaluations](contact/README.en.md).

## Assumptions and scope

- Moving-camera footage from CARLA 0.9.15. The estimator receives no reference focal length or camera pose. It assumes square pixels, a centred principal point and a locally planar straight road. Metric scale comes from known stripe spacing or the front vehicle's wheelbase.
- A Sprinter and a Model 3 with known dimensions, profiles and restricted motion patterns. The single-frame example uses cached visible contours extracted by YOLO and SAM 2. Simulator poses and contact labels are used for evaluation only.
- Same-direction approaches on a straight road at 20 Hz. The event decision can use future observations. Unseen vehicles, curved paths, occlusion, arbitrary real videos and real-time inference remain open.
- Each example runs independently. The full detection, segmentation, tracking and 3D reconstruction pipeline for video files is outside this release. The [calibrated replays for cases 07 and 11](../../README.en.md) have separate entry points.

Run the tests with `python -m unittest discover -s estimate_geometry/from_video -t estimate_geometry`. See the [release notes](../../docs/RELEASE.md) for data attribution.
