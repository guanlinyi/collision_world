# Fitting two vehicles in a single frame

[Examples](../README.en.md) · [简体中文](README.md)

How well can a rectangular box represent a van and a sedan in [frame 27](../camera/road.png)? Run the same fit twice with identical masks and camera. Change only the shape that is projected onto the image.

![Comparison of mask and projected silhouettes for the two shape assumptions](comparison.svg)

Dashed lines show the measured mask hulls. Coloured lines show projected silhouettes. Both panels use the same scale. The labelled errors compare 3D centres against the simulator. A close 2D match alone does not establish metric accuracy.

From the repository root run

```sh
python -m estimate_geometry.from_video.pose.demo --check
```

| G, step 27 | Rear centre | Front centre | Relative displacement error | 3D forward errors |
| --- | ---: | ---: | ---: | ---: |
| Rectangular box | 27.47 cm | 27.45 cm | 54.00 cm | 17.11° / 2.25° |
| Measured profile | 4.01 cm | 0.59 cm | 3.47 cm | 0.15° / 0.05° |

Relative error compares the full vector from rear to front. The two 27 cm errors in this example point in nearly opposite directions. The 3D angle between forward vectors here differs slightly from the road-plane yaw used for the video benchmark.

## Inputs and method

- [Camera calibration](../camera/README.en.md) comes from the photo. Assume a flat road, a 3.50 m lane spacing and vehicles approximately aligned with the road towards image-right.
- [Cached hulls](observations.json) come from YOLO and SAM 2 on the corresponding RGB frame. Contours are on a 1280 × 720 grid. The demo scales them to the 3840 × 2160 luminance image and skips neural segmentation.
- The rear Sprinter and front Model 3 are known. [Shape data](vehicles.json) contain half-extents and sparse support points. Each profile uses depth from eight separate static views. Extremal points along fixed directions are retained and deduplicated. Coordinates in metres are relative to the box centre, with axes forward, right and up.
- [The solver](fit.py) places each vehicle on the road, then adjusts translation and yaw to match silhouette extents in 72 image directions. Both shapes use the same optimizer.
- [The entry point](demo.py) returns camera-frame centres, forward directions, 3D corners and contour residuals. Omit `--check` to skip the [reference](reference.json).

This single frame illustrates a shape assumption. Mirrors, occlusion, suspension and segmentation errors can change the result. The [video benchmark](../benchmark/README.en.md) uses additional body landmarks, temporal constraints and motion evidence. A single fitted box cannot determine physical contact.
