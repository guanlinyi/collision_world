# Measuring camera height from a road image

[Examples](../README.en.md) · [简体中文](README.md)

[The photograph](road.png) is one luminance frame from a moving CARLA camera looking across a straight road. The useful cues are three rows of dashes and two vertical poles. The demo opens the [reference](reference.json) only after estimation and only with `--check`.

Run from the repository root.

```sh
python -m estimate_geometry.from_video.camera.demo --check --pixel 1920 1080
```

1. **Relative geometry.** Three consecutive equally spaced lines on the ground have unequal apparent spacings in the image. Their directions and spacing ratios constrain the horizon. Two vertical poles on opposite sides provide independent estimates of focal length.
2. **Metric scale.** Intersect the road rays with a plane one metre below the camera. The ratio between the supplied spacing (3.50 m) and the resulting spacing sets the camera height. Scaling this prior scales the output distances in the same proportion.
3. **One pixel, one ray.** The default point is where the ray intersects the road. With `--height 0.8` it intersects a plane 0.8 m above the road instead. A pixel alone does not determine a depth.

The sample recovers about 1854.51 px and 25.886 m, with errors of about 0.39 px and 0.62 cm. Pixel coordinates refer to the 3840 × 2160 frame with the first centre at (0.5, 0.5). Camera XYZ axes are right, down, forward, in metres.

## Assumptions

- [Image measurement](measure.py) takes an 8-bit 3840 × 2160 grayscale array. Use `--image photo.png --lane-width 3.5` for another suitable image. The camera views the road nearly side-on. Assume a pinhole lens, square pixels, a centred principal point and negligible distortion.
- [Geometry](geometry.py) assumes a planar road, exactly three consecutive equally spaced dashed rows and poles perpendicular to the road. Skipping every second row can preserve the ratios while halving the recovered height. Supply the actual spacing between detected line centres.
- The detector rejects other row counts and incompatible pole pairs. It omits the video system's fallback for solid boundary lines. It does not recover a map location.

## What if only two dashed rows are visible?

Q and R lack the third dashed row. A solid line at either edge supplies two more measurements if adjacent stripes remain equally spaced. W and X change the location along the same road. Y and Z use a different road with the same marking pattern.

```sh
python -m estimate_geometry.from_video.camera.sequence_demo --check
python -m estimate_geometry.from_video.camera.sequence_demo --clip W --check
```

The second command lists all 12 height estimates for W. Across six sequences and 72 measured exposures, the largest errors were 0.543 px in focal length and 0.306 cm in camera height. See the [joint benchmark](../benchmark/README.en.md) for vehicle poses and contact.

- [Saved observations](line_tracks.json) contain the frame number, relative rotation estimated from the images, marking lines and pole axes. Coordinates are relative to the centre of the 4K frame. Each marking is a type, slope and intercept. A pole is a point on the axis and its unit normal. An optional `scale_lines` records slightly different measurements from direct grayscale decoding of the same frame.
- The [solver](sequence.py) searches the lower half of the image for four consecutive lines in solid, dashed, dashed, solid order. It checks the projective spacing, uses uprights and the horizon to estimate a shared focal length, then checks consistency of the road normals under the observed relative rotations. At least six frames need usable uprights.
- At each exposure the first and last triplets each yield a height. Both must pass alignment and spacing checks. The assumed distance between neighbouring stripe centres is 3.50 m. Supply `--lane-width 3.85` to raise all heights by 10% with no change to focal length.
- This example covers complete four-line observations. The feature extraction and initial relative rotations are cached. Only `--check` reads the [simulator references](track_reference.json), after prediction.
