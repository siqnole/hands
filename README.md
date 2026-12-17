# hands

real-time webcam & video hand tracker using MediaPipe Hands, with bone wireframes, finger shape wiremeshes, colorblind-friendly palettes, custom font rendering, and finger-shape occlusion prediction.

## run it
```bash
uv sync
uv run live_track.py
```

- `--source auto` (default) probes `/dev/video0..9` and picks your real webcam. (so if you want to use obs virtual cam you will have to specify it manually)
- `--no-mirror` disables the default horizontal mirror flip (`--mirror` is on by default).
- `--label-mode {off,short,knuckle,num,full}` sets the starting label style (`--labels` starts on `short`).
- `--font /path/to/font.ttf` overrides the auto-detected custom font.
- `--source path/to/video.mp4` runs on a video file.

## live controls
- `b` — toggle bones
- `w` — toggle finger wiremesh (rounded 3D sleeve around each finger)
- `z` — toggle follow & auto-zoom (smoothly zooms in to fit 1 or 2 hands within the camera's aspect ratio)
- `d` — toggle DVD bounce & hand grab/fling window mode (auto-floats on `dwm`)
- `-` / `+` (`=`) — decrease / increase window fling friction (`0.0` = endless DVD bounce)
- `l` — cycle joint labels (`off` → `short` → `knuckle` → `num` → `full`)
- `c` — cycle colorblind-friendly modes:
  1. `cb-hands` — distinct confidence ramps per hand (blue->white->yellow, green->white->orange)
  2. `cb-cividis` — luminance-monotonic ramps
  3. `cb-fingers` — per-finger colors
  4. `cb-tiers` — same shade family per joint tier (`K1`=red, `K2`=orange, `K3`=amber, `Tip`=yellow), varied per finger
  5. `cb-tiers-cw` — warm shades on hand 1, cool shades (`K1`=violet, `K2`=blue, `K3`=cyan, `Tip`=mint) on hand 2
- `p` — toggle out-of-view / occlusion prediction (`[P]` at 55% opacity + velocity/acceleration arrows)
- `r` — toggle recording frames to `recordings/session_<timestamp>.jsonl`
- `m` — toggle mirror flip
- `q` / `Esc` — quit

## how finger wiremesh & prediction work
- **finger wiremesh (`w`)**: instead of drawing fingers as flat stick lines, each finger is wrapped in a tapered tube mesh sized to your hand. Depth (`z`) tilts the rings so fingers pointing toward or away from the camera still look round.
- **follow & auto-zoom (`z`)**: tracks your hands on the full webcam feed and zooms the display window in on them. With one hand it frames just that hand; with two hands it finds the tightest crop matching your camera's aspect ratio that fits both hands cleanly without cutting either one off, zooming out fast when a second hand enters and easing back in when one leaves.
- **DVD bounce & hand fling (`d`, `-`/`+`)**: marks the window as floating for `dwm` (`_NET_WM_WINDOW_TYPE_DIALOG`) and bounces it around your monitor. Pinch (thumb + index) to grab and stop the window, drag it across the screen, then let go to fling it. Use `-` and `+` (or `=`) to manage friction.
- **movement prediction (`p`)**: when a hand isnt visible, the tracker doesnt just freeze a flat snapshot of the hand. It tracks how fast your wrist is moving, how much your palm is turning, each finger's bone lengths, and how fast each joint is bending:
  - **no stretchy glitches**: bones are capped to realistic proportions for your hand size so a noisy frame right before dropout won't warp the predicted hand.
  - **natural finger curl**: fingers that were curling or opening keep bending smoothly for a split second (ignoring tiny camera jitter), instead of locking stiff.
  - **mesh spacing**: neighboring fingers that weren't overlapping before won't drift into each other's space during prediction.

## benchmark recordings
```bash
uv run analyze_recording.py recordings/session_*.jsonl
```
Simulates occlusions on recorded sessions and returns the median wrist and 21-joint prediction error.
