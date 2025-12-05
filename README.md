"HAND BOUNDARY WARNING PROTOTYPE"

This prototype is a small prototype that tracks a user’s hand in real time using a webcam and raises a warning when the hand moves close to a virtual danger box on the screen.

The code uses:
1. Skin-color detection (YCrCb)
2. Face detection (Haar cascade)
3. Contour + fingertip geometry
to decide if a valid hand is present and how close it is to the danger box.

The face region is blocked (blacked out) for privacy, and hand detection is only done above the bottom of the detected face so that the system focuses on the raised hand and not the torso.

"FEATURES"

1. Real-time webcam hand tracking.
2. Virtual danger box near the top-right of the frame.
3. Three states based on fingertip distance to the box (SAFE, WARNING, DANGER)
4. Skin-based hand segmentation with several tunable parameters.
5. Geometric scoring of hand shape and fingertip layout.

"REQUIREMENTS"

1. Python (python version 3.8 or above, I have used python 3.11.9)
2. Python packages: opencv-python, numpy (in requirements.txt)
3. Install these packages through "pip install -r requirements.txt"

"RUNNING THE SCRIPT"
1. Make sure Webcam is connected.
2. Python verison should be 3.8 or above.
3. All packages should be installed.
4. Save the code. (For example: main.py)
5. Run the code. (python main.py)

"WHAT YOU SEE ON THE SCREEN"

1. Main window: POC - Hand boundary
    Video feed from your webcam.
    Face block: a black rectangle over your face (with a blue border).
    Yellow horizontal line: the bottom of the detected face.
    Green / orange / red rotated rectangle near the top-right. (This is the virtual object).
    Color shows current state:
        Green → SAFE, Orange → WARNING, Red → DANGER
    Text overlays:
        DETECTION: ON – detection state (always ON in this version).
        STATE: SAFE / WARNING / DANGER
        min_dist_px and norm – distance from fingertips to the danger box.
        geom and shape – internal scores for debugging.
        FPS – approximate frame rate.
2. Mask window: Mask (skin, ROI)
    White areas → pixels detected as skin after all processing.
    Black areas → non-skin, face/neck excluded, or below the face cutoff.

"CONTROLS"

In the Calibration window, sliders let you tune behavior live:
1. Y_min / Y_max, Cr_min / Cr_max, Cb_min / Cb_max
Skin color range in YCrCb. Adjust under your lighting so that:
    Skin → white in mask window.
    Background/clothes → black.
2. MIN_CONTOUR_AREA
Minimum area for a contour to be considered as a hand.
Too small → noise; too large → hand ignored.
3. MAX_AREA_RATIO
Upper bound on hand area as a fraction of the ROI.
4. MIN_DEFECTS, MIN_FINGERTIPS, DEFECT_DEPTH_RATIO
Parameters that control how “hand-like” a contour must be based on convexity defects and fingertip counts.
5. FRAMES_TO_ACCEPT
Number of consecutive valid frames before locking onto a hand. It increases stability
6. HAND_SCORE_THRESH, GEOM_WEIGHT
Threshold and weighting for the final hand score combining shape score and fingertip layout
7. FACE_PAD_X / FACE_PAD_Y
Extra padding around detected face when creating the face block and exclusion zone.
8. NECK_TOP / NECK_BOTTOM / NECK_WIDTH_FACTOR
Controls how much neck/upper chest region below the face is excluded from the skin mask.

"HOW EVERY THING WORKS"

1. Capture frame from webcam and resize to a fixed width.
2. Detect the face in the ROI using Haar cascade.
3. Build a skin mask in YCrCb using the configured thresholds.
4. Remove skin pixels in:
    Face block (with padding).
    Neck region rectangles.
5. Compute a cutoff_y at the bottom of the face block and:
    Draw a yellow line at cutoff_y for reference.
6. Find the largest remaining contour and run several checks:
    Area limits, solidity, convexity defects, fingertip count, etc (If it passes, it is treated as a hand)
7. Compute fingertip positions, distance to the virtual danger box, and classify state:
    SAFE / WARNING / DANGER.
8. Draw overlays and update text each frame.

"BEST PRACTICES AND LIMITATIONS"

1. To get stable and clean behavior:
    Avoid skin-coloured backgrounds.
    Avoid wearing skin-coloured T-shirts / tops / full-sleeve shirts.
    Light solid colors like plain white/black/grey are usually safer than peach, beige, or pinkish tones that resemble skin (Very important because the algorithm is purely skin-based)
2. Don’t use walls, curtains, bedsheets, or furniture close to your own skin tone.
3. Use good, even lighting.
4. Avoid strong backlight from a window directly behind you.
5. Keep your face visible so the system can:
6. Background should be as plain and non-textured as possible.

NOTE: This is a prototype, not a full robust production system.
Rapid motion, extreme angles, or multiple people in the frame can reduce accuracy.


