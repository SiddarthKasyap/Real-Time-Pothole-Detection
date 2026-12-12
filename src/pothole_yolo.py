# =============================================================================
# SECTION 1: IMPORTS
# =============================================================================

import os
import sys
import argparse
import glob
import time
import csv
import threading
from collections import deque
from datetime import datetime

import cv2
import numpy as np

# lgpio works on Raspberry Pi 5 (RPi.GPIO does NOT support Pi 5)
# Install: pip3 install lgpio --break-system-packages
try:
    import lgpio
    GPIO_AVAILABLE = True
except ImportError:
    print("WARNING: lgpio not installed.")
    print("Run: pip3 install lgpio --break-system-packages")
    GPIO_AVAILABLE = False

from ultralytics import YOLO

# LCD library (I2C)
try:
    from RPLCD.i2c import CharLCD
    LCD_AVAILABLE = True
except ImportError:
    print("WARNING: RPLCD not installed. LCD will be skipped.")
    print("Install: pip3 install RPLCD --break-system-packages")
    LCD_AVAILABLE = False


# =============================================================================
# SECTION 2: HARDWARE CONFIGURATION
# Change pin numbers here if your wiring is different
# These are GPIO numbers (BCM), NOT physical pin numbers
# =============================================================================

TRIG_PIN    = 23   # GPIO 23 -> Physical Pin 16 -> Sends pulse to HC-SR04
ECHO_PIN    = 24   # GPIO 24 -> Physical Pin 18 -> Receives echo from HC-SR04
                   # ECHO outputs 5V -- voltage divider (1kOhm + 2kOhm) required!
BUZZER_PIN  = 18   # GPIO 18 -> Physical Pin 12 -> Active buzzer positive leg
                   # Use 100 Ohm resistor in series!

# LCD Settings
LCD_I2C_ADDRESS = 0x27   # Run: sudo i2cdetect -y 1 to find your address
LCD_COLS        = 16
LCD_ROWS        = 2

# Ultrasonic logic
ULTRASONIC_THRESHOLD    = 8.0   # Trigger if distance increases by >8cm
BASELINE_SAMPLE_COUNT   = 5     # Number of readings to average for baseline


# =============================================================================
# SECTION 2B: NEW CONFIGURATION -- TUNE THESE FOR YOUR OWN SETUP
# =============================================================================

# --- Low-light / weather enhancement -----------------------------------
# A frame's average brightness is measured on a 0-255 scale (0 = pure black,
# 255 = pure white). Typical outdoor daylight frames average well above 100.
# If the average brightness of a frame is BELOW this number, we treat the
# scene as "dark/foggy" and switch on CLAHE + gamma brightening for that
# frame only. Tune this by printing brightness during a real dusk/night test
# and picking a sensible cutoff.
BRIGHTNESS_DARK_THRESHOLD = 90

# CLAHE settings: clipLimit controls how strongly contrast is boosted
# (higher = more aggressive, but too high can create a noisy/grainy look).
# tileGridSize controls how many small regions the image is divided into
# for LOCAL (not just global) contrast correction -- this is what makes
# CLAHE better than plain histogram equalization for uneven night lighting
# (e.g. one headlight-lit patch of road next to a dark patch).
CLAHE_CLIP_LIMIT   = 2.5
CLAHE_TILE_GRID     = (8, 8)

# Gamma correction brightens midtones without blowing out highlights.
# gamma < 1.0 brightens the image; gamma > 1.0 darkens it.
NIGHT_GAMMA = 0.7

# --- Temporal voting (multi-frame confirmation) -------------------------
# We look at the last VOTE_WINDOW frames. A detection near the same spot
# must appear in at least MIN_VOTES of those frames to be confirmed as real.
VOTE_WINDOW = 5
MIN_VOTES   = 3
# Two detections in consecutive frames are considered "the same pothole"
# if their box centers are within this many pixels of each other.
MATCH_DISTANCE_PX = 60

# --- Texture check (false-positive filter) ------------------------------
# Laplacian variance of the cropped detection area. Below this = "too
# smooth to be a real pothole" (likely a manhole/drain cover or flat
# shadow). YOU MUST TUNE THIS on your own images -- run with --log-csv,
# collect a few real pothole detections and a few manhole-cover false
# positives, look at their texture_score column, and pick a cutoff that
# separates them. A starting guess is provided below.
TEXTURE_VARIANCE_THRESHOLD = 80.0

# --- Distance / range calibration ----------------------------------------
# HOW TO CALIBRATE (do this once, physically, with your camera mounted the
# way it will be in the real demo):
#   1. Place a real pothole (or a printed picture of one) at a KNOWN
#      distance, e.g. 3 meters, directly in front of the camera.
#   2. Run the detector, note the pixel row (y-coordinate) of the BOTTOM
#      edge of the bounding box drawn around it (printed to console/CSV).
#   3. Repeat at a second known distance, e.g. 8 meters.
#   4. Fill in the two (or more) pairs below. More calibration points
#      spread across your useful range = more accurate distance estimates.
# These numbers below are PLACEHOLDERS -- replace them with your real
# measurements before trusting the distance output.
CALIB_PIXEL_Y  = [480, 360, 260]   # bottom-of-box pixel row (larger = closer, lower in frame)
CALIB_DIST_M   = [2.0, 5.0, 9.0]   # matching real-world distance in meters

# --- Time-to-pothole warning tiers ---------------------------------------
# Assumed approach speed in km/h, used ONLY to translate distance into a
# rough "seconds until you reach it" figure for the demo/report. In a real
# vehicle deployment this should come from GPS/speedometer instead of being
# a fixed assumption -- flagged clearly as a limitation in your report.
ASSUMED_SPEED_KMH = 20.0
URGENT_TIME_SEC   = 1.5   # below this many seconds-to-impact -> "urgent" alert
CAUTION_TIME_SEC  = 3.5   # below this -> "caution" alert


# =============================================================================
# SECTION 3: COMMAND-LINE ARGUMENTS
# =============================================================================

parser = argparse.ArgumentParser()
parser.add_argument('--model',
    help='Path to YOLO model file (example: "~/pothole_model/best.pt")',
    required=True)
parser.add_argument('--source',
    help='Source: image file, folder, video file, "usb0" for webcam, "picamera0"',
    required=True)
parser.add_argument('--thresh',
    help='Minimum confidence threshold (example: "0.45")',
    default=0.45)
parser.add_argument('--resolution',
    help='Display resolution WxH (example: "640x480")',
    default=None)
parser.add_argument('--record',
    help='Record output to demo1.avi (requires --resolution)',
    action='store_true')
parser.add_argument('--enhance',
    help='Low-light/fog enhancement mode: auto (default), on, off',
    default='auto')
parser.add_argument('--fusion-mode',
    help='How to combine camera + ultrasonic: fusion (default), or, and',
    default='fusion')
parser.add_argument('--speed-kmh',
    help='Assumed approach speed in km/h, used for the time-to-pothole warning',
    default=ASSUMED_SPEED_KMH, type=float)
parser.add_argument('--headless',
    help='Disable the live video window (saves some CPU for field deployment)',
    action='store_true')
parser.add_argument('--log-csv',
    help='Path to a CSV file to log per-frame metrics for your report (example: run1.csv)',
    default=None)

args        = parser.parse_args()
model_path  = args.model
img_source  = args.source
min_thresh  = float(args.thresh)
user_res    = args.resolution
record      = args.record
enhance_mode = args.enhance.lower()
fusion_mode  = args.fusion_mode.lower()
speed_kmh    = args.speed_kmh
headless     = args.headless
log_csv_path = args.log_csv


# =============================================================================
# SECTION 4: INITIALIZE lgpio (Pi 5 GPIO)
# =============================================================================

h = None   # h = the GPIO chip handle (like a key to the GPIO hardware)

if GPIO_AVAILABLE:
    try:
        h = lgpio.gpiochip_open(0)   # Open GPIO chip 0 (main chip on Pi 5)
        lgpio.gpio_claim_output(h, TRIG_PIN,   0)   # TRIG: output, starts LOW
        lgpio.gpio_claim_output(h, BUZZER_PIN, 0)   # BUZZER: output, starts OFF
        lgpio.gpio_claim_input(h,  ECHO_PIN)         # ECHO: input
        print("GPIO initialized (lgpio -- Pi 5 compatible)")
    except Exception as e:
        print(f"GPIO Error: {e}")
        print("   Install lgpio: pip3 install lgpio --break-system-packages")
        h = None
        GPIO_AVAILABLE = False


# =============================================================================
# SECTION 5: INITIALIZE LCD
# =============================================================================

lcd = None

if LCD_AVAILABLE:
    try:
        lcd = CharLCD(
            i2c_expander = "PCF8574",
            address      = LCD_I2C_ADDRESS,
            port         = 1,
            cols         = LCD_COLS,
            rows         = LCD_ROWS,
            dotsize      = 8
        )
        lcd.clear()
        lcd.write_string("System Ready")
        print("LCD initialized")
    except Exception as e:
        print(f"LCD Error: {e}")
        print("   Try changing LCD_I2C_ADDRESS to 0x3f at top of this file")
        print("   Run: sudo i2cdetect -y 1  to find your I2C address")
        lcd = None


# =============================================================================
# SECTION 6: HELPER FUNCTIONS (hardware)
# =============================================================================

def measure_distance():
    """
    Measures distance using HC-SR04.
    Returns distance in cm, or None if sensor times out.
    """
    if not GPIO_AVAILABLE or h is None:
        return None

    lgpio.gpio_write(h, TRIG_PIN, 1)    # TRIG HIGH (send pulse)
    time.sleep(0.00001)                  # Hold HIGH for 10 microseconds
    lgpio.gpio_write(h, TRIG_PIN, 0)    # TRIG LOW (stop pulse)

    pulse_start = time.time()
    pulse_end   = time.time()

    timeout = time.time() + 0.04   # 40ms max wait
    while lgpio.gpio_read(h, ECHO_PIN) == 0:
        pulse_start = time.time()
        if time.time() > timeout:
            return None

    timeout = time.time() + 0.04
    while lgpio.gpio_read(h, ECHO_PIN) == 1:
        pulse_end = time.time()
        if time.time() > timeout:
            return None

    distance = (pulse_end - pulse_start) * 34300 / 2
    return round(distance, 2)


def buzz(duration=0.3):
    """Turns buzzer ON for `duration` seconds, then OFF."""
    if not GPIO_AVAILABLE or h is None:
        return
    lgpio.gpio_write(h, BUZZER_PIN, 1)
    time.sleep(duration)
    lgpio.gpio_write(h, BUZZER_PIN, 0)


def show_lcd(line1, line2=""):
    """Writes two lines on the 16x2 LCD. Silently skips if no LCD."""
    if lcd is None:
        return
    try:
        lcd.clear()
        lcd.write_string(line1[:16])
        if line2:
            lcd.cursor_pos = (1, 0)
            lcd.write_string(line2[:16])
    except Exception:
        pass


# =============================================================================
# SECTION 6B: NEW HELPER FUNCTIONS -- ENHANCEMENT, TEXTURE, DISTANCE, VOTING
# =============================================================================

def frame_brightness(frame_bgr):
    """
    Returns the average brightness (0-255) of a frame.
    We convert to grayscale first because brightness is a single "how light
    or dark is this pixel" number, not a color -- color channels (B,G,R)
    aren't needed for this check.
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def enhance_low_light(frame_bgr):
    """
    Brightens and adds contrast back into a dark/hazy frame so the model can
    see detail that would otherwise be crushed into a muddy grey blob.

    Step 1 (CLAHE): Convert to LAB color space. LAB separates brightness
    (the "L" channel) from color (the "A" and "B" channels). We only stretch
    contrast on the L (brightness) channel -- this avoids introducing weird
    color shifts, which would happen if we touched the color channels too.
    CLAHE does this stretching in small local tiles (see CLAHE_TILE_GRID),
    which handles uneven lighting (e.g. one bright headlight-lit patch next
    to a dark patch) better than a single global brightness stretch.

    Step 2 (gamma correction): A simple brightness curve applied to every
    pixel, using NIGHT_GAMMA < 1.0 to brighten midtones without blowing out
    the few bright spots (like headlight reflections) to pure white.
    """
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    l_channel = clahe.apply(l_channel)

    lab_enhanced = cv2.merge((l_channel, a_channel, b_channel))
    enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    # Gamma correction via a lookup table (fast -- computed once, reused
    # for every pixel instead of doing a slow calculation per pixel).
    inv_gamma = 1.0 / NIGHT_GAMMA
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
    enhanced = cv2.LUT(enhanced, table)

    return enhanced


def texture_variance(gray_frame, xmin, ymin, xmax, ymax):
    """
    Measures how much fine detail/roughness is inside a bounding box.
    A real pothole's broken, cracked surface has lots of small edges and
    shadow variation -- HIGH variance. A smooth manhole/drain cover or a
    flat shadow has a much more even, regular surface -- LOW variance.

    We use the Laplacian operator (a standard edge-detecting filter) and
    look at how spread out (variance) its output is across the patch.
    Think of it as: "how noisy/detailed does this small patch look?"
    """
    xmin, ymin = max(0, xmin), max(0, ymin)
    xmax, ymax = min(gray_frame.shape[1], xmax), min(gray_frame.shape[0], ymax)
    if xmax <= xmin or ymax <= ymin:
        return 0.0
    crop = gray_frame[ymin:ymax, xmin:xmax]
    if crop.size == 0:
        return 0.0
    return float(cv2.Laplacian(crop, cv2.CV_64F).var())


def pixel_y_to_distance_m(y_pixel):
    """
    Converts a pixel row (bottom of a bounding box) into an estimated
    real-world distance in meters, using the calibration points you filled
    in above (CALIB_PIXEL_Y / CALIB_DIST_M).

    We use straight-line interpolation between your measured calibration
    points. This is an approximation, not a full camera-geometry model --
    but it is simple to explain, cheap to compute, and accurate enough for
    an early-warning distance estimate once properly calibrated.
    NOTE: np.interp needs the x-values (pixel positions) sorted ascending,
    so we sort both lists together first.
    """
    pts = sorted(zip(CALIB_PIXEL_Y, CALIB_DIST_M), key=lambda p: p[0])
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return float(np.interp(y_pixel, xs, ys))


def time_to_reach_sec(distance_m, speed_kmh):
    """Simple physics: time = distance / speed. Converts km/h to m/s first."""
    if speed_kmh <= 0:
        return None
    speed_ms = speed_kmh * 1000.0 / 3600.0
    return distance_m / speed_ms


class TemporalVoter:
    """
    Keeps a short memory of recent frames' detections and only "confirms" a
    pothole once it has been seen consistently across multiple frames near
    the same screen position -- filtering out one-off glitches (a stray
    reflection, a single bad frame) that don't repeat.
    """
    def __init__(self, window=VOTE_WINDOW, min_votes=MIN_VOTES, match_dist=MATCH_DISTANCE_PX):
        self.window     = window
        self.min_votes  = min_votes
        self.match_dist = match_dist
        self.history    = deque(maxlen=window)   # each item: list of (cx, cy) this frame

    def update(self, detections_this_frame):
        """
        detections_this_frame: list of (cx, cy, extra_data_dict)
        Returns: list of extra_data_dict for detections that pass the vote.
        """
        centers_this_frame = [(d[0], d[1]) for d in detections_this_frame]
        self.history.append(centers_this_frame)

        confirmed = []
        for cx, cy, extra in detections_this_frame:
            votes = 0
            for past_frame_centers in self.history:
                for (px, py) in past_frame_centers:
                    dist = ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5
                    if dist <= self.match_dist:
                        votes += 1
                        break
            if votes >= self.min_votes:
                confirmed.append(extra)
        return confirmed


class ThreadedVideoStream:
    """
    Reads frames from the camera in a background thread, continuously,
    so the main detection loop never has to sit and WAIT for cap.read() to
    return. The main loop just grabs whatever the newest frame is.

    Why this helps your "delay" problem: without this, your total loop time
    was capture_time + inference_time added together, one after another.
    With this running in parallel, capture keeps happening WHILE inference
    is still working on the previous frame, so the two overlap instead of
    stacking up -- reducing the delay the user actually feels.
    """
    def __init__(self, cap):
        self.cap = cap
        self.lock = threading.Lock()
        self.frame = None
        self.ret = False
        self.stopped = False
        self.last_capture_ms = 0.0
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while not self.stopped:
            t0 = time.perf_counter()
            ret, frame = self.cap.read()
            t1 = time.perf_counter()
            with self.lock:
                self.ret = ret
                self.frame = frame
                self.last_capture_ms = (t1 - t0) * 1000.0
            if not ret:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return self.ret, (self.frame.copy() if self.frame is not None else None), self.last_capture_ms

    def stop(self):
        self.stopped = True
        self.thread.join(timeout=1.0)


# =============================================================================
# SECTION 7: ULTRASONIC BASELINE CALIBRATION
# =============================================================================

print("Calibrating ultrasonic sensor...")
show_lcd("Calibrating...", "Please wait")

baseline_distance = None
readings = []

for i in range(BASELINE_SAMPLE_COUNT):
    d = measure_distance()
    if d is not None:
        readings.append(d)
        print(f"   Reading {i+1}: {d} cm")
    time.sleep(0.1)

if readings:
    baseline_distance = sum(readings) / len(readings)
    print(f"Baseline set: {baseline_distance:.1f} cm")
    show_lcd("Baseline set", f"{baseline_distance:.1f} cm")
else:
    print("HC-SR04 not responding. Check wiring + voltage divider.")
    print("   Running in YOLO-only mode.")
    show_lcd("HC-SR04 Error", "YOLO only mode")

time.sleep(1)


# =============================================================================
# SECTION 8: LOAD YOLO MODEL + VALIDATE SOURCE
# =============================================================================

if not os.path.exists(model_path):
    print(f'ERROR: Model not found at: {model_path}')
    if h: lgpio.gpiochip_close(h)
    sys.exit(0)

print("Loading YOLO model...")
show_lcd("Loading YOLO", "Please wait...")
model  = YOLO(model_path, task='detect')
labels = model.names
print("YOLO model loaded!")

img_ext_list = ['.jpg', '.JPG', '.jpeg', '.JPEG', '.png', '.PNG', '.bmp', '.BMP']
vid_ext_list = ['.avi', '.mov', '.mp4', '.mkv', '.wmv']

if os.path.isdir(img_source):
    source_type = 'folder'
elif os.path.isfile(img_source):
    _, ext = os.path.splitext(img_source)
    if ext in img_ext_list:
        source_type = 'image'
    elif ext in vid_ext_list:
        source_type = 'video'
    else:
        print(f'Unsupported file extension: {ext}')
        if h: lgpio.gpiochip_close(h)
        sys.exit(0)
elif 'usb' in img_source:
    source_type = 'usb'
    usb_idx = int(img_source[3:])
elif 'picamera' in img_source:
    source_type = 'picamera'
    picam_idx = int(img_source[8:])
else:
    print(f'Invalid source: {img_source}')
    if h: lgpio.gpiochip_close(h)
    sys.exit(0)

resize = False
if user_res:
    resize = True
    resW, resH = int(user_res.split('x')[0]), int(user_res.split('x')[1])
else:
    resW, resH = 640, 480

if record:
    if source_type not in ['video', 'usb']:
        print('Recording only works for video/camera sources.')
        if h: lgpio.gpiochip_close(h)
        sys.exit(0)
    if not user_res:
        print('Specify --resolution to record.')
        if h: lgpio.gpiochip_close(h)
        sys.exit(0)
    recorder = cv2.VideoWriter('demo1.avi', cv2.VideoWriter_fourcc(*'MJPG'), 30, (resW, resH))


# =============================================================================
# SECTION 9: OPEN SOURCE
# For usb/picamera we ask the camera to capture AT the resolution we want
# up front (instead of capturing big and resizing twice later) -- one less
# resize operation per frame = a little bit of delay saved every single
# frame, which adds up over a whole video.
# =============================================================================

video_stream = None   # only used for usb/picamera (threaded)

if source_type == 'image':
    imgs_list = [img_source]
elif source_type == 'folder':
    imgs_list = [f for f in glob.glob(img_source + '/*')
                 if os.path.splitext(f)[1] in img_ext_list]
elif source_type == 'video':
    cap = cv2.VideoCapture(img_source)
    if user_res:
        cap.set(3, resW); cap.set(4, resH)
elif source_type == 'usb':
    cap = cv2.VideoCapture(usb_idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  resW)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resH)
    # Ask the camera to buffer as few frames internally as possible, so we
    # always get the freshest frame rather than an old one queued up.
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    video_stream = ThreadedVideoStream(cap)
elif source_type == 'picamera':
    from picamera2 import Picamera2
    picam = Picamera2()
    picam.configure(picam.create_video_configuration(main={"format": 'RGB888', "size": (resW, resH)}))
    picam.start()

    class PicamWrapper:
        """Wraps Picamera2 so ThreadedVideoStream can treat it like cv2.VideoCapture."""
        def read(self):
            frame = picam.capture_array()
            return (frame is not None), frame
        def release(self):
            picam.stop()

    cap = PicamWrapper()
    video_stream = ThreadedVideoStream(cap)


# =============================================================================
# SECTION 10: TRACKING VARIABLES + COLORS + LOGGING
# =============================================================================

bbox_colors = [
    (164,120,87), (68,148,228), (93,97,209), (178,182,133), (88,159,106),
    (96,202,231), (159,124,168), (169,162,241), (98,118,150), (172,176,184)
]

avg_frame_rate    = 0
frame_rate_buffer = []
fps_avg_len       = 200
img_count         = 0

voter = TemporalVoter()

csv_writer = None
csv_file   = None
if log_csv_path:
    csv_file = open(log_csv_path, mode='w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        'timestamp', 'capture_ms', 'inference_ms', 'total_latency_ms', 'fps',
        'enhanced_frame', 'frame_brightness', 'raw_detections', 'confirmed_detections',
        'best_yolo_conf', 'texture_score', 'ultrasonic_cm', 'ultrasonic_flag',
        'fusion_score', 'distance_est_m', 'time_to_reach_s', 'alert_level'
    ])
    print(f"Logging per-frame metrics to: {log_csv_path}")

print("System running! Q = quit | S = pause | P = screenshot")
show_lcd("Scanning road", "Q to quit")


# =============================================================================
# SECTION 11: MAIN DETECTION LOOP
# =============================================================================

try:
    while True:
        t_start = time.perf_counter()
        capture_ms = 0.0

        # -- A: Read frame ----------------------------------------------------
        if source_type in ['image', 'folder']:
            if img_count >= len(imgs_list):
                print('All images processed. Exiting.')
                break
            frame = cv2.imread(imgs_list[img_count])
            img_count += 1
        elif source_type == 'video':
            ret, frame = cap.read()
            if not ret:
                print('Video ended.')
                break
        elif source_type in ['usb', 'picamera']:
            ret, frame, capture_ms = video_stream.read()
            if not ret or frame is None:
                # Camera thread hasn't produced a frame yet / disconnected.
                time.sleep(0.005)
                continue

        if resize and source_type not in ['usb', 'picamera']:
            frame = cv2.resize(frame, (resW, resH))

        # -- B: Low-light / weather enhancement --------------------------------
        brightness = frame_brightness(frame)
        do_enhance = (enhance_mode == 'on') or (enhance_mode == 'auto' and brightness < BRIGHTNESS_DARK_THRESHOLD)
        detect_frame = enhance_low_light(frame) if do_enhance else frame

        # -- C: Ultrasonic reading -----------------------------------------------
        current_distance   = measure_distance()
        ultrasonic_pothole = False
        ultrasonic_conf     = 0.0

        if current_distance is not None and baseline_distance is not None:
            depth_change = current_distance - baseline_distance
            if depth_change > ULTRASONIC_THRESHOLD:
                ultrasonic_pothole = True
                # Normalize how far past the threshold we are into a rough
                # 0-1 "confidence" so it can be combined with YOLO's
                # confidence in the fusion score below.
                ultrasonic_conf = min(1.0, depth_change / (ULTRASONIC_THRESHOLD * 3))

        # -- D: YOLO detection -----------------------------------------------------
        t_inf_start = time.perf_counter()
        input_frame = cv2.resize(detect_frame, (640, 640))
        results     = model(input_frame, verbose=False)
        t_inf_end   = time.perf_counter()
        inference_ms = (t_inf_end - t_inf_start) * 1000.0

        detections   = results[0].boxes
        gray_frame   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        h_orig, w_orig = frame.shape[:2]
        scale_x = w_orig / 640
        scale_y = h_orig / 640

        raw_count       = 0
        best_confidence = 0.0
        best_texture    = 0.0
        candidates      = []   # (cx, cy, extra) for the temporal voter

        for i in range(len(detections)):
            xyxy = detections[i].xyxy.cpu().numpy().squeeze()
            xmin = int(xyxy[0] * scale_x)
            ymin = int(xyxy[1] * scale_y)
            xmax = int(xyxy[2] * scale_x)
            ymax = int(xyxy[3] * scale_y)

            classidx  = int(detections[i].cls.item())
            classname = labels[classidx]
            conf      = detections[i].conf.item()

            if conf <= min_thresh:
                continue

            raw_count += 1

            # Texture check: reject smooth, manhole-cover-like detections
            # before they even get a chance at temporal confirmation.
            tex_score = texture_variance(gray_frame, xmin, ymin, xmax, ymax)
            if tex_score < TEXTURE_VARIANCE_THRESHOLD:
                # Too smooth -- draw it in grey as "rejected" for visual
                # debugging, but do not treat it as a real detection.
                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (150, 150, 150), 1)
                continue

            if conf > best_confidence:
                best_confidence = conf
            if tex_score > best_texture:
                best_texture = tex_score

            cx = (xmin + xmax) // 2
            cy = (ymin + ymax) // 2
            extra = {
                'xmin': xmin, 'ymin': ymin, 'xmax': xmax, 'ymax': ymax,
                'conf': conf, 'classidx': classidx, 'classname': classname,
                'tex_score': tex_score,
            }
            candidates.append((cx, cy, extra))

        # -- E: Temporal voting -- only trust detections seen repeatedly ---------
        confirmed = voter.update(candidates)

        yolo_pothole   = len(confirmed) > 0
        distance_est_m = None
        time_to_reach  = None

        for d in confirmed:
            color = bbox_colors[d['classidx'] % 10]
            cv2.rectangle(frame, (d['xmin'], d['ymin']), (d['xmax'], d['ymax']), color, 2)
            label = f"{d['classname']}: {int(d['conf'] * 100)}%"
            labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_ymin = max(d['ymin'], labelSize[1] + 10)
            cv2.rectangle(frame,
                (d['xmin'], label_ymin - labelSize[1] - 10),
                (d['xmin'] + labelSize[0], label_ymin + baseLine - 10),
                color, cv2.FILLED)
            cv2.putText(frame, label, (d['xmin'], label_ymin - 7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

            # Distance estimate uses the BOTTOM edge of the box (ymax) --
            # that's the point where the pothole touches the road surface,
            # which is what the pixel-to-distance calibration measures.
            est = pixel_y_to_distance_m(d['ymax'])
            if distance_est_m is None or est < distance_est_m:
                distance_est_m = est   # keep the closest one -- most urgent

        if distance_est_m is not None:
            time_to_reach = time_to_reach_sec(distance_est_m, speed_kmh)

        # -- F: Sensor fusion score ------------------------------------------------
        # fusion score blends camera confidence and ultrasonic confidence
        # into one number, instead of a blunt OR/AND rule. Weighted 70/30
        # toward the camera since it fires earlier (before the wheel is
        # already over the pothole), which is what the ultrasonic sensor
        # under the chassis cannot do.
        fusion_score = 0.0
        if yolo_pothole:
            fusion_score = max(fusion_score, 0.7 * best_confidence + 0.3 * ultrasonic_conf)
        if ultrasonic_pothole and not yolo_pothole:
            fusion_score = max(fusion_score, ultrasonic_conf)

        if fusion_mode == 'or':
            pothole_confirmed = yolo_pothole or ultrasonic_pothole
        elif fusion_mode == 'and':
            pothole_confirmed = yolo_pothole and ultrasonic_pothole
        else:  # 'fusion' (default, recommended -- also used for alert tiering below)
            pothole_confirmed = fusion_score >= 0.5

        # -- G: Alert tiering using the distance/time estimate --------------------
        alert_level = "none"
        if pothole_confirmed:
            if time_to_reach is not None and time_to_reach <= URGENT_TIME_SEC:
                alert_level = "urgent"
            elif time_to_reach is not None and time_to_reach <= CAUTION_TIME_SEC:
                alert_level = "caution"
            elif time_to_reach is None:
                alert_level = "caution"   # no distance estimate available -- be safe
            else:
                alert_level = "caution"

        # -- H: Draw overlays --------------------------------------------------------
        status_color = (0, 0, 255) if pothole_confirmed else (0, 255, 0)
        status_text  = f"POTHOLE! ({alert_level.upper()})" if pothole_confirmed else "Road Clear"

        if source_type in ['video', 'usb', 'picamera']:
            cv2.putText(frame, f'FPS: {avg_frame_rate:0.1f}',
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

        cv2.putText(frame, f'Raw/Confirmed: {raw_count}/{len(confirmed)}',
            (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
        cv2.putText(frame, status_text,
            (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.85, status_color, 2)

        if yolo_pothole:
            cv2.putText(frame, f'Conf: {best_confidence:.0%}  Fusion: {fusion_score:.2f}',
                (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,0), 2)

        if distance_est_m is not None:
            ttr_txt = f'{time_to_reach:.1f}s' if time_to_reach is not None else 'n/a'
            cv2.putText(frame, f'Range: ~{distance_est_m:.1f}m  TTR: {ttr_txt}',
                (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,200,255), 2)

        if current_distance is not None:
            us_color = (0,0,255) if ultrasonic_pothole else (200,200,200)
            cv2.putText(frame, f'Ultrasonic: {current_distance:.1f}cm',
                (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.55, us_color, 2)

        if do_enhance:
            cv2.putText(frame, 'Enhance: ON (low-light/fog)',
                (10, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,165,255), 2)

        # -- I: Buzzer + LCD -------------------------------------------------------
        if pothole_confirmed:
            conf_str = f'{best_confidence:.0%}' if yolo_pothole else 'Sensor'
            dist_str = f'{distance_est_m:.1f}m' if distance_est_m is not None else '--'
            show_lcd(f"POTHOLE! {alert_level.upper()}", f"{conf_str} {dist_str}")
            if alert_level == "urgent":
                buzz(0.5)          # longer buzz = more urgent
            else:
                buzz(0.2)
        else:
            dist_str = f'{current_distance:.1f}cm' if current_distance else 'No sensor'
            show_lcd("Road Clear", dist_str)

        # -- J: Show frame (skipped entirely in --headless mode to save CPU) -----
        if not headless:
            cv2.imshow('Pothole Detector', frame)
        if record:
            recorder.write(frame)

        if not headless:
            key = cv2.waitKey() if source_type in ['image','folder'] else cv2.waitKey(1)
            if key in [ord('q'), ord('Q')]:
                break
            elif key in [ord('s'), ord('S')]:
                cv2.waitKey()
            elif key in [ord('p'), ord('P')]:
                cv2.imwrite('capture.png', frame)
                print("Screenshot saved: capture.png")

        # -- K: FPS + latency bookkeeping -------------------------------------------
        t_stop = time.perf_counter()
        total_latency_ms = (t_stop - t_start) * 1000.0
        frame_rate_calc = 1.0 / (t_stop - t_start) if (t_stop - t_start) > 0 else 0.0
        if len(frame_rate_buffer) >= fps_avg_len:
            frame_rate_buffer.pop(0)
        frame_rate_buffer.append(frame_rate_calc)
        avg_frame_rate = np.mean(frame_rate_buffer)

        # -- L: CSV logging (this is what gives you real numbers for the paper) ----
        if csv_writer is not None:
            csv_writer.writerow([
                datetime.now().isoformat(timespec='milliseconds'),
                round(capture_ms, 2), round(inference_ms, 2), round(total_latency_ms, 2),
                round(frame_rate_calc, 2), int(do_enhance), round(brightness, 1),
                raw_count, len(confirmed), round(best_confidence, 3), round(best_texture, 1),
                current_distance if current_distance is not None else '',
                int(ultrasonic_pothole),
                round(fusion_score, 3),
                round(distance_est_m, 2) if distance_est_m is not None else '',
                round(time_to_reach, 2) if time_to_reach is not None else '',
                alert_level
            ])


# =============================================================================
# SECTION 12: CLEANUP -- ALWAYS RUNS EVEN ON ERROR OR Ctrl+C
# =============================================================================

except KeyboardInterrupt:
    print("\nStopped by Ctrl+C")

finally:
    print(f'\nAverage FPS: {avg_frame_rate:.2f}')

    if source_type == 'video':
        cap.release()
    elif source_type in ['usb', 'picamera'] and video_stream is not None:
        video_stream.stop()
        cap.release()

    if record:
        recorder.release()

    if not headless:
        cv2.destroyAllWindows()

    if csv_file is not None:
        csv_file.close()
        print(f"Metrics log saved to: {log_csv_path}")

    if h is not None:
        lgpio.gpio_write(h, BUZZER_PIN, 0)
        lgpio.gpiochip_close(h)
        print("GPIO cleaned up (lgpio)")

    if lcd:
        lcd.clear()
        lcd.write_string("Goodbye!")
        time.sleep(1)
        lcd.clear()

    print("System shut down cleanly. Good luck with your demo!")
