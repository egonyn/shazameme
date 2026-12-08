### IMPORTS ###

from pathlib import Path
import urllib.request
import time

import cv2
import numpy as np
import mediapipe as mp


### PATH CONSTANTS ###

ASSETS_PATH = Path("assets")
DEBUG_DIR = Path("debug")
REPORT_FILE = Path("report.txt")

POSE_PATH = Path("models/pose_landmarker_full.task")
POSE_URL = ("https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Full/resolve/main/pose_landmarker_full.task") #found in the doooocc, im not rly sure
HAND_PATH = Path("models/hand_landmarker.task")
HAND_URL = ("https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task") 


### NUMERICAL CONSTANTS ###

VIS_MIN = 0.5 #visibilite min (dans landmarks), si c'est en dessous on dit que c'est invisible (et c'est ciao)
MEME_H = 480
MISSING_PENALTY = 0.3
HANDS_WEIGHTS = 0.5
HAND_MISSING_PENALTY = 0.2
HYSTERESIS = 0.1


### MEDIAPIPE LANDMARKS ###

#landmarks (see scheme in report)
NOSE = 0
L_SHOULDER = 11
R_SHOULDER = 12
L_ELBOW = 13
R_ELBOW = 14
L_WRIST = 15
R_WRIST = 16
L_HIP = 23
R_HIP = 24

FEATURE_POINTS = [NOSE, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST, L_HIP, R_HIP]
LINKS = [(11,12), (11,13), (13, 15), (12,14), (14,16), (11,23), (12,24), (23,24)] 
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


### LANDMARKER INITIALIZATION ###


def download_models():
    """
    Download the pose and hand models if necessary.
    """

    if not POSE_PATH.exists():
        print("Downloading pose model !!")
        urllib.request.urlretrieve(POSE_URL, POSE_PATH)
    
    if not HAND_PATH.exists():
        print("Downloading hand model !!")
        urllib.request.urlretrieve(HAND_URL, HAND_PATH)


def make_pose_landmarker(video):
    """
    Initialize the landmarker for poses.
    :video: True if we want to process a video (webcam), False for an image
    """

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options = mp.tasks.BaseOptions(model_asset_path=str(POSE_PATH)),
        running_mode = mp.tasks.vision.RunningMode.VIDEO if video else mp.tasks.vision.RunningMode.IMAGE,
        num_poses = 1, #je crois que il faut modifier ici si on veut un joueur 2
        #ajouter de la confidence ici si ça marche pas les tests sans -> infos dans options dans la doc
    )

    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def make_hand_landmarker(video):
    """
    Initialize the landmarker for hand detection.
    :video: True if we want to process a video (webcam), False for an image
    """

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options = mp.tasks.BaseOptions(model_asset_path=str(HAND_PATH)),
        running_mode = mp.tasks.vision.RunningMode.VIDEO if video else mp.tasks.vision.RunningMode.IMAGE,
        num_hands = 2,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


### LANDMARK DETECTION AND EXTRACTION ###


def detect_landmarks(pose_lm, hand_lm, frame, timestamp=None):
    """
    Detect pose and hand landmarks in a frame.
    :pose_lm: PoseLandmarker object
    :hand_lm: HandLandmarker object
    :frame: BGR image (numpy array)
    :timestamp: timestamp in milliseconds (for video), None for image
    :return: (pose_result, hand_result)
    """

    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    
    if timestamp is None: #si ce n'est pas une vidéo
        pose_result = pose_lm.detect(image_mp)
        hand_result = hand_lm.detect(image_mp)
        return pose_result, hand_result
    
    else: #c'est une vidéo
        pose_result = pose_lm.detect_for_video(image_mp, timestamp)
        hand_result = hand_lm.detect_for_video(image_mp, timestamp)
        return pose_result, hand_result


def extract_hands(hand_result, w, h, center_x):
    """
    Extract hand landmarks and normalize them.
    :hand_result: Result from hand landmarker
    :w: Width of the image
    :h: Height of the image
    :center_x: X coordinate of the center of the body
    :return: Dictionary {"G": left hand, "D": right hand} where each hand is
             either None (not detected) or an array of 21 normalized points
             (x,y) relative to the wrist and hand size
    """

    found = []
    hands = {"G": None, "D": None}

    for hand in hand_result:
        pts = np.array([[p.x * w, p.y * h] for p in hand])      # en pixels
        size = np.linalg.norm(pts[9] - pts[0])                  # poignet -> base du majeur
        if size < 1:
            continue
        found.append((pts[0][0], (pts - pts[0]) / size))        # (x du poignet, forme)

    if len(found) >= 2:
        a, b = found[0], found[1]
        if a[0] > b[0]:
            a, b = b, a                                         # a = la plus à gauche
        hands["G"], hands["D"] = a[1], b[1]
    
    elif len(found) == 1:
        side = "G" if found[0][0] < center_x else "D"           # côté par rapport au corps
        hands[side] = found[0][1]

    return hands


def extract_features(pose_result, hand_result, w, h):
    """
    Extract features from pose and hand landmarks.
    :pose_result: Result from pose landmarker
    :hand_result: Result from hand landmarker
    :w: Width of the image
    :h: Height of the image
    :return: ((pose_pts, ok, hands), None) if successful, (None, reason) if not
    """
    
    if not pose_result.pose_landmarks:
        return None, "No pose detected"

    lm = pose_result.pose_landmarks[0] #liste des landmarks du joueur 1 en gros, si on veut un j2 on met [1]
    pts = np.array([[p.x * w, p.y * h] for p in lm]) #liste des 33 pts de la pose
    vis = np.array([p.visibility for p in lm]) #liste des 33 visibilites de la pose

    if vis[L_SHOULDER] < VIS_MIN or vis[R_SHOULDER] < VIS_MIN:
        return None, "Shoulder(s) not visible"
    
    center_shoulder = (pts[L_SHOULDER] + pts[R_SHOULDER]) / 2
    width = np.linalg.norm(pts[L_SHOULDER] - pts[R_SHOULDER])
    if width < 1e-3:
        return None, "Shoulder(s) too close!!"

    pose_pts = (pts[FEATURE_POINTS] - center_shoulder) / width #on ne garde que les points d'interet et on les normalise
    ok = vis[FEATURE_POINTS] >= VIS_MIN #liste de booléens pour savoir si les points sont visibles ou pas
    hands = extract_hands(hand_result.hand_landmarks, w, h, center_shoulder[0]) #on recupere les mains
    return (pose_pts, ok, hands), None


### LANDMARK DRAWING ###


def to_pixels(point, w, h):
    return (int (point.x * w), int(point.y * h))


def draw_landmarks(img, landmarks, connections, color, indices=None, min_visibility=None):
    """
    Draw landmarks and connections on an image.
    :img: BGR image (numpy array)
    :landmarks: List of landmarks
    :connections: List of pairs of indices to connect
    :color: Color of the landmarks and connections
    :indices: List of indices to draw (None for all)
    :min_visibility: Minimum visibility to draw a landmark (None for no check)
    """
  
    h, w = img.shape[:2]
    if indices is None:
        indices = range(len(landmarks))

    points = {}
    for i in indices:
        x, y = to_pixels(landmarks[i], w, h)
        visibility = min_visibility is None or (landmarks[i].visibility is not None and landmarks[i].visibility >= min_visibility)
        points[i] = (x, y) if visibility and 0<= x < w and 0 <= y < h else None

    for a, b in connections:
        p1, p2 = points.get(a), points.get(b)
        if p1 is not None and p2 is not None:
            cv2.line(img, p1, p2, color, 2)
    
    for p in points.values():
        if p is not None:
            cv2.circle(img, p, 3, color, -1)


def draw_detected(image, pose_result, hand_result):
    """
    Draw pose and hand landmarks on an image.
    :image: BGR image (numpy array)
    :pose_result: Result from pose landmarker
    :hand_result: Result from hand landmarker
    """

    if pose_result.pose_landmarks:
        draw_landmarks(image, pose_result.pose_landmarks[0], LINKS, color=(0, 255, 0), indices=FEATURE_POINTS + [L_SHOULDER, R_SHOULDER], min_visibility=VIS_MIN)
    for hand in hand_result.hand_landmarks:
        draw_landmarks(image, hand, HAND_CONNECTIONS, color=(255, 0, 0), min_visibility=None)


### MEME LOADING ###


def load_memes(pose_lm, hand_lm):
    """
    Load memes from the assets directory, detect landmarks, and extract features.
    :pose_lm: PoseLandmarker object
    :hand_lm: HandLandmarker object
    :return: List of memes with features and a write a report of any issues
    """

    DEBUG_DIR.mkdir(exist_ok=True)
    exts = {".jpg", ".jpeg", ".png",".webp"}
    files = []
    for f in ASSETS_PATH.iterdir():
        if f.suffix.lower() in exts:
            files.append(f)
    files =sorted(files)

    memes = []
    report = []

    for path in files:
        img = cv2.imread(str(path))
        if img is None:
            report.append(f"KO  {path.name}  image non lisible")
            continue
        
        h, w = img.shape[:2]
        img = cv2.resize(img, (int(w * MEME_H / h), MEME_H))
        h, w = img.shape[:2]
        pose_result, hand_result = detect_landmarks(pose_lm, hand_lm, img)

        debug = img.copy()
        draw_detected(debug, pose_result, hand_result)
        cv2.imwrite(str(DEBUG_DIR / f"{path.name}"), debug)

        feats, reason = extract_features(pose_result, hand_result, w, h)
        if feats is None:
            report.append(f"KO {path.name}  {reason}")
        else:
            pts, ok, hands = feats
            n_hand = sum(h is not None for h in hands.values())
            memes.append({
                "name": path.stem,
                "image": img,
                "pts": pts,
                "ok": ok,
                "hands": hands,
                "pose_result": pose_result,
                "hand_result": hand_result}
            )
            report.append(f"OK {path.name}  ({int(ok.sum())}/9 points visibles, {n_hand} mains detectees)")

    REPORT_FILE.write_text("\n".join(report), encoding="utf-8")
    n_ko = sum(line.startswith("KO") for line in report)
    print(f"{len(memes)} images exploitables, {n_ko} rejetées (voir rapport)")

    return memes


### MEME MATCHING WITH WEBCAM ###


def hand_distance(a, b):
    """
    Compute the distance between two hands.
    :a: Array of 21 normalized points for hand A, or None if not detected
    :b: Array of 21 normalized points for hand B, or None if not detected
    :return: Distance between the hands, or a penalty if one or both are missing
    """

    if a is None and b is None:
        return 0.0
    if a is None or b is None:
        return HAND_MISSING_PENALTY
    return HANDS_WEIGHTS * np.linalg.norm(a - b, axis=1).mean()


def distance(feats_a, feats_b):
    """
    Compute the distance between two sets of features.
    :feats_a: Tuple of (pts, ok, hands) for the first set
    :feats_b: Tuple of (pts, ok, hands) for the second set
    :return: Distance between the feature sets
    """

    #distance petite = poses similaires
    a_pose_pts, a_ok, a_hands = feats_a
    b_pose_pts, b_ok, b_hands = feats_b
    common = a_ok & b_ok

    if not common.any():
        return 1e9
    
    d_body = np.linalg.norm(a_pose_pts[common] - b_pose_pts[common], axis=1).mean()
    d_body += MISSING_PENALTY * np.sum(a_ok != b_ok)
    d_hands = hand_distance(a_hands["G"], b_hands["G"]) + hand_distance(a_hands["D"], b_hands["D"])

    return d_body + d_hands


def find_best_meme(webcam_features, memes, current=None):
    """
    Find the best matching meme for the given webcam features.
    :webcam_features: Tuple of (pts, ok, hands) for the webcam features
    :memes: List of memes with features
    :current: Index of the current best meme (for hysteresis), or None
    :return: (best_index, best_distance)
    """

    dists = [distance(webcam_features, (m["pts"], m["ok"], m["hands"])) for m in memes]
    best = int(np.argmin(dists))

    if current is not None and dists[best] >= dists[current] - HYSTERESIS:
        best = current

    return best, dists[best]


### DISPLAY FUNCTIONS ###


def display_webcam_and_meme(webcam_image, meme_image):
    """
    Display the webcam image and the meme image side by side.
    :webcam_image: BGR image from the webcam
    :meme_image: BGR image of the meme
    """

    h, w = webcam_image.shape[:2]
    meme_h, o_w = meme_image.shape[:2]

    scale = min(w / o_w, h / meme_h)
    n_w = int(o_w * scale)
    n_h = int(meme_h * scale)
    meme_resized = cv2.resize(meme_image, (n_w, n_h))

    meme_canvas = np.zeros((h,w,3), dtype=np.uint8)
    x_offset =(w-n_w)//2
    y_offset=(h-n_h)//2
    meme_canvas[y_offset:y_offset+n_h,x_offset:x_offset+n_w] = meme_resized

    cv2.imshow("shazameme --- Nina L. & Jimi J.", np.hstack((webcam_image, meme_canvas)))


def best_meme_from_webcam(show_landmarks=True):
    """
    Main function to capture webcam input, detect landmarks, and find the best matching meme.
    :show_landmarks: True to draw landmarks on the images, False otherwise
    """

    download_models()
    memes = load_memes(make_pose_landmarker(video=False), make_hand_landmarker(video=False))
    if not memes: 
        print("pas d'image exploitable, voir report.txt")
        return

    pose_lm = make_pose_landmarker(video=True)
    hand_lm = make_hand_landmarker(video = True)
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        print("impossible d'ouvrir la webcam")
        return
    
    t0 = time.time()
    current = None
    current_dist = None

    while cap.isOpened():
        ret, webcam_image = cap.read()
        if not ret:
            break
        webcam_image=cv2.flip(webcam_image, 1) 
        h, w = webcam_image.shape[:2]

        timestamp = int((time.time() - t0) *1000)
        pose_result, hand_result = detect_landmarks(pose_lm, hand_lm, webcam_image, timestamp)
        feats, reason = extract_features(pose_result, hand_result, w, h)

        if show_landmarks:
            draw_detected(webcam_image,pose_result, hand_result)
        

        if feats is not None:
            #pts, ok, hands = feats
            current, current_dist = find_best_meme(feats, memes, current)

        else:
            cv2.putText(webcam_image, reason, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        if current is not None:
            best_meme = memes[current]
            meme_image = best_meme["image"].copy()
            if show_landmarks :
                draw_detected(meme_image, best_meme["pose_result"], best_meme["hand_result"])
            cv2.putText(webcam_image, f"Meme : {best_meme['name']}", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(webcam_image, f"Distance : {current_dist:.2f}", (20,70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            meme_image = np.zeros_like(webcam_image)

        display_webcam_and_meme(webcam_image, meme_image)

        
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    
    cap.release()
    cv2.destroyAllWindows()


### MAIN ###


if __name__ == "__main__":
    best_meme_from_webcam(show_landmarks=True)

#test sur les memes uniquement
# if __name__ == "__main__":
#     download_model()
#     load_memes(make_landmarker(video=False))

#meme a ajouter : un parfait avec la main, singe qui reflechi svppp
