from pathlib import Path
import urllib.request
import time

import cv2
import numpy as np
import mediapipe as mp

#path
ASSETS_PATH = Path("assets")
DEBUG_DIR = Path("debug")
REPORT_FILE = Path("report.txt")


MODEL_PATH = Path("pose_landmarker_full.task")
MODEL_URL = ("https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Full/resolve/main/pose_landmarker_full.task") #found in the doooocc, im not rly sure

VIS_MIN = 0.5 #visibilite min (dans landmarks), si c'est en dessous on dit que c'est invisible (et c'est ciao)
MEME_H = 480
MISSING_PENALTY = 0.3
HYSTERESIS = 0.1

#landmarks (see scheme in report)
NOSE = 0
L_SHOULDER = 11
R_SHOULDER = 12
L_ELBOW = 13
R_ELBOW = 14
L_WRIST = 15
R_WRIST = 16
FEATURE_POINTS = [NOSE, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST]
LINKS = [(11,12), (11,13), (13, 15), (12,14), (14,16)] 

def download_model():
    if not MODEL_PATH.exists():
        print("Downloading model !!")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

def make_landmarker(video): #equivalent a _init_hand/face_landmarker
    #si video == true -> webcam, sinon c'est une image
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options = mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode = mp.tasks.vision.RunningMode.VIDEO if video else mp.tasks.vision.RunningMode.IMAGE,
        num_poses = 1, #je crois que il faut modifier ici si on veut un joueur 2
        #ajouter de la confidence ici si ça marche pas les tests sans (etape 1) -> infos dans options dans la doc
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)

def extract_features(result): #result c'est ce que renvoir (landmarker.detect(mp_image)) de type PoseLandmarkerResult
    #renvoie ((pts, ok), None) si ça marche, sinn (none, raison)
    if not result.pose_landmarks:
        return None, "aucune pose detectee"

    lm = result.pose_landmarks[0] #liste des landmarks du jueur 1 en gros, si on veut un j2 on met [1]
    pts = np.array([[p.x, p.y] for p in lm]) #liste des 33 pts de la pose
    vis = np.array([p.visibility for p in lm]) #liste des 33 visibilites de la pose

    if vis[L_SHOULDER] < VIS_MIN or vis[R_SHOULDER] < VIS_MIN:
        return None, "epaule.s non visible.s"
    
    center_shoulder = (pts[L_SHOULDER] + pts[R_SHOULDER]) / 2
    width = np.linalg.norm(pts[L_SHOULDER] - pts[R_SHOULDER])
    if width < 1e-3:
        return None, "epaule.s trop proche.s/de profil"

    pts_norm = (pts[FEATURE_POINTS] - center_shoulder) / width #on ne garde que les points d'interet et on les normalise
    ok = vis[FEATURE_POINTS] >= VIS_MIN #liste de booléens pour savoir si les points sont visibles ou pas
    return (pts_norm, ok), None


    

def to_pixels(point, w, h):
    return (int (point.x * w), int(point.y * h))


def draw_upper_body(img, result):
    #dessin du squelette pour debug
    if not result.pose_landmarks:
        return 
    h, w = img.shape[:2]
    lm = result.pose_landmarks[0] #pareil que au dessus

    for a, b in LINKS:
        if lm[a].visibility >= VIS_MIN and lm[b].visibility >= VIS_MIN:
            cv2.line(img, to_pixels(lm[a], w, h), to_pixels(lm[b], w, h), (0, 255, 0), 2)
    for i in FEATURE_POINTS + [L_SHOULDER, R_SHOULDER]:
        if lm[i].visibility >= VIS_MIN:
            cv2.circle(img, to_pixels(lm[i], w, h), 5, (0, 0, 255), -1)


def load_memes(landmarker):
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
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

        debug = img.copy()
        draw_upper_body(debug, result)
        cv2.imwrite(str(DEBUG_DIR / f"{path.name}.jpg"), debug)

        feats, reason = extract_features(result)
        if feats is None:
            report.append(f"KO {path.name}  {reason}")
        else:
            pts, ok = feats
            memes.append({"name": path.stem, "image": img, "pts": pts, "ok": ok})
            report.append(f"OK {path.name}  ({int(ok.sum())}/5 points visibles)")

    REPORT_FILE.write_text("\n".join(report), encoding="utf-8")
    n_ko = sum(line.startswith("KO") for line in report)
    print(f"{len(memes)} images exploitables, {n_ko} rejetées (voir rapport)")

    return memes

#test sur les memes uniquement
# if __name__ == "__main__":
#     download_model()
#     load_memes(make_landmarker(video=False))

def distance(a_pts, a_ok, b_pts, b_ok):
    #distance petite = poses similaires
    common = a_ok & b_ok
    if not common.any():
        return 1e9
    d = np.linalg.norm(a_pts[common] - b_pts[common], axis=1).mean()
    mismatch = np.sum(a_ok != b_ok)
    return d + mismatch * MISSING_PENALTY



#test pour webcam, completement genere j'ai rien ecrit, c'est juste pour voir si ça marche
# if __name__ == "__main__":
#     download_model()
#     landmarker = make_landmarker(video=True)
#     cap = cv2.VideoCapture(0)
#     t0 = time.time()
#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             break
#         frame = cv2.flip(frame, 1)
#         rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         ts = int((time.time() - t0) * 1000)
#         result = landmarker.detect_for_video(
#             mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
#         draw_upper_body(frame, result)
#         feats, reason = extract_features(result)
#         if feats is not None:
#             print(np.round(feats[0][3], 2), end="\r")   # poignet gauche seulement
#         cv2.imshow("test webcam !!", frame)
#         if cv2.waitKey(1) & 0xFF == ord("q"):
#             break
#     cap.release()
#     cv2.destroyAllWindows()

def main():

    download_model()
    memes = load_memes(make_landmarker(video=False))
    if not memes: 
        print("pas d'image exploitable, voir report.txt")
        return

    landmarker = make_landmarker(video=True)
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        print("impossible d'ouvrir la webcam")
        return
    
    t0 = time.time()
    current = None
    current_dist = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame=cv2.flip(frame, 1) 

        rgb= cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb) #a revoir  
        timestamp = int((time.time() - t0) *1000)
        result = landmarker.detect_for_video(mp_img, timestamp)

        draw_upper_body(frame, result)
        feats, reason = extract_features(result)

        if feats is not None:
            pts, ok = feats
            dists = [distance(pts, ok, m["pts"], m["ok"]) for m in memes]
            best = int(np.argmin(dists))

            if current is None or dists[best] < dists[current] - HYSTERESIS:
                current = best
            current_dist = dists[current]

        else:
            cv2.putText(frame, reason, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        if current is not None:
            meme = memes[current]["image"]
            h = frame.shape[0]
            meme = cv2.resize(meme, (int(meme.shape[1] * h / meme.shape[0]), h))
            display = np.hstack([frame, meme ])
            label = f"{memes[current]['name']} (dist {current_dist:.2f})"
            cv2.putText(display, label, (frame.shape[1] + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        else:
            display = frame
        
        cv2.imshow("shazameme", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()





#meme a ajouter : absolute cinema, un parfait avec la main, singe qui reflechi svppp
