from pathlib import Path
import urllib.request
import time

import cv2
import numpy as np
import mediapipe as mp

#path
ASSETS_PATH = Path("assets")
DEBUG_DIR = Path("debug")

MODEL_PATH = Path("pose_landmarker_full.task")
MODEL_URL = ("https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Full/resolve/main/pose_landmarker_full.task") #found in the doooocc, im not rly sure

VIS_MIN = 0.5 #visibilite min (dans landmarks), si c'est en dessous on dit que c'est invisible (et c'est ciao)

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
        running_mode = mp.tasks.vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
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
