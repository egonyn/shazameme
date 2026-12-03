import os
import cv2
import mediapipe as mp

# Chemin vers notre base de données
DATABASE_PATH = "assets"

# Initialisation de MediaPipe Tasks
BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode

pose_options = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="models/pose_landmarker_heavy.task"),
    running_mode=VisionRunningMode.IMAGE,
    num_poses=1
)

hand_options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="models/hand_landmarker.task"),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2
)

pose_detector = mp.tasks.vision.PoseLandmarker.create_from_options(pose_options)
hand_detector = mp.tasks.vision.HandLandmarker.create_from_options(hand_options)

POSE_CONNECTIONS = [
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28)
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def draw_landmarks(image, landmarks, connections, color):

    height, width, _ = image.shape
    points = []

    for landmark in landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        # Vérifier que le point est dans l'image
        if 0 <= x < width and 0 <= y < height:
            points.append((x, y))
        else:
            points.append(None)

    # Dessiner les connexions
    for start, end in connections:
        p1 = points[start]
        p2 = points[end]
        if p1 is None or p2 is None:
            continue
        cv2.line(image, p1, p2, color, 2)

    # Dessiner les points
    for point in points:
        if point is None:
            continue
        cv2.circle(image, point, 3, color, -1)


def load_memes():

    # Liste qui contiendra tous nos memes
    memes = []
    # Extensions acceptées
    extensions = (".jpg")

    # Parcourir les fichiers du dossier
    for filename in os.listdir(DATABASE_PATH):

        if not filename.lower().endswith(extensions):
            continue

        # Construire le chemin complet
        path = os.path.join(DATABASE_PATH, filename)

        # Charger l'image avec OpenCV
        image = cv2.imread(path)

        if image is None:
            print(f"Impossible de charger : {filename}")
            continue

        # Conversion BGR vers RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Conversion au format MediaPipe Tasks
        image_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

        # Détection du corps et des mains
        pose_results = pose_detector.detect(image_mp)
        hand_results = hand_detector.detect(image_mp)

        # Récupération des landmarks
        pose = pose_results.pose_landmarks[0] if pose_results.pose_landmarks else None
        left_hand = None
        right_hand = None
        for i, hand in enumerate(hand_results.hand_landmarks):
            handedness = hand_results.handedness[i][0].category_name
            if handedness == "Left":
                left_hand = hand
            elif handedness == "Right":
                right_hand = hand

        # Dictionnaire des memes
        memes.append({
            "name": filename,
            "image": image,
            "pose": pose,
            "left_hand": left_hand,
            "right_hand": right_hand,
        })

    return memes


def visualize_pose_and_hands(memes):

    # Visualisation des détections
    for meme in memes:

        image = meme["image"].copy()

        # Dessiner le corps
        if meme["pose"]:
            draw_landmarks(image, meme["pose"], POSE_CONNECTIONS, (0, 255, 0))

        # Dessiner la main gauche
        if meme["left_hand"]:
            draw_landmarks(image, meme["left_hand"], HAND_CONNECTIONS, (255, 0, 0))

        # Dessiner la main droite
        if meme["right_hand"]:
            draw_landmarks(image, meme["right_hand"], HAND_CONNECTIONS, (255, 0, 0))

        cv2.imshow(meme["name"], image)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


visualize_pose_and_hands(load_memes())
