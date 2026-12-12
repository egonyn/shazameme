import os
import cv2
import mediapipe as mp
import numpy as np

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

BODY_INDICES = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26]

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


### DÉTECTION DES LANDMARKS ###


def landmarks_from_image(image):
        """
        Détecte les landmarks du corps et des mains à partir d'une image.
        :image: Image d'entrée (BGR)
        :return: Tuple (pose_landmarks, left_hand_landmarks, right_hand_landmarks)
        """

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

        return pose, left_hand, right_hand


def normalize_landmarks(pose, left_hand, right_hand, image):
    """
    Normalise les landmarks du corps et des mains par rapport à la taille de l'image.
    :pose: Liste des landmarks du corps (ou None si non détecté)
    :left_hand: Liste des landmarks de la main gauche (ou None si non détecté)
    :right_hand: Liste des landmarks de la main droite (ou None si non détecté)
    :image: Image d'entrée (pour obtenir la taille)
    :return: Dictionnaire avec les landmarks normalisées (features)
    """

    height, width = image.shape[:2]

    def to_pixels(landmark):
        return np.array([landmark.x * width, landmark.y * height])

    # Normalisation du corps
    body, center, scale = None, None, None

    if pose:
        center = (to_pixels(pose[23]) + to_pixels(pose[24])) / 2
        shoulders = (to_pixels(pose[11]) + to_pixels(pose[12])) / 2
        scale = np.linalg.norm(shoulders - center)

        if scale >= 1:
            body = np.array([(to_pixels(pose[i]) - center) / scale for i in BODY_INDICES])
        else:
            center, scale = None, None

    # Normalisation des mains
    def normalize_hand(hand):

        if hand is None:
            return None

        points = np.array([to_pixels(point) for point in hand])

        if center is not None:
            return (points - center) / scale
        else: # Si le corps n'est pas détecté, utiliser le poignet et la paume
            hand_center, hand_wrist = points[0], points[9]
            hand_scale = np.linalg.norm(hand_wrist - hand_center)
            if hand_scale < 1:
                return None
            return (points - hand_center) / hand_scale


    return {
        "body": body,
        "left_hand": normalize_hand(left_hand),
        "right_hand": normalize_hand(right_hand),
    }


### RÉCUPÉRATION DES DONNÉES DES MEMES ###


def load_memes():
    """
    Charge les memes depuis le dossier DATABASE_PATH et extrait leurs landmarks normalisés.
    :return: Liste de dictionnaires contenant les informations des memes.
    """

    memes = []
    extensions = (".jpg")

    # Parcourir les fichiers du dossier
    for filename in os.listdir(DATABASE_PATH):

        if not filename.lower().endswith(extensions):
            continue

        path = os.path.join(DATABASE_PATH, filename)
        image = cv2.imread(path)

        if image is None:
            print(f"Impossible de charger : {filename}")
            continue

        pose, left_hand, right_hand = landmarks_from_image(image)
        features = normalize_landmarks(pose, left_hand, right_hand, image)

        # Dictionnaire des memes
        memes.append({
            "name": filename,
            "image": image,
            "pose": pose,
            "left_hand": left_hand,
            "right_hand": right_hand,
            "features": features,
        })

    return memes


### COMPARAISON DES LANDMARKS ###


def compare_landmarks(features1, features2):
    """
    Compare deux ensembles de landmarks normalisés et retourne une distance moyenne pondérée.
    :features1: Dictionnaire des landmarks normalisés du premier ensemble.
    :features2: Dictionnaire des landmarks normalisés du second ensemble.
    :return: Distance moyenne pondérée entre les deux ensembles de landmarks.
    """

    distances = []
    weights = []

    # Comparaison du corps
    if features1["body"] is not None and features2["body"] is not None:
        distance = np.mean(np.linalg.norm(features1["body"] - features2["body"], axis=1))
        distances.append(distance)
        weights.append(0.5)

    # Comparaison des mains
    for hand in ["left_hand", "right_hand"]:
        hand1, hand2 = features1[hand], features2[hand]
        if hand1 is not None and hand2 is not None:
            distance = np.mean(np.linalg.norm(hand1 - hand2, axis=1))
            distances.append(distance)
            weights.append(0.25)

    # Aucun élément comparable
    if not distances:
        return float("inf")

    return np.average(distances, weights=weights)


def find_best_meme(webcam_features, memes):
    """
    Trouve le meme le plus proche des landmarks de la webcam.
    :webcam_features: Dictionnaire des landmarks normalisés de la webcam.
    :memes: Liste des dictionnaires des memes.
    :return: Tuple (best_meme, best_distance)
    """

    best_meme = None
    best_distance = float("inf")

    for meme in memes:

        distance = compare_landmarks(webcam_features, meme["features"])

        if distance < best_distance:
            best_distance = distance
            best_meme = meme

    return best_meme, best_distance


### VISUALISATION DES LANDMARKS ###


def draw_landmarks(image, landmarks, connections, color, indices=None):
    """
    Dessine les landmarks et leurs connexions sur l'image.
    :image: Image sur laquelle dessiner (BGR)
    :landmarks: Liste des landmarks à dessiner
    :connections: Liste des tuples représentant les connexions entre les landmarks
    :color: Couleur des landmarks et des connexions (BGR)
    :indices: Liste des indices des landmarks à dessiner (optionnel)
    """

    height, width, _ = image.shape

    if indices is None:
        indices = range(len(landmarks))

    points = {}

    for i in indices:
        landmark = landmarks[i]

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        if 0 <= x < width and 0 <= y < height:
            points[i] = (x, y)
        else:
            points[i] = None

    # Dessiner les connexions
    for start, end in connections:
        p1 = points.get(start)
        p2 = points.get(end)

        if p1 is not None and p2 is not None:
            cv2.line(image, p1, p2, color, 2)

    # Dessiner les points
    for point in points.values():
        if point is not None:
            cv2.circle(image, point, 3, color, -1)


def visualize_meme_landmarks(memes):
    """
    Visualise les landmarks des memes chargés.
    :memes: Liste des dictionnaires des memes.
    """

    # Visualisation des détections
    for meme in memes:

        image = meme["image"].copy()

        # Dessiner les landmarks
        if meme["pose"]:
            draw_landmarks(image, meme["pose"], POSE_CONNECTIONS, (0, 255, 0), BODY_INDICES)
        if meme["left_hand"]:
            draw_landmarks(image, meme["left_hand"], HAND_CONNECTIONS, (255, 0, 0))
        if meme["right_hand"]:
            draw_landmarks(image, meme["right_hand"], HAND_CONNECTIONS, (255, 0, 0))

        cv2.imshow(meme["name"], image)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


def visualize_webcam_landmarks():
    """
    Visualise les landmarks détectés en temps réel depuis la webcam.
    """

    capture = cv2.VideoCapture(0)

    while capture.isOpened():

        ret, image = capture.read()
        if not ret:
            break

        pose, left_hand, right_hand = landmarks_from_image(image)

        # Affichage des landmarks
        if pose:
            draw_landmarks(image, pose, POSE_CONNECTIONS, (0, 255, 0), BODY_INDICES)
        if left_hand:
            draw_landmarks(image, left_hand, HAND_CONNECTIONS, (255, 0, 0))
        if right_hand:
            draw_landmarks(image, right_hand, HAND_CONNECTIONS, (255, 0, 0))

        cv2.imshow("Webcam - Detection", image)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    capture.release()
    cv2.destroyAllWindows()


### COMPARER LA WEBCAM AUX MEMES ###


def display_webcam_and_meme(webcam_image, meme_image):
    """
    Affiche l'image de la webcam et l'image du meme côte à côte.
    :webcam_image: Image de la webcam (BGR)
    :meme_image: Image du meme (BGR)"""

    # Dimensions fixes de chaque zone
    height, width = webcam_image.shape[:2]

    # Redimensionner la webcam
    webcam_image = cv2.resize(webcam_image, (width, height))

    # Dimensions originales du meme
    meme_height, original_width = meme_image.shape[:2]

    # Calcul du facteur de redimensionnement
    scale = min(
        width / original_width,
        height / meme_height
    )

    new_width = int(original_width * scale)
    new_height = int(meme_height * scale)

    # Redimensionner le meme en conservant ses proportions
    meme_resized = cv2.resize(
        meme_image,
        (new_width, new_height)
    )

    # Créer une zone noire de dimensions fixes
    meme_canvas = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    # Centrer le meme dans cette zone
    x_offset = (width - new_width) // 2
    y_offset = (height - new_height) // 2

    meme_canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = meme_resized

    # Concaténer webcam et meme
    combined_image = np.hstack((webcam_image, meme_canvas))

    cv2.imshow("Webcam | Best Meme", combined_image)


def best_meme_from_webcam(show_landmarks=False):
    """
    Capture la webcam en temps réel, détecte les landmarks et trouve le meme le plus proche.
    :show_landmarks: Booléen pour afficher ou non les landmarks sur les images."""

    # Charger et préparer la base une seule fois
    memes = load_memes()
    capture = cv2.VideoCapture(0)

    while capture.isOpened():

        ret, webcam_image = capture.read()
        if not ret:
            break

        # Détection existante
        pose, left_hand, right_hand = landmarks_from_image(webcam_image)
        # Normalisation de la pose webcam
        features = normalize_landmarks(pose, left_hand, right_hand, webcam_image)

        # Affichage des landmarks
        if show_landmarks:
            if pose:
                draw_landmarks(webcam_image, pose, POSE_CONNECTIONS, (0, 255, 0), BODY_INDICES)
            if left_hand:
                draw_landmarks(webcam_image, left_hand, HAND_CONNECTIONS, (255, 0, 0))
            if right_hand:
                draw_landmarks(webcam_image, right_hand, HAND_CONNECTIONS, (255, 0, 0))

        if features and memes:

            # Recherche du mème le plus proche
            best_meme, distance = find_best_meme(features, memes)

            if best_meme:

                # Copier l'image originale du meme
                meme_image = best_meme["image"].copy()

                # Dessiner les landmarks
                if show_landmarks:
                    if best_meme["pose"]:
                        draw_landmarks(meme_image, best_meme["pose"], POSE_CONNECTIONS, (0, 255, 0), BODY_INDICES)
                    if best_meme["left_hand"]:
                        draw_landmarks(meme_image, best_meme["left_hand"], HAND_CONNECTIONS, (255, 0, 0))
                    if best_meme["right_hand"]:
                        draw_landmarks(meme_image, best_meme["right_hand"], HAND_CONNECTIONS, (255, 0, 0))

                cv2.putText(
                    webcam_image,
                    f"Meme : {best_meme['name']}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    webcam_image,
                    f"Distance : {distance:.3f}",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            else:
                meme_image = np.zeros_like(webcam_image)

        display_webcam_and_meme(webcam_image, meme_image)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    capture.release()
    cv2.destroyAllWindows()

# visualize_meme_landmarks(load_memes())
best_meme_from_webcam(show_landmarks=True)
