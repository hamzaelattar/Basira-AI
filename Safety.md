# Basira-AI — Décision de danger

Le module `src/safety/decision.py` évalue les obstacles à partir des observations réelles du pipeline RGB-D. La RealSense fournit la profondeur. YOLO et le VLM fournissent les étiquettes des objets détectés. Le module fonctionne sans demande vocale de l’utilisateur et sans flux simulé.

## Intégration au pipeline

1. **YOLO et RealSense.** La boucle RGB-D combine les masques YOLO avec la carte de profondeur alignée pour obtenir la distance et la position des objets. Elle évalue les observations YOLO à chaque image traitée.
2. **VLM asynchrone.** Le worker conserve la profondeur associée à l’image envoyée au VLM. À réception, la boucle retire les doublons avec les détections YOLO de cette image et calcule la distance des objets supplémentaires à partir de la profondeur correspondante.
3. **Décision.** Le module utilise la profondeur proche en priorité, puis la profondeur médiane si la première mesure est absente. Il choisit l’objet dangereux le plus proche et renvoie le niveau de risque, la raison, ainsi que les détails et le texte de l’alerte lorsqu’un danger est détecté.

## Règles actuelles

| Observation | Seuil de danger |
| --- | --- |
| Obstacle devant l’utilisateur | Distance inférieure ou égale à 1 m |
| Obstacle sur la gauche ou la droite | Distance inférieure ou égale à 0,5 m |
| Objet identifié comme escalier devant l’utilisateur | Distance inférieure ou égale à 1,5 m |

Les seuils sont provisoires et doivent être validés avec la caméra. Un obstacle sans étiquette peut déclencher une alerte si sa distance et sa position sont disponibles. La règle sur les escaliers utilise l’étiquette reçue du pipeline.

| Niveau renvoyé | Signification |
| --- | --- |
| `danger` | Au moins une observation franchit un seuil. |
| `indeterminate` | Une observation manque de distance valide ou de position, et aucun danger n’a été établi à partir des autres observations. |
| `no_danger_detected` | Aucune observation disponible ne franchit un seuil. Ce résultat ne garantit pas que le passage est libre. |

## Sorties et vérification

OpenCV affiche le niveau de décision. Le terminal affiche le message d’alerte, avec au moins deux secondes entre deux annonces. Exemple de texte produit pour une mesure de 50 cm devant l’utilisateur → « Attention, obstacle devant vous, à 50 centimètres. »

La compilation et les imports ont été vérifiés. La validation avec la caméra sur des scènes réelles et le raccordement de la sortie au TTS restent à faire.
