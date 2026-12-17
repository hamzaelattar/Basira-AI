# Basira-AI

Prototype d'assistance vocale avec une caméra Intel RealSense D435i. Chaque demande déclenche une capture couleur et profondeur ainsi qu'une écoute du microphone.

![Architecture de Basira-AI, de la demande vocale à la réponse avec distances](docs/architecture-basira-ai.png)

## Pipeline

1. LangGraph lance la capture RGB-D et l'écoute. Silero clôt l'écoute après environ deux secondes sans parole. Faster-whisper transcrit la question.
2. YOLO segmente les objets connus. La profondeur alignée sert à mesurer leur distance et à les localiser.
3. Un seul appel Groq transmet l'image, la question et les détections YOLO. Le VLM renvoie les boîtes des objets supplémentaires et une réponse avec des emplacements pour les distances et positions demandées.
4. SAM 2.1 segmente ces objets sur l'image d'origine. LangGraph complète la réponse avec les mesures de la même capture, ajoute l'alerte locale si un objet franchit un seuil, puis transmet le texte à Piper.

La requête Groq contient l'image couleur, la question transcrite et les boîtes YOLO. L'audio du microphone et la carte de profondeur sont traités localement.

## Essai sous PowerShell

Depuis la racine du projet, dans le `venv` activé

```powershell
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Renseigne `GROQ_API_KEY` dans `.env`. Le modèle par défaut est `qwen/qwen3.8-27b`. Si tu changes `GROQ_MODEL`, choisis un modèle Groq compatible avec les images et le mode JSON. [Documentation Groq Vision](https://console.groq.com/docs/vision)

Les poids YOLO sont attendus dans `models/yolo/yolo11n-seg.pt`. Le dossier `models/` est ignoré par Git. Si les modèles SAM et Piper manquent, prépare-les avec ces commandes.

```powershell
New-Item -ItemType Directory -Force models/sam | Out-Null
curl.exe -fL "https://github.com/ultralytics/assets/releases/download/v8.4.0/sam2.1_t.pt" -o models/sam/sam2.1_t.pt
python -m piper_tts.download_voices --download-dir models/piper fr_FR-siwis-medium
```

Branche la RealSense et le microphone de cet ordinateur.

## Interface Streamlit

```powershell
python -m streamlit run streamlit_app.py
```

Ouvre [Basira AI en local](http://127.0.0.1:8501). Dès l'ouverture de la page, Whisper est chargé une fois et réutilisé pendant toute la durée du serveur. Clique sur **Poser une question**, puis parle dans le micro relié à l'ordinateur qui exécute Streamlit. La page affiche la transcription, la réponse et la capture brute ou annotée. Le lecteur audio permet d'écouter ou de réécouter la réponse.

## Interface terminal

Pour utiliser la sortie audio de l'ordinateur directement, lance le programme dans PowerShell.

```powershell
python -m src.main
```

Appuie sur **Entrée** puis parle quand le terminal indique `Listening...`. Le programme attend deux secondes pour détecter le début de la parole et environ deux secondes de silence pour terminer la question. Utilise **Q** pour quitter ou l'option `--once` pour limiter le lancement à une demande. Whisper est chargé au démarrage. Les poids du modèle choisi par `WHISPER_MODEL` peuvent être téléchargés au premier lancement. La lecture audio passe par le périphérique de sortie par défaut.

Pour voir la capture couleur et l'image annotée côte à côte après la réponse, lance `python -m src.main --once --show-image`. Clique sur l'image ou sur la croix pour revenir au terminal.

## Tests sans matériel

```powershell
python -m unittest discover -s tests
python -m src.audio.vad --self-test
python -m src.audio.speech_to_text --self-test
```
