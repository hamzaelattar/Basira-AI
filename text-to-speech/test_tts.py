from speech_player import PiperTTS

tts = PiperTTS("models/fr_FR-siwis-medium.onnx")

vlm_response = """
Attention ! Une personne se trouve devant vous.
Un obstacle se trouve à environ deux mètres sur votre droite.
"""

tts.speak(vlm_response)
