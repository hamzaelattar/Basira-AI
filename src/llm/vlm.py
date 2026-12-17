import os, json, base64
import cv2
from groq import Groq
from dotenv import load_dotenv
from .prompts import DETECTION_PROMPT
from .schemas import structure


class VLM:
    def __init__(self):
        load_dotenv()
        self.client = Groq(api_key=os.environ['GROQ_API_KEY'], timeout=15, max_retries=0)
        self.model = os.environ['GROQ_MODEL']

    def detect_missing_objects(self, frame, known):
        h, w = frame.shape[:2]
        ok, buf = cv2.imencode('.jpg', frame)
        if not ok:
            raise ValueError('JPEG encoding failed')
        image = base64.b64encode(buf.tobytes()).decode('ascii')
        prompt = DETECTION_PROMPT + '\n' + json.dumps({'width':w,'height':h,'yolo_detections':known}, allow_nan=False)
        response = self.client.chat.completions.create(model=self.model, messages=[{'role':'user','content':[{'type':'text','text':prompt},{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+image}}]}], temperature=0.1, max_completion_tokens=2048, response_format={'type':'json_object'})
        return structure(json.loads(response.choices[0].message.content), w, h, known)