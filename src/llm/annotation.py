import cv2


def annotate_image(frame, objects):
    image = frame.copy()
    for obj in objects:
        x1,y1,x2,y2 = obj['bbox']
        color = (255,0,0) if obj['source']=='vlm' else (0,255,0)
        d = obj.get('distance_m')
        label = obj.get('label', obj.get('object', 'object')) + (f' {d:.2f}m' if d is not None else ' depth unknown')
        cv2.rectangle(image,(x1,y1),(x2,y2),color,2)
        cv2.putText(image,label,(x1,max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,2)
    return image
