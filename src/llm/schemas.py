import math


def iou(a, b):
    inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0


def structure(result, width, height, known):
    if not isinstance(result, dict) or not isinstance(result.get('detections'), list):
        raise ValueError('Invalid VLM response')
    output = []
    for obj in result['detections'][:30]:
        if not isinstance(obj, dict):
            continue
        label, box = obj.get('label'), obj.get('bbox_2d')
        if not isinstance(label, str) or not label.strip() or not isinstance(box, list) or len(box) != 4:
            continue
        if not all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 999 for v in box):
            continue
        b = [round(v/999 * (size-1)) for v, size in zip(box, [width,height,width,height])]
        if b[0] >= b[2] or b[1] >= b[3]:
            continue
        if any(iou(b, k['bbox']) > .65 for k in known + output):
            continue
        output.append({'label':label.strip()[:80], 'bbox':b, 'source':'vlm', 'distance_m':None})
    return output