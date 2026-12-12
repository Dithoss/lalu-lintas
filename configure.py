import argparse
import json
from pathlib import Path
import cv2
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--video', default='dataset/videos/cam_9.mp4')
args = parser.parse_args()
video_path = Path(args.video)
config_path = Path('config') / f'{video_path.stem}.json'
cap = cv2.VideoCapture(str(video_path))
success, frame = cap.read()
cap.release()
if not success:
    raise SystemExit(f'Cannot read video: {video_path}')
height, width = frame.shape[:2]
lanes = {}
if config_path.exists():
    try:
        data = json.loads(config_path.read_text(encoding='utf-8'))
        if data['frame_size'] != [width, height]:
            raise ValueError('Frame size mismatch')
        lanes = data['lanes']
        if not isinstance(lanes, dict):
            raise ValueError('Invalid lanes')
        for polygon in lanes.values():
            arr = np.asarray(polygon, dtype=np.int32)
            if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 3 or cv2.contourArea(arr) == 0:
                raise ValueError('Invalid polygon')
    except (ValueError, KeyError, TypeError) as error:
        raise SystemExit(f'Invalid configuration: {error}. Rename or remove {config_path} before rebuilding.')

points = []
active = None
selected = 0
drag_index = None
window = 'Lane Configuration'

def midpoints():
    if len(points) < 3:
        return []
    return [((p[0]+points[(i+1)%len(points)][0])//2,
            (p[1]+points[(i+1)%len(points)][1])//2)
            for i,p in enumerate(points)]

def nearest(items, x, y):
    if not items:
        return None
    distances = [np.hypot(p[0]-x, p[1]-y) for p in items]
    i = int(np.argmin(distances))
    return i if distances[i] < 10 else None

def mouse_callback(event, x, y, flags, param):
    global drag_index
    x = max(0, min(width-1, x))
    y = max(0, min(height-1, y))
    if event == cv2.EVENT_LBUTTONDOWN:
        drag_index = nearest(points, x, y)
        if drag_index is not None:
            return
        i = nearest(midpoints(), x, y)
        if i is not None:
            points.insert(i+1, [x,y])
            drag_index = i+1
        else:
            points.append([x,y])
            drag_index = len(points)-1
    elif event == cv2.EVENT_MOUSEMOVE and drag_index is not None:
        if flags & cv2.EVENT_FLAG_LBUTTON:
            points[drag_index] = [x,y]
        else:
            drag_index = None
    elif event == cv2.EVENT_LBUTTONUP:
        drag_index = None
    elif event == cv2.EVENT_RBUTTONDOWN:
        i = nearest(points, x, y)
        if i is not None:
            points.pop(i)
        drag_index = None

cv2.namedWindow(window, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window, min(width, 1200), min(height, round(height*min(width,1200)/width)))
cv2.setMouseCallback(window, mouse_callback)
while True:
    display = frame.copy()
    overlay = frame.copy()
    names = list(lanes)
    selected = selected % len(names) if names else 0
    for name, polygon in lanes.items():
        if name == active:
            continue
        arr = np.asarray(polygon, dtype=np.int32)
        cv2.fillPoly(overlay, [arr], (0,255,0))
        color = (0,255,255) if name == names[selected] else (0,255,0)
        cv2.polylines(display, [arr], True, color, 2)
        x,y = arr[0]
        cv2.putText(display, name, (int(x), max(15,int(y)-8)), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
    display = cv2.addWeighted(overlay,.2,display,.8,0)
    if len(points) >= 2:
        cv2.polylines(display,[np.asarray(points,dtype=np.int32)],len(points)>=3,(0,255,255),2)
    for x,y in midpoints():
        cv2.circle(display,(x,y),6,(255,0,0),-1)
        cv2.putText(display,'+',(x-4,y+4),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1)
    for x,y in points:
        cv2.circle(display,(x,y),5,(0,0,255),-1)
    instructions = [f'Video: {video_path.name}', f'Selected: {names[selected] if names else "None"} | Editing: {active or "New lane"}',
                    f'Points: {len(points)} | Lanes: {len(lanes)}', 'Click: Add / Drag | Blue +: Insert | Right click: Delete point',
                    'N: Confirm | TAB: Select lane | E: Edit selected', 'R: Reset points | ESC: Cancel edit | D: Delete selected', 'S: Save | Q: Quit']
    for i,label in enumerate(instructions):
        pos = (12,22+i*22)
        cv2.putText(display,label,pos,cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),3)
        cv2.putText(display,label,pos,cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
    cv2.imshow(window,display)
    key = cv2.waitKey(20)&0xff
    if key == ord('n'):
        if len(points)<3 or cv2.contourArea(np.asarray(points,dtype=np.int32)) == 0:
            print('Need at least 3 points and nonzero area')
            continue
        name = active
        if name is None:
            i = 1
            while f'Lane {i}' in lanes:
                i += 1
            name = f'Lane {i}'
        lanes[name] = [p.copy() for p in points]
        selected = list(lanes).index(name)
        points.clear(); active = None; drag_index = None
        print(f'{name} confirmed')
    elif key == 9 and names:
        selected = (selected+1)%len(names)
    elif key == ord('e') and names and not points and active is None:
        active = names[selected]
        points.extend([p.copy() for p in lanes[active]])
    elif key == ord('r'):
        points.clear(); drag_index = None
    elif key == 27:
        points.clear(); active = None; drag_index = None
    elif key == ord('d') and names and not points and active is None:
        del lanes[names[selected]]
    elif key == ord('s'):
        if points or active is not None or not lanes:
            print('Confirm current lane with N or cancel with ESC before saving')
            continue
        config_path.parent.mkdir(parents=True,exist_ok=True)
        temp = config_path.with_suffix('.tmp')
        temp.write_text(json.dumps({'frame_size':[width,height],'lanes':lanes},indent=4),encoding='utf-8')
        temp.replace(config_path)
        print(f'Saved: {config_path}')
    elif key == ord('q'):
        break
    if cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
        break
cv2.destroyAllWindows()