# Flask utils
from flask import Flask, redirect, url_for, request, render_template, Response, jsonify
from werkzeug.utils import secure_filename
from gevent.pywsgi import WSGIServer
from camera import ObjectDetection
import threading

app = Flask(__name__)

# Global camera instance - initialized once
camera_instance = None
camera_lock = threading.Lock()

def get_camera():
    global camera_instance
    if camera_instance is None:
        with camera_lock:
            if camera_instance is None:
                print("Initializing camera...")
                camera_instance = ObjectDetection(0)
    return camera_instance

@app.route("/")
def main():
    return render_template("index.html")

def gen(camera):
    while True:
        frame = camera.main()
        if frame != "":
            yield (b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(gen(get_camera()), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/toggle_camera', methods=['POST'])
def toggle_camera():
    data = request.get_json()
    state = data.get('state', True)
    camera = get_camera()
    
    if state:
        # Turn ON - restart camera
        camera.start_camera()
        camera.resume_camera()
        status = "ON"
    else:
        # Turn OFF - stop camera
        camera.pause_camera()
        camera.stop_camera()
        status = "OFF"
    
    print(f"Camera turned {status}")
    return jsonify({'status': status})


if __name__ == '__main__':
    # Serve the app with gevent
    app.run(host='127.0.0.1', threaded=True, debug = True)
