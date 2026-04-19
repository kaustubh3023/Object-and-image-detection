import torch,cv2,random,os,time
import torch.nn as nn
from torch.autograd import Variable
import numpy as np
import pickle as pkl
import argparse
import threading, queue
from torch.multiprocessing import Pool, Process, set_start_method
from util import write_results, load_classes
from preprocess import letterbox_image
from darknet import Darknet
from imutils.video import WebcamVideoStream,FPS
# from camera import write
import win32com.client as wincl       #### Python's Text-to-speech (tts) engine for windows, multiprocessing
speak = wincl.Dispatch("SAPI.SpVoice")    #### This initiates the tts engine

torch.multiprocessing.set_start_method('spawn', force=True)

##  Setting up torch for gpu utilization
if torch.cuda.is_available():
    torch.backends.cudnn.enabled = True 
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True
    torch.set_default_tensor_type('torch.cuda.FloatTensor')

def prep_image(img, inp_dim):
    """
    Prepare image for inputting to the neural network.
    Returns a Variable
    """
    orig_im = img
    dim = orig_im.shape[1], orig_im.shape[0]
    img = (letterbox_image(orig_im, (inp_dim, inp_dim)))
    img_ = img[:, :, ::-1].transpose((2, 0, 1)).copy()
    img_ = torch.from_numpy(img_).float().div(255.0).unsqueeze(0)
    return img_, orig_im, dim

labels = {}
b_boxes = {}
def write(bboxes, img, classes, colors):
    """
        Draws the bounding box in every frame over the objects that the model detects
    """
    class_idx = bboxes
    bboxes = bboxes[1:5]
    bboxes = bboxes.cpu().data.numpy()
    bboxes = bboxes.astype(int)
    b_boxes.update({"bbox":bboxes.tolist()})
    
    cls = int(class_idx[-1])
    label = "{0}".format(classes[cls])
    labels.update({"Current Object":label})
    color = random.choice(colors)

    ## Put text configuration on frame
    text_str = '%s' % (label) 
    font_face = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.6
    font_thickness = 1
    text_w, text_h = cv2.getTextSize(text_str, font_face, font_scale, font_thickness)[0]
    text_color = [255, 255, 255]

    ## Distance Measurement for each bounding box
    x, y, w, h = int(bboxes[0]), int(bboxes[1]), int(bboxes[2]), int(bboxes[3])
    distance = (2 * 3.14 * 180) / (w + h * 360) * 1000 + 3 ### Distance measuring in Inch 
    feedback = ("{}".format(labels["Current Object"])+ " " +"is"+" at {} ".format(round(distance))+"Inches")
    print(feedback)
    
    # Draw distance text
    cv2.putText(img, str("{:.2f} Inches".format(distance)), (x + text_w, y), cv2.FONT_HERSHEY_DUPLEX, font_scale, (0, 255, 0), font_thickness, cv2.LINE_AA)
    
    # Draw bounding box rectangle
    cv2.rectangle(img, (x, y), (w + text_w - 30, h), color, 2)
    
    # Draw label text
    cv2.putText(img, text_str, (x, y - 3), font_face, font_scale, text_color, font_thickness, cv2.LINE_AA)

    return img

class ObjectDetection:
    def __init__(self, id): 
        # Try to initialize camera with timeout
        try:
            cap = cv2.VideoCapture(id)
            if not cap.isOpened():
                print("WARNING: Camera not available, using dummy mode")
                self.cap = None
                self.use_dummy = True
            else:
                cap.release()
                self.cap = WebcamVideoStream(src = id).start()
                self.use_dummy = False
        except Exception as e:
            print(f"WARNING: Camera initialization failed: {e}, using dummy mode")
            self.cap = None
            self.use_dummy = True
            
        self.cfgfile = "cfg/yolov3.cfg"
        self.weightsfile = "yolov3.weights"
        self.confidence = float(0.3)  # Lowered from 0.6 to detect more objects
        self.nms_thesh = float(0.4)   # Lowered from 0.8 for better filtering
        self.num_classes = 80
        self.classes = load_classes('data/coco.names')
        self.colors = pkl.load(open("pallete", "rb"))
        self.model = None
        self.model_ready = False
        self.width = 1280
        self.height = 720
        self.inp_dim = 160
        self.CUDA = torch.cuda.is_available()
        self.frame_count = 0
        self.camera_paused = False  # Flag to pause/resume camera
        self.camera_id = id  # Store camera ID for restarting
        
        # Start model loading in background thread
        self.init_thread = threading.Thread(target=self._load_model, daemon=True)
        self.init_thread.start()
        print("Camera initialized, model loading in background...")
    
    def stop_camera(self):
        """Actually stop and release camera hardware"""
        try:
            if self.cap is not None and not self.use_dummy:
                self.cap.stop()
                self.cap = None
            print("Camera stopped and released")
        except Exception as e:
            print(f"Error stopping camera: {e}")
    
    def start_camera(self):
        """Restart camera hardware"""
        try:
            if self.cap is None and not self.use_dummy:
                self.cap = WebcamVideoStream(src=self.camera_id).start()
                print("Camera restarted")
            elif self.use_dummy:
                print("Camera in dummy mode, cannot start")
        except Exception as e:
            print(f"Error starting camera: {e}")
    
    def pause_camera(self):
        """Pause camera capture (UI only)"""
        self.camera_paused = True
        print("Camera paused")
    
    def resume_camera(self):
        """Resume camera capture (UI only)"""
        self.camera_paused = False
        print("Camera resumed")

    def _load_model(self):
        """Load model in background thread"""
        try:
            print("Loading network.....")
            self.model = Darknet(self.cfgfile)
            self.model.load_weights(self.weightsfile)
            self.model.net_info["height"] = 160
            if self.CUDA:
                self.model.cuda()
            self.model.eval()
            self.model_ready = True
            print("Network successfully loaded")
        except Exception as e:
            print(f"ERROR loading model: {e}")
            self.model_ready = False

    def main(self):
        """Get and process one frame - called for each frame in the stream"""
        try:
            # Return blank frame if camera is paused
            if self.camera_paused:
                frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
                cv2.putText(frame, "Camera Paused", (500, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                ret, jpeg = cv2.imencode('.jpg', frame)
                return jpeg.tobytes() if ret else b""
            
            # Get frame from camera
            if self.use_dummy:
                frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
                if self.model_ready:
                    cv2.putText(frame, "Ready - No Camera", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, "Loading Model...", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            else:
                frame = self.cap.read()
                if frame is None:
                    frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
                    cv2.putText(frame, "Camera Error", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            frame = cv2.resize(frame, (self.width, self.height))
            
            # Process frame only if model is ready
            if self.model_ready:
                try:
                    img, orig_im, dim = prep_image(frame, self.inp_dim)
                    im_dim = torch.FloatTensor(dim).repeat(1, 2)
                    if self.CUDA:
                        im_dim = im_dim.cuda()
                        img = img.cuda()
                    with torch.no_grad():
                        output = self.model(Variable(img), self.CUDA)
                    
                    output = write_results(output, self.confidence, self.num_classes, nms=True, nms_conf=self.nms_thesh)
                    
                    # write_results returns 0 (int) if no detections found, or a tensor if detections exist
                    if isinstance(output, int):
                        # output == 0 means no detections
                        print("[INFO] No objects detected")
                    else:
                        # output is a tensor with detections
                        # Scale output to frame dimensions
                        output[:, 1:5] = torch.clamp(output[:, 1:5], 0.0, float(self.inp_dim)) / self.inp_dim
                        output[:, [1, 3]] *= frame.shape[1]
                        output[:, [2, 4]] *= frame.shape[0]
                        
                        # Draw bounding boxes for each detected object
                        for detection in output:
                            frame = write(detection, frame, self.classes, self.colors)
                        
                        print(f"[INFO] Detected {len(output)} objects")
                except Exception as e:
                    print(f"Error processing frame: {e}")
                    import traceback
                    traceback.print_exc()
            
            self.frame_count += 1
            
            # Encode to JPEG
            ret, jpeg = cv2.imencode('.jpg', frame)
            if ret:
                return jpeg.tobytes()
            else:
                return b""
        except Exception as e:
            print(f"Error in main(): {e}")
            import traceback
            traceback.print_exc()
            frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            cv2.putText(frame, "Error", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            ret, jpeg = cv2.imencode('.jpg', frame)
            return jpeg.tobytes() if ret else b""