import numpy as np
import cv2
import os
import torch
import copy
from pynput import keyboard
from PIL import Image
import time

from ultralytics import YOLO
import torchvision.models as models

                        
def on_press(key):
    global stop_flag
    try:
        if key.char == 's':
            print("Stopping current process...")
            stop_flag = True
    except AttributeError:
        pass


def YOLOv13_Detection(yolov13_model, device, video_path_yolo, imgsz, conf_thres, iou_thres, up_logo_cp, task_yolo_cp, up_points):

    cap = cv2.VideoCapture(video_path_yolo)
    prev_frame_time = 0
    new_frame_time = 0
    
    while True:
        if not stop_flag:
            try:
                ret, frame = cap.read()
                frame_shape =  str(frame.shape)
                
                if not ret:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                    
                start = time.time()
                
                results = yolov13_model.predict(
                    source=frame,
                    imgsz=imgsz,
                    conf=conf_thres,
                    iou=iou_thres,
                    device=device,
                    show=False,
                    save = False,
                    verbose=False
                )                                                                                                                                                                                             
                end = time.time()
                inference_time =  str(int((end - start)  * 1000))
                
                for result in results:
                    result.save(filename="result.jpg")
                    
                frame = cv2.imread("result.jpg")
                frame = cv2.resize(frame, up_points, interpolation= cv2.INTER_LINEAR)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = Image.fromarray(frame)
                frame_cp = frame.copy()  
                frame_cp.paste(up_logo_cp, (1650, 20)) 
                frame_cp.paste(task_yolo_cp, (10, 20))
                frame = np.asarray(frame_cp)
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                
                new_frame_time = time.time()
                fps = 1/(new_frame_time-prev_frame_time)
                prev_frame_time = new_frame_time
                fps = str(int(fps))
                
                cv2.imshow("YOLOv13-N & ViT-B-16", frame)                                                                                                                                                                     
                cv2.waitKey(1)
                
                print("\n")
                print("per image at shape: "  +  frame_shape + "    "  + "inference: "  + inference_time + ("ms") + "    " + "fps: " + fps + "    " + "device: " + device)
                print("\n")
                
            except:
                print("Failed to grab frame")
        else:
            break




def ViT_Classification(vit_model, device, video_path_vit, up_logo_cp, task_vit_cp, up_points, weights, font, fontScale_vit, thickness_vit, org_vit_0, org_vit_1,color_vit):

    cap = cv2.VideoCapture(video_path_vit)
    prev_frame_time = 0
    new_frame_time = 0
    
    while True:
        if not stop_flag:
            try:
                ret, frame = cap.read()
                frame_shape =  str(frame.shape)
                
                if not ret:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                                       
                frame_ori = frame.copy()
                frame = cv2.resize(frame, (224, 224), interpolation= cv2.INTER_LINEAR)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = torch.from_numpy(np.expand_dims(np.transpose(frame.astype(np.float32), (2, 0, 1)), axis = 0))
                frame = frame / 255.0                                
                                        
                start = time.time()
                
                output = vit_model(frame)                         
                
                end = time.time()
                inference_time =  str(int((end - start)  * 1000))
                                        
                probs = torch.nn.functional.softmax(output[0], dim=0)
                top_prob, top_class_idx = torch.max(probs, dim=0)
                top_prob = f"{(top_prob.item() * 100):.2f}"
                label = weights.meta["categories"][top_class_idx]
                frame = cv2.resize(frame_ori, up_points, interpolation= cv2.INTER_LINEAR)
                frame = cv2.putText(frame, "Category: " +  label,  org_vit_0, font, fontScale_vit, color_vit, thickness_vit, cv2.LINE_AA)
                frame = cv2.putText(frame, "Probability: " +  top_prob + "%",  org_vit_1, font, fontScale_vit, color_vit, thickness_vit, cv2.LINE_AA)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = Image.fromarray(frame)
                frame_cp = frame.copy()                         
                frame_cp.paste(up_logo_cp, (1650, 20)) 
                frame_cp.paste(task_vit_cp, (10, 20))  
                frame = np.asarray(frame_cp)
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                display_frame = frame.copy()
                                         
                new_frame_time = time.time()
                fps = 1/(new_frame_time-prev_frame_time)
                prev_frame_time = new_frame_time
                fps = str(int(fps))
                
                cv2.imshow("YOLOv13-N & ViT-B-16", display_frame)                                                                                                                                                             cv2.waitKey(1)                                                                                                                                                                                
                print("\n")
                print("per image at shape: "  +  frame_shape + "    "  + "inference: "  + inference_time + ("ms") + "    " + "fps: " + fps + "    " + "device: " + device)
                print("\n")
                
            except:
                print("Failed to grab frame")
        else:
            break



if __name__ == "__main__":

    # check neccessary files                                                                                                                                                                                  
    weights_path = 'yolov13n.pt' 

    video_path_yolo = 'source/traffic.mp4'                                                                                                                                                                    
    video_path_vit = "source/jellyfish.mkv"
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"'{weights_path}' YOLOs' weights file not found. Please download it and place it in the correct path.")
    if not os.path.exists(video_path_yolo):
        raise FileNotFoundError(f"'{video_path_yolo}' video file not found. Please provide a video to test.")
    if not os.path.exists(video_path_vit):
        raise FileNotFoundError(f"'{video_path_vit}' video file not found. Please provide a video to test.")

    # optional device                                                                                                                                                                                         
    device = "cpu"


    # loading YOLOv13-N
    yolov13_model = YOLO('yolov13n.pt').to(device)

    #  loading ViT-B-16
    vit_model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
    vit_model.eval()
    weights=models.ViT_B_16_Weights.IMAGENET1K_V1

    # logo
    logo = cv2.imread("source/logo.png")
    up_width = int(logo.shape[1] * 1.5)
    up_height = int(logo.shape[0] * 1.5)
    up_points = (up_width, up_height)
    up_logo = cv2.resize(logo, up_points, interpolation= cv2.INTER_LINEAR)
    up_logo = cv2.cvtColor(up_logo, cv2.COLOR_BGR2RGB)
    up_logo = Image.fromarray(up_logo)
    up_logo_cp = up_logo.copy()

    # title
    font = cv2.FONT_HERSHEY_SIMPLEX
    fontScale = 0.8                                                                                                                                                                                           
    thickness = 3                                                                                                                                                                                             
    org = (15, 40)                                                                                                                                                                                            
    color = (0, 0, 0)                                                                                                                                                                                         
    task_background_yolo = np.full((60, 500, 3), 255, dtype=np.uint8)
    task_background_vit = np.full((60, 530, 3), 255, dtype=np.uint8)

    # task 0: YOLOv13-N  detection
    text_yolo = "YOLOv13-N WITH OBJECT DETECTION"
    task_yolo = cv2.putText(task_background_yolo, text_yolo,  org,  font, fontScale, color, thickness, cv2.LINE_AA)
    task_yolo= cv2.cvtColor(task_yolo, cv2.COLOR_BGR2RGB)
    task_yolo = Image.fromarray(task_yolo)
    task_yolo_cp = task_yolo.copy()
                           
    # task 1: ViT-B-16 classification
    text_vit =  "ViT-B-16 WITH OBJECT CLASSIFICATION"
    task_vit = cv2.putText(task_background_vit, text_vit,  org, font, fontScale, color, thickness, cv2.LINE_AA)
    task_vit = cv2.cvtColor(task_vit, cv2.COLOR_BGR2RGB)
    task_vit = Image.fromarray(task_vit)
    task_vit_cp = task_vit.copy()

    #  the display features for ViT-B-16
    fontScale_vit  = 0.8                                                                                                                                                                                      
    thickness_vit = 1                                                                                                                                                                                         
    org_vit_0 = (15, 120)
    org_vit_1 = (15, 150)
    color_vit = (0, 255, 0)

    #  the features of YOLOv13-N detection
    imgsz = 640
    conf_thres = 0.25
    iou_thres = 0.45

    #  the parameters of common display
    up_width = 1920
    up_height = 1080
    up_points = (up_width, up_height)


    # press "s" keybord to stop the working process
    listener = keyboard.Listener(on_press=on_press)
    listener.start()

    # demo                                                                                                                                                                                                    
    while True:                                                                                                                                                                                               
        stop_flag = False
        print("0: YOLOv13-N - Detection")
        print("1: ViT-B-16 - Classification")
        mode_id = input()

        while True:
            if mode_id == "0" or mode_id == "1":
                break
            else:
                print("0: YOLOv13-N - Detection")
                print("1: ViT-B-16 - Classification")
                mode_id = input()

        while True:                                                                                                                                                                                           
            if mode_id == "0" or mode_id == "1":
                if mode_id == "0":
                    YOLOv13_Detection(yolov13_model, device, video_path_yolo, imgsz, conf_thres, iou_thres, up_logo_cp, task_yolo_cp, up_points)
                    break
                else:                                                                                                                                                                                         
                    ViT_Classification(vit_model, device, video_path_vit, up_logo_cp, task_vit_cp, up_points, weights, font, fontScale_vit, thickness_vit, org_vit_0, org_vit_1,color_vit)
                    break
            else:
                break                                                                                                                                                                                         

                                                                                                                                                                        