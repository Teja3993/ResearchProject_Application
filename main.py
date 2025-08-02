import cv2
# import Netlisting
# from Electronics_part import Netlisting as nt
import os
import numpy as np
import torch
from PIL import Image as Img
from PIL import ImageDraw as Id
# import arrow
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\\Program Files\\Tesseract-OCR\\tesseract.exe'
# import Path_Detector
import pandas as pd
from kivy.app import App
from kivy.uix.widget import Widget
from kivy.lang import Builder
from kivy.uix.screenmanager import ScreenManager,FadeTransition,Screen


Builder.load_file('main.kv')

##########################################
# import Node_Cluster
# import Node_Detection
# import OCR_Detection
# import Object_Detection
import torch
from PIL import Image as Img
from PIL import ImageDraw as Id
# import arrow
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\\Program Files\\Tesseract-OCR\\tesseract.exe'
# import Path_Detector
import pandas as pd
import glob
from collections import defaultdict


#ARROW
###################################################

# Load the input image
def getalltexts(img_path):
    img = cv2.imread(img_path)

    # Convert the image to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Apply edge detection
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    # Detect lines using the Hough transform
    lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=110)

    # Create a mask to fill in the areas covered by the arrows
    mask = np.zeros_like(gray)

    # Loop over the lines detected by the Hough transform
    for line in lines[:]:
        # print(line)
        rho, theta = line[0]
        a = np.cos(theta)
        b = np.sin(theta)
        x0 = a * rho
        y0 = b * rho
        x1 = int(x0 + 1000 * (-b))
        y1 = int(y0 + 1000 * (a))
        x2 = int(x0 - 1000 * (-b))
        y2 = int(y0 - 1000 * (a))
        cv2.line(mask, (x1, y1), (x2, y2), 255, 10)

    # Inpaint the masked area to fill in the area covered by the arrows
    dst = cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)

    result=img^dst
    result= ~result
    # Display the output image
    cv2.imwrite('step3.jpg', result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return 'step3.jpg'


####################################################

#OBJECT DETECTION
###################################################

def get_labels(img_path):
    # Model
    # model = torch.hub.load('ultralytics/yolov5', 'yolov5s')  # or yolov5m, yolov5l, yolov5x, etc.
    model = torch.hub.load('ultralytics/yolov5', 'custom', 'best.pt')  # custom trained model

    # Images
    im = img_path

    # Inference
    results = model(im)


    dataf=results.xyxy  # im predictions (tensor)
    print(dataf)
    img=Img.open(im)
    for j in range(0,len(dataf[0])):
                # print(dataf[0])
                x2=int(dataf[0][j][2])
                x1=int(dataf[0][j][0])
                y1=int(dataf[0][j][1])
                y2=int(dataf[0][j][3])
                shape=[(x1,y1),(x2,y2)]
                img1 = Id.Draw(img)
                img1.rectangle(shape, fill ="#ffffff")

    #D:\PROJECTS\RP_Circuit_Recognition\OMCR\yolov5\runs\train\results_1\weights\best.pt

    model = torch.hub.load('ultralytics/yolov5', 'custom', 'best.pt')  # custom trained model

    results = model(im)


    dataf=results.xyxy  # im predictions (tensor)
    print(dataf)
    for j in range(0,len(dataf[0])):
                # print(dataf[0])
                x2=int(dataf[0][j][2])
                x1=int(dataf[0][j][0])
                y1=int(dataf[0][j][1])
                y2=int(dataf[0][j][3])
                shape=[(x1,y1),(x2,y2)]
                img1 = Id.Draw(img)
                img1.rectangle(shape, fill ="#ffffff")


    img.save("step1"+".jpg")

    return 'step1.jpg', dataf

#################################################

#OCR DETECTION
#################################################


names = ['V', 'arr', 'C', 'I', 'L', 'l-', 'R', 'V']


def getocrvalues(img_path, dataf):
    # Load the image and convert to grayscale
    img = cv2.imread(img_path, 0)
    from PIL import Image, ImageFilter
    print(img.shape)
    # Open the image
    image = Image.open(img_path)
    upscaled_image = image
    new_img = cv2.imread(img_path)

    # Apply the Sharpen filter
    s_img = upscaled_image.filter(ImageFilter.SHARPEN)
    img = np.array(s_img)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # gray=img
    # Apply thresholding to make the text stand out more
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]

    # Apply dilation to fill in gaps between characters
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilate = cv2.dilate(thresh, kernel, iterations=1)

    # Find contours in the image
    contours, hierarchy = cv2.findContours(dilate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    lis = []
    # Loop over the contours
    for contour in contours:
        # Get the bounding box of the contour
        x, y, w, h = cv2.boundingRect(contour)

        if h > 0 and h < 50 and w > 0 and w < 50:
            # Draw the bounding box on the original image
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.rectangle(new_img, (x, y), (x + w, y + h), (255, 255, 255), -1)

            # Crop the region of interest (ROI) from the image
            roi = gray[y - 3:y + h + 3, x - 3:x + w + 3]

            # Apply OCR to the ROI
            text = pytesseract.image_to_string(roi, config='--psm 10  --oem 3')

            k = text.strip()
            if k == 'H':
                k = 'L'
            if k == 'F':
                k = 'C'
            if k == 'Q':
                k = 'R'
            if k == 'A':
                k = 'I'
            # print(str(k))
            # Print the recognized text and its location
            lis.append([k, [x + (w // 2), y + (h // 2)]])
            # print(f'Text: {text.strip()}, Location: ({x}, {y}), Size: {w}x{h}')
            cv2.putText(img, str(k), (x + 10, y - 10), cv2.FONT_HERSHEY_PLAIN, 2, 0, 1, cv2.LINE_AA)

    print(lis)
    '''
    using new list to link numbers to corresponding units
    For ex- Linking 23 to L to get inductance of 23H
    '''
    new_lis = []
    for i in range(0, len(lis)):
        dis = 1e8
        x1 = lis[i][1][0]
        y1 = lis[i][1][1]
        loc = -1
        if lis[i][0].isnumeric():
            for j in range(0, len(lis)):
                x2 = lis[j][1][0]
                y2 = lis[j][1][1]
                if (x1 - x2) ** 2 + (y1 - y2) ** 2 < dis and i != j:
                    loc = j
                    dis = (x1 - x2) ** 2 + (y1 - y2) ** 2

            if loc != -1 and lis[loc][0].isalpha():
                new_lis.append(lis[i])
                new_lis.append(lis[loc])

    print(new_lis)

    lis = new_lis

    # Display the output image
    # cv2.imshow('Output', img)
    cv2.imwrite("step2.jpg", img)

    # =========================================================================================================================== #
    ocr_lis = []
    # print(lis)
    for i in range(0, len(lis) - 1):
        if (lis[i][0]).isnumeric() and (lis[i + 1][0]).isalpha():
            x1 = int(lis[i][1][0])
            y1 = int(lis[i][1][1])
            # print(img.shape)
            width, height = img.shape[1], img.shape[0]
            dis = 1e8
            value = ""
            loc = [-1, -1]
            for j in range(0, len(dataf[0])):

                name = dataf[0][j][5]
                X2 = int(dataf[0][j][2])
                X1 = int(dataf[0][j][0])
                Y1 = int(dataf[0][j][1])
                Y2 = int(dataf[0][j][3])
                xmid = (X1 + X2) // 2
                ymid = (Y1 + Y2) // 2

                if (x1 - xmid) ** 2 + (y1 - ymid) ** 2 < dis and names[int(name)] == lis[i + 1][0]:
                    # print(names[int(name)],lis[i+1][0])
                    dis = (x1 - xmid) ** 2 + (y1 - ymid) ** 2
                    loc = [xmid, ymid]

            if loc[0] != -1:
                ocr_lis.append([loc, lis[i][0], lis[i + 1][0]])

    # cv2.waitKey(0)
    cv2.destroyAllWindows()
    return ocr_lis
##################################################

#NODE DETECTION
################################################


# detect elements between two nodes
def detect_node_elements(img_path, dataf):
    # labels for different elements that are to identified
    names = ['ACV', 'ARR', 'C', 'I', 'L', ' ', 'R', 'V']

    def check_component(imgs, dataf, arr):
        thresh = 10
        results = []
        width, height = img.shape[1], img.shape[0]
        # print(width,height)
        for j in range(0, len(dataf[0])):

            name = dataf[0][j][5]
            x2 = int(dataf[0][j][2])
            x1 = int(dataf[0][j][0])
            y1 = int(dataf[0][j][1])
            y2 = int(dataf[0][j][3])
            xmid = (x1 + x2) // 2
            ymid = (y1 + y2) // 2
            ar = []
            for k in range(0, len(arr)):
                x = arr[k][0]
                y = arr[k][1]

                minx = max(0, x1 - thresh)
                miny = max(0, y1 - thresh)
                maxx = min(width, x2 + thresh)
                maxy = min(height, y2 + thresh)
                if x > minx and x < maxx and y > miny and y < maxy:
                    ar.append(k)

            if len(ar) > 1:
                results.append([names[int(name)], int(ar[0]), int(ar[1]), [int(xmid), int(ymid)]])

        return results

    image_file = img_path
    img = cv2.imread(image_file)

    # convert image to grayscale
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, gray_img = cv2.threshold(gray_img, 155, 255, 0)
    corners = cv2.goodFeaturesToTrack(gray_img, 100, 0.01, 10)

    corners = np.intp(corners)

    arr = []
    # draw red color circles on all corners
    for i in corners:
        x, y = i.ravel()
        arr.append([int(x), int(y)])

    arr.sort()

    results = check_component(img_path, dataf, arr)

    for i in range(0, len(arr)):
        # for j in range(0,len(results)):
        #     if results[j][1]==i or results[j][2]==i:
        x = arr[i][0]
        y = arr[i][1]
        cv2.circle(img, (x, y), 2, (0, 0, 255), -1)
        text = str(i)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_PLAIN, 1, (255, 0, 0), 1)

    # De-allocate any associated memory usage

    cv2.imwrite('step4.jpg', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return results


#################################################

#NODE CLUSTER
#####################################################

# PATH DETECTOR
################################################################
# Python3 program to find if there is path
# from top left to right bottom


# to find the path from
# top left to bottom right


# Python3 program to find if there is path
# from top left to right bottom


# to find the path from
# top left to bottom right


def isPath(arr, c1_y, c1_x, c2_y, c2_x):
    # directions
    row = arr.shape[0]
    col = arr.shape[1]

    Dir = [[0, 1], [0, -1], [1, 0], [-1, 0]]

    # queue
    q = []

    # insert the top right corner.
    # print((c1_x, c1_y), end = " ")
    # print((c2_x, c2_y))
    q.append((c1_x, c1_y))

    # until queue is empty
    while (len(q) != 0):
        p = q[0]
        q.pop(0)

        # mark as visited
        arr[p[1]][p[0]] = 255

        # destination is reached.
        if (p == (c2_x, c2_y)):
            return True

        # check all four directions
        for i in range(4):

            # using the direction array
            a = p[0] + Dir[i][0]
            b = p[1] + Dir[i][1]

            # not blocked and valid
            if (a >= 0 and b >= 0 and a < row and b < col and arr[b][a] == 0 and (a, b) not in q):
                arr[b][a] = 255
                q.append((a, b))

    return False


def isPath1(arr, c1_x, c1_y, c2_x, c2_y):
    # directions
    row = arr.shape[0]
    col = arr.shape[1]

    Dir = [[0, 1], [0, -1], [1, 0], [-1, 0]]

    # queue
    q = []

    q.append((c1_x, c1_y))

    # until queue is empty
    while (len(q) != 0):
        p = q[0]
        q.pop(0)

        # mark as visited
        arr[p[0]][p[1]] = 255

        # destination is reached.
        if (p == (c2_x, c2_y)):
            return True

        # check all four directions
        for i in range(4):

            # using the direction array
            a = p[0] + Dir[i][0]
            b = p[1] + Dir[i][1]

            # not blocked and valid
            if (a >= 0 and b >= 0 and a < row and b < col and arr[a][b] == 0 and (a, b) not in q):
                q.append((a, b))

    return False


###############################################################


def same_node_matrix(img_path, label):
    # load the image from the following code
    image_file = img_path
    img = cv2.imread(image_file)
    # convert image to grayscale and then to binary using thresholding
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, gray_img = cv2.threshold(gray_img, 155, 255, 0)

    # Detecting maxm 100 corners from shi Tomasi method
    corners = cv2.goodFeaturesToTrack(gray_img, 100, 0.01, 10)
    # convert corners values to integer
    corners = np.intp(corners)
    # print(corners)

    arr = []
    # draw red color circles on all corners
    for i in corners:
        x, y = i.ravel()
        arr.append((x, y))

    arr.sort()
    # print(arr)
    count = 0
    img1 = img.copy()
    for i in arr:
        x, y = i[0], i[1]
        text = " " + str(count)
        count += 1
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_PLAIN, 0.5, 0, 1, cv2.LINE_AA)

    # To print the coordinates on the image. Use the code below
    for i in arr:
        x, y = i[0], i[1]

        text = str(x) + "," + str(y)
        count += 1
        cv2.putText(img1, text, (x, y), cv2.FONT_HERSHEY_PLAIN, 0.5, 0, 1, cv2.LINE_AA)

    # Making the block of pixels around the corner to be the part of the wire
    for x, y in arr:
        for i in range(max(0, x - 3), min(gray_img.shape[1], x + 3)):
            for j in range(max(0, y - 3), min(gray_img.shape[0], y + 3)):
                gray_img[j][i] = 0

    adj_mat = [[0 for i in range(len(arr))] for j in range(len(arr))]

    for i in range(len(arr)):
        for j in range(len(arr)):
            if i != j:

                if isPath1(gray_img.copy(), arr[i][1], arr[i][0], arr[j][1], arr[j][0]):
                    # print("Node",i," and Node",j,end=" ")
                    adj_mat[j][i], adj_mat[i][j] = 1, 1
                    # print("Connected")
                else:
                    pass

                    # print("Not Connected")
    ind = [i for i in range(len(adj_mat))]

    adj_mat_df = pd.DataFrame(adj_mat,
                              index=ind,
                              columns=ind)

    # cv2.imshow('dst',gray_img)

    if cv2.waitKey(0) & 0xff == 27:
        cv2.destroyAllWindows()

    dict = {}
    for i in range(0, len(adj_mat)):
        if i not in dict:
            dict[i] = i
        lnum = []
        lnum.append(i)
        for j in range(0, len(adj_mat[i])):
            if adj_mat[i][j] == 1 and i < j:
                lnum.append(j)
                dict[j] = i
                adj_mat[i][i] = 0
                adj_mat[i][j] = 0
                adj_mat[j][i] = 0
                adj_mat[j][j] = 0

        for l in range(0, len(lnum)):
            for m in range(l + 1, len(lnum)):
                a = lnum[l]
                b = lnum[m]
                adj_mat[a][b] = 0
                adj_mat[b][a] = 0

    return dict


######################################################
import cv2
#not 7
num=2

def callMe():
    # 17 19 20
    img_path = 'imgsmall.jpg'

    img = cv2.imread(img_path, 0)
    cv2.imwrite("step0.jpg", img)

    img_path, label = get_labels(img_path)

    print('STEP 1')
    print("First Getting All OCR Values")
    ocr_list = getocrvalues(img_path, label)
    print(ocr_list)
    print("================================================================================================")

    print('STEP 2')
    print('Removing everrything from ig except lines')
    img_path = getalltexts(img_path)
    print("================================================================================================")

    print('STEP 3')
    print('Finding elements between various node')
    results = detect_node_elements(img_path, label)
    print(results)
    print("================================================================================================")

    print('STEP 4')
    print('forming clusters of node which are at same potential')
    dic = same_node_matrix(img_path, label)
    print(dic)
    print("================================================================================================")

    print('STEP 5')
    print('Printing Netlist')
    dict = {'ACV': 0, 'arr': 0, 'C': 0, 'I': 0, 'L': 0, 'l-': 0, 'R': 0, 'V': 0}
    for i in range(0, len(results)):
        value = ""
        # getting ocr value
        for j in range(0, len(ocr_list)):
            if results[i][3] == ocr_list[j][0]:
                value = ocr_list[j][1] + ocr_list[j][2]
        dict[results[i][0]] += 1
        n1 = dic[results[i][1]]
        n2 = dic[results[i][2]]
        print(results[i][0] + "_" + str(dict[results[i][0]]), n1, n2, value)


############################################

class MyLayout(ScreenManager):

    def selected(self, filename):
        try:
            self.ids.my_image.source = filename[0]
            img = cv2.imread(filename[0])
            flag = False
            ix = -1
            iy = -1
            def crop(event,x,y,flags,params):
                global flag,ix,iy
                if event == 1:
                    flag = True
                    ix = x
                    iy = y
                elif event == 4:
                    fx = x
                    fy = y
                    flag = False
                    cv2.rectangle(img, pt1=(ix, iy), pt2=(x, y), thickness=1, color=(1, 0, 0,1))
                    cropped = img[iy:fy, ix:fx]
                    cv2.imwrite('imgsmall.jpg',cropped)

            cv2.namedWindow(winname="window")
            cv2.setMouseCallback("window",crop)
            while True:
                cv2.imshow("window", img)
                if cv2.waitKey(1) & 0xFF == ord('x'):
                    break
            cv2.destroyAllWindows()

        except:
            pass

    def predict(self):
        callMe()

    def predict_electronics(self):
        pass# nt.callMe_electronics()

    def set_images(self, filename):
        self.ids.step.source = filename[0]


class ChooseImageApp(App):
    def build(self):
        return MyLayout(transition=FadeTransition())


if __name__ == '__main__':
    ChooseImageApp().run()
