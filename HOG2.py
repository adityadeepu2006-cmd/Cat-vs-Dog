import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import os

folder_path="Data"
images=os.listdir(folder_path)
L=[]
for i in images:
    img_path = os.path.join(folder_path, i)
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cell_size = (8, 8)
    block_size = (2, 2)
    win_size = (3, 3)
    nbins = 9  
    img_size = img.shape[:2]  
    hog = cv2.HOGDescriptor(
        _winSize=(win_size[1] * cell_size[1],
              win_size[0] * cell_size[0]),
        _blockSize=(block_size[1] * cell_size[1],
                block_size[0] * cell_size[0]),
        _blockStride=(cell_size[1], cell_size[0]),
        _cellSize=(cell_size[1], cell_size[0]),
        _nbins=nbins
    )
    n_cells = (img_size[0] // cell_size[0], img_size[1] // cell_size[1])
    hog_feats = hog.compute(img)
    L.append(hog_feats.shape)
X = np.array(L,np.float32)
label=[]
for i in range(200):
  if i<=99:
    label.append(0)
  else:
    label.append(1)
y=np.array(label,np.int32)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
X_train=np.array(X_train,dtype=np.float32)
y_train=np.array(y_train,dtype=np.int32)

svm = cv2.ml.SVM_create()
svm.setType(cv2.ml.SVM_C_SVC)
svm.setKernel(cv2.ml.SVM_LINEAR)
svm.setC(1.0)
svm.train(X_train, cv2.ml.ROW_SAMPLE, y_train)

_, y_pred = svm.predict(X_test)
accuracy = np.mean(y_pred.flatten() == y_test) * 100
print(f"Accuracy: {accuracy:.2f}%")