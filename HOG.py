import cv2 
import os
import numpy as np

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

class SVM:
  def __init__(self,learning_rate=0.9,lambda_param=0.1,n_iters=10000):
    self.lr = learning_rate
    self.lambda_param = lambda_param
    self.n_iters = n_iters
    self.w = None
    self.b = None
  def fit(self,X,y):
    n_samples,n_features = X.shape
    y_ = np.where(y<=0,-1,1)
    self.w=np.zeros(n_features)
    self.b=0
    for _ in range(self.n_iters):
      for idx,x_i in enumerate(X):
        condition = y_[idx]*(np.dot(x_i,self.w)-self.b)>=1
        if condition:
          self.w -= self.lr*(2*self.lambda_param*self.w)
        else:
          self.w -= self.lr*(2*self.lambda_param*self.w-np.dot(x_i,y_[idx]))
          self.b -= self.lr*y_[idx]
  def predict(self,X):
    approx=np.dot(X,self.w)-self.b
    return np.sign(approx)
  
X=np.array(L)
label=[]
for i in range(200):
  if i<=99:
    label.append(0)
  else:
    label.append(1)
y=np.array(label)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
svm = SVM(learning_rate=0.001, lambda_param=0.01, n_iters=1000)
svm.fit(X, y)

predictions = svm.predict(X)
accuracy = np.mean(predictions == y)
print(f"Training Accuracy: {accuracy * 100:.2f}%")

svm.fit(X_train, y_train)

test_predictions = svm.predict(X_test)
test_accuracy = np.mean(test_predictions == y_test)
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

