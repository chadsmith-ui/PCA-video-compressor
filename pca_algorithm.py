import numpy as np
import cv2
# DataIn: 320x240 matrix containing brightness values | X
# DataIn: Percent of basis vectors you wish to keep | p

X = np.random.rand(240, 320) * 255

def compress(X, p):

# Step 1: Mean-Center each row | A = X - u

    u = np.mean(X, axis=0)
    A = X - u


    # Step 2: Construct M = AA^T

    At = np.transpose(A)
    M = np.dot(A, At)


    # Step 3: Eigen Decompose M

    eigenvalues, eigenvectors = np.linalg.eigh(M)

    eigenvalues = eigenvalues[::-1]
    eigenvectors = eigenvectors[:,::-1]


    # Step 4: Build SVD

    s = np.sqrt(np.clip(eigenvalues, 0, None))
    r = np.sum(s > 1e-8 * s[0])
    U = eigenvectors[:, :r]
    s = s[:r]
    S = np.diag(s)
    V = At @ U @ np.linalg.inv(S)
    Vt = V.T


    # REDUCE REDUCE REDUCE

    k = max(1, int(round(p * r)))

    Xhat = U[:,:k] @ S[:k, :k] @ Vt[:k, :] + u


    # Calculate % Retained

    R = np.sum(s[:k]**2) / np.sum(s**2)

    h, w = X.shape
    data = (h*k + k + k*w + w) / (h * w)

    return(Xhat, R, data)


# setup camera with OpenCV

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

# slider initialization
cv2.namedWindow("Camera")
cv2.createTrackbar("% kept", "Camera", 100, 100, lambda x: None)

while True:
    ok, frame = cap.read()
    if not ok:
        print("Couldn't read from camera")
        break

# normal window
    frame = cv2.resize(frame, (320, 240))          # (width, height)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) # shape = (240, 320)

# read slider and compress
    p = cv2.getTrackbarPos("% kept", "Camera") / 100
    Xhat, energy, data = compress(gray.astype(np.float32), p)
    out = np.clip(Xhat, 0, 255).astype(np.uint8)

# compressed image
    cv2.putText(out, f"energy {energy:.4%}  data {data:.1%}", (5, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, 255, 1)

# original on top, compressed below
    cv2.imshow("Camera", np.vstack([gray, out]))

    if cv2.waitKey(1) & 0xFF == ord('q'):    # press q to quit
        break

cap.release()
cv2.destroyAllWindows()