import sys, glob, os, cv2, numpy as np
def sheet(files, out, cols=3, scale=0.5):
    ims = [cv2.resize(cv2.imread(f), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for f in files]
    h, w = ims[0].shape[:2]
    ims = [cv2.resize(i, (w, h)) for i in ims]
    rows = (len(ims) + cols - 1) // cols
    canvas = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i, im in enumerate(ims):
        canvas[(i // cols) * h:(i // cols + 1) * h, (i % cols) * w:(i % cols + 1) * w] = im[:h, :w]
    cv2.imwrite(out, canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
if __name__ == "__main__":
    pat, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    files = sorted(glob.glob(pat))
    for i in range(0, len(files), n):
        sheet(files[i:i + n], out.replace(".jpg", f"_{i // n + 1}.jpg"))
        print(out.replace(".jpg", f"_{i // n + 1}.jpg"), [os.path.basename(f) for f in files[i:i + n]])
