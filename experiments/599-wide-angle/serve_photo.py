"""Run the app on 127.0.0.1:PORT with a synthetic camera whose live frames are a t2-extreme photo
(for looking at #599 part 2 in a browser). Usage: serve_photo.py PORT PHOTO"""
import sys
import cv2
import numpy as np
import uvicorn

from npec_rig.camera import LORES_SIZE, MAIN_SIZE, CameraManager, SyntheticBackend

photo = cv2.cvtColor(cv2.imread(sys.argv[2]), cv2.COLOR_BGR2RGB)


def _frame(w, h):
    rgb = cv2.resize(photo, (w, h), interpolation=cv2.INTER_AREA)
    return np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])  # R, G, B first, as live frames are


class PhotoBackend(SyntheticBackend):
    def capture_array(self):
        return _frame(*MAIN_SIZE)

    def capture_preview_array(self):
        return _frame(*LORES_SIZE)


CameraManager.set_instance(CameraManager(PhotoBackend()))
from npec_rig.app import app  # noqa: E402

uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]))
