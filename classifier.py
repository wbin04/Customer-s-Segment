import sys
import numpy as np
from pathlib import Path
import cv2
from typing import Tuple

class OpenVinoRetailClassifier:
    """Gender/Age classifier using OpenVINO IR for age-gender-retail-0013"""
    def __init__(self, model_path: str, device: str = "CPU"):
        try:
            from openvino.runtime import Core
            OV_AVAILABLE = True
        except Exception:
            OV_AVAILABLE = False
            print("ERROR: openvino.runtime not available. Install with: pip install openvino")
            sys.exit(1)
        if not OV_AVAILABLE:
            raise RuntimeError("openvino.runtime not available")

        self.model_path = Path(model_path)

        if not self.model_path.exists():
            print(f"OpenVINO IR model not found at {self.model_path}")
            raise FileNotFoundError(self.model_path)

        print(f"Loading OpenVINO gender/age model: {self.model_path}")
        self.ie = Core()
        self.model = self.ie.read_model(str(self.model_path))
        self.compiled = self.ie.compile_model(self.model, device)

        # Determine outputs by shape
        outs = list(self.compiled.outputs)
        self.out_age = None
        self.out_prob = None
        for o in outs:
            try:
                dims = [d for d in o.shape if isinstance(d, int) and d is not None]
                prod = int(np.prod(dims)) if dims else 0
            except Exception:
                prod = 0

            if prod == 1 and self.out_age is None:
                self.out_age = o
            elif prod == 2 and self.out_prob is None:
                self.out_prob = o

        # Input shape
        inp = self.compiled.inputs[0]
        in_shape = inp.shape
        if len(in_shape) >= 4:
            self.input_h = int(in_shape[-2]) if in_shape[-2] is not None else 62
            self.input_w = int(in_shape[-1]) if in_shape[-1] is not None else 62
        else:
            self.input_h = 62
            self.input_w = 62

        print(f"  Gender/Age input size: {self.input_h}x{self.input_w}")

    def _preprocess(self, face_bgr: np.ndarray) -> np.ndarray:
        x = cv2.resize(face_bgr, (self.input_w, self.input_h))
        x = x.transpose(2, 0, 1)[None].astype(np.float32)
        return x

    def predict(self, roi: np.ndarray) -> Tuple[str, float, str, float]:
        """Return (gender, gender_conf, age_range, age_conf)"""
        if roi.size == 0:
            return "unknown", 0.0, "unknown", 0.0

        try:
            x = self._preprocess(roi)
            res = self.compiled([x])

            age_hat = None
            prob = None
            if self.out_age is not None and self.out_age in res:
                age_hat = np.array(res[self.out_age]).reshape(-1)[0]
            else:
                for k, v in res.items():
                    arr = np.array(v).flatten()
                    if arr.size == 1:
                        age_hat = float(arr[0]); break

            if self.out_prob is not None and self.out_prob in res:
                prob = np.array(res[self.out_prob]).reshape(-1)
            else:
                for k, v in res.items():
                    arr = np.array(v).flatten()
                    if arr.size == 2:
                        prob = arr; break

            gender = "unknown"
            gender_conf = 0.0
            age_range = "unknown"
            age_conf = 0.0

            if prob is not None:
                female, male = float(prob[0]), float(prob[1])
                gender = "male" if male >= female else "female"
                gender_conf = max(male, female)

            if age_hat is not None:
                age_years = float(age_hat) * 100.0
                age_years = max(0, min(100, age_years))
                age_range = self._map_age_to_range(age_years)
                age_conf = 0.85

            return gender, gender_conf, age_range, age_conf

        except Exception as e:
            if not hasattr(self, '_error_printed'):
                print(f"\n[ERROR] Classification failed: {e}")
                self._error_printed = True
            return "unknown", 0.0, "unknown", 0.0

    def _map_age_to_range(self, age: float) -> str:
        age = int(round(age))
        if age <= 12:
            return "0-12"
        elif age <= 17:
            return "13-17"
        elif age <= 24:
            return "18-24"
        elif age <= 34:
            return "25-34"
        elif age <= 44:
            return "35-44"
        elif age <= 54:
            return "45-54"
        elif age <= 64:
            return "55-64"
        else:
            return "65+"