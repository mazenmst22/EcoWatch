import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # silence harmless GeoTIFF tag warnings from OpenCV

from pathlib import Path
from dotenv import load_dotenv

try:  # also applies if cv2 was imported before this module
    import cv2

    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)).strip())
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)).strip())
    except ValueError:
        return default


OUTPUT_DIR = Path(os.getenv("ECOWATCH_OUTPUT_DIR", str(BASE_DIR / "outputs")))
SAMPLE_DATA_DIR = Path(os.getenv("ECOWATCH_DATA_DIR", str(BASE_DIR / "sample_data")))
SATELLITE_CACHE_DIR = SAMPLE_DATA_DIR / "satellite_cache"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Change detection sensitivity
# Minimum per-pixel grey-level difference (0-255) that can count as change. Otsu's threshold
# is never allowed to go below this, so two identical scenes do not produce false positives.
CHANGE_DIFF_THRESHOLD = _env_int("CHANGE_DIFF_THRESHOLD", 32)
# Minimum region size in pixels (noise floor) and in square meters (real-world floor).
MIN_REGION_AREA_PX = _env_int("MIN_REGION_AREA_PX", 16)
MIN_REGION_AREA_M2 = _env_float("MIN_REGION_AREA_M2", 25.0)
DEFAULT_GSD_METERS = _env_float("DEFAULT_GSD_METERS", 0.25)

# Vision-language reasoning (Qwen-VL)
QWEN_VL_PROVIDER = os.getenv("QWEN_VL_PROVIDER", "auto").strip().lower()
QWEN_VL_API_URL = os.getenv("QWEN_VL_API_URL", "").strip()
QWEN_VL_API_KEY = os.getenv("QWEN_VL_API_KEY", "").strip()
QWEN_VL_MODEL = os.getenv("QWEN_VL_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct").strip()
QWEN_VL_TIMEOUT = _env_int("QWEN_VL_TIMEOUT", 120)
# Whether the reasoning model accepts images: auto | true | false.
# auto = false for known text-only models (e.g. gpt-oss), true otherwise.
_vision_env = os.getenv("LLM_VISION", "auto").strip().lower()
if _vision_env in {"true", "1", "yes"}:
    LLM_VISION = True
elif _vision_env in {"false", "0", "no"}:
    LLM_VISION = False
else:
    LLM_VISION = not any(t in QWEN_VL_MODEL.lower() for t in ("gpt-oss", "llama-3.1", "llama-3.3", "deepseek-r1"))

YOLO_WEIGHTS_PATH = os.getenv("YOLO_WEIGHTS_PATH", "").strip()
SAM2_CHECKPOINT_PATH = os.getenv("SAM2_CHECKPOINT_PATH", "").strip()
SAM2_MODEL_CFG = os.getenv("SAM2_MODEL_CFG", "sam2_hiera_s.yaml").strip()

# Satellite imagery (STAC)
SATELLITE_API_URL = os.getenv("SATELLITE_API_URL", "https://earth-search.aws.element84.com/v1").strip()
SATELLITE_API_KEY = os.getenv("SATELLITE_API_KEY", "").strip()
SATELLITE_MAX_CLOUD = _env_float("SATELLITE_MAX_CLOUD", 20.0)
