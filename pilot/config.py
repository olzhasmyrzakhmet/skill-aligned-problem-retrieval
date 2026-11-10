"""Constants for the pilot (plan section 6)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ITEMS_EM = ROOT / "data" / "processed" / "items_em.parquet"
PROBLEMS_MATH = ROOT / "data" / "processed" / "problems_math.parquet"
PILOT_DIR = ROOT / "data" / "pilot"
IMG_DIR = ROOT / "data" / "images"
CROP_DIR = PILOT_DIR / "crops"
RES_DIR = ROOT / "results" / "pilot"

ITEMS_OUT = PILOT_DIR / "items.parquet"
PAGES_OUT = PILOT_DIR / "pages.parquet"
FETCH_LOG = PILOT_DIR / "fetch_log.jsonl"
FETCH_JSON = RES_DIR / "fetch.json"
CROP_QC = PILOT_DIR / "crop_qc.parquet"
GOLD_CANDS = PILOT_DIR / "gold_candidates.json"  # plan v1.3.1 path

SCHOOL, UNIT = "middle", "이차방정식"
MIN_SOL_RATIO = 0.30
TRAIN_PAGE_BUDGET = 350
HELD_MIN_PAGES = 10
N_PROBES = 6
SEED_TAG = "seed0"

BASE_URL = "https://partner-image-store.example/i/{inst}/w/{wb}/{kind}s/{n:04d}.webp"
USER_AGENT = "spr-capstone/0.1 (research)"
MAX_RPS = 3.0
PIXEL_CAP = 160_000
QC_MIN_AREA, QC_MAX_ASPECT, QC_MIN_STD = 5_000, 16.0, 5.0  # 8->16 after visual check: aspect 8-15 crops are valid one-line problems (deviations.md)
# gold queries: allocation per held-out workbook prefix is computed in select/gold step; 36 + spares
N_GOLD, N_GOLD_CAND = 36, 47
GOLD_ALLOC = {"a946": 22, "c6b3": 13, "abf6": 1}
