"""Fixed settings of the Phase-1 CERRA feasibility experiment (Planning.md Sections 1.2, 1.3 and 4).

Everything that defines *which* data and *which* grid cells are used lives here, so the download,
the predictor construction and the QC output always agree.
"""
from __future__ import annotations

from pathlib import Path

from src.common.paths import REPO_ROOT

# ---------------------------------------------------------------------------
# Default locations (override on the command line)
# ---------------------------------------------------------------------------
DEFAULT_DATA_DIR = Path.home() / "Documents" / "1. Studium" / "PhD" / "Data"
DEFAULT_LOCAL_DIR = REPO_ROOT / "data" / "phase1" / "cerra_rapid"  # cropped Phase-1 files (~0.5 GB, not in git)
DEFAULT_PHASE2_DIR = REPO_ROOT / "data" / "phase2" / "cerra_phase2"  # cropped Phase-2 files (not in git)
DEFAULT_RAW_DIR = DEFAULT_DATA_DIR / "cerra_raw"  # full-Europe downloads, deleted after cropping by default
DEFAULT_LABEL_FILE = DEFAULT_DATA_DIR / "matrice_cluster_usa_AS_PlusFronts.xlsx"

# ---------------------------------------------------------------------------
# Period: the labelled campaign 2013-07-01 .. 2014-09-15, plus one buffer day so that the
# first 3-h differences exist. The recent labelled period is NOT downloaded (independent test).
# ---------------------------------------------------------------------------
DOWNLOAD_START = "2013-06-30"
DOWNLOAD_END = "2014-09-15"

# ---------------------------------------------------------------------------
# Fixed points (latitude, longitude) in decimal degrees, Planning.md Section 1.2.
# The coastline is approximated as a west-east line; the inland normal is n = (0, -1),
# so the land and sea points sit on the meridian of x_c.
# ---------------------------------------------------------------------------
COAST_POINT = (51.058333, 2.366667)  # x_c: shoreline point, 51°03'30"N 2°22'00"E
LAND_POINT = (50.875000, 2.366667)  # x_L: ~20 km inland,   50°52'30"N 2°22'00"E
SEA_POINT = (51.150000, 2.366667)  # x_S: ~10 km offshore, 51°09'00"N 2°22'00"E
# Station = ultrasonic anemometer at the Trystram lock (fixed 2026-11-22; Gengembre 2018, Sect. 1.4.4.3).
# T, RH, pressure, radiation and rain were measured 1.5 km further south on the MREI roof, where the lidar also
# stood (51.03532, 2.36783); both sites have the same nearest pure land cell. The coast points do not move.
STATION = (51.04902, 2.36448)

LAND_MIN = 0.8  # a land cell needs land fraction m >= 0.8
SEA_MAX = 0.2  # a sea cell needs land fraction m <= 0.2
SAME_SURFACE_RADIUS_KM = 7.5  # sensitivity: mean of the 3 nearest same-surface cells within 7.5 km

CROP_BOX = {"lat": (50.0, 52.0), "lon": (1.0, 4.0)}  # local coastal domain, Planning.md Table S1
HALF_WINDOW = 10  # cells kept in memory on each side of the station (10 x 5.5 km = 55 km)

KAPPA = 0.2854  # R_d / c_p for potential temperature
EARTH_RADIUS_KM = 6371.0
