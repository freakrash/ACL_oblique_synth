"""
TITLE :  Feasibility of Synthesizing a 3D Oblique ACL-Focused MRI View
from Standard Orthogonal Knee 3D Sequences Using a PatchGAN Approach

ACL Oblique-Sagittal MRI Synthesis — preprocessing config.

Design (per spec):
  SAG = per-patient reference. COR/AX -> SAG rigid (6 DOF), multi-start, drift-gated (<1mm as mentioned in literature).
  All resampled to one isotropic grid from the SAG FOV.
  ACL target (limited-FOV oblique-sagittal subvolume, same session): placed by its
  DICOM HEADER geometry as the init (never centered/identity-on-volume), then a
  MASKED rigid/similarity refinement (6-7 DOF; NOT full affine), drift-gated
  against the header init. Deformable is opt-in only (coarse, regularized B-spline).
  Fixed ACL-centered ROI cropped identically from SAG/COR/AX + ACL -> pix2pix pairs.
"""
import os
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────
# Raw DICOM lives outside the repository. Point ACL_DICOM_ROOT at it:
#     export ACL_DICOM_ROOT=/path/to/knee_dicom
# Without the variable, <repo>/data/dicom is used. All outputs go to <repo>/work.
# Both folders are git-ignored: patient data is never committed.
REPO_ROOT  = Path(__file__).resolve().parent.parent
DICOM_ROOT = Path(os.environ.get("ACL_DICOM_ROOT", REPO_ROOT / "data" / "dicom"))
WORK_ROOT  = REPO_ROOT / "work"

DIR_QC     = WORK_ROOT / "00_qc"
DIR_NIFTI  = WORK_ROOT / "01_nifti"
DIR_N4     = WORK_ROOT / "02_n4"
DIR_REG    = WORK_ROOT / "03_registered"
DIR_NORM   = WORK_ROOT / "04_normalized"
DIR_CROP   = WORK_ROOT / "05_cropped"
DIR_CACHE  = WORK_ROOT / "06_cache"

EXPLORE_CSV    = DIR_QC / "explore.csv"
MANIFEST_CSV   = DIR_QC / "series_manifest.csv"
PATIENT_QC_CSV = DIR_QC / "patient_qc.csv"
SPLIT_JSON     = DIR_QC / "split.json"
DATASET_CSV    = DIR_CACHE / "dataset_manifest.csv"

# ── Views / series selection ───────────────────────────────────────────────
INPUT_VIEWS = ("SAG", "COR", "AX")
TARGET_VIEW = "ACL"
REQUIRED_VIEWS = ("SAG", "COR", "AX", "ACL")

DICOM_GLOB = "*.dcm"
KEEP_MODALITIES = {"MR"}
KEEP_BODY_PARTS = {"KNEE", ""}
EXCLUDE_KEYWORDS = ("screen save", "localizer", "scout", "survey", "3 plane", "loc", "report", "key image", "cal")
PLANE_KEYWORDS = {"SAG": ("sag", "sagittal"), "COR": ("cor", "coronal"),
                  "AX": ("ax", "axi", "tra", "transverse", "axial")}
ACL_KEYWORDS = ("acl",)


def contrast_score(desc: str) -> float:
    d = desc.lower(); s = 0.0
    if "fs" in d or "fat" in d: s += 2.0
    if "pd" in d: s += 1.0
    if "t2" in d: s += 0.5
    if "t1" in d: s -= 1.5
    return s

# ── DICOM QC ────────────────────────────────────────────────────────────────
MIN_SLICES = 5                       #<5: too thin to be a real volume
ACL_COVERAGE_MM_RANGE = (15.0, 60.0) #number of slices × slice spacing, to catch mislabeled or corrupted ACL series.

# ── Input registration (COR/AX -> SAG) ─────────────────────────────────────


REFERENCE_VIEW    = "SAG"
INPUT_REG_TYPE    = "rigid"            # 6 DOF; same-session motion is rigid-body
REG_INIT_STRATEGY = "multi-start"      # avoid plausible-but-wrong locks on symmetric anatomy
ISO_SPACING_MM    = (0.6, 0.6, 0.6)
DRIFT_WARN_MM     = 25.0
MAX_REG_DRIFT_MM  = 30.0               # reject input fits that "correct" more than same-session motion

# ── ACL target registration ────────────────────────────────────────────────
#   init  : DICOM header-derived (identity in the shared scanner frame — same-session
#           series already carry a trustworthy FrameOfReference; NEVER center a
#           low-content subvolume).
#   refine: masked, within the ACL's own extent only.
#     "header"     -> no refinement (leakage-free; header placement only)
#     "rigid"      -> 6 DOF refinement
#     "similarity" -> 7 DOF (rigid + isotropic scale)          [spec's "rigid or similarity"]
#   NOT full affine (shear/anisotropic scale can cheat on sparse content).
TARGET_REGISTRATION      = "rigid"
TARGET_DRIFT_MM          = 1.0         # refinement moving >1mm from header init -> fall back to header placement
TARGET_DEFORMABLE        = False       # opt-in only, after confirming real local residual
BSPLINE_MESH_SIZE        = (3, 3, 3)   # coarse control grid
BSPLINE_MAX_DISP_MM      = 4.0         # advisory cap; larger local warp is logged as suspect

# ── Intensity normalization ────────────────────────────────────────────────
CLIP_PERCENTILES = (1.0, 99.0)

# ── Crop / mask (ACL-centered ROI shared across all volumes) ───────────────
CROP_CENTER_ON  = "ACL"
CROP_SIZE_VOX   = (128, 128, 96)       # (x, y, z) at ISO_SPACING_MM
FG_MASK_THRESHOLD = 0.05

# ── Split (patient / scanner / date) ───────────────────────────────────────
SPLIT_FRACTIONS = dict(train=0.70, val=0.15, test=0.15)
SPLIT_SEED      = 1337
STRATIFY_BY     = "field_strength"
UNKNOWN_CLASS   = "unknown"

# ── MONAI runtime pipeline (replaces s6 normalize / s7 crop / s9 npz cache) ─
# Loads from DIR_REG (03_registered); normalization and cropping happen in the
# Compose at load time instead of being materialized as 04_normalized/05_cropped.
SLICE_AXIS      = 0                  # R-L after Orientationd(axcodes="RAS")
NEIGHBOURS_K    = 1                  # +/-k slices folded into channels
IN_CHANNELS     = 3 * (2 * NEIGHBOURS_K + 1)   # 9
OUT_CHANNELS    = 1
VALUE_RANGE     = (-1.0, 1.0)        # generator ends in tanh
SLICES_PER_VOL  = 8                  # random slices sampled per volume per epoch

def ensure_dirs():
    for d in (DIR_QC, DIR_NIFTI, DIR_N4, DIR_REG, DIR_NORM, DIR_CROP, DIR_CACHE):
        d.mkdir(parents=True, exist_ok=True)
