"""Paper evaluation panels."""

from __future__ import annotations

import re

ORGANS = (
    "spleen",
    "kidney",
    "gall_bladder",
    "liver",
    "stomach",
    "pancreas",
    "adrenal_gland",
    "small_bowel",
    "colon",
    "urinary_bladder",
    "prostate",
    "aorta",
    "portal_vein_and_splenic_vein",
    "heart",
    "lung",
    "esophagus",
    "rib",
    "thoracic_vertebrae",
    "lumbar_vertebrae",
)

DISEASES = (
    "abdominal_aortic_aneurysm",
    "anasarca",
    "aortic_valve_calcification",
    "appendicitis",
    "ascites",
    "atelectasis",
    "atherosclerosis",
    "biliary_ductal_dilation",
    "bowel_obstruction",
    "cardiomegaly",
    "coronary_calcification",
    "fracture",
    "free_air",
    "gallstones",
    "hepatic_steatosis",
    "hepatomegaly",
    "hiatal_hernia",
    "hydronephrosis",
    "lymphadenopathy",
    "metastatic_disease",
    "osteopenia",
    "pancreatic_atrophy",
    "pleural_effusion",
    "prostatomegaly",
    "renal_cyst",
    "renal_hypodensities",
    "splenomegaly",
    "submucosal_edema",
    "surgically_absent_gallbladder",
    "thrombosis",
)

PANELS = {
    "abnormality": frozenset(ORGANS),
    "disease": frozenset(DISEASES),
}


def key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def in_panel(evaluation: str, unit: str) -> bool:
    return key(unit) in PANELS.get(evaluation, frozenset())
