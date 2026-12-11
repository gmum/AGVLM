"""Abnormality prompt ensembles, scored as a negative/positive margin."""

from __future__ import annotations

ORGAN_ABNORMALITIES: dict[str, list[str]] = {
    "Spleen": [
        "splenomegaly",
        "mild splenomegaly",
        "splenic cyst",
        "splenic infarction",
        "accessory spleen",
        "splenule",
        "surgically absent spleen",
        "spleen is enlarged",
    ],
    "Kidney": [
        "renal cyst",
        "bilateral renal cysts",
        "simple renal cyst",
        "renal hypodensities",
        "nephrolithiasis",
        "renal calculi",
        "hydronephrosis",
        "status post nephrectomy",
        "small renal mass",
        "renal atrophy",
    ],
    "Gall bladder": [
        "cholelithiasis",
        "gallstones without cholecystitis",
        "surgically absent gallbladder",
        "status post cholecystectomy",
        "contracted gallbladder",
        "decompressed gallbladder",
        "distended gallbladder",
        "gallbladder wall thickening",
    ],
    "Liver": [
        "hepatic steatosis",
        "mild hepatic steatosis",
        "diffuse hepatic steatosis",
        "liver lesion",
        "hepatic cyst",
        "periportal edema",
        "intrahepatic biliary ductal dilatation",
        "focal fatty infiltration",
        "hepatomegaly",
        "cirrhosis",
    ],
    "Stomach": [
        "small hiatal hernia",
        "moderate hiatal hernia",
        "large hiatal hernia",
        "gastric distention",
        "status post gastric bypass",
        "status post sleeve gastrectomy",
        "gastric wall thickening",
        "gastric varix",
    ],
    "Pancreas": [
        "pancreatic atrophy",
        "fatty atrophy of the pancreas",
        "pancreatic duct dilatation",
        "pancreatic cyst",
        "surgically absent pancreas",
        "distal pancreatectomy",
        "pancreatic mass",
    ],
    "Adrenal gland": [
        "adrenal gland thickening",
        "mild adrenal gland thickening",
        "nodular thickening of the adrenal gland",
        "adrenal adenoma",
        "adrenal nodule",
        "surgically absent adrenal gland",
        "adrenal mass",
    ],
    "Lung": [
        "bibasilar atelectasis",
        "mild bibasilar atelectasis",
        "dependent atelectasis",
        "small pleural effusion",
        "bilateral pleural effusion",
        "ground glass opacities",
        "lung nodule",
        "pulmonary consolidation",
        "emphysematous changes",
        "pulmonary fibrosis",
    ],
    "Esophagus": [
        "esophageal varices",
        "small hiatal hernia",
        "distal esophageal wall thickening",
        "patulous esophagus",
        "fluid-filled distal esophagus",
        "esophageal mass",
    ],
    "Trachea": [
        "tracheostomy tube in place",
        "endotracheal tube in place",
        "tracheal stenosis",
        "tracheal diverticulum",
        "central airway debris",
    ],
    "Thyroid": [
        "thyroid nodule",
        "multinodular thyroid",
        "thyroid calcification",
        "enlarged thyroid gland",
        "thyroid cyst",
        "atrophic thyroid gland",
    ],
    "Small bowel": [
        "duodenal diverticulum",
        "small bowel wall thickening",
        "decompressed small bowel",
        "small bowel obstruction",
        "terminal ileitis",
        "loop ileostomy",
        "small bowel feces",
        "abscess",
    ],
    "Colon": [
        "colonic diverticulosis",
        "diverticulosis without diverticulitis",
        "colonic stool burden",
        "colonic wall thickening",
        "colonic diverticulitis",
        "sigmoid diverticulosis",
        "colonic mass",
        "colonic obstruction",
    ],
    "Urinary bladder": [
        "decompressed bladder",
        "distended bladder",
        "bladder wall thickening",
        "foley catheter in the bladder",
        "surgically absent bladder",
        "bladder mass",
        "bladder calculi",
    ],
    "Prostate": [
        "prostatomegaly",
        "mild prostatomegaly",
        "mildly enlarged prostate",
        "moderately enlarged prostate",
        "prostatic calcifications",
        "surgically absent prostate",
        "status post prostatectomy",
    ],
    "Spinal cord": [
        "compression fracture",
        "spinal canal stenosis",
        "thecal sac compression",
        "osseous retropulsion",
        "spinal cord compression",
        "epidural soft tissue",
    ],
    "Brain": [
        "acute intracranial hemorrhage",
        "subdural hematoma",
        "intracranial mass",
        "cerebral edema",
        "infarct",
    ],
    "Heart": [
        "small pericardial effusion",
        "trace pericardial effusion",
        "coronary artery calcifications",
        "cardiomegaly",
        "mild cardiomegaly",
        "mitral annular calcification",
        "left atrial enlargement",
    ],
    "Aorta": [
        "atherosclerosis without aneurysm",
        "aortic atherosclerosis",
        "aortic calcifications",
        "abdominal aortic aneurysm",
        "aortic dissection",
        "atheromatous calcification",
    ],
    "Inferior vena cava": [
        "IVC filter in place",
        "distended IVC",
        "duplicated IVC",
        "IVC thrombosis",
        "narrowing of the IVC",
    ],
    "Superior vena cava": [
        "central venous catheter in the SVC",
        "SVC thrombus",
        "superior vena cava syndrome",
        "medicinal collaterals",
        "narrowing of the SVC",
    ],
    "Portal vein and splenic vein": [
        "portal vein thrombosis",
        "splenic vein thrombosis",
        "portal vein occlusion",
        "splenic vein occlusion",
        "portal hypertension",
        "cavernous transformation",
        "splenorenal shunt",
        "periportal varices",
    ],
    "Pulmonary vein": [
        "pulmonary vein filling defect",
        "pulmonary vein occlusion",
        "pulmonary vein thrombus",
        "pulmonary vein aneurysm",
    ],
    "Aortic arch branches": [
        "atherosclerotic calcifications of the branch arteries",
        "celiac artery stenosis",
        "variant aortic arch anatomy",
        "vertebral artery arises from the aorta",
    ],
    "Iliac artery": [
        "aortobiiliac calcifications",
        "atherosclerotic calcifications of the iliac arteries",
        "iliac artery aneurysm",
        "iliac artery stenosis",
        "tortuous iliac arteries",
        "aortoiliac atherosclerosis",
    ],
    "Iliac vena": [
        "iliac vein thrombus",
        "atherosclerotic calcifications of the iliac vessels",
        "iliac vein occlusion",
        "enlarged iliac lymph nodes",
        "stenosis of the iliac vein",
    ],
    "Skull": [
        "sclerotic osseous metastasis",
        "lytic osseous lesion",
        "skull fracture",
        "diffuse skeletal lesions",
    ],
    "Cervical vertebrae": [
        "degenerative changes of the spine",
        "cervical spondylosis",
        "vertebral body fracture",
        "osseous metastasis",
        "spinal fusion hardware",
    ],
    "Thoracic vertebrae": [
        "degenerative changes of the spine",
        "multilevel degenerative changes",
        "vertebral compression fracture",
        "vertebral body metastasis",
        "disk osteophyte complex",
    ],
    "Lumbar vertebrae": [
        "degenerative changes of the spine",
        "multilevel degenerative changes",
        "lumbar spondylosis",
        "anterolisthesis",
        "retrolisthesis",
        "lumbar pars defect",
        "vertebral compression fracture",
        "spinal stenosis",
    ],
    "Sacrum": [
        "degenerative changes of the sacroiliac joints",
        "sacroiliitis",
        "anterolisthesis of L5 on S1",
        "presacral soft tissue thickening",
        "sacral Tarlov cyst",
        "bone island of the sacrum",
    ],
    "Rib": [
        "old rib fracture",
        "healed rib fracture",
        "acute rib fracture",
        "rib deformity",
        "chronic rib fracture",
    ],
    "Sternum": [
        "median sternotomy",
        "sternotomy wires in place",
        "median sternotomy wires",
        "pectus deformity",
    ],
    "Humerus": [
        "osseous metastasis",
        "humerus fracture",
        "right humerus surgery",
        "bone island of the humerus",
        "left shoulder arthroplasty",
        "multiple myeloma",
    ],
    "Scapula": [
        "scapular fracture",
        "sclerotic osseous lesion",
        "osseous metastasis",
        "periscapular soft tissue lesion",
    ],
    "Clavicula": [
        "clavicle fracture",
        "sclerotic osseous lesion",
        "osseous metastasis",
        "osteoblastic lesions",
    ],
    "Femur": [
        "bone island of the femoral head",
        "femoral head avascular necrosis",
        "femoral neck sclerosis",
        "femur fracture",
        "femoral hardware in place",
        "osseous metastasis",
    ],
    "Hip": [
        "degenerative changes of the hip",
        "osteoarthritis of the hip",
        "total hip arthroplasty",
        "hip prosthesis",
        "osteoarthritis of the pubic symphysis",
        "hip osteoarthritis",
    ],
    "Gluteus": [
        "gluteal muscular atrophy",
        "diffuse muscular atrophy",
        "injection granuloma of the buttock",
        "gluteal lipoma",
        "gluteal soft tissue mass",
        "injection granulomas in the buttocks",
    ],
    "Iliopsoas": [
        "muscular atrophy",
        "psoas muscle hematoma",
        "psoas abscess",
        "iliopsoas muscle mass",
        "psoas fluid collection",
        "bursitis of the iliac bursa",
    ],
    "Autochthon": [
        "paraspinal muscular atrophy",
        "diffuse muscular atrophy",
        "paraspinal fluid collection",
        "paraspinal soft tissue mass",
        "fatty atrophy of spinal musculature",
    ],
}

NEGATIVE_TEMPLATE = "{organ} shows no significant abnormalities."

NEGATIVE_FINDING = "no significant abnormalities"


def negative_prompt(organ: str) -> str:
    """Return the negative (normal) prompt for an organ."""
    return NEGATIVE_TEMPLATE.format(organ=organ)


def positive_prompts(organ: str) -> list[str]:
    """Return the positive prompt ensemble (each abnormality + trailing period)."""
    abnormalities = ORGAN_ABNORMALITIES[organ]
    return [f"{a}." for a in abnormalities if a]


def prompts_for(organ: str) -> tuple[str, list[str]]:
    """Return ``(negative_prompt, positive_prompts)`` for an organ."""
    return negative_prompt(organ), positive_prompts(organ)


def finding_of(organ: str, prompt: str) -> str:
    """The prompt's finding, with the organ sentence around it taken off."""
    if prompt == negative_prompt(organ):
        return NEGATIVE_FINDING
    return prompt.rstrip(".")


def organ_sentence(organ: str, finding: str) -> str:
    """The finding as the stem's organ sentence, the shape a caption takes."""
    return f"{organ} shows {finding}."
