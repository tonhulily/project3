"""List of public Hugging Face datasets and the rules that label each file."""
import re

ATTACKS = [
    "live",
    "print",
    "replay",
    "paper_mask_2d",
    "paper_mask_3d",
    "cloth_mask",
    "latex_mask",
    "silicone_mask",
    "resin_mask",
]
ATTACK_TO_ID = {a: i for i, a in enumerate(ATTACKS)}

VIDEO_EXT = (".mp4", ".mov")
IMAGE_EXT = (".jpg", ".jpeg", ".png")

# repo -> ordered (path regex, attack). First match wins.
HF_SOURCES = {
    "AxonData/iBeta-Level-2-Certification-Dataset": [
        (r"^Advanced Paper attacks[^/]*/0[1-3]_", "print"),
        (r"^Advanced Paper attacks[^/]*/0[4-7]_", "paper_mask_2d"),
        (r"^Latex_masks/", "latex_mask"),
        (r"^Silicone_masks/", "silicone_mask"),
        (r"^Textile 3D", "cloth_mask"),
        (r"^Wrapped 3D", "paper_mask_3d"),
    ],
    "AxonData/Latex_Mask_dataset": [(r"", "latex_mask")],
    "AxonData/silicone-mask-dataset": [(r"^(Outside environment|Silicone Mask)", "silicone_mask")],
    "AxonData/3d_cloth_face_mask_spoofing_dataset": [(r"", "cloth_mask")],
    "AxonData/Wrapped_3D_Attacks": [(r"", "paper_mask_3d")],
    "AxonData/3D_paper_mask_attack_dataset_for_Liveness": [(r"", "paper_mask_3d")],
    "AxonData/print-cardboard-mask-face-spoofing": [(r"", "paper_mask_2d")],
    "AxonData/2d-paper-mask-face-anti-spoofing": [(r"", "paper_mask_2d")],
    "AxonData/high_precision_3d_resin_masks_real_faces": [(r"", "resin_mask")],
    "AxonData/ibeta-high-fidelity-rubber-mask-dataset": [(r"", "resin_mask")],
    "AxonData/ibeta-level-3-dataset": [(r"/Real/", "live"), (r"", "resin_mask")],
    "AxonData/ibeta-level-1-certification": [
        (r"^1\. Real/", "live"),
        (r"^2\. Print", "print"),
        (r"^3\. ", "paper_mask_2d"),
        (r"^4\. On actor/", "paper_mask_2d"),
        (r"^5\. 3D_attack/", "paper_mask_3d"),
        (r"^[67]\. .*Replay", "replay"),
    ],
    "AxonData/face-anti-spoofing-dataset": [
        (r"^Selfies/", "live"),
        (r"^Replay_display_attacks/Real/", "live"),
        (r"^Replay_display_attacks/Screen/", "replay"),
        (r"^Replay_mobile_attacks/", "replay"),
        (r"^Cutout_attacks/", "paper_mask_2d"),
        (r"^3D_paper_mask", "paper_mask_3d"),
        (r"^Wrapped_3D_paper_mask/", "paper_mask_3d"),
        (r"^Latex_mask/", "latex_mask"),
        (r"^Silicone_mask/", "silicone_mask"),
        (r"^Textile 3D", "cloth_mask"),
    ],
    "AxonData/Face-Spoofing-in-the-Wild-Multi-Mask": [
        (r"/Cardboard/", "paper_mask_2d"),
        (r"/Fabric/", "cloth_mask"),
        (r"/Latex/", "latex_mask"),
    ],
    "AxonData/selfie-and-video-dataset": [(r"/(videos|selfies)/", "live")],
    "ud-biometrics/Anti-Spoofing-Real-Videos": [(r"^files/", "live")],
}

HF_ARCHIVES = {"UniqueData/anti-spoofing_Real": ("data/data.tar.gz", "live")}

CELEBA_REPO = "nguyenkhoa/celeba-spoof-for-face-antispoofing-test"

_SUBJECT_RE = re.compile(r"^(id[ _-]*r?[ _-]*\d+|id - \d+|user_\d+)$", re.I)
_MASK_RE = re.compile(r"^mask[ _]*\d+$", re.I)


def label_path(repo, path):
    if not path.lower().endswith(VIDEO_EXT + IMAGE_EXT):
        return None
    rules = HF_SOURCES.get(repo)
    if rules is None and repo in HF_ARCHIVES:
        return HF_ARCHIVES[repo][1]
    for pattern, attack in rules or []:
        if re.search(pattern, path):
            return attack
    return None


def subject_of(repo, path, attack):
    """Group key (person or physical mask) that keeps the splits subject-disjoint."""
    parts = path.split("/")[:-1]
    short = repo.split("/")[-1]
    for seg in reversed(parts):
        s = seg.strip()
        if _MASK_RE.match(s):
            return f"{attack}:{s.lower().replace(' ', '').replace('_', '')}"
        if _SUBJECT_RE.match(s):
            return f"{short}:{re.sub(r'[ _-]', '', s.lower())}"
    return f"{short}:{'/'.join(parts)}" if parts else short
