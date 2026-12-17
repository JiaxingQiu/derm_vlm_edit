"""UI configuration for the human-edit review viz."""

ANNOTATORS = [
    "achiou@stanford.edu",
    "cvasavda@bwh.harvard.edu",
    "jesse.y.liu.md@gmail.com",
    "lhunterellul",
    "wmurphy13@gmail.com",
]

DEFAULT_ANNOTATOR = "jesse.y.liu.md@gmail.com"

# "achiou@stanford.edu": "Albert",
#     "cvasavda@bwh.harvard.edu": "Chirag",
#     "jesse.y.liu.md@gmail.com": "Jesse",
#     "lhunterellul": "Lindsey",
#     "wmurphy13@gmail.com": "William",
ANNOTATOR_NAMES = {
    "achiou@stanford.edu": "Physician A",
    "cvasavda@bwh.harvard.edu": "Physician B",
    "jesse.y.liu.md@gmail.com": "Physician C",
    "lhunterellul": "Physician D",
    "wmurphy13@gmail.com": "Physician E",
}

MODELS = ("medgemma", "dermatollama", "gpt53")

LABEL_RESOLUTIONS = ("y16", "y_mid", "y3")
DEFAULT_LABEL_RESOLUTION = "y_mid"
