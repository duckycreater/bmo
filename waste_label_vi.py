"""Vietnamese display strings for the YOLO waste classes.

We keep the mapping narrow and explicit. Anything not in the table falls back
to the title-cased English class name so the pipeline never crashes on a
class the model wasn't trained on.
"""
from __future__ import annotations

# Maps YOLO class names produced by the model to the Vietnamese phrase used
# in the printed event sentence.
_LABEL_VI: dict[str, str] = {
    "plastic": "nhựa",
    "plastic bottle": "chai nhựa",
    "glass bottle": "chai thủy tinh",
    "aluminum can": "lon nhôm",
    "metal can": "lon kim loại",
    "tin can": "lon thiếc",
    "plastic cup": "ly nhựa",
    "paper cup": "ly giấy",
    "disposable cup": "ly dùng một lần",
    "plastic bag": "túi nylon",
    "food wrapper": "vỏ bao bì thực phẩm",
    "snack wrapper": "vỏ bánh kẹo",
    "plastic packaging": "bao bì nhựa",
    "paper": "giấy",
    "crumpled paper": "giấy vò",
    "cardboard": "bìa carton",
    "cardboard box": "hộp carton",
    "carton": "hộp giấy",
    "metal": "lon kim loại",
    "glass": "chai thủy tinh",
    "organic": "thức ăn thừa",
    "styrofoam": "xốp",
    "foam food container": "hộp xốp",
    "tissue": "khăn giấy",
    "napkin": "khăn ăn",
    "food waste": "rác thực phẩm",
    "banana peel": "vỏ chuối",
    "orange peel": "vỏ cam",
    "apple core": "lõi táo",
    "leftover food": "thức ăn thừa",
    "battery": "pin thải",
    "electronic waste": "rác điện tử",
    "bottle cap": "nắp chai",
    "drinking straw": "ống hút",
    "disposable chopsticks": "đũa dùng một lần",
    "trash": "rác",
    "waste": "rác",
    "unclassified_object": "vật thể",
    "bottle": "chai",
    "wine glass": "ly thủy tinh",
    "cup": "ly",
    "fork": "nĩa",
    "knife": "dao",
    "spoon": "muỗng",
    "bowl": "tô",
    "banana": "chuối",
    "apple": "táo",
    "sandwich": "bánh mì",
    "orange": "cam",
    "broccoli": "bông cải",
    "carrot": "cà rốt",
    "pizza": "pizza",
    "donut": "bánh vòng",
    "cake": "bánh",
    "book": "sách/giấy",
    "scissors": "kéo",
    "toothbrush": "bàn chải",
    "cell phone": "điện thoại",
    "remote": "điều khiển",
    "keyboard": "bàn phím",
    "mouse": "chuột máy tính",
    "teddy bear": "gấu bông",
    "bagel": "bánh mì vòng",
    "bread": "bánh mì",
    "candy": "kẹo",
    "coffee cup": "ly",
    "container": "hộp đựng",
    "drink": "đồ uống",
    "drinking straw": "ống hút",
    "egg (food)": "trứng",
    "fast food": "đồ ăn nhanh",
    "food": "thực phẩm",
    "fruit": "trái cây",
    "juice": "nước trái cây",
    "kitchen knife": "dao",
    "milk": "sữa",
    "paper towel": "khăn giấy",
    "plastic bag": "túi nylon",
    "plate": "đĩa",
    "snack": "đồ ăn vặt",
    "tin can": "lon thiếc",
    "toilet paper": "giấy",
    "vegetable": "rau củ",
    "mobile phone": "điện thoại",
    "remote control": "điều khiển",
    "computer keyboard": "bàn phím",
    "computer mouse": "chuột máy tính",
    "tablet computer": "máy tính bảng",
    "coin": "đồng xu",
    "pen": "bút",
    "pencil case": "hộp bút",
    "pencil sharpener": "gọt bút chì",
    "eraser": "cục tẩy",
    "stapler": "dập ghim",
}


def to_vietnamese(class_name: str) -> str:
    """Return the Vietnamese display phrase for a YOLO class name.

    Falls back to a title-cased version of the class name when the model
    produces an unknown label.
    """
    if not class_name:
        return "rác"
    key = class_name.strip().lower()
    if key in _LABEL_VI:
        return _LABEL_VI[key]
    return class_name.replace("_", " ").strip().title()
