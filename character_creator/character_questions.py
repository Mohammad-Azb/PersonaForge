"""Character questionnaire definitions and input normalization."""
from typing import Any, Dict

QUESTION_SECTIONS = {
    "Identity": {
        "character_name": ["Ayla", "Adam", "Mira", "Noah"],
        "sex_gender_presentation": ["Female", "Male", "Androgynous", "Non-binary", "Not specified"],
        "age": ["18", "20", "25", "30", "35", "40", "50", "60", "70"],
    },
    "Face and body": {
        "skin_tone": ["Very fair", "Fair", "Light", "Medium", "Olive", "Tan", "Brown", "Dark brown", "Deep brown"],
        "face_shape": ["Oval", "Round", "Square", "Heart-shaped", "Diamond", "Long"],
        "eye_color": ["Brown", "Dark brown", "Blue", "Green", "Hazel", "Gray", "Amber"],
        "eye_shape": ["Almond", "Round", "Hooded", "Upturned", "Downturned", "Monolid"],
        "body_build": ["Slim", "Athletic", "Average", "Muscular", "Broad", "Curvy", "Plus-size"],
        "height_or_proportions": ["Short", "Average height", "Tall", "Long-limbed", "Petite proportions"],
        "facial_hair": ["None", "Light stubble", "Short beard", "Full beard", "Mustache", "Goatee"],
    },
    "Hair": {
        "hair_color": ["Black", "Dark brown", "Brown", "Blonde", "Platinum blonde", "Red", "Auburn", "Gray", "White", "Blue", "Pink"],
        "hair_style": ["Short straight", "Long straight", "Wavy", "Curly", "Coily", "Buzz cut", "Bob cut", "Ponytail", "Braids", "Dreadlocks", "Bald"],
        "hair_length": ["Bald", "Very short", "Short", "Shoulder-length", "Long", "Very long"],
    },
    "Clothing and details": {
        "clothing": ["Casual modern clothes", "Formal suit", "Fantasy armor", "Medieval clothing", "Streetwear", "Sci-fi outfit", "Traditional clothing", "Sportswear"],
        "accessories": ["None", "Glasses", "Earrings", "Necklace", "Scarf", "Hat", "Gloves", "Backpack"],
        "distinctive_features": ["Freckles", "Beauty mark", "Scar", "Face paint", "Tattoo", "Birthmark", "Piercing", "None"],
    },
    "Scene and art direction": {
        "pose_expression": ["Standing, neutral expression", "Confident pose", "Friendly smile", "Serious expression", "Action pose", "Arms crossed", "Seated portrait"],
        "art_style": ["Realistic character portrait", "Cinematic concept art", "3D animated character", "Anime", "Semi-realistic digital painting", "Comic-book illustration", "Fantasy game character"],
        "color_palette": ["Natural colors", "Warm earthy tones", "Cool blue tones", "Pastel colors", "Vibrant colors", "Monochrome", "Dark moody palette"],
        "background": ["Plain studio background", "Soft gradient background", "Fantasy environment", "Modern city", "Nature landscape", "Futuristic environment"],
        "framing": ["Full body", "Three-quarter body", "Waist-up", "Head and shoulders"],
    },
}

FIELD_LABELS = {
    "character_name": "Character name",
    "sex_gender_presentation": "Sex / gender presentation",
    "age": "Age (years or description)",
    "skin_tone": "Skin tone",
    "face_shape": "Face shape",
    "eye_color": "Eye color",
    "eye_shape": "Eye shape",
    "body_build": "Body build",
    "height_or_proportions": "Height / proportions",
    "facial_hair": "Facial hair",
    "hair_color": "Hair color",
    "hair_style": "Hair style / texture",
    "hair_length": "Hair length",
    "clothing": "Clothing / outfit",
    "accessories": "Accessories",
    "distinctive_features": "Distinctive features",
    "pose_expression": "Pose / expression",
    "art_style": "Art style",
    "color_palette": "Color palette",
    "background": "Background",
    "framing": "Image framing",
}

def normalize_character_answers(raw_answers: Dict[str, Any]) -> Dict[str, str]:
    """Normalize UI input into clean strings; omit empty or unknown fields."""
    if not isinstance(raw_answers, dict):
        raise TypeError("raw_answers must be a dictionary.")

    allowed_keys = set(FIELD_LABELS) | {"additional_details"}
    normalized = {}

    for key, value in raw_answers.items():
        if key not in allowed_keys or value is None:
            continue
        clean_value = " ".join(str(value).split())
        if clean_value:
            normalized[key] = clean_value

    if not normalized:
        raise ValueError("Please provide at least one character detail before continuing.")

    return normalized


