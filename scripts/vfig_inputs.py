"""Read-only identity checks shared by the five-image VFIG pilot."""
import hashlib
import json
from pathlib import Path
import re

MODEL_ID = 'XunmeiLiu/VFIG-8B'
CASES = {17, 30, 62, 65, 91}
PROMPT = 'Convert this figure into valid SVG code.'


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def outside_repository(path):
    path = Path(path).resolve()
    repo = Path(__file__).resolve().parents[1]
    if path == repo or repo in path.parents:
        raise ValueError('Keep model weights and experiment outputs outside Git')
    return path


def verify_model(model):
    model = Path(model).resolve()
    revision = (model / 'download_revision.txt').read_text().strip()
    if not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError('Invalid recorded download revision')
    config = json.loads((model / 'config.json').read_text())
    if (config.get('model_type') != 'qwen3_vl' or
            config.get('architectures') != ['Qwen3VLForConditionalGeneration']):
        raise ValueError('Expected the VFIG Qwen3-VL architecture')
    index = model / 'model.safetensors.index.json'
    shards = sorted(set(json.loads(index.read_text())['weight_map'].values())) if index.exists() else ['model.safetensors']
    if not shards:
        raise ValueError('Empty weight index')
    for name in shards:
        if Path(name).name != name or not (model / name).is_file() or (model / name).stat().st_size == 0:
            raise ValueError('Missing, empty or unsafe weight shard')
    # This is recorded provenance plus file presence, not a cryptographic Hub audit.
    return {'model_id': MODEL_ID, 'revision': revision, 'shards_present': len(shards),
            'config_sha256': sha256((model / 'config.json').read_bytes())}


def load_cases(manifest):
    payload = Path(manifest).read_bytes()
    rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
    selected = sorted([r for r in rows if r['pilot_number'] in CASES], key=lambda r: r['pilot_number'])
    if (len(selected) != 5 or {r['pilot_number'] for r in selected} != CASES or
            len({r['image_id'] for r in selected}) != 5):
        raise ValueError('Expected exactly the five distinct original development cases')
    for row in selected:
        if row.get('image_origin') != 'raw' or not re.fullmatch(r'[0-9a-f]{64}', row['image_id']):
            raise ValueError('Expected original raw images with pixel identities')
    return selected, sha256(payload)


def original_image(raw, row):
    from PIL import Image
    images = Path(raw).resolve() / 'images'
    path = (images / row['file_name']).resolve()
    if not path.is_relative_to(images):
        raise ValueError('Image path escapes raw/images')
    with Image.open(path) as source:
        source.load()
        image = source.convert('RGB')
    digest = sha256(f'{image.width}x{image.height}:RGB:'.encode() + image.tobytes())
    if image.size != (row['width'], row['height']) or digest != row['image_id']:
        raise ValueError('Original image dimensions or pixel hash changed')
    return image


def tokenize(processor, image):
    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPT}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor(text=[prompt], images=[image], return_tensors='pt')


def preflight(model, manifest, raw):
    from transformers import AutoProcessor
    identity = verify_model(model)
    rows, manifest_hash = load_cases(manifest)
    processor = AutoProcessor.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    for row in rows:
        inputs = tokenize(processor, original_image(raw, row))
        print(f"Image {row['pilot_number']}: pixel hash OK; input tokens {inputs['input_ids'].shape[-1]}", flush=True)
    return identity, rows, manifest_hash, processor
