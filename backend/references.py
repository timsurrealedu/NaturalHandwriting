"""Reference conditioning and observed stroke statistics, without cloud processing."""
import base64
import hashlib
import math
import statistics
import struct
import time
import zlib
from pathlib import Path

from .colab_export import extract_hand_perturbation_profile, strokes_to_relative_steps
from .schema import InvalidInput, number, text

DEFAULT_STYLE = {'height': 18., 'slant': 0.08, 'spacing': 6., 'width': 1.15,
                 'variation': 0.65, 'pressure': 0.5, 'speed': 0.11}
DEFAULT_DYNAMICS = {
    'mean_pressure': 0.5,
    'pressure_std': 0.08,
    'median_speed': 0.11,
    'micro_tremor_rad': 0.06,
    'baseline_drift': 0.35,
    'slant_std': 0.06,
}
DEFAULT_LAYOUT_STYLE = {
    'margin_jitter': 4.0,
    'line_spacing_jitter': 2.0,
    'overshoot': 1.4,
    'corner_roundness': 0.25,
    'tree_orientation': 'top-down',
    'tree_node_shape': 'underline',
    'table_borders': 'open',
}


def encode_gray_png(pixels, width, height):
    """Minimal stdlib grayscale PNG encoder so batch line slicing works without Pillow."""
    def chunk(tag, data):
        body = tag + data
        return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body) & 0xFFFFFFFF)
    raw = b''.join(b'\x00' + bytes(pixels[y * width:(y + 1) * width]) for y in range(height))
    ihdr = struct.pack('>IIBBBBB', width, height, 8, 0, 0, 0, 0)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b'')


def decode_data(value, maximum=24_000_000):
    if not isinstance(value, str) or not value.startswith('data:image/') or ',' not in value or len(value) > maximum * 1.4:
        raise InvalidInput('Upload a PNG, JPEG, or WebP image below 24 MB.')
    header, encoded = value.split(',', 1)
    media = header.split(';')[0][5:]
    if media not in ('image/png', 'image/jpeg', 'image/webp') or not header.endswith(';base64'):
        raise InvalidInput('Upload a PNG, JPEG, or WebP image.')
    try:
        raw = base64.b64decode(encoded, validate=True)
    except ValueError:
        raise InvalidInput('The image could not be decoded.') from None
    if not raw or len(raw) > maximum:
        raise InvalidInput('Upload an image below 24 MB.')
    valid = (media == 'image/png' and raw.startswith(b'\x89PNG\r\n\x1a\n') or
             media == 'image/jpeg' and raw.startswith(b'\xff\xd8') or
             media == 'image/webp' and raw[:4] == b'RIFF' and raw[8:12] == b'WEBP')
    if not valid:
        raise InvalidInput('The image contents do not match its format.')
    return raw, media


def prepare(payload):
    width = int(number(payload.get('width'), 8, 2048, 'Reference width'))
    height = int(number(payload.get('height'), 8, 2048, 'Reference height'))
    if width * height > 3_000_000:
        raise InvalidInput('The prepared image is too large.')
    try:
        pixels = bytearray(base64.b64decode(payload.get('pixels', ''), validate=True))
    except ValueError:
        raise InvalidInput('The prepared reference could not be read.') from None
    if len(pixels) != width * height:
        raise InvalidInput('The prepared reference dimensions are inconsistent.')
    # Long, isolated ruling is removed only in text references. Drawing marks stay intact.
    if payload.get('kind', 'text') == 'text' and payload.get('removeRuling', True):
        hist = [sum(v < 155 for v in pixels[y*width:(y+1)*width]) for y in range(height)]
        for y, amount in enumerate(hist):
            if amount > width * .85 and (y == 0 or hist[y-1] < width*.25) and (y+1 == height or hist[y+1] < width*.25):
                pixels[y*width:(y+1)*width] = b'\xff' * width
        columns=[sum(pixels[y*width+x]<155 for y in range(height)) for x in range(width)]
        for x,amount in enumerate(columns):
            if amount>height*.85 and (x==0 or columns[x-1]<height*.25) and (x+1==width or columns[x+1]<height*.25):
                for y in range(height):pixels[y*width+x]=255
    rows = [sum(v < 155 for v in pixels[y*width:(y+1)*width]) for y in range(height)]
    bands, start = [], None
    for y, amount in enumerate(rows + [0]):
        if amount > 0 and start is None:
            start = y
        elif amount == 0 and start is not None:
            if y-start >= 2:
                bands.append([start, y])
            start = None
    if bands:
        line_height=sorted(end-start for start,end in bands)[min(len(bands)-1,int(len(bands)*.7))]
        merged=[]
        for start,end in bands:
            if merged and start-merged[-1][1]<=max(4,line_height*.35) and end-merged[-1][0]<=line_height*2.5:
                merged[-1][1]=end
            else:merged.append([start,end])
        bands=merged
    dark = sum(rows)
    if dark < 12 or dark > width*height*.8:
        raise InvalidInput('This crop needs visible dark handwriting on a light background.')
    runs = []
    for y in range(0, height, max(1, height//80)):
        run = 0
        for x in range(width):
            if pixels[y*width+x] < 155:
                run += 1
            elif run:
                if run < 20:
                    runs.append(run)
                run = 0
    stroke_width = statistics.median(runs) if runs else 2
    ink_height = statistics.median([end-start for start,end in bands]) if bands else height
    style = {**DEFAULT_STYLE, 'width': max(0.78, min(2.4, stroke_width / max(ink_height/18, 1) * 0.82))}
    return pixels, width, height, bands, style


def analyze_style_metrics(pixels, width, height, bands, kind, vector_hints=None):
    """Infer personal slant, baseline drift, micro-tremor, and corner overshoot from a crop."""
    dynamics = DEFAULT_DYNAMICS.copy()
    layout_updates = {}
    slant = DEFAULT_STYLE['slant']

    # 1. Estimate slant angle via vertical projection sharpness across candidate shears
    if bands and kind in ('text', 'symbol'):
        sample_bands = bands[:4]
        best_score = -1.0
        for shear in (-0.32, -0.24, -0.16, -0.08, 0.0, 0.08, 0.16, 0.24, 0.32):
            bins = {}
            for y0, y1 in sample_bands:
                mid_y = (y0 + y1) * 0.5
                for y in range(y0, y1, max(1, (y1 - y0) // 18)):
                    row_off = y * width
                    shift = shear * (y - mid_y)
                    for x in range(0, width, max(1, width // 180)):
                        if pixels[row_off + x] < 155:
                            bx = round(x + shift)
                            bins[bx] = bins.get(bx, 0) + 1
            score = sum(c * c for c in bins.values())
            if score > best_score:
                best_score = score
                slant = shear

    # 2. Estimate baseline drift from chunked vertical centroids along text bands
    drifts = []
    for y0, y1 in bands[:6]:
        band_h = y1 - y0
        if band_h < 10:
            continue
        chunk_w = max(8, width // 8)
        centroids = []
        for cx in range(0, width, chunk_w):
            ys = [y for y in range(y0, y1) for x in range(cx, min(width, cx + chunk_w), 2) if pixels[y * width + x] < 155]
            if len(ys) >= 4:
                centroids.append(statistics.median(ys))
        if len(centroids) >= 3:
            drifts.append(statistics.pstdev(centroids) / max(1.0, band_h))
    if drifts:
        dynamics['baseline_drift'] = max(0.05, min(1.0, statistics.mean(drifts) * 2.5))

    # 3. Extract tremor / overshoot from Flexcil PDF vector hints when supplied
    if isinstance(vector_hints, list) and vector_hints:
        pseudo_strokes = []
        for stroke in vector_hints[:200]:
            if not isinstance(stroke, list) or len(stroke) < 2:
                continue
            pts = []
            for idx, pt in enumerate(stroke[:2000]):
                if isinstance(pt, dict) and isinstance(pt.get('x'), (int, float)) and isinstance(pt.get('y'), (int, float)):
                    pts.append({'x': float(pt['x']), 'y': float(pt['y']), 'p': 0.5, 't': float(idx * 10)})
            if len(pts) >= 2:
                pseudo_strokes.append(pts)
        if pseudo_strokes:
            seqs = [strokes_to_relative_steps([s]) for s in pseudo_strokes]
            measured = extract_hand_perturbation_profile(seqs)
            dynamics['micro_tremor_rad'] = max(0.015, min(0.35, measured['micro_tremor_rad']))
            if kind == 'drawing':
                layout_updates['overshoot'] = max(0.4, min(3.5, 0.8 + measured['micro_tremor_rad'] * 12.0))

    return slant, dynamics, layout_updates


def _blend_dict(existing, defaults, updates, count):
    merged = {**defaults, **(existing or {})}
    for key, value in updates.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            merged[key] = (merged.get(key, value) * count + value) / (count + 1)
        else:
            merged[key] = value
    return merged


def new_profile(store, name):
    now = int(time.time()*1000)
    profile = {'id': store.new_id(), 'name': text(name, 100).strip() or 'My handwriting',
               'revision': 1, 'createdAt': now, 'updatedAt': now, 'references': [],
               'style': DEFAULT_STYLE.copy(), 'dynamics': DEFAULT_DYNAMICS.copy(),
               'layoutStyle': DEFAULT_LAYOUT_STYLE.copy(),
               'motionSource': 'inferred', 'symbols': {}}
    store.put('profiles', profile)
    return profile


def update_profile_settings(store, key, payload):
    with store.lock:
        profile = store.get('profiles', key)
        if 'name' in payload:
            profile['name'] = text(payload.get('name', profile['name']), 100).strip() or profile['name']
        if isinstance(payload.get('style'), dict):
            limits = {'height': (8, 48), 'slant': (-1, 1), 'spacing': (0, 50), 'width': (.1, 10),
                      'variation': (0, 5), 'pressure': (0, 1), 'speed': (.01, 2)}
            style = {**DEFAULT_STYLE, **profile.get('style', {})}
            for k, (low, high) in limits.items():
                if k in payload['style']:
                    style[k] = float(number(payload['style'][k], low, high, f'Style {k}'))
            profile['style'] = style
        if isinstance(payload.get('layoutStyle'), dict):
            layout = {**DEFAULT_LAYOUT_STYLE, **profile.get('layoutStyle', {})}
            num_limits = {'margin_jitter': (0, 20), 'line_spacing_jitter': (0, 12), 'overshoot': (0, 5), 'corner_roundness': (0, 1)}
            for k, (low, high) in num_limits.items():
                if k in payload['layoutStyle']:
                    layout[k] = float(number(payload['layoutStyle'][k], low, high, f'Layout {k}'))
            if 'tree_orientation' in payload['layoutStyle']:
                val = payload['layoutStyle']['tree_orientation']
                if val not in ('top-down', 'left-right'):
                    raise InvalidInput('Choose top-down or left-right tree orientation.')
                layout['tree_orientation'] = val
            if 'tree_node_shape' in payload['layoutStyle']:
                val = payload['layoutStyle']['tree_node_shape']
                if val not in ('none', 'underline', 'box', 'pill', 'circle'):
                    raise InvalidInput('Choose a valid tree node shape.')
                layout['tree_node_shape'] = val
            if 'table_borders' in payload['layoutStyle']:
                val = payload['layoutStyle']['table_borders']
                if val not in ('open', 'full', 'horizontal', 'minimal'):
                    raise InvalidInput('Choose a valid table border style.')
                layout['table_borders'] = val
            profile['layoutStyle'] = layout
        profile['updatedAt'] = int(time.time()*1000)
        store.put('profiles', profile)
        return profile


def add_reference(store, key, payload):
    with store.lock:
        profile = store.get('profiles', key)
        if len(profile['references']) >= 100:
            raise InvalidInput('This profile already has 100 references. Start another profile.')
        original, media = decode_data(payload.get('original'))
        preview, preview_media = decode_data(payload.get('preview'), 8_000_000)
        if preview_media!='image/png':raise InvalidInput('Prepare the reference preview as a PNG image.')
        pixels, width, height, bands, style = prepare(payload)
        label = text(payload.get('label', ''), 100).strip()
        kind = payload.get('kind', 'text')
        if kind not in ('text', 'symbol', 'drawing'):
            raise InvalidInput('Choose text, symbol, or drawing as the reference type.')
        slant, dynamics_updates, layout_updates = analyze_style_metrics(
            pixels, width, height, bands, kind, payload.get('vectorHints'))
        style['slant'] = slant
        ref_id = store.new_id()
        directory = store.root / 'profiles' / key / ref_id
        reference = {'id': ref_id, 'name': text(payload.get('name', 'Reference'), 200), 'kind': kind,
                     'label': label, 'width': width, 'height': height, 'bands': bands,
                     'sha256': hashlib.sha256(original).hexdigest(), 'mime': media,
                     'createdAt': int(time.time()*1000), 'motionSource': 'inferred'}
        recorded = payload.get('strokes')
        normalized = None
        if recorded is not None:
            if not isinstance(recorded, list) or not 1 <= len(recorded) <= 200:
                raise InvalidInput('Record between 1 and 200 strokes.')
            points = []
            normalized = []
            for stroke in recorded:
                if not isinstance(stroke, list) or not 1 <= len(stroke) <= 10000:
                    raise InvalidInput('A recorded stroke needs between 1 and 10,000 samples.')
                previous_t = -math.inf
                checked = []
                for point in stroke:
                    value = {'x': number(point.get('x'), 0, width), 'y': number(point.get('y'), 0, height),
                             'p': number(point.get('p'), 0, 1), 't': number(point.get('t'), 0, 1e15)}
                    if value['t'] < previous_t:
                        raise InvalidInput('Recorded sample times must increase.')
                    previous_t = value['t']
                    checked.append(value)
                normalized.append(checked)
                points.extend(checked)
                if len(points)>100000:raise InvalidInput('Split a long recording into samples below 100,000 points.')
            reference['motionSource'] = 'recorded'
            reference['pressureSource'] = 'measured' if payload.get('pressureSource')=='measured' else 'estimated'
            profile['motionSource'] = 'recorded'
            style['pressure'] = statistics.mean(p['p'] for p in points)
            durations = [s[-1]['t']-s[0]['t'] for s in normalized if len(s)>1]
            distances = [sum(math.hypot(b['x']-a['x'], b['y']-a['y']) for a,b in zip(s,s[1:])) for s in normalized if len(s)>1]
            if sum(durations) > 0:
                style['speed'] = max(.02, min(.5, sum(distances)/sum(durations)))
            dyn = extract_hand_perturbation_profile([strokes_to_relative_steps(normalized)])
            dynamics_updates.update(dyn)
            if label:
                profile['symbols'].setdefault(label, []).append(ref_id)
        elif kind == 'symbol' and label:
            profile['symbols'].setdefault(label, []).append(ref_id)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'original').write_bytes(original)
        (directory / 'preview.png').write_bytes(preview)
        (directory / 'gray.bin').write_bytes(pixels)
        if normalized is not None:store.write(directory / 'strokes.json', normalized)
        count = len(profile['references'])
        profile['style'] = {k: (profile['style'].get(k, v)*count+v)/(count+1) for k,v in style.items()}
        profile['dynamics'] = _blend_dict(profile.get('dynamics'), DEFAULT_DYNAMICS, dynamics_updates, count)
        profile['layoutStyle'] = _blend_dict(profile.get('layoutStyle'), DEFAULT_LAYOUT_STYLE, layout_updates, count)
        profile['references'].append(reference)
        profile['revision'] += 1
        profile['updatedAt'] = int(time.time()*1000)
        store.put('profiles', profile)
        return profile


def add_batch_references(store, key, payload):
    """Auto-slice a multi-line page image or Flexcil PDF page into separate text line references."""
    with store.lock:
        profile = store.get('profiles', key)
        available_slots = 100 - len(profile['references'])
        if available_slots <= 0:
            raise InvalidInput('This profile already has 100 references. Start another profile.')
        original, media = decode_data(payload.get('original'))
        decode_data(payload.get('preview'), 8_000_000)
        pixels, width, height, bands, base_style = prepare({**payload, 'kind': 'text'})
        valid_bands = [(y0, y1) for y0, y1 in bands if y1 - y0 >= 8][:min(24, available_slots)]
        if not valid_bands:
            raise InvalidInput('No readable handwriting lines were detected on this page.')

        base_name = text(payload.get('name', 'Page'), 170).strip() or 'Page'
        slant, dynamics_updates, layout_updates = analyze_style_metrics(
            pixels, width, height, valid_bands, 'text', payload.get('vectorHints'))
        base_style['slant'] = slant

        added = 0
        for idx, (y0, y1) in enumerate(valid_bands, start=1):
            cy0 = max(0, y0 - 4)
            cy1 = min(height, y1 + 4)
            ch = cy1 - cy0
            xs = [x for y in range(cy0, cy1) for x in range(width) if pixels[y * width + x] < 155]
            if len(xs) < 12:
                continue
            cx0 = max(0, min(xs) - 8)
            cx1 = min(width, max(xs) + 9)
            cw = cx1 - cx0
            if cw < 8 or ch < 8:
                continue
            line_pixels = bytearray()
            for y in range(cy0, cy1):
                line_pixels.extend(pixels[y * width + cx0:y * width + cx1])
            line_png = encode_gray_png(line_pixels, cw, ch)
            ref_id = store.new_id()
            directory = store.root / 'profiles' / key / ref_id
            directory.mkdir(parents=True, exist_ok=True)
            (directory / 'original').write_bytes(original if idx == 1 else line_png)
            (directory / 'preview.png').write_bytes(line_png)
            (directory / 'gray.bin').write_bytes(line_pixels)
            reference = {
                'id': ref_id,
                'name': f'{base_name} · line {idx}',
                'kind': 'text',
                'label': '',
                'width': cw,
                'height': ch,
                'bands': [[max(0, y0 - cy0), min(ch, y1 - cy0)]],
                'sha256': hashlib.sha256(line_png).hexdigest(),
                'mime': media if idx == 1 else 'image/png',
                'createdAt': int(time.time()*1000),
                'motionSource': 'inferred',
            }
            profile['references'].append(reference)
            added += 1

        if not added:
            raise InvalidInput('No readable handwriting lines were detected on this page.')

        count = len(profile['references']) - added
        profile['style'] = {k: (profile['style'].get(k, v)*count + v*added)/(count + added) for k, v in base_style.items()}
        profile['dynamics'] = _blend_dict(profile.get('dynamics'), DEFAULT_DYNAMICS, dynamics_updates, count)
        profile['layoutStyle'] = _blend_dict(profile.get('layoutStyle'), DEFAULT_LAYOUT_STYLE, layout_updates, count)
        profile['revision'] += 1
        profile['updatedAt'] = int(time.time()*1000)
        store.put('profiles', profile)
        return profile


def image_lines(store, profile):
    """Clean grayscale line crops for the checkpoint's image-conditioned style encoder."""
    from PIL import Image
    references = [r for r in profile['references'] if r['kind'] == 'text']
    if not references:
        raise InvalidInput('Add a readable text reference to teach the handwriting engine your style.')
    images = []
    for reference in references[-12:]:
        raw = (store.root / 'profiles' / profile['id'] / reference['id'] / 'gray.bin').read_bytes()
        image = Image.frombytes('L', (reference['width'], reference['height']), raw)
        bands=reference['bands']
        if len(bands)>6:bands=[bands[round(i*(len(bands)-1)/5)] for i in range(6)]
        for start, end in bands:
            if end-start < 8:
                continue
            crop = image.crop((0, max(0,start-2), image.width, min(image.height,end+2)))
            box = crop.point(lambda p: 255 if p < 155 else 0).getbbox()
            if box:
                crop = crop.crop(box)
                resized=crop.resize((max(1,round(crop.width*96/crop.height)),96),Image.Resampling.BILINEAR)
                # Keep letter proportions. Long lines contribute several crops instead of being squeezed.
                positions=[0] if resized.width<=2048 else [0,(resized.width-2048)//2,resized.width-2048]
                for left in positions:
                    sample=resized.crop((left,0,min(resized.width,left+2048),96))
                    target_width=min(2048,math.ceil(max(96,sample.width)/32)*32)
                    canvas=Image.new('L',(target_width,96),255)
                    canvas.paste(sample)
                    images.append(canvas)
    if not images:
        raise InvalidInput('Crop a complete handwritten line with enough detail for style learning.')
    return images
