import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import time
import zipfile

from .schema import InvalidInput, identifier, number, text
from .references import decode_data


def export_profile(store,key):
    profile=store.get('profiles',key)
    files={}
    for ref in profile['references']:
        directory=store.root/'profiles'/key/ref['id']
        for name in ('original','preview.png','gray.bin','strokes.json'):
            path=directory/name
            if path.is_file():files[f'{ref["id"]}/{name}']=path.read_bytes()
    manifest={'format':'natural-handwriting-profile','version':1,'profile':profile,
              'files':{key:hashlib.sha256(value).hexdigest() for key,value in files.items()}}
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False))
        for name,value in files.items():archive.writestr(name,value)
    return buffer.getvalue()


def import_profile(store,encoded):
    if not isinstance(encoded,str) or len(encoded)>170_000_000:
        raise InvalidInput('Choose a profile backup below 120 MB.')
    try:
        raw=base64.b64decode(encoded,validate=True)
        archive=zipfile.ZipFile(io.BytesIO(raw))
        entries=archive.infolist()
        if len(entries)>401 or sum(x.file_size for x in entries)>256_000_000:
            raise InvalidInput('The profile archive expands beyond its allowed size.')
        if len({entry.filename for entry in entries})!=len(entries):
            raise InvalidInput('The profile archive has duplicate files.')
        manifest_info=archive.getinfo('manifest.json')
        if manifest_info.file_size>2_000_000:raise InvalidInput('The profile manifest is too large.')
        manifest=json.loads(archive.read(manifest_info))
        if manifest.get('format')!='natural-handwriting-profile' or manifest.get('version')!=1:
            raise InvalidInput('This is not a supported handwriting profile backup.')
        profile=manifest['profile']
        text(profile['name'],100)
        references=profile['references']
        if not isinstance(references,list) or len(references)>100:raise InvalidInput('Invalid reference list.')
        allowed={}
        ids=set()
        for ref in references:
            rid=identifier(ref['id'])
            if rid in ids:raise InvalidInput('Duplicate reference identifiers.')
            ids.add(rid)
            w=int(number(ref['width'],8,2048));h=int(number(ref['height'],8,2048))
            if w*h>3_000_000:raise InvalidInput('Reference dimensions are too large.')
            if ref['kind'] not in ('text','symbol','drawing'):raise InvalidInput('Invalid reference type.')
            if ref.get('mime') not in ('image/png','image/jpeg','image/webp'):raise InvalidInput('Invalid reference image format.')
            if ref.get('motionSource') not in ('inferred','recorded'):raise InvalidInput('Invalid reference motion source.')
            text(ref.get('label',''),100);text(ref.get('name',''),200)
            for band in ref['bands']:
                if len(band)!=2 or not 0<=band[0]<band[1]<=h:raise InvalidInput('Invalid text line crop.')
            for name in ('original','preview.png','gray.bin','strokes.json'):
                key=f'{rid}/{name}'
                if key not in manifest['files']:
                    if name=='strokes.json' and ref['motionSource']!='recorded':continue
                    raise InvalidInput('A reference file is missing.')
                info=archive.getinfo(key)
                if info.file_size>24_000_000:raise InvalidInput('An archived reference is too large.')
                value=archive.read(info)
                if hashlib.sha256(value).hexdigest()!=manifest['files'][key]:raise InvalidInput('A reference checksum did not match.')
                if name=='gray.bin' and len(value)!=w*h:raise InvalidInput('A reference bitmap is damaged.')
                if name in ('original','preview.png'):
                    mime=ref['mime'] if name=='original' else 'image/png'
                    decode_data(f'data:{mime};base64,'+base64.b64encode(value).decode())
                if name=='strokes.json':
                    strokes=json.loads(value)
                    if not isinstance(strokes,list) or not 1<=len(strokes)<=200:raise InvalidInput('Invalid recorded strokes.')
                    if sum(len(stroke) for stroke in strokes)>100000:raise InvalidInput('Too many recorded samples.')
                    for stroke in strokes:
                        if not isinstance(stroke,list) or not 1<=len(stroke)<=10000:raise InvalidInput('Invalid recorded samples.')
                        previous_t=-1
                        for p in stroke:
                            number(p['x'],0,w);number(p['y'],0,h);number(p['p'],0,1);number(p['t'],0,1e15)
                            if p['t']<previous_t:raise InvalidInput('Recorded sample times must increase.')
                            previous_t=p['t']
                allowed[key]=value
        if set(archive.namelist())!={'manifest.json',*allowed} or set(manifest['files'])!=set(allowed):
            raise InvalidInput('The profile archive contains unrecognized files.')
        for label,variants in profile.get('symbols',{}).items():
            text(label,100)
            if not isinstance(variants,list) or any(x not in ids for x in variants):raise InvalidInput('Invalid symbol reference.')
        limits={'height':(8,48),'slant':(-1,1),'spacing':(0,50),'width':(.1,10),'variation':(0,5),'pressure':(0,1),'speed':(.01,2)}
        for key,(low,high) in limits.items():number(profile['style'][key],low,high)
        if isinstance(profile.get('dynamics'),dict):
            dyn_limits={'mean_pressure':(0,1),'pressure_std':(0,1),'median_speed':(.005,5),'micro_tremor_rad':(0,2),'baseline_drift':(0,5),'slant_std':(0,2)}
            for key,(low,high) in dyn_limits.items():
                if key in profile['dynamics']:number(profile['dynamics'][key],low,high)
        if isinstance(profile.get('layoutStyle'),dict):
            lay_limits={'margin_jitter':(0,30),'line_spacing_jitter':(0,20),'overshoot':(0,10),'corner_roundness':(0,1)}
            for key,(low,high) in lay_limits.items():
                if key in profile['layoutStyle']:number(profile['layoutStyle'][key],low,high)
            if 'tree_orientation' in profile['layoutStyle'] and profile['layoutStyle']['tree_orientation'] not in ('top-down','left-right'):
                raise InvalidInput('Invalid tree orientation.')
            if 'tree_node_shape' in profile['layoutStyle'] and profile['layoutStyle']['tree_node_shape'] not in ('none','underline','box','pill','circle'):
                raise InvalidInput('Invalid tree node shape.')
            if 'table_borders' in profile['layoutStyle'] and profile['layoutStyle']['table_borders'] not in ('open','full','horizontal','minimal'):
                raise InvalidInput('Invalid table border style.')
        if profile.get('motionSource') not in ('inferred','recorded'):raise InvalidInput('Invalid motion source.')
    except (KeyError,ValueError,TypeError,zipfile.BadZipFile) as error:
        if isinstance(error,InvalidInput):raise
        raise InvalidInput('The profile backup is damaged or incomplete.') from error
    new_id=store.new_id()
    staging=store.root/'profiles'/f'.pending-{new_id}'
    target=store.root/'profiles'/new_id
    try:
        staging.mkdir()
        for name,value in allowed.items():
            path=staging/name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(value)
        profile['id']=new_id
        profile['name']=(profile['name']+' (restored)')[:100]
        profile['updatedAt']=int(time.time()*1000)
        profile['revision']=int(number(profile.get('revision',1),1,1e9))
        store.write(staging/'document.json',profile)
        os.replace(staging,target)
    finally:
        if staging.exists() and staging.resolve().is_relative_to((store.root/'profiles').resolve()):shutil.rmtree(staging)
    return profile
