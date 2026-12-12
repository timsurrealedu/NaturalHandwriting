"""Download original weights atomically; never replace a good file with a partial one."""
import argparse
import base64
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from backend.storage import data_root

REVISION='26a2dc33648b26b49eb1d11af118e0dc71fa8698'
WRITER_URL=f'https://raw.githubusercontent.com/tcl9876/Diffusion-Handwriting-Generation/{REVISION}/weights/model_weights.h5'
WRITER_GIT_SHA='a66b064824cc42dd44a7a16c2bbfd78d0c3effad'
WRITER_SIZE=40542696
ENCODER_URL='https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_96_no_top.h5'

def git_sha(path):
    digest=hashlib.sha1(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as source:
        for chunk in iter(lambda:source.read(1_048_576),b''):digest.update(chunk)
    return digest.hexdigest()

def sha256(path):
    with path.open('rb') as source:return hashlib.file_digest(source,'sha256').hexdigest()

def download(url,target,check=None):
    if target.exists() and check and check(target):
        print(f'{target.name}: already verified',flush=True);return
    temporary=target.with_suffix('.download')
    print(f'Downloading {target.name}',flush=True)
    try:
        req=urllib.request.Request(url,headers={'User-Agent':'NaturalHandwriting/0.1'})
        md5=hashlib.md5();amount=0;reported=time.monotonic()
        with urllib.request.urlopen(req,timeout=120) as response,temporary.open('wb') as output:
            size=int(response.headers.get('Content-Length','0'))
            hashes=response.headers.get('x-goog-hash','')
            expected_md5=next((part.strip()[4:] for part in hashes.split(',') if part.strip().startswith('md5=')),None)
            while chunk:=response.read(1_048_576):
                amount+=len(chunk)
                if amount>100_000_000:raise ValueError('Model exceeded its expected size.')
                output.write(chunk);md5.update(chunk)
                if time.monotonic()-reported>2:
                    print(f'  {amount/1_000_000:.1f} MB'+(f' / {size/1_000_000:.1f} MB' if size else ''),flush=True);reported=time.monotonic()
            output.flush();os.fsync(output.fileno())
        if size and amount!=size:raise ValueError('The download was incomplete.')
        if temporary.read_bytes()[:8]!=b'\x89HDF\r\n\x1a\n':raise ValueError('This download is not an HDF5 model.')
        if expected_md5 and base64.b64encode(md5.digest()).decode()!=expected_md5:raise ValueError('The server checksum did not match.')
        if check and not check(temporary):raise ValueError('The original checkpoint checksum did not match.')
        os.replace(temporary,target)
        print(f'{target.name}: verified and saved',flush=True)
    finally:
        if temporary.exists():temporary.unlink()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--directory',type=Path)
    args=parser.parse_args();directory=(args.directory or data_root()/'models').resolve();directory.mkdir(parents=True,exist_ok=True)
    manifest_path=directory/'downloads.json'
    try:old=json.loads(manifest_path.read_text())
    except (OSError,ValueError):old={}
    download(WRITER_URL,directory/'model_weights.h5',lambda path:path.stat().st_size==WRITER_SIZE and git_sha(path)==WRITER_GIT_SHA)
    encoder=directory/'mobilenet_v2.h5'
    encoder_check=(lambda path:old.get('mobilenet_v2.h5')==sha256(path)) if old.get('mobilenet_v2.h5') else None
    download(ENCODER_URL,encoder,encoder_check)
    manifest={'revision':REVISION,**{name:sha256(directory/name) for name in ('model_weights.h5','mobilenet_v2.h5')}}
    temporary=manifest_path.with_suffix('.tmp');temporary.write_text(json.dumps(manifest,indent=2));os.replace(temporary,manifest_path)
    print(f'Weights saved in {directory}',flush=True)

if __name__=='__main__':
    try:main()
    except (OSError,ValueError) as error:print(f'Model setup failed: {error}',file=sys.stderr);sys.exit(1)
