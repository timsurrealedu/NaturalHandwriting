"""CPU numerical parity with the unmodified, pinned upstream TensorFlow writer.

This is a release gate, not a substitute for inspecting results in the user's style.
It checks encoder, masked attention, pen lifts, and three reverse diffusion steps.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
from backend.storage import data_root
from scripts.download_models import git_sha,sha256,WRITER_GIT_SHA,REVISION

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--directory',type=Path)
    args=parser.parse_args();directory=args.directory or data_root()/'models'
    import numpy as np
    import tensorflow as tf
    import torch
    from backend.neural import CHARS,load_writer,load_image_encoder
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    tf.config.set_visible_devices([],'GPU')
    if git_sha(directory/'model_weights.h5')!=WRITER_GIT_SHA:raise ValueError('Writer checkpoint does not match the pinned upstream revision.')
    spec=importlib.util.spec_from_file_location('upstream_nn',ROOT/'third_party'/'luhman'/'nn.py')
    upstream=importlib.util.module_from_spec(spec);spec.loader.exec_module(upstream)
    tf.keras.backend.clear_session()
    original=upstream.DiffusionWriter(num_layers=2)
    rng=np.random.default_rng(731)
    styles=rng.normal(size=(1,4,1280)).astype('float32')
    tokens=np.array([[CHARS.index(c)+2 for c in 'hello']+[1,1,0,0]],dtype='int32')
    x=rng.normal(size=(1,104,2)).astype('float32');sigma=np.array([[[.7]]],dtype='float32')
    original(x,tokens,sigma,styles,training=False)
    original.load_weights(str(directory/'model_weights.h5'))
    writer=load_writer(directory/'model_weights.h5')
    encoder=load_image_encoder(directory/'mobilenet_v2.h5')
    errors={}
    def equal(name,a,b,atol=2e-4):
        a,b=np.asarray(a),np.asarray(b)
        if a.shape!=b.shape:raise AssertionError(f'{name}: shape {a.shape} != {b.shape}')
        errors[name]=float(np.max(np.abs(a-b)))
        np.testing.assert_allclose(a,b,rtol=2e-4,atol=atol,err_msg=name)
    with torch.inference_mode():
        for width in (96,384,960):
            image_model=tf.keras.applications.MobileNetV2(include_top=False,weights=str(directory/'mobilenet_v2.h5'),input_shape=(96,width,3))
            pixels=rng.integers(0,256,size=(1,96,width,1)).astype('float32')
            expected=tf.squeeze(tf.nn.avg_pool2d(image_model(tf.repeat(pixels/127.5-1,3,-1),training=False),3,3,'VALID'),1).numpy()
            actual=encoder(torch.from_numpy(pixels.transpose(0,3,1,2))).numpy()
            equal(f'encoder-{width}',expected,actual)
        for label,length,noise in (('masked',104,.7),('longer',256,.03)):
            value=rng.normal(size=(1,length,2)).astype('float32');level=np.array([[[noise]]],dtype='float32')
            expected=original(value,tokens,level,styles,training=False)
            actual=writer(torch.from_numpy(value),torch.from_numpy(tokens).long(),torch.from_numpy(level),torch.from_numpy(styles))
            for name,a,b in zip(('noise','lifts','attention'),expected,actual):equal(f'{label}-{name}',a.numpy(),b.numpy())
        tf_value=tf.constant(x);pt_value=torch.from_numpy(x.copy())
        for step,(beta,alpha,following) in enumerate(((.22,.04,.08),(.08,.7,.8),(.02001,.98,1.))):
            common=rng.normal(size=x.shape).astype('float32');level=np.array([[[alpha**.5]]],dtype='float32')
            predicted=original(tf_value,tokens,level,styles,training=False)[0]
            predicted_pt=writer(pt_value,torch.from_numpy(tokens).long(),torch.from_numpy(level),torch.from_numpy(styles))[0]
            tf_value=(tf_value-tf.sqrt(1-alpha)*predicted)/tf.sqrt(1-beta)+tf.constant(common)*tf.sqrt(1-following)
            pt_value=(pt_value-(1-alpha)**.5*predicted_pt)/(1-beta)**.5+torch.from_numpy(common)*(1-following)**.5
            equal(f'diffusion-step-{step}',tf_value.numpy(),pt_value.numpy(),atol=5e-4)
    report={'passed':True,'revision':REVISION,'implementation':sha256(ROOT/'backend'/'neural.py'),
            'writer':sha256(directory/'model_weights.h5'),'encoder':sha256(directory/'mobilenet_v2.h5'),
            'torch':torch.__version__,'tensorflow':tf.__version__,'maximumAbsoluteErrors':errors}
    path=directory/'verification.json';temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(report,indent=2));os.replace(temporary,path)
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    try:main()
    except ImportError as error:print(f'Install requirements-verification.txt in the Python 3.11 environment: {error}',file=sys.stderr);sys.exit(1)
