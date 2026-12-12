"""Shared service logic for FastAPI and the dependency-free local launch adapter."""
import base64
import io
import json
import mimetypes
import os
import re
import secrets
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from urllib.parse import unquote,quote

from . import backups,composer,references
from .colab_export import export_profile_for_colab
from .generation import Jobs,slate_document
from .neural import available
from .personal_pen import PersonalStrokePen, personal_checkpoint_path
from .schema import InvalidInput,identifier,text
from .storage import Store

ROOT=Path(__file__).resolve().parent.parent


class Service:
    def __init__(self,store=None):
        self.store=store or Store()
        self.model_lock=threading.RLock()
        self.jobs=Jobs(self.store,self.model_lock)
        self.token=secrets.token_urlsafe(32)
        self.pair_code=None
        self.pair_expires=0
        self.lan=False
        self.failed_pairings={}

    def dispatch(self,method,path,body):
        parts=[unquote(p) for p in path.split('/') if p]
        def reply(value,status=200):return status,'application/json',json.dumps(value,ensure_ascii=False,allow_nan=False).encode(),{}
        def download(data,mime,name):
            safe=re.sub(r'[^\w .()-]','-',name).strip('. ')[:150] or 'Notebook'
            fallback=safe.encode('ascii','replace').decode().replace('?','-')
            return 200,mime,data,{'Content-Disposition':f'attachment; filename="{fallback}"; filename*=UTF-8\'\'{quote(safe)}'}
        if parts==['api','health'] and method=='GET':
            state=available(self.store.root/'models')
            return reply({'handwriting':{**state,'ready':all(state.values())},'chat':composer.status(),'lan':self.lan,
                          'modelRevision':'luhman-26a2dc3-pytorch-v1'})
        if parts==['api','profiles']:
            if method=='GET':return reply(self.store.list('profiles'))
            if method=='POST':return reply(references.new_profile(self.store,body.get('name','My handwriting')),201)
        if parts==['api','profiles','import'] and method=='POST':return reply(backups.import_profile(self.store,body.get('data')),201)
        if len(parts)>=3 and parts[:2]==['api','profiles']:
            key=identifier(parts[2])
            if len(parts)==3 and method=='GET':return reply(self.store.get('profiles',key))
            if len(parts)==3 and method=='PATCH':
                return reply(references.update_profile_settings(self.store,key,body))
            if parts[3:]==['backup'] and method=='GET':
                return download(backups.export_profile(self.store,key),'application/zip',self.store.get('profiles',key)['name']+'.nhprofile')
            if parts[3:]==['colab-bundle'] and method=='GET':
                profile=self.store.get('profiles',key)
                with tempfile.TemporaryDirectory() as tmp:
                    export_profile_for_colab(self.store,key,tmp)
                    buf=io.BytesIO()
                    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as zf:
                        base=Path(tmp)
                        for path in sorted(base.rglob('*')):
                            if path.is_file():
                                zf.write(path,path.relative_to(base).as_posix())
                    return download(buf.getvalue(),'application/zip',profile['name']+'-colab-bundle.zip')
            if parts[3:]==['checkpoint'] and method=='POST':
                self.store.get('profiles',key)
                encoded=body.get('data','')
                if not isinstance(encoded,str) or len(encoded)>90_000_000:
                    raise InvalidInput('Upload a Colab checkpoint (.pt) below 64 MB.')
                try:
                    raw=base64.b64decode(encoded,validate=True)
                except ValueError:
                    raise InvalidInput('Could not decode the uploaded checkpoint.') from None
                if not raw or len(raw)>64_000_000:
                    raise InvalidInput('Upload a Colab checkpoint (.pt) below 64 MB.')
                target=personal_checkpoint_path(self.store.root/'models',key)
                target.parent.mkdir(parents=True,exist_ok=True)
                tmp_path=target.with_suffix('.tmp')
                tmp_path.write_bytes(raw)
                try:
                    PersonalStrokePen(tmp_path)
                    os.replace(tmp_path,target)
                except Exception as error:
                    tmp_path.unlink(missing_ok=True)
                    raise InvalidInput('The uploaded file is not a valid personal stroke checkpoint.') from error
                return reply({'saved':True,'profileId':key})
            if parts[3:]==['references'] and method=='POST':return reply(references.add_reference(self.store,key,body),201)
            if parts[3:]==['references','batch'] and method=='POST':return reply(references.add_batch_references(self.store,key,body),201)
            if len(parts)==6 and parts[3]=='references' and parts[5] in ('preview','original') and method=='GET':
                reference_id=identifier(parts[4])
                profile=self.store.get('profiles',key)
                ref=next((r for r in profile['references'] if r['id']==reference_id),None)
                if ref is None:raise FileNotFoundError('This reference could not be found.')
                filename='preview.png' if parts[5]=='preview' else 'original'
                return 200,'image/png' if filename=='preview.png' else ref['mime'],(self.store.root/'profiles'/key/reference_id/filename).read_bytes(),{}
        if parts==['api','compose'] and method=='POST':
            with self.model_lock:return reply(composer.compose(body))
        if parts==['api','annotate'] and method=='POST':
            with self.model_lock:return reply(composer.annotate(body))
        if parts==['api','plot-preview'] and method=='POST':
            from .plots import plot_segments
            from .schema import page_spec
            spec=page_spec({'title':'Plot','blocks':[body]},layout_required=False)
            return reply(plot_segments(spec['blocks'][0]))
        if parts==['api','jobs'] and method=='POST':return reply(self.jobs.start(body),202)
        if len(parts)>=3 and parts[:2]==['api','jobs']:
            key=identifier(parts[2])
            if len(parts)==3 and method=='GET':return reply(self.jobs.status(key))
            if parts[3:]==['cancel'] and method=='POST':return reply(self.jobs.cancel(key))
        if parts==['api','notebooks'] and method=='GET':
            return reply([{k:document[k] for k in ('id','title','updatedAt','revision')}|{'pageCount':len(document['pages'])} for document in self.store.list('notebooks')])
        if len(parts)>=3 and parts[:2]==['api','notebooks']:
            document=self.store.get('notebooks',parts[2])
            if len(parts)==3 and method=='GET':return reply(document)
            if parts[3:]==['slate'] and method=='GET':return download(json.dumps(slate_document(document),ensure_ascii=False).encode(),'application/json',document['title']+'.slate-notebook')
            if parts[3:]==['source'] and method=='GET':return download(json.dumps(document,ensure_ascii=False).encode(),'application/json',document['title']+'.nhnotebook')
        if parts==['api','pairing'] and method=='POST':
            self.pair_code=f'{secrets.randbelow(1_000_000):06d}'
            self.pair_expires=time.time()+300
            return reply({'code':self.pair_code,'expiresAt':self.pair_expires,'lan':self.lan})
        raise FileNotFoundError('This endpoint could not be found.')

    def static(self,path):
        directory=ROOT/'dist'
        target=(directory/unquote(path).lstrip('/')).resolve()
        if not target.is_relative_to(directory.resolve()):raise InvalidInput('Invalid file path.')
        if not target.is_file():target=directory/'index.html'
        if not target.is_file():raise FileNotFoundError('Build the browser app with npm run build before starting the service.')
        return 200,mimetypes.guess_type(str(target))[0] or 'application/octet-stream',target.read_bytes(),{}

    def pair(self,code,peer,local=False):
        if local:return self.token
        attempts,last=self.failed_pairings.get(peer,(0,0))
        if time.time()-last>300:attempts=0
        if attempts>=10:raise InvalidInput('Too many pairing attempts. Wait five minutes before trying again.')
        if self.pair_code is None or time.time()>self.pair_expires or not secrets.compare_digest(str(code),self.pair_code):
            self.failed_pairings[peer]=(attempts+1,time.time())
            raise InvalidInput('The pairing code is invalid or expired. Create a new code on the computer.')
        self.pair_code=None
        return self.token
