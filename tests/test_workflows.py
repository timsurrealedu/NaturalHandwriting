import base64
import copy
import io
import json
import math
import random
import tempfile
import threading
import time
import unittest
import uuid
import zipfile
from pathlib import Path

from backend import backups,composer,marks,references
from backend.generation import Builder,Jobs,slate_document
from backend.neural import EngineUnavailable
from backend.neural import available
from backend.plots import expression,plot_segments
from backend.schema import InvalidInput,page_spec
from backend.server import handle
from backend.service import Service
from backend.storage import Store

ROOT=Path(__file__).resolve().parent
FIXTURE=json.loads((ROOT/'fixtures'/'reference.json').read_text())

def graph_spec():
    return page_spec({'title':'Functions & arrows','blocks':[
        {'kind':'plot','expression':'sin(x)','xmin':-5,'xmax':5},
        {'kind':'diagram','elements':[{'shape':'arrow','x':20,'y':40,'width':200,'height':-20}]}]})


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.store=Store(self.temp.name)
        self.profile=references.new_profile(self.store,'My test pen')
        self.profile=references.add_reference(self.store,self.profile['id'],FIXTURE)
        self.jobs=Jobs(self.store,threading.RLock())

    def tearDown(self):
        self.jobs.executor.shutdown(wait=True,cancel_futures=True)
        self.temp.cleanup()

    def finished(self,payload):
        item=self.jobs.start(payload)
        deadline=time.monotonic()+8
        while time.monotonic()<deadline:
            item=self.jobs.status(item['id'])
            if item['state'] not in ('queued','running'):return item
            time.sleep(.01)
        self.fail('Technical drawing job did not complete in eight seconds.')

    def test_image_profile_and_archive_roundtrip(self):
        self.assertEqual(self.profile['motionSource'],'inferred')
        self.assertEqual(len(self.profile['references'][0]['bands']),3)
        raw=backups.export_profile(self.store,self.profile['id'])
        restored=backups.import_profile(self.store,base64.b64encode(raw).decode())
        self.assertNotEqual(restored['id'],self.profile['id'])
        self.assertEqual(restored['symbols'],self.profile['symbols'])
        reference=self.profile['references'][0]['id']
        self.assertEqual((self.store.root/'profiles'/restored['id']/reference/'gray.bin').read_bytes(),base64.b64decode(FIXTURE['pixels']))
        self.assertEqual(len(self.store.list('profiles')),2)

    def test_archive_tamper_and_traversal_are_rejected_atomically(self):
        raw=backups.export_profile(self.store,self.profile['id'])
        for tamper in ('hash','path'):
            out=io.BytesIO()
            with zipfile.ZipFile(io.BytesIO(raw)) as source,zipfile.ZipFile(out,'w') as target:
                for name in source.namelist():
                    data=source.read(name)
                    if tamper=='hash' and name.endswith('gray.bin'):data=b'corrupt'
                    target.writestr(name,data)
                if tamper=='path':target.writestr('../escape.json',b'{}')
            with self.assertRaises(InvalidInput):backups.import_profile(self.store,base64.b64encode(out.getvalue()).decode())
        self.assertEqual(len(self.store.list('profiles')),1)
        self.assertFalse((self.store.root/'escape.json').exists())

    def test_invalid_sample_leaves_no_reference_or_orphan(self):
        before=list((self.store.root/'profiles'/self.profile['id']).iterdir())
        with self.assertRaises(InvalidInput):references.add_reference(self.store,self.profile['id'],{**FIXTURE,'strokes':[[{'x':10,'y':10,'p':.5,'t':4},{'x':12,'y':13,'p':.5,'t':3}]]})
        self.assertEqual(before,list((self.store.root/'profiles'/self.profile['id']).iterdir()))

    def test_recorded_symbol_retains_pressure_and_intervals(self):
        points=[{'x':20,'y':20,'p':.2,'t':0},{'x':40,'y':35,'p':.8,'t':12},{'x':65,'y':55,'p':.4,'t':48}]
        profile=references.add_reference(self.store,self.profile['id'],{**FIXTURE,'kind':'symbol','label':'∫','strokes':[points],'pressureSource':'measured'})
        paths=marks.personal_paths(self.store,profile,'∫',random.Random(4))
        stroke=marks.make_stroke(paths[0],random.Random(4),profile['style'],x=20,y=40,width=12,height=25,time=100)
        self.assertEqual([p['p'] for p in stroke['points']],[.2,.8,.4])
        self.assertEqual([p['t'] for p in stroke['points']],[100,112,148])
        self.assertEqual(profile['motionSource'],'recorded')
        restored=backups.import_profile(self.store,base64.b64encode(backups.export_profile(self.store,profile['id'])).decode())
        ref_id=profile['symbols']['∫'][0]
        self.assertEqual(json.loads((self.store.root/'profiles'/restored['id']/ref_id/'strokes.json').read_text()),[points])

    def test_lined_baselines_and_requested_indentation(self):
        points=[{'x':20,'y':20,'p':.5,'t':0},{'x':45,'y':50,'p':.5,'t':30}]
        profile=references.add_reference(self.store,self.profile['id'],{**FIXTURE,'kind':'symbol','label':'∫','strokes':[points]})
        spec=page_spec({'paper':{'style':'lined'},'blocks':[{'kind':'text','text':'   ∫'},{'kind':'text','text':'∫'}]})
        pages,mapping,_=Builder(self.store,profile,spec,8).build()
        a,b=pages[0]['strokes']
        self.assertAlmostEqual(max(p['y'] for p in a['points']),74)
        self.assertAlmostEqual(max(p['y'] for p in b['points']),102)
        self.assertGreater(min(p['x'] for p in a['points']),min(p['x'] for p in b['points'])+25)

    def test_seeded_graphs_export_finite_slate_ink(self):
        spec=graph_spec()
        a=Builder(self.store,self.profile,spec,17).build()
        b=Builder(self.store,self.profile,spec,17).build()
        c=Builder(self.store,self.profile,spec,18).build()
        self.assertEqual(a,b);self.assertNotEqual(a[0][0]['strokes'],c[0][0]['strokes'])
        item=self.finished({'profileId':self.profile['id'],'spec':spec,'seed':17})
        self.assertEqual(item['state'],'completed',item)
        exported=slate_document(self.store.get('notebooks',item['notebookId']))
        self.assertNotIn('generation',exported);self.assertNotIn('spec',exported)
        self.assertEqual(exported['kind'],'notebook');self.assertIsNone(exported['folderId'])
        for page in exported['pages']:
            self.assertEqual(page['paper']['style'],'lined')
            self.assertEqual(page['paper']['color'],'#fef4c3')
            self.assertEqual(page['paper']['spacing'],28)
            previous=-1
            for stroke in page['strokes']:
                uuid.UUID(stroke['id'])
                for p in stroke['points']:
                    self.assertTrue(all(math.isfinite(p[k]) for k in ('x','y','p','t')))
                    self.assertTrue(0<=p['x']<=page['width'] and 0<=p['y']<=page['height'])
                    self.assertTrue(0<=p['p']<=1);self.assertGreaterEqual(p['t'],previous);previous=p['t']

    def test_selected_block_regeneration_keeps_other_strokes_exactly(self):
        spec=graph_spec()
        first=self.finished({'profileId':self.profile['id'],'spec':spec,'seed':9})
        original=self.store.get('notebooks',first['notebookId'])
        selected=original['blocks'][0]['id']
        updated_profile=references.add_reference(self.store,self.profile['id'],{**FIXTURE,'name':'Another example'})
        second=self.finished({'profileId':updated_profile['id'],'spec':spec,'seed':37,'notebookId':original['id'],'blockId':selected})
        self.assertEqual(second['state'],'completed',second)
        saved=self.store.get('notebooks',original['id'])
        retained=set(original['blocks'][1]['strokeIds'])
        def other(doc):return [s for page in doc['pages'] for s in page['strokes'] if s['id'] in retained]
        self.assertEqual(other(original),other(saved));self.assertEqual(saved['revision'],2)
        self.assertEqual(saved['pages'][0]['id'],original['pages'][0]['id'])
        self.assertTrue((self.store.root/'notebooks'/original['id']/'revisions'/'1.json').exists())

    def test_cancellation_keeps_saved_notebook(self):
        spec=graph_spec()
        first=self.finished({'profileId':self.profile['id'],'spec':spec,'seed':9})
        original=self.store.get('notebooks',first['notebookId'])
        with self.jobs.model_lock:
            second=self.jobs.start({'profileId':self.profile['id'],'spec':spec,'seed':28,'notebookId':original['id'],'blockId':original['blocks'][0]['id']})
            self.jobs.cancel(second['id'])
        deadline=time.monotonic()+5
        while self.jobs.status(second['id'])['state'] in ('queued','running') and time.monotonic()<deadline:time.sleep(.01)
        self.assertEqual(self.jobs.status(second['id'])['state'],'canceled')
        self.assertEqual(original,self.store.get('notebooks',original['id']))

    def test_unknown_math_mark_requires_reference(self):
        spec=page_spec({'blocks':[{'kind':'math','latex':'\\chi','tokens':[{'text':'χ','x':0,'y':0,'width':20,'height':30}],'width':20,'height':30}]})
        with self.assertRaisesRegex(InvalidInput,'labeled reference'):Builder(self.store,self.profile,spec,1).build()

    def test_constructed_marks_are_flagged(self):
        spec=page_spec({'blocks':[{'kind':'math','latex':'\\int','tokens':[{'text':'∫','x':0,'y':0,'width':20,'height':40}],'width':20,'height':40}]})
        pages,_,warnings=Builder(self.store,self.profile,spec,5).build()
        self.assertTrue(pages[0]['strokes']);self.assertIn('Provisional symbol: ∫',warnings[0])

    def test_arrows_point_left_and_up_without_spurious_pagination(self):
        spec=page_spec({'blocks':[{'kind':'diagram','elements':[{'shape':'arrow','x':600,'y':600,'width':-600,'height':-600}]}]})
        pages,_,_=Builder(self.store,self.profile,spec,7).build()
        self.assertEqual(len(pages),1)
        first=pages[0]['strokes'][0]['points']
        self.assertEqual((first[0]['x'],first[0]['y']),(652,674))
        self.assertEqual((first[-1]['x'],first[-1]['y']),(52,74))

    def test_direct_composer_preserves_exact_text(self):
        content='Persamaan dan grafik\n  x = 2.5, hasil: benar!  \n'
        result=composer.compose({'prompt':'/text '+content})
        self.assertEqual(result['spec']['blocks'][0]['text'],content)
        self.assertEqual(result['source'],'direct')

    def test_humanizer_organic_variation_and_determinism(self):
        stroke=marks.make_stroke(marks.line((0,0),(200,0)),random.Random(3),self.profile['style'],overshoot=1.5)
        ys=[p['y'] for p in stroke['points']]
        self.assertGreater(max(ys)-min(ys),0.1)
        spec=page_spec({'blocks':[{'kind':'diagram','elements':[{'shape':'rectangle','x':30,'y':30,'width':180,'height':90},{'shape':'diamond','x':240,'y':30,'width':120,'height':90}]}]})
        a=Builder(self.store,self.profile,spec,21).build()
        b=Builder(self.store,self.profile,spec,21).build()
        c=Builder(self.store,self.profile,spec,22).build()
        self.assertEqual(a,b)
        self.assertNotEqual(a[0][0]['strokes'],c[0][0]['strokes'])

    def test_sketchy_graph_helpers_and_builder_plot(self):
        ax_a=marks.sketchy_axis((0,240),(620,240),random.Random(11),variation=0.65,overshoot=1.4)
        ax_b=marks.sketchy_axis((0,240),(620,240),random.Random(11),variation=0.65,overshoot=1.4)
        self.assertEqual(ax_a,ax_b)
        self.assertGreater(max(p[1] for p in ax_a)-min(p[1] for p in ax_a),1.2)
        self.assertAlmostEqual(marks.sample_axis([(0,240),(620,240)],310,axis=0),240.0)
        ax_clean=marks.sketchy_axis((0,240),(620,240),random.Random(11),variation=0.0,overshoot=1.4)
        self.assertTrue(all(abs(p[1]-240.0)<1e-6 for p in ax_clean))

        tick=marks.sketchy_tick(100,240,True,random.Random(5),variation=0.65)
        self.assertEqual(len(tick),10)
        raw_curve=[(float(i*4),120.0+80.0*math.sin(i*0.15)) for i in range(60)]
        cur_a=marks.sketchy_curve(raw_curve,random.Random(7),variation=0.65)
        cur_b=marks.sketchy_curve(raw_curve,random.Random(7),variation=0.65)
        self.assertEqual(cur_a,cur_b)
        self.assertEqual(marks.sketchy_curve(raw_curve,random.Random(7),variation=0.0),raw_curve)

        resonance={'kind':'plot','expression':'6 / (1 + ((x - 223.6)/3.8)^2)','xmin':200,'xmax':250,'ymin':0,'ymax':6,'labels':False}
        spec=page_spec({'layout':'flow','blocks':[
            resonance,
            {'kind':'plot','expression':'sin(x)','xmin':-6,'xmax':6,'labels':False},
            {'kind':'plot','series':[[0,1],[1,4],[2,2],[3,5]],'xmin':0,'xmax':3,'ymin':0,'ymax':6,'mode':'scatter','labels':False},
            {'kind':'plot','series':[[0,1],[1,4],[2,2],[3,5]],'xmin':0,'xmax':3,'ymin':0,'ymax':6,'mode':'line','labels':False},
        ]})
        res_a=Builder(self.store,self.profile,spec,42).build()
        res_b=Builder(self.store,self.profile,spec,42).build()
        res_c=Builder(self.store,self.profile,spec,43).build()
        self.assertEqual(res_a,res_b)
        self.assertNotEqual(res_a[0][0]['strokes'],res_c[0][0]['strokes'])

        auto_spec=page_spec({'layout':'auto','blocks':copy.deepcopy(spec['blocks'])})
        auto_pages,auto_map,_=Builder(self.store,self.profile,auto_spec,42).build()
        self.assertEqual(len(auto_pages),1)
        self.assertLess(auto_map[0]['layoutStart']['width'],500)
        self.assertGreater(auto_map[1]['layoutStart']['x'],auto_map[0]['layoutStart']['x']+auto_map[0]['layoutStart']['width'])

        for page in res_a[0]:
            for stroke in page['strokes']:
                for pt in stroke['points']:
                    self.assertTrue(0.0<=pt['x']<=794.0 and 0.0<=pt['y']<=1123.0)

        p0_strokes=res_a[0][0]['strokes']
        x_axis_pts=p0_strokes[0]['points']
        y_axis_pts=p0_strokes[1]['points']
        self.assertGreater(max(p['y'] for p in x_axis_pts)-min(p['y'] for p in x_axis_pts),1.2)
        self.assertGreater(max(p['x'] for p in y_axis_pts)-min(p['x'] for p in y_axis_pts),0.8)

        # Verify organic curve deviation and broken mirror symmetry on the resonance peak
        raw_geom=plot_segments(resonance,620,240)['paths'][0]
        curve_pts=p0_strokes[16]['points']  # 2 axes + 9 x-ticks + 5 y-ticks = 16
        devs=[min(math.hypot((pt['x']-64.0)-rx,(pt['y']-74.0)-ry) for rx,ry in raw_geom) for pt in curve_pts]
        self.assertGreater(max(devs),1.0)
        self.assertLess(max(devs),10.5)
        left_y=curve_pts[15]['y']; right_y=curve_pts[-16]['y']
        self.assertNotAlmostEqual(left_y,right_y,places=2)

    def test_table_and_tree_compose_build_and_regeneration(self):
        pts=[{'x':10,'y':10,'p':.5,'t':0},{'x':40,'y':45,'p':.6,'t':25}]
        profile=references.add_reference(self.store,self.profile['id'],{**FIXTURE,'kind':'symbol','label':'∫','strokes':[pts]})
        tbl=composer.compose({'prompt':'/table ∫ | ∫\n∫ | ∫'})
        tree=composer.compose({'prompt':'/tree ∫ > ∫, ∫'})
        self.assertEqual(tbl['spec']['blocks'][0]['borders'],'open')
        self.assertEqual(tree['spec']['blocks'][0]['orientation'],'top-down')
        spec=page_spec({'title':'Notes','blocks':[tbl['spec']['blocks'][0],tree['spec']['blocks'][0]]})
        first=self.finished({'profileId':profile['id'],'spec':spec,'seed':11})
        self.assertEqual(first['state'],'completed',first)
        doc=self.store.get('notebooks',first['notebookId'])
        self.assertTrue(doc['pages'][0]['strokes'])
        exported=slate_document(doc)
        self.assertNotIn('blocks',exported)
        selected=doc['blocks'][0]['id']
        second=self.finished({'profileId':profile['id'],'spec':spec,'seed':99,'notebookId':doc['id'],'blockId':selected})
        self.assertEqual(second['state'],'completed',second)
        updated=self.store.get('notebooks',doc['id'])
        kept=set(doc['blocks'][1]['strokeIds'])
        self.assertEqual([s for s in doc['pages'][0]['strokes'] if s['id'] in kept],[s for s in updated['pages'][0]['strokes'] if s['id'] in kept])

    def test_batch_line_extraction_vector_hints_and_backup(self):
        hints=[[{'x':10,'y':20},{'x':40,'y':21},{'x':80,'y':19}]]
        updated=references.add_batch_references(self.store,self.profile['id'],{**FIXTURE,'name':'Flexcil p1','vectorHints':hints})
        self.assertGreaterEqual(len(updated['references']),3)
        self.assertEqual(updated['motionSource'],'inferred')
        self.assertIn('dynamics',updated)
        self.assertIn('layoutStyle',updated)
        restored=backups.import_profile(self.store,base64.b64encode(backups.export_profile(self.store,updated['id'])).decode())
        self.assertEqual(restored['layoutStyle'],updated['layoutStyle'])

    def test_colab_bundle_download_and_profile_settings_patch(self):
        pts=[{'x':10,'y':10,'p':.4,'t':0},{'x':50,'y':40,'p':.7,'t':30}]
        profile=references.add_reference(self.store,self.profile['id'],{**FIXTURE,'kind':'text','label':'hello','strokes':[pts]})
        service=Service(self.store)
        try:
            headers={'host':'127.0.0.1:8765'}
            sess=handle(service,'POST','/api/session',headers,b'{}','127.0.0.1')
            cookie=sess[3]['Set-Cookie'].split(';')[0]
            patch_res=handle(service,'PATCH',f'/api/profiles/{profile["id"]}',{**headers,'cookie':cookie},
                             json.dumps({'style':{'variation':1.2},'layoutStyle':{'table_borders':'open','tree_orientation':'top-down'}}).encode(),'127.0.0.1')
            self.assertEqual(patch_res[0],200)
            self.assertAlmostEqual(json.loads(patch_res[2])['style']['variation'],1.2)
            zip_res=handle(service,'GET',f'/api/profiles/{profile["id"]}/colab-bundle',{**headers,'cookie':cookie},b'','127.0.0.1')
            self.assertEqual(zip_res[0],200)
            with zipfile.ZipFile(io.BytesIO(zip_res[2])) as zf:
                self.assertIn('manifest.json',zf.namelist())
                self.assertIn('strokes_dataset.jsonl',zf.namelist())
                self.assertIn('image_lines_dataset.jsonl',zf.namelist())
        finally:
            service.jobs.executor.shutdown(wait=True,cancel_futures=True)


class TrustBoundaryTests(unittest.TestCase):
    def test_graph_evaluator_and_discontinuities(self):
        self.assertAlmostEqual(expression('sin(x)^2 + cos(x)^2')(3),1)
        for source in ('__import__("os")','x.__class__','[x for x in (1,2)]','open("file")','sin(x,1)','True','x[0]'):
            with self.assertRaises(InvalidInput,msg=source):expression(source)
        graph=plot_segments({'expression':'1/x','xmin':-1,'xmax':1,'ymin':-8,'ymax':8})
        self.assertGreaterEqual(len(graph['paths']),2)
        self.assertFalse(any(min(p[0] for p in path)<300<max(p[0] for p in path) for path in graph['paths']))
        data=plot_segments({'series':[[0,0],[1,100],[2,0]],'xmin':0,'xmax':2,'ymin':0,'ymax':100})
        self.assertEqual(len(data['paths']),1)
        self.assertEqual(len(data['paths'][0]),3)

    def test_readiness_does_not_accept_unverified_model_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            (path/'model_weights.h5').write_bytes(b'not a model')
            (path/'mobilenet_v2.h5').write_bytes(b'not an encoder')
            state=available(path)
            self.assertTrue(state['checkpoint']);self.assertFalse(state['verified'])
            (path/'verification.json').write_text('{"passed":true}')
            self.assertFalse(available(path)['verified'])

    def test_schema_rejects_invalid_positions_and_duplicate_blocks(self):
        for value in (float('nan'),float('inf'),True):
            with self.assertRaises(InvalidInput):page_spec({'blocks':[{'kind':'plot','expression':'x','xmin':value}]})
        block={'id':str(uuid.uuid4()),'kind':'text','text':'hello'}
        with self.assertRaises(InvalidInput):page_spec({'blocks':[block,block]})
        with self.assertRaises(InvalidInput):page_spec({'blocks':[{'kind':'diagram','elements':[{'shape':'arrow','x':590,'width':590}]}]})
        content={'blocks':[{'kind':'text','text':'Exact content'},{'kind':'text','text':'Exact content'}]}
        self.assertEqual(page_spec(content),page_spec(content))
        self.assertNotEqual(page_spec(content)['blocks'][0]['id'],page_spec(content)['blocks'][1]['id'])

    def test_authentication_origin_and_one_use_pairing(self):
        with tempfile.TemporaryDirectory() as directory:
            service=Service(Store(directory));headers={'host':'127.0.0.1:8765'}
            def request(path,body=None,peer='127.0.0.1',extra=None):return handle(service,'POST' if body is not None else 'GET',path,{**headers,**(extra or {})},json.dumps(body).encode() if body is not None else b'',peer)
            self.assertEqual(request('/api/profiles')[0],401)
            session=request('/api/session',{});self.assertEqual(session[0],200)
            cookie=session[3]['Set-Cookie'].split(';')[0]
            self.assertEqual(request('/api/profiles',extra={'cookie':cookie})[0],200)
            self.assertEqual(request('/api/profiles',{'name':'evil'},extra={'cookie':cookie,'origin':'http://evil.example'})[0],403)
            self.assertEqual(request('/api/profiles',{'name':'evil'},extra={'cookie':cookie,'origin':'http://127.0.0.1:9999'})[0],403)
            self.assertEqual(request('/api/profiles',extra={'host':'evil.example','cookie':cookie})[0],403)
            _,_,raw,_=request('/api/pairing',{},extra={'cookie':cookie});code=json.loads(raw)['code']
            self.assertEqual(request('/api/session',{'code':code},peer='192.168.1.23')[0],200)
            self.assertEqual(request('/api/session',{'code':code},peer='192.168.1.24')[0],400)
            for _ in range(10):request('/api/session',{'code':'wrong'},peer='192.168.1.25')
            self.assertIn(b'Too many pairing',request('/api/session',{'code':'wrong'},peer='192.168.1.25')[2])
            service.jobs.executor.shutdown()

if __name__=='__main__':unittest.main()
