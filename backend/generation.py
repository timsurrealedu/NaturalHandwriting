"""Semantic page layout followed by personalized, seeded stroke synthesis."""
import hashlib
import copy
import math
import random
import re
import statistics
import threading
import time
import textwrap
import uuid
from concurrent.futures import ThreadPoolExecutor

from . import marks
from .layout import (
    LayoutSlot,
    analyze_block,
    diagram_bbox,
    plan_bands,
    slot_for_profile,
    table_natural_width,
    tree_natural_size,
)
from .neural import CHARS, EngineUnavailable, NeuralPen
from .personal_pen import PersonalStrokePen, has_personal_checkpoint, personal_checkpoint_path
from .plots import plot_segments
from .references import DEFAULT_DYNAMICS, DEFAULT_LAYOUT_STYLE, image_lines
from .schema import InvalidInput, page_spec


class Builder:
    def __init__(self,store,profile,spec,seed,cancel=None,progress=None,block_seeds=None):
        self.store,self.profile,self.spec,self.seed = store,profile,spec,seed
        self.cancel,self.progress = cancel or (lambda:False),progress or (lambda *args:None)
        self.pages,self.mapping,self.warnings=[],[],[]
        self.clock=0
        self.pen,self.personal_pen,self.styles=None,None,None
        self.style=profile['style']
        self.dynamics={**DEFAULT_DYNAMICS,**profile.get('dynamics',{})}
        self.layout_style={**DEFAULT_LAYOUT_STYLE,**profile.get('layoutStyle',{})}
        self.block_seeds=block_seeds or {}
        self.anchor_style_idx=self.seed%1024
        self.new_page()

    def new_page(self):
        self.page={'id':str(uuid.uuid5(uuid.NAMESPACE_URL,f'nh:{self.seed}:page:{len(self.pages)}')),
                   'paper':self.spec['paper'].copy(),'width':794,'height':1123,'strokes':[]}
        self.pages.append(self.page)
        self.y=74

    def check(self):
        if self.cancel():raise InterruptedError('Generation canceled. Your saved notebook is unchanged.')

    def ensure_space(self,height):
        if height>997:
            raise InvalidInput('This block is taller than a page. Split it into smaller blocks.')
        if self.y+height>1071:self.new_page()

    def emit(self,path,x=0,y=0,width=1,height=1,variation=True,pin=False,overshoot=0.0,stroke_width=None,variation_override=None,pressure_variation=1.0):
        if not path:return
        style=self.style if stroke_width is None else {**self.style,'width':stroke_width}
        if variation_override is not None:
            style={**style,'variation':variation_override}
        stroke=marks.make_stroke(path,self.rng,style,x,y,width,height,self.clock,
                                 variation=variation,pin=pin,dynamics=self.dynamics,overshoot=overshoot,
                                 pressure_variation=pressure_variation)
        if any(not math.isfinite(p[k]) for p in stroke['points'] for k in ('x','y','p','t')):
            raise InvalidInput('This block produced invalid ink. Adjust its content and try again.')
        for p in stroke['points']:
            if p['x']<-8 or p['x']>802 or p['y']<-8 or p['y']>1131:
                raise InvalidInput('This block extends beyond the paper. Reduce its size or adjust its coordinates.')
            p['x']=min(794.0,max(0.0,p['x']))
            p['y']=min(1123.0,max(0.0,p['y']))
        self.page['strokes'].append(stroke)
        self.clock=stroke['points'][-1]['t']+self.rng.uniform(65,140)

    def _run_pen(self,content,seed,progress_cb):
        models_dir=self.store.root/'models'
        if self.personal_pen is None and has_personal_checkpoint(models_dir,self.profile['id']):
            self.personal_pen=PersonalStrokePen(personal_checkpoint_path(models_dir,self.profile['id']))
        if self.personal_pen is not None:
            if getattr(self.personal_pen,'is_luhman',False):
                return self.personal_pen.write(content,seed,self.cancel,progress_cb,style_index=self.anchor_style_idx)
            return self.personal_pen.write(content,seed,self.cancel,progress_cb)
        if self.pen is None:
            self.pen=NeuralPen(models_dir)
            self.styles=self.pen.styles(image_lines(self.store,self.profile))
        style=self.styles[self.anchor_style_idx%len(self.styles)]
        if len(self.styles)>1 and self.style.get('variation',.65)>.2:
            other=self.rng.choice(self.styles)
            if style.shape==other.shape:
                alpha=self.rng.uniform(.04,.12)
                style=style*(1-alpha)+other*alpha
        return self.pen.write(content,style,seed,self.cancel,progress_cb)

    def _neural_aligned(self,content,height,row_spacing=None):
        self.check()
        rows=self._run_pen(content,self.rng.randrange(2**31),
                           lambda p:self.progress(self.block_index,f'Writing block {self.block_index+1}',p))
        positions=[]
        x,y=0.,0.
        current=[]
        for dx,dy,lift in rows:
            x,y=x+float(dx),y-float(dy)
            if lift>.5:
                if len(current)>1:positions.append(current)
                current=[(x,y)]
            else:current.append((x,y))
        if len(current)>1:positions.append(current)
        if len(positions)>=2 and len(positions[0])<=3:
            xs0=[p[0] for p in positions[0]]; ys0=[p[1] for p in positions[0]]
            xs1=[p[0] for p in positions[1]]
            if (max(xs0)-min(xs0))<1.0 and (max(ys0)-min(ys0))<1.0 and (min(xs1)-max(xs0))>3.5:
                positions=positions[1:]
        points=[p for path in positions for p in path]
        if not points:raise EngineUnavailable('The handwriting engine returned an empty line. Try another reference crop.')

        # Descender-aware baseline helper: exclude deepest g/j/p/q/y stroke(s) when fitting baseline
        n_desc=sum(1 for c in content if c in 'gjpqy')
        n_norm=sum(1 for c in content if c.isalnum() and c not in 'gjpqy')
        def _baseline_strokes(items,key_fn):
            if n_desc>0 and n_norm>0 and len(items)>=2:
                ordered=sorted(items,key=key_fn)
                drop_k=min(len(ordered)-1,max(1,round(len(ordered)*n_desc/(n_norm+n_desc))))
                return ordered[:-drop_k]
            return items

        # 1. Pass 1: Global Theil-Sen slope removal FIRST so high/low ends aren't dropped from anchors
        minx=min(p[0] for p in points); maxx=max(p[0] for p in points)
        span_x=maxx-minx
        ys_init=sorted(p[1] for p in points)
        core_h=max(1.0,ys_init[int(.85*(len(ys_init)-1))]-ys_init[int(.15*(len(ys_init)-1))])
        def _meta(paths):
            out=[]
            for st in paths:
                sxs=[p[0] for p in st]; sys_=[p[1] for p in st]
                out.append({'pts':st,'minx':min(sxs),'maxx':max(sxs),'miny':min(sys_),'maxy':max(sys_),
                            'xmid':0.5*(min(sxs)+max(sxs)),'h':max(sys_)-min(sys_)})
            return out

        stroke_meta=_meta(positions)
        non_tiny=[s for s in stroke_meta if s['h']>=0.28*core_h] or stroke_meta
        is_short_word=(' ' not in content and len(content)<=5)
        is_single_word=(' ' not in content)
        slope_strokes=_baseline_strokes(non_tiny,lambda s:s['maxy'])
        min_slope_strokes=4 if is_single_word else 3
        if not is_short_word and len(slope_strokes)>=min_slope_strokes and span_x>4.0:
            nt_sorted=sorted(slope_strokes,key=lambda s:s['xmid'])
            slopes=[]
            for i in range(len(nt_sorted)):
                a=nt_sorted[i]
                for j in range(i+1,len(nt_sorted)):
                    b=nt_sorted[j]
                    dx_pair=b['xmid']-a['xmid']
                    if dx_pair>2.0:
                        slopes.append((b['maxy']-a['maxy'])/dx_pair)
            if slopes:
                max_g=0.18 if is_single_word else 0.50
                g_slope=max(-max_g,min(max_g,statistics.median(slopes)))
                positions=[[(px,py-0.95*g_slope*(px-minx)) for px,py in st] for st in positions]

        # 2. Pass 2a: Per-stroke floating & sinking non-descender repair (single words >= 2 chars)
        points=[p for path in positions for p in path]
        minx=min(p[0] for p in points); maxx=max(p[0] for p in points); span_x=maxx-minx
        ys_det=sorted(p[1] for p in points)
        core_h=max(1.0,ys_det[int(.85*(len(ys_det)-1))]-ys_det[int(.15*(len(ys_det)-1))])
        stroke_meta=_meta(positions)
        non_tiny=[s for s in stroke_meta if s['h']>=0.28*core_h] or stroke_meta
        base_cands=_baseline_strokes(non_tiny,lambda s:s['maxy'])
        med_bottom=statistics.median(s['maxy'] for s in base_cands)
        if is_single_word and len(content)>=2 and len(stroke_meta)>=2 and span_x>1.0:
            desc_xs=[(i+0.5)/len(content) for i,c in enumerate(content) if c in 'gjpqy']
            desc_tol=max(0.16,1.4/max(1,len(content)))
            is_aux_list=[
                (s['h']<0.28*core_h) or ((s['maxx']-s['minx'])>1.65*max(s['h'],0.05) and s['h']<0.42*core_h)
                for s in stroke_meta
            ]
            shifts=[0.0]*len(stroke_meta)
            for idx_s,(s,is_aux) in enumerate(zip(stroke_meta,is_aux_list)):
                if is_aux:
                    continue
                if s['maxy']<med_bottom-0.16*core_h:
                    shifts[idx_s]=0.82*(med_bottom-s['maxy'])
                elif s['maxy']>med_bottom+0.22*core_h:
                    u=(s['xmid']-minx)/max(span_x,1.0)
                    if not desc_xs or all(abs(u-du)>desc_tol for du in desc_xs):
                        shifts[idx_s]=0.85*(med_bottom-s['maxy'])
            for idx_s,(s,is_aux) in enumerate(zip(stroke_meta,is_aux_list)):
                if not is_aux:
                    continue
                cands_ov=[
                    (abs(s['xmid']-b['xmid']),shifts[bi])
                    for bi,(b,b_aux) in enumerate(zip(stroke_meta,is_aux_list))
                    if not b_aux and (b['minx']-0.35)<=s['xmid']<=(b['maxx']+0.35)
                ]
                if cands_ov:
                    shifts[idx_s]=min(cands_ov,key=lambda t:t[0])[1]
            if any(abs(sh)>1e-6 for sh in shifts):
                positions=[[(px,py+sh) for px,py in st] for st,sh in zip(positions,shifts)]

        # Pass 2b: Intra-word horizontal gap compression (eliminates canyons like M asquerade; gentler on numbers)
        is_numeric=any(c.isdigit() for c in content) and all(c in '0123456789.-,' for c in content)
        is_short_sym=(not is_numeric and ' ' not in content and len(content)<=4 and any(c.isdigit() or c.isupper() for c in content))
        if is_single_word and len(content)>=2 and len(positions)>=2:
            stroke_meta=_meta(positions)
            indexed=sorted(enumerate(stroke_meta),key=lambda t:t[1]['minx'])
            comps=[]
            for orig_i,m in indexed:
                if not comps or m['minx']>comps[-1]['maxx']+0.05*core_h:
                    comps.append({'indices':[orig_i],'minx':m['minx'],'maxx':m['maxx']})
                else:
                    comps[-1]['indices'].append(orig_i)
                    comps[-1]['maxx']=max(comps[-1]['maxx'],m['maxx'])
            if len(comps)>=2:
                comp_shift=[0.0]*len(positions)
                cum_shift=0.0
                prev_maxx=comps[0]['maxx']
                gap_thresh_2b=(0.45 if is_numeric else 0.26)*core_h
                gap_target_2b=(0.28 if is_numeric else 0.18)*core_h
                for comp in comps[1:]:
                    gap_x=comp['minx']-prev_maxx
                    if gap_x>gap_thresh_2b:
                        cum_shift+=(gap_x-gap_target_2b)
                    for orig_i in comp['indices']:
                        comp_shift[orig_i]=cum_shift
                    prev_maxx=comp['maxx']
                if cum_shift>1e-6:
                    positions=[[(px-sh,py) for px,py in st] for st,sh in zip(positions,comp_shift)]

        # Pass 2c: Tighter Local Gaussian baseline ribbon
        points=[p for path in positions for p in path]
        minx=min(p[0] for p in points); maxx=max(p[0] for p in points); span_x=maxx-minx
        ys_det=sorted(p[1] for p in points)
        core_h=max(1.0,ys_det[int(.85*(len(ys_det)-1))]-ys_det[int(.15*(len(ys_det)-1))])
        stroke_meta=_meta(positions)
        non_tiny=[s for s in stroke_meta if s['h']>=0.28*core_h] or stroke_meta
        base_cands=_baseline_strokes(non_tiny,lambda s:s['maxy'])
        med_bottom=statistics.median(s['maxy'] for s in base_cands)
        anchors=[s for s in base_cands if abs(s['maxy']-med_bottom)<=0.30*core_h]
        if len(anchors)<2:anchors=base_cands

        if len(anchors)>=3 and span_x>4.0:
            sigma_x=max(3.5,min(10.0,core_h*1.6))
            b_ref=statistics.median(a['maxy'] for a in anchors)
            level_strength=0.94 if self.spec['paper']['style']=='lined' else 0.91
            max_resid=0.09*core_h
            def local_b(px):
                num,den=0.0,0.0
                for a in anchors:
                    w=math.exp(-0.5*((px-a['xmid'])/sigma_x)**2)
                    num+=w*a['maxy']; den+=w
                return num/den if den>1e-9 else b_ref
            leveled=[]
            for st in positions:
                nst=[]
                for px,py in st:
                    delta=local_b(px)-b_ref
                    keep=max(-max_resid,min(max_resid,(1.0-level_strength)*delta))
                    nst.append((px,py-delta+keep))
                leveled.append(nst)
            positions=leveled

        # 3. Soft global slant stabilization on near-vertical stems
        b_ref_post=statistics.median(max(p[1] for p in st) for st in positions)
        stems=[]
        for st in positions:
            for a,b in zip(st,st[1:]):
                dx,dy=b[0]-a[0],b[1]-a[1]
                if abs(dy)>0.35 and abs(dx)<abs(dy)*0.9:
                    stems.append(dx/dy)
        if len(stems)>=6:
            obs_slant=statistics.median(stems)
            target_slant=-self.style.get('slant',0.0)
            if abs(obs_slant-target_slant)>0.05:
                corr=0.85*(obs_slant-target_slant)
                positions=[[(px-corr*(py-b_ref_post),py) for px,py in st] for st in positions]

        # Pass 2d: Per-digit vertical harmonization, flying top-bar clamp, soft slant damping & decimal dot snap
        if is_numeric and len(positions)>=1:
            pts_d=[p for st in positions for p in st]
            ys_d=sorted(p[1] for p in pts_d)
            core_d=max(1.0,ys_d[int(.85*(len(ys_d)-1))]-ys_d[int(.15*(len(ys_d)-1))])
            minx_d,maxx_d=min(p[0] for p in pts_d),max(p[0] for p in pts_d)
            span_d=max(1.0,maxx_d-minx_d)
            def _sboxes(paths):
                out=[]
                for idx_p,st in enumerate(paths):
                    sxs=[p[0] for p in st]; sys_=[p[1] for p in st]
                    out.append({'idx':idx_p,'minx':min(sxs),'maxx':max(sxs),'miny':min(sys_),'maxy':max(sys_),
                                'w':max(sxs)-min(sxs),'h':max(sys_)-min(sys_)})
                return out
            smeta=_sboxes(positions)
            dig_st=[m for m in smeta if m['h']>=0.30*core_d] or smeta
            med_dh_pre=statistics.median(m['h'] for m in dig_st)
            lead_minus=content.lstrip().startswith('-')
            # Clamp detached wide horizontal bars (e.g., flying roof on '5') and align over parent digit
            roof_idxs=set()
            if len(positions)>=2:
                for m in smeta:
                    if lead_minus and m['minx']<=minx_d+0.20*span_d and m['h']<0.30*med_dh_pre:
                        continue
                    if m['h']<0.28*med_dh_pre and m['w']>1.15*med_dh_pre:
                        under=[b for b in smeta if b['idx']!=m['idx'] and b['h']>=0.35*med_dh_pre
                               and b['minx']-0.18*med_dh_pre<=m['maxx'] and b['maxx']+0.18*med_dh_pre>=m['minx']
                               and b['miny']>=m['maxy']-0.20*med_dh_pre]
                        if under:
                            parent=min(under,key=lambda b:abs(b['minx']-m['minx']))
                            x0=m['minx']
                            target_bar_w=min(0.78*med_dh_pre,max(parent['w']*1.05,0.55*med_dh_pre))
                            sw_scale=target_bar_w/max(m['w'],1e-6)
                            dy_bar=(parent['miny']-0.08*med_dh_pre)-m['maxy'] if m['maxy']<parent['miny']-0.15*med_dh_pre else 0.0
                            positions[m['idx']]=[(parent['minx']+(px-x0)*sw_scale,py+dy_bar) for px,py in positions[m['idx']]]
                            roof_idxs.add(m['idx'])
            # Group vertical digit bodies into x-separated components (ignore dots, lead '-', & flat roofs)
            smeta=_sboxes(positions)
            tall_strokes=[
                m for m in smeta
                if m['idx'] not in roof_idxs
                and m['h']>=0.28*core_d
                and not (lead_minus and m['h']<0.30*core_d and m['minx']<=minx_d+0.22*span_d)
            ]
            comps=[]
            for m in sorted(tall_strokes,key=lambda item:item['minx']):
                if not comps or m['minx']>comps[-1]['maxx']+0.06*core_d:
                    comps.append({'indices':[m['idx']],'minx':m['minx'],'maxx':m['maxx'],'miny':m['miny'],'maxy':m['maxy']})
                else:
                    comps[-1]['indices'].append(m['idx'])
                    comps[-1]['maxx']=max(comps[-1]['maxx'],m['maxx'])
                    comps[-1]['miny']=min(comps[-1]['miny'],m['miny'])
                    comps[-1]['maxy']=max(comps[-1]['maxy'],m['maxy'])
            for r_idx in roof_idxs:
                rm=smeta[r_idx]
                if comps:
                    rm_mid=0.5*(rm['minx']+rm['maxx'])
                    host=min(comps,key=lambda c:abs(0.5*(c['minx']+c['maxx'])-rm_mid))
                    host['indices'].append(r_idx)
                    host['miny']=min(host['miny'],rm['miny'])
                    host['maxy']=max(host['maxy'],rm['maxy'])
            # Attach auxiliary horizontal bars (normal 5 roof, 7 crossbar) to parent digit BEFORE scaling/slanting
            if comps:
                attached_d=set(idx_s for c in comps for idx_s in c['indices'])
                med_bot_d=statistics.median(c['maxy'] for c in comps)
                for m in smeta:
                    if m['idx'] in attached_d:
                        continue
                    if lead_minus and m['h']<0.30*core_d and m['minx']<=minx_d+0.22*span_d:
                        continue
                    ymid_m=0.5*(m['miny']+m['maxy'])
                    is_dot_m=(m['w']<0.30*core_d and ymid_m>med_bot_d-0.28*core_d and m['w']<=1.8*max(m['h'],0.02))
                    if m['h']<0.28*core_d and m['w']>=0.22*core_d and not is_dot_m:
                        rm_mid=0.5*(m['minx']+m['maxx'])
                        host=min(comps,key=lambda c:max(0.0,c['minx']-m['maxx'],m['minx']-c['maxx'])+0.15*abs(0.5*(c['minx']+c['maxx'])-rm_mid))
                        host['indices'].append(m['idx'])
                        host['miny']=min(host['miny'],m['miny'])
                        host['maxy']=max(host['maxy'],m['maxy'])
            for c in comps:
                c['h']=c['maxy']-c['miny']
            digit_comps=[c for c in comps if c['h']>=0.30*core_d]
            if len(digit_comps)>=2:
                med_dh=statistics.median(c['h'] for c in digit_comps)
                bl_c=statistics.median(c['maxy'] for c in digit_comps)
                for c in digit_comps:
                    dy_base=0.75*(bl_c-c['maxy'])
                    sy=1.0
                    if c['h']<0.90*med_dh or c['h']>1.10*med_dh:
                        target_h=0.22*c['h']+0.78*med_dh
                        sy=target_h/max(c['h'],1e-6)
                    if abs(dy_base)>1e-4 or abs(sy-1.0)>1e-4:
                        cur_bot=c['maxy']+dy_base
                        for idx_st in c['indices']:
                            positions[idx_st]=[(px,cur_bot+((py+dy_base)-cur_bot)*sy) for px,py in positions[idx_st]]
                        c['miny']=cur_bot+((c['miny']+dy_base)-cur_bot)*sy
                        c['maxy']=cur_bot
                        c['h']=c['maxy']-c['miny']
            # Deadband-preserving soft per-digit slant damping (leaves |d_slant - t_slant| <= 0.09 untouched)
            t_slant=max(-0.06,min(0.06,-self.style.get('slant',0.0)))
            for c in digit_comps:
                c_pts=[p for idx_st in c['indices'] for p in positions[idx_st]]
                if len(c_pts)<2 or c['h']<1.0:
                    continue
                top_xs=[p[0] for p in c_pts if p[1]<=c['miny']+0.30*c['h']]
                bot_xs=[p[0] for p in c_pts if p[1]>=c['maxy']-0.30*c['h']]
                if not top_xs or not bot_xs:
                    continue
                d_slant=(statistics.mean(top_xs)-statistics.mean(bot_xs))/c['h']
                diff=d_slant-t_slant
                if abs(diff)>0.09:
                    excess=diff-math.copysign(0.07,diff)
                    corr=max(-0.22,min(0.22,0.75*excess))
                    mid_y=0.5*(c['miny']+c['maxy'])
                    for idx_st in c['indices']:
                        positions[idx_st]=[(px+corr*(py-mid_y),py) for px,py in positions[idx_st]]
            # Soft '7' crossbar stem-crossing repair when a middle bar drifted off its stem
            if '7' in content and digit_comps:
                for c in digit_comps:
                    if len(c['indices'])<2 or c['h']<1.0:
                        continue
                    main_idx=max(c['indices'],key=lambda i:max(p[1] for p in positions[i])-min(p[1] for p in positions[i]))
                    main_st=positions[main_idx]
                    c_miny_7=min(p[1] for idx_st in c['indices'] for p in positions[idx_st])
                    c_maxy_7=max(p[1] for idx_st in c['indices'] for p in positions[idx_st])
                    c_h_7=max(1.0,c_maxy_7-c_miny_7)
                    for idx_st in c['indices']:
                        if idx_st==main_idx:
                            continue
                        st=positions[idx_st]
                        sxs=[p[0] for p in st]; sys_=[p[1] for p in st]
                        bw,bh=max(sxs)-min(sxs),max(sys_)-min(sys_)
                        mid_yb=0.5*(min(sys_)+max(sys_))
                        if bh<0.26*c_h_7 and bw>=0.22*c_h_7 and c_miny_7+0.22*c_h_7<=mid_yb<=c_maxy_7-0.22*c_h_7:
                            near_x=[p[0] for p in main_st if abs(p[1]-mid_yb)<=0.22*c_h_7]
                            stem_x=statistics.mean(near_x) if near_x else 0.5*(min(p[0] for p in main_st)+max(p[0] for p in main_st))
                            if min(sxs)>stem_x-0.04*c_h_7 or max(sxs)<stem_x+0.04*c_h_7:
                                dx_7=stem_x-0.5*(min(sxs)+max(sxs))
                                positions[idx_st]=[(px+dx_7,py) for px,py in st]
            # Snap interior decimal dots cleanly near digit baseline
            smeta=_sboxes(positions)
            if digit_comps and len(positions)>=2:
                dig_minx=min(min(p[0] for idx_st in c['indices'] for p in positions[idx_st]) for c in digit_comps)
                dig_maxx=max(max(p[0] for idx_st in c['indices'] for p in positions[idx_st]) for c in digit_comps)
                bl_dot=statistics.median(max(p[1] for idx_st in c['indices'] for p in positions[idx_st]) for c in digit_comps)
                for m in smeta:
                    if (m['h']<0.28*core_d and m['w']<0.35*core_d
                            and not (m['w']>0.26*core_d and m['w']>1.8*max(m['h'],0.02))
                            and 0.5*(m['miny']+m['maxy'])>=bl_dot-0.35*core_d):
                        xmid=0.5*(m['minx']+m['maxx'])
                        if dig_minx+0.05*core_d<xmid<dig_maxx-0.05*core_d:
                            dy_dot=(bl_dot-0.04*core_d)-m['maxy']
                            if abs(dy_dot)>0.05*core_d:
                                positions[m['idx']]=[(px,py+dy_dot) for px,py in positions[m['idx']]]

        # Pass 2d-b: Enforce minimum inter-character and decimal-dot clearance for numeric & short symbol tokens
        if (is_numeric or is_short_sym) and len(content)>=2 and len(positions)>=2:
            pts_c=[p for st in positions for p in st]
            ys_c=sorted(p[1] for p in pts_c)
            core_c=max(1.0,ys_c[int(.85*(len(ys_c)-1))]-ys_c[int(.15*(len(ys_c)-1))])
            minx_c,maxx_c=min(p[0] for p in pts_c),max(p[0] for p in pts_c)
            span_c=max(1.0,maxx_c-minx_c)
            lead_minus_c=content.lstrip().startswith('-')
            cmeta=[]
            for idx_p,st in enumerate(positions):
                sxs=[p[0] for p in st]; sys_=[p[1] for p in st]
                cmeta.append({'idx':idx_p,'minx':min(sxs),'maxx':max(sxs),'miny':min(sys_),'maxy':max(sys_),
                              'w':max(sxs)-min(sxs),'h':max(sys_)-min(sys_),'xmid':0.5*(min(sxs)+max(sxs))})
            dig_bounds=[m for m in cmeta if m['h']>=0.28*core_c]
            bl_est=statistics.median(m['maxy'] for m in dig_bounds) if dig_bounds else max(m['maxy'] for m in cmeta)
            dots_c=[
                m for m in cmeta
                if m['h']<0.28*core_c and m['w']<0.35*core_c
                and not (m['w']>0.26*core_c and m['w']>1.8*max(m['h'],0.02))
                and 0.5*(m['miny']+m['maxy'])>=bl_est-0.30*core_c
            ]
            dot_idxs=set()
            if is_numeric and dig_bounds:
                d_lo=min(m['minx'] for m in dig_bounds); d_hi=max(m['maxx'] for m in dig_bounds)
                for dm in dots_c:
                    if d_lo+0.05*core_c<dm['xmid']<d_hi-0.05*core_c:
                        dot_idxs.add(dm['idx'])
            minus_idxs=set()
            if is_numeric and lead_minus_c:
                for m in cmeta:
                    if m['idx'] not in dot_idxs and m['h']<0.30*core_c and m['minx']<=minx_c+0.22*span_c:
                        minus_idxs.add(m['idx'])
            main_strokes=[
                m for m in cmeta
                if m['idx'] not in dot_idxs
                and m['idx'] not in minus_idxs
                and m['h']>=0.28*core_c
                and not (m['h']<0.28*core_c and m['w']>1.15*core_c)
            ]
            c_clusters=[]
            for m in sorted(main_strokes,key=lambda item:item['minx']):
                if not c_clusters:
                    c_clusters.append({'indices':[m['idx']],'minx':m['minx'],'maxx':m['maxx'],'w':max(0.05,m['w']),'is_dot':False,'is_minus':False})
                else:
                    prev_cl=c_clusters[-1]
                    overlap=min(prev_cl['maxx'],m['maxx'])-max(prev_cl['minx'],m['minx'])
                    contained=(m['minx']>=prev_cl['minx']-0.02*core_c and m['maxx']<=prev_cl['maxx']+0.02*core_c)
                    if contained or overlap>=0.32*min(prev_cl['w'],max(0.05,m['w'])):
                        prev_cl['indices'].append(m['idx'])
                        prev_cl['minx']=min(prev_cl['minx'],m['minx'])
                        prev_cl['maxx']=max(prev_cl['maxx'],m['maxx'])
                        prev_cl['w']=max(0.05,prev_cl['maxx']-prev_cl['minx'])
                    else:
                        c_clusters.append({'indices':[m['idx']],'minx':m['minx'],'maxx':m['maxx'],'w':max(0.05,m['w']),'is_dot':False,'is_minus':False})
            if c_clusters:
                assigned=set(idx_s for cl in c_clusters for idx_s in cl['indices'])|dot_idxs|minus_idxs
                for m in cmeta:
                    if m['idx'] in assigned:
                        continue
                    host=min(c_clusters,key=lambda cl:abs(0.5*(cl['minx']+cl['maxx'])-m['xmid']))
                    host['indices'].append(m['idx'])
                    host['minx']=min(host['minx'],m['minx'])
                    host['maxx']=max(host['maxx'],m['maxx'])
                    host['w']=max(0.05,host['maxx']-host['minx'])
                for di in dot_idxs:
                    dm=cmeta[di]
                    c_clusters.append({'indices':[di],'minx':dm['minx'],'maxx':dm['maxx'],'w':max(0.05,dm['w']),'is_dot':True,'is_minus':False})
                for mi in minus_idxs:
                    mm=cmeta[mi]
                    c_clusters.append({'indices':[mi],'minx':mm['minx'],'maxx':mm['maxx'],'w':max(0.05,mm['w']),'is_dot':False,'is_minus':True})
                c_clusters.sort(key=lambda cl:0.5*(cl['minx']+cl['maxx']))
                if len(c_clusters)>=2:
                    cl_shift=[0.0]*len(positions)
                    cum_dx=0.0
                    prev_cl=c_clusters[0]
                    for curr_cl in c_clusters[1:]:
                        gap_x=curr_cl['minx']-prev_cl['maxx']
                        if curr_cl['is_dot'] or prev_cl['is_dot']:
                            if gap_x<0.10*core_c:
                                cum_dx+=(0.13*core_c-gap_x)
                        elif curr_cl['is_minus'] or prev_cl['is_minus']:
                            if gap_x<0.13*core_c:
                                cum_dx+=(0.15*core_c-gap_x)
                        elif is_numeric:
                            if gap_x<0.16*core_c:
                                cum_dx+=(0.19*core_c-gap_x)
                        elif gap_x<0.09*core_c:
                            cum_dx+=(0.11*core_c-gap_x)
                        for idx_s in curr_cl['indices']:
                            cl_shift[idx_s]=cum_dx
                        prev_cl=curr_cl
                    if cum_dx>1e-6:
                        positions=[[(px+sh,py) for px,py in st] for st,sh in zip(positions,cl_shift)]

        # Pass 2e: Anti-crush letter clearance & floating-bar pull-down for multi-letter words
        if is_single_word and not is_numeric and not is_short_sym and len(content)>=3 and len(positions)>=2:
            pts_w=[p for st in positions for p in st]
            ys_w=sorted(p[1] for p in pts_w)
            core_w=max(1.0,ys_w[int(.85*(len(ys_w)-1))]-ys_w[int(.15*(len(ys_w)-1))])
            wmeta=[]
            for idx_p,st in enumerate(positions):
                sxs=[p[0] for p in st]; sys_=[p[1] for p in st]
                wmeta.append({'idx':idx_p,'minx':min(sxs),'maxx':max(sxs),'miny':min(sys_),'maxy':max(sys_),
                              'w':max(sxs)-min(sxs),'h':max(sys_)-min(sys_),'xmid':0.5*(min(sxs)+max(sxs))})
            w_body=[
                m for m in wmeta
                if m['h']>=0.28*core_w
                and not (m['h']<0.26*core_w and m['w']>1.65*max(m['h'],0.02))
            ]
            w_cl=[]
            for m in sorted(w_body,key=lambda item:item['minx']):
                if not w_cl:
                    w_cl.append({'indices':[m['idx']],'body_miny':m['miny'],'body_maxy':m['maxy'],'minx':m['minx'],'maxx':m['maxx'],'w':max(0.05,m['w'])})
                else:
                    prev_cl=w_cl[-1]
                    overlap=min(prev_cl['maxx'],m['maxx'])-max(prev_cl['minx'],m['minx'])
                    if m['w']<0.22*core_w:
                        strict_in=(m['minx']>=prev_cl['minx']+0.08*prev_cl['w'] and m['maxx']<=prev_cl['maxx']-0.08*prev_cl['w'])
                        both_narrow=(prev_cl['w']<0.22*core_w and overlap>=0.45*min(prev_cl['w'],max(0.05,m['w'])))
                        same_char=(strict_in or both_narrow)
                    else:
                        contained=(m['minx']>=prev_cl['minx']-0.02*core_w and m['maxx']<=prev_cl['maxx']+0.02*core_w)
                        same_char=(contained or overlap>=0.28*min(prev_cl['w'],max(0.05,m['w'])))
                    if same_char:
                        prev_cl['indices'].append(m['idx'])
                        prev_cl['body_miny']=min(prev_cl['body_miny'],m['miny'])
                        prev_cl['body_maxy']=max(prev_cl['body_maxy'],m['maxy'])
                        prev_cl['minx']=min(prev_cl['minx'],m['minx'])
                        prev_cl['maxx']=max(prev_cl['maxx'],m['maxx'])
                        prev_cl['w']=max(0.05,prev_cl['maxx']-prev_cl['minx'])
                    else:
                        w_cl.append({'indices':[m['idx']],'body_miny':m['miny'],'body_maxy':m['maxy'],'minx':m['minx'],'maxx':m['maxx'],'w':max(0.05,m['w'])})
            if w_cl:
                attached_w=set(idx_s for cl in w_cl for idx_s in cl['indices'])
                # Merge two narrow vertical stems bridged by a middle crossbar (e.g., 'H') into one cluster
                horiz_bars=[
                    m for m in wmeta
                    if m['idx'] not in attached_w
                    and m['h']<0.28*core_w and m['w']>=0.20*core_w and m['w']>1.5*max(m['h'],0.02)
                ]
                for bm in horiz_bars:
                    if bm['idx'] in attached_w:
                        continue
                    ymid_b=0.5*(bm['miny']+bm['maxy'])
                    for k in range(len(w_cl)-1):
                        c1,c2=w_cl[k],w_cl[k+1]
                        if c1['w']<0.45*core_w and c2['w']<0.45*core_w and (c2['minx']-c1['maxx'])<0.75*core_w:
                            sy_lo=min(c1['body_miny'],c2['body_miny'])
                            sy_hi=max(c1['body_maxy'],c2['body_maxy'])
                            sh_span=max(1.0,sy_hi-sy_lo)
                            if (bm['minx']<=c1['maxx']+0.18*core_w and bm['maxx']>=c2['minx']-0.18*core_w
                                    and sy_lo+0.20*sh_span<=ymid_b<=sy_lo+0.80*sh_span):
                                c1['indices'].extend(c2['indices'])
                                c1['indices'].append(bm['idx'])
                                c1['body_miny']=sy_lo
                                c1['body_maxy']=sy_hi
                                c1['minx']=min(c1['minx'],c2['minx'],bm['minx'])
                                c1['maxx']=max(c1['maxx'],c2['maxx'],bm['maxx'])
                                c1['w']=max(0.05,c1['maxx']-c1['minx'])
                                w_cl.pop(k+1)
                                attached_w.add(bm['idx'])
                                break
                for m in wmeta:
                    if m['idx'] in attached_w:
                        continue
                    is_bar=(m['h']<0.26*core_w and m['w']>1.65*max(m['h'],0.02))
                    if is_bar:
                        spine_cands=[cl for cl in w_cl if cl['minx']-0.18*core_w<=m['minx']<=cl['maxx']+0.16*core_w]
                        host=min(spine_cands,key=lambda cl:cl['minx']) if spine_cands else min(w_cl,key=lambda cl:abs(0.5*(cl['minx']+cl['maxx'])-m['xmid']))
                        if spine_cands and m['w']>0.72*core_w:
                            x0_b=m['minx']
                            max_right=host['minx']+0.72*core_w
                            if m['maxx']>max_right and (m['maxx']-x0_b)>1e-6:
                                sx_b=(max_right-x0_b)/(m['maxx']-x0_b)
                                positions[m['idx']]=[(x0_b+(px-x0_b)*sx_b,py) for px,py in positions[m['idx']]]
                                m['maxx']=max_right
                                m['w']=max_right-x0_b
                    else:
                        host=min(w_cl,key=lambda cl:abs(0.5*(cl['minx']+cl['maxx'])-m['xmid']))
                    if (m['h']<0.24*core_w and m['w']>=0.22*core_w
                            and m['w']>1.8*max(m['h'],0.02)
                            and m['maxy']<host['body_miny']-0.16*core_w):
                        dy_bar=(host['body_miny']-0.04*core_w)-m['maxy']
                        positions[m['idx']]=[(px,py+dy_bar) for px,py in positions[m['idx']]]
                    host['indices'].append(m['idx'])
                    host['minx']=min(host['minx'],m['minx'])
                    host['maxx']=max(host['maxx'],m['maxx'])
                    host['w']=max(0.05,host['maxx']-host['minx'])
                w_cl.sort(key=lambda cl:0.5*(cl['minx']+cl['maxx']))
                # Soft capital-height guard: ensure initial capital is clearly taller than lowercase x-height
                if content[0].isupper() and any(c in 'acemnorsuvwxz' for c in content[1:]) and len(w_cl)>=2:
                    cap_cl=w_cl[0]
                    cap_pts=[p for idx_s in cap_cl['indices'] for p in positions[idx_s]]
                    cap_miny=min(p[1] for p in cap_pts)
                    cap_maxy=max(p[1] for p in cap_pts)
                    cap_h=max(0.5,cap_maxy-cap_miny)
                    low_hs=[]
                    for oc in w_cl[1:]:
                        o_pts=[p for idx_s in oc['indices'] for p in positions[idx_s]]
                        if o_pts:
                            low_hs.append(max(p[1] for p in o_pts)-min(p[1] for p in o_pts))
                    if low_hs:
                        low_hs.sort()
                        low_xh=low_hs[len(low_hs)//3]
                        if low_xh>0.5 and cap_h<1.38*low_xh:
                            sy_cap=min(1.55,(1.52*low_xh)/cap_h)
                            sx_cap=sy_cap**0.55
                            x0_c=cap_cl['minx']
                            for idx_s in cap_cl['indices']:
                                positions[idx_s]=[(x0_c+(px-x0_c)*sx_cap,cap_maxy+(py-cap_maxy)*sy_cap) for px,py in positions[idx_s]]
                            cap_cl['maxx']=x0_c+cap_cl['w']*sx_cap
                            cap_cl['w']=max(0.05,cap_cl['maxx']-cap_cl['minx'])
                if len(w_cl)>=2:
                    has_cap_init=content[0].isupper()
                    w_shift=[0.0]*len(positions)
                    cum_wx=0.0
                    prev_cl=w_cl[0]
                    for cl_i,curr_cl in enumerate(w_cl[1:],start=1):
                        gap_x=curr_cl['minx']-prev_cl['maxx']
                        is_after_cap=(cl_i==1 and has_cap_init)
                        has_narrow_stem=(prev_cl['w']<0.22*core_w or curr_cl['w']<0.22*core_w)
                        if has_narrow_stem:
                            min_gap=0.075*core_w
                            tgt_gap=0.115*core_w
                        else:
                            min_gap=(0.06 if is_after_cap else 0.035)*core_w
                            tgt_gap=(0.10 if is_after_cap else 0.075)*core_w
                        if gap_x<min_gap:
                            cum_wx+=(tgt_gap-gap_x)
                        for idx_s in curr_cl['indices']:
                            w_shift[idx_s]=cum_wx
                        prev_cl=curr_cl
                    if cum_wx>1e-6:
                        positions=[[(px+sh,py) for px,py in st] for st,sh in zip(positions,w_shift)]

        # 4. Consistent core-height scaling + soft ascender/descender guards + open X spacing
        points=[p for path in positions for p in path]
        minx,miny=min(p[0] for p in points),min(p[1] for p in points)
        maxx,maxy=max(p[0] for p in points),max(p[1] for p in points)
        raw_h=max(maxy-miny,.01)
        ys_all=sorted(p[1] for p in points)
        core_post=max(1.0,ys_all[int(.85*(len(ys_all)-1))]-ys_all[int(.15*(len(ys_all)-1))])
        post_non_tiny=[st for st in positions if (max(p[1] for p in st)-min(p[1] for p in st))>=0.28*core_post] or positions
        post_base_cands=_baseline_strokes(post_non_tiny,lambda st:max(p[1] for p in st))
        post_med_bot=statistics.median(max(p[1] for p in st) for st in post_base_cands)
        post_anchors=[max(p[1] for p in st) for st in post_base_cands if abs(max(p[1] for p in st)-post_med_bot)<=0.30*core_post]
        true_baseline=statistics.median(post_anchors) if post_anchors else post_med_bot

        unit_h=getattr(self.personal_pen,'unit_height',None) if self.personal_pen is not None else None
        if unit_h:
            has_asc=any(c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789bdfhklt' for c in content)
            stroke_tops=sorted(min(p[1] for p in st) for st in post_non_tiny)
            s_fixed=(height*0.68)/(unit_h*0.56)
            if is_numeric or is_short_sym:
                top_ref=statistics.median(stroke_tops) if is_numeric else stroke_tops[int(0.15*(len(stroke_tops)-1))]
                body_h=max(1.0,true_baseline-top_ref)
                target_body_px=height*(0.62 if (is_numeric or has_asc) else 0.40)
                s_meas=target_body_px/body_h
                scale_y=max(0.65*s_fixed,min(1.48*s_fixed,0.72*s_meas+0.28*s_fixed))
            else:
                top_ref=stroke_tops[int(0.15*(len(stroke_tops)-1))] if has_asc else statistics.median(stroke_tops)
                body_h=max(1.0,true_baseline-top_ref)
                target_body_px=height*(0.64 if has_asc else 0.39)
                s_meas=target_body_px/body_h
                scale_y=max(0.92*s_fixed,min(1.08*s_fixed,0.25*s_meas+0.75*s_fixed))
        else:
            body_h=max(1.0,true_baseline-ys_all[int(.12*(len(ys_all)-1))])
            scale_y=(height*0.58)/body_h
            scale_y=min(height*1.35/raw_h,max(height*0.50/raw_h,scale_y))

        eff_row=row_spacing if (row_spacing and height<=row_spacing*1.05) else None
        max_asc_px=(eff_row-4.0) if eff_row is not None else (height*0.95)
        if (true_baseline-miny)*scale_y>max_asc_px and (true_baseline-miny)>1e-6:
            asc_thresh=true_baseline-(max_asc_px*0.78)/scale_y
            max_asc_units=max_asc_px/scale_y
            top_cap=true_baseline-max_asc_units
            if asc_thresh>miny+1e-6:
                asc_ratio=(max_asc_units*0.22)/(asc_thresh-miny)
                positions=[[(px,(asc_thresh-(asc_thresh-py)*asc_ratio) if py<asc_thresh else py) for px,py in st] for st in positions]
                miny=top_cap

        max_desc_px=(eff_row*0.26) if eff_row is not None else (height*0.34)
        if (maxy-true_baseline)*scale_y>max_desc_px and (maxy-true_baseline)>1e-6:
            max_desc=max_desc_px/scale_y
            ratio=max_desc/(maxy-true_baseline)
            positions=[[(px,(true_baseline+(py-true_baseline)*ratio) if py>true_baseline else py) for px,py in st] for st in positions]

        raw_w=max(maxx-minx,.01)
        is_numeric=any(c.isdigit() for c in content) and all(c in '0123456789.-,' for c in content)
        scale_x=scale_y*(1.16 if is_numeric else 1.12)
        eff_chars=sum(0.55 if c in "iljt1I.,!|'-" else (1.25 if c in 'mwMW' else 1.0) for c in content)
        if not is_numeric and len(content)>=3 and raw_w>0.5 and eff_chars>0.5:
            ideal_adv=eff_chars*height*0.43
            cur_adv=raw_w*scale_x
            lo_band,hi_band=0.86*ideal_adv,1.14*ideal_adv
            if cur_adv<lo_band:
                target_adv=cur_adv+0.70*(lo_band-cur_adv)
                scale_x=max(0.88*scale_y,min(1.32*scale_y,target_adv/raw_w))
            elif cur_adv>hi_band:
                target_adv=cur_adv-0.70*(cur_adv-hi_band)
                scale_x=max(0.88*scale_y,min(1.32*scale_y,target_adv/raw_w))
        min_adv=eff_chars*height*(0.42 if is_numeric else 0.36)
        if raw_w*scale_x<min_adv and raw_w>0.5:
            scale_x=min(scale_y*(1.35 if is_numeric else 1.32),min_adv/raw_w)

        scaled_paths=[[((px-minx)*scale_x,(py-miny)*scale_y) for px,py in path] for path in positions]
        if content.strip()=='-':
            baseline_y=(maxy-miny)*scale_y*0.5+height*0.30
        else:
            baseline_y=(true_baseline-miny)*scale_y
        return scaled_paths,raw_w*scale_x,baseline_y

    def neural(self,content,height):
        paths,advance,_=self._neural_aligned(content,height)
        return paths,advance

    def glyph(self,char,x,y,width,height):
        personal=marks.personal_paths(self.store,self.profile,char,self.rng,target_w=width,target_h=height)
        if personal:
            paths=personal
            var_ovr=None
        elif char in CHARS and not char.isspace() and (char.isalnum() or marks.symbol_paths(char) is None):
            paths,advance,ink_bl=self._neural_aligned(char,height)
            factor=min(1,width/max(advance,.01))
            paths=marks.humanize_neural_paths(paths,self.rng,self.style,self.dynamics,allow_tilt=self.spec['paper']['style']!='lined',subtle=True)
            draw_x=x+max(0.0,0.5*(width-advance*factor))
            target_bl=y+height*0.78
            draw_y=max(y-height*0.10,min(y+height*0.90,target_bl-ink_bl*factor))
            sw=self.style.get('width',1.1)*max(0.65,min(1.0,height/18.0))
            for path in paths:self.emit(path,draw_x,draw_y,factor,factor,variation=False,stroke_width=sw)
            return
        else:
            paths=marks.symbol_paths(char)
            if paths is None:
                raise InvalidInput(f'Add a labeled reference for the symbol “{char}” to generate this equation.')
            var_ovr=min(0.45,self.style.get('variation',0.65)*0.72)
            if char not in CHARS:
                warning=f'Provisional symbol: {char}. Add your own example to refine its shape.'
                if warning not in self.warnings:self.warnings.append(warning)
        for path in paths:self.emit(path,x,y,width,height,variation_override=var_ovr)

    def write_run(self,content,x,y,size=18,max_width=690,baseline_y=None,row_spacing=None,center=False):
        if not content.strip():return 0.0
        personal=marks.personal_paths(self.store,self.profile,content,self.rng)
        if personal:
            w=min(max_width,size*len(content)*.55)
            draw_y=(baseline_y-size) if baseline_y is not None else y
            for path in personal:self.emit(path,x,draw_y,w,size)
            return w
        unsupported=[c for c in content if c not in CHARS]
        if not unsupported:
            allow_tilt=self.spec['paper']['style']!='lined'
            variation=self.style.get('variation',.65)
            models_dir=self.store.root/'models'
            if self.personal_pen is None and has_personal_checkpoint(models_dir,self.profile['id']):
                self.personal_pen=PersonalStrokePen(personal_checkpoint_path(models_dir,self.profile['id']))
            # Word-by-word synthesis for personal Luhman pen gives consistent x-height and even human word spacing
            if ' ' in content and self.personal_pen is not None and getattr(self.personal_pen,'is_luhman',False):
                words=[w for w in content.split(' ') if w]
                if len(words)>1:
                    cx=x
                    rem=max_width
                    target_bl=baseline_y if baseline_y is not None else (y+size*.74)
                    for word in words:
                        word_bl=target_bl+(self.rng.uniform(-0.55,0.55)*variation if allow_tilt else 0.0)
                        used_w=self.write_run(word,cx,y,size,rem,baseline_y=word_bl,row_spacing=row_spacing)
                        gap=size*(.50+self.rng.uniform(-.04,.04)*variation)
                        cx+=used_w+gap
                        rem=max(8,max_width-(cx-x))
                        if rem<=12:break
                    return cx-x
            # Balanced 16-24 char phrase windowing for base NeuralPen fallback
            if len(content)>26 and ' ' in content:
                target_len=max(16,min(24,math.ceil(len(content)/max(2,round(len(content)/20)))))
                words=content.split(' ')
                chunks,buf=[],''
                for w in words:
                    cand=(buf+' '+w).strip()
                    if buf and len(cand)>target_len:
                        chunks.append(buf);buf=w
                    else:
                        buf=cand
                if buf:chunks.append(buf)
                if len(chunks)>1:
                    cx=x
                    rem=max_width
                    target_bl=baseline_y if baseline_y is not None else (y+size*.74)
                    for chunk in chunks:
                        used_w=self.write_run(chunk,cx,y,size,rem,baseline_y=target_bl,row_spacing=row_spacing)
                        gap=size*(.42+self.rng.uniform(-.04,.06)*variation)
                        cx+=used_w+gap
                        rem=max(8,max_width-(cx-x))
                        if rem<=12:break
                    return cx-x
            paths,advance,ink_bl=self._neural_aligned(content,size,row_spacing=row_spacing)
            scale=min(1,max_width/max(advance,.01))
            paths=marks.humanize_neural_paths(paths,self.rng,self.style,self.dynamics,allow_tilt=allow_tilt,subtle=True)
            draw_x=(x+max(0.0,0.45*(max_width-advance*scale))) if center else x
            draw_y=((baseline_y-1.2)-ink_bl*scale) if baseline_y is not None else y
            sw=self.style.get('width',1.1)*max(0.65,min(1.0,size/18.0))
            for path in paths:self.emit(path,draw_x,draw_y,scale,scale,variation=False,stroke_width=sw)
            return advance*scale
        # Split only at unsupported symbols; letter connections within each run remain generative.
        start_x=x
        portions=re.findall(r'['+re.escape(CHARS)+r']+|[^'+re.escape(CHARS)+r']',content)
        for portion in portions:
            if len(portion)==1 and portion not in CHARS:
                pad=size*.14
                sym_w=min(max_width,size*.58)
                sym_y=(baseline_y-size*.86) if baseline_y is not None else y
                self.glyph(portion,x+pad,sym_y,max(4.0,sym_w-pad),size*.86)
                portion_width=sym_w+pad
            elif portion.strip():
                portion_width=self.write_run(portion,x,y,size,max_width,baseline_y=baseline_y,row_spacing=row_spacing)
            else:
                portion_width=min(max_width,size*.35*len(portion))
            x+=portion_width
            max_width=max(1,max_width-portion_width)
        return x-start_x

    def paragraph(self,block,slot=None):
        slot=slot or LayoutSlot(0,52.0,690.0)
        base_x=slot.x
        avail_w=slot.width
        size=self.style.get('height',18)*(1.45 if block['kind']=='heading' else 1)
        is_lined=self.spec['paper']['style']=='lined'
        spacing=max(self.spec['paper']['spacing'],size*(1.32 if is_lined else 1.48))
        if is_lined:
            rule=self.spec['paper']['spacing']
            self.y=74+math.ceil(max(0,self.y-74)/rule)*rule
            spacing=math.ceil(spacing/rule)*rule
        elif self.spec['paper']['style']=='grid' and spacing<=28:
            rule=self.spec['paper']['spacing']
            spacing=math.ceil(spacing/rule)*rule
        limit=min(85,max(10,int((avail_w-12.0)/(size*.64))))
        use_jit=(not is_lined) and avail_w>=500.0
        margin_jit=self.layout_style.get('margin_jitter',4.0)*self.style.get('variation',.65) if use_jit else 0.0
        line_jit=0.0 if is_lined else self.layout_style.get('line_spacing_jitter',2.0)*self.style.get('variation',.65)
        for paragraph in block['text'].split('\n'):
            if not paragraph:
                self.y+=spacing;continue
            lines=textwrap.wrap(paragraph,width=limit,replace_whitespace=False,break_on_hyphens=False)
            for content in lines:
                self.check();self.ensure_space(spacing)
                indent=len(content)-len(content.lstrip(' '))
                dx=self.rng.uniform(-margin_jit*.5,margin_jit) if margin_jit else 0.0
                dy=self.rng.uniform(-line_jit*.4,line_jit*.6) if line_jit else 0.0
                start_x=max(24.0,base_x+dx+indent*size*.55)
                target_bl=self.y if is_lined else (self.y-size*.15+dy)
                row_sp=self.spec['paper']['spacing'] if self.spec['paper']['style'] in ('lined','grid') else None
                self.write_run(content.lstrip(' '),start_x,self.y-size+dy,size,max(40,avail_w-dx-indent*size*.55),baseline_y=target_bl,row_spacing=row_sp)
                self.y+=spacing+(self.rng.uniform(-line_jit*.35,line_jit*.35) if line_jit else 0.0)
        if block['kind']=='heading':
            self.y+=6

    def equation(self,block,slot=None):
        slot=slot or LayoutSlot(0,52.0,690.0)
        scale=min(1,slot.width/max(1,block['width']),900/max(1,block['height']))
        height=block['height']*scale
        eq_w=block['width']*scale
        base_x=slot.x
        if slot.align=='center':
            base_x+=max(0.0,(slot.width-eq_w)*0.5)
        elif slot.align=='right':
            base_x+=max(0.0,slot.width-eq_w)
        self.ensure_space(height+24)
        y=self.y
        overshoot=self.layout_style.get('overshoot',1.4)*self.style.get('variation',.65)*.5
        tokens=block['tokens']
        consumed_rules=set()
        paired_rules={}
        for idx_s,tok in enumerate(tokens):
            if tok['rule'] or tok['text'].strip()!='√':
                continue
            sx,sy=base_x+tok['x']*scale,y+tok['y']*scale
            sw,sh=max(.8,tok['width']*scale),max(1,tok['height']*scale)
            best_r=None
            for idx_r,rtok in enumerate(tokens):
                if idx_r in consumed_rules or not rtok['rule']:
                    continue
                rx,ry=base_x+rtok['x']*scale,y+rtok['y']*scale
                rw=max(.8,rtok['width']*scale)
                if (sx+sw*0.40)<=rx<=(sx+sw+8.0) and (sy-4.0)<=ry<=(sy+sh*0.30) and rw>1.0:
                    if best_r is None or abs(rx-(sx+sw))<abs((base_x+tokens[best_r]['x']*scale)-(sx+sw)):
                        best_r=idx_r
            if best_r is not None:
                consumed_rules.add(best_r)
                paired_rules[idx_s]=best_r
        sqrt_var=min(0.45,self.style.get('variation',0.65)*0.72)
        for idx_t,token in enumerate(tokens):
            self.check()
            if idx_t in consumed_rules:
                continue
            x,top=base_x+token['x']*scale,y+token['y']*scale
            w,h=max(.8,token['width']*scale),max(1,token['height']*scale)
            if idx_t in paired_rules:
                rtok=tokens[paired_rules[idx_t]]
                rx,ry=base_x+rtok['x']*scale,y+rtok['y']*scale
                rw=max(.8,rtok['width']*scale)
                rule_right=max(x+w*0.95,rx+rw)
                bar_y=min(top+0.22*h,max(top,ry))
                if not marks.personal_paths(self.store,self.profile,'√',self.rng):
                    warning='Provisional symbol: √. Add your own example to refine its shape.'
                    if warning not in self.warnings:self.warnings.append(warning)
                radical=marks.polyline([
                    (x+0.04*w,top+0.55*h),(x+0.18*w,top+0.48*h),
                    (x+0.38*w,top+0.92*h),(x+0.66*w,bar_y),
                    (rule_right,bar_y),(rule_right+1.5,bar_y+2.2),
                ])
                self.emit(radical,0,0,variation=True,pin=False,overshoot=overshoot*0.4,variation_override=sqrt_var)
                continue
            if token['rule']:
                self.emit(marks.line((0,0),(w,0)),x,top,pin=False,overshoot=overshoot)
            else:
                value=token['text'].strip()
                if len(value)>=2 and all(c in CHARS and not c.isspace() for c in value):
                    self.write_run(value,x,top,h,w,baseline_y=top+h*0.78,center=True)
                else:
                    for index,char in enumerate(value):
                        self.glyph(char,x+w*index/max(1,len(value)),top,w/max(1,len(value)),h)
        self.y+=height+24

    def plot(self,block,slot=None):
        slot=slot or LayoutSlot(0,52.0,690.0,plot_classic=True)
        labels=bool(block.get('labels'))
        if slot.plot_classic:
            plot_w,plot_h=620.0,240.0
            x=64.0
            x_divs,y_divs=10,6
            x_label_indices=(0,2,4,6,8,10)
            label_size=12.5
            end_gap=45.0
        else:
            plot_w=max(180.0,min(620.0,slot.width-(28.0 if labels else 14.0)))
            plot_h=max(125.0,min(230.0,round(plot_w*(0.56 if plot_w<=380.0 else 0.46))))
            x_pad=14.0 if labels else 7.0
            slack=max(0.0,slot.width-(plot_w+2.0*x_pad))
            align_off=slack*0.5 if slot.align=='center' else (slack if slot.align=='right' else 0.0)
            x=slot.x+x_pad+align_off
            if plot_w>=460.0:
                x_divs,x_label_indices=10,(0,2,4,6,8,10)
            elif plot_w>=300.0:
                x_divs,x_label_indices=6,(0,2,4,6)
            else:
                x_divs,x_label_indices=4,(0,2,4)
            y_divs=6 if plot_h>=200.0 else 4
            label_size=11.0 if plot_w<380.0 else 12.5
            end_gap=40.0 if labels else 26.0
        self.ensure_space(plot_h+end_gap)
        geometry=plot_segments(block,plot_w,plot_h)
        y=self.y
        var=self.style.get('variation',.65)
        intensity=max(0.0,min(1.6,var/0.65))
        base_w=self.style.get('width',1.1)
        overshoot=self.layout_style.get('overshoot',1.4)*var
        if slot.plot_classic:
            local_bounds=(-x+8.0,786.0-x,-y+8.0,1115.0-y)
        else:
            local_bounds=(max(8.0,slot.x-6.0)-x,min(786.0,slot.x+slot.width+6.0)-x,-y+8.0,1115.0-y)
        xmin,xmax,ymin,ymax=geometry['range']
        axis_y=plot_h-(0-ymin)/(ymax-ymin)*plot_h if ymin<=0<=ymax else plot_h
        axis_x=(0-xmin)/(xmax-xmin)*plot_w if xmin<=0<=xmax else 0

        x_axis_raw,y_axis_raw=geometry['axes'][0],geometry['axes'][1]
        x_axis_path=marks.sketchy_axis(x_axis_raw[0],x_axis_raw[-1],self.rng,variation=var,overshoot=overshoot,bounds=local_bounds)
        y_axis_path=marks.sketchy_axis(y_axis_raw[0],y_axis_raw[-1],self.rng,variation=var,overshoot=overshoot,bounds=local_bounds)
        self.emit(x_axis_path,x,y,variation=False,pin=False,stroke_width=base_w*self.rng.uniform(0.90,1.08),pressure_variation=2.3)
        self.emit(y_axis_path,x,y,variation=False,pin=False,stroke_width=base_w*self.rng.uniform(0.90,1.08),pressure_variation=2.3)

        for i in range(1,x_divs):
            px=plot_w*i/x_divs+self.rng.uniform(-1.5,1.5)*intensity
            ay=marks.sample_axis(x_axis_path,px,axis=0)
            self.emit(marks.sketchy_tick(px,ay,True,self.rng,var),x,y,variation=False,pin=False,
                      stroke_width=base_w*self.rng.uniform(0.85,1.12),pressure_variation=1.6)
        for i in range(1,y_divs):
            py=plot_h*i/y_divs+self.rng.uniform(-1.5,1.5)*intensity
            ax=marks.sample_axis(y_axis_path,py,axis=1)
            self.emit(marks.sketchy_tick(ax,py,False,self.rng,var),x,y,variation=False,pin=False,
                      stroke_width=base_w*self.rng.uniform(0.85,1.12),pressure_variation=1.6)

        for path in geometry['paths']:
            if block.get('mode')=='scatter':
                for px,py in path:
                    jx=px+self.rng.uniform(-1.3,1.3)*intensity
                    jy=py+self.rng.uniform(-1.3,1.3)*intensity
                    rx=self.rng.uniform(1.5,2.6) if intensity>0.01 else 1.9
                    ry=self.rng.uniform(1.4,2.5) if intensity>0.01 else 1.9
                    self.emit(marks.sketchy_ellipse(jx,jy,rx,ry,self.rng,overshoot*.4,16),x,y,variation=True,
                              stroke_width=base_w*self.rng.uniform(0.88,1.15),pressure_variation=1.8)
            elif len(path)>1:
                raw_path=marks.polyline(path) if (not block.get('expression') and len(path)<30) else path
                curved=marks.sketchy_curve(raw_path,self.rng,variation=var,bounds=local_bounds)
                self.emit(curved,x,y,variation=False,pin=False,
                          stroke_width=base_w*self.rng.uniform(1.02,1.15),pressure_variation=2.4)

        if labels:
            x_end_x=x+x_axis_path[-1][0]
            x_end_y=y+x_axis_path[-1][1]
            max_lbl_x=772.0 if slot.plot_classic else min(772.0,slot.x+slot.width-12.0)
            self.write_run('x',min(max_lbl_x,x_end_x+self.rng.uniform(3.0,7.0)*intensity),
                           x_end_y-8.0+self.rng.uniform(-2.0,2.0)*intensity,11.5+self.rng.uniform(-0.8,0.8)*intensity,16)
            y_top_pt=min(y_axis_path,key=lambda pt:pt[1])
            self.write_run('y',x+y_top_pt[0]+10.0+self.rng.uniform(-2.0,2.5)*intensity,
                           max(10.0,y+y_top_pt[1]-14.0+self.rng.uniform(-2.0,1.5)*intensity),
                           11.5+self.rng.uniform(-0.8,0.8)*intensity,16)
            for i in x_label_indices:
                px=plot_w*i/x_divs
                ay=marks.sample_axis(x_axis_path,px,axis=0)
                value=xmin+(xmax-xmin)*i/x_divs
                lh=label_size+self.rng.uniform(-0.8,0.9)*intensity
                lx=x+px-10.0+self.rng.uniform(-2.2,2.2)*intensity
                if not slot.plot_classic:
                    lx=max(slot.x,min(slot.x+slot.width-34.0,lx))
                ly=y+ay+13.0+self.rng.uniform(-1.4,2.0)*intensity
                self.write_run(f'{value:.3g}',lx,ly,lh,48)
            for i in range(1,y_divs):
                py=plot_h*i/y_divs
                if abs(py-axis_y)<=14:
                    continue
                ax=marks.sample_axis(y_axis_path,py,axis=1)
                value=ymax-(ymax-ymin)*i/y_divs
                lh=label_size+self.rng.uniform(-0.8,0.9)*intensity
                lx=x+ax+10.0+self.rng.uniform(-1.6,2.2)*intensity
                ly=y+py-6.0+self.rng.uniform(-1.6,1.6)*intensity
                self.write_run(f'{value:.3g}',lx,ly,lh,48)
        self.mapping[self.block_index]['plotRange']=geometry['range']
        self.y+=plot_h+end_gap

    def diagram(self,block,slot=None):
        slot=slot or LayoutSlot(0,52.0,690.0)
        min_x,min_y,max_x,max_y=slot.content_bbox or diagram_bbox(block)
        cw,ch=max(1.0,max_x-min_x),max(1.0,max_y-min_y)
        native=(slot.x<=52.1 and slot.width>=680.0 and min_x<=40.0 and min_y<=40.0 and max_x<=690.0 and slot.align=='left')
        if native:
            required=max(max(e['y'],e['y']+e['height']) for e in block['elements'])+32
            self.ensure_space(required)
            x,y,s,dx_shift,dy_shift=52.0,self.y,1.0,0.0,0.0
            draw_w=690.0
        else:
            s=min(1.0,slot.width/cw)
            draw_w=cw*s
            required=ch*s+22.0
            self.ensure_space(required)
            slack=max(0.0,slot.width-draw_w)
            align_off=slack*0.5 if slot.align=='center' else (slack if slot.align=='right' else 0.0)
            x,y=slot.x+align_off,self.y
            dx_shift,dy_shift=-min_x,-min_y
        overshoot=self.layout_style.get('overshoot',1.4)*self.style.get('variation',.65)
        roundness=self.layout_style.get('corner_roundness',.25)
        for element in block['elements']:
            self.check()
            px,py=(element['x']+dx_shift)*s,(element['y']+dy_shift)*s
            w,h=element['width']*s,element['height']*s
            shape=element['shape']
            if shape=='circle':
                paths=[marks.sketchy_ellipse(px+w/2,py+h/2,w/2,abs(h)/2,self.rng,overshoot)]
            elif shape=='rectangle':
                paths=marks.sketchy_polygon([(px,py),(px+w,py),(px+w,py+h),(px,py+h)],self.rng,overshoot)
            elif shape=='rounded':
                paths=[marks.sketchy_rounded_rect(px,py,w,abs(h),max(4,min(w,abs(h))*roundness),self.rng,overshoot)]
            elif shape=='triangle':
                paths=marks.sketchy_polygon([(px+w/2,py),(px+w,py+h),(px,py+h)],self.rng,overshoot)
            elif shape=='diamond':
                paths=marks.sketchy_polygon([(px+w/2,py),(px+w,py+h/2),(px+w/2,py+h),(px,py+h/2)],self.rng,overshoot)
            elif shape=='brace':
                mx=px+w*.5
                paths=[marks.polyline([(px+w,py),(mx,py+h*.12),(mx,py+h*.42),(px,py+h*.5),(mx,py+h*.58),(mx,py+h*.88),(px+w,py+h)])]
            elif shape in ('line','arrow','curved_arrow'):
                if shape=='curved_arrow':
                    mx,my=px+w*.5-h*.18,py+h*.5+w*.18
                    paths=[marks.quadratic_curve((px,py),(mx,my),(px+w,py+h))]
                    angle=math.atan2(py+h-my,px+w-mx)
                else:
                    paths=[marks.line((px,py),(px+w,py+h))]
                    angle=math.atan2(h,w)
                if shape in ('arrow','curved_arrow'):
                    a_len=self.rng.uniform(10.5,13.5)
                    b_len=self.rng.uniform(10.5,13.5)
                    a=(px+w-a_len*math.cos(angle-self.rng.uniform(.38,.52)),py+h-a_len*math.sin(angle-self.rng.uniform(.38,.52)))
                    b=(px+w-b_len*math.cos(angle+self.rng.uniform(.38,.52)),py+h-b_len*math.sin(angle+self.rng.uniform(.38,.52)))
                    paths.append(marks.polyline([a,(px+w,py+h),b]))
            else:
                paths=[]
            is_connector = shape in ('line', 'arrow', 'curved_arrow')
            for path in paths:
                self.emit(path, x, y, pin=is_connector, overshoot=0.0 if is_connector else overshoot*.7)
            if element.get('label'):
                lbl=element['label']
                avail_lbl=max(36.0,(slot.x+slot.width)-(x+px)) if not native else max(40.0,685-px)
                if shape in ('rectangle','rounded','circle','diamond'):
                    l_size=min(15.0,max(10.5,abs(h)*0.36))
                    est_w=min(max(30.0,w-16.0),len(lbl)*l_size*0.52)
                    lx=x+px+max(8.0,(w-est_w)*0.5)
                    bl_y=y+py+abs(h)*0.5+l_size*0.30
                    self.write_run(lbl,lx,bl_y-l_size,l_size,min(avail_lbl,max(40,w-16)),baseline_y=bl_y)
                else:
                    self.write_run(lbl,x+px+5,y+py+5,max(11.0,min(14.0,14.0*s if s<0.85 else 14.0)),min(avail_lbl,max(50,w-10)))
        self.y+=required

    def table(self,block,slot=None):
        slot=slot or LayoutSlot(0,52.0,690.0)
        headers=block.get('headers') or []
        rows=block['rows']
        col_count=len(rows[0])
        borders=block.get('borders') or self.layout_style.get('table_borders','open')
        overshoot=self.layout_style.get('overshoot',1.4)*self.style.get('variation',.65)
        nat_w=table_natural_width(block,self.style)
        if slot.plot_classic or slot.span=='full' or len(rows)>8:
            table_w=min(684.0,slot.width)
        else:
            table_w=min(slot.width,max(190.0,nat_w))
        slack=max(0.0,slot.width-table_w)
        left_x=slot.x+(slack*0.5 if slot.align=='center' else (slack if slot.align=='right' else 0.0))
        weights=block.get('columnWidths')
        if not weights:
            weights=[]
            for c in range(col_count):
                longest=max([len(headers[c]) if c<len(headers) else 0]+[len(r[c]) for r in rows])
                weights.append(max(5,longest))
        total_w=sum(weights)
        col_widths=[table_w*w/total_w for w in weights]
        col_xs=[left_x]
        for cw in col_widths[:-1]:col_xs.append(col_xs[-1]+cw)
        text_size=max(12.0,min(17.0,self.style.get('height',18)*.88))

        def measure_row(cells):
            wrapped=[]
            max_lines=1
            for c_idx,cell in enumerate(cells):
                limit=max(4,int((col_widths[c_idx]-14)/(text_size*.55)))
                lines=textwrap.wrap(cell,width=limit,replace_whitespace=False,break_on_hyphens=False) if cell else []
                wrapped.append(lines)
                max_lines=max(max_lines,len(lines))
            return wrapped,max(30.0,max_lines*(text_size*1.32)+12.0)

        def draw_row_text(wrapped,row_y):
            for c_idx,lines in enumerate(wrapped):
                cx=col_xs[c_idx]+7.0+self.rng.uniform(-1.2,1.2)
                for l_idx,line_text in enumerate(lines):
                    if line_text.strip():
                        self.write_run(line_text,cx,row_y+6.0+l_idx*(text_size*1.32),text_size,max(20.0,col_widths[c_idx]-14.0))

        def draw_h_rule(y_pos,double=False):
            self.emit(marks.line((left_x,y_pos),(left_x+table_w,y_pos)),0,0,pin=False,overshoot=overshoot)
            if double:
                self.emit(marks.line((left_x+1.0,y_pos+3.0),(left_x-1.0+table_w,y_pos+2.5)),0,0,pin=False,overshoot=overshoot*.6)

        def draw_v_rules(y_top,y_bot,include_outer):
            indices=range(col_count+1) if include_outer else range(1,col_count)
            for idx in indices:
                vx=left_x+table_w if idx==col_count else col_xs[idx]
                vx+=self.rng.uniform(-1.0,1.0)
                self.emit(marks.line((vx,y_top),(vx,y_bot)),0,0,pin=False,overshoot=overshoot)

        header_measured=measure_row(headers) if headers else None
        first_row_measured=measure_row(rows[0])
        min_needed=(header_measured[1] if header_measured else 0)+first_row_measured[1]+16.0
        self.ensure_space(min(min_needed,980.0))

        section_top=self.y
        if borders=='full':
            draw_h_rule(section_top)
        if header_measured:
            draw_row_text(header_measured[0],self.y)
            self.y+=header_measured[1]
            draw_h_rule(self.y,double=(borders in ('open','minimal')))
            if borders in ('open','minimal'):self.y+=7.0

        for r_idx,row in enumerate(rows):
            self.check()
            wrapped,row_h=measure_row(row)
            if self.y+row_h>1068.0:
                if borders in ('open','full'):
                    draw_v_rules(section_top,self.y,borders=='full')
                if borders=='full':draw_h_rule(self.y)
                self.new_page()
                section_top=self.y
                if borders=='full':draw_h_rule(section_top)
                if header_measured:
                    draw_row_text(header_measured[0],self.y)
                    self.y+=header_measured[1]
                    draw_h_rule(self.y,double=(borders in ('open','minimal')))
                    if borders in ('open','minimal'):self.y+=7.0
            draw_row_text(wrapped,self.y)
            self.y+=row_h
            if borders in ('full','horizontal') and (r_idx<len(rows)-1 or borders=='full'):
                draw_h_rule(self.y)

        if borders in ('open','full'):
            draw_v_rules(section_top,self.y,borders=='full')
        self.y+=14.0

    def tree(self,block,slot=None):
        slot=slot or LayoutSlot(0,52.0,690.0)
        root=copy.deepcopy(block['root'])
        orientation=block.get('orientation') or self.layout_style.get('tree_orientation','top-down')
        node_shape=block.get('nodeShape') or self.layout_style.get('tree_node_shape','underline')
        edge_style=block.get('edgeStyle','curved')
        overshoot=self.layout_style.get('overshoot',1.4)*self.style.get('variation',.65)

        def measure(node):
            children=node.get('children') or []
            if not children:
                node['_leaves']=1;node['_depth']=1;return
            for child in children:measure(child)
            node['_leaves']=sum(c['_leaves'] for c in children)
            node['_depth']=1+max(c['_depth'] for c in children)

        measure(root)
        total_leaves=max(1,root['_leaves'])
        max_depth=max(1,root['_depth'])
        nat_w,_=tree_natural_size(block,self.layout_style)
        span_w=min(680.0,slot.width) if (slot.plot_classic or slot.span=='full') else min(slot.width,nat_w)
        slack=max(0.0,slot.width-span_w)
        left_x=slot.x+(slack*0.5 if slot.align=='center' else (slack if slot.align=='right' else 0.0))

        if orientation=='top-down':
            level_h=min(84.0,max(56.0,420.0/max(1,max_depth)))
            total_h=max(120.0,max_depth*level_h+20.0)
            self.ensure_space(min(980.0,total_h))
            origin_y=self.y+26.0
            node_w=min(138.0,max(60.0,span_w/max(1.4,total_leaves*1.08)))
            node_h=30.0
            def place(node,x0,x1,depth):
                cx=(x0+x1)*.5+self.rng.uniform(-4.0,4.0)*self.style.get('variation',.65)
                cy=origin_y+depth*level_h+self.rng.uniform(-2.5,2.5)*self.style.get('variation',.65)
                node['_pos']=(max(left_x+node_w*.5,min(left_x+span_w-node_w*.5,cx)),min(1055.0,cy))
                cur=x0
                for child in node.get('children') or []:
                    cw=(x1-x0)*(child['_leaves']/node['_leaves'])
                    place(child,cur,cur+cw,depth+1)
                    cur+=cw
            place(root,left_x,left_x+span_w,0)
            used_h=max_depth*level_h+24.0
        else:
            row_h=min(60.0,max(40.0,620.0/total_leaves))
            total_h=max(110.0,total_leaves*row_h+20.0)
            self.ensure_space(min(980.0,total_h))
            origin_y=self.y+18.0
            level_w=min(172.0,max(70.0,(span_w-20.0)/max(1,max_depth)))
            node_w=min(134.0,max(58.0,level_w*.78))
            node_h=28.0
            def place_lr(node,y0,y1,depth):
                cx=left_x+node_w*.5+depth*level_w+self.rng.uniform(-3.0,3.0)*self.style.get('variation',.65)
                cy=(y0+y1)*.5+self.rng.uniform(-3.0,3.0)*self.style.get('variation',.65)
                node['_pos']=(min(left_x+span_w-node_w*.5,cx),min(1055.0,cy))
                cur=y0
                for child in node.get('children') or []:
                    ch=(y1-y0)*(child['_leaves']/node['_leaves'])
                    place_lr(child,cur,cur+ch,depth+1)
                    cur+=ch
            place_lr(root,origin_y,origin_y+total_leaves*row_h,0)
            used_h=total_leaves*row_h+24.0

        label_size=max(11.0,min(15.0,node_h*.52))

        def render_node(node):
            self.check()
            nx,ny=node['_pos']
            for child in node.get('children') or []:
                cx,cy=child['_pos']
                if orientation=='top-down':
                    p0,p1=(nx,ny+node_h*.52),(cx,cy-node_h*.52)
                    ctrl=((p0[0]+p1[0])*.5+self.rng.uniform(-8,8),(p0[1]+p1[1])*.5)
                    elbow=[(p0[0],(p0[1]+p1[1])*.5),(p1[0],(p0[1]+p1[1])*.5)]
                else:
                    p0,p1=(nx+node_w*.5,ny),(cx-node_w*.5,cy)
                    ctrl=((p0[0]+p1[0])*.5,(p0[1]+p1[1])*.5+self.rng.uniform(-8,8))
                    elbow=[((p0[0]+p1[0])*.5,p0[1]),((p0[0]+p1[0])*.5,p1[1])]
                if edge_style=='straight':
                    self.emit(marks.line(p0,p1),0,0,pin=False,overshoot=overshoot*.5)
                elif edge_style=='elbow':
                    self.emit(marks.polyline([p0,*elbow,p1]),0,0,pin=False,overshoot=overshoot*.4)
                else:
                    self.emit(marks.quadratic_curve(p0,ctrl,p1),0,0,pin=False,overshoot=overshoot*.5)

            bx,by=nx-node_w*.5,ny-node_h*.5
            if node_shape=='underline':
                self.emit(marks.line((bx+4,ny+node_h*.45),(bx+node_w-4,ny+node_h*.45)),0,0,pin=False,overshoot=overshoot*.8)
            elif node_shape=='box':
                for seg in marks.sketchy_polygon([(bx,by),(bx+node_w,by),(bx+node_w,by+node_h),(bx,by+node_h)],self.rng,overshoot):
                    self.emit(seg,0,0,pin=False)
            elif node_shape=='pill':
                self.emit(marks.sketchy_rounded_rect(bx,by,node_w,node_h,node_h*.45,self.rng,overshoot),0,0,pin=False)
            elif node_shape=='circle':
                self.emit(marks.sketchy_ellipse(nx,ny,node_w*.54,node_h*.68,self.rng,overshoot),0,0,pin=False)

            text_w=max(24.0,node_w-10.0)
            est_w=min(text_w,len(node['label'])*label_size*0.50)
            lx=bx+max(5.0,(node_w-est_w)*0.5)
            bl_y=(ny+node_h*0.32) if node_shape=='underline' else (ny+label_size*0.30)
            self.write_run(node['label'],lx,bl_y-label_size,label_size,text_w,baseline_y=bl_y)
            for child in node.get('children') or []:
                render_node(child)

        render_node(root)
        self.y+=used_h

    def _render_block(self,index,block,slot):
        self.check()
        self.block_index=index
        derived=int.from_bytes(hashlib.sha256(f'{self.seed}:{block["id"]}'.encode()).digest()[:4],'big')
        block_seed=self.block_seeds.setdefault(block['id'],derived)
        self.rng=random.Random(block_seed)
        entry={'id':block['id'],'kind':block['kind'],'pages':[],'strokeIds':[],
               'layoutStart':{'page':len(self.pages)-1,'x':slot.x,'width':slot.width,'y':self.y,'t':self.clock,
                              'align':slot.align,'plotClassic':slot.plot_classic,'compact':slot.compact}}
        self.mapping[index]=entry
        before={page['id']:len(page['strokes']) for page in self.pages}
        self.progress(index,f'Preparing block {index+1}',0)
        if block['kind'] in ('text','heading'):self.paragraph(block,slot)
        elif block['kind']=='math':self.equation(block,slot)
        elif block['kind']=='plot':self.plot(block,slot)
        elif block['kind']=='table':self.table(block,slot)
        elif block['kind']=='tree':self.tree(block,slot)
        else:self.diagram(block,slot)
        for page in self.pages:
            created=page['strokes'][before.get(page['id'],0):]
            if created:
                entry['pages'].append(page['id'])
                entry['strokeIds'].extend(stroke['id'] for stroke in created)
        return entry

    def build(self,forced_slot=None):
        blocks=self.spec['blocks']
        self.mapping=[None]*len(blocks)
        if forced_slot is not None:
            entry=self._render_block(0,blocks[0],forced_slot)
            self.y+=12
            entry['layoutEnd']={'page':len(self.pages)-1,'y':self.y,'maxY':self.y,'t':self.clock}
            self.progress(0,'Completed block 1',1)
            return self.pages,self.mapping,self.warnings
        mode=self.spec.get('layout','auto')
        block_gap=8.0 if mode=='compact' else 12.0
        profiles=[analyze_block(i,b,self.spec['paper'],self.style,self.layout_style) for i,b in enumerate(blocks)]
        bands=plan_bands(self.spec,self.style,self.layout_style)
        for band in bands:
            self.check()
            if band.keep_with_next and self.y+band.est_h+60.0>1071.0 and self.y>74.0:
                self.new_page()
            elif len(band.columns)>1 and self.y+band.est_h>1071.0 and self.y>74.0:
                self.new_page()
            row_start_page=len(self.pages)-1
            row_start_y=self.y
            col_end_states=[]
            for col in band.columns:
                self.page=self.pages[row_start_page]
                self.y=row_start_y
                for idx in col.block_indices:
                    slot=slot_for_profile(profiles[idx],col,mode)
                    entry=self._render_block(idx,blocks[idx],slot)
                    self.y+=block_gap
                    entry['layoutEnd']={'page':len(self.pages)-1,'y':self.y,'maxY':self.y,'t':self.clock}
                    self.progress(idx,f'Completed block {idx+1}',1)
                col_end_states.append((len(self.pages)-1,self.y))
            max_page=max(p for p,_ in col_end_states)
            self.page=self.pages[max_page]
            self.y=max(y for p,y in col_end_states if p==max_page)
        return self.pages,self.mapping,self.warnings


def regenerate_block(store,profile,previous,spec,selected,seed,cancel,progress):
    """Replace one allocated block, preserving every other stored stroke exactly."""
    old=next(block for block in previous['blocks'] if block['id']==selected)
    if 'layoutStart' not in old:
        raise InvalidInput('This notebook predates block regeneration. Write a new revision first.')
    if spec['paper']!=previous['spec']['paper']:
        raise InvalidInput('Keep the original paper when regenerating a selected block.')
    if [b['id'] for b in spec['blocks']]!=[b['id'] for b in previous['spec']['blocks']]:
        raise InvalidInput('Regenerating one block cannot reorder, add, or remove other blocks.')
    for new,prior in zip(spec['blocks'],previous['spec']['blocks']):
        if new['id']!=selected and new!=prior:
            raise InvalidInput('Regenerating one block cannot change other content. Write a new notebook instead.')
    block=next(b for b in spec['blocks'] if b['id']==selected)
    start,end=old['layoutStart'],old['layoutEnd']
    forced_slot=LayoutSlot(
        block_index=0,
        x=float(start.get('x',52.0)),
        width=float(start.get('width',690.0)),
        align=start.get('align','left'),
        plot_classic=bool(start.get('plotClassic','x' not in start)),
        compact=bool(start.get('compact',False)),
    )
    builder=Builder(store,profile,{**spec,'blocks':[block]},seed,cancel,progress,{selected:seed})
    builder.y,builder.clock=start['y'],start['t']
    generated,mapping,warnings=builder.build(forced_slot=forced_slot)
    last_page=start['page']+len(generated)-1
    max_y=end.get('maxY',end['y'])
    if last_page>end['page'] or last_page==end['page'] and builder.y>max_y+.1:
        raise InvalidInput('The new block needs more space. Write a new notebook to reflow the page.')
    pages=copy.deepcopy(previous['pages'])
    removed=set(old['strokeIds'])
    for page in pages:page['strokes']=[stroke for stroke in page['strokes'] if stroke['id'] not in removed]
    duration=max(1,builder.clock-start['t'])
    ratio=min(1,max(1,end['t']-start['t'])/duration)
    replacement={**mapping[0],'pages':[],'layoutStart':start.copy(),'layoutEnd':end.copy()}
    for local,page in enumerate(generated):
        destination=pages[start['page']+local]
        if page['strokes']:replacement['pages'].append(destination['id'])
        for stroke in page['strokes']:
            for point in stroke['points']:point['t']=start['t']+(point['t']-start['t'])*ratio
        destination['strokes'].extend(page['strokes'])
        destination['strokes'].sort(key=lambda stroke:stroke['points'][0]['t'])
    blocks=[replacement if b['id']==selected else copy.deepcopy(b) for b in previous['blocks']]
    seeds={**previous['generation']['blockSeeds'],selected:seed}
    return pages,blocks,list(dict.fromkeys(previous['generation']['warnings']+warnings)),seeds


class Jobs:
    def __init__(self,store,model_lock):
        self.store,self.model_lock=store,model_lock
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='handwriting')
        self.items={}
        self.lock=threading.Lock()

    def start(self,payload):
        spec=page_spec(payload.get('spec'))
        profile=self.store.get('profiles',payload.get('profileId'))
        if not profile['references']:
            raise InvalidInput('Add a reference image or digital sample before generating a page.')
        seed=payload.get('seed',random.SystemRandom().randrange(2**31))
        if isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<2**32:
            raise InvalidInput('The variation seed must be a 32-bit nonnegative integer.')
        previous=self.store.get('notebooks',payload['notebookId']) if payload.get('notebookId') else None
        block_seeds=previous['generation']['blockSeeds'].copy() if previous else {}
        selected=payload.get('blockId')
        if selected:
            if not previous or selected not in block_seeds:
                raise InvalidInput('Select a block from the saved notebook to regenerate.')
            block_seeds[selected]=seed
        elif previous:
            raise InvalidInput('Specify a block to regenerate, or write a new notebook.')
        with self.lock:
            if sum(item['state'] in ('queued','running') for item in self.items.values())>=4:
                raise InvalidInput('The local engine already has four queued pages. Wait or cancel one.')
            key=str(uuid.uuid4())
            self.items[key]={'id':key,'state':'queued','progress':0,'message':'Waiting for the local engine',
                             'createdAt':time.time(),'cancel':threading.Event()}
        self.executor.submit(self.run,key,profile,spec,seed,previous,block_seeds,selected)
        return self.status(key)

    def status(self,key):
        with self.lock:
            if key not in self.items:raise FileNotFoundError('This generation job could not be found.')
            return {k:v for k,v in self.items[key].items() if k!='cancel'}

    def cancel(self,key):
        with self.lock:
            if key not in self.items:raise FileNotFoundError('This generation job could not be found.')
            if self.items[key]['state'] in ('queued','running'):self.items[key]['cancel'].set()
        return self.status(key)

    def update(self,key,**value):
        with self.lock:self.items[key].update(value)

    def run(self,key,profile,spec,seed,previous,block_seeds,selected=None):
        started=time.monotonic()
        event=self.items[key]['cancel']
        try:
            with self.model_lock:
                if event.is_set():raise InterruptedError('Generation canceled.')
                self.update(key,state='running',message='Starting the local pen')
                def progress(index,message,fraction):
                    self.update(key,progress=(index+fraction)/len(spec['blocks']),message=message)
                if previous:
                    if profile['id']!=previous['generation']['profileId']:
                        raise InvalidInput('Use the original handwriting profile for block regeneration.')
                    pages,mapping,warnings,seeds=regenerate_block(self.store,profile,previous,spec,selected,seed,event.is_set,
                                                                lambda i,m,f:progress(0,m,f))
                else:
                    builder=Builder(self.store,profile,spec,seed,event.is_set,progress,block_seeds)
                    pages,mapping,warnings=builder.build()
                    seeds=builder.block_seeds
                if event.is_set():raise InterruptedError('Generation canceled.')
                now=int(time.time()*1000)
                notebook={'id':previous['id'] if previous else str(uuid.uuid4()),'title':spec['title'],
                          'kind':'notebook','folderId':None,'content':'','pages':pages,
                          'createdAt':previous['createdAt'] if previous else now,'updatedAt':now,'openedAt':now,
                          'revision':previous['revision']+1 if previous else 1,'starred':False,'trashedAt':None,'tags':[],
                          'spec':spec,'blocks':mapping,
                          'generation':{'seed':seed,'blockSeeds':seeds,'profileId':profile['id'],
                                        'profileRevision':profile['revision'],'motionSource':profile['motionSource'],
                                        'engine':'luhman-pytorch','warnings':warnings,'seconds':round(time.monotonic()-started,2)}}
                if previous:self.store.write(self.store.root/'notebooks'/previous['id']/'revisions'/f'{previous["revision"]}.json',previous)
                self.store.put('notebooks',notebook)
                self.update(key,state='completed',progress=1,message='Notebook saved',notebookId=notebook['id'],warnings=warnings)
        except InterruptedError as error:self.update(key,state='canceled',message=str(error))
        except Exception as error:self.update(key,state='failed',message=str(error),error=type(error).__name__)
        finally:
            self.update(key,seconds=round(time.monotonic()-started,2))
            with self.lock:
                finished=[(k,v) for k,v in self.items.items() if v['state'] not in ('queued','running')]
                for old,_ in sorted(finished,key=lambda item:item[1]['createdAt'])[:-40]:self.items.pop(old,None)


def slate_document(notebook):
    fields=('id','title','kind','folderId','content','pages','createdAt','updatedAt','openedAt','revision','starred','trashedAt','tags')
    return {key:notebook[key] for key in fields}
