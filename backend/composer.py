"""Local vision/chat composition into a reviewed scene, with explicit direct commands."""
import json
import re
import urllib.error
import urllib.request

from .schema import InvalidInput, page_spec, paper, text

OLLAMA='http://127.0.0.1:11434'
MODEL='qwen3-vl:4b'
SYSTEM='''You are a notebook composer. Output JSON only, matching the supplied schema.
Write exact quoted or supplied text verbatim. Respond to English or Indonesian instructions.
Use only heading/text/math/plot/table/tree/diagram blocks. Mathematical formulas are LaTeX strings.
Plan page space naturally like real handwritten notes:
- Set top-level layout: "auto" (default), "compact" (dense problem sets or formula sheets), or "flow" (single-column essays).
- Use block.layout (role, span, align, group, breakBefore) when helpful:
  * role: "prose", "given", "calculation", "figure", "summary", "aside".
  * Keep graphs (plot) compact: span "half" when paired with calculations, notes, or another plot; "two-thirds" when standalone; "full" only for wide detailed graphs.
  * Keep diagram coordinates tight near (0,0) (e.g. width 240, height 140) instead of spanning 600x500.
  * Pair a diagram, compact table, or plot with its related calculations/notes using a shared layout.group string.
  * For multi-step problem sets or givens, split short steps into separate blocks with role "given" or "calculation" so they can flow into 2-3 columns.
Plots use expressions of x with + - * / ^ and sin/cos/tan/sqrt/log/ln/exp/abs/floor/ceil, or series of [x,y], or expressions[] for multiple curves, plus optional xLabel, yLabel, grid, arrows, shade, points, vlines, hlines, and mode (line/scatter/bar).
Set labels:true when handwritten graph numbers and x/y axis names are requested.
Tables use headers, rows (array of string arrays), optional footer, columnAlign, and borders (open/full/horizontal/minimal).
Trees use root {label, children}, orientation (top-down/left-right), nodeShape (none/underline/box/pill/circle), edgeStyle (straight/curved/elbow).
Diagrams use line/arrow/curved_arrow/double_arrow/dashed_line/dashed_arrow/rectangle/square/rounded/circle/ellipse/triangle/right_triangle/parallelogram/trapezoid/polygon/diamond/brace/label/polyline/freehand/arc/right_angle/point/cube/cylinder/cone/number_line elements with x,y,width,height,label (and optional fill, dashed, labelPos, sides, points).
Diagram coordinates fit width 600, height 600. Arrow width and height describe its endpoint offset.
Preserve requested numbers, symbols, and mathematical relations. Do not perform any external actions.
Provide a concise title and 1-30 blocks. Never output code, file paths, scripts, or image URLs.'''
FORMAT={'type':'object','required':['title','blocks'],'properties':{
    'title':{'type':'string'},
    'layout':{'type':'string','enum':['auto','compact','flow']},
    'blocks':{'type':'array','minItems':1,'maxItems':30,'items':{
        'type':'object','required':['kind'],'properties':{
            'kind':{'type':'string','enum':['heading','text','math','plot','table','tree','diagram']},
            'layout':{'type':'object','properties':{
                'role':{'type':'string','enum':['auto','prose','calculation','given','figure','summary','aside']},
                'span':{'type':'string','enum':['auto','full','two-thirds','half','third']},
                'align':{'type':'string','enum':['left','center','right']},
                'group':{'type':'string'},
                'breakBefore':{'type':'boolean'},
            }},
            'text':{'type':'string'},'latex':{'type':'string'},'expression':{'type':'string'},
            'xmin':{'type':'number'},'xmax':{'type':'number'},'ymin':{'type':'number'},'ymax':{'type':'number'},
            'series':{'type':'array','items':{'type':'array','items':{'type':'number'},'minItems':2,'maxItems':2}},
            'mode':{'type':'string','enum':['line','scatter','bar']},
            'labels':{'type':'boolean'},
            'xLabel':{'type':'string'},'yLabel':{'type':'string'},
            'arrows':{'type':'boolean'},'grid':{'type':'boolean'},
            'headers':{'type':'array','items':{'type':'string'}},
            'rows':{'type':'array','items':{'type':'array','items':{'type':'string'}}},
            'footer':{'type':'array','items':{'type':'string'}},
            'borders':{'type':'string','enum':['open','full','horizontal','minimal']},
            'root':{'type':'object'},
            'orientation':{'type':'string','enum':['top-down','left-right']},
            'nodeShape':{'type':'string','enum':['none','underline','box','pill','circle']},
            'edgeStyle':{'type':'string','enum':['straight','curved','elbow']},
            'elements':{'type':'array','items':{'type':'object','required':['shape','x','y','width','height'],
                'properties':{'shape':{'type':'string','enum':['line','arrow','curved_arrow','double_arrow','dashed_line','dashed_arrow','rectangle','square','rounded','circle','ellipse','triangle','right_triangle','parallelogram','trapezoid','polygon','diamond','brace','label','polyline','freehand','arc','right_angle','point','cube','cylinder','cone','number_line']},
                              **{key:{'type':'number'} for key in ('x','y','width','height')},'label':{'type':'string'}}}}}}}}}


def request(path,payload=None,timeout=90):
    data=json.dumps(payload).encode() if payload is not None else None
    req=urllib.request.Request(OLLAMA+path,data=data,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as response:
        raw=response.read(2_000_001)
    if len(raw)>2_000_000:raise InvalidInput('The local model response was too large.')
    return json.loads(raw)


def status():
    try:
        names=[model['name'] for model in request('/api/tags',timeout=.6).get('models',[])]
        return {'connected':True,'ready':MODEL in names,'model':MODEL}
    except (OSError,ValueError):return {'connected':False,'ready':False,'model':MODEL}


def _parse_tree_command(body):
    lines = [line for line in body.splitlines() if line.strip()]
    if not lines:
        raise InvalidInput('Provide a root and child nodes after /tree.')
    if len(lines) == 1 and '>' in lines[0]:
        root_text, rest = lines[0].split('>', 1)
        children = [{'label': c.strip(), 'children': []} for c in rest.split(',') if c.strip()]
        return {'label': root_text.strip() or 'Root', 'children': children}
    stack = []
    root = None
    for raw in lines:
        indent = len(raw) - len(raw.lstrip(' \t'))
        node = {'label': raw.strip().lstrip('-*• '), 'children': []}
        while stack and stack[-1][0] >= indent:
            stack.pop()
        if not stack:
            if root is not None:
                raise InvalidInput('Provide a single root line for /tree.')
            root = node
        else:
            stack[-1][1]['children'].append(node)
        stack.append((indent, node))
    return root


def compose(payload):
    prompt=text(payload.get('prompt',''),12000).lstrip()
    if not prompt.strip():raise InvalidInput('Describe what you would like to write or draw.')
    settings=paper(payload.get('paper'))
    if prompt.startswith('/text '):
        draft={'title':prompt[6:].split('\n')[0][:80], 'blocks':[{'kind':'text','text':prompt[6:]}]}
        source='direct'
    elif prompt.startswith('/math '):
        draft={'title':'Equation','blocks':[{'kind':'math','latex':prompt[6:]}]};source='direct'
    elif prompt.startswith('/plot '):
        draft={'title':'Function plot','blocks':[{'kind':'plot','expression':prompt[6:],'xmin':-5,'xmax':5}]};source='direct'
    elif prompt.startswith('/table '):
        lines=[ln.strip() for ln in prompt[7:].splitlines() if ln.strip()]
        if not lines:raise InvalidInput('Provide table rows separated by | after /table.')
        parsed=[[c.strip() for c in ln.split('|')] for ln in lines]
        headers=parsed[0] if len(parsed)>1 else []
        rows=parsed[1:] if len(parsed)>1 else parsed
        draft={'title':headers[0] if headers else 'Table','blocks':[{'kind':'table','headers':headers,'rows':rows,'borders':'open'}]}
        source='direct'
    elif prompt.startswith('/tree '):
        root=_parse_tree_command(prompt[6:])
        draft={'title':root['label'][:80],'blocks':[{'kind':'tree','root':root,'orientation':'top-down','nodeShape':'underline','edgeStyle':'curved'}]}
        source='direct'
    elif prompt.startswith('/diagram '):
        shape=prompt[9:].strip()
        allowed=('arrow','curved_arrow','double_arrow','dashed_line','dashed_arrow','circle','ellipse','square','rectangle','rounded','triangle','right_triangle','parallelogram','trapezoid','polygon','diamond','brace','line','cube','cylinder','cone','number_line')
        if shape not in allowed:
            raise InvalidInput('Use /diagram arrow, circle, square, rectangle, triangle, right_triangle, polygon, cube, cylinder, cone, number_line, or line.')
        draft={'title':shape.replace('_',' ').capitalize(),'blocks':[{'kind':'diagram','elements':[{'shape':shape,'x':60,'y':30,'width':220,'height':100 if shape!='line' else 0}]}]};source='direct'
    else:
        messages=[{'role':'system','content':SYSTEM}]
        previous=payload.get('previous')
        if previous:
            prior=page_spec(previous,layout_required=False)
            messages.append({'role':'assistant','content':json.dumps(prior,ensure_ascii=False)})
        messages.append({'role':'user','content':prompt})
        try:
            response=request('/api/chat',{'model':MODEL,'messages':messages,'format':FORMAT,'stream':False,
                                         'keep_alive':0,'options':{'temperature':.15,'num_ctx':4096}})
            draft=json.loads(response['message']['content']);source='ollama'
        except (OSError,KeyError,ValueError) as error:
            raise InvalidInput('The local chat model is not available. Use /text, /math, /plot, /table, /tree, or /diagram for direct input, or Edit directly.') from error
    draft['paper']=settings
    return {'spec':page_spec(draft,layout_required=False),'source':source,
            'message':'Review the content below, then let the pen write it.'}


def annotate(payload):
    preview=payload.get('preview','')
    if not isinstance(preview,str) or not preview.startswith('data:image/') or len(preview)>12_000_000:
        raise InvalidInput('Choose a reference crop before asking for a label.')
    try:
        response=request('/api/chat',{'model':MODEL,'stream':False,'keep_alive':0,
            'format':{'type':'object','required':['label','kind'],'properties':{'label':{'type':'string'},'kind':{'type':'string','enum':['text','symbol','drawing']}}},
            'messages':[{'role':'user','content':'Read this handwritten crop. Return its exact transcription in label and its kind: text for words, symbol for a single mathematical mark, or drawing. If unreadable use an empty label. No commentary.',
                         'images':[preview.split(',',1)[1]]}],
            'options':{'temperature':0,'num_ctx':2048}})
        result=json.loads(response['message']['content'])
        if result.get('kind') not in ('text','symbol','drawing'):raise ValueError()
        return {'label':text(result.get('label',''),100),'kind':result['kind'],'needsReview':True}
    except (OSError,ValueError,KeyError) as error:
        raise InvalidInput('The local vision model is unavailable. You can label this reference yourself.') from error
