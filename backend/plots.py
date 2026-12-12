"""A bounded expression evaluator. Model-generated source code is never executed."""
import ast
import math
import operator
from .schema import InvalidInput

FUNCTIONS = {name:getattr(math,name) for name in ('sin','cos','tan','exp','sqrt','log','log10','asin','acos','atan','sinh','cosh','tanh')}
FUNCTIONS['abs'] = abs
OPERATORS = {ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,ast.Pow:operator.pow}


def expression(source):
    if not source or len(source)>300:
        raise InvalidInput('Enter a mathematical function of x.')
    try:
        root = ast.parse(source.replace('^','**'),mode='eval').body
    except SyntaxError:
        raise InvalidInput('The graph function could not be parsed.') from None
    if len(list(ast.walk(root)))>100:
        raise InvalidInput('The graph function is too complex.')

    def validate(node):
        if isinstance(node,ast.Constant) and type(node.value) in (int,float) and abs(node.value)<=1e8:
            return
        if isinstance(node,ast.Name) and node.id in ('x','pi','e'):
            return
        if isinstance(node,ast.BinOp) and type(node.op) in OPERATORS:
            validate(node.left);validate(node.right);return
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
            validate(node.operand);return
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in FUNCTIONS and len(node.args)==1 and not node.keywords:
            validate(node.args[0]);return
        raise InvalidInput('Use x, numbers, arithmetic, and common math functions in a graph.')

    validate(root)

    def evaluate(node,x):
        if isinstance(node,ast.Constant):return float(node.value)
        if isinstance(node,ast.Name):return {'x':x,'pi':math.pi,'e':math.e}[node.id]
        if isinstance(node,ast.UnaryOp):return evaluate(node.operand,x)*(1 if isinstance(node.op,ast.UAdd) else -1)
        if isinstance(node,ast.Call):return FUNCTIONS[node.func.id](evaluate(node.args[0],x))
        a,b=evaluate(node.left,x),evaluate(node.right,x)
        if isinstance(node.op,ast.Pow) and (abs(b)>100 or abs(a)>1e6):raise ValueError('Exponent outside plotting bounds.')
        return OPERATORS[type(node.op)](a,b)
    return lambda x:evaluate(root,x)


def plot_segments(block,width=600,height=250):
    xmin,xmax=block['xmin'],block['xmax']
    function=expression(block['expression']) if block.get('expression') else None
    values=[]
    if function:
        for index in range(601):
            x=xmin+(xmax-xmin)*index/600
            try:
                y=function(x)
                if not math.isfinite(y) or abs(y)>1e8:raise ValueError()
                values.append((x,y))
            except (ValueError,ZeroDivisionError,OverflowError,TypeError):
                values.append(None)
    else:
        values=[tuple(point) for point in block['series']]
    ys=sorted(v[1] for v in values if v is not None and xmin<=v[0]<=xmax)
    if not ys:
        raise InvalidInput('This function has no finite values in the chosen range.')
    lower,upper=ys[int((len(ys)-1)*.03)],ys[int((len(ys)-1)*.97)]
    padding=max(.5,(upper-lower)*.12)
    ymin,ymax=block.get('ymin',lower-padding),block.get('ymax',upper+padding)
    project=lambda x,y:((x-xmin)/(xmax-xmin)*width,height-(y-ymin)/(ymax-ymin)*height)
    paths,current=[],[]
    for value in values:
        if value is None or not xmin<=value[0]<=xmax or not ymin<=value[1]<=ymax:
            if current:paths.append(current)
            current=[];continue
        point=project(*value)
        if function and current and abs(current[-1][1]-point[1])>height*.3:
            paths.append(current);current=[]
        current.append(point)
    if current:paths.append(current)
    axes=[]
    if ymin<=0<=ymax:axes.append([project(xmin,0),project(xmax,0)])
    else:axes.append([(0,height),(width,height)])
    if xmin<=0<=xmax:axes.append([project(0,ymin),project(0,ymax)])
    else:axes.append([(0,0),(0,height)])
    return {'paths':paths,'axes':axes,'range':[xmin,xmax,ymin,ymax]}
