"""PyTorch inference port of Luhman & Luhman (2020), MIT licensed.

The original HDF5 checkpoints are loaded by their Keras layer names. The image
encoder uses the ORIGINAL Keras MobileNetV2 weights, padding, and BN epsilon;
torchvision's independently trained weights are not interchangeable.
"""
import math
import string
import hashlib
import json
from functools import lru_cache
from pathlib import Path

CHARS = '_' + string.ascii_letters + string.digits + '.?!,\'"- '
MODEL_REVISION='26a2dc33648b26b49eb1d11af118e0dc71fa8698'


class EngineUnavailable(RuntimeError):
    pass


def available(directory):
    import importlib.util
    dependencies = all(importlib.util.find_spec(name) for name in ('torch', 'numpy', 'PIL', 'h5py'))
    files=[Path(directory)/name for name in ('model_weights.h5','mobilenet_v2.h5','verification.json')]
    signatures=tuple((file.stat().st_size,file.stat().st_mtime_ns) if file.is_file() else (0,0) for file in files)
    source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    verified=_verified(str(Path(directory).resolve()),signatures,source_hash)
    return {'dependencies': dependencies,'verified':verified,
            'checkpoint': (Path(directory) / 'model_weights.h5').is_file(),
            'imageEncoder': (Path(directory) / 'mobilenet_v2.h5').is_file()}


@lru_cache(maxsize=8)
def _verified(directory,signatures,source_hash):
    if not all(size for size,modified in signatures):return False
    try:
        directory=Path(directory)
        report=json.loads((directory/'verification.json').read_text())
        if not report.get('passed') or report.get('revision')!=MODEL_REVISION or report.get('implementation')!=source_hash:return False
        for name,key in (('model_weights.h5','writer'),('mobilenet_v2.h5','encoder')):
            with (directory/name).open('rb') as file:
                if hashlib.file_digest(file,'sha256').hexdigest()!=report.get(key):return False
        return True
    except (OSError,ValueError,TypeError):return False


def build_writer():
    import torch
    from torch import nn
    from torch.nn import functional as F
    counts = {'dense': 0, 'conv1d': 0, 'embedding': 0}

    def named(module, kind):
        index = counts[kind]
        counts[kind] += 1
        module.keras_name = kind + (f'_{index}' if index else '')
        return module

    class Dense(nn.Module):
        def __init__(self, output, activation=None):
            super().__init__()
            self.output, self.activation = output, activation
            self.weight, self.bias = nn.Parameter(torch.empty(output, 0)), nn.Parameter(torch.zeros(output))
            named(self, 'dense')

        def forward(self, value):
            value = F.linear(value, self.weight, self.bias)
            return F.silu(value) if self.activation == 'swish' else torch.sigmoid(value) if self.activation == 'sigmoid' else value

    class Conv(nn.Module):
        def __init__(self, output, dilation=1):
            super().__init__()
            self.output, self.dilation = output, dilation
            self.weight, self.bias = nn.Parameter(torch.empty(output, 0, 3)), nn.Parameter(torch.zeros(output))
            named(self, 'conv1d')

        def forward(self, value):
            return F.conv1d(value.transpose(1,2), self.weight, self.bias, padding=self.dilation, dilation=self.dilation).transpose(1,2)

    def ff(output, hidden=768):
        return nn.Sequential(nn.SiLU(), Dense(hidden, 'swish'), Dense(output))

    def norm(value):
        return F.layer_norm(value, (value.shape[-1],), eps=1e-6)

    class Affine(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.gamma_dense, self.beta_dense = Dense(channels), Dense(channels)

        def forward(self, value, sigma):
            return value * self.gamma_dense(sigma) + self.beta_dense(sigma)

    class Attention(nn.Module):
        def __init__(self, channels, heads):
            super().__init__()
            self.heads = heads
            self.wq, self.wk, self.wv, self.dense = [Dense(channels) for _ in range(4)]

        def forward(self, q, k, v, mask=None):
            def split(value):
                return value.reshape(value.shape[0], value.shape[1], self.heads, -1).transpose(1,2)
            q,k,v = split(self.wq(q)),split(self.wk(k)),split(self.wv(v))
            scores = q @ k.transpose(-1,-2) / math.sqrt(k.shape[-1])
            if mask is not None:
                scores = scores.masked_fill(mask, -1e12)
            weights = scores.softmax(-1)
            value = (weights @ v).transpose(1,2).contiguous().reshape(q.shape[0], q.shape[2], -1)
            return self.dense(value), weights

    class ConvBlock(nn.Module):
        def __init__(self, channels, dilations=(1,1)):
            super().__init__()
            self.affine1, self.affine2, self.affine3 = Affine(channels//2), Affine(channels), Affine(channels)
            self.conv_skip, self.conv1, self.conv2 = Conv(channels), Conv(channels//2, dilations[0]), Conv(channels, dilations[0])
            self.fc = Dense(channels)

        def forward(self, value, sigma):
            skip = self.conv_skip(value)
            value = self.affine1(self.conv1(F.silu(value)), sigma)
            value = self.affine2(self.conv2(F.silu(value)), sigma)
            return self.affine3(self.fc(F.silu(value)), sigma) + skip

    def positional(length, channels, factor, device):
        position = torch.arange(length, device=device, dtype=torch.float32)[:,None] * factor
        dimension = torch.arange(channels, device=device)
        angle = position / torch.pow(10000., 2*torch.floor(dimension/2)/channels)
        angle[:,0::2] = angle[:,0::2].sin()
        angle[:,1::2] = angle[:,1::2].cos()
        return angle[None]

    class Decoder(nn.Module):
        def __init__(self, channels, heads, factor=1):
            super().__init__()
            self.channels, self.factor = channels, factor
            self.text_dense = Dense(channels)
            self.mha, self.mha2 = Attention(channels,heads), Attention(channels,heads)
            self.ffn = ff(channels,channels*2)
            self.affine0, self.affine1, self.affine2, self.affine3 = [Affine(channels) for _ in range(4)]

        def forward(self, value, text, sigma, mask):
            text = self.affine0(norm(self.text_dense(F.silu(text))), sigma)
            text_position = positional(text.shape[1],self.channels,1,text.device)
            stroke_position = positional(value.shape[1],self.channels,self.factor,value.device)
            result, attention = self.mha(value+stroke_position, text+text_position, text, mask)
            result = self.affine1(norm(result),sigma)+value
            position = result+stroke_position
            next_value,_ = self.mha2(position,position,result)
            next_value = self.affine2(norm(result+next_value),sigma)
            return self.affine3(norm(self.ffn(next_value)+next_value),sigma), attention

    class TextStyleEncoder(nn.Module):
        def __init__(self, channels, hidden):
            super().__init__()
            self.emb = named(nn.Embedding(73,channels),'embedding')
            self.text_conv = Conv(channels)  # Consumes a Keras layer name; never built in the original forward pass.
            self.style_ffn = ff(channels,hidden)
            self.mha = Attention(channels,8)
            self.affine1,self.affine2,self.affine3,self.affine4 = [Affine(channels) for _ in range(4)]
            self.text_ffn = ff(channels,channels*2)

        def forward(self,text,style,sigma):
            style = style.reshape(style.shape[0],style.shape[1]*5,style.shape[2]//5)
            style = self.affine1(norm(self.style_ffn(style)),sigma)
            text = self.affine2(norm(self.emb(text)),sigma)
            value,_ = self.mha(text,style,style)
            text = self.affine3(norm(text+value),sigma)
            return self.affine4(norm(self.text_ffn(text)),sigma)

    class Writer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_dense = Dense(128)
            self.sigma_ffn = ff(32,2048)
            self.enc1,self.enc2 = ConvBlock(128,(1,2)),ConvBlock(192,(1,2))
            self.enc3 = Decoder(192,3,4)
            self.enc4,self.enc5 = ConvBlock(256,(1,2)),Decoder(256,4,2)
            self.skip_conv1,self.skip_conv2,self.skip_conv3 = Conv(192),Conv(256),Conv(384)
            self.text_style_encoder = TextStyleEncoder(384,768)
            self.att_dense = Dense(384)
            self.att_layers = nn.ModuleList([Decoder(384,6) for _ in range(2)])
            self.dec3,self.dec2,self.dec1 = ConvBlock(256,(1,2)),ConvBlock(192),ConvBlock(128)
            self.output_dense,self.pen_lifts_dense = Dense(2),Dense(1,'sigmoid')

        def forward(self,strokes,text,sigma,style):
            sigma = self.sigma_ffn(sigma)
            mask = (text == 0)[:,None,None,:]
            text = self.text_style_encoder(text,style,sigma)
            h1 = self.enc1(self.input_dense(strokes),sigma)
            pool = lambda value: F.avg_pool1d(value.transpose(1,2),2).transpose(1,2)
            h2 = self.enc2(pool(h1),sigma)
            h2,_ = self.enc3(h2,text,sigma,mask)
            h3 = self.enc4(pool(h2),sigma)
            h3,_ = self.enc5(h3,text,sigma,mask)
            value = self.att_dense(pool(h3))
            for layer in self.att_layers:
                value,attention = layer(value,text,sigma,mask)
            value = self.dec3(value.repeat_interleave(2,dim=1)+self.skip_conv3(h3),sigma)
            value = self.dec2(value.repeat_interleave(2,dim=1)+self.skip_conv2(h2),sigma)
            value = self.dec1(value.repeat_interleave(2,dim=1)+self.skip_conv1(h1),sigma)
            return self.output_dense(value),self.pen_lifts_dense(value),attention

    return Writer()


def h5_arrays(path):
    import h5py
    arrays = {}
    with h5py.File(path,'r') as file:
        def visit(name,value):
            if isinstance(value,h5py.Dataset):
                arrays[name] = value[()]
        file.visititems(visit)
    return arrays


def find_array(arrays,name,variable):
    suffix = f'/{name}/{variable}'
    values = [value for key,value in arrays.items() if key.endswith(suffix) or key.endswith(suffix+':0')]
    if len(values) != 1:
        raise EngineUnavailable(f'Checkpoint tensor missing or ambiguous: {name}/{variable}. Run the model setup again.')
    return values[0]


def load_writer(path):
    import torch
    from torch import nn
    model,arrays = build_writer(),h5_arrays(path)
    for module in model.modules():
        if module is model.text_style_encoder.text_conv:
            continue
        name = getattr(module,'keras_name',None)
        if not name:
            continue
        if name.startswith('embedding'):
            value = find_array(arrays,name,'embeddings')
            module.weight = nn.Parameter(torch.from_numpy(value.copy()))
        else:
            value = find_array(arrays,name,'kernel')
            value = value.transpose(2,1,0) if name.startswith('conv1d') else value.T
            module.weight = nn.Parameter(torch.from_numpy(value.copy()))
            module.bias = nn.Parameter(torch.from_numpy(find_array(arrays,name,'bias').copy()))
    return model.eval()


def load_image_encoder(path):
    import torch
    from torch import nn
    from torch.nn import functional as F
    arrays = h5_arrays(path)

    class Convolution(nn.Module):
        def __init__(self,name,normalization,stride=1,depthwise=False,activate=True):
            super().__init__()
            kernel = find_array(arrays,name,'depthwise_kernel' if depthwise else 'kernel')
            if depthwise:
                kernel = kernel.transpose(2,3,0,1)
            else:
                kernel = kernel.transpose(3,2,0,1)
            self.register_buffer('kernel',torch.from_numpy(kernel.copy()))
            self.stride,self.depthwise,self.activate = stride,depthwise,activate
            for variable in ('gamma','beta','moving_mean','moving_variance'):
                self.register_buffer(variable,torch.from_numpy(find_array(arrays,normalization,variable).copy()))

        def forward(self,value):
            if self.kernel.shape[-1] == 3:
                if self.stride == 2:
                    value = F.pad(value,(0,1,0,1))
                else:
                    value = F.pad(value,(1,1,1,1))
            value = F.conv2d(value,self.kernel,stride=self.stride,groups=value.shape[1] if self.depthwise else 1)
            value = (value-self.moving_mean[None,:,None,None]) / torch.sqrt(self.moving_variance[None,:,None,None]+.001)
            value = value*self.gamma[None,:,None,None]+self.beta[None,:,None,None]
            return value.clamp(0,6) if self.activate else value

    has_mobl_names = any(key.startswith('mobl0_conv_0_depthwise') for key in arrays)

    class Block(nn.Module):
        def __init__(self,index,input_channels,output_channels,stride):
            super().__init__()
            if has_mobl_names:
                conv_prefix, bn_prefix = f'mobl{index}_conv_{index}_', f'bn{index}_conv_{index}_bn_'
            else:
                base = f'block_{index}_' if index else 'expanded_conv_'
                conv_prefix, bn_prefix = base, base
            self.expand = Convolution(conv_prefix+'expand',bn_prefix+('expand' if has_mobl_names else 'expand_BN')) if index else nn.Identity()
            self.depthwise = Convolution(conv_prefix+'depthwise',bn_prefix+('depthwise' if has_mobl_names else 'depthwise_BN'),stride,True)
            self.project = Convolution(conv_prefix+'project',bn_prefix+('project' if has_mobl_names else 'project_BN'),activate=False)
            self.residual = stride==1 and input_channels==output_channels

        def forward(self,value):
            result = self.project(self.depthwise(self.expand(value)))
            return value+result if self.residual else result

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.initial = Convolution('Conv1','bn_Conv1',2)
            layers,index,current = [],0,32
            for output,repeats,stride in ((16,1,1),(24,2,2),(32,3,2),(64,4,2),(96,3,1),(160,3,2),(320,1,1)):
                for repeat in range(repeats):
                    layers.append(Block(index,current,output,stride if repeat==0 else 1))
                    current,index = output,index+1
            self.blocks = nn.Sequential(*layers)
            self.last = Convolution('Conv_1','Conv_1_bn')

        def forward(self,image):
            value = image.float().repeat(1,3,1,1)/127.5-1
            value = self.last(self.blocks(self.initial(value)))
            value = F.avg_pool2d(value,3,3)
            return value.squeeze(2).transpose(1,2)

    return Encoder().eval()


class NeuralPen:
    def __init__(self,directory):
        state = available(directory)
        if not all(state.values()):
            raise EngineUnavailable('The handwriting model is not installed or verified. Run the setup script in README.md, then restart the app.')
        import torch
        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.writer = load_writer(Path(directory)/'model_weights.h5')
        self.encoder = load_image_encoder(Path(directory)/'mobilenet_v2.h5')

    def styles(self,images):
        import numpy as np
        with self.torch.inference_mode():
            return [self.encoder(self.torch.from_numpy(np.asarray(image).copy())[None,None]).cpu() for image in images]

    def write(self,text,style,seed,cancel=None,progress=None):
        torch = self.torch
        if any(char not in CHARS for char in text):
            raise InvalidText('This text contains symbols outside the handwriting checkpoint. Put mathematical notation in an equation block.')
        if not 1 <= len(text) <= 110:
            raise InvalidText('Each handwriting run must contain between 1 and 110 characters.')
        tokens = [CHARS.index(char)+2 for char in text]+[1,1]
        length = len(text)*16
        length = length-length%8+8
        generator = torch.Generator(device=self.device).manual_seed(seed)
        random = lambda: torch.randn((1,length,2),generator=generator,device=self.device)
        beta = .02+torch.exp(torch.linspace(math.log(1e-5),math.log(.4),60,device=self.device))
        alpha = torch.cumprod(1-beta,0)
        self.writer.to(self.device)
        try:
            with torch.inference_mode():
                value,style = random(),style.to(self.device)
                tokens = torch.tensor([tokens],device=self.device)
                for index in range(59,-1,-1):
                    if cancel and cancel():
                        raise InterruptedError('Generation canceled.')
                    noise,lifts,_ = self.writer(value,tokens,alpha[index].sqrt().reshape(1,1,1),style)
                    next_alpha = alpha[index-1] if index>1 else 1.
                    value = (value-(1-alpha[index]).sqrt()*noise)/(1-beta[index]).sqrt()
                    value = value+random()*torch.sqrt(torch.as_tensor(1-next_alpha,device=self.device))
                    if progress:
                        progress((60-index)/60)
                result = torch.cat([value,lifts],-1)[0].cpu().numpy()
                if not torch.isfinite(value).all():
                    raise EngineUnavailable('The model returned invalid strokes. Try regenerating this block.')
                return result
        finally:
            self.writer.to('cpu')
            if self.device == 'cuda':
                torch.cuda.empty_cache()


class InvalidText(ValueError):
    pass
