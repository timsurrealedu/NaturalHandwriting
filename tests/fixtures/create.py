"""Synthetic ink fixture for import tests, not a claimed personal handwriting sample."""
import base64
import json
import math
import struct
import zlib
from pathlib import Path

WIDTH,HEIGHT=600,160
pixels=bytearray([255])*(WIDTH*HEIGHT)
for baseline in (40,88,132):
    for x in range(35,565):
        y=baseline-round(11*math.sin(x/9)+4*math.sin(x/3))
        for dx in range(-1,2):
            for dy in range(-1,2):pixels[(y+dy)*WIDTH+x+dx]=30

def chunk(kind,data):
    return struct.pack('!I',len(data))+kind+data+struct.pack('!I',zlib.crc32(kind+data)&0xffffffff)

png=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',WIDTH,HEIGHT,8,0,0,0,0))
png+=chunk(b'IDAT',zlib.compress(b''.join(b'\x00'+pixels[y*WIDTH:(y+1)*WIDTH] for y in range(HEIGHT))))+chunk(b'IEND',b'')
directory=Path(__file__).parent
(directory/'sample.png').write_bytes(png)
data='data:image/png;base64,'+base64.b64encode(png).decode()
(directory/'reference.json').write_text(json.dumps({'name':'Synthetic import fixture','kind':'text','label':'','width':WIDTH,'height':HEIGHT,
    'original':data,'preview':data,'pixels':base64.b64encode(pixels).decode()}),encoding='utf-8')
