"""Stream a pinned F32 safetensors file to BF16 with bounded working memory."""
import hashlib,json,struct,sys
from pathlib import Path
import torch
torch.set_num_threads(1)
source,destination=map(Path,sys.argv[1:])
pinned="9dc1c1a8c6b29e153dea7aaf2ed6c4d242163489add0e7c14c23889745437be4"
with source.open("rb") as f:
    assert hashlib.file_digest(f,"sha256").hexdigest()==pinned
    f.seek(0); size=struct.unpack("<Q",f.read(8))[0]
    header=json.loads(f.read(size))
    # Multiple names can share a checkpoint tensor logically, but the physical
    # safetensors intervals must be disjoint and contiguous.
    items=sorted(((k,v) for k,v in header.items() if k!="__metadata__"),
                 key=lambda kv:kv[1]["data_offsets"][0])
    encoded={"__metadata__":header.get("__metadata__",{"format":"pt"})}
    in_end=out_end=0
    for name,v in items:
        lo,hi=v["data_offsets"]
        assert v["dtype"]=="F32" and lo==in_end and (hi-lo)%4==0
        encoded[name]={**v,"dtype":"BF16","data_offsets":[out_end,out_end+(hi-lo)//2]}
        in_end=hi;out_end+=(hi-lo)//2
    b=json.dumps(encoded,separators=(",",":")).encode()
    b+=b" "*((-len(b))%8)
    stage=destination.with_suffix(".partial")
    with stage.open("wb") as g:
        g.write(struct.pack("<Q",len(b)));g.write(b)
        for name,v in items:
            lo,hi=v["data_offsets"]; left=hi-lo
            while left:
                n=min(left,8*1024*1024); chunk=bytearray(f.read(n))
                assert len(chunk)==n
                tensor=torch.frombuffer(chunk,dtype=torch.float32).to(torch.bfloat16)
                g.write(tensor.view(torch.uint8).numpy().tobytes())
                left-=n
        assert not f.read(1)
    stage.replace(destination)
with destination.open("rb") as f: print(hashlib.file_digest(f,"sha256").hexdigest(),destination.stat().st_size)
