# LaMa 지우기 모델의 무게(가중치)를 16비트로 바꿔 용량을 절반으로 줄인다.
import sys
import numpy as np
import onnx
from onnx import numpy_helper as nh, helper, TensorProto

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
g = m.graph
init = {t.name: t for t in g.initializer}
users = {}
for n in g.node:
    for i, x in enumerate(n.input):
        users.setdefault(x, []).append((n, i))
new, rm = [], []
for name, t in list(init.items()):
    u = users.get(name, [])
    if not u or not all(n.op_type in ('Conv', 'ConvTranspose') and i == 1 for n, i in u):
        continue
    w = nh.to_array(t).astype(np.float32)
    if w.size < 4096:
        continue
    g.initializer.append(nh.from_array(w.astype(np.float16), name + '_h'))
    new.append(helper.make_node('Cast', [name + '_h'], [name], to=TensorProto.FLOAT))
    rm.append(t)
for t in rm:
    g.initializer.remove(t)
nodes = list(g.node)
del g.node[:]
g.node.extend(new + nodes)
onnx.save(m, dst)
print('fp16 layers:', len(rm))
