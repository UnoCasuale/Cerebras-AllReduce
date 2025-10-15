import argparse
import json
import numpy as np

from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder # pylint: disable=no-name-in-module

parser = argparse.ArgumentParser()
parser.add_argument('--name', help="the test compile output dir")
parser.add_argument('--cmaddr', help="IP:port for CS system")
args = parser.parse_args()

with open(f"{args.name}/out.json", encoding='utf-8') as json_file:
  compile_data = json.load(json_file)

len = int(compile_data['params']['len'])

#dichiarazione variabili
a = np.full(shape=len, fill_value = 10000000.0, dtype=np.float32)
b = np.full(shape=len, fill_value = 2000000.0, dtype=np.float32)
c = np.full(shape=len, fill_value = 300000.0, dtype=np.float32)
d = np.full(shape=len, fill_value = 40000.0, dtype=np.float32)
e = np.full(shape=len, fill_value = 5000.0, dtype=np.float32)
f = np.full(shape=len, fill_value = 600.0, dtype=np.float32)
g = np.full(shape=len, fill_value = 70.0, dtype=np.float32)
h = np.full(shape=len, fill_value = 8.0, dtype=np.float32)

i = np.full(shape=len, fill_value = 9.0, dtype=np.float32)
l = np.full(shape=len, fill_value = 10.0, dtype=np.float32)
m = np.full(shape=len, fill_value = 11.0, dtype=np.float32)
n = np.full(shape=len, fill_value = 12.0, dtype=np.float32)
o = np.full(shape=len, fill_value = 13.0, dtype=np.float32)
p = np.full(shape=len, fill_value = 14.0, dtype=np.float32)
q = np.full(shape=len, fill_value = 15.0, dtype=np.float32)
r = np.full(shape=len, fill_value = 16.0, dtype=np.float32)

y = np.zeros([len], dtype=np.float32)

runner = SdkRuntime(args.name, cmaddr=args.cmaddr)

x_symbol = runner.get_id('x')

runner.load()
runner.run()

runner.memcpy_h2d(x_symbol, h, 0,0,1,1, len, streaming =False, 
                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
runner.memcpy_h2d(x_symbol, g, 1,0,1,1, len, streaming =False, 
                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
runner.memcpy_h2d(x_symbol, f, 2,0,1,1, len, streaming =False, 
                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
runner.memcpy_h2d(x_symbol, e, 3,0,1,1, len, streaming =False, 
                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
runner.memcpy_h2d(x_symbol, d, 4,0,1,1, len, streaming =False, 
                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
runner.memcpy_h2d(x_symbol, c, 5,0,1,1, len, streaming =False, 
                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
runner.memcpy_h2d(x_symbol, b, 6,0,1,1, len, streaming =False, 
                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
runner.memcpy_h2d(x_symbol, a, 7,0,1,1, len, streaming =False, 
                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)

#runner.memcpy_h2d(x_symbol, i, 8,0,1,1, len, streaming =False, 
#                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
#runner.memcpy_h2d(x_symbol, l, 9,0,1,1, len, streaming =False, 
#                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
#runner.memcpy_h2d(x_symbol, m, 10,0,1,1, len, streaming =False, 
#                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
#runner.memcpy_h2d(x_symbol, n, 11,0,1,1, len, streaming =False, 
#                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
#runner.memcpy_h2d(x_symbol, o, 12,0,1,1, len, streaming =False, 
#                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
#runner.memcpy_h2d(x_symbol, p, 13,0,1,1, len, streaming =False, 
#                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
#runner.memcpy_h2d(x_symbol, q, 14,0,1,1, len, streaming =False, 
#                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
#runner.memcpy_h2d(x_symbol, r, 15,0,1,1, len, streaming =False, 
#                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)

runner.launch('compute', nonblock=False)

#memcpy dopo l'eseguzione
runner.memcpy_d2h(y, x_symbol, 1,0, 1, 1, len, streaming=False, 
                  order= MemcpyOrder.ROW_MAJOR, data_type= MemcpyDataType.MEMCPY_32BIT, nonblock=False)

runner.stop()

print(y)

print("SUCCESS!")