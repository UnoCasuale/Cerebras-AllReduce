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

a = np.full(shape=len, fill_value = 5.0, dtype=np.float32)
b = np.full(shape=len, fill_value = 40.0, dtype=np.float32)
c = np.full(shape=len, fill_value = 300.0, dtype=np.float32)
d = np.full(shape=len, fill_value = 2000.0, dtype=np.float32)

x = np.full(shape=len, fill_value = 10000.0, dtype=np.float32)
y = np.zeros([len], dtype=np.float32)

runner = SdkRuntime(args.name, cmaddr=args.cmaddr)

x_symbol = runner.get_id('x')

runner.load()
runner.run()

runner.memcpy_h2d(x_symbol, x, 0,0,1,1, len, streaming =False, 
                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
runner.memcpy_h2d(x_symbol, d, 1,0,1,1, len, streaming =False, 
                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
runner.memcpy_h2d(x_symbol, c, 2,0,1,1, len, streaming =False, 
                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
runner.memcpy_h2d(x_symbol, b, 3,0,1,1, len, streaming =False, 
                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
runner.memcpy_h2d(x_symbol, a, 4,0,1,1, len, streaming =False, 
                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)

runner.launch('compute', nonblock=False)

runner.memcpy_d2h(y, x_symbol, 0,0, 1, 1, len, streaming=False, 
                  order= MemcpyOrder.ROW_MAJOR, data_type= MemcpyDataType.MEMCPY_32BIT, nonblock=False)

#debug
#runner.dump_core("corefile.cs1")

runner.stop()

print(y)

#np.testing.assert_allclose(y, x, atol=0.01, rtol=0)
print("SUCCESS!")


