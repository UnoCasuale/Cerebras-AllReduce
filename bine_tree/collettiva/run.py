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
dim = int(compile_data['params']['dim_lay'])

#dichiarazione variabili
y = np.zeros([len], dtype=np.float32)

runner = SdkRuntime(args.name, cmaddr=args.cmaddr)

x_symbol = runner.get_id('x')

runner.load()
runner.run()

for i in range(0, dim):
  #a = np.full(shape=len, fill_value = (i+1)*pow(10, dim-1-i), dtype=np.float32)
  a = np.full(shape=len, fill_value = 1, dtype=np.float32)
  runner.memcpy_h2d(x_symbol, a, i,0,1,1, len, streaming =False, 
                  order = MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)

runner.launch('compute', nonblock=False)

#memcpy dopo l'eseguzione
runner.memcpy_d2h(y, x_symbol, 0,0, 1, 1, len, streaming=False, 
                  order= MemcpyOrder.ROW_MAJOR, data_type= MemcpyDataType.MEMCPY_32BIT, nonblock=False)

runner.stop()

print(y)

print("SUCCESS!")