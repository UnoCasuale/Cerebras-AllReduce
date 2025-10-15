#!/bin/bash
myVal=8
while [ $myVal  -lt 4096 ]; do
    cslc layout.csl --fabric-dims=263,3 --fabric-offsets=4,1 --params=len:$myVal --memcpy --channels=1 -o out && cs_python run.py --name out && myVal=$((myVal * 2))
done