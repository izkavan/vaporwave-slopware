#!/bin/bash
source venv/bin/activate
export IMG_R="testImages/red_test.png"
export IMG_G="testImages/green_test.png"
export IMG_B="testImages/blue_test.png"
export OUT="testImages/auto"

echo "Running Mode 1: Direct RGB"
echo "1" | python compositor.py $IMG_R $IMG_G $IMG_B --output $OUT

echo "Running Mode 2: Bayer"
echo "2" | python compositor.py $IMG_R $IMG_G $IMG_B --output $OUT

echo "Running Mode 3: Luma/Chroma"
echo "3" | python compositor.py $IMG_R $IMG_G $IMG_B --output $OUT

echo "Running Mode 4: Frequency Separation (B, G, R)"
echo -e "4\nB\nG\nR" | python compositor.py $IMG_R $IMG_G $IMG_B --output $OUT

echo "Running Mode 5: False Color"
echo "5" | python compositor.py $IMG_R $IMG_G $IMG_B --output $OUT

echo "Running Mode 6: Bitwise Glitch (Red XOR Blue)"
echo -e "6\n1\n3\n3" | python compositor.py $IMG_R $IMG_G $IMG_B --output $OUT

echo "Running Mode 6: Bitwise Glitch (Green AND Red)"
echo -e "6\n2\n1\n1" | python compositor.py $IMG_R $IMG_G $IMG_B --output $OUT

echo "Running Mode 7: Threshold Mask"
echo "7" | python compositor.py $IMG_R $IMG_G $IMG_B --output $OUT

echo "All tests complete!"
