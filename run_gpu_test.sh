#!/bin/bash
SITE_PACKAGES=$(python -c "import site; print(site.getsitepackages()[0])")

# Find all lib64 directories
LIBS=""
for dir in $(find $SITE_PACKAGES -name "lib64" -type d); do
    LIBS="$LIBS:$dir"
done

export LD_LIBRARY_PATH="$LIBS:$LD_LIBRARY_PATH"
echo "Running with LD_LIBRARY_PATH: $LD_LIBRARY_PATH"

python test/test_leiden_real_gpu.py