#!/bin/bash
set -e  # 遇到错误立即退出

# ==========================================
# 1. 自动定位路径逻辑
# ==========================================
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
HTBENCH_INCLUDE_DIR="${PROJECT_ROOT}/htbench/install/include"
export NVBENCH_INSTALL_PATH="${PROJECT_ROOT}/htbench/install"
echo "========================================"
echo "脚本位置: ${SCRIPT_DIR}"
echo "定位根目录: ${PROJECT_ROOT}"
echo "========================================"

cd "${PROJECT_ROOT}"

echo ">>> install py packages "
pip3 install cmake==3.30.4 setuptools-scm==8.0 pybind11 build -i https://repo.mars-tech.com/r/pypi/simple

echo "start to build htbench lib"
echo "pull htbench source code"
if [[ ! -d "${PROJECT_ROOT}/.deps/htbench" ]]; then
    # mkdir -p ${PROJECT_ROOT}/.deps/htbench
    cd ${PROJECT_ROOT}/.deps
    #source <( wget -qO - http://sw-minios3-lg:9000/share/devtools/install_devtools.sh )
    git clone ssh://yiyu@gerrit.sh.mars-internal.com:29418/PDE/AI/htbench -b master
    # echo "[ERROR] htbench source code not exit, please clone htbench source code to ${PROJECT_ROOT}/.deps dir first."
    # exit 1
fi

cd ${PROJECT_ROOT}/.deps/htbench

echo "build htbench lib"
if [[ ! -f "${PROJECT_ROOT}/.deps/htbench/env.sh" ]]; then
    echo "[ERROR] htbench source code: env.sh not exit, please clone htbench source code to ${PROJECT_ROOT}/.deps dir first."
    exit 1
fi
source env.sh

if [[ ! -d "${PROJECT_ROOT}/.deps/htbench/build" ]]; then
    echo "[ERROR] htbench source dir:build not exit, please clone htbench source code to ${PROJECT_ROOT}/.deps dir first."
    exit 1
fi
cd ${PROJECT_ROOT}/.deps/htbench/build
cmake_hpcc -DCMAKE_CXX_STANDARD=17 -DCMAKE_CUDA_STANDARD=17 -DNVBench_ENABLE_EXAMPLES=ON -DCMAKE_CUDA_ARCHITECTURES=70  -DNVBench_ENABLE_CUPTI=OFF  -DCMAKE_CUDA_FLAGS="-Xcompiler=-std=gnu++17 " -DCMAKE_CXX_FLAGS="-Wno-unused-parameter  -Wno-error  -Wno-implicit-float-conversion "  .. &&make_hpcc VERBOSE=1
echo "start install htbench lib"
cd ${PROJECT_ROOT}/.deps/htbench
#rm -rf ${PROJECT_ROOT}/htbench/install
cmake_hpcc --install build --prefix ${PROJECT_ROOT}/htbench/install
echo "finish build and  install htbench lib"

echo ">>> setting htbench build env"
if [ -f "${PROJECT_ROOT}/htbench/env.sh" ]; then
    cd "${PROJECT_ROOT}/htbench"
    source env.sh
else
    echo "[ERROR]  source env.sh script not exit"
    exit 1
fi

echo ">>> building  htbench c++ performance test..."
if [[ ! -d "${PROJECT_ROOT}/htbench" ]]; then
    echo "[ERROR] not found htbench dir"
    exit 1
fi

cd ${PROJECT_ROOT}/htbench
# 强制清理 C++ build 目录，防止缓存冲突
rm -rf build
mkdir -p build
cd build

cmake_hpcc -DCMAKE_CXX_STANDARD=17 \
           -DCMAKE_CUDA_STANDARD=17 \
           -DCMAKE_CUDA_ARCHITECTURES=80 \
           -DCMAKE_CUDA_FLAGS="-I${HTBENCH_INCLUDE_DIR}" \
           -DCMAKE_CXX_FLAGS="-Wno-unused-parameter -Wno-error -Wno-implicit-float-conversion -I${HTBENCH_INCLUDE_DIR}" \
           ..

# [4/5] 执行编译
echo ">>> start to build c++ htbench test"
make_hpcc VERBOSE=1


echo ">>> htbench make packaging ..."
cd ../python

echo " cleaning (build, dist, egg-info) build temp files..."
rm -rf build/lib.linux*  build/temp.linux* dist/* *.egg-info

echo " htbench python package building "
python setup.py bdist_wheel

echo " installing htbench python package "
pip3 install ./dist/*.whl --no-deps
echo "========================================"
echo "[SUCCESS] all done"
echo "========================================"